"""Parity and graph gates for scalar dispatch and unchecked linear algebra."""
import pytest


# Test both scalar positions; include boolean operators whose kernels, unlike
# minimum/maximum, require a colocated scalar tensor on CUDA.
_BINARY = {
    "minimum": 0.5, "maximum": 0.5, "atan2": 0.5, "hypot": 0.5,
    "nextafter": 0.5, "logaddexp": 0.5, "copysign": -0.5,
    "logical_and": True, "logical_or": True, "logical_xor": True,
    "equal": 0.5, "not_equal": 0.5, "less": 0.5, "less_equal": 0.5,
    "greater": 0.5, "greater_equal": 0.5,
}
_LINALG = ("cholesky", "inv", "solve", "batched_solve", "matrix_power")
_CASES = [f"{name}:{position}" for name in _BINARY for position in (0, 1)] + list(_LINALG)


def _case(torch, xp, compat, name, device):
    if ":" in name:
        op, position = name.split(":")
        scalar = _BINARY[op]
        a = torch.linspace(-1, 1, 5, device=device)
        if isinstance(scalar, bool):
            a = a > 0
        args = (scalar, a) if position == "0" else (a, scalar)
        return getattr(xp, op), getattr(compat, op), args

    a = torch.tensor([[3., 2.], [2., 3.]], device=device)
    if name == "solve":
        return xp.linalg.solve, compat.linalg.solve, (a, a[:, 0])
    if name == "batched_solve":
        return xp.linalg.solve, compat.linalg.solve, (a.expand(2, 2, 2), a)
    if name == "matrix_power":
        return xp.linalg.matrix_power, compat.linalg.matrix_power, (a, -3)
    return getattr(xp.linalg, name), getattr(compat.linalg, name), (a,)


@pytest.fixture
def torch_namespaces():
    torch = pytest.importorskip("torch")
    from array_api_compat import torch as compat
    from xbarray.backends._implementations import pytorch as xp

    return torch, xp, compat


@pytest.mark.parametrize("name", _CASES)
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_torch_namespace_parity(torch_namespaces, device, name):
    torch = torch_namespaces[0]
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    call, ref, args = _case(*torch_namespaces, name, device)
    torch.testing.assert_close(call(*args), ref(*args), equal_nan=True)


@pytest.mark.cuda
@pytest.mark.parametrize("name", _CASES)
def test_torch_namespace_cuda_graph_gates(torch_namespaces, name):
    torch = torch_namespaces[0]
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    call, ref, args = _case(*torch_namespaces, name, "cuda")
    expected = ref(*args)
    call(*args)
    torch._dynamo.reset()

    compiled = torch.compile(call, backend="inductor", fullgraph=True)
    torch.testing.assert_close(compiled(*args), expected, equal_nan=True)
    mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        eager = call(*args)
        compiled_out = compiled(*args)
    finally:
        torch.cuda.set_sync_debug_mode(mode)
    torch.testing.assert_close(eager, expected, equal_nan=True)
    torch.testing.assert_close(compiled_out, expected, equal_nan=True)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = call(*args)
    graph.replay()
    torch.testing.assert_close(captured, expected, equal_nan=True)
