"""Parity and graph gates for scalar dispatch and unchecked linear algebra."""
from contextlib import nullcontext

import numpy as np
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


@pytest.mark.cuda
@pytest.mark.parametrize("variant", [
    "scalar_array", "typed_scalar", "default_device", "numpy_float", "numpy_complex", "overflow_half",
    "clip_lower", "clip_upper", "clip_round_half", "clip_overflow", "searchsorted_int32", "searchsorted_int64",
])
def test_scalar_creation_mixed_clip_and_sorter_graphs(torch_namespaces, variant):
    torch, xp, compat = torch_namespaces
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    inputs = {
        "scalar_array": (2.5, None, "cuda"), "typed_scalar": (2, torch.int16, "cuda"),
        "default_device": (2.5, None, None), "numpy_float": (np.float64(1.25), None, "cuda"),
        "numpy_complex": (np.complex128(2 + 3j), None, "cuda"),
        "overflow_half": (1e10, torch.float16, "cuda"),
    }
    a = torch.tensor([4., 1., 3., 2.], device="cuda")
    b = torch.tensor([2., 2.5, 1., 3.], device="cuda")
    if variant == "clip_round_half":
        a = a.to(torch.float16)
        b = torch.zeros_like(a, dtype=torch.float64)
    if variant == "clip_overflow":
        b = torch.zeros_like(a)
    sorter_dtype = torch.int32 if variant.endswith("int32") else torch.int64
    sorter = torch.tensor([1, 3, 2, 0], dtype=sorter_dtype, device="cuda")

    def f(a, b, sorter, namespace=xp):
        if variant in inputs:
            value, dtype, device = inputs[variant]
            return namespace.asarray(value, dtype=dtype, device=device)
        if variant == "clip_lower":
            return namespace.clip(a, 1.5, b)
        if variant.startswith("clip_"):
            upper = {"clip_upper": 2.5, "clip_round_half": 1e-8, "clip_overflow": 1e100}[variant]
            return namespace.clip(a, b, upper)
        return namespace.searchsorted(a, b, sorter=sorter)

    args = (a, b, sorter)
    with torch.device("cuda") if variant == "default_device" else nullcontext():
        expected = f(a, b, sorter.to(torch.int64), compat)
        torch._dynamo.reset()
        compiled = torch.compile(f, fullgraph=True, backend="inductor")
        torch.testing.assert_close(compiled(*args), expected)
        mode = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            eager = f(*args)
            # Dynamo tensorizes NumPy scalar captures before calling XBArray.
            # Its CPU-to-CUDA input/guard conversion is outside this wrapper.
            if not variant.startswith("numpy_"):
                traced = compiled(*args)
        finally:
            torch.cuda.set_sync_debug_mode(mode)
        torch.testing.assert_close(eager, expected)
        if not variant.startswith("numpy_"):
            torch.testing.assert_close(traced, expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = f(*args)
        graph.replay()
        torch.testing.assert_close(captured, expected)
    with pytest.raises(ValueError):
        xp.asarray(2, device=a.device, copy=False)


def test_searchsorted_integer_sorter_cpu(torch_namespaces):
    torch, xp, _ = torch_namespaces
    keys = torch.tensor([[4, 1, 3, 2], [8, 7, 5, 6]])
    values = torch.tensor([[2, 4], [7, 4]])
    for dtype in (torch.int8, torch.int16, torch.int32, torch.int64, torch.uint8,
                  torch.uint16, torch.uint32, torch.uint64):
        sorter = torch.tensor([[1, 3, 2, 0], [2, 3, 1, 0]], dtype=dtype)
        torch.testing.assert_close(xp.searchsorted(keys, values, sorter=sorter), torch.tensor([[1, 3], [2, 0]]))
