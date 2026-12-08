"""Parity and graph gates for scalar dispatch and unchecked linear algebra."""
from contextlib import nullcontext
from itertools import product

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


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_unique_all_first_indices(torch_namespaces, device):
    torch, xp, _ = torch_namespaces
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    x = torch.tensor([[3 + 1j, 2j, 3 + 1j], [2j, 0j, 0j]], device=device)
    values, first, inverse, counts = xp.unique_all(x)
    torch.testing.assert_close(values[inverse], x)
    torch.testing.assert_close(x.flatten()[first], values)
    assert dict(zip(values.tolist(), first.tolist())) == {3 + 1j: 0, 2j: 1, 0j: 4}
    assert counts.tolist() == [2, 2, 2]
    nan = xp.unique_all(torch.tensor([float("nan"), 0., -0., float("nan")], device=device))
    assert nan.counts.tolist() == [2, 1, 1]
    assert nan.indices.tolist() == [1, 0, 3]
    empty = xp.unique_all(torch.empty((0, 2), dtype=torch.complex64, device=device))
    assert empty.values.shape == (0,) and empty.inverse_indices.shape == (0, 2)
    z = torch.tensor([complex(0., -0.), complex(-0., 0.), complex(float("nan"), 1.),
                      complex(float("nan"), 1.), complex(float("inf"), 2.)], device=device)
    values, first, inverse, counts = xp.unique_all(z)
    torch.testing.assert_close(values[inverse], z, equal_nan=True)
    torch.testing.assert_close(values, z[first], equal_nan=True)
    assert counts.sort().values.tolist() == [1, 1, 1, 2]
    assert int(first[0]) == 0
    with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
        compile_unique = torch.compile(xp.unique_all, fullgraph=True)
        for dtype in (torch.float32, torch.uint8, torch.bool, torch.int32):
            sample = torch.tensor([2, 0, 3, 2], dtype=dtype, device=device)
            expected = xp.unique_all(sample)
            actual = compile_unique(sample)
            torch.testing.assert_close(actual, expected)
            assert all(v.dtype == torch.int64 for v in actual[1:])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
@pytest.mark.parametrize("name", ["uint16", "uint32", "uint64"])
def test_unsigned_sort_search_and_membership(torch_namespaces, device, name):
    torch, xp, _ = torch_namespaces
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    dtype = getattr(torch, name)
    high = torch.iinfo(dtype).max
    middle = high // 2 + 1
    x = torch.tensor([middle, 0, high], dtype=dtype, device=device)
    q = torch.tensor([0, 1, high, middle], dtype=dtype, device=device)
    sorter = xp.argsort(x)
    assert sorter.tolist() == [1, 0, 2]
    assert xp.sort(x).tolist() == [0, middle, high]
    assert xp.searchsorted(x, q, sorter=sorter).tolist() == [0, 1, 2, 1]
    assert int(xp.searchsorted(x, high, sorter=sorter, side="right")) == 3
    assert xp.isin(q, x).tolist() == [True, False, True, True]
    assert xp.isin(q, high, kind="sort").tolist() == [False, False, True, False]
    assert bool(xp.isin(high, x))
    assert xp.less(x, middle).tolist() == [False, True, False]
    assert xp.less(middle, x).tolist() == [False, False, True]
    assert xp.greater_equal(x, q[:3]).tolist() == [True, False, True]
    assert xp.isin(q.repeat(300), x.repeat(100)).tolist() == [True, False, True, True] * 300
    counts = torch.tensor([2, 0, 1], device=device)
    assert xp.repeat(x, counts).tolist() == [middle, middle, high]
    assert xp.repeat(x, counts, output_size=3).tolist() == [middle, middle, high]
    indices = torch.tensor([0, -1], dtype=torch.int32, device=device)
    assert xp.take(x, indices).tolist() == [middle, high]
    assert xp.take_along_axis(x, indices).tolist() == [middle, high]
    assert xp.argmax(x).item() == 2 and xp.max(x).item() == high
    assert xp.argmin(x).item() == 1 and xp.min(x).item() == 0
    assert xp.count_nonzero(x).item() == 2
    assert bool(xp.any(x)) and not bool(xp.all(x))
    assert xp.diff(x).tolist() == [middle, high]
    assert xp.where(xp.equal(x, 0), high, x).tolist() == [middle, high, high]
    assert xp.at(x)[xp.equal(x, 0)].set(high, copy=True).tolist() == [middle, high, high]
    assert xp.at(x)[indices].set(high, copy=True).tolist() == [high, 0, high]


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_vecdot_integer_dtype_and_broadcast(torch_namespaces, device):
    torch, xp, _ = torch_namespaces
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    x = torch.tensor([[8, -3, 2], [1, 3, -2]], dtype=torch.int8, device=device)
    y = torch.tensor([8, 1, 100], dtype=torch.int16, device=device)
    expected = torch.tensor([261, -189], dtype=torch.int16, device=device)
    torch.testing.assert_close(xp.vecdot(x, y), expected)
    torch.testing.assert_close(xp.linalg.vecdot(x, y), expected)
    with pytest.raises(ValueError):
        xp.vecdot(x, y[:1])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.cuda)])
def test_w5_extra_regressions(torch_namespaces, device):
    torch, xp, _ = torch_namespaces
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    for dtype, fill in ((torch.int64, (1 << 60) + 3), (torch.complex64, 2 + 3j),
                        (torch.uint64, (1 << 64) - 1), (torch.uint16, 32767.5)):
        x = torch.tensor([1, 2], dtype=dtype, device=device)
        want = int(fill) if dtype == torch.uint16 else fill
        assert xp.pad(x, 1, constant_values=fill).tolist() == [want, 1, 2, want]
    for bits in (16, 32, 64):
        dtype = getattr(torch, f"uint{bits}")
        high = (1 << bits) - 1
        x = torch.tensor([1, high], dtype=dtype, device=device)
        torch._dynamo.reset()
        diagonal = torch.compile(lambda x: xp.create_diagonal(x, offset=1), fullgraph=True)
        assert diagonal(x).tolist() == [[0, 1, 0], [0, 0, high], [0, 0, 0]]

    for values, fweights, aweights, expected in (
        ([0., 1.], [30000, 40000], None, 0.24490145777592745),
        ([1., 2.], [40000, 40000], None, 0.25000312503906297),
        ([1., 5., 9.], [1, 3, 7], [.3333, .7777, .2101], 6.632826665203226),
    ):
        x = torch.tensor(values, dtype=torch.float16, device=device)
        fw = torch.tensor(fweights, device=device)
        aw = None if aweights is None else torch.tensor(aweights, dtype=torch.float16, device=device)
        value = xp.cov(x, fweights=fw, aweights=aw)
        assert value.dtype == torch.float64
        assert value.item() == pytest.approx(expected, rel=1e-12)
    assert xp.cov(torch.tensor([1, 5, 9], device=device), aweights=aw).dtype == torch.float64
    for members, expected in (([0, 2], [True]), ([0, 1], [])):
        out = xp.setdiff1d(True, torch.tensor(members, device=device))
        assert out.dtype == torch.bool and out.tolist() == expected

    x = torch.tensor([4., -1.], device=device, requires_grad=True)
    mask = torch.tensor([True, False], device=device)
    xp.at(x)[(mask,)].power(.5, copy=True).sum().backward()
    assert x.grad.tolist() == [.25, 1.]
    backing = torch.tensor([1.], device=device)
    expanded = backing.expand(3)
    mask = torch.tensor([True, True, False], device=device)
    assert xp.at(expanded)[mask].add(2.) is expanded
    assert backing.tolist() == [3.] and expanded.tolist() == [3., 3., 3.]
    idx = torch.tensor(1, device=device)
    cpu_scalar = torch.tensor(3., device="cpu")
    x = torch.tensor([[1., 4.], [2., 9.]], device=device)
    assert xp.at(x)[:, idx].set(cpu_scalar, copy=True).tolist() == [[1., 3.], [2., 3.]]
    x = torch.arange(6, dtype=torch.float32, device=device).reshape(2, 3)
    mask = x % 2 == 0
    for idx, rhs, expected in (
        (mask, [[10., 20., 30.]], [[10., 1., 20.], [3., 30., 5.]]),
        (mask, [[10.]], [[10., 1., 10.], [3., 10., 5.]]),
        ((slice(None), torch.tensor(1, device="cpu")), [[10., 20.]], [[0., 10., 2.], [3., 20., 5.]]),
        (torch.tensor(1, device=device), [[10., 20., 30.]], [[0., 1., 2.], [10., 20., 30.]]),
    ):
        assert xp.at(x)[idx].set(torch.tensor(rhs, device=device), copy=True).tolist() == expected
    with pytest.raises(RuntimeError):
        xp.at(x)[mask].set(torch.ones((2, 3), device=device), copy=True)
    x = torch.tensor([[1., 4.], [2., 9.]], device=device)
    mask = x[:, 0] > 0
    rhs = torch.tensor([[2., 3.], [4., 5.]], device=device)
    torch.testing.assert_close(xp.at(x)[mask].add(rhs, copy=True), x + rhs)
    torch.testing.assert_close(xp.at(x)[mask].min(rhs, copy=True), torch.minimum(x, rhs))
    with pytest.raises(RuntimeError):
        xp.at(x)[mask].add(torch.ones((3, 2), device=device), copy=True)


@pytest.mark.cuda
@pytest.mark.parametrize("op", [
    "asarray", "clip", "sign", "isin", "searchsorted", "vecdot", "nonzero", "repeat", "unsigned_lt", "complex_sign",
    "at_boolean_prefix", "at_tensor_index", "at_min_slice", "apply_where", "nunique", "tril_indices",
    "isclose", "pad", "pad_int64", "pad_complex", "pad_uint64", "cov", "nanmax", "pad_dim",
    "at_mask_tuple", "at_tensor_tuple", "at_mask_true", "at_mask_false",
    "at_cpu_rhs_slice", "at_cpu_rhs_mask", "at_cpu_rhs_tuple", "at_cpu_index", "pad_uint16_fraction",
    "at_cpu_rhs_complex64", "at_cpu_rhs_complex128",
])
def test_fixed_shape_cuda_graph_gates(torch_namespaces, op):
    torch, xp, _ = torch_namespaces
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    x = torch.tensor([[0, -3, 8], [2, 0, 4]], device="cuda", dtype=torch.int32)
    y = torch.tensor([[1, 2, 3], [4, 5, 6]], device="cuda", dtype=torch.int32)
    cpu_scalar = torch.tensor(3, dtype=x.dtype, device="cpu")
    cpu_index = torch.tensor(1, device="cpu")
    complex_dtype = torch.complex64 if op.endswith("64") else torch.complex128
    complex_scalar = torch.tensor(complex(1., -0.), dtype=complex_dtype, device="cpu")

    def complex_set(x, y):
        return xp.at(x[0].to(complex_dtype))[y[0, 0]].set(complex_scalar, copy=True)

    fns = {
        "asarray": lambda x, y: xp.asarray(1.5, device=x.device),
        "clip": lambda x, y: xp.clip(x, y, 3),
        "sign": lambda x, y: xp.sign(x.to(torch.float32) / y[0, 0]),
        "isin": lambda x, y: xp.isin(x, y),
        "searchsorted": lambda x, y: xp.searchsorted(xp.sort(y[0].to(torch.uint64)), y.to(torch.uint64)),
        "unsigned_lt": lambda x, y: xp.less(x.to(torch.uint64), 1 << 63),
        "vecdot": lambda x, y: xp.vecdot(x, y),
        "nonzero": lambda x, y: xp.nonzero(x, size=5, fill_value=-2),
        "repeat": lambda x, y: xp.repeat(x.to(torch.uint64), y[0, :2], axis=0, output_size=3),
        "complex_sign": lambda x, y: xp.sign(torch.complex(x.float() / y[0, 0], y.float() / x.float())),
        "at_boolean_prefix": lambda x, y: xp.at(x)[x[:, 0] == 0].set(4, copy=True),
        "at_tensor_index": lambda x, y: xp.at(x, -y[0, 0]).add(3, copy=True),
        "at_mask_tuple": lambda x, y: xp.at(x)[x[:, 0] == 0, :].add(y[0, :1], copy=True),
        "at_tensor_tuple": lambda x, y: xp.at(x)[:, -y[0, 0]].add(3, copy=True),
        "at_mask_true": lambda x, y: xp.at(x)[y[0, 0] > 0].add(4, copy=True),
        "at_mask_false": lambda x, y: xp.at(x)[y[0, 0] < 0].min(4, copy=True),
        "at_cpu_rhs_slice": lambda x, y: xp.at(x)[0].add(cpu_scalar, copy=True),
        "at_cpu_rhs_mask": lambda x, y: xp.at(x)[x[:, 0] == 0].add(cpu_scalar, copy=True),
        "at_cpu_rhs_tuple": lambda x, y: xp.at(x)[:, y[0, 0]].set(cpu_scalar, copy=True),
        "at_cpu_index": lambda x, y: xp.at(x)[:, cpu_index].set(y[0, 0], copy=True),
        "at_cpu_rhs_complex64": complex_set,
        "at_cpu_rhs_complex128": complex_set,
        "at_min_slice": lambda x, y: xp.at(x)[:, 1:].min(2.5, copy=True),
        "apply_where": lambda x, y: xp.apply_where(x > 0, (x, y), lambda a, b: a + b, fill_value=y),
        "nunique": lambda x, y: xp.nunique(x),
        "tril_indices": lambda x, y: xp.tril_indices(3, m=7, offset=-1, device=x.device),
        "isclose": lambda x, y: xp.isclose(x.to(torch.float32), 1.5),
        "pad": lambda x, y: xp.pad(x, ((1, 1), (2, 1))),
        "pad_int64": lambda x, y: xp.pad(x.long(), 1, constant_values=(1 << 60) + 3),
        "pad_complex": lambda x, y: xp.pad(x.to(torch.complex64), 1, constant_values=2 + 3j),
        "pad_uint64": lambda x, y: xp.pad(x.to(torch.uint64), 1, constant_values=(1 << 64) - 1),
        "pad_uint16_fraction": lambda x, y: xp.pad(x.to(torch.uint16), 1, constant_values=32767.5),
        "cov": lambda x, y: xp.cov(x.half(), fweights=y[0].long() * 30000),
        "nanmax": lambda x, y: xp.nanmax(torch.where(x > 0, x.to(torch.float32), torch.nan), axis=0),
        "pad_dim": lambda x, y: xp.pad_dim(x, -1, 5),
    }
    call = fns[op]
    expected = call(x, y)
    if op == "complex_sign":
        compat = torch_namespaces[2]
        torch.testing.assert_close(expected, compat.sign(torch.complex(x.float() / y[0, 0], y.float() / x.float())), equal_nan=True)
    torch._dynamo.reset()
    compiled = torch.compile(call, fullgraph=True, backend="inductor")
    def compare(a, b):
        if op.startswith("at_cpu_rhs_complex"):
            assert a.imag[1].signbit().item()
        if op == "pad_uint64":
            a, b = a.view(torch.int64), b.view(torch.int64)
        elif op == "pad_uint16_fraction":
            a, b = a.view(torch.int16), b.view(torch.int16)
        torch.testing.assert_close(a, b, equal_nan=True)

    compare(compiled(x, y), expected)
    mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        eager, traced = call(x, y), compiled(x, y)
    finally:
        torch.cuda.set_sync_debug_mode(mode)
    compare(eager, expected)
    compare(traced, expected)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = call(x, y)
    graph.replay()
    compare(captured, expected)


@pytest.mark.cuda
@pytest.mark.parametrize("variant", [
    "scalar_array", "typed_scalar", "default_device", "numpy_float", "numpy_complex", "overflow_half",
    "clip_lower", "clip_upper", "clip_round_half", "clip_overflow", "searchsorted_int32", "searchsorted_int64",
    "transfer_grad",
])
def test_scalar_creation_mixed_clip_and_sorter_graphs(torch_namespaces, variant):
    torch, xp, compat = torch_namespaces
    if not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    if variant == "transfer_grad":
        mode = torch.cuda.get_sync_debug_mode()
        for src_grad, req, copy in product((False, True), (None, False, True), (None, False, True)):
            src = torch.tensor([1.], requires_grad=src_grad, device="cpu")
            kwargs = {} if req is None else {"requires_grad": req}
            if copy is False:
                with pytest.raises(ValueError):
                    xp.asarray(src, device="cuda", copy=False, **kwargs)
            else:
                expected = compat.asarray(src, device="cuda", copy=copy, **kwargs)
                try:
                    torch.cuda.set_sync_debug_mode("error")
                    actual = xp.asarray(src, device="cuda", copy=copy, **kwargs)
                finally:
                    torch.cuda.set_sync_debug_mode(mode)
                assert (actual.requires_grad, actual.is_leaf) == (expected.requires_grad, expected.is_leaf)
                torch.testing.assert_close(actual, expected)
            assert src.requires_grad == src_grad
        return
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
