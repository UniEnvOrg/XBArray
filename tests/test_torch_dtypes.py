import shutil
from itertools import product

import pytest


@pytest.fixture
def torch_and_xp():
    torch = pytest.importorskip("torch")
    from xbarray.backends.pytorch import PyTorchComputeBackend

    return torch, PyTorchComputeBackend


def _outcome(fn, *args):
    try:
        return fn(*args)
    except (RuntimeError, ValueError, TypeError, AttributeError, OverflowError) as error:
        return type(error)


def _dtype(torch, arg):
    return arg.dtype if isinstance(arg, torch.Tensor) else arg


def _standard_result_dtype(torch, a, b):
    unsigned = (torch.uint8, torch.uint16, torch.uint32, torch.uint64)
    signed = (torch.int8, torch.int16, torch.int32, torch.int64)
    real = (torch.float32, torch.float64)
    complex_ = (torch.complex64, torch.complex128)
    for family in (signed, unsigned, real, complex_, (torch.bool,)):
        if a in family and b in family:
            return family[max(family.index(a), family.index(b))]
    if a in signed or a in complex_:
        a, b = b, a
    if a in unsigned[:-1] and b in signed:
        needed = max(torch.iinfo(a).bits + 1, torch.iinfo(b).bits)
        return next(dtype for dtype in signed if torch.iinfo(dtype).bits >= needed)
    if a in real and b in complex_:
        return complex_[max(real.index(a), complex_.index(b))]
    return None


@pytest.mark.filterwarnings("ignore:ComplexHalf support is experimental")
def test_dtype_pairs(torch_and_xp):
    torch, xp = torch_and_xp
    from array_api_compat import torch as compat

    dtypes = {value for value in vars(torch).values() if isinstance(value, torch.dtype)}
    operands = [*dtypes, *(torch.empty(shape, device="meta", dtype=dtype)
                           for dtype in dtypes for shape in ((), (0,)))]
    for a, b in product(operands, repeat=2):
        da, db = _dtype(torch, a), _dtype(torch, b)
        standard = _standard_result_dtype(torch, da, db)
        expected = standard if standard is not None else _outcome(compat.result_type, a, b)
        assert _outcome(xp.result_type, a, b) == expected, (da, db)
        if isinstance(b, torch.dtype):
            cast = standard == b if standard is not None else compat.can_cast(a, b)
            assert xp.can_cast(a, b) == cast, (da, db)


@pytest.mark.filterwarnings("ignore:ComplexHalf support is experimental")
@pytest.mark.parametrize("default_name", ["float16", "float32", "float64", "bfloat16"])
def test_scalar_dtypes(torch_and_xp, default_name):
    torch, xp = torch_and_xp
    from array_api_compat import torch as compat

    dtypes = {value for value in vars(torch).values() if isinstance(value, torch.dtype)}
    operands = [*dtypes, *(torch.empty(shape, device="meta", dtype=dtype)
                           for dtype in dtypes for shape in ((), (0,)))]
    scalars = (True, 1, 1.5, 1j, 1 << 63, (1 << 64) - 1, 1 << 64, -(1 << 63) - 1)
    old_default = torch.get_default_dtype()
    try:
        torch.set_default_dtype(getattr(torch, default_name))
        for x, scalar in product(operands, scalars):
            for args in ((x, scalar), (scalar, x)):
                assert _outcome(xp.result_type, *args) == _outcome(compat.result_type, *args), args
        for args in [(), (torch.int32,), (scalars[1],), (1, 2.), (1, 2., True),
                     (1., torch.int32, torch.float32, 2j), (operands[0], 2j, 1.)]:
            assert _outcome(xp.result_type, *args) == _outcome(compat.result_type, *args), args
    finally:
        torch.set_default_dtype(old_default)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_dtype_queries_fullgraph(torch_and_xp, device):
    torch, xp = torch_and_xp
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is not available")
    pytest.importorskip("torch._inductor")
    if device == "cpu" and shutil.which("c++") is None:
        pytest.skip("Inductor CPU needs a C++ compiler")

    def f(a, b):
        dtype = xp.result_type(a, b, 3.)
        if xp.can_cast(dtype, torch.float64):
            return a.to(dtype) + b.to(dtype)
        return a

    a = torch.arange(4, device=device, dtype=torch.int32)
    b = torch.tensor(2., device=device, dtype=torch.float32)
    compiled = torch.compile(f, backend="inductor", fullgraph=True)
    expected = a + b
    torch.testing.assert_close(compiled(a, b), expected)
    if device == "cuda":
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            eager_result = f(a, b)
            compiled_result = compiled(a, b)
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        torch.testing.assert_close(eager_result, expected)
        torch.testing.assert_close(compiled_result, expected)
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = f(a, b)
        graph.replay()
        torch.testing.assert_close(captured, expected)
