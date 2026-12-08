"""Dtype queries using metadata only: no temporary tensors or value reads."""
from functools import reduce
from itertools import chain, combinations, combinations_with_replacement, product

import torch

__all__ = ["can_cast", "result_type"]

# Keep the standard table independent of torch's dimension-sensitive promotion.
_SIGNED = (torch.int8, torch.int16, torch.int32, torch.int64)
_UNSIGNED = (torch.uint8, torch.uint16, torch.uint32, torch.uint64)
_REAL = (torch.float32, torch.float64)
_COMPLEX = (torch.complex64, torch.complex128)
_STANDARD = frozenset((*_SIGNED, *_UNSIGNED, *_REAL, *_COMPLEX, torch.bool))


def _standard_promotion():
    pairs = {}
    for family in (_SIGNED, _UNSIGNED, _REAL, _COMPLEX):
        pairs.update({(a, b): b for a, b in combinations_with_replacement(family, 2)})
    pairs.update({(signed, unsigned): _SIGNED[max(i, j + 1)]
                  for i, signed in enumerate(_SIGNED) for j, unsigned in enumerate(_UNSIGNED[:-1])})
    pairs.update({(real, complex_): _COMPLEX[max(i, j)]
                  for i, real in enumerate(_REAL) for j, complex_ in enumerate(_COMPLEX)})
    pairs[torch.bool, torch.bool] = torch.bool
    pairs.update({(b, a): dtype for (a, b), dtype in pairs.items()})
    return pairs


_STANDARD_PROMOTION = _standard_promotion()


def _native_promotion():
    dtypes = {value for value in vars(torch).values() if isinstance(value, torch.dtype)}
    pairs = {(dtype, dtype): dtype for dtype in dtypes}
    # Mirror the candidate pairs in PyTorch's c10/core/ScalarType.cpp. The
    # storage-only dtypes (bits, quantized, float8) only promote to themselves;
    # probing every unsupported pair with a C++ exception is slow at import.
    unsigned = set(_UNSIGNED[1:]) | ({getattr(torch, f"uint{i}", None) for i in range(1, 8)} & dtypes)
    numeric = (_STANDARD - unsigned) | {torch.float16, torch.bfloat16, torch.complex32}
    numeric |= {getattr(torch, "bcomplex32", None)} & dtypes
    unsigned_floats = {torch.float16, torch.bfloat16, *_REAL, getattr(torch, "float4_e2m1fn_x2", None)} & dtypes
    candidates = chain(combinations(numeric, 2), product(unsigned, unsigned_floats))
    for a, b in candidates:
        try:
            pairs[a, b] = pairs[b, a] = torch.promote_types(a, b)
        except RuntimeError:
            pass
    return dtypes, pairs


_DTYPES, _NATIVE_PROMOTION = _native_promotion()
_CAN_CAST = {(a, b): torch.can_cast(a, b) for a in _DTYPES for b in _DTYPES}
_CAN_CAST.update({(a, b): dtype == b for (a, b), dtype in _STANDARD_PROMOTION.items()})

# Wrapped Python complex literals use the current default float precision
# (complex64 for a bfloat16 default). A bfloat16 tensor instead uses its own
# native complex counterpart in mixed-kind promotion, where supported.
_COMPLEX_FOR_FLOAT = {
    torch.float16: torch.complex32,
    torch.bfloat16: getattr(torch, "bcomplex32", torch.complex64),
    torch.float32: torch.complex64,
    torch.float64: torch.complex128,
}
_PY_SCALARS = (bool, int, float, complex)


def _native_type(a, b):
    dtype = _NATIVE_PROMOTION.get((a, b))
    if dtype is None:
        raise RuntimeError(f"PyTorch does not promote {a} and {b}")
    return dtype


def _operand(x):
    # Priority: dimensioned arrays and dtype objects, then 0-D arrays, then
    # Python scalars. Return just metadata; do not create a CPU or CUDA tensor.
    if isinstance(x, torch.dtype):
        return x, 2
    if isinstance(x, torch.Tensor):
        return x.dtype, 2 if x.ndim else 1
    if isinstance(x, bool):
        return torch.bool, 0
    if isinstance(x, int):
        if not -(1 << 63) <= x < (1 << 64):
            raise OverflowError("Python int does not fit a PyTorch scalar")
        return (torch.int64 if x < (1 << 63) else torch.uint64), 0
    if isinstance(x, float):
        return torch.get_default_dtype(), 0
    if isinstance(x, complex):
        real = torch.get_default_dtype()
        return (torch.complex64 if real == torch.bfloat16 else _COMPLEX_FOR_FLOAT[real]), 0
    raise TypeError(f"Expected a PyTorch array, dtype or Python scalar; got {type(x).__name__}")


def _result_type(x, y):
    a, pa = _operand(x)
    b, pb = _operand(y)
    if pa and pb:
        dtype = _STANDARD_PROMOTION.get((a, b))
        if dtype is not None:
            return dtype
    if pa == pb:
        return _native_type(a, b)
    if pa < pb:
        a, b = b, a
    # The weaker operand can raise the kind, but does not otherwise widen the
    # stronger operand. Real arrays + complex weak values keep real precision.
    if a.is_complex:
        return a
    if b.is_complex:
        if not a.is_floating_point:
            return b
        dtype = _COMPLEX_FOR_FLOAT.get(a)
        if dtype is None:
            raise RuntimeError(f"PyTorch has no complex counterpart for {a}")
        return dtype
    if a.is_floating_point:
        return a
    if a == torch.bool or b.is_floating_point:
        return _native_type(a, b)
    return a


def result_type(*arrays_and_dtypes):
    """Return the common dtype of arrays, dtypes and compatible Python scalars."""
    if not arrays_and_dtypes:
        raise ValueError("At least one array or dtype must be provided")
    if len(arrays_and_dtypes) == 1:
        x, = arrays_and_dtypes
        return x if isinstance(x, torch.dtype) else x.dtype
    if len(arrays_and_dtypes) == 2:
        return _result_type(*arrays_and_dtypes)
    arrays = tuple(x for x in arrays_and_dtypes if not isinstance(x, _PY_SCALARS))
    if not arrays:
        raise ValueError("At least one array or dtype must be provided")
    scalars = tuple(x for x in arrays_and_dtypes if isinstance(x, _PY_SCALARS))
    return reduce(_result_type, arrays + scalars)


def can_cast(from_, to, /):
    """Return whether the source dtype can be cast to ``to``."""
    dtype = from_ if isinstance(from_, torch.dtype) else from_.dtype
    try:
        return _CAN_CAST[dtype, to]
    except KeyError:
        raise TypeError("can_cast expects PyTorch dtypes or a source tensor") from None
