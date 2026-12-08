# Adapted from array-api-compat 1.16.0 (MIT); see NOTICE.
from __future__ import annotations

from collections.abc import Sequence
from functools import wraps as _wraps
from builtins import all as _builtin_all, any as _builtin_any
from typing import Any, Literal, NamedTuple
import math

import numpy as _np
import torch

from array_api_compat._internal import get_xp
from array_api_compat.common import _aliases
from array_api_compat.common._typing import NestedSequence, SupportsBufferProtocol
from .._array_api._info import FInfo as _FInfo
from ._typing import ARRAY_TYPE as Array, DEVICE_TYPE as Device, DTYPE_TYPE as DType

from ._dtypes import (
    _PY_SCALARS as _py_scalars, _COMPLEX, _REAL, _SIGNED, _STANDARD, _UNSIGNED, can_cast, result_type,
)

_int_dtypes = frozenset((*_SIGNED, *_UNSIGNED))


# Only list operands that lack a native Python Scalar overload. CPU 0-D
# tensors are passed by value by TensorIterator; the device tier is for ops
# that reject them. Use a device fill, never a host-to-device scalar copy.
_SCALAR_TIERS = {
    "atan2": ("cpu", "cpu"),
    "copysign": ("device", None),
    "hypot": ("cpu", "cpu"),
    "logical_and": ("device", "device"),
    "logical_or": ("device", "device"),
    "logical_xor": ("device", "device"),
    "maximum": ("cpu", "cpu"),
    "minimum": ("cpu", "cpu"),
    "nextafter": ("device", "device"),
    "logaddexp": ("device", "device"),
}


def _two_arg(f, *, reverse=None):
    left_tier, right_tier = _SCALAR_TIERS.get(f.__name__, (None, None))

    @_wraps(f)
    def _f(x1, x2, /, **kwargs):
        if isinstance(x1, _py_scalars):
            if not isinstance(x2, torch.Tensor):
                raise TypeError("At least one operand must be a PyTorch tensor")
            if reverse is not None:
                return reverse(x2, x1, **kwargs)
            if left_tier is not None:
                x1 = _scalar_tensor(x1, x2, left_tier)
        elif right_tier is not None and isinstance(x2, _py_scalars) and isinstance(x1, torch.Tensor):
            x2 = _scalar_tensor(x2, x1, right_tier)
        x1, x2 = _fix_promotion(x1, x2)
        return f(x1, x2, **kwargs)

    if _f.__doc__ is None:
        _f.__doc__ = f"Array API compatibility wrapper for torch.{f.__name__}."
    return _f


def _fix_promotion(x1, x2, only_scalar=True):
    if not isinstance(x1, torch.Tensor) or not isinstance(x2, torch.Tensor):
        return x1, x2
    if x1.dtype == x2.dtype or x1.dtype not in _STANDARD or x2.dtype not in _STANDARD:
        return x1, x2
    # Torch's native promotion gives dimensioned tensors priority over 0-D
    # tensors. For standard pairs use the dtype table instead.
    if not only_scalar or x1.ndim == 0 or x2.ndim == 0:
        dtype = result_type(x1, x2)
        # Match compat for mixed kinds where the standard leaves promotion unspecified.
        if not only_scalar or x2.ndim == 0:
            if x1.dtype != dtype:
                x1 = x1.to(dtype)
        if not only_scalar or x1.ndim == 0:
            if x2.dtype != dtype:
                x2 = x2.to(dtype)
    return x1, x2


def _scalar_tensor(value, other, tier):
    dtype = result_type(other, value)
    if tier == "cpu":
        return torch.scalar_tensor(value, dtype=dtype, device="cpu")
    return torch.full((), value, dtype=dtype, device=other.device)


_WIDE_UINT = frozenset(_UNSIGNED[1:])


def _unsigned_order(x, dtype):
    x = x.to(torch.int64)
    # uint64 -> int64 preserves bits; flipping the high bit preserves order.
    return x ^ -(1 << 63) if dtype == torch.uint64 else x


def _restore_unsigned_order(x, dtype):
    return (x ^ -(1 << 63) if dtype == torch.uint64 else x).to(dtype)


def _signed_storage(x):
    # Same-width view: rearranging elements does not depend on their signs.
    if x.dtype in _WIDE_UINT:
        return x.view(_SIGNED[_UNSIGNED.index(x.dtype)])
    return x


def _search_keys(x1, sorter):
    if sorter is not None:
        if not isdtype(sorter.dtype, "integral"):
            raise TypeError("searchsorted sorter must have an integer dtype")
        if sorter.shape != x1.shape:
            raise ValueError("searchsorted sorter must have the same shape as the sorted keys")
        # Avoid the native sorter's range check, which reads device values.
        # Valid sorters are permutations; gather checks invalid indices as usual.
        x1 = torch.gather(x1, -1, sorter.to(torch.int64))
    return x1


def searchsorted(x1, x2, /, *, side="left", sorter=None, **kwargs):
    if getattr(x1, "dtype", None) not in _WIDE_UINT and getattr(x2, "dtype", None) not in _WIDE_UINT:
        return torch.searchsorted(_search_keys(x1, sorter), x2, side=side, **kwargs)
    dtype = result_type(x1.dtype, x2.dtype) if isinstance(x2, torch.Tensor) else x1.dtype
    if dtype in _WIDE_UINT:
        if dtype == torch.uint64 and isinstance(x2, float):
            return torch.searchsorted(_search_keys(x1.to(torch.float64), sorter), x2, side=side, **kwargs)
        x1 = _unsigned_order(x1, dtype)
        if isinstance(x2, torch.Tensor):
            x2 = _unsigned_order(x2, dtype)
        elif dtype == torch.uint64 and isinstance(x2, int):
            if x2 < 0 or x2 >= 1 << 64:
                raise OverflowError("search value does not fit uint64")
            # Signed truncation of a Python scalar as a CUDA kernel argument
            # is backend-dependent. Make a same-device scalar from the key.
            x2 = torch.full((), x2 - (1 << 63), dtype=torch.int64, device=x1.device)
    else:
        x1, x2 = x1.to(dtype), x2.to(dtype)
    return torch.searchsorted(_search_keys(x1, sorter), x2, side=side, **kwargs)


def _isin_keys(x1, x2):
    if isinstance(x1, torch.Tensor) and isinstance(x2, torch.Tensor):
        dtype = result_type(x1.dtype, x2.dtype)
        # Comparisons within wider unsigned types can use equality of their
        # lossless signed keys, including uint64 above the int64 range.
        dtype = torch.int64 if dtype in _WIDE_UINT else dtype
        return x1.to(dtype), x2.to(dtype)

    scalar, x = (x2, x1) if isinstance(x1, torch.Tensor) else (x1, x2)
    if not isinstance(x, torch.Tensor):
        raise TypeError("isin requires at least one array operand")
    dtype = result_type(x, scalar)
    if dtype in _int_dtypes:
        info = torch.iinfo(dtype)
        if not info.min <= scalar <= info.max:
            return None
    if dtype in _WIDE_UINT:
        if dtype == torch.uint64 and scalar >= 1 << 63:
            scalar -= 1 << 64
        dtype = torch.int64
    x = x.to(dtype)
    return (x, scalar) if isinstance(x1, torch.Tensor) else (scalar, x)


def isin(x1, x2, /, *, invert=False, assume_unique=False):
    # Our algorithms also work with duplicates, so assume_unique is a hint.
    keys = _isin_keys(x1, x2)
    if keys is None:
        array = x1 if isinstance(x1, torch.Tensor) else x2
        shape = x1.shape if isinstance(x1, torch.Tensor) else ()
        return torch.full(shape, invert, dtype=torch.bool, device=array.device)
    a, b = keys
    if not isinstance(a, torch.Tensor):
        result = torch.any(b == a)
    elif not isinstance(b, torch.Tensor):
        result = a == b
    elif b.numel() == 0 or a.numel() * b.numel() <= 2**16 or a.dtype.is_complex:
        result = (a[..., None] == b.reshape(-1)).any(-1)
    else:
        values = b.reshape(-1).sort().values
        indices = torch.searchsorted(values, a.contiguous()).clamp_max(values.shape[0] - 1)
        result = values[indices] == a
    return ~result if invert else result


def _comparison(op, reverse):
    native = _two_arg(op, reverse=reverse)

    @_wraps(op)
    def compare(a, b, /, **kwargs):
        if getattr(a, "dtype", None) not in _WIDE_UINT and getattr(b, "dtype", None) not in _WIDE_UINT:
            return native(a, b, **kwargs)
        return compare_rhs(op, a, b, **kwargs) if isinstance(a, torch.Tensor) else compare_rhs(reverse, b, a, **kwargs)

    def compare_rhs(op, a, b, **kwargs):
        if isinstance(b, torch.Tensor):
            dtype = result_type(a.dtype, b.dtype)
            if dtype in _WIDE_UINT:
                a, b = _unsigned_order(a, dtype), _unsigned_order(b, dtype)
            else:
                a, b = a.to(dtype), b.to(dtype)
        elif isinstance(b, int):
            dtype = a.dtype
            if not 0 <= b <= torch.iinfo(dtype).max:
                # An out-of-range integer is strictly outside the whole
                # unsigned domain, with no value-dependent bounds check.
                result = op in (torch.not_equal, torch.greater, torch.greater_equal) if b < 0 else op in (
                    torch.not_equal, torch.less, torch.less_equal)
                out = kwargs.get("out")
                result = torch.full_like(a, result, dtype=torch.bool)
                return result if out is None else out.copy_(result)
            a = _unsigned_order(a, dtype)
            if dtype == torch.uint64:
                b = torch.full((), b - (1 << 63), dtype=torch.int64, device=a.device)
        else:
            a = a.to(result_type(a, b))
        return op(a, b, **kwargs)

    return compare


# Basic renames
bitwise_invert = torch.bitwise_not
newaxis = None
# torch.conj sets the conjugation bit, which breaks conversion to other
# libraries. See https://github.com/data-apis/array-api-compat/issues/173
conj = torch.conj_physical

# Two-arg elementwise functions
# These require a wrapper to do the correct type promotion on 0-D tensors
add = _two_arg(torch.add)
atan2 = _two_arg(torch.atan2)
bitwise_and = _two_arg(torch.bitwise_and)
bitwise_left_shift = _two_arg(torch.bitwise_left_shift)
bitwise_or = _two_arg(torch.bitwise_or)
bitwise_right_shift = _two_arg(torch.bitwise_right_shift)
bitwise_xor = _two_arg(torch.bitwise_xor)
copysign = _two_arg(torch.copysign)
divide = _two_arg(torch.divide)
# Also a rename. torch.equal does not broadcast
equal = _comparison(torch.eq, torch.eq)
floor_divide = _two_arg(torch.floor_divide)
greater = _comparison(torch.greater, torch.less)
greater_equal = _comparison(torch.greater_equal, torch.less_equal)
hypot = _two_arg(torch.hypot)
less = _comparison(torch.less, torch.greater)
less_equal = _comparison(torch.less_equal, torch.greater_equal)
logaddexp = _two_arg(torch.logaddexp)
# logical functions only accept bool in the spec, so type promotion is
# irrelevant, but torch does not accept Python scalars for them.
logical_and = _two_arg(torch.logical_and)
logical_or = _two_arg(torch.logical_or)
logical_xor = _two_arg(torch.logical_xor)
maximum = _two_arg(torch.maximum)
minimum = _two_arg(torch.minimum)
multiply = _two_arg(torch.multiply)
nextafter = _two_arg(torch.nextafter)
not_equal = _comparison(torch.not_equal, torch.not_equal)
pow = _two_arg(torch.pow)
remainder = _two_arg(torch.remainder)
subtract = _two_arg(torch.subtract)


def asarray(
    obj: Array | complex | NestedSequence[complex] | SupportsBufferProtocol,
    /,
    *,
    dtype: DType | None = None,
    device: Device | None = None,
    copy: bool | None = None,
    **kwargs: Any,
) -> Array:
    is_tensor = isinstance(obj, torch.Tensor)
    if is_tensor and device is None:
        device = obj.device
    if isinstance(obj, (*_py_scalars, _np.generic)) and copy is not False:
        if device is None or torch.device(device).type == "cuda":
            result = _fill_scalar(obj, dtype, device)
            return torch.asarray(result, **kwargs) if kwargs else result
    if copy is False or (is_tensor and obj.device.type != "cpu"):
        return torch.asarray(obj, dtype=dtype, device=device, copy=copy, **kwargs)
    dlpack = hasattr(obj, "__dlpack_device__") and not hasattr(obj, "__array__")
    compiling = torch.compiler.is_compiling()
    destination = (torch.empty(0).device if compiling else torch.get_default_device()) if device is None else torch.device(device)
    if destination.type != "cuda" or dlpack:
        return torch.asarray(obj, dtype=dtype, device=device, copy=copy, **kwargs)
    # Host arrays need a transfer; use pinned memory when running eagerly.
    if not compiling and torch.cuda.is_current_stream_capturing():
        raise RuntimeError("asarray of host data is not supported during CUDA graph capture")
    # torch.asarray on the source device can alias the source and mutate its
    # grad flag. Stage tensors without altering autograd, then let torch apply
    # its requires_grad semantics to the new, already transferred tensor.
    host = obj.to(dtype=dtype) if is_tensor else torch.asarray(obj, dtype=dtype, device="cpu")
    # FakeTensor cannot trace pin_memory (aten::_pin_memory); a nonblocking
    # pageable transfer still avoids an explicit CUDA stream wait.
    result = (host if compiling else host.pin_memory()).to(destination, non_blocking=True)
    if kwargs == {"requires_grad": True} and result.requires_grad:
        # Preserve the transfer's grad_fn without a tensor-creation call that
        # Dynamo rejects even when the destination already tracks gradients.
        return result
    return torch.asarray(result, **kwargs)


def _fill_scalar(value, dtype, device):
    # Preserve Torch's scalar inference and rounding (including NumPy scalar
    # dtypes and overflow to infinity) on the host, then fill on the target.
    # An omitted device is passed through to Torch, including under Dynamo.
    if not torch.compiler.is_compiling():
        host = torch.asarray(value, dtype=dtype, device="cpu")
        return torch.full((), host.item(), dtype=host.dtype, device=device)

    # Dynamo cannot extract a Python scalar from a CPU tensor in fullgraph
    # mode. It can still infer the host dtype as metadata; fill at source
    # precision and lower the cast on the same device. Do not fold the value
    # at trace time: it may be a scalar argument that changes between calls.
    inferred = torch.asarray(value, device="cpu").dtype if dtype is None or isinstance(value, _np.generic) else dtype
    dtype = inferred if dtype is None else dtype
    if not isinstance(value, _np.generic):
        if isinstance(value, float) and (dtype.is_floating_point or dtype.is_complex):
            inferred = torch.float64
        elif isinstance(value, complex) and dtype.is_complex:
            inferred = torch.complex128
    return torch.full((), value, dtype=inferred, device=device).to(dtype)


# These wrappers are mostly based on the fact that pytorch uses 'dim' instead
# of 'axis'.

# torch.min and torch.max return a tuple and don't support multiple axes https://github.com/pytorch/pytorch/issues/58745
def max(x: Array, /, *, axis: int | tuple[int, ...] | None = None, keepdims: bool = False) -> Array:
    # https://github.com/pytorch/pytorch/issues/29137
    if axis == ():
        return torch.clone(x)
    if x.dtype in _WIDE_UINT:
        return _restore_unsigned_order(torch.amax(_unsigned_order(x, x.dtype), axis, keepdims=keepdims), x.dtype)
    return torch.amax(x, axis, keepdims=keepdims)

def min(x: Array, /, *, axis: int | tuple[int, ...] |None = None, keepdims: bool = False) -> Array:
    # https://github.com/pytorch/pytorch/issues/29137
    if axis == ():
        return torch.clone(x)
    if x.dtype in _WIDE_UINT:
        return _restore_unsigned_order(torch.amin(_unsigned_order(x, x.dtype), axis, keepdims=keepdims), x.dtype)
    return torch.amin(x, axis, keepdims=keepdims)

def argmax(x, /, *, axis=None, keepdims=False, **kwargs):
    if x.dtype in _WIDE_UINT:
        x = _unsigned_order(x, x.dtype)
    return torch.argmax(x, dim=axis, keepdim=keepdims, **kwargs)


def argmin(x, /, *, axis=None, keepdims=False, **kwargs):
    if x.dtype in _WIDE_UINT:
        x = _unsigned_order(x, x.dtype)
    return torch.argmin(x, dim=axis, keepdim=keepdims, **kwargs)


unstack = get_xp(torch)(_aliases.unstack)


def _cumulative(op, initial, x, axis, dtype, include_initial, kwargs):
    if axis is None:
        if x.ndim > 1:
            raise ValueError("axis must be specified for more than one dimension")
        axis = 0
    result_dtype = _unsigned_reduction_dtype(x, dtype)
    if result_dtype is not None:
        # Signed int64 accumulation is exact modulo the output width.
        out = kwargs.pop("out", None)
        result = op(x, dim=axis, dtype=torch.int64, **kwargs)
    else:
        out = None
        result = op(x, dim=axis, dtype=dtype, **kwargs)
    if include_initial:
        shape = list(x.shape)
        shape[axis] = 1
        pad = torch.full(shape, initial, dtype=result.dtype, device=x.device)
        result = torch.cat((pad, result), dim=axis)
    if result_dtype is not None:
        result = result.to(result_dtype)
        if out is not None:
            out.copy_(result.narrow(axis, int(include_initial), x.shape[axis]))
            return result if include_initial else out
    return result


def cumulative_sum(x, /, *, axis=None, dtype=None, include_initial=False, **kwargs):
    return _cumulative(torch.cumsum, 0, x, axis, dtype, include_initial, kwargs)


def cumulative_prod(x, /, *, axis=None, dtype=None, include_initial=False, **kwargs):
    return _cumulative(torch.cumprod, 1, x, axis, dtype, include_initial, kwargs)


class _IInfo(NamedTuple):
    bits: int
    max: int
    min: int
    dtype: DType


# Torch exposes .dtype as a string, not a dtype object. The metadata table
# also keeps this query out of traced code, where torch.finfo is opaque.
_FLOAT_INFO = {d: _FInfo(i.bits, i.eps, i.max, i.min, i.smallest_normal,
                          getattr(torch, i.dtype, d), i.resolution)
               for d in (*_COMPLEX, *_REAL, torch.float16, torch.bfloat16, torch.complex32)
               for i in (torch.finfo(d),)}
_INT_INFO = {d: _IInfo(i.bits, i.max, i.min, d)
             for d in _int_dtypes for i in (torch.iinfo(d),)}


def finfo(type_, /):
    dtype = type_.dtype if isinstance(type_, torch.Tensor) else type_
    if dtype in _FLOAT_INFO:
        return _FLOAT_INFO[dtype]
    info = torch.finfo(dtype)
    return _FInfo(info.bits, info.eps, info.max, info.min, info.smallest_normal, getattr(torch, info.dtype, dtype), info.resolution)


def iinfo(type_, /):
    dtype = type_.dtype if isinstance(type_, torch.Tensor) else type_
    if dtype in _INT_INFO:
        return _INT_INFO[dtype]
    info = torch.iinfo(dtype)
    return _IInfo(info.bits, info.max, info.min, dtype)


# torch.sort also returns a tuple
# https://github.com/pytorch/pytorch/issues/70921
def sort(
    x: Array,
    /,
    *,
    axis: int = -1,
    descending: bool = False,
    stable: bool = True,
    **kwargs: object,
) -> Array:
    dtype = x.dtype
    if dtype not in _WIDE_UINT:
        return torch.sort(x, dim=axis, descending=descending, stable=stable, **kwargs).values
    out = kwargs.pop("out", None)
    result = torch.sort(_unsigned_order(x, dtype), dim=axis, descending=descending, stable=stable, **kwargs)
    values = _restore_unsigned_order(result.values, dtype)
    if out is not None:
        out[0].copy_(values)
        out[1].copy_(result.indices)
        return out[0]
    return values


# Wrap torch.argsort to set stable=True by default
def argsort(
    x: Array,
    /,
    *,
    axis: int = -1,
    descending: bool = False,
    stable: bool = True,
    **kwargs: object,
) -> Array:
    if x.dtype in _WIDE_UINT:
        x = _unsigned_order(x, x.dtype)
    return torch.argsort(x, dim=axis, descending=descending, stable=stable, **kwargs)


def _normalize_axes(axis, ndim):
    axes = []
    if ndim == 0 and axis:
        # Better error message in this case
        raise IndexError(f"Dimension out of range: {axis[0]}")
    lower, upper = -ndim, ndim - 1
    for a in axis:
        if a < lower or a > upper:
            # Match torch error message (e.g., from sum())
            raise IndexError(f"Dimension out of range (expected to be in range of [{lower}, {upper}], but got {a}")
        if a < 0:
            a = a + ndim
        if a in axes:
            # Use IndexError instead of RuntimeError, and "axis" instead of "dim"
            raise IndexError(f"Axis {a} appears multiple times in the list of axes")
        axes.append(a)
    return sorted(axes)

def _axis_none_keepdims(x, ndim, keepdims):
    # Apply keepdims when axis=None
    # (https://github.com/pytorch/pytorch/issues/71209)
    # Note that this is only valid for the axis=None case.
    if keepdims:
        for _ in range(ndim):
            x = torch.unsqueeze(x, 0)
    return x

def _reduce_multiple_axes(f, x, axis, keepdims=False, **kwargs):
    # Some reductions don't support multiple axes
    # (https://github.com/pytorch/pytorch/issues/56586).
    axes = _normalize_axes(axis, x.ndim)
    for a in reversed(axes):
        x = torch.movedim(x, a, -1)
    x = torch.flatten(x, -len(axes))

    out = f(x, -1, **kwargs)

    if keepdims:
        for a in axes:
            out = torch.unsqueeze(out, a)
    return out


def _unsigned_reduction_dtype(x, dtype):
    # uint8's explicit dtype has native kernels, but defaults to uint64.
    if dtype is None:
        return torch.uint64 if x.dtype in _UNSIGNED else None
    return dtype if dtype in _WIDE_UINT else None


def _unsigned_reduction(op, x, axis, result_dtype, keepdims, kwargs):
    out = kwargs.pop("out", None)
    result = op(x, axis=axis, dtype=torch.int64, keepdims=keepdims, **kwargs).to(result_dtype)
    return result if out is None else out.copy_(result)


def _sum_prod_no_axis(x: Array, dtype: DType | None) -> Array:
    """
    Implements `sum(..., axis=())` and `prod(..., axis=())`.

    Works around https://github.com/pytorch/pytorch/issues/29137
    """
    if dtype is not None:
        return x.clone() if dtype == x.dtype else x.to(dtype)

    if x.dtype in (torch.bool, torch.int8, torch.int16, torch.int32):
        return x.to(torch.int64)

    return x.clone()


def prod(x: Array,
         /,
         *,
         axis: int | tuple[int, ...] | None = None,
         dtype: DType | None = None,
         keepdims: bool = False,
         **kwargs: object) -> Array:

    result_dtype = _unsigned_reduction_dtype(x, dtype)
    if result_dtype is not None:
        return _unsigned_reduction(prod, x, axis, result_dtype, keepdims, kwargs)
    if axis == ():
        return _sum_prod_no_axis(x, dtype)
    # torch.prod doesn't support multiple axes
    # (https://github.com/pytorch/pytorch/issues/56586).
    if isinstance(axis, tuple):
        return _reduce_multiple_axes(torch.prod, x, axis, keepdims=keepdims, dtype=dtype, **kwargs)
    if axis is None:
        # torch doesn't support keepdims with axis=None
        # (https://github.com/pytorch/pytorch/issues/71209)
        res = torch.prod(x, dtype=dtype, **kwargs)
        res = _axis_none_keepdims(res, x.ndim, keepdims)
        return res

    return torch.prod(x, axis, dtype=dtype, keepdims=keepdims, **kwargs)


def sum(x: Array,
         /,
         *,
         axis: int | tuple[int, ...] | None = None,
         dtype: DType | None = None,
         keepdims: bool = False,
         **kwargs: object) -> Array:

    result_dtype = _unsigned_reduction_dtype(x, dtype)
    if result_dtype is not None:
        return _unsigned_reduction(sum, x, axis, result_dtype, keepdims, kwargs)
    if axis == ():
        return _sum_prod_no_axis(x, dtype)
    if axis is None:
        # torch doesn't support keepdims with axis=None
        # (https://github.com/pytorch/pytorch/issues/71209)
        res = torch.sum(x, dtype=dtype, **kwargs)
        res = _axis_none_keepdims(res, x.ndim, keepdims)
        return res

    return torch.sum(x, axis, dtype=dtype, keepdims=keepdims, **kwargs)

def any(x: Array,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
        **kwargs: object) -> Array:

    x = _signed_storage(x)
    if axis == ():
        return x.to(torch.bool)
    # torch.any doesn't support multiple axes
    # (https://github.com/pytorch/pytorch/issues/56586).
    if isinstance(axis, tuple):
        res = _reduce_multiple_axes(torch.any, x, axis, keepdims=keepdims, **kwargs)
        return res.to(torch.bool)
    if axis is None:
        # torch doesn't support keepdims with axis=None
        # (https://github.com/pytorch/pytorch/issues/71209)
        res = torch.any(x, **kwargs)
        res = _axis_none_keepdims(res, x.ndim, keepdims)
        return res.to(torch.bool)

    # torch.any doesn't return bool for uint8
    return torch.any(x, axis, keepdims=keepdims).to(torch.bool)

def all(x: Array,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        keepdims: bool = False,
        **kwargs: object) -> Array:

    x = _signed_storage(x)
    if axis == ():
        return x.to(torch.bool)
    # torch.all doesn't support multiple axes
    # (https://github.com/pytorch/pytorch/issues/56586).
    if isinstance(axis, tuple):
        res = _reduce_multiple_axes(torch.all, x, axis, keepdims=keepdims, **kwargs)
        return res.to(torch.bool)
    if axis is None:
        # torch doesn't support keepdims with axis=None
        # (https://github.com/pytorch/pytorch/issues/71209)
        res = torch.all(x, **kwargs)
        res = _axis_none_keepdims(res, x.ndim, keepdims)
        return res.to(torch.bool)

    # torch.all doesn't return bool for uint8
    return torch.all(x, axis, keepdims=keepdims).to(torch.bool)

def mean(x: Array,
         /,
         *,
         axis: int | tuple[int, ...] | None = None,
         keepdims: bool = False,
         **kwargs: object) -> Array:
    # https://github.com/pytorch/pytorch/issues/29137
    if axis == ():
        return torch.clone(x)
    if axis is None:
        # torch doesn't support keepdims with axis=None
        # (https://github.com/pytorch/pytorch/issues/71209)
        res = torch.mean(x, **kwargs)
        res = _axis_none_keepdims(res, x.ndim, keepdims)
        return res
    return torch.mean(x, axis, keepdims=keepdims, **kwargs)

def std(x: Array,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        correction: float = 0.0,
        keepdims: bool = False,
        **kwargs: object) -> Array:
    # https://github.com/pytorch/pytorch/issues/29137
    if axis == ():
        return torch.zeros_like(x)
    if isinstance(axis, int):
        axis = (axis,)
    if axis is None:
        # torch doesn't support keepdims with axis=None
        # (https://github.com/pytorch/pytorch/issues/71209)
        res = torch.std(x, tuple(range(x.ndim)), correction=correction, **kwargs)
        res = _axis_none_keepdims(res, x.ndim, keepdims)
        return res
    return torch.std(x, axis, correction=correction, keepdims=keepdims, **kwargs)

def var(x: Array,
        /,
        *,
        axis: int | tuple[int, ...] | None = None,
        correction: float = 0.0,
        keepdims: bool = False,
        **kwargs: object) -> Array:
    # https://github.com/pytorch/pytorch/issues/29137
    if axis == ():
        return torch.zeros_like(x)
    if isinstance(axis, int):
        axis = (axis,)
    if axis is None:
        # torch doesn't support keepdims with axis=None
        # (https://github.com/pytorch/pytorch/issues/71209)
        res = torch.var(x, tuple(range(x.ndim)), correction=correction, **kwargs)
        res = _axis_none_keepdims(res, x.ndim, keepdims)
        return res
    return torch.var(x, axis, correction=correction, keepdims=keepdims, **kwargs)

# torch.concat doesn't support dim=None
# https://github.com/pytorch/pytorch/issues/70925
def concat(arrays: tuple[Array, ...] | list[Array],
           /,
           *,
           axis: int | None = 0,
           **kwargs: object) -> Array:
    if axis is None:
        arrays = tuple(ar.flatten() for ar in arrays)
        axis = 0
    return torch.concat(arrays, axis, **kwargs)

# torch.squeeze only accepts int dim and doesn't require it
# https://github.com/pytorch/pytorch/issues/70924. Support for tuple dim was
# added at https://github.com/pytorch/pytorch/pull/89017.
def squeeze(x: Array, /, axis: int | tuple[int, ...]) -> Array:
    if isinstance(axis, int):
        axis = (axis,)
    for a in axis:
        if x.shape[a] != 1:
            raise ValueError("squeezed dimensions must be equal to 1")
    axes = _normalize_axes(axis, x.ndim)
    # Remove this once pytorch 1.14 is released with the above PR #89017.
    sequence = [a - i for i, a in enumerate(axes)]
    for a in sequence:
        x = torch.squeeze(x, a)
    return x

# torch.broadcast_to uses size instead of shape
def broadcast_to(x: Array, /, shape: tuple[int, ...], **kwargs: object) -> Array:
    return torch.broadcast_to(x, shape, **kwargs)

# torch.permute uses dims instead of axes
def permute_dims(x: Array, /, axes: tuple[int, ...]) -> Array:
    return torch.permute(x, axes)

# The axis parameter doesn't work for flip() and roll()
# https://github.com/pytorch/pytorch/issues/71210. Also torch.flip() doesn't
# accept axis=None
def flip(x: Array, /, *, axis: int | tuple[int, ...] | None = None, **kwargs: object) -> Array:
    if axis is None:
        axis = tuple(range(x.ndim))
    # torch.flip doesn't accept dim as an int but the method does
    # https://github.com/pytorch/pytorch/issues/18095
    out = _signed_storage(x).flip(axis, **kwargs)
    return out if out.dtype == x.dtype else out.view(x.dtype)

def roll(x: Array, /, shift: int | tuple[int, ...], *, axis: int | tuple[int, ...] | None = None, **kwargs: object) -> Array:
    out = torch.roll(_signed_storage(x), shift, axis, **kwargs)
    return out if out.dtype == x.dtype else out.view(x.dtype)

def nonzero(x: Array, /, *, size: int | None = None, fill_value: int = 0, **kwargs: object) -> tuple[Array, ...]:
    """Nonzero coordinates, optionally truncated or padded to a static size."""
    if x.ndim == 0:
        raise ValueError("nonzero() does not support zero-dimensional arrays")
    x = _signed_storage(x)
    if size is None:
        return torch.nonzero(x, as_tuple=True, **kwargs)
    return torch.nonzero_static(x, size=size, fill_value=fill_value, **kwargs).unbind(1)


# torch uses `dim` instead of `axis`
def diff(
    x: Array,
    /,
    *,
    axis: int = -1,
    n: int = 1,
    prepend: Array | None = None,
    append: Array | None = None,
) -> Array:
    if x.dtype in _WIDE_UINT:
        before = None if prepend is None else _signed_storage(prepend.to(x.dtype))
        after = None if append is None else _signed_storage(append.to(x.dtype))
        return torch.diff(_signed_storage(x), dim=axis, n=n, prepend=before, append=after).view(x.dtype)
    return torch.diff(x, dim=axis, n=n, prepend=prepend, append=append)


# torch uses `dim` instead of `axis`, does not have keepdims
def count_nonzero(
    x: Array,
    /,
    *,
    axis: int | tuple[int, ...] | None = None,
    keepdims: bool = False,
) -> Array:
    x = _signed_storage(x)
    if axis == ():
        return (x != 0).to(torch.int64)
    result = torch.count_nonzero(x, dim=axis)
    if keepdims:
        if isinstance(axis, int):
            return result.unsqueeze(axis)
        elif isinstance(axis, tuple):
            n_axis = [x.ndim + ax if ax < 0 else ax for ax in axis]
            sh = [1 if i in n_axis else x.shape[i] for i in range(x.ndim)]
            return torch.reshape(result, sh)
        return _axis_none_keepdims(result, x.ndim, keepdims)
    else:
        return result


# "repeat" is torch.repeat_interleave;  also the dim argument
def repeat(x: Array, repeats: int | Array, /, *, axis: int | None = None, output_size: int | None = None) -> Array:
    """Repeat elements. Supply the total output size to avoid a CUDA sync."""
    if isinstance(repeats, torch.Tensor) and repeats.dtype not in (torch.int32, torch.int64):
        # The repeat kernels require int32 or int64 (pytorch#151311).
        repeats = repeats.to(torch.int64)
    out = torch.repeat_interleave(_signed_storage(x), repeats, axis, output_size=output_size)
    return out if out.dtype == x.dtype else out.view(x.dtype)


def where(condition: Array, x1: Array | complex, x2: Array | complex, /) -> Array:
    if getattr(x1, "dtype", None) in _WIDE_UINT or getattr(x2, "dtype", None) in _WIDE_UINT:
        dtype = result_type(x1.dtype if isinstance(x1, torch.Tensor) else x1,
                            x2.dtype if isinstance(x2, torch.Tensor) else x2)

        def operand(x):
            if isinstance(x, torch.Tensor):
                return _signed_storage(x.to(dtype))
            return _signed_storage(_fill_scalar(x, dtype, condition.device))

        return torch.where(condition, operand(x1), operand(x2)).view(dtype)
    x1, x2 = _fix_promotion(x1, x2)
    return torch.where(condition, x1, x2)


def reshape(x: Array,
            /,
            shape: tuple[int, ...],
            *,
            copy: bool | None = None,
            **kwargs: object) -> Array:
    if copy is True:
        return x.clone(memory_format=torch.contiguous_format).view(shape, **kwargs)
    if copy is False:
        try:
            return x.view(shape, **kwargs)
        except RuntimeError as error:
            raise ValueError(str(error)) from error
    return torch.reshape(x, shape, **kwargs)

# torch.arange doesn't support returning empty arrays
# (https://github.com/pytorch/pytorch/issues/70915), and doesn't support some
# keyword argument combinations
# (https://github.com/pytorch/pytorch/issues/70914)
def arange(start: float,
           /,
           stop: float | None = None,
           step: float = 1,
           *,
           dtype: DType | None = None,
           device: Device | None = None,
           **kwargs: object) -> Array:
    if stop is None:
        start, stop = 0, start
    if step > 0 and stop <= start or step < 0 and stop >= start:
        if dtype is None:
            if _builtin_all(isinstance(i, int) for i in [start, stop, step]):
                dtype = torch.int64
            else:
                dtype = torch.float32
        return torch.empty(0, device=device, **kwargs).to(dtype)
    try:
        return torch.arange(start, stop, step, dtype=dtype, device=device, **kwargs)
    # torch 2.7 raises RuntimeError, 2.9 emits NotImplementedError
    except (NotImplementedError, RuntimeError):
        return torch.arange(start, stop, step, device=device, **kwargs).to(dtype)

# torch.eye does not accept None as a default for the second argument and
# doesn't support off-diagonals (https://github.com/pytorch/pytorch/issues/70910)
def eye(n_rows: int,
        n_cols: int | None = None,
        /,
        *,
        k: int = 0,
        dtype: DType | None = None,
        device: Device | None = None,
        **kwargs: object) -> Array:
    if n_cols is None:
        n_cols = n_rows
    z = torch.zeros(n_rows, n_cols, dtype=dtype, device=device, **kwargs)
    if abs(k) <= n_rows + n_cols:
        z.diagonal(k).fill_(1)
    return z

# torch.linspace doesn't have the endpoint parameter
def linspace(start: float,
             stop: float,
             /,
             num: int,
             *,
             dtype: DType | None = None,
             device: Device | None = None,
             endpoint: bool = True,
             **kwargs: object) -> Array:
    if not endpoint:
        return torch.linspace(start, stop, num+1, dtype=dtype, device=device, **kwargs)[:-1]
    return torch.linspace(start, stop, num, dtype=dtype, device=device, **kwargs)

# torch.full does not accept an int size
# https://github.com/pytorch/pytorch/issues/70906
def full(shape: int | tuple[int, ...],
         fill_value: complex,
         *,
         dtype: DType | None = None,
         device: Device | None = None,
         **kwargs: object) -> Array:
    if isinstance(shape, int):
        shape = (shape,)

    return torch.full(shape, fill_value, dtype=dtype, device=device, **kwargs)

# ones, zeros, and empty do not accept shape as a keyword argument
def ones(shape: int | tuple[int, ...],
         *,
         dtype: DType | None = None,
         device: Device | None = None,
         **kwargs: object) -> Array:
    return torch.ones(shape, dtype=dtype, device=device, **kwargs)

def zeros(shape: int | tuple[int, ...],
         *,
         dtype: DType | None = None,
         device: Device | None = None,
         **kwargs: object) -> Array:
    return torch.zeros(shape, dtype=dtype, device=device, **kwargs)

def empty(shape: int | tuple[int, ...],
         *,
         dtype: DType | None = None,
         device: Device | None = None,
         **kwargs: object) -> Array:
    return torch.empty(shape, dtype=dtype, device=device, **kwargs)

# tril and triu do not call the keyword argument k

def tril(x: Array, /, *, k: int = 0) -> Array:
    out = torch.tril(_signed_storage(x), k)
    return out if out.dtype == x.dtype else out.view(x.dtype)

def triu(x: Array, /, *, k: int = 0) -> Array:
    out = torch.triu(_signed_storage(x), k)
    return out if out.dtype == x.dtype else out.view(x.dtype)

# Functions that aren't in torch https://github.com/pytorch/pytorch/issues/58742
def expand_dims(x: Array, /, axis: int | tuple[int, ...]) -> Array:
    if isinstance(axis, int):
        return torch.unsqueeze(x, axis)
    else:
        # follow https://github.com/numpy/numpy/blob/maintenance/2.4.x/numpy/lib/_shape_base_impl.py#L596-L602
        y_ndim = x.ndim + len(axis)

        # normalize
        n_axis = tuple(ax + y_ndim if ax < 0 else ax for ax in axis)
        if (len(n_axis) != len(set(n_axis)) or
            _builtin_any(ax < 0 or ax >= y_ndim for ax in n_axis)
        ):
            raise ValueError(f"{axis=} not allowed for {x.shape = }")

        shape_it = iter(x.shape)
        shape = [1 if ax in n_axis else next(shape_it) for ax in range(y_ndim)]

        return torch.reshape(x, shape)

def astype(
    x: Array,
    dtype: DType,
    /,
    *,
    copy: bool = True,
    device: Device | None = None,
) -> Array:
    if device is not None:
        return x.to(device, dtype=dtype, copy=copy)
    return x.to(dtype=dtype, copy=copy)


def broadcast_arrays(*arrays: Array) -> tuple[Array, ...]:
    shape = torch.broadcast_shapes(*[a.shape for a in arrays])
    return tuple(torch.broadcast_to(a, shape) for a in arrays)

# Note that these named tuples aren't actually part of the standard namespace,
# but I don't see any issue with exporting the names here regardless.
from array_api_compat.common._aliases import (UniqueAllResult, UniqueCountsResult,
                               UniqueInverseResult)

def _unique_sorted(x, return_inverse, return_counts):
    flat = x.reshape(-1)
    if flat.dtype.is_complex:
        # Native unique doesn't accept complex. Lexicographic sorting avoids
        # the repeated CUDA waits of unique(dim=0) on a real/imag row pair.
        flat = flat.resolve_conj()
        order = torch.argsort(flat.imag, stable=True)
        order = order[torch.argsort(flat.real[order], stable=True)]
    else:
        order = torch.argsort(flat, stable=True)
    ordered = flat[order]
    starts = torch.cat((torch.ones_like(ordered[:1], dtype=torch.bool),
                        ordered[1:] != ordered[:-1]))
    # This is the only data-dependent shape. Its indices are int64 in eager
    # and in FakeTensor, unlike native unique's metadata on older Torch.
    positions = torch.nonzero(starts).flatten()
    values = ordered[positions]
    if not return_inverse and not return_counts:
        return values
    out = (values,)
    if return_inverse:
        groups = starts.cumsum(0) - 1
        inverse = torch.empty_like(groups).scatter_(0, order, groups)
        out += (inverse.reshape(x.shape),)
    if return_counts:
        end = torch.full((1,), flat.numel(), dtype=positions.dtype, device=x.device)
        out += (torch.diff(positions, append=end),)
    return out


# Torch 2.11 reports the input dtype as the FakeTensor dtype of inverse
# indices and counts. An output cast can compile but misreads the data.
_LEGACY_UNIQUE_METADATA = tuple(map(int, torch.__version__.split(".")[:2])) < (2, 14)


def _unique(x, *, return_inverse=False, return_counts=False):
    if x.dtype.is_complex or (
        _LEGACY_UNIQUE_METADATA and torch.compiler.is_compiling()
        and (return_inverse or return_counts) and x.dtype not in _WIDE_UINT
    ):
        return _unique_sorted(x, return_inverse, return_counts)
    if x.dtype in _UNSIGNED[1:]:
        # Uniqueness does not depend on ordering; use a lossless signed key.
        out = torch.unique(x.to(torch.int64), return_inverse=return_inverse, return_counts=return_counts)
        if return_inverse or return_counts:
            return (out[0].to(x.dtype), *out[1:])
        return out.to(x.dtype)
    return torch.unique(x, return_inverse=return_inverse, return_counts=return_counts)


def unique_all(x: Array, /) -> UniqueAllResult:
    flat = x.reshape(-1)
    values, inverse, counts = _unique(flat, return_inverse=True, return_counts=True)
    positions = torch.arange(flat.numel(), dtype=inverse.dtype, device=x.device)
    indices = torch.full_like(counts, flat.numel()).scatter_reduce_(0, inverse, positions, "amin")
    return UniqueAllResult(values, indices, inverse.reshape(x.shape), _unique_counts(values, counts))


def _unique_counts(values, counts):
    # torch.unique can report zero for NaNs (pytorch#94106). A NaN is
    # unequal to itself, so each occurrence has count one.
    return torch.where(torch.isnan(values), 1, counts) if values.dtype.is_floating_point else counts


def unique_counts(x: Array) -> UniqueCountsResult:
    values, counts = _unique(x, return_counts=True)
    return UniqueCountsResult(values, _unique_counts(values, counts))


def unique_inverse(x: Array) -> UniqueInverseResult:
    values, inverse = _unique(x, return_inverse=True)
    return UniqueInverseResult(values, inverse.reshape(x.shape))


def unique_values(x: Array) -> Array:
    return _unique(x)


def matmul(x1: Array, x2: Array, /, **kwargs: object) -> Array:
    # torch.matmul doesn't type promote (but differently from _fix_promotion)
    x1, x2 = _fix_promotion(x1, x2, only_scalar=False)
    return torch.matmul(x1, x2, **kwargs)

matrix_transpose = get_xp(torch)(_aliases.matrix_transpose)
def vecdot(x1: Array, x2: Array, /, *, axis: int = -1, **kwargs: object) -> Array:
    x1, x2 = _fix_promotion(x1, x2, only_scalar=False)
    if x1.shape[axis] != x2.shape[axis]:
        raise ValueError("x1 and x2 must have the same size along the given axis")
    if x1.dtype in _int_dtypes and x2.dtype in _int_dtypes:
        # CUDA's matrix multiply doesn't support integer dtypes. Accumulate
        # the products into their promoted dtype, not sum's default int64.
        x1, x2 = x1.movedim(axis, -1), x2.movedim(axis, -1)
        dtype = x1.dtype
        if dtype in _UNSIGNED[1:]:
            # Wide unsigned arithmetic lacks kernels; signed int64 arithmetic
            # preserves the low bits for an exact modular dot product.
            x1, x2 = x1.to(torch.int64), x2.to(torch.int64)
        return torch.sum(x1 * x2, -1, dtype=x1.dtype, **kwargs).to(dtype)
    return torch.linalg.vecdot(x1, x2, dim=axis, **kwargs)


# torch.tensordot uses dims instead of axes
def tensordot(
    x1: Array,
    x2: Array,
    /,
    *,
    axes: int | tuple[Sequence[int], Sequence[int]] = 2,
    **kwargs: object,
) -> Array:
    # Note: torch.tensordot fails with integer dtypes when there is only 1
    # element in the axis (https://github.com/pytorch/pytorch/issues/84530).
    x1, x2 = _fix_promotion(x1, x2, only_scalar=False)
    return torch.tensordot(x1, x2, dims=axes, **kwargs)


def isdtype(
    dtype: DType,
    kind: DType | str | tuple[DType | str, ...],
    *,
    _tuple: bool = True, # Disallow nested tuples
) -> bool:
    """
    Returns a boolean indicating whether a provided dtype is of a specified data type ``kind``.

    Note that outside of this function, this compat library does not yet fully
    support complex numbers.

    See
    https://data-apis.org/array-api/latest/API_specification/generated/array_api.isdtype.html
    for more details
    """
    if isinstance(kind, tuple) and _tuple:
        return _builtin_any(isdtype(dtype, k, _tuple=False) for k in kind)
    elif isinstance(kind, str):
        if kind == 'bool':
            return dtype == torch.bool
        elif kind == 'signed integer':
            return dtype in _int_dtypes and dtype.is_signed
        elif kind == 'unsigned integer':
            return dtype in _int_dtypes and not dtype.is_signed
        elif kind == 'integral':
            return dtype in _int_dtypes
        elif kind == 'real floating':
            return dtype.is_floating_point
        elif kind == 'complex floating':
            return dtype.is_complex
        elif kind == 'numeric':
            return isdtype(dtype, ('integral', 'real floating', 'complex floating'))
        else:
            raise ValueError(f"Unrecognized data type kind: {kind!r}")
    else:
        return dtype == kind

def take(x: Array, indices: Array, /, *, axis: int | None = None, **kwargs: object) -> Array:
    if axis is None:
        if x.ndim != 1:
            raise ValueError("axis must be specified when ndim > 1")
        axis = 0
    # torch does not support negative indices,
    # see https://github.com/pytorch/pytorch/issues/146211
    if indices.dtype not in (torch.int32, torch.int64):
        indices = indices.to(torch.int64)
    indices = torch.where(indices < 0, indices + x.shape[axis], indices)
    if x.dtype in _WIDE_UINT:
        out = kwargs.pop("out", None)
        result = torch.index_select(_signed_storage(x), axis, indices, **kwargs).view(x.dtype)
        return result if out is None else out.copy_(result)
    return torch.index_select(x, axis, indices, **kwargs)


def take_along_axis(x: Array, indices: Array, /, *, axis: int = -1) -> Array:
    # torch does not support negative indices,
    # see https://github.com/pytorch/pytorch/issues/146211
    indices = indices.to(torch.int64)
    indices = torch.where(indices < 0, indices + x.shape[axis], indices)
    if x.dtype in _WIDE_UINT:
        return torch.take_along_dim(_signed_storage(x), indices, dim=axis).view(x.dtype)
    return torch.take_along_dim(x, indices, dim=axis)


def clip(
    x: Array,
    /,
    min: int | float | Array | None = None,
    max: int | float | Array | None = None,
    **kwargs
) -> Array:
    def _isscalar(a: object):
        return isinstance(a, int | float) or a is None

    # cf clip in common/_aliases.py
    if not x.is_floating_point():
        if type(min) is int and min <= torch.iinfo(x.dtype).min:
            min = None
        if type(max) is int and max >= torch.iinfo(x.dtype).max:
            max = None

    if min is None and max is None:
        return torch.clone(x)

    if x.dtype in _WIDE_UINT:
        return _clip_unsigned(x, min, max, **kwargs)

    min_is_scalar = _isscalar(min)
    max_is_scalar = _isscalar(max)

    if min_is_scalar and max_is_scalar:
        if (min is not None and math.isnan(min)) or (max is not None and math.isnan(max)):
            # edge case: torch.clamp(torch.zeros(1), float('nan')) -> tensor(0.)
            # https://github.com/pytorch/pytorch/issues/172067
            return torch.full_like(x, fill_value=torch.nan)
        return torch.clamp(x, min, max, **kwargs)

    if min_is_scalar != max_is_scalar and min is not None and max is not None:
        # Convert the scalar to x.dtype before the tensor bounds participate
        # in promotion. This preserves rounding (including overflow to inf).
        if min_is_scalar:
            min = asarray(min, dtype=x.dtype, device=x.device)
        else:
            max = asarray(max, dtype=x.dtype, device=x.device)
    return torch.clamp(x, min, max, **kwargs)


def _clip_unsigned(x, low, high, **kwargs):
    dtype = x.dtype
    uint64 = dtype == torch.uint64

    def key(bound):
        if isinstance(bound, torch.Tensor):
            return _unsigned_order(bound, dtype)
        if isinstance(bound, int) and uint64:
            return torch.full((), bound - (1 << 63), dtype=torch.int64, device=x.device)
        return bound

    out = kwargs.pop("out", None)
    if isinstance(low, float) or isinstance(high, float):
        # Float bounds on an integer input are outside the defined type rules.
        result = clip(x.to(torch.float64), low, high, **kwargs)
    else:
        result = clip(_unsigned_order(x, dtype), key(low), key(high), **kwargs)
        result = _restore_unsigned_order(result, dtype)
    result = result.to(dtype)
    return result if out is None else out.copy_(result)


def sign(x: Array, /) -> Array:
    if x.dtype.is_complex:
        # The eager CUDA sgn can return only one NaN component for infinities.
        return torch.where(torch.isinf(x), torch.full_like(x, complex(math.nan, math.nan)), torch.sgn(x))
    if x.dtype in _UNSIGNED[1:]:
        return (x.to(torch.int64) != 0).to(x.dtype)
    out = torch.sign(x)
    return torch.where(torch.isnan(x), x, out) if x.dtype.is_floating_point else out


def round(x: Array, /, **kwargs) -> Array:
    # torch.round fails for complex inputs
    # https://github.com/pytorch/pytorch/issues/58743#issuecomment-2727603845
    if x.dtype.is_complex:
        out = kwargs.pop('out', None)
        res_r = torch.round(x.real, **kwargs)
        res_i = torch.round(x.imag, **kwargs)
        res = res_r + 1j*res_i
        if out is not None:
            out.copy_(res)
            return out
        return res
    else:
        return torch.round(x, **kwargs)


def meshgrid(*arrays: Array, indexing: Literal['xy', 'ij'] = 'xy') -> tuple[Array, ...]:
    # torch <= 2.9 emits a UserWarning: "torch.meshgrid: in an upcoming release, it
    # will be required to pass the indexing argument."
    # Thus always pass it explicitly.
    if indexing not in ("xy", "ij"):
        raise ValueError(f'torch.meshgrid: indexing must be one of "xy" or "ij", but received: {indexing}')
    return torch.meshgrid(*arrays, indexing=indexing) if arrays else ()


__all__ = ['asarray', 'result_type', 'can_cast',
           'permute_dims', 'bitwise_invert', 'newaxis', 'conj', 'add',
           'atan2', 'bitwise_and', 'bitwise_left_shift', 'bitwise_or',
           'bitwise_right_shift', 'bitwise_xor', 'copysign', 'count_nonzero',
           'diff', 'divide', 'round',
           'equal', 'floor_divide', 'greater', 'greater_equal', 'hypot',
           'less', 'less_equal', 'logaddexp', 'logical_and', 'logical_or',
           'logical_xor', 'maximum', 'minimum', 'multiply', 'nextafter',
           'not_equal', 'pow', 'remainder', 'subtract', 'max',
           'min', 'argmin', 'argmax', 'clip', 'unstack', 'cumulative_sum', 'cumulative_prod', 'sort',
           'argsort', 'prod', 'sum', 'any', 'all', 'mean', 'std', 'var', 'concat',
           'squeeze', 'broadcast_to', 'flip', 'roll', 'nonzero', 'where', 'reshape',
           'arange', 'eye', 'linspace', 'full', 'ones', 'zeros', 'empty',
           'tril', 'triu', 'expand_dims', 'astype', 'broadcast_arrays',
           'UniqueAllResult', 'UniqueCountsResult', 'UniqueInverseResult',
           'unique_all', 'unique_counts', 'unique_inverse', 'unique_values',
           'matmul', 'matrix_transpose', 'vecdot', 'tensordot', 'isdtype',
           'take', 'take_along_axis', 'sign', 'finfo', 'iinfo', 'repeat', 'meshgrid', 'isin', 'searchsorted']
