"""Torch indexed updates without host reads for fixed-shape indices."""
from operator import iadd, imul, ipow, isub, itruediv

import array_api_extra as _extra
import torch

from . import _aliases as _xp, compat_module as _namespace

_UNSET = object()
_INPLACE = {"add": iadd, "subtract": isub, "multiply": imul, "divide": itruediv, "power": ipow}
_OPS = {"min": _xp.minimum, "max": _xp.maximum}


def _value(op, x, y):
    if op in _INPLACE:
        # In-place arithmetic rejects unsafe coercions (e.g. int += float).
        # Compute on a temporary to preserve those rules, including when
        # where evaluates unselected elements.
        return _INPLACE[op](x.clone(), y)
    return _OPS[op](x, y).to(x.dtype)


_FULL = slice(None)


def _full_slice(i):
    return isinstance(i, slice) and i == _FULL


def _index_tensor(i):
    return isinstance(i, torch.Tensor) and i.dtype in (torch.int32, torch.int64)


def _scalar_index_view(x, idx):
    """Select the basic parts of a tuple, leaving its device scalar axis intact."""
    count = sum(i is not None and i is not Ellipsis for i in idx)
    before = []
    after = []
    parts = before
    index = None
    ellipsis = False
    for i in idx:
        if i is Ellipsis and not ellipsis:
            parts.extend([_FULL] * (x.ndim - count))
            ellipsis = True
        elif i is None or isinstance(i, slice) or type(i) is int:
            parts.append(i)
        elif index is None and _index_tensor(i) and i.ndim == 0:
            index = i
            parts = after
        else:
            return None
    if index is not None and count <= x.ndim:
        axis = sum(type(i) is not int for i in before)
        return x[(*before, _FULL, *after)], axis, index
    return None


def _assignment_value(value, rank):
    # Tensor.__setitem__ ignores extra leading singleton dimensions. An
    # ordinary expand only allows adding dimensions, not removing these.
    while value.ndim > rank and value.shape[0] == 1:
        value = value.squeeze(0)
    return value


def _device_scalar(value, device):
    if value.ndim != 0 or value.device.type != "cpu" or device.type != "cuda":
        return value
    if value.dtype.is_complex:
        # Arithmetic staging can alter the two components (signed zero, Inf).
        # A pinned scalar copy preserves the bits and never waits on the GPU.
        # Allocate explicitly: Tensor.pin_memory() is not fake-tensor traceable.
        return torch.empty_like(value, pin_memory=True).copy_(value).to(device, non_blocking=True)
    # TensorIterator passes ordinary host scalars to the kernel by value,
    # avoiding a pageable transfer (not allowed during CUDA capture).
    zero = torch.zeros((), dtype=value.dtype, device=device)
    # Subtraction preserves floating signed zero, unlike adding zero.
    return torch.bitwise_or(value, zero) if value.dtype == torch.bool else torch.sub(value, zero)


def _index_update(x, axis, index, op, y):
    i = _device_scalar(index, x.device).reshape(-1).to(torch.int64)
    if op == "set" and not isinstance(y, torch.Tensor):
        x.index_fill_(axis, i, y)
        return
    i = torch.where(i < 0, i + x.shape[axis], i)
    if op == "set":
        if index.ndim == 0:
            shape = (*x.shape[:axis], *x.shape[axis + 1:])
            value = _assignment_value(y, len(shape)).expand(shape).unsqueeze(axis)
        else:
            value = _assignment_value(y, x.ndim).expand(i.shape[0], *x.shape[1:])
    else:
        value = _value(op, x.index_select(axis, i).squeeze(axis), y).unsqueeze(axis)
    x.index_copy_(axis, i, value)


def _masked_update(x, mask, op, y):
    if op == "set" and not isinstance(y, torch.Tensor):
        x.masked_fill_(mask, y)
        return
    # A zero-stride dimension has shared storage. For a scalar update all
    # selected aliases get the same value; update that storage only once.
    for axis, stride in enumerate(x.stride()):
        if stride == 0 and x.shape[axis] > 1:
            x = x.narrow(axis, 0, 1)
            if mask.shape[axis] != 1:
                mask = mask.any(dim=axis, keepdim=True)
    if op == "set":
        value = y
    else:
        # Mask the operands as well as the result: 0 * NaN in a backward
        # kernel otherwise leaks a gradient from the inactive branch (e.g. pow).
        one = torch.ones((), dtype=x.dtype, device=x.device)
        base = _xp.where(mask, x, one)
        if isinstance(y, torch.Tensor) or (op in ("divide", "power") and (x.dtype.is_floating_point or x.dtype.is_complex)):
            y = _xp.where(mask, y, one)
        value = _value(op, base, y)
    x.copy_(_xp.where(mask, value, x))


class at:
    """Update a Torch array at an index, cloning it only when ``copy=True``."""

    __slots__ = ("_x", "_idx")

    def __init__(self, x, idx=_UNSET, /):
        self._x = x
        self._idx = idx

    def __getitem__(self, idx, /):
        if self._idx is not _UNSET:
            raise ValueError("Index has already been set")
        return type(self)(self._x, idx)

    def _update(self, op, y, /, copy=None, xp=None):
        x, idx = self._x, self._idx
        if idx is _UNSET:
            raise ValueError("Index has not been set")
        if copy not in (None, True, False):
            raise ValueError("copy must be True, False, or None")
        if not isinstance(x, torch.Tensor) or (xp is not None and xp is not _namespace):
            return getattr(_extra.at(x, idx), op)(y, copy=copy, xp=xp)
        if isinstance(y, torch.Tensor):
            y = y.to(x.dtype)
            if y.ndim == 0 and y.device.type == "cpu" and x.device.type == "cuda":
                if y.dtype in _xp._WIDE_UINT:
                    y = _device_scalar(_xp._signed_storage(y), x.device).view(x.dtype)
                else:
                    y = _device_scalar(y, x.device)
        elif op in _OPS:
            # xpx casts scalar min/max operands to x.dtype before comparing;
            # advanced assignments otherwise reject a promoted result.
            y = _xp._fill_scalar(y, x.dtype, x.device)
        if copy:
            x = x.clone()
        if op == "set" and x.dtype in _xp._WIDE_UINT:
            # Index kernels lack wider unsigned types. Reinterpret same-width
            # storage on both sides; no conversion can lose the high bit.
            if not isinstance(y, torch.Tensor):
                y = _xp._fill_scalar(y, x.dtype, x.device)
            # Delegate the static index handling with signed storage, then
            # return the original view (and preserve identity for copy=False).
            at(_xp._signed_storage(x), idx).set(_xp._signed_storage(y), copy=False)
            return x
        if isinstance(idx, tuple) and idx:
            if isinstance(idx[0], torch.Tensor) and idx[0].dtype == torch.bool and all(_full_slice(i) for i in idx[1:]):
                idx = idx[0]
            else:
                view = _scalar_index_view(x, idx)
                if view is not None:
                    _index_update(*view, op, y)
                    return x
        if isinstance(idx, torch.Tensor):
            if idx.dtype == torch.bool and idx.ndim <= x.ndim and idx.shape == x.shape[:idx.ndim]:
                rank = x.ndim - idx.ndim + 1
                if isinstance(y, torch.Tensor):
                    if op == "set":
                        y = _assignment_value(y, rank)
                    if y.numel() == 1 and y.ndim <= rank:
                        y = y.reshape(())
                if not isinstance(y, torch.Tensor) or y.ndim == 0:
                    idx = _device_scalar(idx, x.device)
                    mask = idx.reshape(idx.shape + (1,) * (x.ndim - idx.ndim))
                    _masked_update(x, mask, op, y)
                    return x
                if idx.ndim:
                    # Compact once: both validation of the compressed RHS
                    # shape and arithmetic on selected values use these indices.
                    indices = idx.nonzero(as_tuple=True)
                    if op == "set":
                        y = y.expand(indices[0].shape[0], *x.shape[idx.ndim:])
                    else:
                        y = _value(op, x[indices], y)
                    x.index_put_(indices, y)
                    return x
            if _index_tensor(idx) and (idx.ndim == 0 or (idx.ndim == 1 and op == "set")):
                _index_update(x, 0, idx, op, y)
                return x
        if op == "set":
            # Scalar assignment to a basic slice uses fill_. Advanced indices
            # require one device scalar; ordinary torch assignment would copy
            # a host scalar to the device before calling index_put_.
            basic = (int, slice, type(None), type(Ellipsis))
            parts = idx if isinstance(idx, tuple) else (idx,)
            if not isinstance(y, torch.Tensor) and isinstance(y, _xp._py_scalars):
                if all(isinstance(i, basic) and not isinstance(i, bool) for i in parts):
                    x[idx].fill_(y)
                    return x
                y = _xp.asarray(y, dtype=x.dtype, device=x.device)
            x[idx] = y
        else:
            selected = x[idx]
            x[idx] = _INPLACE[op](selected, y) if op in _INPLACE else _OPS[op](selected, y)
        return x

    def set(self, value, /, copy=None, xp=None):
        return self._update("set", value, copy, xp)

    def add(self, value, /, copy=None, xp=None):
        return self._update("add", value, copy, xp)

    def subtract(self, value, /, copy=None, xp=None):
        return self._update("subtract", value, copy, xp)

    def multiply(self, value, /, copy=None, xp=None):
        return self._update("multiply", value, copy, xp)

    def divide(self, value, /, copy=None, xp=None):
        return self._update("divide", value, copy, xp)

    def power(self, value, /, copy=None, xp=None):
        return self._update("power", value, copy, xp)

    def min(self, value, /, copy=None, xp=None):
        return self._update("min", value, copy, xp)

    def max(self, value, /, copy=None, xp=None):
        return self._update("max", value, copy, xp)
