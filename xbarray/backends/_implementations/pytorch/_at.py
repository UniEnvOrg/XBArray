"""Torch indexed updates without materializing compressed boolean masks."""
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
        if isinstance(idx, torch.Tensor):
            scalar = not isinstance(y, torch.Tensor) or y.ndim == 0
            if idx.dtype == torch.bool:
                if idx.ndim <= x.ndim and idx.shape == x.shape[:idx.ndim] and scalar:
                    # A prefix mask selects whole trailing slices. Expand it
                    # without materializing the data-dependent row indices.
                    mask = idx.reshape(idx.shape + (1,) * (x.ndim - idx.ndim))
                    if op == "set" and not isinstance(y, torch.Tensor):
                        return x.masked_fill_(mask, y)
                    return x.copy_(_xp.where(mask, y if op == "set" else _value(op, x, y), x))
            elif idx.dtype in (torch.int32, torch.int64) and idx.ndim <= 1:
                # Indexing with a 0-D CUDA tensor reads its value on the host.
                # Use the same device kernels as for a 1-D index instead.
                i = idx.reshape(-1).to(torch.int64)
                if op == "set" and not isinstance(y, torch.Tensor):
                    return x.index_fill_(0, i, y)
                if idx.ndim == 0 or op == "set":
                    i = torch.where(i < 0, i + x.shape[0], i)
                    if op == "set":
                        shape = (i.shape[0], *x.shape[1:])
                        value = y.expand(shape)
                    else:
                        value = _value(op, x.index_select(0, i).squeeze(0), y).unsqueeze(0)
                    return x.index_copy_(0, i, value)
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
