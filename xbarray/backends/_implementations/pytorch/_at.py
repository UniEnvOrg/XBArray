"""Torch indexed updates without materializing compressed boolean masks."""
from operator import iadd, imul, ipow, isub, itruediv

import array_api_extra as _extra
import torch

from . import _aliases as _xp

_UNSET = object()
_INPLACE = {"add": iadd, "subtract": isub, "multiply": imul, "divide": itruediv, "power": ipow}
_OPS = {"add": _xp.add, "subtract": _xp.subtract, "multiply": _xp.multiply,
        "divide": _xp.divide, "power": _xp.pow, "min": _xp.minimum, "max": _xp.maximum}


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
        if not isinstance(x, torch.Tensor):
            return getattr(_extra.at(x, idx), op)(y, copy=copy, xp=xp)
        if isinstance(y, torch.Tensor):
            y = y.to(x.dtype)
        if copy:
            x = x.clone()
        if isinstance(idx, torch.Tensor):
            if idx.dtype == torch.bool and idx.shape == x.shape and (not isinstance(y, torch.Tensor) or y.ndim == 0):
                if op == "set":
                    return x.masked_fill_(idx, y) if not isinstance(y, torch.Tensor) else x.copy_(_xp.where(idx, y, x))
                if op == "divide" and not (x.dtype.is_floating_point or x.dtype.is_complex):
                    raise RuntimeError("in-place division requires a floating or complex dtype")
                return x.copy_(_xp.where(idx, _OPS[op](x, y), x))
            if idx.ndim == 1 and idx.dtype in (torch.int32, torch.int64) and op == "set" and not isinstance(y, torch.Tensor):
                return x.index_fill_(0, idx.to(torch.int64), y)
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
            f = _INPLACE.get(op, _OPS[op])
            x[idx] = f(selected, y)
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
