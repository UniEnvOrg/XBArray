"""Vectorized conditional elementwise evaluation on Torch."""
import array_api_extra as _extra
import torch

from . import compat_module as _namespace

from ._aliases import _fill_scalar, result_type, where


def apply_where(cond, args, f1, f2=None, /, *, fill_value=None, kwargs=None, xp=None):
    """Evaluate both branches over full arrays, then select with ``where``.

    Functions must be elementwise. An undefined value in an unselected branch
    can still affect the gradient, even when the selected forward value is finite.
    """
    if not isinstance(cond, torch.Tensor) or (xp is not None and xp is not _namespace):
        return _extra.apply_where(cond, args, f1, f2, fill_value=fill_value, kwargs=kwargs, xp=xp)
    if (f2 is None) == (fill_value is None):
        raise TypeError("Exactly one of `fill_value` or `f2` must be given")
    args = args if isinstance(args, tuple) else (args,)
    kwargs = {} if kwargs is None else kwargs
    n = len(args)
    if isinstance(fill_value, torch.Tensor):
        cond, fill_value, *arrays = torch.broadcast_tensors(cond, fill_value, *args, *kwargs.values())
    else:
        cond, *arrays = torch.broadcast_tensors(cond, *args, *kwargs.values())
    kwargs = dict(zip(kwargs, arrays[n:]))
    a = f1(*arrays[:n], **kwargs)
    b = f2(*arrays[:n], **kwargs) if f2 is not None else fill_value
    dtype = result_type(a.dtype, b.dtype if isinstance(b, torch.Tensor) else b)
    if not isinstance(b, torch.Tensor):
        b = _fill_scalar(b, dtype, a.device)
    return where(cond, a.to(dtype), b.to(dtype))
