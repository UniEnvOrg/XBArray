"""Fixed-size indexing extensions for the NumPy namespace."""
from array_api_compat import numpy as _np

from .._array_api._info import FInfo


def nonzero(x, /, *, size=None, fill_value=0, **kwargs):
    """Nonzero coordinates, optionally truncated or padded to a static size."""
    indices = _np.nonzero(x, **kwargs)
    if size is None:
        return indices
    if size < 0:
        raise ValueError("nonzero size must be non-negative")
    if size <= indices[0].size:
        return tuple(i[:size] for i in indices)
    pad = size - indices[0].size
    return tuple(_np.pad(i, (0, pad), constant_values=fill_value) for i in indices)


def repeat(x, repeats, /, *, axis=None, output_size=None):
    """Repeat elements; output_size, if given, must match the output length."""
    out = _np.repeat(x, repeats, axis=axis)
    if output_size is not None and out.shape[axis if axis is not None else 0] != output_size:
        raise ValueError("output_size must match the total number of repeats")
    return out


def finfo(type_, /):
    info = _np.finfo(getattr(type_, "dtype", type_) if isinstance(type_, _np.ndarray) else type_)
    return FInfo(int(info.bits), float(info.eps), float(info.max), float(info.min),
                 float(info.smallest_normal), info.dtype, float(info.resolution))
