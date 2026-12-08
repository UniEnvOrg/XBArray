"""Keep the 1.1 helper extensions alongside the standard call forms."""
from functools import partial

import array_api_extra as _extra
from array_api_compat import is_jax_namespace, is_torch_namespace

_UNSET = object()


def _expand_dims(native):
    def expand_dims(x, /, axis=0, *, xp=_UNSET):
        """Insert new dimensions, at axis 0 by default."""
        if xp is not _UNSET:
            return _extra.expand_dims(x, axis=axis, xp=xp)
        if hasattr(x, "ndim"):
            axes = axis if isinstance(axis, (tuple, list)) else (axis,)
            rank = x.ndim + len(axes)
            if any(a < -rank or a >= rank for a in axes):
                raise IndexError(f"axis out of bounds for expanded rank {rank}")
        return native(x, axis=axis)

    return expand_dims


def _searchsorted(native, namespace):
    batch_fallback = not is_torch_namespace(namespace)
    normalize_indices = is_jax_namespace(namespace)

    def searchsorted(x1, x2, /, *, side="left", sorter=None, xp=_UNSET, **kwargs):
        """Find insertion indices, also supporting batched array inputs."""
        if sorter is None and not kwargs:
            if xp is not _UNSET:
                return _extra.searchsorted(x1, x2, side=side, xp=xp)
            if batch_fallback and getattr(x1, "ndim", 0) > 1:
                return _extra.searchsorted(x1, x2, side=side, xp=namespace)

        out = native(x1, x2, side=side, sorter=sorter, **kwargs)
        if normalize_indices:
            dtype = namespace.__array_namespace_info__().default_dtypes()["indexing"]
            out = namespace.astype(out, dtype, copy=False)
        return out

    return searchsorted


def _isin(native, namespace):
    def isin(x1, x2, /, *, invert=False, assume_unique=False, kind=None, xp=_UNSET, **kwargs):
        """Check membership, with the helper's optional kind and xp arguments."""
        if kind is not None or xp is not _UNSET:
            return _extra.isin(x1, x2, invert=invert, assume_unique=assume_unique,
                               kind=kind, xp=namespace if xp is _UNSET else xp)
        return native(x1, x2, invert=invert, assume_unique=assume_unique, **kwargs)

    return isin


def _broadcast_shapes(native):
    def broadcast_shapes(*shapes, xp=None):
        """Return the common broadcast shape, allowing unknown dimensions."""
        if xp is not None or any(dim is None or isinstance(dim, float) for shape in shapes for dim in shape):
            return _extra.broadcast_shapes(*shapes, xp=xp)
        return native(*shapes)

    return broadcast_shapes


def keep_extensions(namespace, xp):
    """Wrap only names already supplied by the standard namespace."""
    wrappers = {
        "expand_dims": _expand_dims,
        "searchsorted": partial(_searchsorted, namespace=xp),
        "isin": partial(_isin, namespace=xp),
        "broadcast_shapes": _broadcast_shapes,
    }
    for name, wrap in wrappers.items():
        if name in namespace:
            namespace[name] = wrap(namespace[name])
