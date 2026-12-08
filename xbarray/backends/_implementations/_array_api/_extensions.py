"""Keep the 1.1 helper extensions alongside the standard call forms."""
from functools import partial
from math import isnan

import array_api_extra as _extra
from array_api_compat import is_jax_namespace, is_torch_namespace

_UNSET = object()


def _expand_dims(native, namespace):
    def expand_dims(x, /, axis=0, *, xp=None):
        """Insert new dimensions, at axis 0 by default."""
        if hasattr(x, "ndim"):
            axes = axis if isinstance(axis, (tuple, list)) else (axis,)
            rank = x.ndim + len(axes)
            if any(a < -rank or a >= rank for a in axes):
                raise IndexError(f"axis out of bounds for expanded rank {rank}")
        expand = native if xp is None or xp is namespace else xp.expand_dims
        return expand(x, axis=axis)

    return expand_dims


def _is_torch(namespace):
    return is_torch_namespace(namespace) or getattr(namespace, "simplified_name", None) == "pytorch"


def _searchsorted(native, namespace):
    batch_fallback = not _is_torch(namespace)
    normalize_indices = is_jax_namespace(namespace)

    def searchsorted(x1, x2, /, *, side="left", sorter=None, xp=_UNSET, **kwargs):
        """Find insertion indices, also supporting batched array inputs."""
        if sorter is None and not kwargs:
            if xp is not _UNSET and xp is not namespace:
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
        if xp is not _UNSET and xp is not namespace:
            return _extra.isin(x1, x2, invert=invert, assume_unique=assume_unique, kind=kind, xp=xp)
        if kind is not None and not _is_torch(namespace):
            return _extra.isin(x1, x2, invert=invert, assume_unique=assume_unique, kind=kind, xp=namespace)
        return native(x1, x2, invert=invert, assume_unique=assume_unique, **kwargs)

    return isin


def _unknown_dim(dim):
    return dim is None or (isinstance(dim, float) and isnan(dim))


def _broadcast_shapes(native, namespace):
    def broadcast_shapes(*shapes, xp=None):
        """Return the common broadcast shape, allowing unknown dimensions."""
        if not any(_unknown_dim(dim) for shape in shapes for dim in shape):
            broadcast = native if xp is None or xp is namespace else xp.broadcast_shapes
            try:
                return broadcast(*shapes)
            except RuntimeError as exc:
                # torch.broadcast_shapes reports incompatible dimensions as
                # RuntimeError; the Array API recommends ValueError.
                if not _is_torch(namespace):
                    raise
                raise ValueError(str(exc)) from exc
        # Unknown dimensions are an optional Array API extension. Match the
        # old helper without its deprecated, graph-breaking warning path.
        rank = max(map(len, shapes))
        result = []
        for offset in range(-rank, 0):
            size, unknown = 1, False
            for shape in shapes:
                dim = shape[offset] if offset >= -len(shape) else 1
                if _unknown_dim(dim):
                    unknown = True
                elif dim != 1:
                    if size != 1 and size != dim:
                        raise ValueError(f"shapes cannot be broadcast together: {shapes}")
                    size = dim
            result.append(None if unknown else size)
        return tuple(result)

    return broadcast_shapes


def keep_extensions(namespace, xp):
    """Wrap only names already supplied by the standard namespace."""
    wrappers = {
        "expand_dims": partial(_expand_dims, namespace=xp),
        "searchsorted": partial(_searchsorted, namespace=xp),
        "isin": partial(_isin, namespace=xp),
        "broadcast_shapes": partial(_broadcast_shapes, namespace=xp),
    }
    for name, wrap in wrappers.items():
        if name in namespace:
            namespace[name] = wrap(namespace[name])
