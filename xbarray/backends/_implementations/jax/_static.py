"""JAX corrections and static-shape extensions."""
import jax.numpy as _jnp

from .._array_api._info import FInfo


def repeat(x, repeats, /, *, axis=None, output_size=None, **kwargs):
    """Repeat elements. Under jit, output_size must be static and match the total."""
    if output_size is not None:
        if "total_repeat_length" in kwargs:
            raise TypeError("specify only output_size or total_repeat_length")
        kwargs["total_repeat_length"] = output_size
    return _jnp.repeat(x, repeats, axis=axis, **kwargs)


def sign(x, /):
    # JAX preserves -0; the standard requires +0 for real and complex zeros.
    out = _jnp.sign(x)
    if _jnp.issubdtype(out.dtype, _jnp.inexact):
        return _jnp.where(x == 0, _jnp.zeros((), dtype=out.dtype), out)
    return out


def cumulative_prod(x, /, *, axis=None, dtype=None, include_initial=False):
    # jnp.cumulative_prod (unlike cumprod) skips integer promotion.
    if dtype is None and _jnp.issubdtype(x.dtype, _jnp.integer):
        default = _jnp.result_type(int)
        if x.dtype.itemsize < default.itemsize:
            dtype = f"{'u' if x.dtype.kind == 'u' else ''}int{default.itemsize * 8}"
    return _jnp.cumulative_prod(x, axis=axis, dtype=dtype, include_initial=include_initial)


def finfo(type_, /):
    info = _jnp.finfo(getattr(type_, "dtype", type_) if isinstance(type_, _jnp.ndarray) else type_)
    return FInfo(int(info.bits), float(info.eps), float(info.max), float(info.min),
                 float(info.smallest_normal), info.dtype, float(info.resolution))
