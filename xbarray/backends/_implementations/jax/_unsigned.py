"""Keep large Python integer literals out of JAX's signed scalar conversion."""
from functools import wraps

import jax
import jax.numpy as jnp


def _unsigned_scalar(value, other):
    # Check only Python literals and dtype metadata; an array (including a
    # tracer) already carries a dtype and never needs to be inspected here.
    if type(value) is int and value >= 1 << (63 if jax.config.x64_enabled else 31):
        dtype = getattr(other, "dtype", None)
        if dtype is not None and dtype.kind == "u" and value < 1 << (8 * dtype.itemsize):
            return jnp.asarray(value, dtype=dtype)
    return value


def unsigned_searchsorted(native):
    @wraps(native)
    def searchsorted(x1, x2, /, **kwargs):
        return native(x1, _unsigned_scalar(x2, x1), **kwargs)

    return searchsorted


def unsigned_isin(native):
    @wraps(native)
    def isin(x1, x2, /, **kwargs):
        return native(_unsigned_scalar(x1, x2), _unsigned_scalar(x2, x1), **kwargs)

    return isin
