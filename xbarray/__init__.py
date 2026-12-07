from . import backends
from .backends import *


def __getattr__(name):
    # Preserve access such as xbarray.numpy after a plain import xbarray.
    if name in ("numpy", "pytorch", "jax"):
        return getattr(backends, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
