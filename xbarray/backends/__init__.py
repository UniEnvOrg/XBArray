from importlib import import_module as _import_module

from . import base, utils
from .base import *
from .utils import *

# Keep wildcard imports backend-neutral; named access loads the backend.
__all__ = ["base", "utils", *base.__all__, *utils.__all__]


def __getattr__(name):
    if name in ("numpy", "pytorch", "jax"):
        return _import_module(f".{name}", __name__)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
