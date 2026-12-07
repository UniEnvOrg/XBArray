from typing import TYPE_CHECKING

from . import backends
from .backends import *

__all__ = [
    "backends",
    "base",
    "utils",
    "RNGBackend",
    "ComputeBackend",
    "BArrayType",
    "BDeviceType",
    "BDtypeType",
    "BRNGType",
    "SupportsDLPack",
    "ArrayAPIArray",
    "ArrayAPIDevice",
    "ArrayAPIDType",
    "ArrayAPINamespace",
    "ArrayAPISetIndex",
    "ArrayAPIGetIndex",
    "get_backend_from_tensor",
]

if TYPE_CHECKING:
    from . import jax as jax, numpy as numpy, pytorch as pytorch
else:
    def __getattr__(name):
        # Preserve access such as xbarray.numpy after a plain import xbarray.
        if name in backends.utils._BACKENDS:
            try:
                return getattr(backends, name)
            except AttributeError as exc:
                raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *backends.utils._BACKENDS})
