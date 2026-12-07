from typing import TYPE_CHECKING

from . import base, utils
from .base import *
from .utils import *

# Keep wildcard imports backend-neutral; named access loads the backend.
__all__ = [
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
        if name in utils._BACKENDS:
            try:
                return utils._load_backend(name)
            except ImportError as exc:
                raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *utils._BACKENDS})
