import sys as _sys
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
            # mock.patch (or delattr) can remove the package attribute while
            # leaving its submodule imported. Reuse it rather than recursing.
            module = _sys.modules.get(f"{__name__}.{name}")
            spec = getattr(module, "__spec__", None)
            if module is not None and not getattr(spec, "_initializing", False):
                return module
            try:
                return utils._load_backend(name)
            except ImportError as exc:
                raise AttributeError(f"module {__name__!r} has no attribute {name!r}") from exc
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__():
    return sorted({*globals(), *utils._BACKENDS})
