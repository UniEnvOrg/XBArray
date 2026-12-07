import sys
from typing import TYPE_CHECKING

from .base import ComputeBackend, BArrayType, BDeviceType, BDtypeType, BRNGType

if TYPE_CHECKING:
    import jax as jax
    import numpy as np
    import torch as torch

    from .jax import JaxComputeBackend as JaxComputeBackend
    from .numpy import NumpyComputeBackend as NumpyComputeBackend
    from .pytorch import PyTorchComputeBackend as PyTorchComputeBackend

__all__ = [
    'get_backend_from_tensor',
]

# Preserve the original detection order. Framework and array type names let us
# check sys.modules without importing any framework just to identify an array.
_BACKENDS = {
    "pytorch": ("torch", "Tensor", "PyTorchComputeBackend"),
    "numpy": ("numpy", "ndarray", "NumpyComputeBackend"),
    "jax": ("jax", "Array", "JaxComputeBackend"),
}
_BACKEND_BY_TYPE = {}
_IMPORT_ERRORS = {}
_LEGACY_NAMES = {
    "torch": "pytorch",
    "PyTorchComputeBackend": "pytorch",
    "np": "numpy",
    "NumpyComputeBackend": "numpy",
    "jax": "jax",
    "JaxComputeBackend": "jax",
}


def _load_backend(name):
    if name not in _IMPORT_ERRORS:
        try:
            # Static imports also work inside torch.compile, and wait for the
            # import lock if another thread is still initializing the backend.
            if name == "pytorch":
                import xbarray.backends.pytorch as module
            elif name == "numpy":
                import xbarray.backends.numpy as module
            else:
                assert name == "jax"
                import xbarray.backends.jax as module
            return module
        except Exception as exc:
            _IMPORT_ERRORS.setdefault(name, exc.with_traceback(None))
    raise ImportError(f"Cannot load the {name} backend") from _IMPORT_ERRORS[name]


def get_backend_from_tensor(tensor : BArrayType) -> ComputeBackend[BArrayType, BDeviceType, BDtypeType, BRNGType]:
    tensor_type = type(tensor)
    backend = _BACKEND_BY_TYPE.get(tensor_type)
    if backend is not None:
        return backend

    error = None
    for name, (framework, array_type, backend_class) in _BACKENDS.items():
        cls = getattr(sys.modules.get(framework), array_type, None)
        if isinstance(cls, type) and isinstance(tensor, cls):
            try:
                backend = getattr(_load_backend(name), backend_class)
            except ImportError as exc:
                error = exc.__cause__
                continue
            # Don't cache proxy objects which only impersonate the array type
            # via an instance-specific __class__ attribute.
            if issubclass(tensor_type, cls):
                _BACKEND_BY_TYPE[tensor_type] = backend
            return backend
    raise ValueError(f"Unsupported tensor type: {type(tensor)}") from error


if not TYPE_CHECKING:
    def __getattr__(name):
        backend_name = _LEGACY_NAMES.get(name)
        if backend_name is None:
            raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
        try:
            module = _load_backend(backend_name)
        except ImportError:
            return None
        framework, _, backend_class = _BACKENDS[backend_name]
        return getattr(module, backend_class) if name == backend_class else sys.modules[framework]


def __dir__():
    return sorted({*globals(), *_LEGACY_NAMES})
