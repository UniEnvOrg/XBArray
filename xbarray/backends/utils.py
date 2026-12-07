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
# Bound strong references to user-defined array subclasses.
_MAX_CACHED_TYPES = 32
_BACKEND_BY_TYPE: dict[type, ComputeBackend] = {}
_LEGACY_NAMES = {
    "torch": "pytorch",
    "PyTorchComputeBackend": "pytorch",
    "np": "numpy",
    "NumpyComputeBackend": "numpy",
    "jax": "jax",
    "JaxComputeBackend": "jax",
}


def _load_backend(name):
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
        # A temporarily absent or broken dependency must not poison later loads.
        raise ImportError(f"Cannot load the {name} backend") from exc


def get_backend_from_tensor(tensor : BArrayType) -> ComputeBackend[BArrayType, BDeviceType, BDtypeType, BRNGType]:
    # Don't let Dynamo guard a compiled graph on the eager cache's keys.
    # Checking for Dynamo first is cheap and never imports PyTorch.
    if "torch._dynamo" in sys.modules:
        try:
            compiling = sys.modules["torch.compiler"].is_dynamo_compiling()
        except (KeyError, AttributeError):  # Older PyTorch versions.
            compiler = sys.modules.get("torch.compiler") or sys.modules.get("torch._dynamo")
            is_compiling = getattr(compiler, "is_compiling", None)
            compiling = is_compiling is not None and is_compiling()
        if compiling:
            return _find_backend(tensor)

    tensor_type = type(tensor)
    try:
        backend = _BACKEND_BY_TYPE.get(tensor_type)
    except TypeError:  # The type's metaclass may make it unhashable.
        return _find_backend(tensor)
    if backend is not None:
        return backend
    return _find_backend(tensor, cache_type=tensor_type)


def _find_backend(tensor, *, cache_type=None):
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
            if cache_type is not None and issubclass(cache_type, cls):
                if len(_BACKEND_BY_TYPE) >= _MAX_CACHED_TYPES:
                    _BACKEND_BY_TYPE.clear()
                try:
                    _BACKEND_BY_TYPE[cache_type] = backend
                except TypeError:
                    pass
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
