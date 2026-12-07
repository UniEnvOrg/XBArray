from importlib import import_module
import sys

from .base import ComputeBackend, BArrayType, BDeviceType, BDtypeType, BRNGType

__all__ = [
    'get_backend_from_tensor',
]

_BACKENDS = (
    ("torch", "Tensor", ".pytorch", "PyTorchComputeBackend"),
    ("numpy", "ndarray", ".numpy", "NumpyComputeBackend"),
    ("jax", "Array", ".jax", "JaxComputeBackend"),
)


def get_backend_from_tensor(tensor : BArrayType) -> ComputeBackend[BArrayType, BDeviceType, BDtypeType, BRNGType]:
    # An array can only exist once its framework is loaded. Use isinstance so
    # that subclasses defined outside the framework still select its backend.
    for framework, array_type, module, backend in _BACKENDS:
        if isinstance(tensor, getattr(sys.modules.get(framework), array_type, ())):
            try:
                return getattr(import_module(module, __package__), backend)
            except Exception:
                # Keep treating a broken backend import as unavailable, even
                # when the framework itself imported successfully.
                continue
    raise ValueError(f"Unsupported tensor type: {type(tensor)}")
