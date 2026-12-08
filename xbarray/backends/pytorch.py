from typing import TYPE_CHECKING

from ._cls_base import ComputeBackendImplCls
from ._implementations import pytorch as pytorch_impl

if TYPE_CHECKING:
    from .base import ComputeBackend

    # Runtime class object populated from the backend namespace below.
    PyTorchComputeBackend: ComputeBackend[pytorch_impl.ARRAY_TYPE, pytorch_impl.DEVICE_TYPE, pytorch_impl.DTYPE_TYPE, pytorch_impl.RNG_TYPE]
else:
    class PyTorchComputeBackend(metaclass=ComputeBackendImplCls[pytorch_impl.ARRAY_TYPE, pytorch_impl.DEVICE_TYPE, pytorch_impl.DTYPE_TYPE, pytorch_impl.RNG_TYPE]):
        def __init__(self):
            raise RuntimeError("PyTorchComputeBackend is not meant to be instantiated. Use its static methods directly.")

        ARRAY_TYPE = pytorch_impl.ARRAY_TYPE
        DTYPE_TYPE = pytorch_impl.DTYPE_TYPE
        DEVICE_TYPE = pytorch_impl.DEVICE_TYPE
        RNG_TYPE = pytorch_impl.RNG_TYPE

    for name in dir(pytorch_impl):
        if not name.startswith('_') or name in [
            '__array_namespace_info__',
            '__array_api_version__',
        ]:
            try:
                setattr(PyTorchComputeBackend, name, getattr(pytorch_impl, name))
            except AttributeError:
                pass


__all__ = [
    'PyTorchComputeBackend',
]
