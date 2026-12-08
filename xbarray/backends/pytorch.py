from typing import TYPE_CHECKING

from ._cls_base import ComputeBackendImplCls
from ._implementations import pytorch as pytorch_impl

if TYPE_CHECKING:
    from array_api_typing.typing_2025_12._api_fft_typing import ArrayAPIFFTNamespace
    from array_api_typing.typing_2025_12._api_linalg_typing import ArrayAPILinalgNamespace
    from .base import RNGBackend

    class _PyTorchComputeBackendMeta(ComputeBackendImplCls[pytorch_impl.ARRAY_TYPE, pytorch_impl.DEVICE_TYPE, pytorch_impl.DTYPE_TYPE, pytorch_impl.RNG_TYPE]):
        bool: pytorch_impl.DTYPE_TYPE
        int8: pytorch_impl.DTYPE_TYPE
        int16: pytorch_impl.DTYPE_TYPE
        int32: pytorch_impl.DTYPE_TYPE
        int64: pytorch_impl.DTYPE_TYPE
        uint8: pytorch_impl.DTYPE_TYPE
        uint16: pytorch_impl.DTYPE_TYPE
        uint32: pytorch_impl.DTYPE_TYPE
        uint64: pytorch_impl.DTYPE_TYPE
        float32: pytorch_impl.DTYPE_TYPE
        float64: pytorch_impl.DTYPE_TYPE
        complex64: pytorch_impl.DTYPE_TYPE
        complex128: pytorch_impl.DTYPE_TYPE
        fft: ArrayAPIFFTNamespace[pytorch_impl.ARRAY_TYPE, pytorch_impl.DEVICE_TYPE, pytorch_impl.DTYPE_TYPE]
        linalg: ArrayAPILinalgNamespace[pytorch_impl.ARRAY_TYPE, pytorch_impl.DEVICE_TYPE, pytorch_impl.DTYPE_TYPE]
        random: RNGBackend[pytorch_impl.ARRAY_TYPE, pytorch_impl.DEVICE_TYPE, pytorch_impl.DTYPE_TYPE, pytorch_impl.RNG_TYPE]
else:
    _PyTorchComputeBackendMeta = ComputeBackendImplCls[pytorch_impl.ARRAY_TYPE, pytorch_impl.DEVICE_TYPE, pytorch_impl.DTYPE_TYPE, pytorch_impl.RNG_TYPE]


class PyTorchComputeBackend(metaclass=_PyTorchComputeBackendMeta):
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