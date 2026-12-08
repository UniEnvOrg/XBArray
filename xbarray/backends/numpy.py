from typing import TYPE_CHECKING, Any

from ._cls_base import ComputeBackendImplCls
from ._implementations import numpy as numpy_impl

if TYPE_CHECKING:
    from array_api_typing.typing_2025_12._api_fft_typing import ArrayAPIFFTNamespace
    from array_api_typing.typing_2025_12._api_linalg_typing import ArrayAPILinalgNamespace
    from .base import RNGBackend

    class _NumpyComputeBackendMeta(ComputeBackendImplCls[numpy_impl.ARRAY_TYPE, numpy_impl.DEVICE_TYPE, numpy_impl.DTYPE_TYPE, numpy_impl.RNG_TYPE]):
        bool: numpy_impl.DTYPE_TYPE
        int8: numpy_impl.DTYPE_TYPE
        int16: numpy_impl.DTYPE_TYPE
        int32: numpy_impl.DTYPE_TYPE
        int64: numpy_impl.DTYPE_TYPE
        uint8: numpy_impl.DTYPE_TYPE
        uint16: numpy_impl.DTYPE_TYPE
        uint32: numpy_impl.DTYPE_TYPE
        uint64: numpy_impl.DTYPE_TYPE
        float32: numpy_impl.DTYPE_TYPE
        float64: numpy_impl.DTYPE_TYPE
        complex64: numpy_impl.DTYPE_TYPE
        complex128: numpy_impl.DTYPE_TYPE
        fft: ArrayAPIFFTNamespace[numpy_impl.ARRAY_TYPE, numpy_impl.DEVICE_TYPE, numpy_impl.DTYPE_TYPE]
        linalg: ArrayAPILinalgNamespace[numpy_impl.ARRAY_TYPE, numpy_impl.DEVICE_TYPE, numpy_impl.DTYPE_TYPE]
        random: RNGBackend[numpy_impl.ARRAY_TYPE, numpy_impl.DEVICE_TYPE, numpy_impl.DTYPE_TYPE, numpy_impl.RNG_TYPE]
else:
    _NumpyComputeBackendMeta = ComputeBackendImplCls[numpy_impl.ARRAY_TYPE, numpy_impl.DEVICE_TYPE, numpy_impl.DTYPE_TYPE, numpy_impl.RNG_TYPE]


class NumpyComputeBackend(metaclass=_NumpyComputeBackendMeta):
    def __init__(self):
        raise RuntimeError("NumpyComputeBackend is not meant to be instantiated. Use its static methods directly.")

    ARRAY_TYPE = numpy_impl.ARRAY_TYPE
    DTYPE_TYPE = numpy_impl.DTYPE_TYPE
    if TYPE_CHECKING:
        DEVICE_TYPE: type[Any]
    else:
        DEVICE_TYPE = numpy_impl.DEVICE_TYPE
    RNG_TYPE = numpy_impl.RNG_TYPE

for name in dir(numpy_impl):
    if not name.startswith('_') or name in [
        '__array_namespace_info__',
        '__array_api_version__',
    ]:
        setattr(NumpyComputeBackend, name, getattr(numpy_impl, name))

__all__ = [
    'NumpyComputeBackend',
]