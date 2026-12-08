from typing import TYPE_CHECKING

from ._cls_base import ComputeBackendImplCls
from ._implementations import jax as jax_impl

if TYPE_CHECKING:
    from array_api_typing.typing_2025_12._api_fft_typing import ArrayAPIFFTNamespace
    from array_api_typing.typing_2025_12._api_linalg_typing import ArrayAPILinalgNamespace
    from .base import RNGBackend

    # JAX inspection includes the uncommitted device alongside concrete devices.
    _JaxDevice = jax_impl.DEVICE_TYPE | None

    class _JaxComputeBackendMeta(ComputeBackendImplCls[jax_impl.ARRAY_TYPE, _JaxDevice, jax_impl.DTYPE_TYPE, jax_impl.RNG_TYPE]):
        bool: jax_impl.DTYPE_TYPE
        int8: jax_impl.DTYPE_TYPE
        int16: jax_impl.DTYPE_TYPE
        int32: jax_impl.DTYPE_TYPE
        int64: jax_impl.DTYPE_TYPE
        uint8: jax_impl.DTYPE_TYPE
        uint16: jax_impl.DTYPE_TYPE
        uint32: jax_impl.DTYPE_TYPE
        uint64: jax_impl.DTYPE_TYPE
        float32: jax_impl.DTYPE_TYPE
        float64: jax_impl.DTYPE_TYPE
        complex64: jax_impl.DTYPE_TYPE
        complex128: jax_impl.DTYPE_TYPE
        fft: ArrayAPIFFTNamespace[jax_impl.ARRAY_TYPE, _JaxDevice, jax_impl.DTYPE_TYPE]
        linalg: ArrayAPILinalgNamespace[jax_impl.ARRAY_TYPE, _JaxDevice, jax_impl.DTYPE_TYPE]
        random: RNGBackend[jax_impl.ARRAY_TYPE, _JaxDevice, jax_impl.DTYPE_TYPE, jax_impl.RNG_TYPE]
else:
    _JaxComputeBackendMeta = ComputeBackendImplCls[jax_impl.ARRAY_TYPE, jax_impl.DEVICE_TYPE, jax_impl.DTYPE_TYPE, jax_impl.RNG_TYPE]


class JaxComputeBackend(metaclass=_JaxComputeBackendMeta):
    def __init__(self):
        raise RuntimeError("JaxComputeBackend is not meant to be instantiated. Use its static methods directly.")

    ARRAY_TYPE = jax_impl.ARRAY_TYPE
    DTYPE_TYPE = jax_impl.DTYPE_TYPE
    DEVICE_TYPE = jax_impl.DEVICE_TYPE
    RNG_TYPE = jax_impl.RNG_TYPE

for name in dir(jax_impl):
    if not name.startswith('_') or name in [
        '__array_namespace_info__',
        '__array_api_version__',
    ]:
        setattr(JaxComputeBackend, name, getattr(jax_impl, name))

__all__ = [
    'JaxComputeBackend',
]