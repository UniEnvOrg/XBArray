"""Run with Pyright for type conformance and with Python for the bound surface."""
from typing import Any, TYPE_CHECKING
from typing_extensions import assert_type, get_protocol_members

import jax
import numpy as np
import torch
from xbarray.backends.base import ComputeBackend, RNGBackend
from xbarray.backends.jax import JaxComputeBackend
from xbarray.backends.numpy import NumpyComputeBackend
from xbarray.backends.pytorch import PyTorchComputeBackend


if TYPE_CHECKING:
    from xbarray.backends._implementations.jax import DEVICE_TYPE as JaxDevice

    class CustomBackend(NumpyComputeBackend):
        pass

    torch_class: type[PyTorchComputeBackend] = PyTorchComputeBackend
    assert_type(JaxComputeBackend.__name__, str)
    np_backend: ComputeBackend[np.ndarray, Any, np.dtype, np.random.Generator] = CustomBackend
    torch_backend: ComputeBackend[torch.Tensor, torch.device, torch.dtype, torch.Generator] = torch_class
    jax_backend: ComputeBackend[jax.Array, Any, np.dtype, jax.Array] = JaxComputeBackend

    def use(a: np.ndarray, b: torch.Tensor, c: jax.Array) -> None:
        assert_type(np_backend.linalg.eig(a).eigenvalues, np.ndarray)
        assert_type(jax_backend.searchsorted(c, 1.5), jax.Array)
        assert_type(NumpyComputeBackend.asarray([1.], dtype=NumpyComputeBackend.float32), np.ndarray)
        assert_type(PyTorchComputeBackend.asarray([1.], dtype=PyTorchComputeBackend.float32), torch.Tensor)
        assert_type(JaxComputeBackend.asarray([1.], dtype=JaxComputeBackend.float32), jax.Array)
        assert_type(torch_backend.add(torch_backend.empty_like(b), b), torch.Tensor)
        assert_type(torch_backend.expand_dims(b, (0, 2)), torch.Tensor)
        assert_type(PyTorchComputeBackend.expand_dims(b), torch.Tensor)
        assert_type(PyTorchComputeBackend.linalg.eigvals(b), torch.Tensor)
        assert_type(PyTorchComputeBackend.fft.fft(b), torch.Tensor)
        assert_type(torch_backend.isin(b, 3, invert=True), torch.Tensor)
        assert_type(torch_backend.isclose(b, b), torch.Tensor)
        assert_type(torch_backend.broadcast_shapes((float('nan'), 3), (1, 3)), tuple[int | None, ...])
        assert_type(torch_backend.nonzero(b, size=3, fill_value=-1), tuple[torch.Tensor, ...])
        assert_type(torch_backend.repeat(b, 1, output_size=3), torch.Tensor)

        jax_info = JaxComputeBackend.__array_namespace_info__()
        assert_type(jax_info.default_device(), JaxDevice | None)
        assert_type(jax_info.devices(), tuple[JaxDevice | None, ...])
        assert_type(jax_info.capabilities()['max dimensions'], int | None)
        info = torch_backend.__array_namespace_info__()
        assert_type(info.capabilities()['max dimensions'], int | None)
        assert_type(info.default_device(), torch.device)
        assert_type(info.devices(), tuple[torch.device, ...])
        assert_type(info.default_dtypes()['indexing'], torch.dtype)
        assert_type(info.dtypes(device=torch.device('cpu'))['float32'], torch.dtype)
        assert_type(torch_backend.finfo(torch_backend.float32).dtype, torch.dtype)
        assert_type(torch_backend.iinfo(torch_backend.int32).dtype, torch.dtype)
        assert_type(torch_backend.unique_all(b).indices, torch.Tensor)
        assert_type(torch_backend.unique_counts(b).counts, torch.Tensor)
        assert_type(torch_backend.unique_inverse(b).inverse_indices, torch.Tensor)
        assert_type(torch_backend.linalg.eigh(b).eigenvectors, torch.Tensor)
        assert_type(torch_backend.linalg.qr(b).Q, torch.Tensor)
        assert_type(torch_backend.linalg.slogdet(b).logabsdet, torch.Tensor)
        assert_type(torch_backend.linalg.svd(b).Vh, torch.Tensor)


def check_runtime():
    from array_api_typing.typing_2025_12._api_return_typing import Info
    from array_api_typing.typing_2025_12._api_fft_typing import ArrayAPIFFTNamespace
    from array_api_typing.typing_2025_12._api_linalg_typing import ArrayAPILinalgNamespace

    backends: tuple[Any, ...] = (NumpyComputeBackend, PyTorchComputeBackend, JaxComputeBackend)
    for backend in backends:
        info = backend.__array_namespace_info__()
        assert 'max dimensions' in info.capabilities(), backend.__name__
        assert info.default_device() in info.devices(), backend.__name__
        for value, protocol in ((backend, ComputeBackend), (backend.random, RNGBackend),
                                (info, Info),
                                (backend.fft, ArrayAPIFFTNamespace), (backend.linalg, ArrayAPILinalgNamespace)):
            missing = sorted(name for name in get_protocol_members(protocol) if not hasattr(value, name))
            assert not missing, f"{backend.__name__}/{protocol.__name__}: missing {missing}"


if __name__ == '__main__':
    check_runtime()
