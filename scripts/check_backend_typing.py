"""Static smoke: run with pyright and all three array dependencies installed."""
from typing import Any
from typing_extensions import assert_type
import numpy as np
import torch
import jax
from xbarray.backends.base import ComputeBackend
from xbarray.backends.numpy import NumpyComputeBackend
from xbarray.backends.pytorch import PyTorchComputeBackend
from xbarray.backends.jax import JaxComputeBackend

np_backend: ComputeBackend[np.ndarray, Any, np.dtype, np.random.Generator] = NumpyComputeBackend
torch_backend: ComputeBackend[torch.Tensor, torch.device, torch.dtype, torch.Generator] = PyTorchComputeBackend
jax_backend: ComputeBackend[jax.Array, Any, np.dtype, jax.Array] = JaxComputeBackend

def use(a: np.ndarray, b: torch.Tensor, c: jax.Array) -> None:
    assert_type(np_backend.linalg.eig(a).eigenvalues, np.ndarray)
    assert_type(torch_backend.expand_dims(b, (0, 2)), torch.Tensor)
    assert_type(jax_backend.searchsorted(c, 1.5), jax.Array)
    assert_type(torch_backend.isin(b, 3, invert=True), torch.Tensor)
