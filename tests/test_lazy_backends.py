import os
from pathlib import Path
import subprocess
import sys
from textwrap import dedent

import pytest


def _run_in_fresh_python(code):
    subprocess.run(
        [sys.executable, "-c", dedent(code)],
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, "JAX_PLATFORMS": "cpu", "XLA_PYTHON_CLIENT_PREALLOCATE": "false"},
        check=True,
        timeout=60,
    )


def test_numpy_only_does_not_import_optional_frameworks():
    _run_in_fresh_python("""
        import sys
        from typing import get_type_hints
        import xbarray

        frameworks = {"numpy", "torch", "jax"}
        assert not frameworks & sys.modules.keys()
        try:
            xbarray.get_backend_from_tensor(object())
        except ValueError:
            pass
        else:
            raise AssertionError("Unsupported input should raise ValueError")
        assert not frameworks & sys.modules.keys()

        to_numpy_hints = get_type_hints(xbarray.ComputeBackend.to_numpy)
        from_numpy_hints = get_type_hints(xbarray.ComputeBackend.from_numpy)
        import numpy as np
        assert to_numpy_hints["return"] is from_numpy_hints["data"] is np.ndarray

        class CustomArray(np.ndarray):
            pass

        array = np.asarray([1, 2, 3]).view(CustomArray)
        assert "xbarray.backends.numpy" not in sys.modules
        backend = xbarray.get_backend_from_tensor(array)
        from xbarray.backends.numpy import NumpyComputeBackend
        from xbarray.numpy import NumpyComputeBackend as LegacyBackend
        from xbarray.backends.utils import NumpyComputeBackend as UtilsBackend, np as utils_numpy
        assert backend is NumpyComputeBackend is LegacyBackend is UtilsBackend
        assert utils_numpy is np
        assert backend.sum(array) == 6
        assert not {"torch", "jax"} & sys.modules.keys()
    """)


def test_torch_namespace_does_not_import_compat_torch():
    pytest.importorskip("torch")
    _run_in_fresh_python("""
        import sys
        import torch
        from xbarray.backends.pytorch import PyTorchComputeBackend as xp

        assert "array_api_compat.torch" not in sys.modules
        assert xp.abs is torch.abs
        assert xp.fft.fft is torch.fft.fft
        assert xp.linalg.det is torch.linalg.det
        assert xp.minimum(torch.ones(2), 0.5).tolist() == [0.5, 0.5]
        assert xp.pad_dim(torch.ones(1), 0, 2).tolist() == [1.0, 0.0]
        with torch.device("meta"):
            assert xp.__array_namespace_info__().default_device() == xp.zeros(1).device
        assert "array_api_compat.torch" not in sys.modules
    """)


def test_discover_and_access_backends_without_explicit_import():
    _run_in_fresh_python("""
        import sys
        import xbarray
        from xbarray import *
        from xbarray.backends import *

        backend_names = {"numpy", "pytorch", "jax"}
        assert backend_names <= set(dir(xbarray))
        assert backend_names <= set(dir(xbarray.backends))
        assert not backend_names & globals().keys()
        assert not {"numpy", "torch", "jax"} & sys.modules.keys()
        assert "xbarray.backends.numpy" not in sys.modules

        # The first access must go through both package-level __getattr__ hooks.
        backend = xbarray.numpy.NumpyComputeBackend
        assert backend is xbarray.backends.numpy.NumpyComputeBackend
        assert backend.simplified_name == "numpy"
    """)


@pytest.mark.parametrize("framework,module,backend,tensor", [
    ("torch", "pytorch", "PyTorchComputeBackend", "torch.nn.Parameter(torch.ones(1))"),
    ("jax", "jax", "JaxComputeBackend", "jax.numpy.ones(1)"),
])
def test_dispatch_loads_only_the_matching_backend(framework, module, backend, tensor):
    pytest.importorskip(framework)
    _run_in_fresh_python(f"""
        import sys
        import xbarray

        assert not {{"torch", "jax"}} & sys.modules.keys()
        import {framework}

        assert "xbarray.backends.{module}" not in sys.modules
        selected = xbarray.get_backend_from_tensor({tensor})
        from xbarray.backends.{module} import {backend}
        assert selected is {backend}
        assert {{"torch", "jax"}} & sys.modules.keys() == {{{framework!r}}}
    """)


def test_dispatch_compiles_with_a_cold_backend_and_ignores_eager_cache():
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "compile"):
        pytest.skip("requires torch.compile")
    _run_in_fresh_python("""
        import sys
        import numpy as np
        import torch
        import xbarray

        assert "xbarray.backends.pytorch" not in sys.modules
        graphs = []

        def eager_backend(graph, example_inputs):
            graphs.append(graph)
            return graph.forward

        def f(x):
            return xbarray.get_backend_from_tensor(x).sum(x) + 1

        compiled = torch.compile(f, backend=eager_backend, fullgraph=True)
        x = torch.ones(3)
        torch.testing.assert_close(compiled(x), torch.tensor(4.0))
        for i in range(12):
            # Different eager types must not invalidate the graph for x.
            array_type = type(f"Array{i}", (np.ndarray,), {})
            assert xbarray.get_backend_from_tensor(np.ones(1).view(array_type)).simplified_name == "numpy"
            torch.testing.assert_close(compiled(x), torch.tensor(4.0))
        assert len(graphs) == 1
    """)


def test_dispatch_handles_unhashable_types_and_limits_retained_subclasses():
    _run_in_fresh_python("""
        import gc
        import weakref
        import numpy as np
        import xbarray

        backend = xbarray.numpy.NumpyComputeBackend

        class UnhashableMeta(type):
            def __eq__(self, other):
                return self is other

        class UnhashableArray(np.ndarray, metaclass=UnhashableMeta):
            pass

        array = np.ones(1)
        assert xbarray.get_backend_from_tensor(array.view(UnhashableArray)) is backend
        refs = []
        for i in range(256):
            array_type = type(f"Array{i}", (np.ndarray,), {})
            assert xbarray.get_backend_from_tensor(array.view(array_type)) is backend
            refs.append(weakref.ref(array_type))
        del array_type
        gc.collect()
        assert sum(ref() is not None for ref in refs) <= 32
    """)


def test_missing_or_broken_frameworks_are_unavailable_to_attribute_probes():
    _run_in_fresh_python("""
        import sys
        import xbarray
        from xbarray.backends import utils

        class BlockFrameworks:
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "torch":
                    raise ModuleNotFoundError("not installed", name=fullname)
                if fullname == "jax":
                    raise RuntimeError("broken install")

        sys.meta_path.insert(0, BlockFrameworks())

        for package in (xbarray, xbarray.backends):
            assert not hasattr(package, "pytorch")
            assert getattr(package, "jax", None) is None
        from xbarray.backends.utils import torch, jax, PyTorchComputeBackend, JaxComputeBackend
        assert torch is jax is PyTorchComputeBackend is JaxComputeBackend is None
        assert "PyTorchComputeBackend" in dir(utils)
    """)


def test_dispatch_preserves_backend_import_cause_and_can_retry():
    _run_in_fresh_python("""
        import sys
        import numpy as np
        import xbarray

        failure = RuntimeError("broken backend")

        class BlockBackend:
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "xbarray.backends.numpy":
                    raise failure

        blocker = BlockBackend()
        sys.meta_path.insert(0, blocker)
        array = np.asarray([1])
        try:
            xbarray.get_backend_from_tensor(array)
        except ValueError as exc:
            assert "Unsupported tensor type" in str(exc)
            assert exc.__cause__ is failure
        else:
            raise AssertionError("Broken backend should raise ValueError")
        assert xbarray.backends.utils.NumpyComputeBackend is None
        assert getattr(xbarray, "numpy", None) is None
        sys.meta_path.remove(blocker)
        assert xbarray.get_backend_from_tensor(array) is xbarray.numpy.NumpyComputeBackend
    """)


def test_lazy_backend_recovers_from_mock_patches():
    _run_in_fresh_python("""
        import sys
        from unittest.mock import patch
        import xbarray

        with patch.dict(sys.modules, {"numpy": None}):
            assert not hasattr(xbarray, "numpy")
            assert xbarray.backends.utils.NumpyComputeBackend is None

        import numpy as np
        assert "numpy" not in vars(xbarray.backends)
        sentinel = object()
        with patch.object(xbarray.backends, "numpy", sentinel):
            assert xbarray.backends.numpy is sentinel
            backend = sys.modules["xbarray.backends.numpy"].NumpyComputeBackend

        # Exercise the missing parent attribute even if a Python version's
        # mock restores it directly. The existing module needs no loader call.
        if "numpy" in vars(xbarray.backends):
            del xbarray.backends.numpy
        with patch.object(xbarray.backends.utils, "_load_backend", side_effect=AssertionError("unexpected load")):
            assert xbarray.numpy.NumpyComputeBackend is backend
        assert xbarray.get_backend_from_tensor(np.ones(1)) is backend
    """)
