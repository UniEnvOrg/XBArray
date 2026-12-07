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


def test_dispatch_compiles_with_a_cold_backend():
    torch = pytest.importorskip("torch")
    if not hasattr(torch, "compile"):
        pytest.skip("requires torch.compile")
    _run_in_fresh_python("""
        import sys
        import torch
        import xbarray

        assert "xbarray.backends.pytorch" not in sys.modules

        def f(x):
            return xbarray.get_backend_from_tensor(x).sum(x) + 1

        compiled = torch.compile(f, backend="eager", fullgraph=True)
        x = torch.ones(3)
        torch.testing.assert_close(compiled(x), torch.tensor(4.0))
        torch.testing.assert_close(compiled(x), torch.tensor(4.0))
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


def test_dispatch_caches_backend_import_failure_and_preserves_cause():
    _run_in_fresh_python("""
        import sys
        import numpy as np
        import xbarray

        failure = RuntimeError("broken backend")
        attempts = []

        class BlockBackend:
            def find_spec(self, fullname, path=None, target=None):
                if fullname == "xbarray.backends.numpy":
                    attempts.append(fullname)
                    raise failure

        sys.meta_path.insert(0, BlockBackend())
        for _ in range(2):
            try:
                xbarray.get_backend_from_tensor(np.asarray([1]))
            except ValueError as exc:
                assert "Unsupported tensor type" in str(exc)
                assert exc.__cause__ is failure
            else:
                raise AssertionError("Broken backend should raise ValueError")
        assert xbarray.backends.utils.NumpyComputeBackend is None
        assert getattr(xbarray, "numpy", None) is None
        assert attempts == ["xbarray.backends.numpy"]
    """)
