from pathlib import Path
import subprocess
import sys
from textwrap import dedent

import pytest


def _run_in_fresh_python(code):
    subprocess.run(
        [sys.executable, "-c", dedent(code)],
        cwd=Path(__file__).resolve().parents[1],
        check=True,
    )


def test_numpy_only_does_not_import_optional_frameworks():
    _run_in_fresh_python("""
        import sys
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

        import numpy as np

        class CustomArray(np.ndarray):
            pass

        array = np.asarray([1, 2, 3]).view(CustomArray)
        assert "xbarray.backends.numpy" not in sys.modules
        backend = xbarray.get_backend_from_tensor(array)
        from xbarray.backends.numpy import NumpyComputeBackend
        assert backend is NumpyComputeBackend
        assert xbarray.numpy.NumpyComputeBackend is backend
        from xbarray.numpy import NumpyComputeBackend as LegacyBackend
        assert LegacyBackend is backend
        assert backend.sum(array) == 6
        assert not {"torch", "jax"} & sys.modules.keys()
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
        assert getattr(xbarray, {module!r}).{backend} is selected
        assert {{"torch", "jax"}} & sys.modules.keys() == {{{framework!r}}}
    """)


def test_dispatch_treats_a_broken_backend_as_unavailable(monkeypatch):
    import numpy as np
    from xbarray.backends import utils

    def broken_backend(*args):
        raise RuntimeError("broken backend")

    monkeypatch.setattr(utils, "import_module", broken_backend)
    with pytest.raises(ValueError, match="Unsupported tensor type"):
        utils.get_backend_from_tensor(np.asarray([1]))
