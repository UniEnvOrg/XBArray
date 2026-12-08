import importlib
from types import SimpleNamespace

import pytest

from xbarray.backends._implementations._array_api import API_VERSION, bind_extras, check_complete


def test_standard_signatures_are_not_shadowed(backend):
    x = backend.asarray([1.0, 2.0, 3.0], dtype=backend.float32)
    assert backend.expand_dims(x, 0).shape == (1, 3)
    assert backend.expand_dims(x, (0, -1)).shape == (1, 3, 1)
    assert backend.searchsorted(x, 2.5).shape == ()
    assert int(backend.searchsorted(x, 2.5)) == 2
    assert int(backend.searchsorted(x, 2, side="right")) == 2

    a = backend.asarray([1, 2, 3], dtype=backend.int32)
    assert backend.to_numpy(backend.isin(a, 2, invert=True)).tolist() == [True, False, True]
    assert backend.broadcast_shapes((4, 1), (3,)) == (4, 3)
    assert backend.broadcast_shapes() == ()


def test_complete_for_declared_2025_12_namespaces(backend):
    impl = importlib.import_module(f"xbarray.backends._implementations.{backend.simplified_name}")
    if impl.__array_api_version__ < API_VERSION:
        pytest.skip("installed backend does not advertise Array API 2025.12")
    check_complete(vars(impl))


def test_completeness_detects_missing_names():
    with pytest.raises(ImportError) as error:
        check_complete({"linalg": SimpleNamespace(), "fft": SimpleNamespace(), "__array_namespace_info__": lambda: None})
    for name in ("expand_dims", "linalg.eigvals", "fft.rfft", "info.devices"):
        assert name in str(error.value)


def test_binding_keeps_standard_names_and_nonstandard_extras(monkeypatch):
    from xbarray.backends._implementations import _array_api

    def extra(*, xp=None):
        return xp

    monkeypatch.setattr(_array_api, "array_api_extra", SimpleNamespace(expand_dims=extra, pad=extra, at=extra))
    native, xp = object(), object()
    namespace = {"expand_dims": native, "pad": native}
    bind_extras(namespace, xp)
    assert namespace["expand_dims"] is native
    assert namespace["pad"]() is xp
    assert namespace["at"] is extra
