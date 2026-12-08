import importlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from xbarray.backends._implementations._array_api import API_VERSION, bind_extras, check_complete


def test_standard_signatures_are_not_shadowed(backend):
    x = backend.asarray([1.0, 2.0, 3.0], dtype=backend.float32)
    impl = importlib.import_module(f"xbarray.backends._implementations.{backend.simplified_name}")
    assert backend.expand_dims(x).shape == (1, 3)
    assert backend.expand_dims(x, xp=impl.compat_module).shape == (1, 3)
    for axis in (2, (0, 3)):
        with pytest.raises(IndexError):
            backend.expand_dims(x, axis=axis)
    assert backend.expand_dims(x, 0).shape == (1, 3)
    assert backend.expand_dims(x, (0, -1)).shape == (1, 3, 1)
    assert backend.searchsorted(x, 2.5).shape == ()
    assert int(backend.searchsorted(x, 2.5)) == 2
    assert int(backend.searchsorted(x, 2, side="right")) == 2
    batches = backend.asarray([[1, 3], [4, 6]])
    queries = backend.asarray([[2], [5]])
    assert backend.to_numpy(backend.searchsorted(batches, queries)).tolist() == [[1], [1]]

    a = backend.asarray([1, 2, 3], dtype=backend.int32)
    assert backend.to_numpy(backend.isin(a, 2, invert=True)).tolist() == [True, False, True]
    assert backend.broadcast_shapes((4, 1), (3,)) == (4, 3)
    assert backend.broadcast_shapes() == ()
    with pytest.raises(ValueError):
        backend.broadcast_shapes((4,), (3,))
    info = backend.finfo(x)
    assert info.dtype == x.dtype and type(info.eps) is float
    assert backend.iinfo(a).dtype == a.dtype
    assert not bool(backend.signbit(backend.sign(backend.asarray(-0.))))
    u = backend.asarray([2, 3], dtype=backend.uint8)
    prod = backend.cumulative_prod(u, include_initial=True)
    index_width = backend.iinfo(impl.__array_namespace_info__().default_dtypes()["integral"]).bits
    assert prod.dtype == (backend.uint64 if index_width == 64 else backend.uint32)
    assert backend.to_numpy(prod).tolist() == [1, 2, 6]
    assert backend.broadcast_shapes((None, 3), (1, 3)) == (None, 3)
    assert backend.broadcast_shapes((float("nan"), 3), (1, 3)) == (None, 3)
    assert backend.broadcast_shapes((1, 3), (2, 1), xp=impl.compat_module) == (2, 3)
    query = backend.asarray([2], dtype=backend.int32)
    for kwargs in ({"kind": "sort"}, {"xp": impl.compat_module}):
        assert backend.to_numpy(backend.isin(a, query, **kwargs)).tolist() == [False, True, False]


def test_jax_searchsorted_uses_index_dtype():
    jax = pytest.importorskip("jax")
    from xbarray.backends.jax import JaxComputeBackend as xp

    enable_x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with enable_x64():
        x = xp.asarray([1, 3], dtype=xp.int32)
        query = xp.asarray([2], dtype=xp.int32)
        indices = jax.jit(xp.searchsorted)(x, query)
        assert indices.dtype == xp.int64
        assert xp.to_numpy(indices).tolist() == [1]
        scalar = jax.jit(lambda a: xp.searchsorted(a, 2))(x)
        assert scalar.dtype == xp.int64
        assert int(scalar) == 1


@pytest.mark.parametrize("x64,bits", [(False, 32), (True, 64)])
def test_jax_large_unsigned_scalars(x64, bits):
    jax = pytest.importorskip("jax")
    from xbarray.backends.jax import JaxComputeBackend as xp

    enable_x64 = jax.enable_x64 if hasattr(jax, "enable_x64") else jax.experimental.enable_x64
    with enable_x64(x64):
        value = 1 << (bits - 1)
        x = xp.asarray([1, value, (1 << bits) - 1], dtype=xp.uint64 if x64 else xp.uint32)
        search = jax.jit(lambda a: xp.searchsorted(a, value, side="right"))(x)
        assert int(search) == 2
        assert search.dtype == xp.__array_namespace_info__().default_dtypes()["indexing"]
        assert xp.to_numpy(jax.jit(lambda a: xp.isin(a, value))(x)).tolist() == [False, True, False]
        assert bool(jax.jit(lambda a: xp.isin(value, a))(x))
        assert xp.to_numpy(jax.jit(lambda a: xp.isin(a, value, kind="sort", invert=True))(x)).tolist() == [True, False, True]


def test_complete_for_declared_2025_12_namespaces(backend):
    impl = importlib.import_module(f"xbarray.backends._implementations.{backend.simplified_name}")
    if impl.__array_api_version__ < API_VERSION:
        pytest.skip("installed backend does not advertise Array API 2025.12")
    check_complete(vars(impl))

    # The backend class objects are populated from their implementation
    # modules, so check the public surface as well as their typing declarations.
    get_protocol_members = getattr(pytest.importorskip("typing_extensions"), "get_protocol_members", None)
    from xbarray.backends.base import ComputeBackend, RNGBackend
    from array_api_typing import typing_2024_12, typing_2025_12, typing_extra

    assert typing_2025_12.ArrayAPINamespace in typing_extra.ArrayAPINamespace.__mro__
    assert not hasattr(typing_2024_12.ArrayAPINamespace, "isin")
    if get_protocol_members is not None:
        assert all(hasattr(backend, name) for name in get_protocol_members(ComputeBackend))
        assert all(hasattr(backend.random, name) for name in get_protocol_members(RNGBackend))
    matrix = backend.asarray([[3., 1.], [1., 3.]])
    for eigen in (backend.linalg.eig(matrix), backend.linalg.eigh(matrix)):
        assert isinstance(eigen, tuple)
        assert eigen.eigenvalues is eigen[0] and eigen.eigenvectors is eigen[1]
    x = backend.arange(3)
    assert isinstance(backend.meshgrid(x, x, indexing="ij"), tuple)
    assert isinstance(backend.broadcast_arrays(x, x), tuple)
    assert isinstance(backend.__array_namespace_info__().devices(), tuple)


def test_legacy_public_api_superset(backend):
    snapshots = Path(__file__).resolve().parents[1] / "scripts/array_api_gate/api-v1.1.0.json"
    old = json.loads(snapshots.read_text())
    name = backend.simplified_name
    expected = set(old[name])
    if name == "numpy":
        # Native optional aliases can disappear at different minor releases.
        # Require those v1.1.0 exported whenever this NumPy still provides them.
        native = importlib.import_module("numpy")
        expected.update(set(old["numpy_native"]) & set(dir(native)))
    elif name == "pytorch":
        native = importlib.import_module("torch")
        version = ".".join(native.__version__.split(".")[:2])
        expected.update(old["pytorch_native"].get(version, ()))
    missing = sorted(expected - set(dir(backend)))
    assert not missing, f"{name} removed v1.1.0 names: {missing}"


def test_completeness_detects_missing_names():
    with pytest.raises(ImportError) as error:
        check_complete({"linalg": SimpleNamespace(), "fft": SimpleNamespace(), "__array_namespace_info__": lambda: None})
    for name in ("expand_dims", "linalg.eigvals", "fft.rfft", "info.devices"):
        assert name in str(error.value)


def test_binding_keeps_standard_names_and_nonstandard_extras(monkeypatch):
    from xbarray.backends._implementations import _array_api

    def extra(*, xp=None):
        return xp

    def native(x, *, axis):
        return x, axis

    monkeypatch.setattr(_array_api, "array_api_extra", SimpleNamespace(expand_dims=extra, pad=extra, at=extra))
    xp = object()
    namespace = {"expand_dims": native, "pad": native}
    bind_extras(namespace, xp)
    assert namespace["expand_dims"]("x", 1) == ("x", 1)
    assert namespace["pad"]() is xp
    assert namespace["at"] is extra


def test_static_size_extensions(backend):
    x = backend.asarray([[0, 2], [3, 0]])
    counts = backend.asarray([1, 2])
    nonzero = lambda x: backend.nonzero(x, size=3, fill_value=-2)
    repeat = lambda x, n: backend.repeat(x, n, axis=0, output_size=3)
    if backend.simplified_name == "jax":
        import jax
        nonzero, repeat = jax.jit(nonzero), jax.jit(repeat)
    assert [backend.to_numpy(i).tolist() for i in nonzero(x)] == [[0, 1, -2], [1, 0, -2]]
    assert backend.to_numpy(repeat(x, counts)).tolist() == [[0, 2], [3, 0], [3, 0]]
    assert [backend.to_numpy(i).tolist() for i in backend.nonzero(x, size=1)] == [[0], [1]]
