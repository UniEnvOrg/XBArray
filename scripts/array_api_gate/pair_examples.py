"""Make the pinned suite's non-@given .example() calls repeatable across A/B."""
import hashlib
from importlib import import_module
import os

import pytest
from hypothesis import HealthCheck, Phase, given, seed, settings
from hypothesis.strategies import SearchStrategy


@pytest.hookimpl(wrapper=True)
def pytest_runtest_call(item):
    if not item.nodeid.startswith("array_api_tests/test_special_cases.py::test_unary["):
        return (yield)

    original = SearchStrategy.example
    counter = 0

    def example(strategy):
        nonlocal counter
        counter += 1
        key = int.from_bytes(hashlib.sha256(f"{item.nodeid}:{counter}".encode()).digest()[:8], "little")
        values = []

        @seed(key)
        @settings(max_examples=1, database=None, phases=(Phase.generate,), deadline=None,
                  suppress_health_check=list(HealthCheck))
        @given(strategy)
        def draw(value):
            values.append(value)

        draw()
        return values[0]

    SearchStrategy.example = example
    try:
        return (yield)
    finally:
        SearchStrategy.example = original


# pytest-json-report collapses duplicate node IDs, so retain the actual test
# starts as well as the collection inventory to detect double execution.
_run = {}


def pytest_collection_finish(session):
    from array_api_tests import api_version, xp
    from official import revision

    backend = os.environ["XBARRAY_GATE_BACKEND"]
    framework = import_module(backend)
    smoke = xp.zeros((1,), dtype=xp.int8)
    dl_device, _ = smoke.__dlpack_device__()
    device = {1: "cpu", 2: "cuda"}.get(dl_device, str(dl_device))
    config = session.config
    _run.update(cell={"backend": backend, "version": framework.__version__, "device": device,
                      "module": xp.__name__, "suite": revision(config.rootpath),
                      "spec": revision(config.rootpath / "array-api"), "api": api_version,
                      "examples": config.getoption("--max-examples"),
                      "seed": int(config.getoption("--hypothesis-seed")),
                      "deadline_disabled": config.getoption("--disable-deadline")},
                collected=[i.nodeid for i in session.items], started=[])
    if os.environ["XBARRAY_GATE_DLPACK"] == "1":
        value = xp.asarray([19, -4], dtype=xp.int8)
        result = xp.from_dlpack(value, device=value.device, copy=False)
        assert result.__dlpack_device__() == value.__dlpack_device__()
        assert result.dtype == value.dtype and result.shape == value.shape
        assert result.tolist() == [19, -4]
        _run["same_device_dlpack"] = True


def pytest_runtest_logstart(nodeid):
    _run["started"].append(nodeid)


@pytest.hookimpl(optionalhook=True)
def pytest_json_modifyreport(json_report):
    json_report["xbarray_gate"] = _run


def failure_heads(exc):
    """Check each leaf, not the message on Hypothesis's exception group."""
    from official import normalize_head

    children = getattr(exc, "exceptions", ())
    if children:
        return sorted({head for child in children for head in failure_heads(child)})
    lines = str(exc).splitlines()
    return [normalize_head(f"{type(exc).__name__}: {lines[0]}" if lines else type(exc).__name__)]


@pytest.hookimpl(optionalhook=True)
def pytest_json_runtest_metadata(item, call):
    if call.excinfo is None:
        return None
    exc = call.excinfo.value
    if isinstance(exc, pytest.skip.Exception):
        return {"xbarray_skip": str(exc)}
    if call.when == "call":
        return {"xbarray_failures": failure_heads(exc)}
