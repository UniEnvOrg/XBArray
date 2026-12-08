"""Make the pinned suite's non-@given .example() calls repeatable across A/B."""
import hashlib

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
