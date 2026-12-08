"""Namespace assembly shared by the three Array API backends."""
from functools import partial

import array_api_extra

from ._extensions import keep_extensions
from ._names import FFT, INFO, LINALG, MAIN

API_VERSION = "2025.12"


def bind_extras(namespace, xp):
    """Bind extra functions to ``xp`` without replacing standard implementations."""
    keep_extensions(namespace, xp)
    for name in dir(array_api_extra):
        if name.startswith("_") or name == "testing" or (name in MAIN and name in namespace):
            continue
        helper = getattr(array_api_extra, name)
        # `at` already infers the namespace. Older namespaces also use the
        # array-independent broadcast_shapes fallback if they lack that name.
        if name == "default_dtype":
            # This helper takes its namespace as the first positional argument.
            namespace[name] = partial(helper, xp)
        else:
            namespace[name] = helper if name in {"at", "broadcast_shapes"} else partial(helper, xp=xp)
        namespace["api_name"] = name  # Retain the name exported by the old module-level loops.


def check_complete(namespace):
    """Require every public name from an assembled 2025.12 namespace."""
    missing = MAIN.difference(namespace)
    for name, required in (("linalg", LINALG), ("fft", FFT)):
        if name in namespace:
            missing |= {f"{name}.{attr}" for attr in required.difference(dir(namespace[name]))}
    if "__array_namespace_info__" in namespace:
        missing |= {f"info.{attr}" for attr in INFO.difference(dir(namespace["__array_namespace_info__"]()))}
    if missing:
        raise ImportError(f"Incomplete Array API {API_VERSION} namespace: {', '.join(sorted(missing))}")
