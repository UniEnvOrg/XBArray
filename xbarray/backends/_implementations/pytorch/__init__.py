"""XBArray's PyTorch Array API namespace."""
import sys as _sys
from array_api_compat._internal import clone_module as _clone_module

# Preserve the native Torch names that have always been part of this backend.
_clone_module("torch", globals())

from array_api_compat.common._helpers import *
from ._aliases import *
from ._info import __array_namespace_info__

# The native names cloned above also include `linalg` and `fft`. Load the
# XBArray submodules explicitly instead of resolving those native attributes.
__import__(__package__ + ".linalg")
__import__(__package__ + ".fft")

simplified_name = "pytorch"
compat_module = _sys.modules[__name__]

from .._array_api import API_VERSION as __array_api_version__, bind_extras as _bind_extras, check_complete as _check_complete
from .._array_api import array_api_extra, partial

_bind_extras(globals(), compat_module)

from ._apply_where import apply_where
from ._extra_ops import (
    cov, create_diagonal, isclose, nanmax, nanmin, nunique, pad, setdiff1d, tril_indices, triu_indices,
)
from ._at import at
from ._typing import *
from ._extra import *
__import__(__package__ + ".random")

_check_complete(globals())
