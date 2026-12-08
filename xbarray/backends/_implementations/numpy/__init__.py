from array_api_compat.numpy import *
from array_api_compat.numpy import __array_api_version__, __array_namespace_info__
from array_api_compat.common._helpers import *

simplified_name = "numpy"

from array_api_compat import numpy as compat_module
# Keep the previously visible extra module and partial constructor available.
from .._array_api import API_VERSION as _API_VERSION, bind_extras as _bind_extras, check_complete as _check_complete
from .._array_api import array_api_extra, partial

_bind_extras(globals(), compat_module)

from ._static import finfo, nonzero, repeat
from ._typing import *
from ._extra import *
__import__(__package__ + ".random")

if __array_api_version__ >= _API_VERSION:
    _check_complete(globals())
