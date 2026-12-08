import jax.numpy

if hasattr(jax.numpy, "__array_api_version__"):
    compat_module = jax.numpy
    from jax.numpy import *
    from jax.numpy import __array_api_version__, __array_namespace_info__
else:
    import jax.experimental.array_api as compat_module
    from jax.experimental.array_api import *
    from jax.experimental.array_api import __array_api_version__, __array_namespace_info__

from array_api_compat.common._helpers import *

simplified_name = "jax"

# Keep the previously visible extra module and partial constructor available.
from .._array_api import API_VERSION as _API_VERSION, bind_extras as _bind_extras, check_complete as _check_complete
from .._array_api import array_api_extra, partial

from ._unsigned import unsigned_isin as _unsigned_isin, unsigned_searchsorted as _unsigned_searchsorted

_bind_extras(globals(), compat_module)
searchsorted = _unsigned_searchsorted(searchsorted)
isin = _unsigned_isin(isin)

from ._static import finfo, cumulative_prod, repeat, sign
from ._typing import *
from ._extra import *
__import__(__package__ + ".random")

if __array_api_version__ >= _API_VERSION:
    _check_complete(globals())
