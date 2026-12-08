# Backends and the `ComputeBackend` interface

A backend is a class that bundles everything you need to work with one array library.
XBArray ships three:

| Class | Module | `simplified_name` | `ARRAY_TYPE` | `DEVICE_TYPE` | `DTYPE_TYPE` | `RNG_TYPE` |
| --- | --- | --- | --- | --- | --- | --- |
| `NumpyComputeBackend` | `xbarray.backends.numpy` | `"numpy"` | `numpy.ndarray` | `Any` | `numpy.dtype` | `numpy.random.Generator` |
| `PyTorchComputeBackend` | `xbarray.backends.pytorch` | `"pytorch"` | `torch.Tensor` | `torch.device` | `torch.dtype` | `torch.Generator` |
| `JaxComputeBackend` | `xbarray.backends.jax` | `"jax"` | `jax.Array` | `jax.Device` or `jax.sharding.Sharding` | `numpy.dtype` | `jax.Array` (a PRNG key) |

The `ARRAY_TYPE`, `DEVICE_TYPE`, `DTYPE_TYPE` and `RNG_TYPE` columns are class
attributes. You can use them for `isinstance` checks or in your own type hints.

Backends are used as classes. Their methods are plain functions, so there is no
`self` and nothing to instantiate. Calling `NumpyComputeBackend()` raises
`RuntimeError`. `str()` and `repr()` of a backend return its `simplified_name`.

## What a backend contains

A backend's attributes come from four places.

**1. The Array API namespace.** All functions and constants of the
[Array API Standard](https://data-apis.org/array-api/latest/API_specification/index.html):
array creation (`zeros`, `arange`, `asarray`, ...), element-wise math, `matmul`,
`where`, `sort`, `argsort`, the `linalg` and `fft` extensions, dtype objects such as
`float32`, and `__array_api_version__`. NumPy gets these from `array_api_compat.numpy`.
PyTorch uses XBArray's own namespace, built from native PyTorch functions and
wrappers, without importing `array_api_compat.torch`. JAX uses `jax.numpy`, or
`jax.experimental.array_api` on older JAX versions.

**2. array-api-compat helpers.** `device(x)`, `to_device(x, device)`, `size(x)`,
`array_namespace(*xs)`, `is_array_api_obj(x)` and the `is_*_array` checks.

**3. array-api-extra functions.** Every public function of
[array-api-extra](https://data-apis.org/array-api-extra/), bound to the backend's
namespace so you do not pass `xp=`. Examples are `at`, `isclose`, `pad`, `one_hot`,
`nunique`, `cov`, `kron`, `sinc` and `apply_where`. The exact set depends on the
installed array-api-extra version. Standard Array API names such as `expand_dims`,
`searchsorted`, `isin` and `broadcast_shapes` take precedence over extra helpers.
The 1.1.0 call forms still work: `expand_dims(x)` inserts axis 0,
`searchsorted` accepts batched arrays, `isin` accepts `kind=` and `xp=`,
and `broadcast_shapes` accepts `None` for unknown dimensions.

On the PyTorch backend, `result_type` and `can_cast` follow the standard
promotion table for defined dtype pairs. This includes mixed unsigned widths
and supported signed/unsigned pairs: `result_type(uint16, uint32)` is `uint32`,
and `result_type(uint16, int16)` is `int32`. `can_cast` is true only if promotion
yields the destination dtype for those pairs, so `can_cast(float64, float32)`
is false. Dtype queries do not enable missing PyTorch arithmetic kernels.

On CUDA, scalar elementwise operations either pass the Python scalar directly to
PyTorch, use a CPU scalar passed by value, or fill a scalar tensor on the device.
`asarray` preserves NumPy scalar dtypes in eager mode and during CUDA graph
capture. For `torch.compile`, convert NumPy scalars to Python scalars and pass
an explicit dtype to avoid Dynamo's NumPy-to-Torch input conversion, which
may synchronize even if the compiled operation itself does not.

`linalg.cholesky`, `inv`, `solve`, and negative `matrix_power` do not synchronously
check whether their inputs are positive definite or invertible. Invalid inputs may
produce non-finite or otherwise invalid results rather than raising.

`searchsorted`, `isin`, `sort`, `argsort` and comparisons support PyTorch's
wider unsigned integers through signed keys where native kernels lack support. Mixed `uint64`
and signed array dtypes are not specified by the standard. JAX converts a large
Python integer to the unsigned array's dtype for `searchsorted` and `isin` when
the value fits that dtype but not the default signed integer dtype. Under `jit`,
such integers must be literals or static arguments; pass a typed 0-D array for
a dynamic argument.

All three backends accept `nonzero(x, size=..., fill_value=0)`: the indices are
truncated or padded to `size`. They also accept `repeat(x, repeats, output_size=...)`.
For portable results, `output_size` must equal the total repeat count. Providing
a static size avoids the CUDA synchronization used to determine the output size
on PyTorch, and permits these operations under JAX `jit`. PyTorch uses a
same-width signed view to support wider unsigned inputs on older CPU repeat
kernels without losing any bits.

On PyTorch, `unique_*` and `nonzero` without a static size have data-dependent
output sizes. `unique_*` uses the native `unique` for real and integer arrays,
and sorts by real and imaginary parts, then uses `nonzero`, for complex arrays.
Both paths read the output length once on CUDA (measured on PyTorch 2.11 and
2.14) and cannot be captured in a CUDA graph. `unique_all` finds first indices
with a device scatter and no additional host read. With `torch.compile` on
older PyTorch versions, real and integer uniqueness can use the same
sort-and-`nonzero` path to work around incorrect inverse/count metadata.
`asarray` constructs Python
scalar inputs directly on the device and transfers host sequences asynchronously;
create arrays from host sequences before CUDA graph capture. Autograd flags
are applied to the transferred tensor, not the source. PyTorch fullgraph
still cannot create a new gradient-tracking leaf with `requires_grad=True`;
pass one in from eager code if needed.

PyTorch still lacks some wider unsigned CUDA kernels, including integer matrix
multiplication and several array-object arithmetic operators. The XBArray fixes
apply to namespace functions; they do not patch `torch.Tensor` operators. JAX
0.12.1 can crash when importing some GPU DLPack arrays on a different device;
this also occurs with `jax.numpy.from_dlpack` directly.

#### PyTorch CUDA waits

The release gate checks both sync-debug and a CUDA activity trace to count both waits and blocking copies. The table gives
waits per call on the tested cases, not a bound for arbitrary shapes or solver
versions. On Torch 2.11 and 2.14:

| Operation | In-call wait | Alternative |
| --- | ---: | --- |
| `nonzero`, `unique_values`, `unique_counts`, `unique_inverse`, `unique_all` | 1 | Supply `size=` to `nonzero` when the output shape is known. |
| `repeat` with array counts | Up to 2 | Pass the exact `output_size=` or an integer repeat. |
| Compressed `at[mask]` assignment or arithmetic | 1 | For fixed-size values use a scalar update or `where`; the wait validates the shape. |
| `setdiff1d`, `union1d` | 1 | Their exact output length depends on the values. |
| `svd`, `svdvals`, `pinv`, `matrix_rank`, spectral `matrix_norm` | 2 waits + 1 blocking copy | Native cuSOLVER status reads and a device-to-pageable-host transfer. |
| `eigh`, `eigvalsh` | Up to 1 | Native cuSOLVER status read. |
| `eig`, `eigvals` | 53, 42 respectively for the two-3×3-matrix probe | The native backend stages results and synchronizes internally; the count scales with input and differs from what sync-debug alone detects. |
| `abbreviate_array` | Up to 3 in the gate | It may return a Python scalar. |

CUDA graphs cannot capture the synchronizing cases. Enumerating `info.devices()`
and importing DLPack are host boundaries. To capture a draw with an explicit
Torch `Generator`, create it outside the graph (and register it on 2.11); Dynamo
does not compile that object. CPU complex scalar indexed assignment uses pinned
async staging to preserve the exact sign and non-finite component bits without
waiting on the device.

`array-api-tests` also exercises operators on native arrays. XBArray does not
change their promotion or special-value behavior. For example, mixed wide
unsigned PyTorch `cat`/`stack` and some matrix and indexing kernels may still
raise. The pinned paired gate enumerates exact cases and their reasons in
[`scripts/array_api_gate`](https://github.com/UniEnvOrg/XBArray/tree/main/scripts/array_api_gate).

**4. XBArray extras.** The parts the standard does not cover:

| Attribute | What it does | Page |
| --- | --- | --- |
| `simplified_name` | `"numpy"`, `"pytorch"` or `"jax"` | |
| `default_integer_dtype`, `default_index_dtype`, `default_floating_dtype`, `default_boolean_dtype` | Dtypes to use when you need one | [Devices and dtypes](devices-and-dtypes.md) |
| `dtype_is_real_integer`, `dtype_is_real_floating`, `dtype_is_boolean` | Dtype predicates | [Devices and dtypes](devices-and-dtypes.md) |
| `serialize_device`, `deserialize_device` | Device to and from a string | [Devices and dtypes](devices-and-dtypes.md) |
| `random` | Random number functions | [Random number generation](random.md) |
| `is_backendarray`, `from_numpy`, `to_numpy`, `from_other_backend`, `to_dlpack` | Conversion | [Converting between backends](interop.md) |
| `map_fn_over_arrays`, `map_fn_over_arrays_ex` | Apply a function to every array in nested data | [Converting between backends](interop.md#nested-data) |
| `pad_dim` | Pad one axis to a target size with a constant | below |
| `abbreviate_array` | Collapse an array whose elements are all equal to a Python scalar | API reference |

The NumPy backend also overrides `clip` with a faster version that keeps the Array API
behaviour: the result has the dtype of `x`, and NaN propagates.

## The `ComputeBackend` protocol

`xbarray.ComputeBackend` is a `typing.Protocol` that lists the attributes above. The
three backend classes satisfy it. Your code should accept a `ComputeBackend` and call
functions on it, rather than importing a specific backend:

```python
from xbarray import ComputeBackend


def center(backend: ComputeBackend, x):
    return x - backend.mean(x, axis=0, keepdims=True)
```

Random functions have their own protocol, `xbarray.RNGBackend`. It is the type of
`backend.random`.

## Choosing a backend

Import the class you want:

```python
from xbarray.backends.numpy import NumpyComputeBackend
from xbarray.backends.pytorch import PyTorchComputeBackend
from xbarray.backends.jax import JaxComputeBackend
```

Or find it from an existing array:

```python
import torch
from xbarray import get_backend_from_tensor

backend = get_backend_from_tensor(torch.ones(2))
print(backend)  # pytorch
```

Importing `xbarray` or using its NumPy backend does not import PyTorch or JAX.
`get_backend_from_tensor` checks only frameworks that are already loaded and
imports the XBArray backend for the matching array. If that import fails, the
lookup raises `ValueError` with the import error as its cause. Later lookups can
retry the import.

!!! note "Older import paths"
    `xbarray.numpy`, `xbarray.pytorch` and `xbarray.jax` re-export the backend
    classes for code written before version 0.0.1a9. New code should import from
    `xbarray.backends.*`. The PyTorch class was renamed from `PytorchComputeBackend`
    to `PyTorchComputeBackend` in 0.0.1a14.

## PyTorch extras in CUDA graphs

- `at` handles scalar updates through full or prefix masks, basic slices, and
  integer tensor indices without reading the indices on the CPU, including a
  scalar tensor index in a basic slice tuple. A compressed right-hand side
  (`at(x)[mask].set(values)` with one value per selected row) uses one mask
  compaction for both read and write. Its single host wait preserves validation
  of the RHS shape. For fixed-shape replacement use `where(mask, values, x)`.
- `apply_where` evaluates **both** elementwise functions on the full broadcast
  inputs, then selects the output. Do not use it with branch functions that
  perform side effects, depend on seeing only the selected subset, or fail on
  inputs from the other branch. An undefined derivative in the unselected
  branch can produce a NaN gradient even if the selected value is finite.
- `nunique` returns a count without reading an output size on the host.
  `setdiff1d` and `union1d` return variable-length arrays and still synchronize
  to allocate the exact result. `abbreviate_array` also reads array values on
  the host; moving it into a graph would change its return contract.
- `cov` keeps XBArray's existing double-precision computation and result
  (`float64`, or `complex128` for complex inputs). This differs from native
  `torch.cov`, which may keep a narrower dtype and round intermediate weights.
  Invalid weights or nonpositive degrees of freedom can produce non-finite
  values without an eager validation error or degrees-of-freedom warning.
- Bounded `random_uniform` computes the upper clipping bound on the CPU without
  reading the device. Fixed-seed results and generator state are unchanged.
  CUDA graph capture/replay works with the generator registered on PyTorch
  versions that require registration; passing an explicit `torch.Generator`
  is not supported by `torch.compile` fullgraph.

## Updating arrays without in-place writes

JAX arrays are immutable, so `x[i] = v` fails on the JAX backend. Use `at` from
array-api-extra. By default it may write into `x` (NumPy, PyTorch) or return a new
array (JAX):

```python
from xbarray.backends.jax import JaxComputeBackend as backend

x = backend.zeros(4)
x = backend.at(x, 1).set(5.0)
x = backend.at(x, 2).add(1.0)
print(x)  # [0. 5. 1. 0.]
```

Assign the result back, as above, and do not reuse the old `x`. Pass `copy=True` to
`set`/`add`/... if the input must stay unchanged; see the
[array-api-extra docs](https://data-apis.org/array-api-extra/generated/array_api_extra.at.html).

## Padding one axis

`pad_dim(x, dim, target_size, value=0)` appends constant values along one axis until it
has `target_size` entries. It returns `x` unchanged if the axis is already that size,
and raises `ValueError` if it is larger.

```python
from xbarray.backends.numpy import NumpyComputeBackend as backend

x = backend.ones((2, 3))
print(backend.pad_dim(x, 1, 5, value=-1))
# [[ 1.  1.  1. -1. -1.]
#  [ 1.  1.  1. -1. -1.]]
```
