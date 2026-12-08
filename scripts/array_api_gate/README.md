# XBArray Array API 2025.12 acceptance gate

From the repository root, run the Torch registry with `PYTHONPATH=$PWD` in each
of the Torch 2.11 and 2.14 test environments. Run parity on `cpu` and `cuda`,
and the sync, Inductor fullgraph, and CUDA graph gates on `cuda`:

```sh
export PYTHONPATH=$PWD
export OMP_NUM_THREADS=1 TORCHINDUCTOR_COMPILE_THREADS=1
python scripts/array_api_gate/torch_gate.py parity cpu --shards 12
python scripts/array_api_gate/torch_gate.py parity cuda --shards 12
python scripts/array_api_gate/torch_gate.py sync cuda --shards 12
python scripts/array_api_gate/torch_gate.py compile cuda --shards 12
python scripts/array_api_gate/torch_gate.py capture cuda --shards 12
```

Each shard is a separate process. The sync gate uses sync-debug and counts
CUPTI/driver waits and blocking copies in the scoped call, including DtoH
copies to pageable memory, excluding the profiler's own shutdown synchronization.
The same-device `from_dlpack` case runs in sync mode (but not compile or capture).
The `KNOWN_SYNC` bounds apply to the concrete registry inputs, particularly for
solvers (e.g. 53 `eig` and 42 `eigvals` waits for two 3×3 matrices on the measured
Torch versions; SVD cases also count a pageable copy in addition to two solver
waits). Changing matrix sizes or upstream solver software can change those counts.
CUDA RNG tests compare the streams and exercise repeated replay, not compilation
of a `torch.Generator`. The compile gate clears environment overrides for the
compiler. Run without `-O`; explicit `--only` requests must all be runnable in
the chosen mode and shard.

For the external conformance suite, clone the [upstream repo][suite], check out
`a25c14f825288e96304ec5ba8c9c135394c776c6`, and initialize its submodule. Install
`hypothesis`, `ndindex`, and `pytest-json-report` into a dedicated test env, then
run:

```sh
python scripts/array_api_gate/official.py /tmp/array-api-tests torch cpu /tmp/torch211-cpu
python scripts/array_api_gate/official.py /tmp/array-api-tests torch cuda /tmp/torch211-cuda
```

Repeat for Torch 2.14 and JAX CPU/CUDA; NumPy runs on CPU. Supply a unique report
directory for each run. `--deps` can make test-only packages visible to a
read-only interpreter without overlaying its framework. Fix `CUDA_VISIBLE_DEVICES`
when necessary and limit `--jobs` on smaller machines. The gate uses **200
Hypothesis examples** per upstream setting, the same seed, and a narrow hook for
upstream `.example()` calls not controlled by that seed. It runs unmasked on both
XBArray and the corresponding reference. Inherited pytest flags are cleared.
Both fresh runs and `--check-reports` require the pinned node inventory once per
mode, completed setup/call/teardown, and matching framework version, device,
namespace and run settings. Recheck from the interpreter used for that cell.

An XBArray failure must match an allowed **exception type and message head**,
including every leaf of a Hypothesis exception group. The paired reference must
also fail the node with a reviewed signature. An optional separate reference
column records cases where the first failing example differs (e.g. a native
unsigned operation may fail before checking the result). Allowlist entries are
scoped to CPU, CUDA, or both, and must be used in every applicable cell. A crash,
setup or teardown error, unexpected skip, or lost coverage is not an xfail.
Only JAX/JAXLIB 0.12.1 on CUDA gets the `test_from_dlpack` copy crash waiver;
see `jax-cuda-skips.txt` for the native reproducer. Both modes still check a
same-device CUDA round trip (`copy=False`) and run the other upstream DLPack cases.

`api-v1.1.0.json` was captured with `dir()` from `v1.1.0` against NumPy 2.3.5/2.5.5,
JAX 0.12.1, Torch 2.11.0+cu130 and Torch 2.14.1+cu130. The superset test runs
independently of the namespace's advertised standard version. For optional NumPy
aliases it checks the actual native namespace, so an alias retained by any minor
(e.g. `row_stack` on 2.4) is still required. The pytest namespace and lazy-backend
files also check protocol members and the absence of `array_api_compat.torch` in
a fresh XBArray Torch import.

[suite]: https://github.com/data-apis/array-api-tests
