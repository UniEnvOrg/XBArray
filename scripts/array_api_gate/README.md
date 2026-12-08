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
actual CUPTI/driver waits in the scoped call, excluding the profiler's own
shutdown synchronization. The `KNOWN_SYNC` bounds apply to the concrete registry
inputs, particularly for solvers (e.g. 53 `eig` and 42 `eigvals` waits for two
3×3 matrices on the measured Torch versions). Changing matrix sizes or upstream
solver software can change those counts. CUDA RNG tests compare the streams and
exercise repeated replay, not compilation of a `torch.Generator`.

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
XBArray and the corresponding reference and checks the exact failed node IDs.
An XBArray failure must be listed in the reasoned allowlist and also fail on the
reference in the same cell. A subprocess crash or lost test coverage is not an
xfail. On JAX CUDA only, the native-crashing `test_from_dlpack` is skipped in both
runs; other DLPack cases still run.

`api-v1.1.0.json` was captured with `dir()` from `v1.1.0` against NumPy 2.3.5/2.5.5,
JAX 0.12.1, Torch 2.11.0+cu130 and Torch 2.14.1+cu130. The pytest namespace and
lazy-backend files check those names, the protocol member surface, and the
absence of `array_api_compat.torch` in a fresh XBArray Torch import.

[suite]: https://github.com/data-apis/array-api-tests
