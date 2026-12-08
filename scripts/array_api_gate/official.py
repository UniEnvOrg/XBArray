"""Run the pinned Array API 2025.12 suite against XBArray and its reference.

Example: python scripts/array_api_gate/official.py /tmp/array-api-tests torch cuda /tmp/torch-cuda
Run separately with each framework's interpreter. This runner installs nothing.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import hashlib
from importlib.metadata import version
import json
import os
import re
from pathlib import Path
import subprocess
import sys

SUITE = "a25c14f825288e96304ec5ba8c9c135394c776c6"
SPEC = "5f847a3858875c682ae901aa22b0413bf24be9da"
API = "2025.12"
EXAMPLES = 200
SEED = 6037
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REFERENCES = {"torch": "array_api_compat.torch", "jax": "jax.numpy", "numpy": "array_api_compat.numpy"}


def revision(path):
    return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()


def digest(nodes):
    return hashlib.sha256("\n".join(sorted(nodes)).encode()).hexdigest()


def module_name(backend, mode):
    if mode == "ref":
        return REFERENCES[backend]
    return "xbarray.backends._implementations." + ("pytorch" if backend == "torch" else backend)


def cell(args, mode):
    return {"backend": args.backend, "version": args.version, "device": args.device,
            "module": module_name(args.backend, mode), "suite": SUITE, "spec": SPEC,
            "api": API, "examples": EXAMPLES, "seed": SEED, "deadline_disabled": True}


def inventory(path, backend):
    # Exact sorted node IDs of the pinned suite, hashed per shard. Only dtype
    # parameter IDs differ by backend (Torch dtype1 vs int16, etc.).
    return INVENTORY["torch_dtype_nodes" if path.stem == "test_data_type_functions" and backend == "torch"
                     else path.stem]


def skipped_nodes(args):
    prefix = "array_api_tests/"
    skips = {prefix + f"test_operators_and_elementwise_functions.py::test_remainder[{case}]": "flaky"
             for case in ("remainder(x1, x2)", "__mod__(x1, x2)", "__mod__(x, s)",
                          "__imod__(x1, x2)", "__imod__(x, s)")}
    signatures = {
        "torch": {"test_func_signature[moveaxis]": "source", "test_func_signature[tile]": "repetitions",
                  "test_extension_func_signature[fft.fftfreq]": "n", "test_extension_func_signature[fft.rfftfreq]": "n"},
        "jax": {"test_func_signature[can_cast]": "from_"},
        "numpy": {"test_func_signature[can_cast]": "from_", "test_func_signature[concat]": "arrays",
                  "test_func_signature[result_type]": "arrays_and_dtypes", "test_func_signature[where]": "condition",
                  "test_array_method_signature[to_device]": "device"},
    }
    skips.update({prefix + "test_signatures.py::" + name: f"We have no argument specified for '{param}'."
                  for name, param in signatures[args.backend].items()})
    if args.waive_jax_dlpack:
        skips[prefix + "test_dlpack.py::test_from_dlpack"] = "--skips-file ("
    return skips


def load_report(args, mode, path, status=None):
    file = args.output / mode / (path.stem + ".json")
    report = json.loads(file.read_text())

    def require(ok, reason):
        if not ok:
            raise ValueError(f"{file}: {reason}")

    meta = report.get("xbarray_gate", {})
    require(meta.get("cell") == cell(args, mode), "missing or mismatched cell and run configuration")
    dlpack_shard = args.waive_jax_dlpack and path.stem == "test_dlpack"
    if dlpack_shard:
        require(meta.get("same_device_dlpack") is True, "missing JAX same-device DLPack probe")

    rows = report["tests"]
    nodes = [r["nodeid"] for r in rows]
    count, fingerprint = inventory(path, args.backend)
    for stage, seen in (("collection", meta.get("collected", [])), ("starts", meta.get("started", [])), ("execution", nodes)):
        # JSONReport collapses duplicate test IDs; validate actual collection too.
        require(len(seen) == count and digest(seen) == fingerprint,
                f"wrong {stage} inventory ({len(seen)} of {count}, or wrong node IDs)")
    require(all(c["outcome"] == "passed" for c in report["collectors"]), "collection error or skip")
    summary = report["summary"]
    require(summary.get("collected") == count and summary.get("total") == count
            and not summary.get("deselected", 0), "partial or deselected run")
    allowed_skips = skipped_nodes(args)
    results = {}
    for row in rows:
        node, outcome = row["nodeid"], row["outcome"]
        setup, call, teardown = (row.get(phase, {}).get("outcome") for phase in ("setup", "call", "teardown"))
        require(outcome in ("passed", "failed", "skipped"), f"unexpected outcome {outcome!r} at {node}")
        valid = (setup, call) == ("passed", outcome) or (outcome == "skipped" and (setup, call) == ("skipped", None))
        require(valid and teardown == "passed", f"incomplete run or setup/teardown error at {node}")
        failure = None
        if outcome == "skipped":
            reason = row["metadata"]["xbarray_skip"]
            require(node in allowed_skips and reason.startswith(allowed_skips[node]), f"unexpected skip at {node}: {reason}")
        elif outcome == "failed":
            failure = row["metadata"].get("xbarray_failures")
            require(isinstance(failure, list) and failure and all(isinstance(s, str) and s for s in failure),
                    f"missing failure signatures at {node}")
        results[node] = outcome, failure
    if dlpack_shard:
        require(results["array_api_tests/test_dlpack.py::test_from_dlpack"][0] == "skipped",
                "JAX cross-device DLPack waiver was not applied")
    counts = Counter(outcome for outcome, _ in results.values())
    require({k: v for k, v in summary.items() if k not in ("collected", "total", "deselected")} == counts,
            "inconsistent outcome summary")
    expected_status = int(any(outcome == "failed" for outcome, _ in results.values()))
    require(report["exitcode"] == expected_status and (status is None or status == expected_status), "abnormal exit")
    print(mode, path.stem, dict(counts), flush=True)
    return results


def run(args, mode, path):
    module = module_name(args.backend, mode)
    cuda = args.device == "cuda"
    if cuda and args.backend == "torch":
        module = f"exec('import torch; torch.set_default_device(\"cuda\"); import {module} as xp')"
    folder = args.output / mode
    log = folder / (path.stem + ".log")
    report = folder / (path.stem + ".json")
    report.unlink(missing_ok=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("PYTEST_", "ARRAY_API_TESTS_", "HYPOTHESIS_"))}
    env.update(ARRAY_API_TESTS_MODULE=module, ARRAY_API_TESTS_VERSION=API, XBARRAY_GATE_BACKEND=args.backend,
               XBARRAY_GATE_DLPACK="1" if args.waive_jax_dlpack and path.stem == "test_dlpack" else "0",
               PYTHONPATH=os.pathsep.join(map(str, [ROOT, HERE, *args.deps])), PYTHONNOUSERSITE="1",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONHASHSEED="0", JAX_ENABLE_X64="1", XLA_PYTHON_CLIENT_PREALLOCATE="false",
               JAX_PLATFORMS="cuda,cpu" if cuda else "cpu")
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".08")
    if not cuda:
        env["CUDA_VISIBLE_DEVICES"] = ""
    skip = HERE / "jax-cuda-skips.txt" if args.waive_jax_dlpack else folder / "none.txt"
    command = [sys.executable, "-m", "pytest", "-c", "pytest.ini", "-q", "-ra", "--tb=short", "--disable-warnings",
               "-p", "_hypothesis_pytestplugin", "-p", "pytest_jsonreport.plugin", "-p", "pair_examples",
               "-o", f"cache_dir={folder / '.pytest_cache'}", "--json-report", f"--json-report-file={report}",
               "--disable-deadline", f"--hypothesis-seed={SEED}", f"--max-examples={EXAMPLES}",
               f"--skips-file={skip}", f"--xfails-file={folder / 'none.txt'}", str(path)]
    with log.open("w") as output:
        status = subprocess.run(command, cwd=args.suite, env=env, stdout=output,
                                stderr=subprocess.STDOUT, timeout=2400).returncode
    if status not in (0, 1) or not report.is_file():
        raise RuntimeError(f"{mode}/{path.stem}: abnormal exit {status}; see {log}")
    return load_report(args, mode, path, status)


def normalize_head(head):
    # JAX ACOSH on finite real + NaN imaginary keeps a finite real part;
    # its actual magnitude depends on the generated input, not the bug.
    head = re.sub(r"^AssertionError: out=\([+-]?[0-9.eE+-]+\+nanj\)(, but should be NaN \+ NaN j \[acosh\(\)\]$)",
                  r"AssertionError: out=(<finite>+nanj)\1", head)
    return re.sub(r"(?:cuda:|CudaDevice\(id=)[0-9]+", lambda m: m[0].rstrip("0123456789") + "<device>", head).rstrip()


def read_allowlist(backend, device):
    allowed = {}
    for line in (HERE / f"{backend}-xfails.txt").read_text().splitlines():
        if not line or line.startswith("#"):
            continue
        node, scope, signatures, *reference = line.split("\t")
        if scope not in ("both", "cpu", "cuda"):
            raise ValueError(f"invalid xfail scope {scope!r}: {node}")
        if scope in (device, "both"):
            if node in allowed:
                raise ValueError(f"duplicate xfail: {node}")
            if len(reference) > 1:
                raise ValueError(f"extra xfail columns: {node}")
            heads = [json.loads(col) for col in (signatures, reference[0] if reference else signatures)]
            if any(not isinstance(side, list) or not side or not all(isinstance(h, str) and h for h in side) for side in heads):
                raise ValueError(f"missing xfail signatures: {node}")
            allowed[node] = tuple(set(side) for side in heads)
    return allowed


def compare(args, xb, ref):
    allowed = read_allowlist(args.backend, args.device)
    failures = {}
    for node, (outcome, signatures) in xb.items():
        control, control_signatures = ref[node]
        if outcome == "failed":
            xb_heads, ref_heads = allowed.get(node, (set(), set()))
            if set(signatures) - xb_heads:
                failures[node] = f"Unexpected XBArray failure: {signatures}"
            elif control != "failed" or set(control_signatures) - ref_heads:
                failures[node] = f"Reference did not reproduce an allowed failure ({control}): {control_signatures}"
        if outcome == "skipped" and control != "skipped":
            failures[node] = "XBArray skipped a test that ran on the reference"
    for node in allowed:
        if node not in failures and (xb.get(node, (None,))[0] != "failed" or ref.get(node, (None,))[0] != "failed"):
            failures[node] = "Unused xfail: requires a failure in both runs for this device"
    for node, reason in sorted(failures.items()):
        print(f"{reason}: {node}")
    print("XBArray:", dict(Counter(o for o, _ in xb.values())),
          "reference:", dict(Counter(o for o, _ in ref.values())))
    return int(bool(failures))


INVENTORY = json.loads((HERE / "node-inventory.json").read_text())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("backend", choices=REFERENCES)
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--deps", action="append", type=Path, default=[], help="test-only dependency path")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--check-reports", action="store_true", help="revalidate a completed run with this interpreter")
    args = parser.parse_args()
    args.suite, args.output = args.suite.resolve(), args.output.resolve()
    args.deps = [p.resolve() for p in args.deps]
    args.version = version(args.backend)
    args.waive_jax_dlpack = ((args.backend, args.device, args.version) == ("jax", "cuda", "0.12.1")
                             and version("jaxlib") == "0.12.1")
    if (revision(args.suite), revision(args.suite / "array-api")) != (SUITE, SPEC):
        parser.error(f"expected suite {SUITE} with spec submodule {SPEC}")
    if args.backend == "numpy" and args.device == "cuda":
        parser.error("NumPy has no CUDA cell")
    files = sorted((args.suite / "array_api_tests").glob("test_*.py"), key=lambda p: -p.stat().st_size)
    if {p.stem for p in files} != INVENTORY.keys() - {"torch_dtype_nodes"}:
        parser.error("suite shard inventory changed")
    files = [p.relative_to(args.suite) for p in files]
    try:
        if args.check_reports:
            results = {mode: {k: v for p in files for k, v in load_report(args, mode, p).items()}
                       for mode in ("xb", "ref")}
        else:
            for mode in ("xb", "ref"):
                (args.output / mode).mkdir(parents=True, exist_ok=True)
                (args.output / mode / "none.txt").write_text("")
            with ThreadPoolExecutor(max_workers=args.jobs) as pool:
                pending = {(mode, p): pool.submit(run, args, mode, p) for p in files for mode in ("xb", "ref")}
                results = {mode: {k: v for p in files for k, v in pending[mode, p].result().items()}
                           for mode in ("xb", "ref")}
        return compare(args, results["xb"], results["ref"])
    except (OSError, KeyError, TypeError, ValueError, RuntimeError, subprocess.TimeoutExpired) as exc:
        print(f"Array API gate failed: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
