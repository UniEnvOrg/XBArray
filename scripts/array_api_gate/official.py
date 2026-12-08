"""Paired Array API 2025.12 gate; invoke with the backend's Python interpreter.

Example: python scripts/array_api_gate/official.py /tmp/array-api-tests torch cuda /tmp/torch-cuda
Run separately for Torch 2.11 and 2.14. No packages are installed by this runner.
"""
import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import subprocess
import sys

SUITE = "a25c14f825288e96304ec5ba8c9c135394c776c6"
SPEC = "5f847a3858875c682ae901aa22b0413bf24be9da"
HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
REFERENCES = {"torch": "array_api_compat.torch", "jax": "jax.numpy", "numpy": "array_api_compat.numpy"}


def ids(path):
    return {line for line in path.read_text().splitlines() if line and not line.startswith("#")}


def revision(path):
    return subprocess.check_output(["git", "-C", path, "rev-parse", "HEAD"], text=True).strip()


def load_report(path):
    report = json.loads(path.read_text())
    return {row["nodeid"]: row["outcome"] for row in report["tests"]}


def run(args, mode, path):
    module = REFERENCES[args.backend] if mode == "ref" else (
        "xbarray.backends._implementations." + ("pytorch" if args.backend == "torch" else args.backend)
    )
    cuda = args.device == "cuda"
    if cuda and args.backend == "torch":
        module = f"exec('import torch; torch.set_default_device(\"cuda\"); import {module} as xp')"
    folder = args.output / mode
    log = folder / (path.stem + ".log")
    report = folder / (path.stem + ".json")
    env = dict(os.environ, ARRAY_API_TESTS_MODULE=module, ARRAY_API_TESTS_VERSION="2025.12",
               PYTHONPATH=os.pathsep.join(map(str, [ROOT, HERE, *args.deps])), PYTHONNOUSERSITE="1",
               PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1",
               MKL_NUM_THREADS="1", PYTHONHASHSEED="0", JAX_ENABLE_X64="1", XLA_PYTHON_CLIENT_PREALLOCATE="false",
               JAX_PLATFORMS="cuda,cpu" if cuda else "cpu")
    env.setdefault("XLA_PYTHON_CLIENT_MEM_FRACTION", ".08")
    env.pop("ARRAY_API_TESTS_XFAIL_MARK", None)
    if not cuda:
        env["CUDA_VISIBLE_DEVICES"] = ""
    skip = HERE / "jax-cuda-skips.txt" if cuda and args.backend == "jax" else folder / "none.txt"
    command = [sys.executable, "-m", "pytest", "-q", "-ra", "--tb=short", "--disable-warnings",
               "-p", "_hypothesis_pytestplugin", "-p", "pytest_jsonreport.plugin", "-p", "pair_examples",
               "-o", f"cache_dir={folder / '.pytest_cache'}", "--json-report", f"--json-report-file={report}",
               "--disable-deadline", "--hypothesis-seed=6037", "--max-examples=200",
               f"--skips-file={skip}", f"--xfails-file={folder / 'none.txt'}", str(path)]
    with log.open("w") as output:
        status = subprocess.run(command, cwd=args.suite, env=env, stdout=output,
                                stderr=subprocess.STDOUT, timeout=2400).returncode
    if status not in (0, 1) or not report.is_file():
        raise RuntimeError(f"{mode}/{path.stem}: abnormal exit {status}; see {log}")
    result = load_report(report)
    if not result or (status == 1 and "failed" not in result.values()):
        raise RuntimeError(f"{mode}/{path.stem}: incomplete test results; see {log}")
    print(mode, path.stem, dict(Counter(result.values())), flush=True)
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", type=Path)
    parser.add_argument("backend", choices=REFERENCES)
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--deps", action="append", type=Path, default=[], help="test-only dependency path")
    parser.add_argument("--jobs", type=int, default=2)
    parser.add_argument("--check-reports", action="store_true", help="revalidate a completed run against the current allowlist")
    args = parser.parse_args()
    args.suite = args.suite.resolve()
    args.output = args.output.resolve()
    if (revision(args.suite), revision(args.suite / "array-api")) != (SUITE, SPEC):
        parser.error(f"expected suite {SUITE} with spec submodule {SPEC}")
    if args.backend == "numpy" and args.device == "cuda":
        parser.error("NumPy has no CUDA cell")
    if args.device == "cuda" and not args.check_reports:
        if args.backend == "torch":
            import torch
            assert torch.cuda.is_available(), "Torch CUDA is not available"
        else:
            import jax
            assert jax.default_backend() == "gpu", "JAX CUDA is not available"
    files = sorted((args.suite / "array_api_tests").glob("test_*.py"), key=lambda p: -p.stat().st_size)
    if args.check_reports:
        results = {mode: {k: v for p in files for k, v in load_report(args.output / mode / (p.stem + ".json")).items()}
                   for mode in ("xb", "ref")}
    else:
        for mode in ("xb", "ref"):
            (args.output / mode).mkdir(parents=True, exist_ok=True)
            (args.output / mode / "none.txt").write_text("")
        with ThreadPoolExecutor(max_workers=args.jobs) as pool:
            pending = {(mode, p): pool.submit(run, args, mode, p.relative_to(args.suite))
                       for p in files for mode in ("xb", "ref")}
            results = {mode: {k: v for p in files for k, v in pending[mode, p].result().items()}
                       for mode in ("xb", "ref")}
    xb, ref = results["xb"], results["ref"]
    fails = {k for k, outcome in xb.items() if outcome == "failed"}
    allowed = ids(HERE / f"{args.backend}-xfails.txt")
    failures = sorted(k for k in fails if ref.get(k) != "failed" or k not in allowed)
    lost = sorted(k for k, outcome in ref.items() if outcome == "passed" and xb.get(k) in (None, "skipped"))
    for k in failures:
        print(f"Unexpected failure (reference={ref.get(k)}): {k}")
    for k in lost:
        print(f"Missing coverage (reference passed): {k}")
    expected_skip = ids(HERE / "jax-cuda-skips.txt") if (args.backend, args.device) == ("jax", "cuda") else set()
    actual_skip = {k for k, outcome in xb.items() if outcome == "skipped" and k.startswith("array_api_tests/test_dlpack.py::")}
    if actual_skip != expected_skip:
        print(f"DLPack skip mismatch: expected {sorted(expected_skip)}, observed {sorted(actual_skip)}")
    print("XBArray:", dict(Counter(xb.values())), "reference:", dict(Counter(ref.values())),
          f"({len(fails) - len(failures)} expected failures)")
    return int(bool(failures or lost or actual_skip != expected_skip))


if __name__ == "__main__":
    raise SystemExit(main())
