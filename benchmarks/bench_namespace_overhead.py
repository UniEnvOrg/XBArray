"""Report warmed host enqueue time for the Torch namespace registry.

Example: PYTHONPATH=. python benchmarks/bench_namespace_overhead.py > timings.tsv
CUDA is synchronized outside each timed batch, not per invocation. Native calls
whose parameters differ from the Array API are marked unavailable, not adapted.
"""
import argparse
import gc
from pathlib import Path
import statistics
import subprocess
import sys
import time
import warnings

import torch
from array_api_compat import torch as compat
from xbarray.backends._implementations import pytorch as xp

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts/array_api_gate"))
from cases import build_cases
from torch_gate import HOST_ONLY, KNOWN_SYNC


def measure(call, repeats):
    torch.cuda.synchronize()
    start = time.perf_counter_ns()
    for _ in range(repeats):
        call()
    elapsed = time.perf_counter_ns() - start
    torch.cuda.synchronize()
    return elapsed / repeats / 1000


def import_ms(*, load_root):
    before = "import xbarray; " if load_root else ""
    code = ("import torch, array_api_compat, array_api_extra, time; " + before +
            "start = time.perf_counter_ns(); "
            "from xbarray.backends._implementations import pytorch; "
            "print((time.perf_counter_ns() - start) / 1e6)")
    return statistics.median(float(subprocess.check_output([sys.executable, "-c", code], text=True))
                             for _ in range(5))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repeats", type=int, default=1000)
    parser.add_argument("--samples", type=int, default=7)
    args = parser.parse_args()
    inputs, cases = build_cases("cuda")
    rows = {}
    aliases = 0
    gc.disable()
    warnings.simplefilter("ignore")
    try:
        for label, api, _, fn in cases:
            if (label in KNOWN_SYNC or label in HOST_ONLY or label.startswith(("extra.", "random.", "info."))
                    or not callable(getattr(xp, api.split(".")[0], None))):
                continue
            times = {}
            alias = "." not in api and getattr(xp, api, None) is getattr(torch, api, None)
            aliases += int(alias)
            calls = {}
            for name, module in (("xbarray", xp), ("compat", compat), ("native", torch)):
                def call(module=module):
                    return fn(module, inputs)

                try:
                    call()
                except (AttributeError, RuntimeError, ValueError, TypeError, NotImplementedError):
                    if name == "xbarray":
                        raise
                    continue
                times[name] = []
                calls[name] = call
            for idx in range(args.samples):
                order = list(calls) if idx % 2 == 0 else list(reversed(calls))
                for name in order:
                    times[name].append(measure(calls[name], args.repeats))
            rows[label] = (alias, {name: statistics.median(data) for name, data in times.items()})
    finally:
        gc.enable()
    print("case\tnative_alias\txbarray_us\tcompat_us\tnative_us\txbarray_minus_compat_us")
    compat_diff, native_diff = [], []
    for label, (alias, times) in rows.items():
        extra = times["xbarray"] - times["compat"] if "compat" in times else float("nan")
        if "compat" in times and not alias:
            compat_diff.append(extra)
        if "native" in times and not alias:
            native_diff.append(times["xbarray"] - times["native"])
        print(f"{label}\t{alias}\t" + "\t".join(f"{times.get(n, float('nan')):.3f}"
              for n in ("xbarray", "compat", "native")) + f"\t{extra:+.3f}")
    print(f"# torch={torch.__version__}; gpu={torch.cuda.get_device_name()}; "
          f"direct aliases={aliases}; median vs compat ({len(compat_diff)} cases)="
          f"{statistics.median(compat_diff):+.3f} us; median vs native ({len(native_diff)} cases)="
          f"{statistics.median(native_diff):+.3f} us; "
          f"import including xbarray root={import_ms(load_root=False):.3f} ms; "
          f"namespace-only import={import_ms(load_root=True):.3f} ms")


if __name__ == "__main__":
    main()
