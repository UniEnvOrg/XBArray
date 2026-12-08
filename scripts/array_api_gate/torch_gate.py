"""Run the Torch case registry: parity, warm sync count, fullgraph, capture shards.

Run with a Python that has Torch and this checkout on PYTHONPATH. Subprocesses
contain CUDA capture failure to a shard and retain the failing case in the log.
"""
import argparse
from collections import Counter
from functools import partial
import json
import math
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from cases import build_cases

# Exact case IDs. No capture for any solver which checks its status, or for
# genuinely data-dependent sizes. Count driver waits as well as runtime waits.
KNOWN_SYNC = {
    "asarray[py list]": (1, "host sequence staging; compilation also has a host input"),
    "nonzero": (1, "read output length"),
    "unique_all": (1, "read output length"),
    "unique_counts": (1, "read output length"),
    "unique_inverse": (1, "read output length"),
    "unique_values": (1, "read output length"),
    "repeat[array]": (2, "Torch repeat_interleave computes the output length"),
    "extra.at.set.tensor_comp": (1, "validate the compressed RHS shape"),
    "extra.setdiff1d": (1, "read output length"),
    "extra.union1d": (1, "read output length"),
    "extra.abbreviate_array": (3, "decide output shape and return a Python scalar"),
    "linalg.eig": (53, "native solver; CUPTI counts staging and internal waits for two 3x3 matrices"),
    "linalg.eigvals": (42, "native solver and staging for the same batch as eig"),
    "linalg.eigh": (1, "cuSOLVER status read"),
    "linalg.eigvalsh": (1, "cuSOLVER status read"),
    "linalg.svd": (2, "cuSOLVER status read"),
    "linalg.svdvals": (2, "cuSOLVER status read"),
    "linalg.pinv": (2, "cuSOLVER status read"),
    "linalg.matrix_rank": (2, "cuSOLVER status read"),
    "linalg.matrix_norm[spectral]": (2, "cuSOLVER status read via svdvals"),
}
HOST_ONLY = {
    "from_dlpack": "capsule interop",
    "info.devices": "enumerates devices on the host",
    "extra.abbreviate_array": "conditional host scalar output",
}

RANDOM = frozenset(f"random.{n}" for n in ("uniform", "normal", "exponential", "geometric", "discrete_uniform", "permutation"))



def required_names(xpx):
    from xbarray.backends._implementations._array_api import FFT, INFO, LINALG, MAIN

    at = {f"at.{n}" for n in ("set", "add", "subtract", "multiply", "divide", "power", "min", "max")}
    extras = set(xpx.__all__) - {"testing", "__version__", "at"}
    return MAIN | {f"linalg.{n}" for n in LINALG} | {f"fft.{n}" for n in FFT} | {f"info.{n}" for n in INFO} | at | extras | RANDOM


def check_registry(cases, xpx):
    ids = [label for label, _, _, _ in cases]
    # A binary API with the first standard form must cover all scalar forms.
    scalar_cases = {api: {variant for _, name, variant, _ in cases if api == name}
                    for _, api, variant, _ in cases if variant == "py,A" and api not in {"clip", "where"}}
    assert all({"A,A", "A,py", "py,A", "A,0d"} <= variants for variants in scalar_cases.values())
    assert len(ids) == len(set(ids)), "duplicate registry case"
    missing = required_names(xpx) - {api for _, api, _, _ in cases}
    assert not missing, f"missing coverage: {sorted(missing)}"
    assert (KNOWN_SYNC.keys() | HOST_ONLY.keys()) <= set(ids), "obsolete gate exception"


def assert_equal(torch, actual, expected):
    if isinstance(actual, torch.Tensor):
        torch.testing.assert_close(actual, expected, equal_nan=True)
    elif isinstance(actual, (tuple, list)):
        # Namedtuple type names are implementation details, fields are not.
        assert isinstance(expected, type(actual)) or (isinstance(actual, tuple) and isinstance(expected, tuple))
        assert len(actual) == len(expected)
        assert getattr(actual, "_fields", ()) == getattr(expected, "_fields", ())
        for a, b in zip(actual, expected):
            assert_equal(torch, a, b)
    elif isinstance(actual, dict):
        assert actual.keys() == expected.keys()
        for k in actual:
            assert_equal(torch, actual[k], expected[k])
    elif not (isinstance(actual, float) and math.isnan(actual) and isinstance(expected, float) and math.isnan(expected)):
        assert actual == expected, (actual, expected)


def compat_extras(compat, xpx, xp):
    attrs = {name: partial(getattr(xpx, name), xp=compat)
             for name in xpx.__all__ if name not in {"at", "testing", "__version__", "default_dtype"}}
    attrs["at"] = xpx.at
    attrs["default_dtype"] = partial(xpx.default_dtype, compat)
    attrs.update({n: getattr(xp, n) for n in ("pad_dim", "abbreviate_array", "map_fn_over_arrays", "map_fn_over_arrays_ex")})
    return SimpleNamespace(**attrs)


def reference_draw(torch, name, rng):
    kw = {"device": rng.device, "generator": rng}
    if name == "uniform":
        x = torch.rand((8,), **kw) + 100
        upper = torch.nextafter(torch.tensor(101., device="cpu"), torch.tensor(100., device="cpu")).item()
        return torch.clamp_max(x, upper)
    if name == "normal":
        return torch.normal(2., .5, (8,), **kw)
    if name == "exponential":
        return torch.empty(8, device=rng.device).exponential_(2., generator=rng)
    if name == "geometric":
        return torch.empty(8, dtype=torch.int64, device=rng.device).geometric_(.25, generator=rng)
    if name == "discrete_uniform":
        return torch.randint(0, 7, (8,), **kw)
    return torch.randperm(8, **kw)


def check_random(torch, mode, label, inputs, call):
    rng = inputs["rng"]
    control = torch.Generator(device=rng.device).manual_seed(541)
    rng.manual_seed(541)
    draw = lambda: call(inputs)
    ref = partial(reference_draw, torch, label.split(".")[1], control)
    check = partial(torch.testing.assert_close, rtol=0, atol=0)
    if mode == "parity":
        check(draw(), ref())
        assert torch.equal(rng.get_state(), control.get_state())
    elif mode == "sync":
        check(draw(), ref())  # warm up
        previous = torch.cuda.get_sync_debug_mode()
        try:
            torch.cuda.set_sync_debug_mode("error")
            actual = draw()
        finally:
            torch.cuda.set_sync_debug_mode(previous)
        check(actual, ref())
        actual, waits = wait_count(torch, draw)
        check(actual, ref())
        assert not waits, f"{label}: unexpected waits {dict(waits)}"
    elif mode == "capture":
        draw()  # warm up using the same generator used by the graph
        rng.manual_seed(541)
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        graph.register_generator_state(rng)  # required on 2.11, no-op on 2.14
        with torch.cuda.graph(graph):
            actual = draw()
        for _ in range(2):
            graph.replay()
            check(actual, ref())
    else:
        # Explicit torch.Generator arguments are unsupported by Dynamo.
        return


def reference(torch, xp, compat, xpx, extras, label, fn, inputs):
    # Independent formulas where the baseline lacks support or intentionally
    # differs. This is not a blanket xfail for compat exceptions.
    if label == "vecdot[int]":
        i, j = inputs["i"], inputs["i2"]
        return (i * j).sum(dim=-1, dtype=i.dtype)
    if label == "unique_all":
        i = inputs["i"]
        values, inverse, counts = torch.unique(i.flatten(), return_inverse=True, return_counts=True)
        indices = torch.stack([(i.flatten() == value).nonzero()[0, 0] for value in values])
        return xp.unique_all(i)._replace(values=values, indices=indices, inverse_indices=inverse.view(i.shape), counts=counts)
    if label == "nonzero[static-size]":
        indices = compat.nonzero(inputs["b"])
        return tuple(torch.nn.functional.pad(i, (0, 20 - i.numel()), value=-2) for i in indices)
    if label == "repeat[static-size]":
        return compat.repeat(inputs["f"], inputs["reps"], axis=0)
    if label == "searchsorted[A,py]":
        return torch.searchsorted(inputs["v"], .5)
    if label == "__array_api_version__":
        return "2025.12"
    if label in {"extra.cov", "extra.cov.weighted", "extra.partition", "extra.argpartition"}:
        a, *_, j, _ = inputs["extras"]
        if label == "extra.cov":
            return torch.cov(a.double())
        if label == "extra.cov.weighted":
            return torch.cov(a.double(), fweights=j + 1, aweights=(a[0] + 2).double())
        if label == "extra.partition":
            return torch.sort(a, stable=True).values  # sample rows are already ordered
        return torch.argsort(a, stable=True)
    return fn(extras if label.startswith("extra.") else compat, inputs)


def wait_count(torch, call):
    from torch.profiler import ProfilerActivity, profile, record_function

    torch.cuda.synchronize()
    with profile(activities=(ProfilerActivity.CPU, ProfilerActivity.CUDA)) as prof:
        with record_function("array_api_gate"):
            result = call()
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "trace.json"
        prof.export_chrome_trace(str(path))
        events = json.loads(path.read_text())["traceEvents"]
    mark = next(i for i in events if i.get("ph") == "X" and i["name"] == "array_api_gate")
    return result, Counter(i["name"] for i in events if i.get("ph") == "X"
                           and i.get("cat") in ("cuda_runtime", "cuda_driver")
                           and mark["ts"] <= i["ts"] < mark["ts"] + mark["dur"]
                           and "synchron" in i["name"].lower())


def worker(args):
    import array_api_extra as xpx
    import torch
    from xbarray.backends._implementations import pytorch as xp
    from array_api_compat import torch as compat

    if args.device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA required for this shard")
    inputs, cases = build_cases(args.device)
    check_registry(cases, xpx)
    reference_extras = compat_extras(compat, xpx, xp)
    for num, (label, _, _, fn) in enumerate(cases):
        if num % args.shards != args.shard or args.only and label not in args.only:
            continue
        print(f"{args.mode} {label}", flush=True)

        def call(arrays):
            return fn(xp, arrays)

        if label in RANDOM:
            check_random(torch, args.mode, label, inputs, call)
            continue
        expected = call(inputs)
        if args.mode == "parity":
            ref = reference(torch, xp, compat, xpx, reference_extras, label, fn, inputs)
            assert_equal(torch, expected, ref)
        elif args.mode == "capture":
            if label not in KNOWN_SYNC and label not in HOST_ONLY:
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    actual = call(inputs)
                graph.replay()
                assert_equal(torch, actual, expected)
        elif args.mode == "sync":
            if label not in HOST_ONLY or label in KNOWN_SYNC:
                if label not in KNOWN_SYNC:
                    mode = torch.cuda.get_sync_debug_mode()
                    try:
                        torch.cuda.set_sync_debug_mode("error")
                        actual = call(inputs)
                    finally:
                        torch.cuda.set_sync_debug_mode(mode)
                    assert_equal(torch, actual, expected)
                actual, waits = wait_count(torch, lambda: call(inputs))
                assert_equal(torch, actual, expected)
                limit = KNOWN_SYNC.get(label, (0, "fixed shape"))[0]
                assert waits.total() <= limit, f"{label}: {dict(waits)} exceeds {limit}"
        elif label not in HOST_ONLY:
            torch._dynamo.reset()
            with torch._dynamo.config.patch(capture_dynamic_output_shape_ops=True):
                compiled = torch.compile(call, fullgraph=True, backend="inductor")
                assert_equal(torch, compiled(inputs), expected)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=("parity", "compile", "sync", "capture"))
    parser.add_argument("device", choices=("cpu", "cuda"))
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int)
    parser.add_argument("--only", nargs="*")
    args = parser.parse_args()
    if args.mode in ("sync", "capture") and args.device != "cuda":
        parser.error("CUDA is required for sync and capture")
    if args.shard is not None:
        worker(args)
    else:
        code = 0
        for shard in range(args.shards):
            cmd = [sys.executable, __file__, *sys.argv[1:], "--shard", str(shard)]
            status = subprocess.run(cmd).returncode
            code = code or int(status != 0)
        return code
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
