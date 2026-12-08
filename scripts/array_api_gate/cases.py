"""Deterministic valid inputs for the torch Array API release gate."""

# Contract independent of build_cases: losing even all variants for one name
# must be reported, not inferred as "this operation doesn't support scalars".
_BINARY_SCALARS = """
add atan2 bitwise_and bitwise_left_shift bitwise_or bitwise_right_shift bitwise_xor
copysign divide equal floor_divide greater greater_equal hypot less less_equal
logaddexp logical_and logical_or logical_xor maximum minimum multiply nextafter
not_equal pow remainder subtract isin result_type
""".split()
REQUIRED_VARIANTS = {
    **{name: {"A,A", "A,py", "py,A", "A,0d"} for name in _BINARY_SCALARS},
    "searchsorted": {"A,A", "A,py", "A,0d", "sorter"},
    "where": {"A,A", "A,py", "py,A", "A,0d", "py,py"},
    "clip": {"py,py", "None,py", "A,py", "py,A", "py,0d", "A,A", "int py,py", "None,None"},
    "asarray": {"tensor", "tensor,copy", "tensor,dtype", "py scalar", "py list"},
}


def metadata(x):
    return x.shape, x.dtype, x.device


def build_cases(dev):
    import torch
    g = torch.Generator(device=dev).manual_seed(0)
    def rn(*s, dtype=torch.float32):
        return torch.rand(*s, generator=g, device=dev, dtype=dtype)
    T = {}
    T["f"] = rn(4, 5) * 2 - 1
    T["f2"] = rn(4, 5) * 2 - 1
    T["fp"] = rn(4, 5) * 0.8 + 0.1
    T["fnan"] = torch.where(T["f"] > 0.5, torch.full_like(T["f"], float("nan")), T["f"])
    T["i"] = torch.randint(0, 10, (4, 5), generator=g, device=dev, dtype=torch.int32)
    T["i2"] = torch.randint(0, 10, (4, 5), generator=g, device=dev, dtype=torch.int32)
    T["b"] = T["f"] > 0
    T["b2"] = T["f2"] > 0
    T["s0"] = torch.tensor(0.5, device=dev)
    T["si0"] = torch.tensor(3, device=dev, dtype=torch.int32)
    T["sb0"] = torch.tensor(True, device=dev)
    T["row"] = rn(5)
    T["v"] = torch.sort(rn(6)).values
    T["q"] = rn(3)
    T["idx"] = torch.tensor([0, -1, 2], device=dev)
    T["idx2"] = torch.randint(0, 5, (4, 2), generator=g, device=dev)
    T["e1"] = rn(1, 5)
    a = rn(2, 3, 3)
    T["m"] = a
    T["spd"] = a @ a.mT + 3 * torch.eye(3, device=dev)
    T["rhs"] = rn(2, 3)
    T["a3"], T["b3"] = rn(4, 3), rn(4, 3)
    T["c"] = torch.complex(rn(8), rn(8))
    T["c2"] = torch.complex(rn(4, 8), rn(4, 8))
    T["reps"] = torch.tensor([1, 2, 0, 1], device=dev)
    T["mask"] = T["b"]
    T["rng"] = torch.Generator(device=dev).manual_seed(541)

    C = []  # (case_id, api, variant, fn(xp, T))
    def add(api, fn, variant="", cid=None):
        C.append((cid or (api + (f"[{variant}]" if variant else "")), api, variant, fn))

    unary = {
        "abs": "f", "acos": "fp", "asin": "fp", "asinh": "f", "atan": "f", "atanh": "fp",
        "bitwise_invert": "i", "ceil": "f", "conj": "c", "cos": "f", "cosh": "f", "exp": "f",
        "expm1": "f", "floor": "f", "imag": "c", "isfinite": "f", "isinf": "f", "isnan": "f",
        "log": "fp", "log10": "fp", "log1p": "fp", "log2": "fp", "logical_not": "b",
        "negative": "f", "positive": "f", "real": "c", "reciprocal": "fp", "round": "f",
        "sign": "fnan", "signbit": "f", "sin": "f", "sinh": "f", "sqrt": "fp", "square": "f",
        "tan": "f", "tanh": "f", "trunc": "f",
    }
    for name, arg in unary.items():
        add(name, (lambda n, a: lambda xp, T: getattr(xp, n)(T[a]))(name, arg))
    add("acosh", lambda xp, T: xp.acosh(T["fp"] + 1))
    add("sign", lambda xp, T: xp.sign(T["c"]), "complex")

    # binary: (array arg key, other key, python scalar, 0-d tensor key)
    binary = {
        "add": ("f", "f2", 1.0, "s0"), "atan2": ("f", "f2", 0.5, "s0"),
        "bitwise_and": ("i", "i2", 3, "si0"), "bitwise_left_shift": ("i", "i2", 1, "si0"),
        "bitwise_or": ("i", "i2", 3, "si0"), "bitwise_right_shift": ("i", "i2", 1, "si0"),
        "bitwise_xor": ("i", "i2", 3, "si0"), "copysign": ("f", "f2", -1.0, "s0"),
        "divide": ("f", "fp", 2.0, "s0"), "equal": ("f", "f2", 0.5, "s0"),
        "floor_divide": ("f", "fp", 2.0, "s0"), "greater": ("f", "f2", 0.5, "s0"),
        "greater_equal": ("f", "f2", 0.5, "s0"), "hypot": ("f", "f2", 0.5, "s0"),
        "less": ("f", "f2", 0.5, "s0"), "less_equal": ("f", "f2", 0.5, "s0"),
        "logaddexp": ("f", "f2", 0.5, "s0"), "logical_and": ("b", "b2", True, "sb0"),
        "logical_or": ("b", "b2", False, "sb0"), "logical_xor": ("b", "b2", True, "sb0"),
        "maximum": ("f", "f2", 0.5, "s0"), "minimum": ("f", "f2", 1.0, "s0"),
        "multiply": ("f", "f2", 2.0, "s0"), "nextafter": ("f", "f2", 1.0, "s0"),
        "not_equal": ("f", "f2", 0.5, "s0"), "pow": ("fp", "f2", 2.0, "s0"),
        "remainder": ("f", "fp", 0.3, "s0"), "subtract": ("f", "f2", 1.0, "s0"),
    }
    for name, (a, b, sc, s0) in binary.items():
        add(name, (lambda n, a, b: lambda xp, T: getattr(xp, n)(T[a], T[b]))(name, a, b), "A,A")
        add(name, (lambda n, a, sc: lambda xp, T: getattr(xp, n)(T[a], sc))(name, a, sc), "A,py")
        add(name, (lambda n, a, sc: lambda xp, T: getattr(xp, n)(sc, T[a]))(name, a, sc), "py,A")
        add(name, (lambda n, a, s0: lambda xp, T: getattr(xp, n)(T[a], T[s0]))(name, a, s0), "A,0d")

    add("clip", lambda xp, T: xp.clip(T["f"], -0.5, 0.5), "py,py")
    add("clip", lambda xp, T: xp.clip(T["f"], None, 0.5), "None,py")
    add("clip", lambda xp, T: xp.clip(T["f"], T["f2"], 0.9), "A,py")
    add("clip", lambda xp, T: xp.clip(T["f"], -1., T["f2"]), "py,A")
    add("clip", lambda xp, T: xp.clip(T["f"], -1., T["s0"]), "py,0d")
    add("clip", lambda xp, T: xp.clip(T["f"], T["f2"], T["f2"] + 1), "A,A")
    add("clip", lambda xp, T: xp.clip(T["i"], 2, 7), "int py,py")
    add("where", lambda xp, T: xp.where(T["b"], T["f"], T["f2"]), "A,A")
    add("where", lambda xp, T: xp.where(T["b"], T["f"], 0.0), "A,py")
    add("where", lambda xp, T: xp.where(T["b"], 1.0, 0.0), "py,py")
    add("where", lambda xp, T: xp.where(T["b"], T["f"], T["s0"]), "A,0d")

    # creation
    add("arange", lambda xp, T: xp.arange(10, device=dev))
    add("arange", lambda xp, T: xp.arange(0.0, 1.0, 0.25, device=dev), "float")
    add("asarray", lambda xp, T: xp.asarray(T["f"]), "tensor")
    add("asarray", lambda xp, T: xp.asarray(T["f"], copy=True), "tensor,copy")
    add("asarray", lambda xp, T: xp.asarray(T["f"], dtype=xp.float64), "tensor,dtype")
    add("asarray", lambda xp, T: xp.asarray(1.5, device=dev), "py scalar")
    add("asarray", lambda xp, T: xp.asarray([1.0, 2.0], device=dev), "py list")
    add("empty", lambda xp, T: metadata(xp.empty((3, 4), device=dev)))
    add("empty_like", lambda xp, T: metadata(xp.empty_like(T["f"])))
    add("eye", lambda xp, T: xp.eye(3, 4, k=1, device=dev))
    add("from_dlpack", lambda xp, T: xp.from_dlpack(T["f"]))
    add("full", lambda xp, T: xp.full((3, 4), 2.0, device=dev))
    add("full", lambda xp, T: xp.full(3, 2.0, device=dev), "int shape")
    add("full_like", lambda xp, T: xp.full_like(T["f"], 2.0))
    add("linspace", lambda xp, T: xp.linspace(0.0, 1.0, 5, device=dev, endpoint=False))
    add("meshgrid", lambda xp, T: xp.meshgrid(T["q"], T["row"], indexing="xy"))
    add("ones", lambda xp, T: xp.ones((3, 4), device=dev))
    add("ones_like", lambda xp, T: xp.ones_like(T["f"]))
    add("tril", lambda xp, T: xp.tril(T["m"], k=-1))
    add("triu", lambda xp, T: xp.triu(T["m"], k=1))
    add("zeros", lambda xp, T: xp.zeros((3, 4), device=dev))
    add("zeros_like", lambda xp, T: xp.zeros_like(T["f"]))

    # data types
    add("astype", lambda xp, T: xp.astype(T["f"], xp.int32))
    add("astype", lambda xp, T: xp.astype(T["f"], xp.float32, copy=False), "noop")
    add("can_cast", lambda xp, T: xp.can_cast(xp.float32, xp.int32))
    add("finfo", lambda xp, T: xp.finfo(xp.float32).eps)
    add("iinfo", lambda xp, T: xp.iinfo(xp.int32).max)
    add("isdtype", lambda xp, T: xp.isdtype(xp.float32, "real floating"))
    add("result_type", lambda xp, T: xp.result_type(T["i"], T["f"]), "A,A")
    add("result_type", lambda xp, T: xp.result_type(T["f"], 1.0), "A,py")
    add("result_type", lambda xp, T: xp.result_type(1.0, T["f"]), "py,A")
    add("result_type", lambda xp, T: xp.result_type(T["f"], T["s0"]), "A,0d")
    add("result_type", lambda xp, T: xp.result_type(xp.uint8, xp.int8), "dtypes")
    add("result_type", lambda xp, T: xp.result_type(T["s0"], T["i"]), "0d,A")

    # indexing
    add("take", lambda xp, T: xp.take(T["f"], T["idx"], axis=1))
    add("take_along_axis", lambda xp, T: xp.take_along_axis(T["f"], -T["idx2"], axis=1))

    # linear algebra (main namespace)
    add("matmul", lambda xp, T: xp.matmul(T["m"], T["m"]))
    add("matrix_transpose", lambda xp, T: xp.matrix_transpose(T["m"]))
    add("tensordot", lambda xp, T: xp.tensordot(T["m"], T["m"][0], axes=1))
    add("vecdot", lambda xp, T: xp.vecdot(T["f"], T["f2"]))
    add("vecdot", lambda xp, T: xp.vecdot(T["i"], T["i2"]), "int")

    # manipulation
    add("broadcast_arrays", lambda xp, T: xp.broadcast_arrays(T["f"], T["row"]))
    add("broadcast_shapes", lambda xp, T: xp.broadcast_shapes((4, 1), (1, 5)))
    add("broadcast_to", lambda xp, T: xp.broadcast_to(T["row"], (4, 5)))
    add("concat", lambda xp, T: xp.concat([T["f"], T["f2"]], axis=0))
    add("concat", lambda xp, T: xp.concat([T["f"], T["f2"]], axis=None), "axis=None")
    add("expand_dims", lambda xp, T: xp.expand_dims(T["f"], axis=0))
    add("expand_dims", lambda xp, T: xp.expand_dims(T["f"], axis=(0, 3)), "tuple")
    add("flip", lambda xp, T: xp.flip(T["f"], axis=1))
    add("moveaxis", lambda xp, T: xp.moveaxis(T["m"], 0, -1))
    add("permute_dims", lambda xp, T: xp.permute_dims(T["m"], (2, 0, 1)))
    add("permute_dims", lambda xp, T: xp.permute_dims(T["m"], (-1, 0, 1)), "neg")
    add("repeat", lambda xp, T: xp.repeat(T["f"], 2, axis=0), "int")
    add("repeat", lambda xp, T: xp.repeat(T["f"], T["reps"], axis=0), "array")
    add("repeat", lambda xp, T: xp.repeat(T["f"], T["reps"], axis=0, output_size=4), "static-size")
    add("reshape", lambda xp, T: xp.reshape(T["f"], (5, 4)))
    add("reshape", lambda xp, T: xp.reshape(T["f"], (5, 4), copy=True), "copy")
    add("roll", lambda xp, T: xp.roll(T["f"], 1, axis=0))
    add("squeeze", lambda xp, T: xp.squeeze(T["e1"], axis=0))
    add("stack", lambda xp, T: xp.stack([T["f"], T["f2"]], axis=1))
    add("tile", lambda xp, T: xp.tile(T["f"], (2, 1)))
    add("unstack", lambda xp, T: xp.unstack(T["f"], axis=1))

    # searching
    add("argmax", lambda xp, T: xp.argmax(T["f"], axis=1, keepdims=True))
    add("argmin", lambda xp, T: xp.argmin(T["f"]))
    add("count_nonzero", lambda xp, T: xp.count_nonzero(T["f"], axis=(0, 1), keepdims=True))
    add("nonzero", lambda xp, T: xp.nonzero(T["b"]))
    add("nonzero", lambda xp, T: xp.nonzero(T["b"], size=20, fill_value=-2), "static-size")
    add("searchsorted", lambda xp, T: xp.searchsorted(T["v"], T["q"]), "A,A")
    add("searchsorted", lambda xp, T: xp.searchsorted(T["v"], 0.5), "A,py")

    # sets
    add("isin", lambda xp, T: xp.isin(T["i"], T["i2"]), "A,A")
    add("isin", lambda xp, T: xp.isin(T["i"], 3), "A,py")
    add("unique_all", lambda xp, T: xp.unique_all(T["i"]))
    add("unique_counts", lambda xp, T: xp.unique_counts(T["fnan"]))
    add("unique_inverse", lambda xp, T: xp.unique_inverse(T["i"]))
    add("unique_values", lambda xp, T: xp.unique_values(T["i"]))

    # sorting
    add("argsort", lambda xp, T: xp.argsort(T["f"], axis=1, descending=True))
    add("sort", lambda xp, T: xp.sort(T["f"], axis=0))

    # statistics / utility
    add("cumulative_prod", lambda xp, T: xp.cumulative_prod(T["fp"], axis=1))
    add("cumulative_sum", lambda xp, T: xp.cumulative_sum(T["f"], axis=1, include_initial=True))
    add("max", lambda xp, T: xp.max(T["f"], axis=(0, 1)))
    add("max", lambda xp, T: xp.max(T["f"], axis=1, keepdims=True), "axis=int")
    add("mean", lambda xp, T: xp.mean(T["f"], axis=None, keepdims=True))
    add("min", lambda xp, T: xp.min(T["f"], axis=0))
    add("prod", lambda xp, T: xp.prod(T["fp"], axis=(0, 1)))
    add("std", lambda xp, T: xp.std(T["f"], axis=0, correction=1))
    add("sum", lambda xp, T: xp.sum(T["i"], axis=None, keepdims=True))
    add("var", lambda xp, T: xp.var(T["f"], axis=(0, 1)))
    add("all", lambda xp, T: xp.all(T["b"], axis=(0, 1)))
    add("any", lambda xp, T: xp.any(T["b"], axis=None, keepdims=True))
    add("diff", lambda xp, T: xp.diff(T["f"], axis=1, prepend=T["f"][:, :1]))

    add("where", lambda xp, T: xp.where(T["b"], 0.0, T["f"]), "py,A")
    add("isin", lambda xp, T: xp.isin(3, T["i"]), "py,A")
    add("isin", lambda xp, T: xp.isin(T["i"], T["si0"]), "A,0d")
    add("searchsorted", lambda xp, T: xp.searchsorted(T["v"], T["s0"]), "A,0d")
    add("searchsorted", lambda xp, T: xp.searchsorted(T["row"], T["q"], sorter=xp.argsort(T["row"])), "sorter")
    add("clip", lambda xp, T: xp.clip(T["f"], None, None), "None,None")
    add("__array_namespace_info__", lambda xp, T: xp.__array_namespace_info__().capabilities())
    add("__array_api_version__", lambda xp, T: xp.__array_api_version__)
    for name in ("linalg", "fft"):
        add(name, lambda xp, T, name=name: hasattr(xp, name))
    for name in ("bool", "uint8", "uint16", "uint32", "uint64", "int8", "int16", "int32", "int64",
                 "float32", "float64", "complex64", "complex128", "pi", "e", "inf", "nan", "newaxis"):
        add(name, lambda xp, T, name=name: getattr(xp, name))

    # inspection
    for meth in ("capabilities", "default_device", "default_dtypes", "devices", "dtypes"):
        add(f"info.{meth}",
            (lambda m: lambda xp, T: getattr(xp.__array_namespace_info__(), m)())(meth))

    # linalg extension
    L = {
        "cholesky": "spd", "det": "m", "eig": "m", "eigh": "spd", "eigvals": "m", "eigvalsh": "spd",
        "inv": "spd", "matrix_rank": "m", "pinv": "m", "qr": "m", "slogdet": "m", "svd": "m",
        "svdvals": "m", "matrix_norm": "m", "matrix_transpose": "m",
    }
    for name, arg in L.items():
        add("linalg." + name, (lambda n, a: lambda xp, T: getattr(xp.linalg, n)(T[a]))(name, arg))
    add("linalg.matrix_norm", lambda xp, T: xp.linalg.matrix_norm(T["m"], ord=2), "spectral")
    add("linalg.cross", lambda xp, T: xp.linalg.cross(T["a3"], T["b3"]))
    add("linalg.diagonal", lambda xp, T: xp.linalg.diagonal(T["m"], offset=1))
    add("linalg.matmul", lambda xp, T: xp.linalg.matmul(T["m"], T["m"]))
    add("linalg.matrix_power", lambda xp, T: xp.linalg.matrix_power(T["m"], 3))
    add("linalg.outer", lambda xp, T: xp.linalg.outer(T["q"], T["row"]))
    add("linalg.solve", lambda xp, T: xp.linalg.solve(T["spd"], T["rhs"][..., None]))
    add("linalg.tensordot", lambda xp, T: xp.linalg.tensordot(T["m"], T["m"][0], axes=1))
    add("linalg.trace", lambda xp, T: xp.linalg.trace(T["m"], offset=1))
    add("linalg.vecdot", lambda xp, T: xp.linalg.vecdot(T["f"], T["f2"]))
    add("linalg.vector_norm", lambda xp, T: xp.linalg.vector_norm(T["f"], axis=(0, 1), ord=xp.inf))

    # fft extension
    for name, arg in {"fft": "c", "ifft": "c", "fftn": "c2", "ifftn": "c2", "rfft": "row",
                      "irfft": "c", "rfftn": "f", "irfftn": "c2", "hfft": "c", "ihfft": "row",
                      "fftshift": "f", "ifftshift": "f"}.items():
        add("fft." + name, (lambda n, a: lambda xp, T: getattr(xp.fft, n)(T[a]))(name, arg))
    add("fft.fftfreq", lambda xp, T: xp.fft.fftfreq(8, d=0.5, device=dev))
    add("fft.rfftfreq", lambda xp, T: xp.fft.rfftfreq(8, d=0.5, device=dev))

    T["extras"] = (torch.tensor([[0., 1., 2.], [4., 5., 6.]], device=dev),
                   torch.tensor([[False, True, True], [False, False, True]], device=dev),
                   torch.tensor([-1, 0], device=dev), T["s0"],
                   torch.tensor([2., 3., 4.], device=dev), torch.arange(3, device=dev), T["sb0"])
    T["partition_input"] = torch.tensor([[2., 3., 1.], [8., 4., 6.]], device=dev)
    for label, call in extras(dev).items():
        api = ".".join(label.split(".")[:2]) if label.startswith("at.") else label.split(".")[0]
        if label.startswith("at.") or "." in label or not any(name == api for _, name, _, _ in C):
            if label in {"partition", "argpartition"}:
                add(api, lambda xp, T, fn=call: fn(xp, T["partition_input"]), cid="extra." + label)
            else:
                add(api, lambda xp, T, fn=call: fn(xp, *T["extras"]), cid="extra." + label)
    add("random.uniform", lambda xp, T: xp.random.random_uniform((8,), rng=T["rng"], low=100., high=101.)[1])
    add("random.normal", lambda xp, T: xp.random.random_normal((8,), rng=T["rng"], mean=2., std=.5)[1])
    add("random.exponential", lambda xp, T: xp.random.random_exponential((8,), rng=T["rng"], lambd=2.)[1])
    add("random.geometric", lambda xp, T: xp.random.random_geometric((8,), rng=T["rng"], p=.25)[1])
    add("random.discrete_uniform", lambda xp, T: xp.random.random_discrete_uniform((8,), 0, 7, rng=T["rng"])[1])
    add("random.permutation", lambda xp, T: xp.random.random_permutation(8, rng=T["rng"])[1])
    return T, C


def extras(device):
    import torch
    def atan(name,idx,v):
        return lambda ns,x,m,i,s,u,j,b: getattr(ns.at(x,idx(x,m,i,s,u,j,b)),name)(v(x,m,i,s,u,j,b),copy=True)
    a=lambda f: lambda ns,x,*args:f(ns,x)
    scalar=lambda *_:2.5
    return {
        'angle': a(lambda ns,x:ns.angle(torch.complex(x,x),deg=True)),
        'apply_where': lambda ns,x,m,*_: ns.apply_where(m,(x,),lambda z,w: z*w,lambda z,w: z+w,kwargs={'w':x[0:1]}),
        'apply_where.fill': lambda ns,x,m,i,s,*_: ns.apply_where(m,x,lambda z:z*.5,fill_value=s),
        'argpartition': a(lambda ns,x:ns.argpartition(x,1)),
        'atleast_nd': a(lambda ns,x:ns.atleast_nd(x,ndim=4)),
        'broadcast_shapes': a(lambda ns,x:ns.broadcast_shapes(x.shape,(2,1,3))),
        'cov': a(lambda ns,x:ns.cov(x)),
        'cov.weighted': lambda ns,x,m,i,s,u,j,b:ns.cov(x,fweights=j+1,aweights=x[0]+2),
        'create_diagonal': a(lambda ns,x:ns.create_diagonal(x,offset=1)),
        'default_dtype': a(lambda ns,x: ns.default_dtype(kind='indexing',device=device)),
        'deg2rad': a(lambda ns,x:ns.deg2rad(x)),
        'diag_indices': a(lambda ns,x:ns.diag_indices(3,ndim=3,device=device)),
        'expand_dims': a(lambda ns,x:ns.expand_dims(x)),
        'isclose': a(lambda ns,x:ns.isclose(x,1.25)),
        'isin': a(lambda ns,x:ns.isin(x,x[0])),
        'kron': a(lambda ns,x:ns.kron(x,x)),
        'lazy_apply': a(lambda ns,x:ns.lazy_apply(torch.square,x)),
        'nan_to_num': a(lambda ns,x:ns.nan_to_num(x*float('nan'),fill_value=-3)),
        **{n:a(lambda ns,x,n=n:getattr(ns,n)(x,axis=0)) for n in ('nanmax','nanmean','nanmin','nansum')},
        'nunique': a(lambda ns,x:ns.nunique(x)),
        'one_hot': lambda ns,x,m,i,s,u,j,b:ns.one_hot(j,3,axis=0),
        'pad': a(lambda ns,x:ns.pad(x,((1,2),(3,2)),constant_values=3)),
        'partition': a(lambda ns,x:ns.partition(x,1)),
        'rad2deg': a(lambda ns,x:ns.rad2deg(x)),
        'searchsorted': a(lambda ns,x:ns.searchsorted(x[0],2.5)),
        'setdiff1d': a(lambda ns,x:ns.setdiff1d(x,x[0])),
        'sinc': a(lambda ns,x:ns.sinc(x)),
        'tril_indices': a(lambda ns,x:ns.tril_indices(3,offset=-1,m=5,device=device)),
        'triu_indices': a(lambda ns,x:ns.triu_indices(3,offset=1,m=5,device=device)),
        'union1d': a(lambda ns,x:ns.union1d(x,x[0])),
        'unravel_index': lambda ns,x,m,i,s,u,j,b:ns.unravel_index(j,(3,2,1)),
        'at.set.bool': atan('set',lambda x,m,*_:m,scalar),
        'at.set.bool1d': atan('set',lambda x,m,*_:m[:,0],scalar),
        'at.set.0dval':atan('set',lambda x,m,*_:m,lambda x,m,i,s,*_:s),
        'at.set.scalar_idx':atan('set',lambda *_:1,scalar),
        'at.set.tensor0_idx':atan('set',lambda x,m,i,*_:i[0],scalar),
        'at.set.tensor1_idx':atan('set',lambda x,m,i,*_:i,scalar),
        'at.set.tensor_tuple':atan('set',lambda x,m,i,s,u,j,b:(i,j[:2]),scalar),
        'at.set.tensor_comp':atan('set',lambda x,m,*_:m,lambda x,m,i,s,u,*_:u),
        **{f'at.{name}.slice': atan(name,lambda *_:(slice(None),slice(1,None)),scalar) for name in ('min','max','add','subtract','multiply','divide','power')},
        **{f'at.{name}.mask': atan(name,lambda x,m,*_:m,scalar) for name in ('min','max','add','subtract','multiply','divide','power')},
        **{f'at.{name}.tensor0_idx': atan(name,lambda x,m,i,*_:i[0],scalar) for name in ('min','add')},
        'pad_dim':a(lambda ns,x: ns.pad_dim(x,-1,5,4.0)),
        'abbreviate_array': a(lambda ns,x:ns.abbreviate_array(x[:1,:1])),
        'map_fn_over_arrays':a(lambda ns,x:ns.map_fn_over_arrays({'i':(x,'a')},torch.square)),
        'map_fn_over_arrays_ex':a(lambda ns,x: ns.map_fn_over_arrays_ex({'i':x},{'i':x},func=torch.add)),
    }

