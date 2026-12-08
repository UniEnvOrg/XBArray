"""Torch paths for array-api-extra helpers whose generic path synchronizes."""
import math

import array_api_extra as _extra
import torch

from . import _aliases as _xp, compat_module as _namespace


def tril_indices(n, /, *, offset=0, m=None, device=None, xp=None):
    if xp is not None and xp is not _namespace:
        return _extra.tril_indices(n, offset=offset, m=m, device=device, xp=xp)
    if n < 0 or (m is not None and m < 0):
        raise ValueError("n and m must be non-negative")
    return torch.tril_indices(n, n if m is None else m, offset=offset, device=device).unbind(0)


def triu_indices(n, /, *, offset=0, m=None, device=None, xp=None):
    if xp is not None and xp is not _namespace:
        return _extra.triu_indices(n, offset=offset, m=m, device=device, xp=xp)
    if n < 0 or (m is not None and m < 0):
        raise ValueError("n and m must be non-negative")
    return torch.triu_indices(n, n if m is None else m, offset=offset, device=device).unbind(0)


def create_diagonal(x, /, *, offset=0, xp=None):
    if xp is not None and xp is not _namespace:
        return _extra.create_diagonal(x, offset=offset, xp=xp)
    if x.ndim == 0:
        raise ValueError("x must be at least 1-dimensional")
    out = torch.diag_embed(_xp._signed_storage(x), offset=offset)
    return out if out.dtype == x.dtype else out.view(x.dtype)


def pad(x, pad_width, mode="constant", *, constant_values=0, xp=None):
    if xp is not None and xp is not _namespace:
        return _extra.pad(x, pad_width, mode, constant_values=constant_values, xp=xp)
    if mode != "constant":
        raise NotImplementedError("Only 'constant' mode is currently supported")
    if isinstance(pad_width, int):
        pad_width = [(pad_width, pad_width)] * x.ndim
    elif isinstance(pad_width, tuple) and len(pad_width) == 2 and all(isinstance(i, int) for i in pad_width):
        pad_width = [pad_width] * x.ndim
    if len(pad_width) != x.ndim or any(len(pair) != 2 for pair in pad_width):
        raise ValueError("pad_width must provide a (before, after) pair for every dimension")
    if any(before < 0 or after < 0 for before, after in pad_width):
        raise ValueError("pad widths must be non-negative")
    dtype = x.dtype
    x = _xp._signed_storage(x)
    if x.dtype != dtype:
        # Fill and concatenate same-width storage; native put/cat does not
        # consistently support wider unsigned dtypes, and Scalar cannot carry
        # Python uint64 values above INT64_MAX through all Torch versions.
        bits = torch.iinfo(dtype).bits
        constant_values = int(constant_values)
        if not 0 <= constant_values < (1 << bits):
            raise RuntimeError(f"padding value cannot be represented in {dtype}")
        if constant_values >= (1 << (bits - 1)):
            constant_values -= 1 << bits
    if not any(before or after for before, after in pad_width):
        x = x.clone()
    for axis, (before, after) in enumerate(pad_width):
        if before or after:
            def fill(width):
                shape = (*x.shape[:axis], width, *x.shape[axis + 1:])
                return torch.full(shape, constant_values, dtype=x.dtype, device=x.device)

            x = torch.cat((fill(before), x, fill(after)), dim=axis)
    return x if x.dtype == dtype else x.view(dtype)


def _nan_extreme(op, identity, x, axis):
    if not x.dtype.is_floating_point:
        return op(x, axis=axis)
    mask = torch.isnan(x)
    out = op(torch.where(mask, identity, x), axis=axis)
    return torch.where(_xp.all(mask, axis=axis), math.nan, out)


def nanmin(a, /, *, axis=None, xp=None):
    if xp is not None and xp is not _namespace:
        return _extra.nanmin(a, axis=axis, xp=xp)
    return _nan_extreme(_xp.min, math.inf, a, axis)


def nanmax(a, /, *, axis=None, xp=None):
    if xp is not None and xp is not _namespace:
        return _extra.nanmax(a, axis=axis, xp=xp)
    return _nan_extreme(_xp.max, -math.inf, a, axis)


def isclose(a, b, /, *, rtol=1e-5, atol=1e-8, equal_nan=False, xp=None):
    if xp is not None and xp is not _namespace:
        return _extra.isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan, xp=xp)
    if not isinstance(a, torch.Tensor) and not isinstance(b, torch.Tensor):
        a, b = _xp.asarray(a), _xp.asarray(b)
    elif not isinstance(a, torch.Tensor):
        a = _xp._fill_scalar(a, _xp.result_type(b, a), b.device)
    elif not isinstance(b, torch.Tensor):
        b = _xp._fill_scalar(b, _xp.result_type(a, b), a.device)
    a, b = _xp._fix_promotion(a, b, only_scalar=False)
    return torch.isclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)


def cov(m, /, *, axis=-1, correction=1, fweights=None, aweights=None, xp=None):
    """Covariance, with tensor-valued weight normalization on the device."""
    if xp is not None and xp is not _namespace:
        return _extra.cov(m, axis=axis, correction=correction, fweights=fweights, aweights=aweights, xp=xp)
    if not -max(m.ndim, 1) <= axis < max(m.ndim, 1):
        raise IndexError(f"axis {axis} is out of bounds for array of dimension {m.ndim}")
    if m.ndim > 1:
        m = m.movedim(axis, -1)
    # The pre-native XBArray path used xpx's generic covariance: double
    # precision for both the weights and the moments, even for fp16 input.
    # Keep that output dtype as well as the accumulation precision; native
    # torch.cov instead uses the input dtypes and can round intermediate weights.
    m = torch.atleast_2d(m).to(torch.complex128 if m.dtype.is_complex else torch.float64)
    real_dtype = m.real.dtype if m.dtype.is_complex else m.dtype
    for name, weight in (("fweights", fweights), ("aweights", aweights)):
        if weight is not None and weight.shape != (m.shape[-1],):
            raise ValueError(f"{name} must have one value per observation")
    aw = aweights.to(real_dtype) if aweights is not None else None
    w = fweights.to(real_dtype) if fweights is not None else None
    if aw is not None:
        w = aw if w is None else w * aw
    if w is None:
        centered = m - m.mean(dim=-1, keepdim=True)
        weighted = centered
        fact = max(m.shape[-1] - correction, 0)
    else:
        total = w.sum()
        centered = m - (m * w).sum(dim=-1, keepdim=True) / total
        weighted = centered * w
        fact = total - correction if aw is None else total - correction * (w * aw).sum() / total
        # Don't read the normalizer on the host to warn on invalid input.
        fact = torch.clamp_min(fact, 0)
    return ((weighted @ centered.mH) / fact).squeeze()


def _sort_flat(x):
    x = x.reshape(-1)
    if not x.dtype.is_complex:
        return _xp.sort(x)
    # Match the complex ordering used by unique, without its size read.
    x = x.resolve_conj()
    order = torch.argsort(x.imag, stable=True)
    return x[order[torch.argsort(x.real[order], stable=True)]]


def nunique(x, /, *, xp=None):
    """Count distinct elements without materializing a dynamic-sized set."""
    if xp is not None and xp is not _namespace:
        return _extra.nunique(x, xp=xp)
    x = _sort_flat(x)
    return _xp.count_nonzero(_xp.not_equal(x[1:], x[:-1])) + min(x.numel(), 1)


def setdiff1d(x1, x2, /, *, assume_unique=False, xp=None):
    """Compute a set difference with one data-dependent output-size read."""
    if xp is not None and xp is not _namespace:
        return _extra.setdiff1d(x1, x2, assume_unique=assume_unique, xp=xp)
    if not isinstance(x1, torch.Tensor):
        # xpx uses the array dtype only when it is compatible with the
        # Python scalar's kind. In particular True is not an integer scalar.
        dtype = x2.dtype
        match = {
            bool: dtype == torch.bool,
            int: dtype != torch.bool,
            float: dtype.is_floating_point or dtype.is_complex,
            complex: dtype.is_complex,
        }
        x1 = _xp._fill_scalar(x1, dtype if match.get(type(x1), False) else None, x2.device)
    values = x1.reshape(-1) if assume_unique else _sort_flat(x1)
    keep = _xp.isin(values, x2, invert=True)
    if not assume_unique:
        starts = torch.cat((torch.ones_like(keep[:1]), _xp.not_equal(values[1:], values[:-1])))
        keep = keep & starts
    return _xp._signed_storage(values)[keep].view(values.dtype)
