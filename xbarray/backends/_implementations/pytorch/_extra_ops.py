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
    return torch.diag_embed(x, offset=offset)


def pad(x, pad_width, mode="constant", *, constant_values=0, xp=None):
    if xp is not None and xp is not _namespace:
        return _extra.pad(x, pad_width, mode, constant_values=constant_values, xp=xp)
    if mode != "constant":
        raise NotImplementedError("Only 'constant' mode is currently supported")
    if isinstance(pad_width, int):
        pad_width = [(pad_width, pad_width)] * x.ndim
    elif isinstance(pad_width, tuple) and len(pad_width) == 2 and all(isinstance(i, int) for i in pad_width):
        pad_width = [pad_width] * x.ndim
    return torch.nn.functional.pad(x, tuple(w for pair in reversed(pad_width) for w in pair), value=constant_values)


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
    original_ndim = m.ndim
    m = torch.atleast_2d(m)
    # xpx delegates ordinary matrices with integral correction to torch.cov,
    # preserving floating precision. Fractional/batched calls use double.
    native_dtype = original_ndim <= 2 and float(correction).is_integer()
    if not native_dtype:
        m = m.to(_xp.result_type(m.dtype, torch.float64) if m.dtype.is_complex else torch.float64)
    elif not (m.dtype.is_floating_point or m.dtype.is_complex):
        m = m.to(torch.get_default_dtype())
    if native_dtype and aweights is not None:
        m = m.to(_xp.result_type(m.dtype, aweights.dtype))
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
        x1 = _xp._fill_scalar(x1, _xp.result_type(x2, x1), x2.device)
    values = x1.reshape(-1) if assume_unique else _sort_flat(x1)
    keep = _xp.isin(values, x2, invert=True)
    if not assume_unique:
        starts = torch.cat((torch.ones_like(keep[:1]), _xp.not_equal(values[1:], values[:-1])))
        keep = keep & starts
    return _xp._signed_storage(values)[keep].view(values.dtype)
