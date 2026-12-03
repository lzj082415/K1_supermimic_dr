"""Stage-A within-rollout proxy: pure torch pieces shared by the offline script.

The CLI at ``booster_k1_train/scripts/offline_proxy.py`` imports these so the
proxy definition lives in exactly one place and stays CPU-testable.
"""
import torch


def proxy_components(steps):
    """Cheap within-rollout proxy from per-timestep action grads.

    ``steps``: (H, B, A) -- flatten to make them (H, B, A) if needed.
    Returns dict of (B,) tensors: coh, smooth, stable, proxy.
    """
    steps = steps.detach().flatten(2)
    magnitudes = steps.norm(dim=-1)                              # H,B
    mean_mag = magnitudes.mean(0)
    # All-zero grads carry no information; report 0, not a perfect 1.
    live = mean_mag > 1e-12
    mean_mag = mean_mag.clamp_min(1e-12)
    mean_grad = steps.mean(0)
    coh = (mean_grad.norm(dim=-1) / mean_mag).clamp(0.0, 1.0)

    if steps.shape[0] > 1:
        jump = (steps[1:] - steps[:-1]).norm(dim=-1) / magnitudes[:-1].clamp_min(1e-12)
        smooth = (1.0 - jump.mean(0)).clamp(0.0, 1.0)
    else:
        smooth = torch.ones_like(coh)

    cv = magnitudes.std(0, unbiased=False) / mean_mag
    stable = 1.0 / (1.0 + cv)
    proxy = (coh * smooth * stable * live).clamp(0.0, 1.0)
    return {'coh': coh, 'smooth': smooth, 'stable': stable, 'proxy': proxy, 'live': live}


def r2_simple(x, y):
    """Descriptive 1-parameter (slope only) R^2 of y ~ x."""
    x = torch.as_tensor(x).double()
    y = torch.as_tensor(y).double()
    xm, ym = x - x.mean(), y - y.mean()
    denom = xm.square().sum()
    ss = ym.square().sum()
    if bool(ss <= 1e-12):
        return float('nan')  # constant y: nothing to explain
    if bool(denom <= 1e-12):
        return 0.0  # constant x: predicts only the mean
    slope = (xm * ym).sum() / denom
    resid = ym - slope * xm
    return float(1.0 - resid.square().sum() / ss)


def r2_ols(features, y):
    """OLS R^2 with intercept; features: list of (B,) tensors."""
    y = torch.as_tensor(y).double()
    cols = [torch.ones_like(y)] + [torch.as_tensor(f).double() for f in features]
    X = torch.stack(cols, 1)
    coef, *_ = torch.linalg.lstsq(X, y)
    resid = y - X @ coef
    ss = (y - y.mean()).square().sum()
    return float(1.0 - resid.square().sum() / ss) if float(ss) > 1e-12 else float('nan')


def _ranks(v):
    v = torch.as_tensor(v).double()
    order = torch.argsort(v)
    ranks = torch.empty_like(v)
    ranks[order] = torch.arange(len(v), dtype=v.dtype)
    return ranks


def proxy_spearman(x, y):
    xr, yr = _ranks(x), _ranks(y)
    xr, yr = xr - xr.mean(), yr - yr.mean()
    den = xr.norm() * yr.norm()
    return float((xr * yr).sum() / den) if float(den) > 1e-12 else float('nan')


def proxy_adds_over_logG(rho, proxy, G_main, gain=0.05):
    """True when proxy lifts OLS R^2 of rho over log G by at least ``gain``."""
    logg = torch.log(torch.as_tensor(G_main).double().clamp_min(1e-12))
    proxy = torch.as_tensor(proxy).double()
    rho = torch.as_tensor(rho).double()
    return r2_ols([logg, proxy], rho) - r2_ols([logg], rho) >= gain


def proxy_r2(proxy, rho):
    return r2_simple(proxy, rho)
