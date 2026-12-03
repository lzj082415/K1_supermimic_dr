#!/usr/bin/env python3
"""Analyze proxy_states.npz: can the cheap proxy predict true rho?

Gate: r2_rho_proxy >= 0.5.  Also reports whether proxy adds over log G.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def r2_simple(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xm, ym = x - x.mean(), y - y.mean()
    denom = (xm * xm).sum()
    ss = (ym * ym).sum()
    if ss <= 1e-12:
        return float('nan')  # constant rho: nothing to explain
    if denom <= 1e-12:
        return 0.0  # constant predictor: predicts only the mean
    slope = (xm * ym).sum() / denom
    resid = ym - slope * xm
    return float(1.0 - (resid * resid).sum() / ss)


def r2_ols(features, y):
    """features: list of 1-D arrays; OLS with intercept."""
    y = np.asarray(y, dtype=np.float64)
    X = np.column_stack([np.ones(len(y))] + [np.asarray(f, dtype=np.float64) for f in features])
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    resid = y - X @ coef
    ss = ((y - y.mean()) ** 2).sum()
    return float(1.0 - (resid ** 2).sum() / ss) if ss > 1e-12 else float('nan')


def spearman(x, y):
    def ranks(v):
        order = np.argsort(v)
        r = np.empty(len(v), dtype=np.float64)
        r[order] = np.arange(len(v), dtype=np.float64)
        return r
    y = np.asarray(y, dtype=np.float64)
    xr, yr = ranks(x), ranks(y)
    # float noise on an otherwise constant rho still has standable ranks;
    # guard on the raw spread and on the actual rank correlation
    if np.ptp(np.asarray(x, dtype=np.float64)) <= 0 or np.ptp(y) <= 1e-5 * max(1.0, abs(y.mean())):
        return float('nan')
    with np.errstate(invalid='ignore', divide='ignore'):
        return float(np.corrcoef(xr, yr)[0, 1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--npz', type=Path, required=True)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()

    data = np.load(args.npz)
    rho = data['rho'].astype(np.float64)
    proxy = data['proxy'].astype(np.float64)
    coh = data['coh'].astype(np.float64)
    smooth = data['smooth'].astype(np.float64)
    stable = data['stable'].astype(np.float64)
    logg = np.log(np.clip(data['G_main'].astype(np.float64), 1e-12, None))

    report = {
        'states': int(len(rho)),
        'rho_mean': float(rho.mean()),
        'rho_p10': float(np.quantile(rho, 0.10)),
        'rho_p50': float(np.median(rho)),
        'rho_p90': float(np.quantile(rho, 0.90)),
        'proxy_mean': float(proxy.mean()),
        'proxy_p10': float(np.quantile(proxy, 0.10)),
        'proxy_p50': float(np.median(proxy)),
        'proxy_p90': float(np.quantile(proxy, 0.90)),
        'r2_rho_proxy': r2_simple(proxy, rho),
        'r2_rho_logG': r2_simple(logg, rho),
        'r2_rho_coh': r2_simple(coh, rho),
        'r2_rho_smooth': r2_simple(smooth, rho),
        'r2_rho_stable': r2_simple(stable, rho),
        'r2_rho_coh_smooth_stable': r2_ols([coh, smooth, stable], rho),
        'r2_rho_logG_proxy': r2_ols([logg, proxy], rho),
        'r2_rho_logG_coh_smooth_stable': r2_ols([logg, coh, smooth, stable], rho),
        'spearman_proxy': spearman(proxy, rho),
        'spearman_logG': spearman(logg, rho),
    }
    # "all 0.99" gives a huge but meaningless R^2; require real spread in rho.
    report['rho_has_spread'] = bool(np.ptp(rho) > 1e-2)
    report['proxy_passes_r2_0.5'] = bool(report['r2_rho_proxy'] >= 0.5)
    report['proxy_adds_over_logG'] = bool(
        report['r2_rho_logG_proxy'] - report['r2_rho_logG'] >= 0.05)
    report['passes_strict'] = bool(
        report['rho_has_spread'] and report['proxy_passes_r2_0.5']
        and report['proxy_adds_over_logG'])

    # Deciles of proxy vs mean rho; monotonicity is a good sign.
    order = np.argsort(proxy)
    bands = []
    for chunk in np.array_split(order, 10):
        if len(chunk) == 0:
            continue
        bands.append({
            'n': int(len(chunk)),
            'proxy_mean': float(proxy[chunk].mean()),
            'rho_mean': float(rho[chunk].mean()),
        })
    report['bands'] = bands

    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.write_text(text)
        print(f'[INFO] wrote {args.out}')


if __name__ == '__main__':
    main()
