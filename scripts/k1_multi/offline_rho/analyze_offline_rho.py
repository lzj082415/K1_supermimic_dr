#!/usr/bin/env python3
"""Stage-1 analysis for rho_states.npz (no Isaac required).

Prints:
  * G / rho quantiles
  * R^2 of rho ~ log G
  * rho by G band
  * hard-cap k=10 binding share

If a trust file is supplied later (npz with a 'trust' array), also reports
the four quadrants.  The trust collection script is a separate stage.
"""
import argparse
import json
from pathlib import Path

import numpy as np


def r2_linear(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    xm = x - x.mean()
    ym = y - y.mean()
    denom = (xm * xm).sum()
    if denom <= 1e-12:
        return float('nan')
    slope = (xm * ym).sum() / denom
    resid = ym - slope * xm
    ss = (ym * ym).sum()
    return float(1.0 - (resid * resid).sum() / ss) if ss > 1e-12 else float('nan')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--npz', type=Path, required=True)
    parser.add_argument('--trust_npz', type=Path, default=None)
    parser.add_argument('--out', type=Path, default=None)
    args = parser.parse_args()

    data = np.load(args.npz)
    G = data['G'].astype(np.float64)
    rho = data['rho'].astype(np.float64)
    median = float(np.median(G))
    x = np.log(np.clip(G, 1e-12, None))

    report = {
        'states': int(len(G)),
        'G_median': median,
        'G_p99': float(np.quantile(G, 0.99)),
        'G_max_over_median': float(G.max() / max(median, 1e-12)),
        'hard_cap_binding_k10': float((G > 10 * median).mean()),
        'rho_mean': float(rho.mean()),
        'rho_p10': float(np.quantile(rho, 0.10)),
        'rho_p50': float(np.median(rho)),
        'rho_p90': float(np.quantile(rho, 0.90)),
        'rho_vs_logG_r2': r2_linear(x, rho),
    }

    bands = []
    edges = np.quantile(x, np.linspace(0, 1, 9))
    for i in range(8):
        lo, hi = edges[i], edges[i + 1]
        mask = (x >= lo) & (x <= hi if i == 7 else x < hi)
        if mask.sum() < 2:
            continue
        bands.append({
            'x_lo': float(lo), 'x_hi': float(hi),
            'n': int(mask.sum()),
            'rho_mean': float(rho[mask].mean()),
            'rho_std': float(rho[mask].std()),
        })
    report['bands'] = bands

    if args.trust_npz is not None:
        trust = np.load(args.trust_npz)['trust'].astype(np.float64)
        n = min(len(trust), len(rho))
        trust, rho_t = trust[:n], rho[:n]
        label = trust > 0.5
        report['trust_samples'] = int(n)
        report['trust_mean'] = float(trust.mean())
        report['trust_high_share'] = float(label.mean())
        quad = {
            'rho_high_trust_high': int(((rho_t > 0.5) & label).sum()),
            'rho_high_trust_low': int(((rho_t > 0.5) & ~label).sum()),
            'rho_low_trust_high': int(((rho_t <= 0.5) & label).sum()),
            'rho_low_trust_low': int(((rho_t <= 0.5) & ~label).sum()),
        }
        report['quadrants'] = quad

    text = json.dumps(report, indent=2)
    print(text)
    if args.out is not None:
        args.out.write_text(text)
        print(f'[INFO] wrote {args.out}')


if __name__ == '__main__':
    main()
