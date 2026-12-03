#!/usr/bin/env python3
"""Plot training curves from a run's metrics.jsonl.

Usage:
    python scripts/k1_multi/plot_curve.py                  # latest rho_multi run
    python scripts/k1_multi/plot_curve.py <run_dir>        # specific run
    python scripts/k1_multi/plot_curve.py <run_dir> --keys Policy/rho_mean Train/mean_reward
    python scripts/k1_multi/plot_curve.py --list            # available keys
    python scripts/k1_multi/plot_curve.py --compare <dirA> <dirB>

Saves a PNG next to the run dir and prints the path.
"""
from __future__ import annotations

import argparse
import json
import pathlib
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

RUN_ROOT = pathlib.Path('/root/gpufree-data/k1/runs')

DEFAULT_KEYS = [
    'Train/episode_norm_return',
    'Train/mean_reward',
    'Policy/rho_mean',
    'Policy/rho_kept',
    'Tracking/joint_position_rmse_rad',
    'Tracking/root_position_rmse_m',
]


def load(run: pathlib.Path):
    path = run / 'metrics.jsonl'
    if not path.exists():
        sys.exit(f'no metrics.jsonl in {run}')
    rows = []
    with path.open() as handle:
        for line in handle:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def latest_run() -> pathlib.Path:
    runs = sorted((p for p in RUN_ROOT.iterdir()
                   if p.is_dir() and (p / 'metrics.jsonl').exists()),
                  key=lambda p: p.stat().st_mtime)
    if not runs:
        sys.exit(f'no runs with metrics.jsonl under {RUN_ROOT}')
    return runs[-1]


def series(rows, key):
    xs, ys = [], []
    for row in rows:
        value = row.get(key)
        if isinstance(value, (int, float)):
            xs.append(row.get('iteration', len(xs)))
            ys.append(value)
    return xs, ys


def plot(run_dir: pathlib.Path, keys, out=None):
    rows = load(run_dir)
    n = len(keys)
    fig, axes = plt.subplots(n, 1, figsize=(10, 2.6 * n), squeeze=False)
    for ax, key in zip(axes[:, 0], keys):
        xs, ys = series(rows, key)
        if xs:
            ax.plot(xs, ys, lw=1.2)
            ax.set_title(key, fontsize=10)
            ax.grid(alpha=0.3)
        else:
            ax.set_title(f'{key} (no data)', fontsize=10)
        ax.set_xlabel('iteration')
    fig.suptitle(f'{run_dir.name}  ({len(rows)} points)', fontsize=11)
    fig.tight_layout()
    out = pathlib.Path(out) if out else run_dir.parent / f'curve_{run_dir.name}.png'
    fig.savefig(out, dpi=120)
    print(out)
    return out


def compare(dirs):
    fig, axes = plt.subplots(2, 1, figsize=(11, 7), squeeze=False)
    for run in dirs:
        rows = load(pathlib.Path(run))
        for ax, key in zip(axes[:, 0], ['Train/episode_norm_return', 'Policy/rho_mean']):
            xs, ys = series(rows, key)
            if xs:
                ax.plot(xs, ys, lw=1.2, label=pathlib.Path(run).name[:40])
        axes[1, 0].set_title('Policy/rho_mean', fontsize=10)
    axes[0, 0].set_title('Train/episode_norm_return', fontsize=10)
    for ax in axes[:, 0]:
        ax.grid(alpha=0.3)
        ax.set_xlabel('iteration')
        ax.legend(fontsize=7)
    fig.tight_layout()
    out = RUN_ROOT / 'compare_curves.png'
    fig.savefig(out, dpi=120)
    print(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('run', nargs='?', help='run dir (default: latest)')
    ap.add_argument('--keys', nargs='+', help='metric keys to plot')
    ap.add_argument('--list', action='store_true', help='list available keys')
    ap.add_argument('--compare', nargs='+', metavar='DIR', help='overlay several runs')
    ap.add_argument('--out', help='output png path')
    args = ap.parse_args()

    if args.list:
        run = pathlib.Path(args.run) if args.run else latest_run()
        rows = load(run)
        keys = sorted({k for row in rows for k, v in row.items()
                       if isinstance(v, (int, float))})
        for key in keys:
            print(key)
        return

    if args.compare:
        compare(args.compare)
        return

    run = pathlib.Path(args.run) if args.run else latest_run()
    plot(run, args.keys or DEFAULT_KEYS, args.out)


if __name__ == '__main__':
    main()
