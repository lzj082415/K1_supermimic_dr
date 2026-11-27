#!/usr/bin/env python3
"""Summarize full-clip evaluation.json with lafan__/cmu__/accad__ groups."""
from __future__ import annotations

import json
import math
import sys
from collections import defaultdict
from pathlib import Path


def _quantile(sorted_vals, q: float):
    if not sorted_vals:
        return None
    if len(sorted_vals) == 1:
        return sorted_vals[0]
    pos = (len(sorted_vals) - 1) * q
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return sorted_vals[lo]
    w = pos - lo
    return sorted_vals[lo] * (1 - w) + sorted_vals[hi] * w


def _stats(rows):
    vals = sorted(float(r['normalized_return']) for r in rows if r.get('finished'))
    falls = sum(1 for r in rows if r.get('fell'))
    n = len(rows)
    return {
        'clips': n,
        'finished': len(vals),
        'fall_rate': (falls / n) if n else None,
        'normalized_return': (sum(vals) / len(vals)) if vals else None,
        'worst10': _quantile(vals, 0.1),
        'worst1': _quantile(vals, 0.01),
    }


def _prefix(clip: str) -> str:
    name = Path(clip).name
    for key in ('lafan', 'cmu', 'accad'):
        if name.startswith(f'{key}__'):
            return key
    return 'other'


def main():
    if len(sys.argv) != 2:
        print(f'usage: {sys.argv[0]} evaluation.json', file=sys.stderr)
        raise SystemExit(2)
    path = Path(sys.argv[1])
    report = json.loads(path.read_text())
    rows = report.get('per_clip') or []
    groups = defaultdict(list)
    for row in rows:
        groups[_prefix(str(row.get('clip', '')))].append(row)

    summary = {
        'path': str(path),
        'overall': {
            'clips': report.get('clips'),
            'finished': report.get('finished'),
            'fall_rate': report.get('fall_rate'),
            'normalized_return': report.get('normalized_return'),
            'worst10': report.get('worst10'),
            'worst1': report.get('worst1'),
        },
        'by_prefix': {k: _stats(groups[k]) for k in sorted(groups)},
    }
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    main()
