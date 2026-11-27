#!/bin/bash
# Build prefixed train/eval splits from CMU + LAFAN1 + ACCAD sources.
# Symlink names: lafan__*.npz / cmu__*.npz / accad__*.npz
# Train and eval directories are disjoint (eval clips never appear in train).
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
# shellcheck disable=SC1091
source "${SCRIPT_DIR}/env.sh"

DATASETS_ROOT="${DATASETS_ROOT:-$(dirname "$MOTION_DIR")}"
TRAIN_DIR="${TRAIN_DIR:-${DATASETS_ROOT}/k1_cmu_lafan1_accad_50hz_train}"
EVAL_DIR="${EVAL_DIR:-${DATASETS_ROOT}/k1_cmu_lafan1_accad_50hz_eval}"
SPLIT_SEED="${SPLIT_SEED:-42}"
EVAL_FRAC="${EVAL_FRAC:-0.10}"
FORCE="${FORCE:-0}"

CMU_SRC="${CMU_SRC:-${DATASETS_ROOT}/CMU_R1_to_K1_50hz_full_adjusted}"
LAFAN_SRC="${LAFAN_SRC:-${DATASETS_ROOT}/LAFAN1_G1_to_K1_50hz_full/npz}"
ACCAD_SRC="${ACCAD_SRC:-${DATASETS_ROOT}/ACCAD_R1_to_K1_50hz_full_adjusted}"

for src in "$CMU_SRC" "$LAFAN_SRC" "$ACCAD_SRC"; do
    if [ ! -d "$src" ]; then
        echo "源目录不存在: $src" >&2
        exit 1
    fi
done

if [ -d "$TRAIN_DIR" ] || [ -d "$EVAL_DIR" ]; then
    if [ "$FORCE" != "1" ]; then
        echo "已存在划分目录。若要重建请 FORCE=1" >&2
        echo "  TRAIN_DIR=$TRAIN_DIR" >&2
        echo "  EVAL_DIR=$EVAL_DIR" >&2
        exit 1
    fi
    rm -rf "$TRAIN_DIR" "$EVAL_DIR"
fi

mkdir -p "$TRAIN_DIR" "$EVAL_DIR"

python3 - <<'PY' "$CMU_SRC" "$LAFAN_SRC" "$ACCAD_SRC" "$TRAIN_DIR" "$EVAL_DIR" "$SPLIT_SEED" "$EVAL_FRAC"
import json, os, random, sys
from pathlib import Path

cmu_src, lafan_src, accad_src, train_dir, eval_dir, seed_s, frac_s = sys.argv[1:]
seed = int(seed_s)
eval_frac = float(frac_s)
sources = {
    'cmu': Path(cmu_src),
    'lafan': Path(lafan_src),
    'accad': Path(accad_src),
}
train_root = Path(train_dir)
eval_root = Path(eval_dir)
rng = random.Random(seed)
manifest = {
    'seed': seed,
    'eval_frac': eval_frac,
    'sources': {k: str(v.resolve()) for k, v in sources.items()},
    'train_dir': str(train_root.resolve()),
    'eval_dir': str(eval_root.resolve()),
    'counts': {},
    'train': [],
    'eval': [],
}

def link(prefix, src: Path, dst_dir: Path):
    name = f'{prefix}__{src.name}'
    dst = dst_dir / name
    os.symlink(str(src.resolve()), dst)
    return name

for prefix, src_dir in sources.items():
    files = sorted(src_dir.glob('*.npz'))
    if not files:
        raise SystemExit(f'no npz under {src_dir}')
    order = files[:]
    rng.shuffle(order)
    n_eval = max(1, int(round(len(order) * eval_frac)))
    # Keep at least one train clip per source.
    n_eval = min(n_eval, len(order) - 1)
    eval_files = sorted(order[:n_eval], key=lambda p: p.name)
    train_files = sorted(order[n_eval:], key=lambda p: p.name)
    for path in train_files:
        manifest['train'].append({'prefix': prefix, 'link': link(prefix, path, train_root), 'src': str(path.resolve())})
    for path in eval_files:
        manifest['eval'].append({'prefix': prefix, 'link': link(prefix, path, eval_root), 'src': str(path.resolve())})
    manifest['counts'][prefix] = {
        'total': len(files),
        'train': len(train_files),
        'eval': len(eval_files),
    }

overlap = {x['src'] for x in manifest['train']} & {x['src'] for x in manifest['eval']}
if overlap:
    raise SystemExit(f'train/eval overlap: {len(overlap)}')

out = train_root.parent / 'k1_cmu_lafan1_accad_50hz_split_manifest.json'
out.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + '\n')
print(json.dumps({'manifest': str(out), 'counts': manifest['counts'],
                  'train': len(manifest['train']), 'eval': len(manifest['eval'])}, indent=2))
PY

echo "TRAIN_DIR=$TRAIN_DIR ($(find "$TRAIN_DIR" -name '*.npz' | wc -l) clips)"
echo "EVAL_DIR=$EVAL_DIR ($(find "$EVAL_DIR" -name '*.npz' | wc -l) clips)"
