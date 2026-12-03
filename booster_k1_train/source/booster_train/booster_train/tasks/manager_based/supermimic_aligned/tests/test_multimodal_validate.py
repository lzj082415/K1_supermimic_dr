"""Is the K1 dynamics genuinely multi-modal at the (s_t, a_t) level?

The flow-matching proposal only pays off if "same (s, a) -> different s'" is
real.  This measures exactly that on the reference motion library, which is
the ground truth the world model is fitted to.

For each query state s_t it finds the K nearest *other* frames in the
representation space reachable from the same clip library, then compares their
one-step deltas  Δs = s_{t+1} - s_t.  Two outcomes:

  * small spread  -> the next state is (nearly) a function of (s_t, a_t).
                     Multi-modality is not the error source; a richer
                     generative model will not help.
  * large spread  -> same state, different futures.  A point predictor must
                     average them, which is exactly a compounding error.

The comparison is against the spread of a *random* state pair, so the number
is a ratio, not an absolute.

Usage: python -m ...tests.test_multimodal_validate [--k 8] [--queries 4000]
"""
import argparse
import glob
import json
import os

import numpy as np
import torch

DATA = '/root/gpufree-data/k1/datasets/LAFAN1_G1_to_K1_50hz_full/npz/*.npz'
# Representation space, matching ``representation.represent``:
#   root height (1), projected gravity (3), body lin vel (3), body ang vel (3),
#   joint pos (22), joint vel (22)
BODY = 'Trunk'


def load():
    files = sorted(glob.glob(DATA))
    states, deltas, names = [], [], []
    for path in files:
        with np.load(path) as data:
            root = data['body_names'].tolist().index(BODY)
            pos = data['body_pos_w'][:, root]
            quat = data['body_quat_w'][:, root]
            lin = data['body_lin_vel_w'][:, root]
            ang = data['body_ang_vel_w'][:, root]
            q = data['joint_pos']
            dq = data['joint_vel']
        rep = np.concatenate([pos[:, 2:3], gravity(quat), lin, ang, q, dq], -1)
        # Δs needs a successor frame, so the last frame of each clip is dropped
        # from *both* arrays: ``states`` and ``deltas`` stay length-aligned and
        # the k-NN index used for a delta is the same index used for its state.
        states.append(rep[:-1].astype(np.float32))
        deltas.append((rep[1:] - rep[:-1]).astype(np.float32))
        names.append(os.path.basename(path))
    return states, deltas, names


def gravity(quat):
    """Projected gravity in the body frame, same convention as the codebase."""
    w, x, y, z = quat[:, 0], quat[:, 1], quat[:, 2], quat[:, 3]
    gx = -2 * (y * z - w * x)
    gy = -2 * (x * z + w * y)
    gz = -(1 - 2 * (x * x + y * y))
    return np.stack([gx, gy, gz], -1).astype(np.float32)


def normalise(rep):
    """Per-dimension z-score over the pooled library, so kNN is not dominated
    by whatever dimension happens to have the largest raw units."""
    mean = rep.mean(0, keepdims=True)
    std = rep.std(0, keepdims=True)
    return (rep - mean) / np.maximum(std, 1e-6)


def knn_deltas(states, deltas, queries, k, device):
    """For each query, spread of the one-step deltas of its k nearest frames.

    ``queries`` are indices into ``states``; the query frame itself is masked
    out of the neighbour list, so "nearest" means the nearest *other* frame.
    ``uniform`` gives 2% distance jitter to the query so several frames can tie
    for near-zero distance without an arbitrary index winning every time.
    """
    tensor = torch.from_numpy(states).to(device)
    d_tensor = torch.from_numpy(deltas).to(device)
    q_tensor = torch.from_numpy(states[queries]).to(device)
    q_index = torch.from_numpy(np.asarray(queries)).to(device)
    out_local, out_global, nn_dist = [], [], []
    chunk = max(1, int(2e7 // max(tensor.shape[0], 1)))
    for start in range(0, q_tensor.shape[0], chunk):
        block = q_tensor[start:start + chunk]
        dist = torch.cdist(block, tensor).square()
        rows = torch.arange(start, start + block.shape[0], device=device)
        dist[torch.arange(block.shape[0], device=device), q_index[rows]] = float('inf')
        values, index = dist.topk(k, largest=False)
        out_local.append(d_tensor[index].clone())
        nn_dist.append(values[:, 0])
        pick = torch.randint(0, tensor.shape[0], (block.shape[0], k), device=device)
        out_global.append(d_tensor[pick])
    return torch.cat(out_local, 0), torch.cat(out_global, 0), torch.cat(nn_dist, 0)


def spread(deltas):
    """Per-query spread of the delta set, averaged over the 28 dims."""
    return deltas.std(dim=1).mean(-1)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--k', type=int, default=8)
    parser.add_argument('--queries', type=int, default=4000)
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[INFO] device {device}', flush=True)
    states, deltas, names = load()
    print(f'[INFO] {len(states)} clips, {sum(len(s) for s in states)} frames', flush=True)

    pooled = normalise(np.concatenate(states, 0))
    pooled_delta = np.concatenate(deltas, 0)

    rng = np.random.default_rng(0)
    queries = rng.choice(len(pooled), size=min(args.queries, len(pooled)), replace=False)

    local, glob, nn_dist = knn_deltas(pooled, pooled_delta, queries, args.k, device)
    print(f'[INFO] nn distance: median {nn_dist.median():.4f} '
          f'p90 {nn_dist.quantile(0.9):.4f}', flush=True)

    s_local = spread(local).cpu().numpy()
    s_glob = spread(glob).cpu().numpy()
    report = {
        'device': str(device),
        'k': args.k,
        'frames': int(len(pooled)),
        'clips': len(names),
        'queries': int(len(queries)),
        'nn_distance': {'median': round(float(nn_dist.median()), 5),
                        'p90': round(float(nn_dist.quantile(0.9)), 5)},
        'delta_spread_local': {'mean': round(float(s_local.mean()), 6),
                               'p05': round(float(np.quantile(s_local, 0.05)), 6),
                               'p50': round(float(np.quantile(s_local, 0.5)), 6),
                               'p95': round(float(np.quantile(s_local, 0.95)), 6)},
        'delta_spread_global': {'mean': round(float(s_glob.mean()), 6),
                                'p50': round(float(np.quantile(s_glob, 0.5)), 6)},
        'multimodality_ratio': round(float(s_local.mean() / max(s_glob.mean(), 1e-12)), 4),
    }

    # Per-dimension: which components carry the disagreement?
    per_dim = local.std(dim=1).mean(0).cpu().numpy()
    labels = (['root_height'] + [f'gravity_{i}' for i in range(3)]
              + [f'lin_vel_{i}' for i in range(3)] + [f'ang_vel_{i}' for i in range(3)]
              + [f'joint_pos_{i}' for i in range(22)] + [f'joint_vel_{i}' for i in range(22)])
    order = np.argsort(-per_dim)
    report['top_dims'] = [{'dim': labels[i], 'spread': round(float(per_dim[i]), 6)}
                          for i in order[:10]]

    print('\n' + '=' * 66)
    print('MULTI-MODALITY DIAGNOSTIC')
    print('=' * 66)
    print(f"  frames                : {report['frames']}  ({report['clips']} clips)")
    print(f"  near-neighbour dist   : median {report['nn_distance']['median']}  "
          f"p90 {report['nn_distance']['p90']}")
    print(f"  Δs spread (k-NN)      : {report['delta_spread_local']['mean']:.6f}")
    print(f"  Δs spread (random)    : {report['delta_spread_global']['mean']:.6f}")
    print(f"  multi-modality ratio  : {report['multimodality_ratio']:.4f}")
    print('  top differing dims    :')
    for row in report['top_dims'][:6]:
        print(f"      {row['dim']:16s} {row['spread']:.6f}")
    print('=' * 66)
    print('  ratio << 1 -> next state is nearly a function of the state;')
    print('               flow matching has little to model.')
    print('  ratio ~ 1  -> same state, many futures; generative dynamics')
    print('               is warranted.')
    print('=' * 66)

    if args.output:
        with open(args.output, 'w') as handle:
            json.dump(report, handle, indent=2)
        print(f'wrote {args.output}')


if __name__ == '__main__':
    main()
