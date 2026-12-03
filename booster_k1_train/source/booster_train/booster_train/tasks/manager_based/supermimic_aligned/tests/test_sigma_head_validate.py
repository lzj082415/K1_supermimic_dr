"""Validate whether a heteroscedastic sigma head is learnable in the K1 WM.

Five checks, each answering one question the proposal needs; if any fails the
whole "uncertainty replaces the cap" story fails.

  C0  Is there signal to learn at all?  Take the *real* logged window and give
      the model its own true state at frame j, then predict frame j+1.  The
      error is the 1-step-perfect-info floor.  If that floor is ~0 everywhere,
      every rollout error comes from compounding and a state-dependent sigma has
      nothing to fit -- only a step-dependent one does.

  C1  With the real window rolled autoregressively (what ``fit_world`` does),
      what does the step-decayed residual look like?  This is signal A: teacher
      forcing the model never gets, exposed as a *label* (no gradient, no
      collapse).  Measured within-start spread says whether sigma can be
      state-dependent at all.

  C2  Train a ``DynamicsV2`` (mu head + logvar head, one shared trunk) with
      heteroscedastic Gaussian NLL on the same k-step windows.  Does the head
      learn a non-uniform sigma, and does it grow with the step index?

  C3  Is the learned sigma *calibrated*?  Autoregressively roll from real
      states and compare the model's own drift -- its off-manifold input from
      frame 2 onward -- against accumulated sigma.  BPTT walks exactly this
      path, so this is the sigma the cap would have to replace.

  C5  Does sigma discriminate?  Split starts by accumulated sigma at the
      quartiles and compare the model's own drift in each group.

Usage:  python -m ...tests.test_sigma_head_validate [--checkpoint PATH] [--iters N]
        ``--checkpoint`` defaults to the group-D run when a GPU is present; on
        CPU the dynamics stay random and only C0/C1 are meaningful.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from torch import nn

from booster_train.tasks.manager_based.supermimic_legacy.kinematics import Kinematics
from booster_train.tasks.manager_based.supermimic_legacy.math_utils import unit
from booster_train.tasks.manager_based.supermimic_legacy.task import Reference
from booster_train.tasks.manager_based.supermimic_aligned.config import AlignedGaussCfg
from booster_train.tasks.manager_based.supermimic_aligned.learner import Learner
from booster_train.tasks.manager_based.supermimic_aligned.models import Actor, Critic, Dynamics
from booster_train.tasks.manager_based.supermimic_aligned.representation import (
    aux_state, goals_from_reference, integrate, loss_blocks, represent, split_rep,
)

URDF = '/root/gpufree-data/K1_supermimic_dr/booster_assets/robots/K1/K1_22dof.urdf'
CLIP = ('/root/gpufree-data/k1/datasets/LAFAN1_G1_to_K1_50hz_full/npz/'
        'walk1_subject1.npz')
D_DEFAULT = ('/root/gpufree-share/k1_dr_fourgroup/'
             'k1_dr_D_cap_rrho_gauss_s42_i20000_20261202-010651/model_20000.pt')
BODIES = ['Trunk', 'Head_2', 'Left_Hip_Roll', 'Left_Shank', 'left_foot_link', 'Right_Hip_Roll',
          'Right_Shank', 'right_foot_link', 'Left_Arm_2', 'Left_Arm_3', 'left_hand_link',
          'Right_Arm_2', 'Right_Arm_3', 'right_hand_link']
WINDOW, HORIZON, JOINTS = 8, 32, 22
# CPU is the only device here (no /dev/nvidia*), so the batch is sized for a
# ~4k-parameter trunk rather than the trained 3x2048 one.
BATCH = int(os.environ.get('SIGMA_BATCH', '512'))
BUFFER = int(os.environ.get('SIGMA_BUFFER', '128'))
HIDDEN = int(os.environ.get('SIGMA_HIDDEN', '64'))
CACHE = os.environ.get('SIGMA_CACHE', '/tmp/sigma_actions.pt')

# ``Dynamics`` emits [dv(3), dw(3), ddq(J)] = 6 + J dims.  ``loss_blocks`` names
# four blocks: root_pos(3), root_ori(9), joint_pos(J), joint_vel(J).  The 9-dim
# orientation block does not map onto one output, so it is carried by the whole
# 6-dim [dv, dw] pair while the joint blocks take their own slice.
_PRED_DIM = 6 + JOINTS
_LAYOUT = {'root_pos': (slice(0, 3), 3), 'root_ori': (slice(0, 6), 9),
           'joint_pos': (slice(6, 6 + JOINTS), JOINTS),
           'joint_vel': (slice(6 + JOINTS, 6 + 2 * JOINTS), JOINTS)}


# ------------------------------------------------------------------ sigma head
class DynamicsV2(nn.Module):
    """``Dynamics`` trunk plus a log-variance head.  ``mu`` stays bit-identical."""

    def __init__(self, base: Dynamics, init_logvar=math.log(1e-3)):
        super().__init__()
        self.base = base
        self.prediction_dim = base.prediction_dim
        width = base.net[-1].in_features
        # One scalar log-variance per (state, action): see ``nll_step``.
        self.logvar_head = nn.Linear(width, 1)
        nn.init.zeros_(self.logvar_head.weight)
        nn.init.constant_(self.logvar_head.bias, init_logvar)

    def hidden(self, rep, action, context):
        features = torch.cat((self.base.state_norm(rep), self.base.action_norm(self.base.proc(action)),
                              context), -1)
        hidden = features
        for layer in self.base.net[:-1]:
            hidden = layer(hidden)
        return hidden

    def forward(self, rep, action, context):
        hidden = self.hidden(rep, action, context)
        return self.base.net[-1](hidden), self.logvar_head(hidden)


def nll_step(learner, pred_aux, pred_rep, gt_aux, gt_rep, logvar):
    """Heteroscedastic NLL with ONE log-variance per rollout step.

    ``Dynamics`` emits 6+J numbers that ``loss_blocks`` splits into four blocks
    of 3/9/J/J dims, so no fixed slice lines up with the orientation block.  One
    scalar ``logvar`` per (rollout, step) is the honest object: it says "this
    predicted step is this uncertain", pooled over every block, which is also
    exactly what BPTT would need for a per-step trust weight.  The Bryson
    weighting of ``bryson_loss`` is preserved so the scale matches the baseline.
    """
    pred, gt = loss_blocks(pred_aux, pred_rep), loss_blocks(gt_aux, gt_rep)
    var = logvar.exp().unsqueeze(-1)
    total, width_total = pred_aux.new_zeros(()), 0
    for name, weight in learner.loss_weights.items():
        err = (pred[name] - gt[name]).square()
        nll = err / (2 * var) + 0.5 * logvar.unsqueeze(-1)
        total = total + nll.mean() * weight * err.shape[-1]
        width_total += err.shape[-1]
    return total / width_total


# ---------------------------------------------------------------------- setup
def build(device, checkpoint):
    names = [str(v) for v in np.load(CLIP)['joint_names'].tolist()]
    reference = Reference(CLIP, names, BODIES, device=device)
    kinematics = Kinematics(URDF, names, BODIES)
    cfg = AlignedGaussCfg()
    cfg.dynamics_hidden, cfg.actor_hidden, cfg.critic_hidden = (HIDDEN,), (HIDDEN,), (HIDDEN,)
    cfg.compile_mode = None
    cfg.validate()
    goal = cfg.goal_frames * (44 + 6)
    dynamics = Dynamics(JOINTS, 26, cfg.dynamics_hidden, torch.ones(JOINTS), torch.zeros(JOINTS))
    actor = Actor(JOINTS, goal, 8, cfg.actor_hidden, False, cfg.log_std_min, cfg.log_std_max,
                  cfg.log_std_init, 6 + 3 * JOINTS)
    critic = Critic(54 + goal + 30 + 26, cfg.critic_hidden)
    learner = Learner(dynamics, actor, critic, reference, kinematics,
                      torch.tensor([[-10., 10.]]).repeat(JOINTS, 1), cfg, device,
                      torch.zeros(JOINTS))
    loaded = None
    if checkpoint:
        data = torch.load(checkpoint, map_location=device, weights_only=False)
        dynamics.load_state_dict(data['dynamics'])
        if 'actor' in data:
            actor.load_state_dict(data['actor'])
        loaded = os.path.basename(checkpoint)
    return learner, reference, cfg, loaded


def realised_states(reference, phase_ids):
    """57-dim gencoord states straight from the clip arrays (coherent in time)."""
    root_p = reference.p[phase_ids, reference.root]
    root_r = unit(reference.r[phase_ids, reference.root])
    return torch.cat((root_p, root_r, reference.q[phase_ids],
                      reference.v[phase_ids, reference.root],
                      reference.w[phase_ids, reference.root],
                      reference.dq[phase_ids]), -1)


# -------------------------------------------------------------- diagnostics
def block_residual(learner, pred_aux, pred_rep, gt_aux, gt_rep):
    pred, gt = loss_blocks(pred_aux, pred_rep), loss_blocks(gt_aux, gt_rep)
    return {name: (pred[name] - gt[name]).square().mean(-1) for name in learner.loss_weights}


def summarise(value):
    q = torch.quantile(value.double(), torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64))
    return {'mean': round(float(value.mean()), 8), 'p05': round(float(q[0]), 8),
            'p50': round(float(q[1]), 8), 'p95': round(float(q[2]), 8),
            'spread_p95_p05': round(float(q[2] / q[0].clamp_min(1e-14)), 2)}


def within_start_spread(learner, res_by_step):
    """Per-state spread OUTSIDE the step trend: how much sigma can be per-state."""
    tensor = torch.stack([res_by_step[j]['joint_pos'] for j in range(WINDOW - 1)], -1)
    per_start = tensor.mean(-1)
    q = torch.quantile(per_start.double(), torch.tensor([0.05, 0.5, 0.95], dtype=torch.float64))
    return {'mean': round(float(per_start.mean()), 8), 'p05': round(float(q[0]), 8),
            'p50': round(float(q[1]), 8), 'p95': round(float(q[2]), 8),
            'spread_p95_p05': round(float(q[2] / q[0].clamp_min(1e-14)), 2)}


def calibration(err, var):
    z = err / var.clamp_min(1e-14)
    return round(float(z.mean()), 4), round(float(z.std(unbiased=False)), 4)


# --------------------------------------------------------------------- main
def run(args):
    import time
    tick = time.time()

    def mark(label):
        nonlocal tick
        print(f'[T {time.time() - tick:7.1f}s] {label}', flush=True)
        tick = time.time()

    torch.manual_seed(args.seed)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    checkpoint = args.checkpoint or (D_DEFAULT if device.type == 'cuda' else None)
    learner, reference, cfg, loaded = build(device, checkpoint)
    mark('build (Reference/Kinematics/ckpt)')
    report = {'device': device.type, 'checkpoint': loaded, 'window': WINDOW, 'batch': BATCH}
    if loaded is None:
        print('[WARN] no checkpoint: dynamics are randomly initialised. '
              'C0/C1 numbers are not about the trained model.', file=sys.stderr)

    phase = torch.randint(0, reference.length - WINDOW - 5, (BATCH,), device=device)
    steps = phase[:, None] + torch.arange(WINDOW + 1, device=device)[None]
    states = realised_states(reference, steps)
    rep, aux = represent(states), aux_state(states)
    context = torch.zeros(BATCH, 26, device=device)
    mark(f'sample states ({reference.num_clips} clips, {reference.length} frames)')

    # Actions: the D policy on the real states.  A finished run's replay is not
    # on disk, so the policy is the only faithful action source.  Cached because
    # the trunk is slow on CPU and reruns should not pay for it again.
    if os.path.exists(CACHE):
        blob = torch.load(CACHE, map_location=device)
        if blob.get('batch') == BATCH and blob.get('seed') == args.seed:
            actions = blob['actions']
            mark(f'actor actions from cache {CACHE}')
        else:
            blob = None
    else:
        blob = None
    if blob is None:
        previous = torch.zeros(BATCH, JOINTS, device=device)
        actions = []
        for t in range(WINDOW):
            _, actor_goal = goals_from_reference(reference, steps[:, t], aux[:, t, :3], aux[:, t, 3:7],
                                                cfg.goal_frames, cfg.goal_stride)
            action = learner.actor(learner._actor_history(rep[:, t], previous), actor_goal)
            actions.append(action)
            previous = action
        actions = torch.stack(actions, 1)
        torch.save({'actions': actions.cpu(), 'batch': BATCH, 'seed': args.seed}, CACHE)
        mark(f'actor actions on real states (cached to {CACHE})')

    # ---- C0: one-step floor with perfect information
    with torch.no_grad():
        floor = []
        for t in range(WINDOW - 1):
            nxt_aux, nxt_rep = learner.model_step(aux[:, t], rep[:, t], actions[:, t], context)
            block = block_residual(learner, nxt_aux, nxt_rep, aux[:, t + 1], rep[:, t + 1])
            floor.append({name: round(float(v.mean()), 8) for name, v in block.items()})
        report['C0_one_step_floor'] = floor

    # ---- C1: autoregressive residual on the real window (signal A)
    with torch.no_grad():
        cur_aux, cur_rep = aux[:, 0], rep[:, 0]
        res_by_step = []
        for t in range(WINDOW - 1):
            cur_aux, cur_rep = learner.model_step(cur_aux, cur_rep, actions[:, t], context)
            res_by_step.append(block_residual(learner, cur_aux, cur_rep,
                                              aux[:, t + 1], rep[:, t + 1]))
        total = {name: torch.stack([res_by_step[j][name] for j in range(WINDOW - 1)], 1).mean(-1)
                 for name in learner.loss_weights}
        report['C1_residual_by_step'] = {
            name: [round(float(res_by_step[j][name].mean()), 8) for j in range(WINDOW - 1)]
            for name in ('joint_pos', 'root_ori')}
        report['C1_state_spread_joint_pos'] = within_start_spread(learner, res_by_step)
        difficulty = {'root_height': aux[:, 0, 2].abs(),
                      'joint_speed': split_rep(rep[:, 0])[5].abs().mean(-1),
                      'joint_excursion': split_rep(rep[:, 0])[4].abs().mean(-1)}
        report['C1_corr_with_difficulty'] = {
            label: round(float(torch.corrcoef(torch.stack([feat.double(),
                                                           total['joint_pos'].double()]))[0, 1]), 4)
            for label, feat in difficulty.items()}
    mark('C0 one-step floor + C1 autoregressive residual')

    # ---- C2: train the logvar head with heteroscedastic NLL
    model = DynamicsV2(learner.dynamics).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    slices = torch.randperm(BATCH, device=device)
    curve, sigma_by_step = [], None
    for it in range(args.iters):
        sel = slices[(it % (BATCH // BUFFER)) * BUFFER:(it % (BATCH // BUFFER)) * BUFFER + BUFFER]
        cur_aux, cur_rep = aux[sel, 0], rep[sel, 0]
        loss = cur_aux.new_zeros(())
        step_var = []
        for t in range(WINDOW - 1):
            mu, logvar = model(cur_rep, actions[sel, t], context[sel])
            cur_aux, cur_rep = integrate(cur_aux, cur_rep, mu, cfg.dt, learner.coeff)
            loss = loss + nll_step(learner, cur_aux, cur_rep, aux[sel, t + 1], rep[sel, t + 1], logvar)
            step_var.append(float(logvar[:, _LAYOUT['joint_pos'][0]].exp().mean()))
        loss = loss / (WINDOW - 1)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sigma_by_step = [round(v, 8) for v in step_var]
        if it % 40 == 0 or it == args.iters - 1:
            curve.append({'iter': it, 'nll': round(float(loss), 6), 'sigma': sigma_by_step})
            print(f'  iter {it:4d}  nll {float(loss):.6f}  sigma {sigma_by_step[:4]}...', flush=True)
    report['C2_nll_curve'] = curve
    report['C2_sigma_by_step'] = sigma_by_step
    report['C2_sigma_growth'] = round(sigma_by_step[-1] / max(sigma_by_step[0], 1e-12), 3)

    # ---- C3 / C5: calibration against the model's own drift under BPTT's path
    with torch.no_grad():
        walk = {'steps': min(HORIZON, WINDOW - 1), 'rows': []}
        cur_aux, cur_rep = aux[:, 0], rep[:, 0]
        acc = torch.zeros(BATCH, device=device)
        per_start = []
        for t in range(walk['steps']):
            mu, logvar = model(cur_rep, actions[:, t], context)
            cur_aux, cur_rep = integrate(cur_aux, cur_rep, mu, cfg.dt, learner.coeff)
            var = logvar[:, _LAYOUT['joint_pos'][0]].exp().mean(-1)
            acc = acc + var
            drift = (split_rep(cur_rep)[4] - split_rep(rep[:, 0])[4]).square().mean(-1)
            z_mean, z_std = calibration(drift, acc)
            walk['rows'].append({'k': t + 1, 'drift': round(float(drift.mean()), 8),
                                 'sigma2_acc': round(float(acc.mean()), 8),
                                 'z_mean': z_mean, 'z_std': z_std})
        per_start = acc
        q = torch.quantile(per_start.double(), torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64))
        groups = [per_start <= q[0], (per_start > q[0]) & (per_start <= q[1]),
                  (per_start > q[1]) & (per_start <= q[2]), per_start > q[2]]
        labels = ['q1_low_sigma', 'q2', 'q3', 'q4_high_sigma']
        report['C3_walk_calibration'] = walk['rows']
        report['C5_sigma_discriminates'] = {
            label: {'sigma2': round(float(per_start[mask].mean()), 8),
                    'drift': round(float(((split_rep(cur_rep)[4] - split_rep(rep[:, 0])[4])
                                          .square().mean(-1))[mask].mean()), 8)}
            for label, mask in zip(labels, groups)}

    g = report
    print('\n' + '=' * 68)
    print('GATE SUMMARY')
    print('=' * 68)
    floor = sum(v['joint_pos'] for v in g['C0_one_step_floor']) / len(g['C0_one_step_floor'])
    print(f"  C0  one-step floor (joint_pos)     : {floor:.3e}")
    print(f"  C1  residual p95/p05 (within start): {g['C1_state_spread_joint_pos']['spread_p95_p05']}")
    print(f"      residual by step                : {g['C1_residual_by_step']['joint_pos']}")
    print(f"      corr with joint speed           : {g['C1_corr_with_difficulty']['joint_speed']}")
    print(f"  C2  sigma growth step1 -> step7     : {g['C2_sigma_growth']}x")
    print(f"      sigma by step                   : {g['C2_sigma_by_step']}")
    z = [row['z_mean'] for row in g['C3_walk_calibration']]
    print(f"  C3  z=drift/acc_sigma2 mean         : {z}")
    hi = g['C5_sigma_discriminates']
    ratio = hi['q4_high_sigma']['drift'] / max(hi['q1_low_sigma']['drift'], 1e-14)
    print(f"  C5  drift high-sigma / low-sigma    : {ratio:.2f}x")
    print('=' * 68)
    print('  PASS if: C1 spread > 2 OR C2 growth > 1.2; and C5 ratio > 1.5')
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', type=str, default=None)
    parser.add_argument('--iters', type=int, default=400)
    parser.add_argument('--lr', type=float, default=2e-4)
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', type=str, default=None)
    args = parser.parse_args()
    report = run(args)
    if args.output:
        with open(args.output, 'w') as handle:
            json.dump(report, handle, indent=2)
        print(f'wrote {args.output}')


if __name__ == '__main__':
    main()
