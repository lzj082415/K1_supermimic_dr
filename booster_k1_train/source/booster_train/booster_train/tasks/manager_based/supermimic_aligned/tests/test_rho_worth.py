"""H1: inside a gradient-norm band, does rho still predict what a rollout is worth?

Paper (Dang & Edelkamp) trust region is one-dimensional in G: w = min(1, k*med/G).
H1 asks whether rho -- the D-group repeatability, <g1,g2>/((||g1||^2+||g2||^2)/2)
with g1 the sampled rollout and g2 the mean-action rollout -- still stratifies
gradient worth INSIDE a G band.  If yes, a 2D (G, rho) region has evidence.

Worth is measured on an independent redraw g3 so it is not circular with rho
(rho already consumes g1 and g2).  Everything is in units of the batch median
of G, matching the paper's Fig. 1.

Runs the real D checkpoint.  On CPU the 3x2048 trunk over 32 steps is far too
slow, so use GPU.

  python -m ...tests.test_rho_worth --checkpoint .../model_20000.pt --starts 512
"""
import argparse
import json
import os

import numpy as np
import torch

from booster_train.tasks.manager_based.supermimic_legacy.kinematics import Kinematics
from booster_train.tasks.manager_based.supermimic_aligned.config import AlignedGaussCfg
from booster_train.tasks.manager_based.supermimic_aligned.learner import Learner
from booster_train.tasks.manager_based.supermimic_aligned.models import Actor, Critic, Dynamics
from booster_train.tasks.manager_based.supermimic_aligned.representation import (
    aux_state, goals_from_reference, represent,
)
from booster_train.tasks.manager_based.supermimic_aligned.rho_table import stack_action_grads
from booster_train.tasks.manager_based.supermimic_legacy.task import Reference

URDF = '/root/gpufree-data/K1_supermimic_dr/booster_assets/robots/K1/K1_22dof.urdf'
CLIPS = [
    '/root/gpufree-data/k1/datasets/LAFAN1_G1_to_K1_50hz_full/npz/walk1_subject1.npz',
    '/root/gpufree-data/k1/datasets/LAFAN1_G1_to_K1_50hz_full/npz/run1_subject2.npz',
]
D_CKPT = ('/root/gpufree-share/k1_dr_fourgroup/'
          'k1_dr_D_cap_rrho_gauss_s42_i20000_20261202-010651/model_20000.pt')
BODIES = ['Trunk', 'Head_2', 'Left_Hip_Roll', 'Left_Shank', 'left_foot_link', 'Right_Hip_Roll',
          'Right_Shank', 'right_foot_link', 'Left_Arm_2', 'Left_Arm_3', 'left_hand_link',
          'Right_Arm_2', 'Right_Arm_3', 'right_hand_link']
JOINTS = 22
EDGES = (0.0, 1.0, 3.0, 10.0, float('inf'))


def urdf_joint_limits(path, names):
    """Soft limits (0.9 x URDF) and the URDF zero pose, in dataset joint order."""
    import xml.etree.ElementTree as ET
    xml = ET.parse(path).getroot()
    low, high = [], []
    for name in names:
        joint = next(j for j in xml.findall('joint') if j.attrib['name'] == name)
        limit = joint.find('limit')
        low.append(float(limit.attrib['lower']) if limit is not None else -3.14)
        high.append(float(limit.attrib['upper']) if limit is not None else 3.14)
    factor = 0.9
    low, high = torch.tensor(low), torch.tensor(high)
    centre, half = 0.5 * (low + high), 0.5 * (high - low) * factor
    return torch.stack((centre - half, centre + half), -1)


def build(device, checkpoint):
    clip = CLIPS[0]
    names = [str(v) for v in np.load(clip)['joint_names'].tolist()]
    reference = Reference(clip, names, BODIES, device=device)
    kinematics = Kinematics(URDF, names, BODIES)
    cfg = AlignedGaussCfg()
    cfg.compile_mode = None
    cfg.validate()
    goal = cfg.goal_frames * (44 + 6)          # actor goal: 500
    world_goal = goal + cfg.goal_frames * 3    # critic goal: 530
    context_dim = 29                           # matches both checkpoint heads
    dynamics = Dynamics(JOINTS, context_dim, cfg.dynamics_hidden,
                        torch.ones(JOINTS), torch.zeros(JOINTS))
    actor = Actor(JOINTS, goal, cfg.latent_dim, cfg.actor_hidden, cfg.stochastic_policy,
                  cfg.log_std_min,
                  cfg.log_std_max, cfg.log_std_init, 6 + 3 * JOINTS)
    critic = Critic(54 + world_goal + context_dim, cfg.critic_hidden)
    soft_limits = urdf_joint_limits(URDF, names).to(device)
    default_q = torch.zeros(JOINTS, device=device)
    learner = Learner(dynamics, actor, critic, reference, kinematics,
                      soft_limits, cfg, device, default_q)
    if checkpoint:
        data = torch.load(checkpoint, map_location=device, weights_only=False)
        dynamics.load_state_dict(data['dynamics'])
        actor.load_state_dict(data['actor'])
        critic.load_state_dict(data['critic'])
        print(f'[INFO] loaded {os.path.basename(checkpoint)} @ step {data.get("steps")}', flush=True)
    for module in (dynamics, actor, critic):
        module.to(device).eval()
    return learner, reference, cfg


def realised_states(reference, phase):
    return torch.cat((reference.p[phase, reference.root],
                      reference.r[phase, reference.root],
                      reference.q[phase],
                      reference.v[phase, reference.root],
                      reference.w[phase, reference.root],
                      reference.dq[phase]), -1)


def grads_of(learner, state, context, phase, previous, sample):
    """Stacked action grads of one rollout and its own return."""
    cfg = learner.cfg
    with torch.enable_grad():
        aux, rep = aux_state(state), represent(state)
        survival = state.new_ones(state.shape[0])
        ret = state.new_zeros(state.shape[0])
        acts = []
        cur_phase = phase
        for t in range(cfg.horizon):
            _, actor_goal = goals_from_reference(learner.reference, cur_phase, aux[..., :3],
                                                 aux[..., 3:7], cfg.goal_frames, cfg.goal_stride)
            history = learner._actor_history(rep, previous)
            action = learner.actor.sample(history, actor_goal)[0] if sample \
                else learner.actor(history, actor_goal)
            acts.append(action)
            aux, rep, reward, done, _ = learner.imagined_step(
                aux, rep, action, previous, context, cur_phase)
            ret = ret + cfg.gamma ** t * survival * reward
            survival = survival * (1 - done)
            cur_phase = torch.minimum(cur_phase + 1, learner.reference.last_frame_of(cur_phase))
            previous = action
        wgoal, _ = goals_from_reference(learner.reference, cur_phase, aux[..., :3],
                                        aux[..., 3:7], cfg.goal_frames, cfg.goal_stride)
        boot = learner.critic(learner._critic_features(rep, wgoal, context)).clamp(
            max=learner.value_max)
        objective = ret + cfg.gamma ** cfg.horizon * survival * boot
        grads = torch.autograd.grad(objective.sum(), acts)
    return stack_action_grads([g.detach() for g in grads]), ret.detach()


def rank_corr(a, b):
    ra = torch.argsort(torch.argsort(a)).double()
    rb = torch.argsort(torch.argsort(b)).double()
    return float(((ra - ra.mean()) / (ra.std() + 1e-12)
                  * ((rb - rb.mean()) / (rb.std() + 1e-12))).mean())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', default=D_CKPT)
    parser.add_argument('--starts', type=int, default=512)
    parser.add_argument('--output', default='/tmp/rho_worth.json')
    parser.add_argument('--chunk', type=int, default=256)
    args = parser.parse_args()

    torch.manual_seed(0)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f'[INFO] device {device}', flush=True)
    learner, reference, cfg = build(device, args.checkpoint)

    # Start states sampled over the clip, spaced out so they are not neighbours.
    n = args.starts
    span = reference.length - cfg.horizon - 10
    first = torch.randint(0, span, (n,), device=device)

    def probe_chunk(idx):
        state = realised_states(reference, first[idx])
        context = torch.zeros(idx.numel(), 29, device=device)
        previous = torch.zeros(idx.numel(), JOINTS, device=device)
        g1, ret1 = grads_of(learner, state, context, first[idx], previous, sample=True)
        g2, _ = grads_of(learner, state, context, first[idx], previous, sample=False)
        g3, _ = grads_of(learner, state, context, first[idx], previous, sample=True)
        return g1, g2, g3

    parts = [probe_chunk(torch.arange(a, min(a + args.chunk, n), device=device))
             for a in range(0, n, args.chunk)]
    g1, g2, g3 = (torch.cat([p[i] for p in parts], 0) for i in range(3))

    n1, n2, n3 = g1.norm(dim=-1), g2.norm(dim=-1), g3.norm(dim=-1)
    rho = (g1 * g2).sum(-1) / (0.5 * (n1 ** 2 + n2 ** 2)).clamp_min(1e-12)
    worth = (g1 * g3).sum(-1) / n1.clamp_min(1e-12)   # projection onto independent redraw
    median = n1.median().clamp_min(1e-12)
    ratio = (n1 / median).double()

    report = {'device': device.type, 'starts': n, 'median_G': float(median),
              'rho_mean': float(rho.mean()), 'rho_g_corr': round(rank_corr(rho.double(), ratio), 4),
              'bands': []}
    print(f'\n[INFO] G median {float(median):.4f}  rho mean {float(rho.mean()):.3f}  '
          f'corr(rho, G) {report["rho_g_corr"]:+.3f}', flush=True)

    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        mask = (ratio >= lo) & (ratio < hi)
        count = int(mask.sum())
        if count < 10:
            continue
        band_rho = rho[mask]
        band_worth = worth[mask] / median
        order = torch.argsort(band_rho)
        tert = []
        for a, b in ((0, count // 3), (count // 3, 2 * count // 3), (2 * count // 3, count)):
            idx = order[a:b]
            tert.append({'rho': round(float(band_rho[idx].mean()), 4),
                         'worth': round(float(band_worth[idx].mean()), 4), 'n': b - a})
        report['bands'].append({
            'band': f'{lo:g}-{hi:g}' if hi != float('inf') else f'>{lo:g}', 'n': count,
            'rho_mean': round(float(band_rho.mean()), 4),
            'worth_mean': round(float(band_worth.mean()), 4),
            'corr_rho_worth': round(rank_corr(band_rho.double(), band_worth.double()), 4),
            'tertiles': tert})

    print('\n' + '=' * 78)
    print('H1: does rho predict worth INSIDE a gradient-norm band?')
    print('=' * 78)
    print(f'  {"band":>9} {"n":>4} {"rho":>6} {"worth":>7} {"corr":>7}   '
          f'{"low rho":>8} {"mid":>8} {"high":>8}  {"hi/lo":>6}')
    for row in report['bands']:
        t = row['tertiles']
        hilo = t[2]['worth'] / max(abs(t[0]['worth']), 1e-9)
        print(f'  {row["band"]:>9} {row["n"]:>4} {row["rho_mean"]:>6.3f} '
              f'{row["worth_mean"]:>7.3f} {row["corr_rho_worth"]:>+7.3f}   '
              + ' '.join(f'{x["worth"]:>8.3f}' for x in t) + f'  {hilo:>6.2f}')
    print('=' * 78)
    with open(args.output, 'w') as handle:
        json.dump(report, handle, indent=2)
    print(f'wrote {args.output}')


if __name__ == '__main__':
    main()
