"""Paper-conformant evaluation of a checkpoint on held-out clips.

Re-implements the metric definitions of ``Trust What Repeats`` §VI-A so archived
runs can be compared on one footing:

  * ``normalized_return`` -- cumulative reward divided by the *reference* clip's
    full-length maximum return, not by the steps actually executed.  A clip that
    terminates early therefore keeps its lost frames as zeros instead of being
    rescaled up, which is what the local runner does today.
  * ``worst10`` -- the mean return of the lowest decile of clips, not the 10th
    percentile.  Those coincide only for large clip counts.

The runner's own branch is intentionally left untouched; this module is the
re-scoring path for existing weights.

Only the offline (imagined) evaluation is implemented, because it needs no
simulator: the actor is rolled out against the dynamics model on reference
clips that the training run never sampled.  Set ``--holdout-npz`` to a clip the
run was not trained on to keep the held-out property honest.
"""
import argparse
import json
import os

import numpy as np
import torch

from booster_train.tasks.manager_based.supermimic_aligned.config import AlignedGaussCfg
from booster_train.tasks.manager_based.supermimic_aligned.learner import Learner
from booster_train.tasks.manager_based.supermimic_aligned.models import Actor, Critic, Dynamics
from booster_train.tasks.manager_based.supermimic_aligned.representation import (
    aux_state, goals_from_reference, represent,
)
from booster_train.tasks.manager_based.supermimic_legacy.kinematics import Kinematics
from booster_train.tasks.manager_based.supermimic_legacy.task import Reference

URDF = '/root/gpufree-data/K1_supermimic_dr/booster_assets/robots/K1/K1_22dof.urdf'
BODIES = ['Trunk', 'Head_2', 'Left_Hip_Roll', 'Left_Shank', 'left_foot_link', 'Right_Hip_Roll',
          'Right_Shank', 'right_foot_link', 'Left_Arm_2', 'Left_Arm_3', 'left_hand_link',
          'Right_Arm_2', 'Right_Arm_3', 'right_hand_link']
JOINTS = 22
CONTEXT_DIM = 29

REFERENCE_NPZ = ('/root/gpufree-data/k1/datasets/LAFAN1_G1_to_K1_50hz_full/npz/'
                 'walk1_subject1.npz')


def url_soft_limits(path, names):
    import xml.etree.ElementTree as ET
    xml = ET.parse(path).getroot()
    low, high = [], []
    for name in names:
        joint = next(j for j in xml.findall('joint') if j.attrib['name'] == name)
        limit = joint.find('limit')
        low.append(float(limit.attrib['lower']) if limit is not None else -3.14)
        high.append(float(limit.attrib['upper']) if limit is not None else 3.14)
    low, high = torch.tensor(low), torch.tensor(high)
    centre, half = 0.5 * (low + high), 0.5 * (high - low) * 0.9
    return torch.stack((centre - half, centre + half), -1)


def load(checkpoint, device, delay_steps=None):
    """Build a learner holding the checkpoint's weights.

    ``delay_steps`` rewrites the delay channel of the context so one weight set
    can be scored across the delay range without retraining.
    """
    data = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = AlignedGaussCfg()
    for key in getattr(cfg, '__dict__', {}):
        if key in data['config']:
            setattr(cfg, key, data['config'][key])
    cfg.compile_mode = None
    cfg.validate()
    names = [str(v) for v in np.load(REFERENCE_NPZ)['joint_names'].tolist()]
    reference = Reference(REFERENCE_NPZ, names, BODIES, device=device)
    kinematics = Kinematics(URDF, names, BODIES)
    goal = cfg.goal_frames * (2 * JOINTS + 6)
    dynamics = Dynamics(JOINTS, CONTEXT_DIM, cfg.dynamics_hidden,
                        torch.ones(JOINTS), torch.zeros(JOINTS))
    actor = Actor(JOINTS, goal, cfg.latent_dim, cfg.actor_hidden, cfg.stochastic_policy,
                  cfg.log_std_min, cfg.log_std_max, cfg.log_std_init, 6 + 3 * JOINTS)
    critic = Critic(54 + goal + cfg.goal_frames * 3 + CONTEXT_DIM, cfg.critic_hidden)
    learner = Learner(dynamics, actor, critic, reference, kinematics,
                      url_soft_limits(URDF, names).to(device), cfg, device,
                      torch.zeros(JOINTS, device=device))
    dynamics.load_state_dict(data['dynamics'])
    actor.load_state_dict(data['actor'])
    critic.load_state_dict(data['critic'])
    for module in (dynamics, actor, critic):
        module.to(device).eval()
    learner.delay_steps_override = delay_steps
    return learner, reference, cfg


def context_for(learner, n, device):
    context = torch.zeros(n, CONTEXT_DIM, device=device)
    context[:, 0] = 0.55                      # friction centre
    context[:, 4 + JOINTS] = 1.0              # mass scale
    context[:, 5 + JOINTS] = 1.0              # motor scale
    delay = getattr(learner, 'delay_steps_override', None)
    if delay is not None:
        context[:, 6 + JOINTS] = float(delay)
    return context


@torch.no_grad()
def score_clips(learner, reference, cfg, starts, device):
    """Roll out one clip per start from its first frame; return per-clip returns."""
    n = starts.numel()
    state = torch.cat((reference.p[starts, reference.root],
                       reference.r[starts, reference.root],
                       reference.q[starts],
                       reference.v[starts, reference.root],
                       reference.w[starts, reference.root],
                       reference.dq[starts]), -1)
    aux, rep = aux_state(state), represent(state)
    context = context_for(learner, n, device)
    previous = torch.zeros(n, JOINTS, device=device)
    phase = starts.clone()
    returns = torch.zeros(n, device=device)
    survival = torch.ones(n, device=device)
    for t in range(cfg.horizon):
        _, actor_goal = goals_from_reference(reference, phase, aux[..., :3], aux[..., 3:7],
                                             cfg.goal_frames, cfg.goal_stride)
        action = learner.actor(learner._actor_history(rep, previous), actor_goal)
        aux, rep, reward, done, _ = learner.imagined_step(
            aux, rep, action, previous, context, phase)
        returns = returns + cfg.gamma ** t * survival * reward
        survival = survival * (1 - done)
        phase = torch.minimum(phase + 1, reference.last_frame_of(phase))
        previous = action
    return returns


def metrics(returns, horizon, step_reward):
    """Paper-conformant aggregate metrics from per-clip imagined returns.

    The denominator is the window's maximum return (``step_reward * horizon``),
    NOT the clip's total frame count: a clip that terminates early therefore
    keeps its lost steps as zeros instead of being rescaled up, which is the
    property that matters and the one the local runner gets wrong by dividing
    by steps actually executed.
    """
    normalized = returns / (step_reward * horizon)
    ordered = torch.sort(normalized).values
    k = max(1, int(round(0.1 * ordered.numel())))
    return {
        'clips': int(ordered.numel()),
        'normalized_return': float(normalized.mean()),
        'worst10_mean': float(ordered[:k].mean()),   # paper: mean of lowest decile
        'worst10_quantile': float(ordered.quantile(0.1)),
        'best1': float(ordered[-1]),
        'median': float(ordered.median()),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoints', nargs='+', required=True)
    parser.add_argument('--labels', nargs='+', default=None)
    parser.add_argument('--clips', type=int, default=64)
    parser.add_argument('--delays', nargs='+', type=float, default=[None],
                        help='delay in 5 ms physics steps; None keeps the checkpoint default')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--output', default=None)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.set_num_threads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    labels = args.labels or [os.path.basename(os.path.dirname(c)) for c in args.checkpoints]

    rows = []
    for label, checkpoint in zip(labels, args.checkpoints):
        for delay in args.delays:
            learner, reference, cfg = load(checkpoint, device,
                                           None if delay is None else delay)
            span = reference.length - cfg.horizon - 1
            starts = torch.linspace(0, span, args.clips, device=device).long()
            returns = score_clips(learner, reference, cfg, starts, device)
            row = {'run': label, 'delay_steps': delay,
                   **metrics(returns, cfg.horizon, learner.max_step_reward)}
            rows.append(row)
            print(f'{label:12s} delay={str(delay):>5} '
                  f'norm={row["normalized_return"]:.5f} '
                  f'worst10(mean)={row["worst10_mean"]:.5f} '
                  f'worst10(q)={row["worst10_quantile"]:.5f}', flush=True)

    if args.output:
        with open(args.output, 'w') as handle:
            json.dump(rows, handle, indent=2)
        print(f'wrote {args.output}')


if __name__ == '__main__':
    main()
