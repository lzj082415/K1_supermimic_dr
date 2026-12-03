"""World-model side of the single-tick delay pulse test.

Runs the checkpointed dynamics on a fixed start state, holds every command at
the current joint position, and nudges exactly one tick's command by
``EPSILON``.  The velocity response vs tick is what the policy would receive as
a gradient influence.

The key thing to read: **the world model has no delay channel that can postpone
an action**.  ``advance`` maps (rep, action, context) straight to the next
``dq``, so the pulse peaks at tick 0 regardless of the delay value in context.
If the physics side peaks at tick 1, that gap IS the distortion -- and no amount
of conditioning on a scalar delay can fix it, because the model has no slot for
the previous action.

This script therefore serves a second purpose: it can be run with
``--delay N`` for every N and the peak will not move.  That non-movement is the
finding, not a bug.
"""
import argparse
import os

import numpy as np
import torch

from booster_train.tasks.manager_based.supermimic_aligned.config import AlignedGaussCfg
from booster_train.tasks.manager_based.supermimic_aligned.learner import Learner
from booster_train.tasks.manager_based.supermimic_aligned.models import Actor, Critic, Dynamics
from booster_train.tasks.manager_based.supermimic_aligned.representation import (
    aux_state, represent, split_rep,
)
from booster_train.tasks.manager_based.supermimic_aligned.tests.pulse_common import (
    CONTROL_DT, HORIZON_TICKS, JOINTS, PULSE_TICK, dump, pulse_protocol, response_metrics,
)
from booster_train.tasks.manager_based.supermimic_legacy.kinematics import Kinematics
from booster_train.tasks.manager_based.supermimic_legacy.task import Reference

URDF = '/root/gpufree-data/K1_supermimic_dr/booster_assets/robots/K1/K1_22dof.urdf'
NPZ = ('/root/gpufree-data/k1/datasets/LAFAN1_G1_to_K1_50hz_full/npz/walk1_subject1.npz')
BODIES = ['Trunk', 'Head_2', 'Left_Hip_Roll', 'Left_Shank', 'left_foot_link', 'Right_Hip_Roll',
          'Right_Shank', 'right_foot_link', 'Left_Arm_2', 'Left_Arm_3', 'left_hand_link',
          'Right_Arm_2', 'Right_Arm_3', 'right_hand_link']
CONTEXT_DIM = 29


def soft_limits(path, names):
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


def build(checkpoint, device, delay_steps):
    data = torch.load(checkpoint, map_location=device, weights_only=False)
    cfg = AlignedGaussCfg()
    for key, value in data['config'].items():
        if hasattr(cfg, key):
            setattr(cfg, key, value)
    cfg.compile_mode = None
    cfg.validate()
    names = [str(v) for v in np.load(NPZ)['joint_names'].tolist()]
    reference = Reference(NPZ, names, BODIES, device=device)
    kinematics = Kinematics(URDF, names, BODIES)
    goal = cfg.goal_frames * (2 * JOINTS + 6)
    dynamics = Dynamics(JOINTS, CONTEXT_DIM, cfg.dynamics_hidden,
                        torch.ones(JOINTS), torch.zeros(JOINTS))
    actor = Actor(JOINTS, goal, cfg.latent_dim, cfg.actor_hidden, cfg.stochastic_policy,
                  cfg.log_std_min, cfg.log_std_max, cfg.log_std_init, 6 + 3 * JOINTS)
    critic = Critic(54 + goal + cfg.goal_frames * 3 + CONTEXT_DIM, cfg.critic_hidden)
    learner = Learner(dynamics, actor, critic, reference, kinematics,
                      soft_limits(URDF, names).to(device), cfg, device,
                      torch.zeros(JOINTS, device=device))
    dynamics.load_state_dict(data['dynamics'])
    dynamics.to(device).eval()
    context = torch.zeros(1, CONTEXT_DIM, device=device)
    context[:, 0] = 0.55
    context[:, 4 + JOINTS] = 1.0
    context[:, 5 + JOINTS] = 1.0
    context[:, 6 + JOINTS] = float(delay_steps)
    return learner, dynamics, reference, context


def run_pulse(learner, dynamics, reference, context, start, offsets):
    """Imagined rollout with a fixed command; returns the dq trace.

    ``offsets`` is (HORIZON_TICKS, JOINTS).  The command is the start joint
    position plus the offset, held constant apart from the single pulse.
    """
    state = torch.cat((reference.p[start, reference.root], reference.r[start, reference.root],
                       reference.q[start], reference.v[start, reference.root],
                       reference.w[start, reference.root], reference.dq[start]), -1)[None]
    aux, rep = aux_state(state), represent(state)
    hold = reference.q[start][None].clone()
    trace = []
    for tick in range(HORIZON_TICKS):
        command = hold + offsets[tick][None]
        aux, rep = learner.advance(aux, rep, command, context)
        trace.append(split_rep(rep)[5][0])
    return torch.stack(trace)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--checkpoint', required=True)
    parser.add_argument('--delays', nargs='+', type=float, default=[0, 2, 4, 6])
    parser.add_argument('--start', type=int, default=200)
    parser.add_argument('--output', default='/tmp/pulse_world_model.json')
    args = parser.parse_args()

    torch.set_num_threads(1)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    offsets = pulse_protocol(JOINTS)
    results = []
    for delay in args.delays:
        learner, dynamics, reference, context = build(args.checkpoint, device, delay)
        with torch.no_grad():
            base = run_pulse(learner, dynamics, reference, context, args.start,
                             torch.zeros_like(offsets))
            pulse = run_pulse(learner, dynamics, reference, context, args.start, offsets)
        delta = pulse - base
        metrics = response_metrics(delta)
        metrics.update({'delay_steps': delay, 'side': 'world_model'})
        results.append(metrics)
        print(f'world_model delay={delay:>4}  lag={metrics["lag_ticks"]:>2} ticks '
              f'({metrics["lag_ms"]:>5.1f} ms)  peak={metrics["peak_magnitude"]:.3e}',
              flush=True)
        print('   dq trace:', ' '.join(f'{v:+.2e}' for v in metrics['trace']), flush=True)

    dump(args.output, {'side': 'world_model', 'checkpoint': os.path.basename(args.checkpoint),
                       'start': args.start, 'control_dt_ms': CONTROL_DT * 1000,
                       'pulse_tick': PULSE_TICK, 'results': results})
    print(f'wrote {args.output}')


if __name__ == '__main__':
    main()
