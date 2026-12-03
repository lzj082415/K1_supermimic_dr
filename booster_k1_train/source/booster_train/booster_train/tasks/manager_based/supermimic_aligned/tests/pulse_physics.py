"""Physics side of the single-tick delay pulse test.

Runs the Isaac Lab K1 env, applies EXACTLY the perturbation defined in
``pulse_common.pulse_protocol``, and records the joint-velocity response.  This
is the ground truth the world model is compared against.

Why this cannot run on the analysis machine: it needs a working Isaac Sim GPU
context.  Run it on the training box and copy back the JSON; ``pulse_compare``
merges the two files.

Protocol, kept deliberately minimal so nothing confounds the latency:

  1. Reset one env, pin its actuator lag to ``--delay`` physics substeps by
     writing the delay buffers directly.  The DR reset randomises the lag and
     the evaluation branch zeroes it, so neither path is used here.
  2. Hold every joint at its current target.
  3. Step ``HORIZON_TICKS`` control ticks.  On ``PULSE_TICK`` add ``EPSILON``
     rad to the target.  Record dq every control tick.
  4. Repeat with no pulse.  The difference is the response.

Because the command is a pure hold, the policy is bypassed: the pulse goes
straight into the actuator, so the measured lag is the actuator's and nothing
else's.  That is what makes the two sides comparable.
"""
import argparse

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser()
parser.add_argument('--task', default=None, help='gym id of the K1 tracking env')
parser.add_argument('--delays', nargs='+', type=int, default=[0, 1, 2, 3, 4, 5, 6])
parser.add_argument('--start', type=int, default=0)
parser.add_argument('--output', default='/tmp/pulse_physics.json')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
app = AppLauncher(args).app

import gymnasium as gym                                                    # noqa: E402
import torch                                                                # noqa: E402
from booster_train.tasks.manager_based.supermimic_aligned.tests.pulse_common import (  # noqa: E402
    HORIZON_TICKS, JOINTS, PULSE_TICK, dump, pulse_protocol, response_metrics,
)


def pin_delay(env, lags):
    """Force every delayed actuator group to ``lags`` physics substeps."""
    robot = env.scene['robot']
    for actuator in robot.actuators.values():
        for attr in ('positions_delay_buffer', 'velocities_delay_buffer', 'efforts_delay_buffer'):
            buffer = getattr(actuator, attr, None)
            if buffer is not None:
                buffer.set_time_lag(lags)
                buffer.reset()


@torch.no_grad()
def run_pulse(env, offsets):
    """Hold the command and apply ``offsets``; return the per-tick dq trace."""
    robot = env.scene['robot']
    device = robot.device
    decimation = env.cfg.decimation
    physics_dt = env.physics_dt
    trace = []
    for tick in range(HORIZON_TICKS):
        collected = []
        for _ in range(decimation):
            hold = robot.data.joint_pos[0].clone()
            target = hold + offsets[tick].to(device)
            robot.set_joint_position_target(target[None])
            env.scene.write_data_to_sim()
            env.sim.step(render=False)
            env.scene.update(physics_dt)
            collected.append(robot.data.joint_vel[0].clone())
        # Average over substeps so a control-tick response is comparable with
        # the world model, which predicts one dq per control tick.
        trace.append(torch.stack(collected).mean(0))
    return torch.stack(trace)


def main():
    env = gym.make(args.task, num_envs=1).unwrapped
    offsets = pulse_protocol(JOINTS)
    results = []
    for delay in args.delays:
        env.reset()
        lags = torch.tensor([delay], dtype=torch.int, device=env.device)
        pin_delay(env, lags)   # after reset, so the reset's own draw is overridden
        base = run_pulse(env, torch.zeros_like(offsets))
        pulse = run_pulse(env, offsets)
        delta = pulse - base
        metrics = response_metrics(delta.cpu())
        metrics.update({'delay_steps': delay, 'side': 'physics'})
        results.append(metrics)
        print(f'physics delay={delay:>2}  lag={metrics["lag_ticks"]:>2} ticks '
              f'({metrics["lag_ms"]:>5.1f} ms)  peak={metrics["peak_magnitude"]:.3e}',
              flush=True)
        print('   dq trace:', ' '.join(f'{v:+.2e}' for v in metrics['trace']), flush=True)
    dump(args.output, {'side': 'physics', 'task': args.task,
                       'pulse_tick': PULSE_TICK, 'results': results})
    print(f'wrote {args.output}')
    env.close()
    app.close()


if __name__ == '__main__':
    main()
