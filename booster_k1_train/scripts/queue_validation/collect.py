"""Collect frozen-actor PhysX transitions and matched pulse branches."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path

from core import SCHEMA, enqueue, historical_goal, schedule
import torch


def save(path, data):
    tmp = path.with_suffix('.tmp')
    torch.save(data, tmp)
    tmp.replace(path)


def tensor(value):
    return value.torch if hasattr(value, 'torch') else value


class PhysicalTargets:
    """Observe the actual position targets returned by each actuator delay buffer."""

    def __init__(self, robot, n, device):
        joint_ids = torch.arange(n, device=device)
        self.groups = []
        for actuator in robot.actuators.values():
            buf = actuator.positions_delay_buffer
            ids = joint_ids[tensor(actuator.joint_indices)]
            trace = []
            self.groups.append((ids, trace, buf))
            buf.compute = self.observe(buf.compute, trace)
        all_ids = torch.cat([ids for ids, _, _ in self.groups]).sort().values
        if not torch.equal(all_ids, joint_ids):
            raise RuntimeError('Delayed actuator groups must cover every joint exactly once')

    @staticmethod
    def observe(compute, trace):
        def capture(data, *args, **kwargs):
            result = compute(data, *args, **kwargs)
            trace.append(result.clone())
            return result
        return capture

    def clear(self):
        for _, trace, _ in self.groups:
            trace.clear()

    def active(self, target, substeps):
        result = target.new_zeros(target.shape[0], substeps, target.shape[-1])
        for ids, trace, _ in self.groups:
            if len(trace) != substeps:
                raise RuntimeError(f'Expected {substeps} delay writes per control tick, got {len(trace)}')
            result[:, :, ids] = torch.stack(trace, dim=1)
        return result


class Rollouts:
    def __init__(self, env, actor, cfg, api):
        self.env, self.actor, self.cfg, self.api = env, actor, cfg, api
        self.robot = env.scene['robot']
        self.n = self.robot.num_joints
        self.command = env.command_manager.get_term('motion')
        self.reference = self.command.motion
        self.action = env.action_manager.get_term('joint_pos')
        if self.action.action_dim != self.n or self.action._joint_ids != slice(None) or self.action.cfg.clip is not None:
            raise ValueError('This archive requires unclipped actions in articulation joint order')
        self.substeps = env.cfg.decimation
        self.depth = math.ceil(cfg['actuator_delay_steps'][1] / self.substeps)
        self.half = api['proprio_noise_half'](self.n, device=env.device)
        self.monitor = PhysicalTargets(self.robot, self.n, env.device)
        # Capture before manager autoreset; do not infer PD targets from the
        # misleadingly named extras['supermimic']['action'] (a raw command).
        self.action.process_actions = self.capture_target(self.action.process_actions)
        self.max_schedule_error = torch.zeros((), device=env.device)
        self.lags_match = torch.ones((), dtype=torch.bool, device=env.device)

    def capture_target(self, process):
        def capture(actions):
            process(actions)
            self.target = self.action.processed_actions.clone()
        return capture

    def empty_history(self):
        env, n = self.env, self.n
        self.history = torch.zeros(env.num_envs, self.depth, n, device=env.device)
        self.previous = self.history[:, 0].clone()
        self.count = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self.episode = self.count.clone()

    def policy(self, state, phase, previous, context, noisy):
        api, ref = self.api, self.reference
        last = ref.last_frame_of(phase)
        offsets = torch.arange(self.cfg['goal_frames'], device=state.device) * self.cfg['goal_stride']
        ids = torch.minimum(phase[:, None] + offsets, last[:, None])
        inverse = api['conjugate'](api['unit'](state[:, 3:7]))[:, None]
        ori = api['rotation6'](api['multiply'](inverse, api['unit'](ref.r[ids, ref.root])))
        goal = historical_goal(ref.q[ids], ref.dq[ids], ori)
        obs = api['actor_observation'](api['represent'](state), previous, self.env._sm_nominal_q, 'proprio')
        obs = api['apply_encoder_bias'](obs, context, self.n)
        if noisy and self.cfg['observation_noise']:
            obs = api['add_proprio_noise'](obs, self.half)
        mean = self.actor(obs[:, None], goal)
        sigma = self.cfg['action_noise_std'] if noisy else 0
        return mean, mean + sigma * torch.randn_like(mean) if sigma else mean

    def audit(self, target, history, count, lag, actual):
        expected = schedule(target, history, count, lag, self.substeps)
        self.max_schedule_error = torch.maximum(self.max_schedule_error, (expected - actual).abs().amax())

    def tick(self, check=True):
        env = self.env
        state = self.api['full_state'](env)
        phase = self.command.time_steps.clone()
        raw_context = env._sm_context.clone()
        lag = raw_context[:, -1].long()
        for _, _, buf in self.monitor.groups:
            self.lags_match &= (buf.time_lags == lag).all()
        mean, sent = self.policy(state, phase, self.previous, raw_context, noisy=True)
        if hasattr(env, '_sm_pushed'):
            env._sm_pushed.zero_()
        self.monitor.clear()
        _, _, terminated, timeout, extras = env.step(sent)
        data = extras['supermimic']
        raw, target = data['action'], self.target
        active = self.monitor.active(target, self.substeps)
        boundary = terminated | timeout
        pushed = getattr(env, '_sm_pushed', torch.zeros_like(boundary))
        if check:
            self.audit(target, self.history, self.count, lag, active)
        row = dict(state=state, next_state=data['next_state'], raw_target=raw, mean_action=mean,
                   previous_raw=self.previous, target=target, history=self.history, count=self.count,
                   raw_context=raw_context, context=self.api['normalize_context'](raw_context),
                   lag=lag, phase=phase, episode=self.episode, boundary=boundary,
                   pushed=pushed, active=active)
        self.history, self.count = enqueue(target, self.history, self.count, boundary)
        self.previous = raw.masked_fill(boundary[:, None], 0)
        self.episode = self.episode + boundary.long()
        return row

    def collect(self, steps):
        self.empty_history()
        # Explicit env.reset may write to the actuator once or more before the
        # first control action, unlike the in-step autoreset. Skip these ticks.
        for _ in range(self.depth):
            self.tick(check=False)
        rows = {}
        for step in range(steps):
            for key, value in self.tick().items():
                if key not in rows:
                    rows[key] = torch.empty((steps, *value.shape), dtype=value.dtype, device='cpu')
                rows[key][step].copy_(value)
            if (step + 1) % 256 == 0:
                print(f'Collected {step + 1}/{steps} control ticks', flush=True)
        return rows

    def snapshot(self):
        d = self.robot.data
        pose = tensor(d.root_link_pose_w).clone()
        vel = tensor(d.root_vel_w).clone()
        q, dq = tensor(d.joint_pos).clone(), tensor(d.joint_vel).clone()
        rings = []
        for actuator in self.robot.actuators.values():
            for name in ('positions', 'velocities', 'efforts'):
                buf = getattr(actuator, name + '_delay_buffer')
                ring = getattr(buf, '_circular_buffer', buf)
                fields = dict(_buffer=ring._buffer.clone(), _num_pushes=ring._num_pushes.clone())
                if hasattr(ring, '_write_index'):
                    fields['_write_index'] = ring._write_index.clone()
                else:
                    fields['_pointer'] = ring._pointer
                rings.append((buf, buf.time_lags.clone(), ring, fields))
        return pose, vel, q, dq, rings

    def restore(self, snapshot):
        pose, vel, q, dq, rings = snapshot
        self.robot.write_root_pose_to_sim_index(root_pose=pose)
        self.robot.write_root_velocity_to_sim_index(root_velocity=vel)
        self.robot.write_joint_position_to_sim_index(position=q)
        self.robot.write_joint_velocity_to_sim_index(velocity=dq)
        self.env.sim.forward()
        # No scene.write_data_to_sim here: it would secretly advance the delay.
        for buf, lags, ring, fields in rings:
            buf.time_lags.copy_(lags)
            for name, saved in fields.items():
                if torch.is_tensor(saved):
                    getattr(ring, name).copy_(saved)
                else:
                    setattr(ring, name, saved)

    def probe_tick(self, target, history, count, lag):
        self.monitor.clear()
        self.robot.set_joint_position_target_index(target=target)
        for _ in range(self.substeps):
            self.env.scene.write_data_to_sim()
            self.env.sim.step(render=False)
            self.env.scene.update(self.env.physics_dt)
        actual = self.monitor.active(target, self.substeps)
        self.audit(target, history, count, lag, actual)
        return self.api['full_state'](self.env)

    def pulse_round(self, horizon, epsilon):
        state = self.api['full_state'](self.env)
        raw_context = self.env._sm_context.clone()
        lag = raw_context[:, -1].long()
        phase = self.command.time_steps.clone()
        last = self.reference.last_frame_of(phase)
        mature = self.count == self.depth
        # Restore and run all envs vectorized; score only mature starts.
        if not mature.any():
            return None
        snapshot = self.snapshot()
        # For short episodes, reconstruct the ordinary fallback using count.
        # All probe rounds have already warmed past the explicit-reset prefill.
        joint = torch.randint(self.n, (self.env.num_envs,), device=state.device)
        delta = torch.zeros_like(self.previous)
        delta.scatter_(1, joint[:, None], epsilon)
        targets = []
        cur, previous, history, count = state, self.previous, self.history, self.count
        for step in range(horizon):
            nominal, _ = self.policy(cur, torch.minimum(phase + step, last), previous, raw_context, noisy=False)
            target = nominal * self.action._scale + self.action._offset - raw_context[:, 1:1+self.n]
            targets.append(target)
            cur = self.probe_tick(target, history, count, lag)
            history, count = enqueue(target, history, count)
            previous = nominal

        def branch(sign):
            self.restore(snapshot)
            start = self.api['full_state'](self.env)
            restore_error = (start - state).abs().amax(dim=-1)
            history, count = self.history, self.count
            trace = []
            for k, target in enumerate(targets):
                command = target + sign * delta if k == 0 else target
                trace.append(self.probe_tick(command, history, count, lag))
                history, count = enqueue(command, history, count)
            return torch.stack(trace, dim=1), restore_error

        branches, checks = zip(*(branch(sign) for sign in (0, 0, 1, -1)))
        return {key: value[mature].cpu() for key, value in dict(
            state=state, raw_context=raw_context, context=self.api['normalize_context'](raw_context),
            lag=lag, history=self.history, count=self.count, phase=phase, joint=joint,
            targets=torch.stack(targets, 1), delta=delta, base_a=branches[0], base_b=branches[1],
            plus=branches[2], minus=branches[3], restore_error=torch.stack(checks, 1).amax(1),
        ).items()}

    def validate_audit(self):
        error = self.max_schedule_error.item()
        if not self.lags_match.item() or not math.isfinite(error) or error > 1e-6:
            raise RuntimeError(f'Explicit queue did not match Isaac actuator targets (max error {error:.6g})')
        return error


@torch.no_grad()
def run(args, cfg, metadata):
    import gymnasium as gym
    import booster_train.tasks  # noqa: F401
    from isaaclab_tasks.utils import load_cfg_from_registry
    from booster_train.tasks.manager_based.supermimic_aligned.models import Actor
    from booster_train.tasks.manager_based.supermimic_aligned.representation import actor_observation, represent
    from booster_train.tasks.manager_based.supermimic_dr.context import normalize_context
    from booster_train.tasks.manager_based.supermimic_dr.noise import (
        add_proprio_noise, apply_encoder_bias, proprio_noise_half,
    )
    from booster_train.tasks.manager_based.supermimic_dr.train import _apply_actuator_delay, _apply_push_and_dr
    from booster_train.tasks.manager_based.supermimic_legacy.math_utils import conjugate, multiply, rotation6, unit
    from booster_train.tasks.manager_based.supermimic_legacy.sim_mdp import full_state
    from types import SimpleNamespace

    api = {fn.__name__: fn for fn in (
        full_state, represent, actor_observation, conjugate, multiply, rotation6, unit,
        normalize_context, add_proprio_noise, apply_encoder_bias, proprio_noise_half)}
    torch.manual_seed(args.seed)
    task = 'Booster-K1-MultiMotion-SuperMimicDr-v0'
    env_cfg = load_cfg_from_registry(task, 'env_cfg_entry_point')
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.evaluation = False
    env_cfg.actions.joint_pos.noise_std = 0.0
    archived = SimpleNamespace(**cfg)
    _apply_actuator_delay(env_cfg, archived)
    _apply_push_and_dr(env_cfg, archived)
    env_cfg.commands.motion.motion_files = None
    env_cfg.commands.motion.motion_dir = env_cfg.commands.motion.motion_file = str(args.motion_dir)
    env_cfg.sim.device = args.device
    env_cfg.sim.log_dir = str(args.output / 'sim')
    env = gym.make(task, cfg=env_cfg).unwrapped
    try:
        if env.cfg.decimation != cfg['decimation'] or not math.isclose(env.step_dt, cfg['dt'], abs_tol=1e-9):
            raise ValueError('Runtime control timing differs from archive')
        env.reset(seed=args.seed)
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.scene.update(env.step_dt)
        n = env.scene['robot'].num_joints
        actor = Actor(n, cfg['goal_frames'] * (2*n + 6), cfg['latent_dim'], cfg['actor_hidden'],
                      stochastic=False).to(env.device)
        ckpt = torch.load(args.archive / 'model_final.pt', map_location='cpu', mmap=True, weights_only=True)
        for key in ('actor_hidden', 'actor_obs', 'goal_frames', 'goal_stride', 'latent_dim', 'stochastic_policy'):
            expected, saved = cfg[key], ckpt['config'][key]
            if isinstance(expected, list):
                saved = list(saved)
            if expected != saved:
                raise ValueError(f'Checkpoint and agent.json disagree on {key}')
        actor.load_state_dict(ckpt['actor'], strict=True)
        metadata['checkpoint_step'] = ckpt['steps']
        del ckpt
        actor.eval().requires_grad_(False)
        rollouts = Rollouts(env, actor, cfg, api)
        rows = rollouts.collect(args.steps)
        metadata['joint_names'] = list(env.scene['robot'].joint_names)
        metadata['collection_queue_max_abs_error_rad'] = rollouts.validate_audit()
        save(args.output / 'transitions.pt', dict(meta=metadata, rows=rows))
        del rows

        probes = []
        probe_seed = (args.seed + 1_000_003) % (2**32)
        for number in range(args.probe_rounds):
            env.reset(seed=probe_seed if number == 0 else None)
            env.sim.forward()
            env.scene.update(env.step_dt)
            rollouts.empty_history()
            for i in range(args.warmup + number % 5):
                rollouts.tick(check=i >= rollouts.depth)
            row = rollouts.pulse_round(args.pulse_horizon, args.epsilon)
            if row:
                row['round'] = torch.full_like(row['lag'], number)
                probes.append(row)
        if not probes:
            raise RuntimeError('No mature PhysX pulse starts; increase --warmup or --num-envs')
        metadata = {**metadata, 'probe_seed': probe_seed, 'epsilon_rad': args.epsilon,
                    'probe_queue_max_abs_error_rad': rollouts.validate_audit()}
        save(args.output / 'pulses.pt', dict(meta=metadata, rows={
            key: torch.cat([row[key] for row in probes]) for key in probes[0]
        }))
    finally:
        env.close()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--archive', type=Path, required=True)
    parser.add_argument('--motion-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num-envs', type=int, default=256)
    parser.add_argument('--steps', type=int, default=1024)
    parser.add_argument('--probe-rounds', type=int, default=4)
    parser.add_argument('--warmup', type=int, default=10)
    parser.add_argument('--pulse-horizon', type=int, default=6)
    parser.add_argument('--epsilon', type=float, default=0.03, help='One-tick single-joint PD-target pulse, in radians')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if str(args.device).startswith('cuda') and not torch.cuda.is_available():
        parser.error('CUDA is unavailable; run collection on the PhysX GPU machine')
    args.archive, args.motion_dir, args.output = [p.resolve() for p in (args.archive, args.motion_dir, args.output)]
    cfg = json.loads((args.archive / 'agent.json').read_text())
    if cfg['stochastic_policy'] or cfg['actor_obs'] != 'proprio' or cfg['history_length'] != 1:
        parser.error('This validator expects the deterministic one-frame proprio archive')
    depth = math.ceil(cfg['actuator_delay_steps'][1] / cfg['decimation'])
    if (depth < 1 or args.num_envs < 2 or args.steps < 2 or args.probe_rounds < 1
            or args.warmup < depth or args.pulse_horizon <= depth or not 0 < args.epsilon <= 0.1
            or not 0 <= args.seed < 2**32):
        parser.error('Invalid collection or pulse parameters')
    if not args.motion_dir.is_dir() or not next(args.motion_dir.rglob('*.npz'), None):
        parser.error('The motion directory must contain NPZ files')
    if args.output == args.archive or args.archive in args.output.parents:
        parser.error('Use a new output directory outside the frozen archive')
    with (args.archive / 'model_final.pt').open('rb') as ckpt:
        checksum = file_digest(ckpt, 'sha256').hexdigest()
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = dict(schema=SCHEMA, archive=str(args.archive), checkpoint_sha256=checksum,
                    motion_dir=str(args.motion_dir), agent=cfg, seed=args.seed)
    app = AppLauncher(args).app
    try:
        run(args, cfg, metadata)
    finally:
        app.close()


if __name__ == '__main__':
    main()
