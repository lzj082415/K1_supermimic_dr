"""Paired offline actor/critic fine-tuning with frozen validated world models."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path
import traceback
from types import SimpleNamespace

import torch

from collect import save, tensor
from core import SCHEMA, enqueue, historical_goal, WorldModel
from fit import load

TASK = 'Booster-K1-MultiMotion-SuperMimicDr-v0'
ARMS = {'A_vanilla': 'vanilla', 'B_queue': 'queue'}


def sha256(path):
    with path.open('rb') as stream:
        return file_digest(stream, 'sha256').hexdigest()


def write_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, indent=2, allow_nan=False) + '\n')
    temp.replace(path)


def create_env(args, cfg, meta, evaluation=False):
    import gymnasium as gym
    import booster_train.tasks  # noqa: F401
    from isaaclab_tasks.utils import load_cfg_from_registry
    from booster_train.tasks.manager_based.supermimic_dr.train import _apply_actuator_delay, _apply_push_and_dr

    env_cfg = load_cfg_from_registry(TASK, 'env_cfg_entry_point')
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed
    env_cfg.evaluation = False  # evaluation=True would zero actuator delays and DR.
    env_cfg.actions.joint_pos.noise_std = 0.0
    _apply_actuator_delay(env_cfg, SimpleNamespace(**cfg))
    _apply_push_and_dr(env_cfg, SimpleNamespace(**cfg))
    if evaluation:
        env_cfg.events.push_trunk = None  # Use identical prescribed pushes across policies.
    env_cfg.commands.motion.motion_files = None
    env_cfg.commands.motion.motion_dir = env_cfg.commands.motion.motion_file = meta['motion_dir']
    env_cfg.sim.device = args.device
    env_cfg.sim.log_dir = str(args.output / 'sim')
    env = gym.make(TASK, cfg=env_cfg).unwrapped
    if env.cfg.decimation != cfg['decimation'] or not math.isclose(env.step_dt, cfg['dt'], abs_tol=1e-9):
        env.close()
        raise ValueError('Runtime control timing differs from archive')
    if list(env.scene['robot'].joint_names) != meta['joint_names']:
        env.close()
        raise ValueError('Runtime joint order differs from the original PhysX collection')
    return env


class Observation:
    def __init__(self, env, cfg):
        from booster_train.tasks.manager_based.supermimic_aligned.representation import actor_observation, represent
        from booster_train.tasks.manager_based.supermimic_dr.noise import apply_encoder_bias, proprio_noise_half
        from booster_train.tasks.manager_based.supermimic_legacy.math_utils import (
            conjugate, multiply, rotate, rotation6, unit,
        )

        self.ref = env.command_manager.get_term('motion').motion
        self.represent = represent
        self.actor_observation, self.apply_encoder_bias = actor_observation, apply_encoder_bias
        self.conjugate, self.multiply, self.rotate, self.rotation6, self.unit = conjugate, multiply, rotate, rotation6, unit
        self.joints = env.scene['robot'].num_joints
        self.nominal_q = tensor(env._sm_nominal_q).clone()
        self.noise_half = proprio_noise_half(self.joints, device=env.device)
        self.offsets = torch.arange(cfg['goal_frames'], device=env.device) * cfg['goal_stride']

    def goals(self, phase, aux, last):
        ids = torch.minimum(phase[:, None] + self.offsets, last[:, None])
        inv = self.conjugate(self.unit(aux[:, 3:7]))[:, None]
        ori = self.rotation6(self.multiply(inv, self.unit(self.ref.r[ids, self.ref.root])))
        pos = self.rotate(inv, self.ref.p[ids, self.ref.root] - aux[:, None, :3])
        q, dq = self.ref.q[ids], self.ref.dq[ids]
        actor_goal = historical_goal(q, dq, ori)
        world_goal = torch.cat((torch.cat((q, dq), -1).flatten(1), pos.flatten(1), ori.flatten(1)), -1)
        return world_goal, actor_goal

    def sensors(self, rep, previous, context_rad, noise=None):
        obs = self.actor_observation(rep, previous, self.nominal_q, 'proprio')
        obs = self.apply_encoder_bias(obs, context_rad, self.joints)
        return (obs + noise if noise is not None else obs)[:, None]


class HorizonLearner:
    def __init__(self, env, model, actor, critic, obs, cfg, args):
        from booster_train.tasks.manager_based.supermimic_aligned.representation import full_state, termination_probability
        from booster_train.tasks.manager_based.supermimic_legacy.rewards import TrackingRewardCfg, tracking_reward_terms

        self.model, self.actor, self.critic, self.obs, self.cfg = model, actor, critic, obs, cfg
        self.kinematics = env.backend().kinematics
        self.full_state, self.termination, self.reward_terms = full_state, termination_probability, tracking_reward_terms
        self.reward_cfg = TrackingRewardCfg(dt=cfg['dt'])
        self.value_max = self.reward_cfg.max_step_reward / (1 - cfg['gamma'])
        action = env.action_manager.get_term('joint_pos')
        if action.cfg.clip is not None or action._joint_ids != slice(None):
            raise ValueError('Fine-tuning expects the original unclipped articulation-order commands')
        self.scale, self.offset = action._scale[0].clone(), action._offset[0].clone()
        # Training starts are copied from arbitrary collection environments.
        if not (torch.equal(action._scale, self.scale.expand_as(action._scale))
                and torch.equal(action._offset, self.offset.expand_as(action._offset))):
            raise ValueError('Archive action affine map must be shared across environments')
        self.limits = tensor(env.scene['robot'].data.soft_joint_pos_limits[0]).clone()
        fused = str(env.device).startswith('cuda')
        self.actor_opt = torch.optim.Adam(actor.parameters(), lr=args.actor_lr, betas=(0.9, cfg['actor_beta2']), fused=fused)
        self.critic_opt = torch.optim.Adam(critic.parameters(), lr=args.critic_lr, fused=fused)

    def train_step(self, seeds, noise, critic_order):
        cfg, obs, ref = self.cfg, self.obs, self.obs.ref
        state = seeds['state']
        aux, rep = state[:, :7], obs.represent(state)
        phase, previous = seeds['phase'], seeds['previous_raw']
        last = ref.last_frame_of(phase)
        context, raw_context, lag = (seeds[k] for k in ('context', 'raw_context', 'lag'))
        bias = raw_context[:, 1:1+obs.joints]
        history, count = seeds['history'], seeds['count']
        critic_inputs, predicted_rep, poses = [], [], []
        actions, previous_actions, phases = [], [], []
        gamma = cfg['gamma']
        self.critic.requires_grad_(False)
        for noise_frame in noise.unbind():
            world_goal, goal = obs.goals(phase, aux, last)
            critic_inputs.append(torch.cat((rep.detach(), world_goal.detach(), context), -1))
            action = self.actor(obs.sensors(rep, previous, raw_context, noise_frame), goal)
            target = action * self.scale + self.offset - bias
            aux, rep = self.model.advance(aux, rep, target, bias, context, lag, history, count)
            # Keep the actuator queue in the actor graph: the command may first
            # affect tracking reward one or two future control ticks later.
            if self.model.queue:
                history, count = enqueue(target, history, count)
            poses.append(aux)
            predicted_rep.append(rep)
            actions.append(action)
            previous_actions.append(previous)
            phases.append(phase)
            phase, previous = torch.minimum(phase + 1, last), action
        # FK/reward do not feed subsequent dynamics. Evaluating them in one
        # [time, batch] call preserves the objective and avoids per-tick launch overhead.
        pose_seq, rep_seq, phase_seq = map(torch.stack, (poses, predicted_rep, phases))
        p, r, v, w = self.kinematics(self.full_state(pose_seq, rep_seq))
        p_ref, r_ref, v_ref, w_ref = (getattr(ref, k)[phase_seq] for k in ('p', 'r', 'v', 'w'))
        rewards = self.reward_terms(
            robot_body_pos_w=p, robot_body_quat_w=r, robot_body_lin_vel_w=v, robot_body_ang_vel_w=w,
            ref_body_pos_w=p_ref, ref_body_quat_w=r_ref, ref_body_lin_vel_w=v_ref, ref_body_ang_vel_w=w_ref,
            anchor_index=ref.root, joint_pos=rep_seq[..., 10:10+obs.joints],
            action=torch.stack(actions), prev_action=torch.stack(previous_actions),
            soft_limits=self.limits, cfg=self.reward_cfg)['total']
        dones = self.termination(pose_seq[..., :3], pose_seq[..., 3:7],
                                 p_ref[..., ref.root, :], r_ref[..., ref.root, :],
                                 cfg['anchor_pos_threshold'], cfg['anchor_ori_threshold'], cfg['termination_softness'])
        alive = torch.cat((torch.ones_like(dones[:1]), 1 - dones)).cumprod(0)
        total = ((gamma ** torch.arange(len(rewards), device=state.device))[:, None] * alive[:-1] * rewards).sum(0)
        survival = alive[-1]
        world_goal, _ = obs.goals(phase, aux, last)
        boot = self.critic(torch.cat((rep, world_goal, context), -1)).clamp(max=self.value_max)
        objective = (total + gamma**len(rewards) * survival * boot).mean()
        self.actor_opt.zero_grad(set_to_none=True)
        (-objective).backward()
        grad = torch.nn.utils.clip_grad_norm_(self.actor.parameters(), cfg['grad_norm'], error_if_nonfinite=True)
        if cfg['actor_grad_value'] > 0:
            torch.nn.utils.clip_grad_value_(self.actor.parameters(), cfg['actor_grad_value'])
        self.actor_opt.step()

        features = torch.stack(critic_inputs).flatten(0, 1)
        with torch.no_grad():
            values = self.critic(features).reshape_as(rewards).clamp(max=self.value_max)
            targets = torch.empty_like(values)
            next_value, advantage = boot.detach(), torch.zeros_like(boot)
            for i in reversed(range(len(rewards))):
                discount = gamma * (1 - dones[i])
                advantage = rewards[i] + discount * (next_value + cfg['gae_lambda'] * advantage) - values[i]
                targets[i] = (advantage + values[i]).clamp(max=self.value_max)
                next_value = values[i]
        self.critic.requires_grad_(True)
        target = targets.flatten()
        losses = []
        for order in critic_order:
            for ix in order.tensor_split(cfg['critic_minibatches']):
                loss = (self.critic(features[ix]) - target[ix]).square().mean()
                self.critic_opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.critic.parameters(), cfg['grad_norm'], error_if_nonfinite=True)
                self.critic_opt.step()
                losses.append(loss.detach())
        return torch.stack((objective.detach(), total.detach().mean(), survival.detach().mean(),
                            grad.detach(), torch.stack(losses).mean()))


def build_actor(cfg, joints, state, device):
    from booster_train.tasks.manager_based.supermimic_aligned.models import Actor

    # Build deterministic or Gaussian Actor according to the checkpoint config;
    # Actor.forward() always returns the deterministic mean for deployment/eval.
    actor = Actor(
        joints,
        cfg['goal_frames'] * (2 * joints + 6),
        cfg['latent_dim'],
        cfg['actor_hidden'],
        stochastic=bool(cfg.get('stochastic_policy', False)),
        log_std_min=float(cfg.get('log_std_min', -5.0)),
        log_std_max=float(cfg.get('log_std_max', -1.0)),
        log_std_init=float(cfg.get('log_std_init', -2.302585092994046)),
    )
    actor.load_state_dict(state, strict=True)
    return actor.to(device).eval()  # Keep the archived normalizers fixed.


def setup(args):
    cfg_path = args.archive / 'agent.json'
    cfg = json.loads(cfg_path.read_text())
    if cfg['stochastic_policy'] or cfg['actor_obs'] != 'proprio' or cfg['history_length'] != 1:
        raise ValueError('Expected the archived deterministic proprio policy')
    meta, rows = load(args.data_dir / 'transitions.pt')
    checksum = sha256(args.archive / 'model_final.pt')
    if checksum != meta['checkpoint_sha256'] or cfg != meta['agent']:
        raise ValueError('Archive does not match the collected PhysX data')
    report = json.loads((args.world_dir / 'report.json').read_text())
    if (Path(report['data']).resolve() != args.data_dir or report['checkpoint_sha256'] != checksum
            or report['hidden'] != cfg['dynamics_hidden']):
        raise ValueError('Use the paired full-width world-model verification run and its data')
    models = torch.load(args.world_dir / 'world_models.pt', map_location='cpu', weights_only=True)
    if models['schema'] != SCHEMA or models['hidden'] != report['hidden'] or set(models['models']) != set(ARMS.values()):
        raise ValueError('Incompatible paired world-model weights')
    if report.get('initialization', {'mode': 'scratch'}) != models.get('initialization', {'mode': 'scratch'}):
        raise ValueError('World-model weights and report disagree on initialization')
    archive = torch.load(args.archive / 'model_final.pt', map_location='cpu', mmap=True, weights_only=True)
    if archive['steps'] != meta['checkpoint_step']:
        raise ValueError('Unexpected archive step')
    return cfg, meta, rows, models, report, archive


def train(args, bundle):
    from booster_train.tasks.manager_based.supermimic_aligned.models import Critic

    cfg, meta, rows, models, report, archive = bundle
    torch.manual_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    env = create_env(args, cfg, meta)
    try:
        env.reset(seed=args.seed)
        obs = Observation(env, cfg)
        n, device = obs.joints, torch.device(env.device)
        learners = {}
        for arm, name in ARMS.items():
            weights = models['models'][name]
            ctx_width = rows['context'].shape[-1]
            sizes = (n, ctx_width, models['hidden'], cfg['decimation'], cfg['dt'], name == 'queue')
            norm = [weights[k] for k in ('state_mean', 'state_std', 'target_mean', 'target_std')]
            world = WorldModel(*sizes, *norm)
            world.load_state_dict(weights, strict=True)
            world.to(device).eval().requires_grad_(False)
            actor = build_actor(cfg, n, archive['actor'], device)
            critic = Critic(10+2*n+cfg['goal_frames']*(2*n+9)+ctx_width, cfg['critic_hidden'])
            critic.load_state_dict(archive['critic'], strict=True)
            learners[arm] = HorizonLearner(env, world, actor, critic.to(device).eval(), obs, cfg, args)
        train_env = torch.ones(rows['phase'].shape[1], dtype=torch.bool)
        train_env[report['heldout_envs']] = False
        phases = rows['phase'].to(device)
        selectable = (obs.ref.last_frame_of(phases).cpu() - rows['phase'] >= args.horizon) & train_env[None, :]
        seeds = selectable.nonzero()
        if not len(seeds):
            raise RuntimeError('No training starts from the original training partition')
        rng = torch.Generator().manual_seed(args.seed)
        noise_rng = torch.Generator(device=device).manual_seed(args.seed + 271)
        options = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
        meta = {**meta, 'world_models_sha256': sha256(args.world_dir / 'world_models.pt'),
                'world_report': str(args.world_dir / 'report.json'), 'train_starts': len(seeds),
                'world_initialization': report.get('initialization', {'mode': 'scratch'}),
                'heldout_envs': report['heldout_envs'], 'options': options}
        write_json(args.output / 'run.json', meta)
        print(f'Paired fit starts: {len(seeds)}, horizon: {args.horizon}, archive step: {archive["steps"]}', flush=True)
        batch, horizon = args.batch_size, args.horizon
        metric_names = ('imagined_return_with_bootstrap', 'imagined_reward', 'survival', 'actor_grad', 'critic_loss')
        with (args.output / 'metrics.jsonl').open('a', buffering=1) as log:
            for step in range(1, args.updates + 1):
                t, e = seeds[torch.randint(len(seeds), (batch,), generator=rng)].unbind(-1)
                init = {key: rows[key][t, e].to(device) for key in
                        ('state', 'phase', 'previous_raw', 'context', 'raw_context', 'lag', 'history', 'count')}
                noise = (2 * torch.rand(horizon, batch, obs.noise_half.numel(), device=device, generator=noise_rng) - 1
                         ) * obs.noise_half if cfg['observation_noise'] else torch.zeros(
                             horizon, batch, obs.noise_half.numel(), device=device)
                order = [torch.randperm(horizon * batch, generator=rng).to(device)
                         for _ in range(cfg['critic_epochs'])]
                scores = torch.stack([system.train_step(init, noise, order) for system in learners.values()])
                if step == 1 or step % 10 == 0 or step == args.updates:
                    metrics = {arm: dict(zip(metric_names, values)) for arm, values in zip(learners, scores.tolist())}
                    log.write(json.dumps({'step': step, **metrics}, allow_nan=False) + '\n')
                    print(f'Update {step}/{args.updates}: {metrics}', flush=True)
                if step % args.save_every == 0 or step == args.updates:
                    phase = init['phase']
                    with torch.no_grad():
                        _, goal = obs.goals(phase, init['state'][:, :7], obs.ref.last_frame_of(phase))
                        frame = obs.sensors(obs.represent(init['state']), init['previous_raw'], init['raw_context'])
                        base = build_actor(cfg, n, archive['actor'], device)(frame, goal)
                        delta = {arm: (system.actor(frame, goal) - base).square().mean().sqrt().item()
                                 for arm, system in learners.items()}
                    actors = {arm: system.actor.state_dict() for arm, system in learners.items()}
                    critics = {arm: system.critic.state_dict() for arm, system in learners.items()}
                    save(args.output / f'pair_{step:05d}.pt', dict(meta=meta, update=step, actors=actors, critics=critics,
                                                                 action_delta_rmse=delta))
                    print(f'Saved paired update {step}: raw actor output RMSE vs archive {delta}', flush=True)
        write_json(args.output / 'status.json', dict(state='complete', updates=args.updates))
    finally:
        env.close()


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ('archive', 'data-dir', 'world-dir', 'output'):
        parser.add_argument('--' + arg, type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num-envs', type=int, default=8, help='PhysX setup only; no online training collection')
    parser.add_argument('--updates', type=int, default=250)
    parser.add_argument('--batch-size', type=int, default=128)
    parser.add_argument('--horizon', type=int, default=32)
    parser.add_argument('--save-every', type=int, default=50)
    parser.add_argument('--actor-lr', type=float, default=2e-5)
    parser.add_argument('--critic-lr', type=float, default=1e-4)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    for key in ('archive', 'data_dir', 'world_dir', 'output'):
        setattr(args, key, getattr(args, key).resolve())
    for source in (args.archive, args.data_dir, args.world_dir):
        if args.output == source or source in args.output.parents:
            parser.error('Output must not be in the archive, input data or world model directory')
    if (min(args.num_envs, args.updates, args.batch_size, args.horizon, args.save_every) < 1
            or not math.isfinite(args.actor_lr) or not math.isfinite(args.critic_lr)
            or min(args.actor_lr, args.critic_lr) <= 0):
        parser.error('Invalid fine-tuning parameters')
    bundle = setup(args)
    cfg = bundle[0]
    if args.horizon <= math.ceil(cfg['actuator_delay_steps'][1] / cfg['decimation']):
        parser.error('The horizon must extend past the longest queue delay')
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output / 'status.json', dict(state='starting'))
    app = AppLauncher(args).app
    exit_code = 0
    try:
        train(args, bundle)
    except KeyboardInterrupt:
        exit_code = 130
        write_json(args.output / 'status.json', dict(state='interrupted'))
    except Exception as exc:
        exit_code = 1
        traceback.print_exc()
        write_json(args.output / 'status.json', dict(state='failed', error=repr(exc)))
    finally:
        app.close(exit_code=exit_code)
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == '__main__':
    main()
