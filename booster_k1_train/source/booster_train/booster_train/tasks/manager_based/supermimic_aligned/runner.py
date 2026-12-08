"""One vector step per iteration. The official replay ratio sets the update count."""
from collections import deque
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import shutil
import time
import torch
from torch.utils.tensorboard import SummaryWriter
from .learner import Learner
from .models import Actor, Critic, Dynamics
from .replay import Replay
from .cap import fit_softcap, grad_norm, save_softcap
from .start_draw import StartDrawTable, sample_start_draw
from .rho_table import RepeatabilityTable
from .representation import (
    actor_obs_dim, actor_observation, aux_state, full_state, goals_from_reference,
    normalize_context, represent, termination_probability,
)
from booster_train.tasks.manager_based.supermimic_legacy import sim_mdp
from booster_train.tasks.manager_based.supermimic_legacy.math_utils import angle, conjugate, rotate
from booster_train.tasks.manager_based.supermimic_legacy.rewards import REWARD_NAMES


class Ratio:
    def __init__(self, ratio):
        self.ratio = ratio
        self.previous = None

    def __call__(self, step):
        if self.previous is None:
            self.previous = step
            return 1
        repeats = int((step - self.previous) * self.ratio)
        self.previous += repeats / self.ratio
        return repeats


class AlignedRunner:
    def __init__(self, env, cfg, output):
        cfg.validate()
        self.env, self.cfg, self.output = env, cfg, Path(output)
        self.device = torch.device(env.device)
        robot = env.scene['robot']
        command = env.command_manager.get_term('motion')
        self.reference = command.motion
        self.kinematics = env.backend().kinematics
        joints = robot.num_joints
        action = env.action_manager.get_term('joint_pos')
        scale = action._scale[0] if action._scale.ndim == 2 else action._scale
        offset = action._offset[0] if torch.is_tensor(action._offset) and action._offset.ndim == 2 else action._offset
        context_dim = env._sm_context.shape[-1]
        goal_dim = cfg.goal_frames * (2 * joints + 6)
        world_goal_dim = goal_dim + cfg.goal_frames * 3
        rep_dim = 10 + 2 * joints
        obs_dim = actor_obs_dim(joints, cfg.actor_obs)
        default_q = getattr(env, '_sm_nominal_q', robot.data.default_joint_pos[0]).detach().float()
        self.default_q = default_q.to(self.device)
        self.dynamics = self._make_dynamics(joints, context_dim, scale, offset).to(self.device)
        self.actor = Actor(joints, goal_dim, cfg.latent_dim, cfg.actor_hidden, cfg.stochastic_policy,
                           cfg.log_std_min, cfg.log_std_max, cfg.log_std_init, obs_dim).to(self.device)
        self.critic = Critic(rep_dim + world_goal_dim + context_dim, cfg.critic_hidden).to(self.device)
        self.learner = Learner(self.dynamics, self.actor, self.critic, self.reference, self.kinematics,
                               robot.data.soft_joint_pos_limits[0], cfg, self.device, self.default_q).to(self.device)
        self.replay = Replay(env.num_envs, cfg.replay_steps, cfg.replay_device, self.replay_start_fields)
        # TensorBoard event files are appended with tiny writes every log step.
        # On a network filesystem (JuiceFS/NFS) each flush costs seconds, which
        # silently dominates the step time, so write locally and let the archiver
        # copy the run out to shared storage afterwards.
        tb_root = os.environ.get('SUPERMIMIC_TB_DIR') or str(self.output / 'tensorboard')
        os.makedirs(tb_root, exist_ok=True)
        self._tb_dir = tb_root
        self.writer = SummaryWriter(tb_root)
        self.metrics_file = open(self.output / 'metrics.jsonl', 'a', buffering=1)
        self.previous_action = torch.zeros(env.num_envs, joints, device=self.device)
        self.recent_return, self.recent_length, self.recent_normalized = (deque(maxlen=100) for _ in range(3))
        self.ratio = Ratio(cfg.updates_per_vector_step)
        self.steps = 0
        self.start_draw_table = None
        if cfg.start_draw:
            self.start_draw_table = StartDrawTable(
                quantiles=cfg.start_draw_quantiles, q_clip=cfg.start_draw_q_clip,
                ema_updates=cfg.start_draw_table_ema_updates, norm_clip=cfg.start_draw_norm_clip,
                device=self.device)
        self.rho_table = None
        if cfg.rho_table:
            self.rho_table = RepeatabilityTable(
                v_bins=cfg.rho_v_bins, v_max=cfg.rho_v_max,
                ema=cfg.rho_table_ema, device=self.device,
                use_value=not cfg.rho_no_value)
            self.learner.rho_table = self.rho_table
        if cfg.model_ranked_reset:
            sampler = env.command_manager.get_term('motion').return_sampler
            sampler.enable_model_ranked(
                hard_frac=cfg.model_rank_hard_frac,
                no_reset_tail=cfg.model_rank_no_reset_tail)
        env.action_manager.get_term('joint_pos').cfg.noise_std = 0.

    replay_start_fields = ()

    def _make_dynamics(self, joints, context_dim, scale, offset):
        return Dynamics(joints, context_dim, self.cfg.dynamics_hidden, scale, offset)

    def _start_transition(self):
        return ()

    def _finish_transition(self, start, action, boundary, context):
        return {}

    def _improve_replay(self, seeds, is_weight):
        return self.learner.improve(seeds['state'], seeds['context'], seeds['phase'], seeds['prev_action'],
                                    is_weight=is_weight)

    def _normalize_context(self, context):
        return normalize_context(context)

    def _goals(self, state, phase):
        return goals_from_reference(self.reference, phase, state[..., :3], state[..., 3:7],
                                    self.cfg.goal_frames, self.cfg.goal_stride)

    def _actor_history(self, state, previous):
        return actor_observation(
            represent(state), previous, self.default_q, self.cfg.actor_obs)[:, None]

    def _refresh_norms(self, state, action, actor_goal, previous):
        if getattr(self, '_calibrating', False):
            return
        modules = (self.dynamics, self.actor)
        for module in modules:
            module.train()
        self.dynamics.state_norm.update(represent(state))
        self.dynamics.action_norm.update(self.dynamics.proc(action))
        self.actor.obs_norm.update(self._actor_history(state, previous)[:, 0])
        self.actor.goal_norm.update(actor_goal)
        for module in modules:
            module.eval()

    def calibrate_softcap(self, states=512, noise='obs', sigma=0.0, output=None):
        """Offline L2-A calibration: two noisy rollouts per replay state.

        The policy is held fixed.  The fitted curve is scale-free: it uses
        ``G / median(G)``, so it follows the batch scale during training.
        """
        self._calibrating = True
        try:
            while self.replay.count < self.cfg.replay_steps:
                self.collect()
        finally:
            self._calibrating = False
        seeds = self.replay.sample_seeds(int(states), self.device)
        state, context = seeds['state'], seeds['context']
        phase, previous = seeds['phase'], seeds['prev_action']
        self.actor.eval()
        self.dynamics.eval()
        g1 = self.learner.rollout_grads(state, context, phase, previous, noise=noise, sigma=sigma)
        g2 = self.learner.rollout_grads(state, context, phase, previous, noise=noise, sigma=sigma)
        self.actor.train()
        self.dynamics.train()
        norm1, norm2 = grad_norm(g1), grad_norm(g2)
        dot = sum((a * b).sum(-1) for a, b in zip(g1, g2))
        den = 0.5 * (norm1.square() + norm2.square())
        norms = den.sqrt()
        curve = fit_softcap(norms, dot, den)
        path = Path(output) if output is not None else self.output / 'softcap.json'
        save_softcap(path, curve, noise=noise, sigma=float(sigma), states=int(states))
        print(f'[INFO] Softcap calibrated on {states} states -> {path}', flush=True)
        print(f"[INFO] x0={curve['x0']:.4f} alpha={curve['alpha']:.4f} "
              f"soft_mean_w={curve['soft_mean_w']:.4f} hard_mean_w={curve['hard_mean_w']:.4f}", flush=True)
        return curve

    @torch.no_grad()
    def evaluate(self, max_steps=20000):
        """Deterministic full-clip evaluation, one clip per environment.

        The environment must be built with ``evaluation=True``,
        ``motion.play=True`` and no truncation.  Each env starts at the first
        frame of its clip; the loop stops at the last frame or a fall.
        """
        self.actor.eval()
        self.dynamics.eval()
        env = self.env
        command = env.command_manager.get_term('motion')
        motion = command.motion
        n = env.num_envs
        returns = torch.zeros(n, device=self.device)
        steps = torch.zeros(n, device=self.device)
        falls = torch.zeros(n, dtype=torch.bool, device=self.device)
        finished = torch.zeros(n, dtype=torch.bool, device=self.device)
        zeros = torch.zeros_like(self.previous_action)
        for _ in range(int(max_steps)):
            state = sim_mdp.full_state(env)
            phase = command.time_steps.clone()
            last = motion.clip_last[motion.frame_clip[phase.clamp(0, motion.length - 1)]]
            clip_end = phase >= last
            history = self._actor_history(state, self.previous_action)
            _, goal = self._goals(state, phase)
            action = self.actor(history, goal)
            _, reward, done, timeout, extras = env.step(action)
            executed = extras['supermimic']['action']
            active = ~finished
            returns += reward * active
            steps += active.float()
            falls |= done & ~timeout & active
            boundary = done | timeout | clip_end
            self.previous_action = torch.where(boundary[:, None], zeros, executed)
            finished |= boundary
            if bool(finished.all()):
                break
        self.actor.train()
        self.dynamics.train()
        normalized = returns / (self.learner.max_step_reward * steps.clamp_min(1))
        values = normalized[finished]
        clips = []
        for index in range(n):
            clips.append({
                'clip': motion.clip_names[index] if index < len(motion.clip_names) else str(index),
                'normalized_return': float(normalized[index]),
                'steps': int(steps[index]),
                'fell': bool(falls[index]),
                'finished': bool(finished[index]),
            })
        return {
            'clips': int(n),
            'finished': int(finished.sum()),
            'censored': int((~finished).sum()),
            'falls': int(falls.sum()),
            'fall_rate': float(falls.float().mean()),
            'normalized_return': float(values.mean()) if len(values) else None,
            'worst10': float(values.quantile(0.1)) if len(values) else None,
            'worst1': float(values.quantile(0.01)) if len(values) else None,
            'per_clip': clips,
        }

    @torch.no_grad()
    def collect(self):
        env, cfg = self.env, self.cfg
        command = env.command_manager.get_term('motion')
        state = sim_mdp.full_state(env).clone()
        phase = command.time_steps.clone()
        context = self._normalize_context(env._sm_context).clone()
        _, actor_goal = self._goals(state, phase)
        history = self._actor_history(state, self.previous_action)
        if cfg.stochastic_policy:
            action, _ = self.actor.sample(history, actor_goal)
        else:
            action = self.actor(history, actor_goal)
            if cfg.action_noise_std > 0 and not env.cfg.evaluation:
                action = action + cfg.action_noise_std * torch.randn_like(action)
        start = self._start_transition()
        _, reward, done, timeout, extras = env.step(action)
        data = extras['supermimic']
        target, executed = data['next_state'], data['action']
        boundary = done | timeout
        self.replay.append(state=state, action=executed, prev_action=self.previous_action,
                           context=context, phase=phase, boundary=boundary,
                           **self._finish_transition(start, executed, boundary, context))
        returns, lengths = data['completed']
        if len(lengths):
            self.recent_return.extend(returns.detach().cpu().tolist())
            self.recent_length.extend(lengths.detach().cpu().tolist())
            normalized = returns / (self.learner.max_step_reward * lengths.clamp_min(1))
            self.recent_normalized.extend(normalized.detach().cpu().tolist())
        self._refresh_norms(state, executed, actor_goal, data['prev_action'])
        self.previous_action = torch.where(boundary[:, None], torch.zeros_like(executed), executed)
        self.steps += 1
        return self._step_metrics(state, target, executed, data['prev_action'], context, phase, reward, done,
                                  timeout, data['reward_terms'], *start)

    def _step_metrics(self, state, target, action, previous, context, phase, reward, done, timeout, logged_terms,
                      *queue):
        cfg = self.cfg
        aux, rep = aux_state(state), represent(state)
        next_aux, next_rep = self.learner.advance(aux, rep, action, context, *queue)
        predicted = full_state(next_aux, next_rep)
        n = (target.shape[-1] - 13) // 2
        joints, joint_vel = slice(7, 7 + n), slice(13 + n, 13 + 2 * n)
        frame = self.reference.at(phase)
        root = self.reference.root
        imagined = self.learner.reward(aux_state(target), represent(target), action, previous, phase)
        parity = max((imagined[name] - logged_terms[name]).abs().max().item() for name in (*REWARD_NAMES, 'total'))
        probability = termination_probability(
            target[:, :3], target[:, 3:7], frame['p'][:, root], frame['r'][:, root],
            cfg.anchor_pos_threshold, cfg.anchor_ori_threshold, cfg.termination_softness)
        numbers = {
            'Train/mean_step_reward': reward.mean().item(),
            'Train/fall_rate': done.float().mean().item(),
            'Train/timeout_rate': timeout.float().mean().item(),
            'Model/online_root_position_rmse_m': (predicted[:, :3] - target[:, :3]).square().sum(-1).mean().sqrt().item(),
            'Model/online_root_orientation_rmse_rad': angle(predicted[:, 3:7], target[:, 3:7]).square().mean().sqrt().item(),
            'Model/online_joint_position_rmse_rad': (predicted[:, joints] - target[:, joints]).square().mean().sqrt().item(),
            'Model/online_joint_velocity_rmse_rad_s': (predicted[:, joint_vel] - target[:, joint_vel]).square().mean().sqrt().item(),
            'Model/online_termination_brier': (probability - done.float()).square().mean().item(),
            'Model/online_termination_mean': probability.mean().item(),
            'Model/real_reward_parity_max': parity,
            'Model/isaac_reward_gap': (logged_terms['total'] - reward).abs().max().item(),
            'Tracking/root_position_rmse_m': (target[:, :3] - frame['p'][:, root]).square().sum(-1).mean().sqrt().item(),
            'Tracking/root_orientation_rmse_rad': angle(target[:, 3:7], frame['r'][:, root]).square().mean().sqrt().item(),
            'Tracking/joint_position_rmse_rad': (target[:, joints] - frame['q']).square().mean().sqrt().item(),
            'Tracking/joint_velocity_rmse_rad_s': (target[:, joint_vel] - frame['dq']).square().mean().sqrt().item(),
        }
        numbers.update({f'Reward/step_{name}': logged_terms[name].mean().item() for name in REWARD_NAMES})
        if self.cfg.stochastic_policy:
            _, log_std = self.actor.distribution(
                self._actor_history(state, previous), self._goals(state, phase)[1])
            numbers['Policy/real_action_std'] = log_std.exp().mean().item()
        return numbers

    def _reference_state(self, phase):
        """Build K1 gencoord state at motion-library frames (body ang vel)."""
        ref = self.reference
        frame = ref.at(phase)
        root = ref.root
        quat = frame['r'][:, root]
        ang_b = rotate(conjugate(quat), frame['w'][:, root])
        return torch.cat((frame['p'][:, root], quat, frame['q'], frame['v'][:, root], ang_b, frame['dq']), -1)

    @torch.no_grad()
    def rank_motion_bins(self):
        """Paper §IV-C: score every 1s bin by imagined return; update hard set."""
        cfg = self.cfg
        ref = self.reference
        sampler = self.env.command_manager.get_term('motion').return_sampler
        n_bins = ref.num_bins
        scores = torch.empty(n_bins, device=self.device)
        context_dim = self.env._sm_context.shape[-1]
        joints = self.previous_action.shape[-1]
        horizon = int(cfg.model_rank_horizon)
        chunk = int(cfg.model_rank_batch)
        self.actor.eval()
        self.dynamics.eval()
        self.critic.eval()
        for start in range(0, n_bins, chunk):
            ids = torch.arange(start, min(start + chunk, n_bins), device=self.device)
            phase = ref.bin_start[ids].clone()
            state = self._reference_state(phase)
            context = torch.zeros(ids.numel(), context_dim, device=self.device)
            previous = torch.zeros(ids.numel(), joints, device=self.device)
            aux, rep = aux_state(state), represent(state)
            ret = state.new_zeros(state.shape[0])
            survival = torch.ones_like(ret)
            for t in range(horizon):
                world_goal, actor_goal = goals_from_reference(
                    ref, phase, aux[..., :3], aux[..., 3:7], cfg.goal_frames, cfg.goal_stride)
                history = actor_observation(rep, previous, self.default_q, cfg.actor_obs)[:, None]
                action = self.actor(history, actor_goal)
                next_aux, next_rep, reward, done, _ = self.learner.imagined_step(
                    aux, rep, action, previous, context, phase)
                discount = cfg.gamma ** t * survival
                ret = ret + discount * reward
                survival = survival * (1 - done)
                phase = torch.minimum(phase + 1, ref.last_frame_of(phase))
                aux, rep, previous = next_aux, next_rep, action
            world_goal, _ = goals_from_reference(
                ref, phase, aux[..., :3], aux[..., 3:7], cfg.goal_frames, cfg.goal_stride)
            bootstrap = self.critic(self.learner._critic_features(rep, world_goal, context)).clamp(
                max=self.learner.value_max)
            scores[ids] = ret + (cfg.gamma ** horizon) * survival * bootstrap
        sampler.set_hard_from_imagined(scores)
        hard = int(sampler.hard_mask.sum()) if sampler.hard_mask is not None else 0
        print(f'[INFO] Model-ranked resets at step {self.steps}: '
              f'hard_bins={hard}/{n_bins} mean_score={float(scores.mean()):.4f}', flush=True)
        self.actor.train()
        self.dynamics.train()
        self.critic.train()
        return {'Reset/hard_bins': float(hard), 'Reset/mean_imagined': float(scores.mean()),
                'Reset/hard_frac_realized': hard / max(n_bins, 1)}

    def learn(self, report):
        cfg = self.cfg
        started = time.perf_counter()
        real_rows, update_rows, collect_times = [], [], []
        world_time_total = policy_time_total = 0.
        learn_cycles = 0
        last_log = time.perf_counter()
        if cfg.model_ranked_reset:
            update_rows.append(self.rank_motion_bins())
        while self.steps < cfg.iterations:
            begin = time.perf_counter()
            real_rows.append(self.collect())
            collect_times.append(time.perf_counter() - begin)
            world_time = policy_time = 0.
            learned = False
            for _ in range(self.ratio(self.steps - 1)):
                if self.replay.count < cfg.model_window:
                    break
                learned = True
                tick = time.perf_counter()
                for _batch in range(cfg.model_batches):
                    window = self.replay.sample_window(cfg.model_batch_size, cfg.model_window, self.device)
                    update_rows.append(self._numbers(self.learner.fit_world(*window)))
                world_time += time.perf_counter() - tick
                tick = time.perf_counter()
                for _batch in range(cfg.policy_batches):
                    repeats = int(getattr(cfg, 'rho_repeats', 1) or 1)
                    paired = getattr(cfg, 'rho_probe_weighted', False) and repeats > 1
                    if paired:
                        # Draw only the distinct starts; the repeats are real
                        # rollouts that share a weight, so ``policy_batch_size``
                        # rows still come out of the improve step.
                        n_start = cfg.policy_batch_size // repeats
                        seeds = self.replay.sample_seeds(n_start, self.device)
                        seeds = _pair_starts(seeds, repeats)
                        is_weight = None
                        quantile = None
                    elif cfg.start_draw and self.start_draw_table is not None:
                        seeds = sample_start_draw(
                            self.replay, self.learner, cfg.policy_batch_size, self.device,
                            self.start_draw_table, cfg.start_draw_candidates_mult)
                        is_weight = seeds['is_weight']
                        quantile = seeds['quantile']
                    else:
                        seeds = self.replay.sample_seeds(cfg.policy_batch_size, self.device)
                        is_weight = None
                        quantile = None
                    metrics = self._improve_replay(seeds, is_weight)
                    if (cfg.start_draw and self.start_draw_table is not None
                            and quantile is not None and '_raw_norms' in metrics):
                        raw = metrics.pop('_raw_norms')
                        median = raw.median().clamp_min(1e-12)
                        self.start_draw_table.update(quantile, raw, median)
                        metrics['Policy/start_draw_table_max'] = float(self.start_draw_table.rates().max())
                    elif '_raw_norms' in metrics:
                        metrics.pop('_raw_norms')
                    update_rows.append(self._numbers(metrics))
                policy_time += time.perf_counter() - tick
            world_time_total += world_time
            policy_time_total += policy_time
            learn_cycles += learned
            if (cfg.model_ranked_reset and self.steps > 0
                    and self.steps % cfg.model_rank_interval == 0):
                update_rows.append(self.rank_motion_bins())
            if self.steps % cfg.log_interval == 0 or self.steps == cfg.iterations:
                row = _mean_rows(real_rows)
                if update_rows:
                    row.update(_mean_rows(update_rows))
                row['iteration'] = self.steps
                row['updates'] = self.learner.updates
                row['elapsed_s'] = time.perf_counter() - started
                row['Train/learning_rate'] = self.learner.actor_opt.param_groups[0]['lr']
                row['Perf/collection_time'] = sum(collect_times) / len(collect_times)
                row['Perf/world_model_time'] = world_time_total / max(learn_cycles, 1)
                row['Perf/policy_critic_time'] = policy_time_total / max(learn_cycles, 1)
                row['Perf/seconds_per_vector_step'] = (time.perf_counter() - last_log) / len(real_rows)
                if self.recent_return:
                    row['Train/mean_reward'] = sum(self.recent_return) / len(self.recent_return)
                    row['Train/mean_episode_length'] = sum(self.recent_length) / len(self.recent_length)
                    row['Train/mean_episode_seconds'] = row['Train/mean_episode_length'] * cfg.dt
                    row['Train/episode_norm_return'] = sum(self.recent_normalized) / len(self.recent_normalized)
                self._log(row, report)
                real_rows, update_rows, collect_times = [], [], []
                world_time_total = policy_time_total = 0.
                learn_cycles = 0
                last_log = time.perf_counter()
            if self.steps % cfg.save_interval == 0:
                self.save(f'model_{self.steps}.pt')
        self.save('model_final.pt')

    def _numbers(self, values):
        return {key: value.item() if torch.is_tensor(value) else value for key, value in values.items()}

    def _log(self, row, report):
        for key, value in row.items():
            if isinstance(value, float):
                self.writer.add_scalar(key, value, self.steps)
        self.metrics_file.write(json.dumps(row) + '\n')
        report(row)
        norm = f"{row['Train/episode_norm_return']:.3f}" if 'Train/episode_norm_return' in row else 'pending'
        print(f"[INFO] step {self.steps}/{self.cfg.iterations} updates {row.get('updates', 0)} "
              f"norm_return {norm} reward {row['Train/mean_step_reward']:.4f}", flush=True)

    def sync_tensorboard(self):
        """Copy locally buffered event files into the shared run directory."""
        dest = self.output / 'tensorboard'
        if os.path.abspath(self._tb_dir) == os.path.abspath(str(dest)):
            return
        try:
            self.writer.flush()
        except Exception:
            pass
        dest.mkdir(parents=True, exist_ok=True)
        for src in Path(self._tb_dir).glob('events.out.tfevents.*'):
            try:
                shutil.copy2(src, dest / src.name)
            except Exception as exc:
                print(f'[WARN] tensorboard copy failed for {src}: {exc}', flush=True)

    def save(self, name):
        path = self.output / name
        payload = dict(steps=self.steps, dynamics=self.dynamics.state_dict(), actor=self.actor.state_dict(),
                       critic=self.critic.state_dict(), world_opt=self.learner.world_opt.state_dict(),
                       actor_opt=self.learner.actor_opt.state_dict(), critic_opt=self.learner.critic_opt.state_dict(),
                       updates=self.learner.updates, config=asdict(self.cfg))
        payload.update(self._checkpoint_metadata())
        if self.rho_table is not None:
            rho_state = self.rho_table.state_dict()
            payload['rho_table'] = rho_state
            # Lightweight sidecar for inspecting the 8x5 table without loading the full ckpt.
            # rho_state already has key `updates` (table write count); keep learner updates separate.
            side = self.output / f'rho_table_{self.steps}.pt'
            torch.save(dict(steps=self.steps, learner_updates=self.learner.updates, **rho_state), side)
        torch.save(payload, path)
        print(f'[INFO] Saved {path}', flush=True)

    def _checkpoint_metadata(self):
        return {}

    def _restore_world(self, data):
        self.dynamics.load_state_dict(data['dynamics'])
        self.learner.world_opt.load_state_dict(data['world_opt'])

    def load(self, path):
        """Resume weights, optimizers, and step counter from a checkpoint."""
        data = torch.load(path, map_location=self.device, weights_only=False)
        self._restore_world(data)
        self.actor.load_state_dict(data['actor'])
        self.critic.load_state_dict(data['critic'])
        self.learner.actor_opt.load_state_dict(data['actor_opt'])
        self.learner.critic_opt.load_state_dict(data['critic_opt'])
        self.steps = int(data['steps'])
        self.learner.updates = int(data.get('updates', 0))
        if self.rho_table is not None and data.get('rho_table') is not None:
            self.rho_table.load_state_dict(data['rho_table'])
        # Keep the official update-ratio phase continuous across the resume.
        self.ratio.previous = float(self.steps)
        print(f'[INFO] Resumed {path} at step {self.steps} updates {self.learner.updates}', flush=True)

    def close(self):
        self.metrics_file.close()
        self.writer.close()


def _pair_starts(seeds, repeats):
    """Repeat each start ``repeats`` times and interleave the rows.

    Row ``s * repeats + r`` is the ``r``-th rollout of start ``s`` after the
    inverse permutation, which is the layout ``cap.improve_with_cap`` reads
    when it groups rows per start.  Shuffling the *starts* before the repeat
    keeps neighbouring rows unrelated (same as an unpaired batch) while the
    two rollouts of a start still see their own distinct action noise.
    """
    n_start = seeds['state'].shape[0]
    order = torch.randperm(n_start, device=seeds['state'].device)
    idx = order.repeat_interleave(int(repeats))
    return {key: value.index_select(0, idx) for key, value in seeds.items()}


def _mean_rows(rows):
    keys = set().union(*rows)
    averaged = {}
    for key in keys:
        values = [row[key] for row in rows if key in row]
        if '_rmse_' in key:
            averaged[key] = math.sqrt(sum(value * value for value in values) / len(values))
        else:
            averaged[key] = sum(values) / len(values)
    return averaged
