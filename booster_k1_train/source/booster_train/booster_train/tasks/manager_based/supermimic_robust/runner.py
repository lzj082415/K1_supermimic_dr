"""One vector step per iteration. Actor inputs differ from the official runner."""
from collections import deque
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
import torch
from torch.utils.tensorboard import SummaryWriter
from booster_train.tasks.manager_based.supermimic_aligned.representation import (
    aux_state, full_state, normalize_context, represent, termination_probability,
)
from booster_train.tasks.manager_based.supermimic_aligned.runner import Ratio, _mean_rows
from booster_train.tasks.manager_based.supermimic_legacy import sim_mdp
from booster_train.tasks.manager_based.supermimic_legacy.math_utils import angle
from booster_train.tasks.manager_based.supermimic_legacy.rewards import REWARD_NAMES
from .learner import RobustLearner, scaled_state_error
from .models import Critic, Dynamics, SensorActor
from .replay import SensorReplay
from .sensors import add_sensor_noise, encoder_bias, noise_half_widths, reference_actor_goal, sensor_observation
from .tracking import command_origin, place_points, place_quats


class RobustRunner:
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
        nominal = getattr(env, '_sm_nominal_q', robot.data.default_joint_pos[0]).detach().float()
        self.default_q = nominal.to(self.device)
        self.noise_half = noise_half_widths(joints, self.device, self.default_q.dtype)
        self.dynamics = Dynamics(joints, context_dim, cfg.dynamics_hidden, scale, offset).to(self.device)
        self.actor = SensorActor(joints, goal_dim, cfg.latent_dim, cfg.actor_hidden, cfg.history_length,
                                  cfg.log_std_min, cfg.log_std_max, cfg.log_std_init).to(self.device)
        self.critic = Critic(rep_dim + world_goal_dim + context_dim, cfg.critic_hidden).to(self.device)
        self.learner = RobustLearner(self.dynamics, self.actor, self.critic, self.reference, self.kinematics,
                                      robot.data.soft_joint_pos_limits[0], cfg, self.device, self.default_q).to(self.device)
        self.replay = SensorReplay(env.num_envs, cfg.replay_steps, cfg.replay_device)
        self.writer = SummaryWriter(str(self.output / 'tensorboard'))
        self.metrics_file = open(self.output / 'metrics.jsonl', 'a', buffering=1)
        self.previous_action = torch.zeros(env.num_envs, joints, device=self.device)
        self.recent_return, self.recent_length, self.recent_normalized = (deque(maxlen=100) for _ in range(3))
        self.ratio = Ratio(cfg.updates_per_vector_step)
        self.steps = 0
        env.action_manager.get_term('joint_pos').cfg.noise_std = 0.
        env._sm_pushed = torch.zeros(env.num_envs, dtype=torch.bool, device=self.device)
        self.history = self._reset_history(sim_mdp.full_state(env), normalize_context(env._sm_context))

    def _sensor(self, state, action, context, noise):
        frame = sensor_observation(state, action, encoder_bias(context, action.shape[-1]), self.default_q)
        if noise and self.cfg.observation_noise and not self.env.cfg.evaluation:
            frame = add_sensor_noise(frame, self.noise_half)
        return frame

    def _reset_history(self, state, context):
        frame = self._sensor(state, torch.zeros_like(self.previous_action), context, noise=True)
        return frame[:, None].repeat(1, self.cfg.history_length, 1)

    def _actor_goal(self, phase):
        return reference_actor_goal(self.reference, phase, self.cfg.goal_frames, self.cfg.goal_stride)

    def _refresh_norms(self, state, action, actor_goal, history):
        modules = (self.dynamics, self.actor)
        for module in modules:
            module.train()
        self.dynamics.state_norm.update(represent(state))
        self.dynamics.action_norm.update(self.dynamics.proc(action))
        self.actor.obs_norm.update(history[:, -1])
        self.actor.goal_norm.update(actor_goal)
        for module in modules:
            module.eval()

    @torch.no_grad()
    def collect(self):
        env, cfg = self.env, self.cfg
        command = env.command_manager.get_term('motion')
        state = sim_mdp.full_state(env).clone()
        phase = command.time_steps.clone()
        origin = command_origin(command).clone()
        context = normalize_context(env._sm_context).clone()
        actor_goal = self._actor_goal(phase)
        action, _entropy = self.actor.sample(self.history, actor_goal)
        env._sm_pushed.zero_()
        _obs, reward, done, timeout, extras = env.step(action)
        pushed = env._sm_pushed.clone()
        data = extras['supermimic']
        target, executed = data['next_state'], data['action']
        episode_boundary = done | timeout
        # A push is not a new episode. Cut only the world-model window there,
        # and keep the command history the delay buffer still has to apply.
        self.replay.append(state=state, action=executed, prev_action=self.previous_action, context=context,
                           phase=phase, boundary=episode_boundary | pushed, sensor_history=self.history,
                           origin=origin)
        returns, lengths = data['completed']
        if len(lengths):
            self.recent_return.extend(returns.detach().cpu().tolist())
            self.recent_length.extend(lengths.detach().cpu().tolist())
            normalized = returns / (self.learner.max_step_reward * lengths.clamp_min(1))
            self.recent_normalized.extend(normalized.detach().cpu().tolist())
        self._refresh_norms(state, executed, actor_goal, self.history)
        metrics = self._step_metrics(state, target, executed, data['prev_action'], context, phase, origin, reward, done,
                                      timeout, data['reward_terms'], actor_goal)
        metrics['Train/push_rate'] = pushed.float().mean().item()
        self.previous_action = torch.where(episode_boundary[:, None], torch.zeros_like(executed), executed)
        new_state = sim_mdp.full_state(env)
        new_context = normalize_context(env._sm_context)
        continued = self._sensor(new_state, executed, new_context, noise=True)
        reset = self._sensor(new_state, torch.zeros_like(executed), new_context, noise=True)
        frame = torch.where(episode_boundary[:, None], reset, continued)
        shifted = torch.cat((self.history[:, 1:], frame[:, None]), 1)
        restarted = frame[:, None].repeat(1, cfg.history_length, 1)
        self.history = torch.where(episode_boundary[:, None, None], restarted, shifted)
        self.steps += 1
        return metrics

    def _step_metrics(self, state, target, action, previous, context, phase, origin, reward, done, timeout, logged_terms, actor_goal):
        cfg = self.cfg
        aux, rep = aux_state(state), represent(state)
        next_aux, next_rep = self.learner.advance(aux, rep, action, context)
        predicted = full_state(next_aux, next_rep)
        n = (target.shape[-1] - 13) // 2
        joints, joint_vel = slice(7, 7 + n), slice(13 + n, 13 + 2 * n)
        frame = self.reference.at(phase)
        root = self.reference.root
        placed_pos = place_points(frame['p'][:, root], origin)
        placed_quat = place_quats(frame['r'][:, root], origin)
        imagined = self.learner.reward(aux_state(target), represent(target), action, previous, phase, origin)
        parity = max((imagined[name] - logged_terms[name]).abs().max().item() for name in (*REWARD_NAMES, 'total'))
        probability = termination_probability(
            predicted[:, :3], predicted[:, 3:7], frame['p'][:, root], frame['r'][:, root],
            cfg.anchor_pos_threshold, cfg.anchor_ori_threshold, cfg.termination_softness)
        chance = probability.clamp(1e-6, 1 - 1e-6)
        fallen = done.float()
        _mean, log_std = self.actor.distribution(self.history, actor_goal)
        numbers = {
            'Train/mean_step_reward': reward.mean().item(),
            'Train/fall_rate': done.float().mean().item(),
            'Train/timeout_rate': timeout.float().mean().item(),
            'Model/online_root_position_rmse_m': (predicted[:, :3] - target[:, :3]).square().sum(-1).mean().sqrt().item(),
            'Model/online_root_orientation_rmse_rad': angle(predicted[:, 3:7], target[:, 3:7]).square().mean().sqrt().item(),
            'Model/online_joint_position_rmse_rad': (predicted[:, joints] - target[:, joints]).square().mean().sqrt().item(),
            'Model/online_joint_velocity_rmse_rad_s': (predicted[:, joint_vel] - target[:, joint_vel]).square().mean().sqrt().item(),
            'Model/online_nse_1step': scaled_state_error(predicted, target, self.learner.state_error_scale).square().mean().item(),
            'Model/online_termination_brier': (probability - fallen).square().mean().item(),
            'Model/online_termination_mean': probability.mean().item(),
            'Model/termination': -(fallen * chance.log() + (1 - fallen) * (1 - chance).log()).mean().item(),
            'Model/real_reward_parity_max': parity,
            'Model/isaac_reward_gap': (logged_terms['total'] - reward).abs().max().item(),
            'Tracking/root_position_rmse_m': (target[:, :3] - placed_pos).square().sum(-1).mean().sqrt().item(),
            'Tracking/root_orientation_rmse_rad': angle(target[:, 3:7], placed_quat).square().mean().sqrt().item(),
            'Tracking/joint_position_rmse_rad': (target[:, joints] - frame['q']).square().mean().sqrt().item(),
            'Tracking/joint_velocity_rmse_rad_s': (target[:, joint_vel] - frame['dq']).square().mean().sqrt().item(),
            'Policy/real_action_std': log_std.exp().mean().item(),
        }
        numbers.update({f'Reward/step_{name}': logged_terms[name].mean().item() for name in REWARD_NAMES})
        return numbers

    def learn(self, report):
        cfg = self.cfg
        started = time.perf_counter()
        real_rows, update_rows, collect_times = [], [], []
        world_time_total = policy_time_total = 0.
        learn_cycles = 0
        last_log = time.perf_counter()
        while self.steps < cfg.iterations:
            begin = time.perf_counter()
            real_rows.append(self.collect())
            collect_times.append(time.perf_counter() - begin)
            world_time = policy_time = 0.
            learned = False
            for _repeat in range(self.ratio(self.steps - 1)):
                if self.replay.count < cfg.model_window:
                    break
                learned = True
                tick = time.perf_counter()
                for _batch in range(cfg.model_batches):
                    states, actions, context = self.replay.sample_window(cfg.model_batch_size, cfg.model_window, self.device)
                    update_rows.append(self._numbers(self.learner.fit_world(states, actions, context)))
                world_time += time.perf_counter() - tick
                tick = time.perf_counter()
                for _batch in range(cfg.policy_batches):
                    seeds = self.replay.sample_seeds(cfg.policy_batch_size, self.device)
                    update_rows.append(self._numbers(self.learner.improve(
                        seeds['state'], seeds['context'], seeds['phase'], seeds['prev_action'],
                        seeds['sensor_history'], seeds['origin'])))
                policy_time += time.perf_counter() - tick
            world_time_total += world_time
            policy_time_total += policy_time
            learn_cycles += learned
            if self.steps % cfg.log_interval == 0 or self.steps == cfg.iterations:
                row = _mean_rows(real_rows)
                if update_rows:
                    row.update(_mean_rows(update_rows))
                row['iteration'] = self.steps
                row['updates'] = self.learner.updates
                row['total_transitions'] = self.steps * self.env.num_envs
                row['elapsed_s'] = time.perf_counter() - started
                learning_rate = self.learner.actor_opt.param_groups[0]['lr']
                row['Train/learning_rate'] = learning_rate.item() if torch.is_tensor(learning_rate) else learning_rate
                row['Perf/collection_time'] = sum(collect_times) / len(collect_times)
                row['Perf/world_model_time'] = world_time_total / max(learn_cycles, 1)
                row['Perf/policy_critic_time'] = policy_time_total / max(learn_cycles, 1)
                row['Perf/learning_seconds_per_update'] = row['Perf/world_model_time'] + row['Perf/policy_critic_time']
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
            if key != 'iteration' and isinstance(value, (int, float)):
                self.writer.add_scalar(key, value, self.steps)
        self.writer.flush()
        self.metrics_file.write(json.dumps(row) + '\n')
        report(row)
        norm = f"{row['Train/episode_norm_return']:.3f}" if 'Train/episode_norm_return' in row else 'pending'
        print(f"[INFO] step {self.steps}/{self.cfg.iterations} updates {row.get('updates', 0)} "
              f"norm_return {norm} reward {row['Train/mean_step_reward']:.4f}", flush=True)

    def save(self, name):
        path = self.output / name
        torch.save(dict(steps=self.steps, dynamics=self.dynamics.state_dict(), actor=self.actor.state_dict(),
                        critic=self.critic.state_dict(), world_opt=self.learner.world_opt.state_dict(),
                        actor_opt=self.learner.actor_opt.state_dict(), critic_opt=self.learner.critic_opt.state_dict(),
                        config=asdict(self.cfg)), path)
        print(f'[INFO] Saved {path}', flush=True)

    def close(self):
        self.metrics_file.close()
        self.writer.close()
