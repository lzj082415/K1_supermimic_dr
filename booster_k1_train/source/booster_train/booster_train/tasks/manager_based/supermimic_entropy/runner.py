"""K1 online loop: one iteration = one vector simulator step; UTD=0.4."""
from collections import deque
from dataclasses import asdict
import json
import math
from pathlib import Path
import time
import torch
from torch.utils.tensorboard import SummaryWriter
from .algorithm import SuperMimic
from .replay import Replay
from . import sim_mdp
from .math_utils import angle
from .rewards import REWARD_NAMES


class SuperMimicRunner:
    def __init__(self, env, cfg, output):
        cfg.validate()
        self.env, self.cfg, self.output = env, cfg, Path(output)
        self.device = torch.device(env.device)
        task = env.backend()
        task.configure(cfg)
        self.algorithm = SuperMimic(task, cfg, self.device)
        self.replay = Replay(env.num_envs, cfg.replay_steps, cfg.history, cfg.replay_device)
        self.writer = SummaryWriter(str(self.output/'tensorboard'))
        self.metrics_file = open(self.output/'metrics.jsonl', 'a', buffering=1)
        self.episode = torch.zeros(env.num_envs, dtype=torch.long, device=self.device)
        self.recent_return, self.recent_length, self.recent_normalized = (deque(maxlen=100) for _ in range(3))
        self.steps, self.start_step, self.collection_credit = 0, 0, 0.
        env.action_manager.get_term('joint_pos').cfg.noise_std = cfg.action_noise_std
        sampler = env.command_manager.get_term('motion').return_sampler
        sampler.ema, sampler.memory_ema = cfg.sampler_ema, cfg.sampler_memory_ema
        previous = env.action_manager.action
        obs = task.observation(sim_mdp.full_state(env), previous, env._sm_context,
                               noise=cfg.observation_noise and not env.cfg.evaluation)
        self.history = obs[:, None].repeat(1, cfg.history, 1)

    @torch.no_grad()
    def collect(self):
        env, task = self.env, self.algorithm.task
        command = env.command_manager.get_term('motion')
        state = sim_mdp.full_state(env).clone()
        phase, context = command.time_steps.clone(), env._sm_context.clone()
        previous = env.action_manager.action.clone()
        goal = task.goal(state, phase, noise=self.cfg.observation_noise)
        action, log_prob, sigma = self.algorithm.actor.sample(self.history, goal)
        _, reward, done, timeout, extras = env.step(action)
        data = extras['supermimic']
        target, executed = data['next_state'], data['action']
        predicted = self.algorithm.world(state, executed, context)
        if not torch.equal(data['phase'], phase) or not torch.equal(data['context'], context):
            raise RuntimeError('Target/context changed inside a physical transition')
        if not torch.isfinite(target).all() or not torch.isfinite(reward).all():
            raise FloatingPointError('Non-finite physical transition')
        boundary = done | timeout
        self.replay.append(state=state, next_state=target, action=executed, clean_action=action,
                    prev_action=previous, context=context, phase=phase, episode=self.episode.clone(),
                    done=done.clone(), boundary=boundary.clone(), reward=reward.clone())
        self.episode += boundary.long()
        returns, lengths = data['completed']
        if len(lengths):
            self.recent_return.extend(returns.cpu().tolist())
            self.recent_length.extend(lengths.cpu().tolist())
            norm = returns/(task.reward_cfg.max_step_reward*lengths.clamp_min(1))
            self.recent_normalized.extend(norm.cpu().tolist())
        obs = task.observation(sim_mdp.full_state(env), env.action_manager.action, env._sm_context,
                               noise=self.cfg.observation_noise)
        self.history = torch.cat((self.history[:, 1:], obs[:, None]), 1)
        self.history[boundary] = obs[boundary, None].expand(-1, self.cfg.history, -1)
        self.steps += 1
        terms = task.reward_terms(target, action, previous, phase)
        logged = data['reward_terms']
        differences = {key: (terms[key]-logged[key]).abs().max().item() for key in (*REWARD_NAMES, 'total')}
        parity = max(differences.values())
        # Isaac RewardManager returns a shared buffer; compare kernels, not that buffer.
        if parity > 2e-4:
            raise RuntimeError(f'Physical/imagined reward mismatch: {differences}')
        n = task.n
        reference = task.reference.at(phase)
        root = task.reference.root
        q_index, dq_index = slice(7, 7+n), slice(13+n, 13+2*n)
        probability = self.algorithm.world.termination_logits(task.termination_features(predicted, phase)).sigmoid()
        metrics = {
            'Model/online_root_position_rmse_m': (predicted[:, :3]-target[:, :3]).square().sum(-1).mean().sqrt().item(),
            'Model/online_root_orientation_rmse_rad': angle(predicted[:, 3:7], target[:, 3:7]).square().mean().sqrt().item(),
            'Model/online_joint_position_rmse_rad': (predicted[:, q_index]-target[:, q_index]).square().mean().sqrt().item(),
            'Model/online_joint_velocity_rmse_rad_s': (predicted[:, dq_index]-target[:, dq_index]).square().mean().sqrt().item(),
            'Model/online_nse_1step': task.spec.error_vector(predicted, target).square().mean().item(),
            'Model/online_termination_brier': (probability-done.float()).square().mean().item(),
            'Model/real_reward_parity_max': parity,
            'Model/isaac_reward_gap': (logged['total']-reward).abs().max().item(),
            'Tracking/root_position_rmse_m': (target[:, :3]-reference['p'][:, root]).square().sum(-1).mean().sqrt().item(),
            'Tracking/root_orientation_rmse_rad': angle(target[:, 3:7], reference['r'][:, root]).square().mean().sqrt().item(),
            'Tracking/joint_position_rmse_rad': (target[:, q_index]-reference['q']).square().mean().sqrt().item(),
            'Policy/real_entropy_nats': -log_prob.mean().item(),
            'Policy/real_action_std': sigma.mean().item(),
            'Train/mean_step_reward': reward.mean().item(),
            'Train/fall_rate': done.float().mean().item(),
            'Train/timeout_rate': timeout.float().mean().item(),
        }
        metrics.update({f'Reward/step_{k}': data['reward_terms'][k].mean().item() for k in REWARD_NAMES})
        return metrics

    def save(self, filename):
        data = self.algorithm.state_dict()
        data.update(config=asdict(self.cfg), reset_sampler=self.env.command_manager.get_term('motion').return_sampler.state_dict(),
                    vector_steps=self.steps, torch_rng=torch.random.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    metadata={'robot': 'K1', 'motion': ','.join(self.env.command_manager.get_term('motion').motion.clip_names),
                              'num_clips': self.env.command_manager.get_term('motion').motion.num_clips,
                              'state_dim': self.algorithm.task.state_dim,
                              'joint_names': self.env.scene['robot'].joint_names, 'quaternion_order': 'wxyz',
                              'angular_velocity_frame': 'body', 'simulator': 'Isaac Lab/PhysX',
                              'iteration_unit': 'vector simulator step', 'replay_included': False})
        path = self.output/filename
        temporary = path.with_suffix('.tmp')
        torch.save(data, temporary)
        temporary.replace(path)

    def load(self, path, for_play=False):
        data = torch.load(path, map_location=self.device, weights_only=False)
        if data.get('format') != 'supermimic_k1_entropy_v1':
            raise ValueError('Use an entropy_v1 checkpoint; original deterministic SuperMimic checkpoints are not resumable here.')
        if data['metadata']['joint_names'] != self.env.scene['robot'].joint_names:
            raise ValueError('Checkpoint joint order differs')
        current = asdict(self.cfg)
        architecture = ('history', 'future_frames', 'latent_dim', 'model_hidden', 'policy_hidden', 'critic_hidden',
                        'termination_hidden', 'dt', 'anchor_obs', 'state_input_scales', 'state_output_scales',
                        'observation_scales', 'goal_scales', 'explicit_integration', 'stochastic_policy',
                        'log_std_min', 'log_std_max', 'log_std_init')
        allowed = ('iterations', 'num_envs', 'save_interval', 'replay_device', 'imagination_microbatch',
                   'compile_mode', 'activation_checkpointing', 'log_interval')
        for key, value in data['config'].items():
            if key in allowed or (for_play and key not in architecture):
                continue
            if key in current and value != current[key]:
                raise ValueError(f'Checkpoint configuration mismatch: {key}')
        self.algorithm.load_state_dict(data)
        sampler = self.env.command_manager.get_term('motion').return_sampler
        saved = data.get('reset_sampler')
        if for_play:
            print('[INFO] Play: skip reset sampler; policy tracks the provided motion through the goal encoder', flush=True)
        elif saved is not None:
            try:
                sampler.load_state_dict(saved)
            except RuntimeError as exc:
                raise RuntimeError('Reset sampler does not match this motion library; resume with the same clips') from exc
        self.steps = self.start_step = data['vector_steps']
        self.collection_credit = 0.  # Refill replay from the resume point, as in the reference loop.
        torch.random.set_rng_state(data['torch_rng'].cpu())
        if data.get('cuda_rng') and torch.cuda.is_available():
            torch.cuda.set_rng_state_all([v.cpu() for v in data['cuda_rng']])

    def learn(self, progress=None):
        real_rows, update_rows, collection_total = [], [], 0.
        last_log = time.perf_counter()
        while self.steps < self.cfg.iterations:
            begin = time.perf_counter()
            real_rows.append(self.collect())
            self.algorithm.synchronize()
            collection_total += time.perf_counter()-begin
            first_update = False
            if self.steps-self.start_step >= self.cfg.warmup_steps:
                self.collection_credit += self.cfg.updates_per_vector_step
                if self.collection_credit >= 1-1e-9:
                    self.collection_credit -= 1
                    update_rows.append(self.algorithm.update(self.replay, self.steps))
                    first_update = self.algorithm.updates == 1
            if self.steps % self.cfg.log_interval == 0 or first_update or self.steps == self.cfg.iterations:
                metrics = {key: (math.sqrt(sum(row[key]**2 for row in real_rows)/len(real_rows)) if '_rmse_' in key
                                  else sum(row[key] for row in real_rows)/len(real_rows)) for key in real_rows[0]}
                if update_rows:
                    metrics.update({key: sum(row[key] for row in update_rows)/len(update_rows) for key in update_rows[0]})
                elapsed = time.perf_counter()-last_log
                metrics.update(iteration=self.steps, updates=self.algorithm.updates,
                    total_transitions=self.steps*self.env.num_envs,
                    **{'Perf/collection_time': collection_total/len(real_rows),
                       'Perf/seconds_per_vector_step': elapsed/len(real_rows),
                       'Perf/learning_seconds_per_update': sum(r['Perf/world_model_time']+r['Perf/policy_critic_time'] for r in update_rows)/max(len(update_rows), 1)})
                if self.recent_return:
                    metrics['Train/mean_reward'] = sum(self.recent_return)/len(self.recent_return)
                    metrics['Train/mean_episode_length'] = sum(self.recent_length)/len(self.recent_length)
                    metrics['Train/mean_episode_seconds'] = metrics['Train/mean_episode_length']*self.cfg.dt
                    metrics['Train/episode_norm_return'] = sum(self.recent_normalized)/len(self.recent_normalized)
                for key, value in metrics.items():
                    if key not in ('iteration',):
                        self.writer.add_scalar(key, value, self.steps)
                self.metrics_file.write(json.dumps(metrics, allow_nan=False)+'\n')
                self.writer.flush()
                norm = f"{metrics['Train/episode_norm_return']:.3f}" if self.recent_normalized else 'pending'
                print(f'SuperMimic Entropy K1 step {self.steps}/{self.cfg.iterations} | updates {self.algorithm.updates} | '
                      f'norm_return {norm} | online root {metrics["Model/online_root_position_rmse_m"]:.4f}m | '
                      f'entropy {metrics.get("Policy/entropy_nats", metrics.get("Policy/real_entropy_nats", 0)):.2f} std {metrics.get("Policy/action_std", metrics.get("Policy/real_action_std", 0)):.3f} | '
                      f'world {metrics.get("Perf/world_model_time", 0):.2f}s actor/critic {metrics.get("Perf/policy_critic_time", 0):.2f}s', flush=True)
                if progress:
                    progress(metrics)
                real_rows, update_rows, collection_total = [], [], 0.
                last_log = time.perf_counter()
            if self.steps % self.cfg.save_interval == 0:
                self.save(f'model_{self.steps}.pt')
        self.save('model_final.pt')

    def close(self):
        self.writer.close()
        self.metrics_file.close()
