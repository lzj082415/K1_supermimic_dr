"""Local SuperMimic fit/BPTT/GAE implementation, reproduced engineering layout."""
from contextlib import contextmanager
import math
import time
import torch
from torch import nn
from torch.nn import functional as F
from .networks import WorldModel, MotionPolicy, Critic
from .rewards import REWARD_NAMES


@contextmanager
def fixed_parameters(*modules):
    parameters = [p for m in modules for p in m.parameters()]
    original = [p.requires_grad for p in parameters]
    try:
        for p in parameters:
            p.requires_grad_(False)
        yield
    finally:
        for p, enabled in zip(parameters, original):
            p.requires_grad_(enabled)


@torch.no_grad()
def lambda_returns(rewards, dones, values, gamma, lam):
    if values.shape[1] != rewards.shape[1]+1 or dones.shape != rewards.shape:
        raise ValueError('Lambda return shapes mismatch')
    result, target = [], values[:, -1]
    for t in reversed(range(rewards.shape[1])):
        target = rewards[:, t]+gamma*(1-dones[:, t])*((1-lam)*values[:, t+1]+lam*target)
        result.append(target)
    return torch.stack(result[::-1], 1)


def soft_reward(reward, log_prob, alpha):
    """One shared augmented reward for pathwise Actor return and soft lambda targets."""
    return reward-alpha*log_prob


class SuperMimic:
    def __init__(self, task, cfg, device):
        self.task, self.cfg, self.device = task.to(device), cfg, torch.device(device)
        self.world = WorldModel(task, cfg).to(device)
        self.actor = MotionPolicy(task, cfg).to(device)
        self.critic = Critic(task, cfg).to(device)
        self.world_optimizer = torch.optim.Adam(self.world.parameters(), lr=cfg.learning_rate)
        self.actor_optimizer = torch.optim.Adam(self.actor.parameters(), lr=cfg.learning_rate, betas=cfg.actor_betas)
        self.critic_optimizer = torch.optim.Adam(self.critic.parameters(), lr=cfg.learning_rate)
        self.updates = 0
        self.model_step, self.imagined_step = self._model_step, self._imagined_step
        if cfg.compile_mode:
            mode = None if cfg.compile_mode == 'default' else cfg.compile_mode
            self.model_step = torch.compile(self._model_step, mode=mode, dynamic=False)
            self.imagined_step = torch.compile(self._imagined_step, mode=mode, dynamic=False)

    def learning_rate(self, vector_step):
        fraction = min(vector_step/self.cfg.cosine_iterations, 1.)
        factor = self.cfg.lr_floor+(1-self.cfg.lr_floor)*(1+math.cos(math.pi*fraction))/2
        lr = self.cfg.learning_rate*factor
        for optimizer in (self.world_optimizer, self.actor_optimizer, self.critic_optimizer):
            for group in optimizer.param_groups:
                group['lr'] = lr
        return lr

    def _model_step(self, state, action, context, target, done, phase):
        next_state = self.world(state, action, context)
        error = self.world.spec.error_vector(next_state, target).square()
        logits = self.world.termination_logits(self.task.termination_features(next_state, phase))
        bce = F.binary_cross_entropy_with_logits(logits, done.float(), reduction='none')
        return next_state, error, bce

    def fit_world(self, replay):
        cfg = self.cfg
        totals = torch.zeros(4, device=self.device)
        for _ in range(cfg.model_batches):
            data = replay.sample_window(cfg.model_batch_size, cfg.model_window, self.device)
            state, context = data['state'][:, 0], data['context'][:, 0]
            state_loss, done_loss = state.new_zeros(()), state.new_zeros(())
            first = last = None
            for j in range(cfg.model_window):
                state, square, bce = self.model_step(state, data['action'][:, j], context,
                        data['next_state'][:, j], data['done'][:, j], data['phase'][:, j])
                state_loss = state_loss+square.sum(-1).mean()
                done_loss = done_loss+bce.mean()
                if j == 0:
                    first = square.detach().mean()
                last = square.detach().mean()
            state_loss, done_loss = state_loss/cfg.model_window, done_loss/cfg.model_window
            self.world_optimizer.zero_grad(set_to_none=True)
            loss = state_loss+cfg.termination_loss_weight*done_loss
            loss.backward()
            nn.utils.clip_grad_norm_(self.world.parameters(), cfg.grad_norm, error_if_nonfinite=True)
            self.world_optimizer.step()
            totals += torch.stack((state_loss.detach(), done_loss.detach(), first, last))
        self.world_optimizer.zero_grad(set_to_none=True)
        numbers = (totals/cfg.model_batches).tolist()
        return dict(zip(('Model/state', 'Model/termination', 'Model/nse_1step', 'Model/nse_8step'), numbers))

    def _imagined_step(self, state, action, previous_action, context, phase):
        next_state = self.world(state, action, context)
        terms = self.task.reward_terms(next_state, action, previous_action, phase)
        done = self.world.termination_logits(self.task.termination_features(next_state, phase)).sigmoid()
        observation = self.task.observation(next_state, action, context, noise=False)
        return next_state, terms['total'], done, observation, torch.stack([terms[k] for k in REWARD_NAMES], -1)

    def imagine(self, seed):
        cfg, task = self.cfg, self.task
        state, context, phase = (seed[k] for k in ('state', 'context', 'phase'))
        previous = seed['prev_action']
        # Rebuild past noisy proprioception from real states and CLEAN actions.
        history = task.observation(seed['hist_states'], seed['hist_actions'], context[:, None], noise=cfg.observation_noise)
        states, goals, root_errors, rewards, dones = [], [], [], [], []
        survival = state.new_ones(len(state))
        objective = state.new_zeros(len(state))
        term_total = state.new_zeros(len(REWARD_NAMES))
        raw_rewards, log_probs, sigmas = [], [], []
        for t in range(cfg.horizon):
            goal = task.goal(state, phase, noise=cfg.observation_noise)
            states.append(state)
            goals.append(goal)
            root_errors.append(task.root_error(state, phase))
            action, log_prob, sigma = self.actor.sample(history, goal,
                    epsilon=seed['policy_epsilon'][:, t] if 'policy_epsilon' in seed else None)
            state, reward, done, obs, term_values = self.imagined_step(state, action, previous, context, phase)
            raw_rewards.append(reward)
            log_probs.append(log_prob)
            sigmas.append(sigma.mean(-1))
            reward = soft_reward(reward, log_prob, cfg.entropy_alpha)
            objective = objective+cfg.gamma**t*survival*reward
            survival = survival*(1-done)
            rewards.append(reward)
            dones.append(done)
            term_total += term_values.detach().mean(0)
            if cfg.observation_noise:
                obs = obs+(torch.rand_like(obs)*2-1)*task.sensor_noise
            history = torch.cat((history[:, 1:], obs[:, None]), 1)
            previous = action
            phase = (phase+1).clamp_max(task.reference.length-1)
        terminal_goal = task.goal(state, phase, noise=cfg.observation_noise)
        terminal_error = task.root_error(state, phase)
        terminal = self.critic(state, terminal_goal, context, terminal_error)
        objective = objective+cfg.gamma**cfg.horizon*survival*terminal
        states.append(state)
        goals.append(terminal_goal)
        root_errors.append(terminal_error)
        return dict(raw_rewards=torch.stack(raw_rewards, 1), log_probs=torch.stack(log_probs, 1),
                    sigmas=torch.stack(sigmas, 1), objective=objective, states=torch.stack(states, 1), goals=torch.stack(goals, 1),
                    root_errors=torch.stack(root_errors, 1), context=context, rewards=torch.stack(rewards, 1),
                    dones=torch.stack(dones, 1), survival=survival, terms=term_total/cfg.horizon)

    def improve_policy(self, replay):
        cfg = self.cfg
        seeds = replay.sample_seeds(cfg.imagination_batch_size, self.device)
        self.actor_optimizer.zero_grad(set_to_none=True)
        self.critic_optimizer.zero_grad(set_to_none=True)
        trajectories = []
        objective = survival = entropy = action_std = raw_reward = entropy_bonus = 0.
        term_sum = torch.zeros(len(REWARD_NAMES), device=self.device)
        with fixed_parameters(self.world, self.critic):
            for begin in range(0, cfg.imagination_batch_size, cfg.imagination_microbatch):
                end = min(begin+cfg.imagination_microbatch, cfg.imagination_batch_size)
                ro = self.imagine({k: v[begin:end] for k, v in seeds.items()})
                # Reference scales -J by horizon before clipping, so do likewise.
                loss = -ro['objective'].sum()/(cfg.imagination_batch_size*cfg.horizon)
                loss.backward()
                objective += ro['objective'].detach().sum().item()/cfg.imagination_batch_size
                survival += ro['survival'].detach().sum().item()/cfg.imagination_batch_size
                weight = (end-begin)/cfg.imagination_batch_size
                entropy += -ro['log_probs'].detach().mean().item()*weight
                action_std += ro['sigmas'].detach().mean().item()*weight
                raw_reward += ro['raw_rewards'].detach().mean().item()*weight
                entropy_bonus += -cfg.entropy_alpha*ro['log_probs'].detach().mean().item()*weight
                term_sum += ro['terms']*((end-begin)/cfg.imagination_batch_size)
                trajectories.append({k: v.detach() for k, v in ro.items() if k in
                                     ('states', 'goals', 'root_errors', 'context', 'rewards', 'dones')})
                del ro
        grad = nn.utils.clip_grad_norm_(self.actor.parameters(), cfg.grad_norm, error_if_nonfinite=True)
        nn.utils.clip_grad_value_(self.actor.parameters(), cfg.actor_grad_value)
        self.actor_optimizer.step()
        states, goals, contexts, root_errors, targets = [], [], [], [], []
        with torch.no_grad():
            for ro in trajectories:
                b, h1 = ro['states'].shape[:2]
                cx = ro['context'][:, None].expand(-1, h1, -1)
                values = self.critic(ro['states'].flatten(0, 1), ro['goals'].flatten(0, 1), cx.flatten(0, 1),
                                     ro['root_errors'].flatten(0, 1)).reshape(b, h1)
                y = lambda_returns(ro['rewards'], ro['dones'], values, cfg.gamma, cfg.gae_lambda)
                states.append(ro['states'][:, :-1].flatten(0, 1))
                goals.append(ro['goals'][:, :-1].flatten(0, 1))
                contexts.append(cx[:, :-1].flatten(0, 1))
                root_errors.append(ro['root_errors'][:, :-1].flatten(0, 1))
                targets.append(y.flatten())
        states, goals, contexts, root_errors, targets = [torch.cat(v) for v in (states, goals, contexts, root_errors, targets)]
        value_loss = 0.
        for _ in range(cfg.critic_epochs):
            order = torch.randperm(len(targets), device=self.device)
            for ids in order.tensor_split(cfg.critic_minibatches):
                if not len(ids):
                    continue
                loss = (self.critic(states[ids], goals[ids], contexts[ids], root_errors[ids])-targets[ids]).square().mean()
                self.critic_optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(self.critic.parameters(), cfg.grad_norm, error_if_nonfinite=True)
                self.critic_optimizer.step()
                value_loss += loss.detach().item()/(cfg.critic_epochs*cfg.critic_minibatches)
        metrics = {'Policy/imagined_return': objective,  # Soft return, including entropy.
                   'Policy/entropy_nats': entropy, 'Policy/action_std': action_std,
                   'Policy/entropy_bonus_per_step': entropy_bonus,
                   'Policy/imagined_task_reward_per_step': raw_reward,
                   'Policy/entropy_alpha': cfg.entropy_alpha, 'Policy/actor_grad_norm': float(grad),
                   'Policy/survival_at_horizon': survival, 'Loss/value_function': value_loss}
        metrics.update({f'Imagined_Reward/{key}': value for key, value in zip(REWARD_NAMES, term_sum.tolist())})
        return metrics

    def synchronize(self):
        if self.device.type == 'cuda':
            torch.cuda.synchronize(self.device)

    def update(self, replay, vector_step):
        metrics = {'Train/learning_rate': self.learning_rate(vector_step)}
        self.synchronize()
        begin = time.perf_counter()
        metrics.update(self.fit_world(replay))
        self.synchronize()
        middle = time.perf_counter()
        metrics.update(self.improve_policy(replay))
        self.synchronize()
        metrics.update({'Perf/world_model_time': middle-begin, 'Perf/policy_critic_time': time.perf_counter()-middle})
        self.updates += 1
        return metrics

    def state_dict(self):
        return dict(format='supermimic_k1_entropy_v1', updates=self.updates,
                    world=self.world.state_dict(), actor=self.actor.state_dict(), critic=self.critic.state_dict(),
                    world_optimizer=self.world_optimizer.state_dict(), actor_optimizer=self.actor_optimizer.state_dict(),
                    critic_optimizer=self.critic_optimizer.state_dict())

    def load_state_dict(self, state):
        if state.get('format') != 'supermimic_k1_entropy_v1':
            raise ValueError('Incompatible checkpoint: use a supermimic_k1_entropy_v1 checkpoint; deterministic SuperMimic optimizer/soft critic cannot resume here.')
        for name in ('world', 'actor', 'critic', 'world_optimizer', 'actor_optimizer', 'critic_optimizer'):
            getattr(self, name).load_state_dict(state[name])
        self.updates = state['updates']
