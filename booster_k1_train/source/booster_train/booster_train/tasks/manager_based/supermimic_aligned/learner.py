"""World-model regression and imagined actor-critic updates."""
import json

import torch
from torch import nn
from booster_train.tasks.manager_based.supermimic_legacy.rewards import (
    REWARD_NAMES, TrackingRewardCfg, tracking_reward_terms,
)
from .representation import (
    actor_observation, aux_state, full_state, goals_from_reference, integrate, loss_blocks,
    reference_bodies, represent, split_rep, termination_probability,
)
from .cap import improve_with_cap, improve_with_rho_cap, rollout_grads as _rollout_grads


def _adam(params, lr, beta2, device):
    kwargs = dict(lr=lr, betas=(0.9, beta2))
    if device.type == 'cuda':
        kwargs['fused'] = True
    return torch.optim.Adam(params, **kwargs)


def _step(optimizer, loss, params, max_norm, clip_value=0.):
    params = [parameter for parameter in params if parameter.requires_grad]
    optimizer.zero_grad(set_to_none=True)
    loss.backward()
    grad = nn.utils.clip_grad_norm_(params, max_norm)
    if clip_value > 0:
        nn.utils.clip_grad_value_(params, clip_value)
    optimizer.step()
    return grad


class Learner(nn.Module):
    def __init__(self, dynamics, actor, critic, reference, kinematics, soft_limits, cfg, device,
                 default_q=None):
        super().__init__()
        self.dynamics, self.actor, self.critic = dynamics, actor, critic
        # These already belong to the simulator. Registering them here would
        # detach kinematics from the reward backend.
        object.__setattr__(self, 'reference', reference)
        object.__setattr__(self, 'kinematics', kinematics)
        self.register_buffer('soft_limits', soft_limits.detach().float())
        joints = soft_limits.shape[0]
        if default_q is None:
            default_q = soft_limits.new_zeros(joints)
        self.register_buffer('default_q', default_q.detach().float().reshape(-1))
        self.cfg = cfg
        self.device = device
        self.coeff = (cfg.decimation + 1) / (2 * cfg.decimation)
        self.reward_cfg = TrackingRewardCfg(dt=cfg.dt)
        self.max_step_reward = self.reward_cfg.max_step_reward
        self.value_max = self.max_step_reward / (1 - cfg.gamma)
        self.loss_weights = {
            'root_pos': 1 / cfg.nominal_root_pos ** 2,
            'root_ori': 1 / cfg.nominal_root_ori ** 2,
            'joint_pos': 1 / cfg.nominal_joint_pos ** 2,
            'joint_vel': 1 / cfg.nominal_joint_vel ** 2,
        }
        self.world_opt = _adam(dynamics.parameters(), cfg.learning_rate, 0.999, device)
        self.actor_opt = _adam(actor.parameters(), cfg.learning_rate, cfg.actor_beta2, device)
        self.critic_opt = _adam(critic.parameters(), cfg.learning_rate, 0.999, device)
        self.anchor = reference.root
        self.updates = 0
        self.softcap = None
        self.rho_table = None
        if cfg.softcap_json:
            with open(cfg.softcap_json) as handle:
                curve = json.load(handle)
            self.softcap = {'x0': float(curve['x0']), 'alpha': float(curve['alpha'])}
        if cfg.cap_mode == 'soft' and self.softcap is None:
            raise ValueError('cap_mode=soft requires a readable softcap_json')
        self.adaptive_cap = None
        if cfg.cap_mode == 'adaptive':
            # P1: the cap constant is re-estimated every update from the same
            # gradients, instead of fitted once offline. See adaptive_cap.py.
            from .adaptive_cap import AdaptiveCap
            self.adaptive_cap = AdaptiveCap(
                beta=cfg.adaptive_beta, bands=cfg.adaptive_bands,
                ema=cfg.adaptive_ema, warmup=cfg.adaptive_warmup,
                k_min=cfg.adaptive_k_min, k_max=cfg.adaptive_k_max,
                gain=cfg.adaptive_gain, decay=cfg.adaptive_decay, device=device)
            self.adaptive_cap.every = int(cfg.adaptive_probe_every)
            self.adaptive_cap.repeat = int(cfg.adaptive_repeat)
            # Repeated independent rollouts of the same starts: the one extra
            # cost of the controller (~1-2% of a step) and the only
            # measurement it consumes.
            from .adaptive_cap import StartBatch
            self.adaptive_pair = StartBatch(
                self, starts=cfg.adaptive_probe_size,
                repeat=cfg.adaptive_repeat,
                every=cfg.adaptive_probe_every, seed=cfg.seed)
        self.model_step = self._model_step
        self.imagined_step = self._imagined_step
        if cfg.compile_mode and torch.device(device).type == 'cuda':
            mode = None if cfg.compile_mode == 'default' else cfg.compile_mode
            self.model_step = torch.compile(self._model_step, mode=mode, dynamic=False)
            self.imagined_step = torch.compile(self._imagined_step, mode=mode, dynamic=False)

    def predicted_bodies(self, aux, rep):
        pos, quat, lin, ang = self.kinematics(full_state(aux, rep))
        return pos, quat, lin, ang

    def reward(self, aux, rep, action, previous, phase=None, reference=None):
        pos, quat, lin, ang = self.predicted_bodies(aux, rep)
        if reference is None:
            ref_pos, ref_quat, ref_lin, ref_ang = reference_bodies(self.reference, phase)
        else:
            ref_pos, ref_quat, ref_lin, ref_ang = reference
        joints = split_rep(rep)[4]
        return tracking_reward_terms(
            robot_body_pos_w=pos, robot_body_quat_w=quat, robot_body_lin_vel_w=lin, robot_body_ang_vel_w=ang,
            ref_body_pos_w=ref_pos, ref_body_quat_w=ref_quat, ref_body_lin_vel_w=ref_lin, ref_body_ang_vel_w=ref_ang,
            anchor_index=self.anchor, joint_pos=joints, action=action, prev_action=previous,
            soft_limits=self.soft_limits, cfg=self.reward_cfg)

    def advance(self, aux, rep, action, context):
        prediction = self.dynamics(rep, action, context)
        return integrate(aux, rep, prediction, self.cfg.dt, self.coeff)

    def _model_step(self, aux, rep, action, context):
        return self.advance(aux, rep, action, context)

    def _imagined_step(self, aux, rep, action, previous, context, phase):
        next_aux, next_rep = self.advance(aux, rep, action, context)
        # One reference lookup shared by the reward and the termination test.
        # `reward` used to gather the same frames again for itself.
        ref_pos, ref_quat, ref_lin, ref_ang = reference_bodies(self.reference, phase)
        terms = self.reward(next_aux, next_rep, action, previous,
                            reference=(ref_pos, ref_quat, ref_lin, ref_ang))
        done = termination_probability(
            next_aux[..., :3], next_aux[..., 3:7], ref_pos[:, self.anchor], ref_quat[:, self.anchor],
            self.cfg.anchor_pos_threshold, self.cfg.anchor_ori_threshold, self.cfg.termination_softness)
        values = torch.stack([terms[name] for name in REWARD_NAMES], -1)
        return next_aux, next_rep, terms['total'], done, values

    def bryson_loss(self, pred_aux, pred_rep, gt_aux, gt_rep):
        pred, gt = loss_blocks(pred_aux, pred_rep), loss_blocks(gt_aux, gt_rep)
        terms, widths = [], []
        for name, weight in self.loss_weights.items():
            error = (pred[name] - gt[name]).square()
            width = error.shape[-1]
            terms.append(error.mean() * weight * width)
            widths.append(width)
        return torch.stack(terms).sum() / sum(widths)

    def fit_world(self, states, actions, context):
        self.dynamics.train()
        rep = represent(states)
        aux = aux_state(states)
        current_rep, current_aux = rep[:, 0], aux[:, 0]
        predicted_rep, predicted_aux = [], []
        for index in range(actions.shape[1] - 1):
            current_aux, current_rep = self.model_step(current_aux, current_rep, actions[:, index], context)
            predicted_aux.append(current_aux)
            predicted_rep.append(current_rep)
        loss = self.bryson_loss(torch.stack(predicted_aux, 1), torch.stack(predicted_rep, 1), aux[:, 1:], rep[:, 1:])
        grad = _step(self.world_opt, loss, self.dynamics.parameters(), self.cfg.grad_norm)
        self.updates += 1
        return {'Loss/state': loss.detach(), 'Loss/world_grad_norm': grad.detach()}

    def _critic_features(self, rep, world_goal, context):
        return torch.cat((rep, world_goal, context), -1)

    def _actor_history(self, rep, previous):
        return actor_observation(rep, previous, self.default_q, self.cfg.actor_obs)[:, None]

    def improve(self, state, context, phase, previous, is_weight=None):
        if getattr(self.cfg, 'rho_multi', False):
            return improve_with_rho_cap(self, state, context, phase, previous)
        if self.cfg.cap_mode == 'off':
            return self._improve_uncapped(state, context, phase, previous, is_weight=is_weight)
        return improve_with_cap(self, state, context, phase, previous, is_weight=is_weight)
    def rollout_grads(self, state, context, phase, previous, noise='none', sigma=0.0):
        return _rollout_grads(self, state, context, phase, previous, noise=noise, sigma=sigma)

    def _improve_uncapped(self, state, context, phase, previous, is_weight=None):
        cfg = self.cfg
        self.actor.train()
        self.dynamics.train()
        for parameter in self.dynamics.parameters():
            parameter.requires_grad_(False)
        aux, rep = aux_state(state), represent(state)
        ret = state.new_zeros(state.shape[0])
        entropy_return = torch.zeros_like(ret)
        survival = torch.ones_like(ret)
        term_total = state.new_zeros(len(REWARD_NAMES))
        rollout = []
        if is_weight is None:
            is_weight = ret.new_ones(ret.shape)
        else:
            is_weight = is_weight.detach().reshape(-1).to(dtype=ret.dtype)
        for t in range(cfg.horizon):
            world_goal, actor_goal = goals_from_reference(
                self.reference, phase, aux[..., :3], aux[..., 3:7], cfg.goal_frames, cfg.goal_stride)
            history = self._actor_history(rep, previous)
            if cfg.stochastic_policy:
                action, entropy = self.actor.sample(history, actor_goal)
            else:
                action, entropy = self.actor(history, actor_goal), ret.new_zeros(ret.shape)
            next_aux, next_rep, reward, done, term_values = self.imagined_step(
                aux, rep, action, previous, context, phase)
            term_total = term_total + term_values.detach().mean(0)
            discount = cfg.gamma ** t * survival
            ret = ret + discount * reward
            entropy_return = entropy_return + discount * entropy
            critic_now = self._critic_features(rep, world_goal, context)
            rollout.append((critic_now, reward, done))
            survival = survival * (1 - done)
            last = self.reference.last_frame_of(phase)
            phase = torch.minimum(phase + 1, last)
            aux, rep, previous = next_aux, next_rep, action
        world_goal, _ = goals_from_reference(
            self.reference, phase, aux[..., :3], aux[..., 3:7], cfg.goal_frames, cfg.goal_stride)
        self.critic.requires_grad_(False)
        bootstrap = self.critic(self._critic_features(rep, world_goal, context)).clamp(max=self.value_max)
        ret = ret + cfg.gamma ** cfg.horizon * survival * bootstrap
        objective = (ret + cfg.entropy_alpha * entropy_return) * is_weight
        actor_grad = _step(self.actor_opt, -objective.mean(), self.actor.parameters(),
                           cfg.grad_norm, cfg.actor_grad_value)
        features, rewards, dones = [torch.stack(column, 0) for column in zip(*rollout)]
        with torch.no_grad():
            values = self.critic(features.flatten(0, 1)).reshape(cfg.horizon, -1).clamp(max=self.value_max)
            last_value = bootstrap.detach()
            returns = torch.empty_like(values)
            advantage, nxt = 0, last_value
            for t in reversed(range(cfg.horizon)):
                alive = 1 - dones[t]
                delta = rewards[t] + alive * cfg.gamma * nxt - values[t]
                advantage = delta + alive * cfg.gamma * cfg.gae_lambda * advantage
                returns[t] = (advantage + values[t]).clamp(max=self.value_max)
                nxt = values[t]
        flat_features, flat_returns = features.flatten(0, 1).detach(), returns.flatten()
        flat_is = is_weight.repeat(cfg.horizon)
        usable = (flat_returns.shape[0] // cfg.critic_minibatches) * cfg.critic_minibatches
        order = torch.randperm(usable, device=flat_returns.device)
        self.critic.requires_grad_(True)
        value_loss = flat_returns.new_zeros(())
        splits = order.view(cfg.critic_minibatches, -1)
        for _ in range(cfg.critic_epochs):
            for index in splits:
                err = (self.critic(flat_features[index]) - flat_returns[index]).square()
                loss = (err * flat_is[index]).mean()
                _step(self.critic_opt, loss, self.critic.parameters(), cfg.grad_norm)
                value_loss = value_loss + loss.detach()
        value_loss = value_loss / (cfg.critic_epochs * cfg.critic_minibatches)
        for parameter in self.dynamics.parameters():
            parameter.requires_grad_(True)
        self.updates += 1
        term_total = term_total / cfg.horizon
        result = {'Policy/imagined_return': ret.detach().mean(), 'Policy/actor_grad_norm': actor_grad.detach(),
                  'Policy/entropy': entropy_return.detach().mean(), 'Policy/survival_at_horizon': survival.detach().mean(),
                  'Loss/value_function': value_loss,
                  'Policy/start_draw_is_mean': is_weight.mean().detach()}
        result.update({f'Imagined_Reward/{name}': value for name, value in zip(REWARD_NAMES, term_total)})
        return result
