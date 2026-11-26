"""Official world-model and critic updates, with a sensor-history actor."""
import torch
from booster_train.tasks.manager_based.supermimic_aligned.learner import Learner, _step
from booster_train.tasks.manager_based.supermimic_aligned.representation import (
    aux_state, full_state, goal_pair, reference_bodies, represent, split_rep, termination_probability,
)
from booster_train.tasks.manager_based.supermimic_legacy.math_utils import conjugate, multiply, quat_log, unit
from booster_train.tasks.manager_based.supermimic_legacy.rewards import REWARD_NAMES, tracking_reward_terms
from .cuda_graph import CapturedUpdate, graph_tensors
from .sensors import add_sensor_noise, encoder_bias, noise_half_widths, reference_actor_goal, sensor_observation
from .tracking import place_bodies, place_points, place_quats, robust_reward_cfg


def _capturable_adam(params, lr, beta2, device):
    """Fused Adam whose step can be replayed inside a CUDA graph."""
    return torch.optim.Adam(params, lr=torch.tensor(lr, device=device), betas=(0.9, beta2), fused=True, capturable=True)


def error_scale(joints, device=None, dtype=None):
    """Divisors of the paper reproduction's state error: pos, rot, v, w, q, dq."""
    parts = [torch.full((size,), scale, device=device, dtype=dtype)
             for scale, size in zip((0.05, 0.1, 0.5, 1.0, 0.1, 2.0), (3, 3, 3, 3, joints, joints))]
    return torch.cat(parts)


def scaled_state_error(predicted, target, scale):
    """Paper ``error_vector``: position, rotation log, velocities, joints, divided by ``scale``."""
    joints = (predicted.shape[-1] - 13) // 2

    def split(state):
        return (state[..., :3], state[..., 3:7], state[..., 7:7 + joints],
                state[..., 7 + joints:10 + joints], state[..., 10 + joints:13 + joints], state[..., 13 + joints:])

    pos, quat, q, vel, ang, dq = split(predicted)
    pos_t, quat_t, q_t, vel_t, ang_t, dq_t = split(target)
    rotation = quat_log(multiply(conjugate(unit(quat_t)), unit(quat)))
    return torch.cat((pos - pos_t, rotation, vel - vel_t, ang - ang_t, q - q_t, dq - dq_t), -1) / scale


class RobustLearner(Learner):
    def __init__(self, dynamics, actor, critic, reference, kinematics, soft_limits, cfg, device, default_q):
        super().__init__(dynamics, actor, critic, reference, kinematics, soft_limits, cfg, device)
        joints = default_q.detach().float().reshape(-1)
        self.register_buffer('default_q', joints)
        self.register_buffer('noise_half', noise_half_widths(joints.numel()))
        self.register_buffer('state_error_scale', error_scale(joints.numel()))
        # The parent builds the old reward scale. Positive weights still sum to 5.
        self.reward_cfg = robust_reward_cfg(cfg.dt)
        self.max_step_reward = self.reward_cfg.max_step_reward
        self.value_max = self.max_step_reward / (1 - cfg.gamma)
        device = torch.device(device)
        self._fit_captured = self._policy_captured = None
        if device.type == 'cuda':
            # Inductor CUDA graphs on the inner step would nest inside the whole-update graph.
            self.world_opt = _capturable_adam(self.dynamics.parameters(), cfg.learning_rate, 0.999, device)
            self.actor_opt = _capturable_adam(self.actor.parameters(), cfg.learning_rate, cfg.actor_beta2, device)
            self.critic_opt = _capturable_adam(self.critic.parameters(), cfg.learning_rate, 0.999, device)
            self.model_step = torch.compile(self._model_step, dynamic=False)
            self.imagined_step = torch.compile(self._imagined_step, dynamic=False)
            self._fit_captured = CapturedUpdate(self._fit_body, self._world_state, device)
            self._policy_captured = CapturedUpdate(self._improve_body, self._policy_state, device)

    def _next_history(self, history, state, action, context):
        bias = encoder_bias(context, self.default_q.numel())
        frame = sensor_observation(state, action, bias, self.default_q)
        if self.cfg.observation_noise:
            frame = add_sensor_noise(frame, self.noise_half)
        return torch.cat((history[:, 1:], frame[:, None]), 1)

    def _world_state(self):
        return graph_tensors([self], [self.world_opt])

    def _policy_state(self):
        return graph_tensors([self, self.reference, self.kinematics], [self.actor_opt, self.critic_opt])

    def fit_world(self, states, actions, context):
        if self._fit_captured is None:
            result = self._fit_body(states=states, actions=actions, context=context)
        else:
            result = self._fit_captured(states=states, actions=actions, context=context)
        self.updates += 1
        return result

    def _fit_body(self, states, actions, context):
        self.dynamics.train()
        rep = represent(states)
        aux = aux_state(states)
        current_rep, current_aux = rep[:, 0], aux[:, 0]
        predicted_rep, predicted_aux = [], []
        for index in range(actions.shape[1] - 1):
            current_aux, current_rep = self.model_step(current_aux, current_rep, actions[:, index], context)
            predicted_aux.append(current_aux)
            predicted_rep.append(current_rep)
        pred_aux, pred_rep = torch.stack(predicted_aux, 1), torch.stack(predicted_rep, 1)
        loss = self.bryson_loss(pred_aux, pred_rep, aux[:, 1:], rep[:, 1:])
        grad = _step(self.world_opt, loss, self.dynamics.parameters(), self.cfg.grad_norm)
        with torch.no_grad():
            # Same scaled error as the paper log. The loss above stays the official Bryson loss.
            # The stored window scores every step except the last action, so the final tag is that last scored step.
            square = scaled_state_error(full_state(pred_aux, pred_rep), states[:, 1:], self.state_error_scale).square()
            state_error = square.sum(-1).mean(0).mean()
            nse_first, nse_last = square[:, 0].mean(), square[:, -1].mean()
        return {'Loss/state': loss.detach(), 'Loss/world_grad_norm': grad.detach(),
                'Model/state': state_error, 'Model/nse_1step': nse_first, 'Model/nse_8step': nse_last}

    def reward(self, aux, rep, action, previous, phase, origin):
        pos, quat, lin, ang = self.predicted_bodies(aux, rep)
        ref_pos, ref_quat, ref_lin, ref_ang = place_bodies(*reference_bodies(self.reference, phase), origin)
        joints = split_rep(rep)[4]
        return tracking_reward_terms(
            robot_body_pos_w=pos, robot_body_quat_w=quat, robot_body_lin_vel_w=lin, robot_body_ang_vel_w=ang,
            ref_body_pos_w=ref_pos, ref_body_quat_w=ref_quat, ref_body_lin_vel_w=ref_lin, ref_body_ang_vel_w=ref_ang,
            anchor_index=self.anchor, joint_pos=joints, action=action, prev_action=previous,
            soft_limits=self.soft_limits, cfg=self.reward_cfg, reanchor=False)

    def _imagined_step(self, aux, rep, action, previous, context, phase, origin):
        next_aux, next_rep = self.advance(aux, rep, action, context)
        terms = self.reward(next_aux, next_rep, action, previous, phase, origin)
        ref_pos, ref_quat, _, _ = reference_bodies(self.reference, phase)
        done = termination_probability(
            next_aux[..., :3], next_aux[..., 3:7], ref_pos[:, self.anchor], ref_quat[:, self.anchor],
            self.cfg.anchor_pos_threshold, self.cfg.anchor_ori_threshold, self.cfg.termination_softness)
        values = torch.stack([terms[name] for name in REWARD_NAMES], -1)
        return next_aux, next_rep, terms['total'], done, values

    def _world_goal(self, phase, root_pos, root_quat, origin):
        """Critic target is the placed motion, expressed in the current trunk frame."""
        phase = phase.long()
        last = self.reference.last_frame_of(phase)
        offsets = torch.arange(self.cfg.goal_frames, device=phase.device) * self.cfg.goal_stride
        ids = torch.minimum(phase[:, None] + offsets, last[:, None])
        anchor = self.reference.root
        pos = place_points(self.reference.p[ids, anchor], origin)
        quat = place_quats(self.reference.r[ids, anchor], origin)
        world_goal, _actor = goal_pair(self.reference.q[ids], self.reference.dq[ids], root_pos, root_quat, pos, quat)
        return world_goal

    def improve(self, state, context, phase, previous, history, origin):
        if self._policy_captured is None:
            result = self._improve_body(state=state, context=context, phase=phase, previous=previous,
                                        history=history, origin=origin)
        else:
            result = self._policy_captured(state=state, context=context, phase=phase, previous=previous,
                                           history=history, origin=origin)
        self.updates += 1
        return result

    def _improve_body(self, state, context, phase, previous, history, origin):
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
        for _t in range(cfg.horizon):
            world_goal = self._world_goal(phase, aux[..., :3], aux[..., 3:7], origin)
            actor_goal = reference_actor_goal(self.reference, phase, cfg.goal_frames, cfg.goal_stride)
            action, entropy = self.actor.sample(history, actor_goal)
            next_aux, next_rep, reward, done, term_values = self.imagined_step(
                aux, rep, action, previous, context, phase, origin)
            term_total = term_total + term_values.detach().mean(0)
            discount = cfg.gamma ** len(rollout) * survival
            ret = ret + discount * reward
            entropy_return = entropy_return + discount * entropy
            rollout.append((self._critic_features(rep, world_goal, context), reward, done))
            survival = survival * (1 - done)
            last = self.reference.last_frame_of(phase)
            phase = torch.minimum(phase + 1, last)
            aux, rep, previous = next_aux, next_rep, action
            history = self._next_history(history, full_state(aux, rep), action, context)
        world_goal = self._world_goal(phase, aux[..., :3], aux[..., 3:7], origin)
        self.critic.requires_grad_(False)
        bootstrap = self.critic(self._critic_features(rep, world_goal, context)).clamp(max=self.value_max)
        ret = ret + cfg.gamma ** cfg.horizon * survival * bootstrap
        objective = ret + cfg.entropy_alpha * entropy_return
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
        usable = (flat_returns.shape[0] // cfg.critic_minibatches) * cfg.critic_minibatches
        order = torch.randperm(usable, device=flat_returns.device)
        self.critic.requires_grad_(True)
        value_loss = flat_returns.new_zeros(())
        splits = order.view(cfg.critic_minibatches, -1)
        for _epoch in range(cfg.critic_epochs):
            for index in splits:
                loss = (self.critic(flat_features[index]) - flat_returns[index]).square().mean()
                _step(self.critic_opt, loss, self.critic.parameters(), cfg.grad_norm)
                value_loss = value_loss + loss.detach()
        value_loss = value_loss / (cfg.critic_epochs * cfg.critic_minibatches)
        for parameter in self.dynamics.parameters():
            parameter.requires_grad_(True)
        term_total = term_total / cfg.horizon
        result = {'Policy/imagined_return': ret.detach().mean(), 'Policy/actor_grad_norm': actor_grad.detach(),
                  'Policy/entropy': entropy_return.detach().mean(), 'Policy/survival_at_horizon': survival.detach().mean(),
                  'Loss/value_function': value_loss}
        result.update({f'Imagined_Reward/{name}': value for name, value in zip(REWARD_NAMES, term_total)})
        return result
