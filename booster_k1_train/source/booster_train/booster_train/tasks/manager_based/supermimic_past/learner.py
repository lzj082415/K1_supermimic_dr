"""Official actor-critic imagination; world-model steps carry a fixed past latent."""
import torch
from booster_train.tasks.manager_based.supermimic_aligned.learner import Learner, _step
from booster_train.tasks.manager_based.supermimic_aligned.representation import (
    aux_state, goals_from_reference, integrate, represent, reference_bodies,
    termination_probability,
)
from booster_train.tasks.manager_based.supermimic_legacy.rewards import REWARD_NAMES


class PastLearner(Learner):
    def advance(self, aux, rep, action, context, past_latent):
        prediction = self.dynamics(rep, action, context, past_latent)
        return integrate(aux, rep, prediction, self.cfg.dt, self.coeff)

    def _model_step(self, aux, rep, action, context, past_latent):
        return self.advance(aux, rep, action, context, past_latent)

    def _imagined_step(self, aux, rep, action, previous, context, phase, past_latent):
        next_aux, next_rep = self.advance(aux, rep, action, context, past_latent)
        terms = self.reward(next_aux, next_rep, action, previous, phase)
        ref_pos, ref_quat, _, _ = reference_bodies(self.reference, phase)
        done = termination_probability(
            next_aux[..., :3], next_aux[..., 3:7], ref_pos[:, self.anchor], ref_quat[:, self.anchor],
            self.cfg.anchor_pos_threshold, self.cfg.anchor_ori_threshold, self.cfg.termination_softness)
        values = torch.stack([terms[name] for name in REWARD_NAMES], -1)
        return next_aux, next_rep, terms['total'], done, values

    def fit_world(self, states, actions, context, past):
        self.dynamics.train()
        rep = represent(states)
        aux = aux_state(states)
        past_latent = self.dynamics.encode_past(past)
        current_rep, current_aux = rep[:, 0], aux[:, 0]
        predicted_rep, predicted_aux = [], []
        for index in range(actions.shape[1] - 1):
            current_aux, current_rep = self.model_step(
                current_aux, current_rep, actions[:, index], context, past_latent)
            predicted_aux.append(current_aux)
            predicted_rep.append(current_rep)
        loss = self.bryson_loss(
            torch.stack(predicted_aux, 1), torch.stack(predicted_rep, 1), aux[:, 1:], rep[:, 1:])
        grad = _step(self.world_opt, loss, self.dynamics.parameters(), self.cfg.grad_norm)
        self.updates += 1
        return {'Loss/state': loss.detach(), 'Loss/world_grad_norm': grad.detach()}

    def improve(self, state, context, phase, previous, past):
        cfg = self.cfg
        self.actor.train()
        self.dynamics.train()
        for parameter in self.dynamics.parameters():
            parameter.requires_grad_(False)
        aux, rep = aux_state(state), represent(state)
        # Encode once from the real past window. Imagined frames keep this
        # latent fixed and only update the physical state, matching the
        # official policy/critic interfaces.
        with torch.no_grad():
            past_latent = self.dynamics.encode_past(past)
        ret = state.new_zeros(state.shape[0])
        entropy_return = torch.zeros_like(ret)
        survival = torch.ones_like(ret)
        term_total = state.new_zeros(len(REWARD_NAMES))
        rollout = []
        for t in range(cfg.horizon):
            world_goal, actor_goal = goals_from_reference(
                self.reference, phase, aux[..., :3], aux[..., 3:7], cfg.goal_frames, cfg.goal_stride)
            history = self._actor_history(rep, previous)
            if cfg.stochastic_policy:
                action, entropy = self.actor.sample(history, actor_goal)
            else:
                action, entropy = self.actor(history, actor_goal), ret.new_zeros(ret.shape)
            next_aux, next_rep, reward, done, term_values = self.imagined_step(
                aux, rep, action, previous, context, phase, past_latent)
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
        for _ in range(cfg.critic_epochs):
            for index in splits:
                loss = (self.critic(flat_features[index]) - flat_returns[index]).square().mean()
                _step(self.critic_opt, loss, self.critic.parameters(), cfg.grad_norm)
                value_loss = value_loss + loss.detach()
        value_loss = value_loss / (cfg.critic_epochs * cfg.critic_minibatches)
        for parameter in self.dynamics.parameters():
            parameter.requires_grad_(True)
        self.updates += 1
        term_total = term_total / cfg.horizon
        result = {'Policy/imagined_return': ret.detach().mean(), 'Policy/actor_grad_norm': actor_grad.detach(),
                  'Policy/entropy': entropy_return.detach().mean(), 'Policy/survival_at_horizon': survival.detach().mean(),
                  'Loss/value_function': value_loss}
        result.update({f'Imagined_Reward/{name}': value for name, value in zip(REWARD_NAMES, term_total)})
        return result
