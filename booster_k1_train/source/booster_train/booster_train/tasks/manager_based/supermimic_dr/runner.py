"""Aligned runner with encoder bias + IMU/joint noise on proprio."""
import torch
from booster_train.tasks.manager_based.supermimic_aligned.representation import (
    actor_observation, represent,
)
from booster_train.tasks.manager_based.supermimic_aligned.runner import AlignedRunner
from .context import normalize_context as normalize_dr_context
from .noise import add_proprio_noise, apply_encoder_bias, proprio_noise_half


class DrRunner(AlignedRunner):
    def __init__(self, env, cfg, output):
        super().__init__(env, cfg, output)
        joints = env.scene['robot'].num_joints
        self.noise_half = proprio_noise_half(joints, device=self.device)
        self._install_noisy_actor_history()

    def _normalize_context(self, context):
        return normalize_dr_context(context)

    def _frame(self, rep, previous, context):
        obs = actor_observation(rep, previous, self.default_q, self.cfg.actor_obs)
        if self.cfg.actor_obs == 'proprio' and context is not None:
            joints = previous.shape[-1]
            obs = apply_encoder_bias(obs, context, joints)
            if self.cfg.observation_noise and not self.env.cfg.evaluation:
                obs = add_proprio_noise(obs, self.noise_half)
        return obs

    def _install_noisy_actor_history(self):
        runner = self
        learner = self.learner

        def learner_history(rep, previous):
            # rho probes set _rollout_context to their own subset rows so the
            # encoder bias matches the probe batch; the policy update itself
            # uses the full-batch _obs_context.
            context = getattr(learner, '_rollout_context', None)
            if context is None:
                context = getattr(learner, '_obs_context', None)
            return runner._frame(rep, previous, context)[:, None]

        learner._actor_history = learner_history
        original_improve = learner.improve

        def improve(state, context, phase, previous, is_weight=None, **kwargs):
            learner._obs_context = runner._imagined_context(context)
            try:
                return original_improve(state, context, phase, previous, is_weight=is_weight, **kwargs)
            finally:
                learner._obs_context = None

        learner.improve = improve

    def _imagined_context(self, context):
        return context

    def _actor_history(self, state, previous):
        context = self.env._sm_context
        return self._frame(represent(state), previous, context)[:, None]

    def _refresh_norms(self, state, action, actor_goal, previous):
        # Match parent, but obs_norm must see the noisy/biased proprio frame.
        modules = (self.dynamics, self.actor)
        for module in modules:
            module.train()
        self.dynamics.state_norm.update(represent(state))
        self.dynamics.action_norm.update(self.dynamics.proc(action))
        self.actor.obs_norm.update(self._actor_history(state, previous)[:, 0])
        self.actor.goal_norm.update(actor_goal)
        for module in modules:
            module.eval()
