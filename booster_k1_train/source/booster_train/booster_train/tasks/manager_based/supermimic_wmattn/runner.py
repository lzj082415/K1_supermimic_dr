"""Aligned runner with the world model swapped for AttnDynamics.

Nothing downstream changes: ``Learner.fit_world`` still rolls the window open
loop through ``dynamics(rep, action, context)``, ``improve`` still backpropagates
through the imagined horizon, and the policy/critic stay the aligned ones.  Only
the module that predicts the state increment is different.
"""
from booster_train.tasks.manager_based.supermimic_aligned.runner import AlignedRunner

from .models import AttnDynamics


class WmAttnRunner(AlignedRunner):
    """Same runner, different ``Dynamics`` module.

    The base ``__init__`` picks ``Dynamics(joints, context_dim, cfg.dynamics_hidden,
    scale, offset)``; this subclass only substitutes the constructor, so every
    other line of the aligned runner (replay, logging keys, checkpoint fields,
    evaluate, calibrate) runs verbatim.
    """

    def _build_dynamics(self, env, cfg, joints, scale, offset):
        context_dim = env._sm_context.shape[-1]
        module = AttnDynamics(joints, context_dim, d_model=cfg.wm_d_model,
                              n_heads=cfg.wm_n_heads, ff_mult=cfg.wm_ff_mult,
                              read=cfg.wm_read)
        module.action_scale.copy_(scale.detach().float().reshape(-1))
        module.action_offset.copy_(offset.detach().float().reshape(-1))
        return module
