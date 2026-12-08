"""DR runner with the world model swapped for AttnDynamics.

The training recipe has to sit on the deploy pack, because that is what the
aligned baselines use: LAFAN1 physics DR + trunk pushes, encoder bias, IMU/joint
proprio noise, deterministic policy + 0.1 execution noise, delay 20-40 ms.  All
of that lives in ``DrRunner``, so this class derives from it and changes exactly
one thing -- the world-model module built in ``AlignedRunner.__init__``.

``DrRunner.__init__`` calls ``super().__init__`` *before* installing the noisy
actor history, so the world model is already in place when the proxied
``learner._actor_history`` starts using ``self.dynamics``.
"""
import torch

from booster_train.tasks.manager_based.supermimic_aligned.representation import represent
from booster_train.tasks.manager_based.supermimic_dr.runner import DrRunner

from .cache import RolloutCache
from .models import AttnDynamics, JointTokenDynamics


class WmAttnRunner(DrRunner):
    def __init__(self, env, cfg, output):
        super().__init__(env, cfg, output)
        if getattr(cfg, 'wm_fast_step', False):
            self.rollout_cache = RolloutCache(self.learner).install()

    def _refresh_norms(self, state, action, actor_goal, previous):
        super()._refresh_norms(state, action, actor_goal, previous)
        joint_norm = getattr(self.dynamics, 'joint_norm', None)
        if joint_norm is None or getattr(self, '_calibrating', False):
            return
        self.dynamics.train()
        joint_norm.update(self.dynamics.joint_features(represent(state), action))
        self.dynamics.eval()

    @staticmethod
    def _joint_groups(env, joints, spec):
        """Resolve ``wm_joint_groups`` against the action manager's joint order.

        'pair' pairs every left joint with its right twin, which keeps the
        inter-limb coupling (left hip vs right hip, hip vs knee) that one
        token per joint exposed and that a single command vector lost.
        """
        if spec in (None, 'joint'):
            return None
        names = list(env.action_manager.get_term('joint_pos')._joint_names)
        if len(names) != joints:
            raise ValueError(f'{len(names)} action joints but model expects {joints}')
        # Bucket by limb, same limb on both sides in one bucket, then pair
        # within a bucket.  Grouping strictly by mirror twin first would leave
        # the two shoulder-pitch joints homeless once their rolls were taken.
        buckets = {}
        for i, name in enumerate(names):
            buckets.setdefault(WmAttnRunner._limb(name), []).append(i)
        groups = []
        for indices in buckets.values():
            if len(indices) % 2:
                raise ValueError(
                    f'limb bucket {names[indices[0]]} has an odd joint count')
            for a, b in zip(indices[::2], indices[1::2]):
                groups.append([a, b])
        return groups

    @staticmethod
    def _limb(name):
        """Limb a joint belongs to; L/R and the stray 'A' prefix are folded."""
        if name.startswith('A') and ('Left_' in name or 'Right_' in name):
            name = name[1:]
        for side in ('Left_', 'Right_'):
            if name.startswith(side):
                name = name[len(side):]
                break
        if 'Head' in name:
            return 'head'
        for part in ('Shoulder', 'Elbow', 'Hip', 'Knee', 'Ankle'):
            if name.startswith(part):
                return part
        return name

    def _build_dynamics(self, env, cfg, joints, scale, offset):
        context_dim = env._sm_context.shape[-1]
        if getattr(cfg, 'wm_arch', 'joint') == 'joint':
            module = JointTokenDynamics(
                joints, context_dim, d_model=cfg.wm_d_model, n_heads=cfg.wm_n_heads,
                ff_mult=cfg.wm_ff_mult, n_layers=cfg.wm_layers, read=cfg.wm_read,
                action_scale=scale.detach().float().reshape(-1),
                action_offset=offset.detach().float().reshape(-1),
                checkpoint=getattr(cfg, 'wm_checkpoint', True),
                joint_groups=self._joint_groups(env, joints, cfg.wm_joint_groups))
        else:
            module = AttnDynamics(joints, context_dim, d_model=cfg.wm_d_model,
                                  n_heads=cfg.wm_n_heads, ff_mult=cfg.wm_ff_mult,
                                  read=cfg.wm_read)
        # Copy both: the pose features need the scale/offset in the model itself.
        module.action_scale.copy_(scale.detach().float().reshape(-1))
        module.action_offset.copy_(offset.detach().float().reshape(-1))
        if hasattr(module, 'q0'):
            module.q0.copy_(-module.action_offset / module.action_scale.clamp_min(1e-8))
        if getattr(cfg, 'wm_compile_self', False) and torch.device(env.device).type == 'cuda':
            mode = None if cfg.compile_mode in (None, 'default') else cfg.compile_mode
            module.compile_dynamic(mode)
        return module
