"""DR config (LAFAN1 deploy pack) with a 2-token attention world model.

Deriving from ``DrCfg`` and not from ``AlignedCfg`` is deliberate: the baseline
this variant is compared with is the DR arm
(``Booster-K1-MultiMotion-SuperMimicDr-v0``) and the push/DR/observation-noise
plumbing is read off the cfg by ``DrRunner`` and the DR entry point.  The only
fields added are the block dimensions and the supplementary fixed-horizon
metric, which the aligned runner reads with ``getattr(cfg, ..., 0)`` but
``DrCfg`` does not declare -- leaving it at 0 makes the runner call
``_fixed_horizon_tail`` with a zero-length buffer and index into it.
"""
from dataclasses import dataclass

from booster_train.tasks.manager_based.supermimic_dr.config import DrCfg


@dataclass
class WmAttnCfg(DrCfg):
    # Token width.  Measured fit_world+rollout at production shapes puts
    # d512/24-token at ~19 h for 20k iterations and d256/13-token at ~4.3 h.
    wm_d_model: int = 256
    wm_n_heads: int = 8
    wm_ff_mult: int = 4
    # 'joint' = one token per joint group (JointTokenDynamics); 'two' = the
    # earlier 2-token state/command block (AttnDynamics), kept for ablation.
    wm_arch: str = 'joint'
    # One block: two measured 1.24 s/step (6.9 h) at the 13x256 config; one
    # block halves the attention work and still lets every joint group attend
    # to every other, which is the point of tokenising per group.
    wm_layers: int = 1
    # Joints that share one token.  None = one token per joint (24 for K1).
    # Each group is same-size; groups keep the joints that move together, so
    # attention still spans groups while the T^2 term drops.
    wm_joint_groups: str | None = 'pair'
    # Recompute each block in backward.  Measured at the production 4096x32
    # rollout: off = 35.0 GiB peak (OOM), on = 5.9 GiB.  It costs ~40% of
    # fit_world but the card does not hold the graph without it.
    wm_checkpoint: bool = True
    # 'two': 'state' reads the state token, 'both' mean-pools both.
    # 'joint': 'body_joints' = [body token | mean joint tokens], 'mean' = all.
    wm_read: str = 'body_joints'
    # Compile AttnDynamics.forward alone instead of the fused imagined-step
    # graph; see train.py.  Falls back to the aligned eager path when
    # compile_mode is None.
    wm_compile_self: bool = False
    # Serve the per-step reference lookups (goals, reward bodies) from a
    # per-rollout cache.  Same numbers, see wmattn/cache.py.
    wm_fast_step: bool = False
    # Supplementary metric only; Train/episode_norm_return is unaffected.
    # Defaults to 40 steps (0.8 s) because 0 is not a no-op: the aligned runner
    # still calls ``_fixed_horizon_tail`` and indexes a zero-length buffer.
    fixed_horizon: int = 40
    fixed_horizon_discount: bool = False
    # Foot friction range: the DR pack's documented range (events.py default),
    # wider than DrCfg's (0.5, 0.8).  Comparison vs arm B must use the same
    # range there, otherwise the two curves see different physics.
    friction_range: tuple = (0.3, 0.8)

    _CACHE_HOOKS = True

    def validate(self):
        super().validate()
        if self.wm_d_model < 1 or self.wm_n_heads < 1:
            raise ValueError('wm_d_model / wm_n_heads must be positive')
        if self.wm_d_model % self.wm_n_heads:
            raise ValueError('wm_d_model must be divisible by wm_n_heads')
        if self.wm_ff_mult < 1:
            raise ValueError('wm_ff_mult must be >= 1')
        if self.wm_fast_step and not self._CACHE_HOOKS:
            raise ValueError('wm_fast_step needs the cached reference hooks in '
                             'the learner; the aligned learner.py is missing them')
        if self.wm_arch not in ('joint', 'two'):
            raise ValueError("wm_arch must be 'joint' or 'two'")
        if self.wm_layers < 1:
            raise ValueError('wm_layers must be >= 1 (the two-token block is 1)')
        allowed = ('state', 'both') if self.wm_arch == 'two' else ('body_joints', 'mean')
        if self.wm_read not in allowed:
            raise ValueError(f'wm_read must be one of {allowed} for wm_arch={self.wm_arch}')
        if self.wm_joint_groups not in (None, 'joint', 'pair'):
            raise ValueError("wm_joint_groups must be None, 'joint' or 'pair'")
        if int(self.fixed_horizon) < 0:
            raise ValueError('fixed_horizon must be nonnegative')

    def smoke(self, policy_batch_size=4):
        self = super().smoke(policy_batch_size)
        self.wm_d_model = 32
        self.wm_n_heads = 4
        self.wm_ff_mult = 2
        return self
