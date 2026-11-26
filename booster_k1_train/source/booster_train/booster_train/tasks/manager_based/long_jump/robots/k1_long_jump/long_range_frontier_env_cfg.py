"""Phase L1 extension environments for the 0.25--1.50 m capability frontier.

Every task keeps the validated Phase L1 reward, observation, action, jump
detector, landing detector, and recovery definition.  Only the fixed physical
target distance changes in 5 cm increments.
"""

from isaaclab.utils import configclass

from .long_range_env_cfg import (
    K1LongRange0200EnvCfg,
    LongRangeBridgeRewardsCfg,
    _LongRangeBridgeEvalMixin,
)


FRONTIER_TARGET_MM = tuple(range(250, 1501, 50))


class _LongRangeFrontierBaseEnvCfg(K1LongRange0200EnvCfg):
    rewards: LongRangeBridgeRewardsCfg = LongRangeBridgeRewardsCfg()
    target_distance_m = 0.25

    def __post_init__(self):
        super().__post_init__()
        # Preserve the 0.80 m normalization used by all source checkpoints so
        # changing the target does not silently reinterpret their goal input.
        self.commands.target_jump_distance.max_target_distance = 1.50
        self.commands.target_jump_distance.distance_scale = 0.80


def _make_configs(target_mm: int) -> None:
    suffix = f"{target_mm:04d}"
    target_m = target_mm / 1000.0
    train_name = f"K1LongRange{suffix}EnvCfg"
    eval_name = f"K1LongRange{suffix}EvalEnvCfg"
    train_cls = configclass(
        type(
            train_name,
            (_LongRangeFrontierBaseEnvCfg,),
            {"__module__": __name__, "target_distance_m": target_m},
        )
    )
    eval_cls = configclass(
        type(
            eval_name,
            (_LongRangeBridgeEvalMixin, train_cls),
            {"__module__": __name__},
        )
    )
    globals()[train_name] = train_cls
    globals()[eval_name] = eval_cls


for _target_mm in FRONTIER_TARGET_MM:
    _make_configs(_target_mm)

del _target_mm

