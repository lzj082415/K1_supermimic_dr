"""Phase L1 fixed-target environments for stable long-range skill expansion.

These tasks deliberately leave PPO, observations, the qualified jump tracker,
and the landing/recovery definitions unchanged. They form a checkpoint-gated
bridge from the validated 5 cm policy to 20 cm before any 30--50 cm attempt.
"""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from booster_train.tasks.manager_based.beyond_mimic.mdp.goal_curriculum_core import RESET_PHASE_NAMES
from booster_train.tasks.manager_based.beyond_mimic.mdp.goal_landing_rewards import (
    phase_aware_target_distance_reward,
)
from booster_train.tasks.manager_based.beyond_mimic.mdp.goal_rewards import GoalRewardLogger

from .goal_curriculum_env_cfg import GoalDistance005RewardsCfg, K1GoalDistance005EnvCfg


_OUTCOME = "jump_outcome_metrics"
_MOTION = "motion"
_TARGET = "target_jump_distance"


@configclass
class LongRangeBridgeRewardsCfg(GoalDistance005RewardsCfg):
    """Existing landing-distance objective with bridge-scale signal strength."""

    task_distance = RewTerm(
        func=phase_aware_target_distance_reward,
        weight=8.0,
        params={
            "outcome_term_name": _OUTCOME,
            "motion_command_name": _MOTION,
            "target_command_name": _TARGET,
            "standing_phase_id": len(RESET_PHASE_NAMES) - 1,
            "sigma_distance": 0.06,
        },
    )
    phase8_goal_logger = RewTerm(
        func=GoalRewardLogger,
        weight=1.0,
        params={
            "outcome_term_name": _OUTCOME,
            "command_name": _TARGET,
            "distance_tolerance": 0.02,
            "lateral_tolerance": 0.10,
            "target_buckets": (0.075,),
            "component_terms": {
                "task_takeoff": "task_takeoff",
                "task_distance": "task_distance",
                "landing_first_contact": "landing_first_contact",
                "landing_recovery_dense": "landing_recovery_dense",
                "task_stable": "task_stable",
                "task_fall": "task_fall",
            },
            "category_terms": {
                "task": ("task_takeoff", "task_distance"),
                "landing": (
                    "landing_first_contact",
                    "landing_recovery_dense",
                    "task_stable",
                ),
                "safety": ("task_fall",),
            },
        },
    )


class _LongRangeBridgeBaseEnvCfg(K1GoalDistance005EnvCfg):
    rewards: LongRangeBridgeRewardsCfg = LongRangeBridgeRewardsCfg()
    target_distance_m = 0.075

    def __post_init__(self):
        super().__post_init__()
        target = float(self.target_distance_m)
        self.commands.target_jump_distance.fixed_target_distance = target
        self.rewards.phase8_goal_logger.params["target_buckets"] = (target,)


class _LongRangeBridgeEvalMixin:
    """Make a bridge task a deterministic, standing-only evaluation."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.fixed_reset_phase_id = len(RESET_PHASE_NAMES) - 1
        self.commands.motion.fixed_reset_phase_probabilities = None
        for actuator in self.scene.robot.actuators.values():
            if hasattr(actuator, "min_delay"):
                actuator.min_delay = 0
                actuator.max_delay = 0
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None


@configclass
class K1LongRange0075EnvCfg(_LongRangeBridgeBaseEnvCfg):
    target_distance_m = 0.075


@configclass
class K1LongRange0075EvalEnvCfg(_LongRangeBridgeEvalMixin, K1LongRange0075EnvCfg):
    pass


@configclass
class K1LongRange0100EnvCfg(_LongRangeBridgeBaseEnvCfg):
    target_distance_m = 0.10


@configclass
class K1LongRange0100EvalEnvCfg(_LongRangeBridgeEvalMixin, K1LongRange0100EnvCfg):
    pass


@configclass
class K1LongRange0125EnvCfg(_LongRangeBridgeBaseEnvCfg):
    target_distance_m = 0.125


@configclass
class K1LongRange0125EvalEnvCfg(_LongRangeBridgeEvalMixin, K1LongRange0125EnvCfg):
    pass


@configclass
class K1LongRange0150EnvCfg(_LongRangeBridgeBaseEnvCfg):
    target_distance_m = 0.15


@configclass
class K1LongRange0150EvalEnvCfg(_LongRangeBridgeEvalMixin, K1LongRange0150EnvCfg):
    pass


@configclass
class K1LongRange0200EnvCfg(_LongRangeBridgeBaseEnvCfg):
    target_distance_m = 0.20


@configclass
class K1LongRange0200EvalEnvCfg(_LongRangeBridgeEvalMixin, K1LongRange0200EnvCfg):
    pass
