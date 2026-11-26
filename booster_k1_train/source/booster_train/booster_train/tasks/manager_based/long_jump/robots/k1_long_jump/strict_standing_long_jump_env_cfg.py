"""Rules-compliant 0.00--1.50 m standing-long-jump curriculum stages."""

from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import booster_train.tasks.manager_based.beyond_mimic.mdp as mdp

from .goal_curriculum_env_cfg import GoalDistance005RewardsCfg, GoalTerminationsCfg
from .long_range_env_cfg import K1LongRange0200EnvCfg, _LongRangeBridgeEvalMixin


_OUTCOME = "jump_outcome_metrics"
_STRICT = "strict_standing_long_jump"
_TARGET = "target_jump_distance"


@configclass
class StrictStandingLongJumpTerminationsCfg(GoalTerminationsCfg):
    """Physical failures plus a success/standing-jump-rule terminal."""

    strict_standing_long_jump = DoneTerm(
        func=mdp.StrictStandingLongJumpTracker,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "feet_sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["left_foot_link", "right_foot_link"]
            ),
            "outcome_term_name": _OUTCOME,
            "feet_force_threshold": 1.0,
            # K1 collision proxy from K1_22dof.xml: box center x=0.026,
            # half-length=0.09 -> local front/rear edges +0.116/-0.064 m.
            "foot_front_offset": 0.116,
            "foot_rear_offset": -0.064,
            # 25 control steps = 0.5 s at the current 50 Hz policy rate.
            "pre_jump_hold_steps": 25,
            "max_hold_linear_speed": 0.20,
            "max_hold_angular_speed": 1.0,
            "max_hold_orientation_error": 0.12,
            "max_hold_joint_error": 0.12,
            "landing_debounce_steps": 3,
            "stable_hold_steps": 50,
            "max_landing_contact_gap_steps": 4,
            "max_post_landing_contact_loss_steps": 2,
            "max_landing_fore_aft_separation": 0.12,
            "max_landing_stance_width_error": 0.08,
            "max_foot_slip": 0.06,
            "max_recovery_joint_error": 0.22,
            "max_recovery_root_height_error": 0.08,
            "max_recovery_orientation_error": 0.20,
            "max_recovery_vertical_speed": 0.30,
            "max_recovery_horizontal_speed": 0.25,
            "max_recovery_angular_speed": 0.75,
        },
    )


@configclass
class StrictStandingLongJumpRewardsCfg(GoalDistance005RewardsCfg):
    """Reward full standing-long-jump sequence, not a transient root displacement."""

    strict_pose_hold = RewTerm(
        func=mdp.strict_pre_jump_pose_hold_reward,
        weight=2.0,
        params={"strict_term_name": _STRICT},
    )
    strict_hold_complete = RewTerm(
        func=mdp.strict_pre_jump_hold_complete_reward,
        weight=5.0,
        params={"strict_term_name": _STRICT},
    )
    strict_takeoff = RewTerm(
        func=mdp.strict_takeoff_event_reward,
        weight=15.0,
        params={"strict_term_name": _STRICT},
    )
    strict_landing = RewTerm(
        func=mdp.strict_landing_event_reward,
        weight=12.0,
        params={"strict_term_name": _STRICT},
    )
    strict_recovery = RewTerm(
        func=mdp.strict_recovery_pose_reward,
        weight=8.0,
        params={
            "strict_term_name": _STRICT,
            "joint_sigma": 0.22,
            "height_sigma": 0.08,
            "orientation_sigma": 0.20,
            "linear_speed_sigma": 0.35,
            "angular_speed_sigma": 0.75,
        },
    )
    strict_stable = RewTerm(
        func=mdp.strict_stable_landing_reward,
        weight=30.0,
        params={"strict_term_name": _STRICT},
    )
    strict_distance = RewTerm(
        func=mdp.strict_target_distance_reward,
        weight=20.0,
        params={
            "strict_term_name": _STRICT,
            "target_command_name": _TARGET,
            "sigma_distance": 0.05,
        },
    )
    strict_lateral = RewTerm(
        func=mdp.strict_lateral_landing_penalty,
        weight=-3.0,
        params={"strict_term_name": _STRICT, "lateral_scale": 0.08},
    )
    strict_rule_violation = RewTerm(
        func=mdp.strict_rule_violation_penalty,
        weight=-30.0,
        params={"strict_term_name": _STRICT},
    )


class _StrictStandingLongJumpBaseEnvCfg(K1LongRange0200EnvCfg):
    rewards: StrictStandingLongJumpRewardsCfg = StrictStandingLongJumpRewardsCfg()
    terminations: StrictStandingLongJumpTerminationsCfg = StrictStandingLongJumpTerminationsCfg()
    target_distance_m = 0.0

    def __post_init__(self):
        super().__post_init__()
        target = float(self.target_distance_m)
        self.commands.target_jump_distance.fixed_target_distance = target
        self.commands.target_jump_distance.max_target_distance = 1.50
        self.commands.target_jump_distance.distance_scale = 1.50
        self.commands.motion.class_type = mdp.StrictStandingMotionCommand
        self.commands.motion.fixed_reset_phase_id = 6
        self.commands.motion.fixed_reset_phase_probabilities = None
        self.episode_length_s = 5.0
        self.actions.joint_pos.class_type = mdp.InitialPoseHoldJointPositionAction
        self.actions.joint_pos.initial_pose_hold_steps = 60
        # The strict task is standing-only. Landing bootstrap cannot satisfy the
        # mandatory initial hold and is intentionally disabled.
        self.curriculum = None
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None
        for actuator in self.scene.robot.actuators.values():
            if hasattr(actuator, "min_delay"):
                actuator.min_delay = 0
                actuator.max_delay = 0

        # Remove old root-displacement and latched-landing rewards.  Keep only
        # squat/push shaping, physical safety, and the strict sequence above.
        for name in (
            "task_takeoff",
            "task_distance",
            "task_lateral",
            "landing_preposture",
            "landing_first_contact",
            "landing_impact",
            "landing_recovery",
            "landing_recovery_dense",
            "landing_nonfoot_contact",
            "task_stable",
            "phase8_goal_logger",
            "curriculum_reward_logger",
        ):
            if hasattr(self.rewards, name):
                setattr(self.rewards, name, None)
        # Non-foot contact is an immediate physical failure and is more severe
        # than a form violation such as an early movement or split landing.
        self.rewards.task_fall.weight = -40.0


class _StrictStandingLongJumpEvalMixin(_LongRangeBridgeEvalMixin):
    pass


STRICT_TARGET_MM = tuple(range(0, 1501, 50))


def _make_configs(target_mm: int) -> None:
    suffix = f"{target_mm:04d}"
    target_m = target_mm / 1000.0
    train_name = f"K1StrictStandingLongJump{suffix}EnvCfg"
    eval_name = f"K1StrictStandingLongJump{suffix}EvalEnvCfg"
    train_cls = configclass(
        type(
            train_name,
            (_StrictStandingLongJumpBaseEnvCfg,),
            {"__module__": __name__, "target_distance_m": target_m},
        )
    )
    eval_cls = configclass(
        type(
            eval_name,
            (_StrictStandingLongJumpEvalMixin, train_cls),
            {"__module__": __name__},
        )
    )
    globals()[train_name] = train_cls
    globals()[eval_name] = eval_cls


for _target_mm in STRICT_TARGET_MM:
    _make_configs(_target_mm)

del _target_mm
