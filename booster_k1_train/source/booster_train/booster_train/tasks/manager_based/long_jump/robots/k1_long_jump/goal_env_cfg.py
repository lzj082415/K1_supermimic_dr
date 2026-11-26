"""Independent goal-conditioned PPO environments for K1 standing long jump."""

from __future__ import annotations

from isaaclab.managers import ObservationGroupCfg as ObsGroup
from isaaclab.managers import ObservationTermCfg as ObsTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.managers import TerminationTermCfg as DoneTerm
from isaaclab.utils import configclass

import booster_train.tasks.manager_based.beyond_mimic.mdp as mdp
from booster_train.tasks.manager_based.beyond_mimic.mdp.goal_commands import (
    TargetJumpDistanceCommandCfg,
    normalized_target_jump_distance,
)
from booster_train.tasks.manager_based.beyond_mimic.mdp.goal_rewards import (
    FallEventPenalty,
    GoalRewardLogger,
    LandingVelocityPenalty,
    LateralLandingPenalty,
    StableLandingReward,
    TakeoffEventReward,
    TargetLandingDistanceReward,
)
from booster_train.tasks.manager_based.beyond_mimic.robots.k1.long_jump.env_cfg import (
    RoughWoStateEstimationEnvCfg,
)
from booster_train.tasks.manager_based.beyond_mimic.robots.k1.long_jump.tracking_env_cfg import (
    CommandsCfg as ReferenceCommandsCfg,
    ObservationsCfg as ReferenceObservationsCfg,
    RewardsCfg as ReferenceRewardsCfg,
)


_OUTCOME_TERM = "jump_outcome_metrics"
_TARGET_COMMAND = "target_jump_distance"


@configclass
class GoalCommandsCfg(ReferenceCommandsCfg):
    target_jump_distance = TargetJumpDistanceCommandCfg(
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=False,
        fixed_target_distance=0.0,
        min_target_distance=0.0,
        max_target_distance=0.30,
        distance_scale=0.30,
    )


@configclass
class GoalObservationsCfg(ReferenceObservationsCfg):
    @configclass
    class PolicyCfg(ReferenceObservationsCfg.PolicyCfg):
        target_distance = ObsTerm(
            func=normalized_target_jump_distance,
            params={"command_name": _TARGET_COMMAND},
        )

        def __post_init__(self):
            super().__post_init__()

    @configclass
    class PrivilegedCfg(ReferenceObservationsCfg.PrivilegedCfg):
        target_distance = ObsTerm(
            func=normalized_target_jump_distance,
            params={"command_name": _TARGET_COMMAND},
        )

    policy: PolicyCfg = PolicyCfg()
    critic: PrivilegedCfg = PrivilegedCfg()


@configclass
class GoalRewardsCfg(ReferenceRewardsCfg):
    task_takeoff = RewTerm(
        func=TakeoffEventReward,
        weight=2.0,
        params={"outcome_term_name": _OUTCOME_TERM},
    )
    task_distance = RewTerm(
        func=TargetLandingDistanceReward,
        weight=8.0,
        params={
            "outcome_term_name": _OUTCOME_TERM,
            "command_name": _TARGET_COMMAND,
            "sigma_distance": 0.12,
        },
    )
    task_lateral = RewTerm(
        func=LateralLandingPenalty,
        weight=-1.5,
        params={"outcome_term_name": _OUTCOME_TERM, "huber_beta": 0.10},
    )
    task_stable = RewTerm(
        func=StableLandingReward,
        weight=4.0,
        params={"outcome_term_name": _OUTCOME_TERM},
    )
    task_fall = RewTerm(
        func=FallEventPenalty,
        weight=-10.0,
        params={"outcome_term_name": _OUTCOME_TERM},
    )
    task_landing_velocity = RewTerm(
        func=LandingVelocityPenalty,
        weight=-1.0,
        params={
            "outcome_term_name": _OUTCOME_TERM,
            "vertical_huber_beta": 1.0,
            "horizontal_huber_beta": 1.0,
        },
    )
    # This must remain the final active reward term: it reads the current step's
    # already-computed components and always returns zero.
    goal_reward_logger = RewTerm(
        func=GoalRewardLogger,
        weight=1.0,
        params={
            "outcome_term_name": _OUTCOME_TERM,
            "command_name": _TARGET_COMMAND,
            "distance_tolerance": 0.08,
            "lateral_tolerance": 0.10,
            "target_buckets": (0.0, 0.15, 0.30),
            "component_terms": {
                "task_takeoff": "task_takeoff",
                "task_distance": "task_distance",
                "task_lateral": "task_lateral",
                "task_stable": "task_stable",
                "task_fall": "task_fall",
                "task_landing_velocity": "task_landing_velocity",
            },
            "category_terms": {
                "style": ("motion_body_ori", "motion_trunk_ori", "motion_foot_ori", "mirror_leg"),
                "task": (
                    "task_takeoff",
                    "task_distance",
                    "task_lateral",
                    "task_stable",
                    "task_fall",
                    "task_landing_velocity",
                    "feet_air_time",
                ),
                "safety": ("joint_limit", "undesired_contacts", "upright_posture", "action_rate_l2", "alive"),
            },
        },
    )


@configclass
class GoalTerminationsCfg:
    """Goal-independent physical terminations; tracker remains the sole outcome detector."""

    time_out = DoneTerm(func=mdp.time_out, time_out=True)
    bad_orientation = DoneTerm(
        func=mdp.bad_orientation,
        params={"asset_cfg": SceneEntityCfg("robot"), "limit_angle": 1.0},
    )
    trunk_contact_fall = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg("contact_forces", body_names=["Trunk"]),
            "threshold": 10.0,
        },
    )
    # Any ground contact outside the two feet is a physical fall.
    nonfoot_contact_fall = DoneTerm(
        func=mdp.illegal_contact,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=[r"^(?!left_foot_link$)(?!right_foot_link$).+$"]
            ),
            "threshold": 10.0,
        },
    )
    # Keep this last so it can consume the current step's physical termination reasons.
    jump_outcome_metrics = DoneTerm(
        func=mdp.JumpOutcomeTracker,
        params={
            "asset_cfg": SceneEntityCfg("robot"),
            "feet_sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["left_foot_link", "right_foot_link"]
            ),
            "trunk_sensor_cfg": SceneEntityCfg("contact_forces", body_names=["Trunk"]),
            "command_name": "motion",
            "invalid_contact_sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=[r"^(?!left_foot_link$)(?!right_foot_link$).+$"]
            ),
            "feet_force_threshold": 1.0,
            "trunk_force_threshold": 10.0,
            "takeoff_debounce_steps": 3,
            "min_takeoff_vertical_velocity": 0.3,
            "min_com_height_gain": 0.05,
            "min_foot_clearance": 0.03,
            "pre_takeoff_window_steps": 10,
            # Logging-only reset subsets used by the strict v3 baseline.
            "bootstrap_phase_id": 0,
            "standing_phase_id": 6,
            "invalid_contact_force_threshold": 10.0,
            "landing_debounce_steps": 3,
            "stability_window_steps": 25,
            "max_landing_vertical_speed": 1.0,
            "max_landing_horizontal_speed": 1.0,
            "max_landing_orientation_error": 0.35,
            "history_length": 16,
            "min_stable_root_height": 0.45,
            "fall_termination_terms": ("bad_orientation", "trunk_contact_fall", "nonfoot_contact_fall"),
        },
    )


@configclass
class K1GoalLongJumpEnvCfg(RoughWoStateEstimationEnvCfg):
    """Traditional PPO baseline conditioned on a fixed target landing distance."""

    commands: GoalCommandsCfg = GoalCommandsCfg()
    observations: GoalObservationsCfg = GoalObservationsCfg()
    rewards: GoalRewardsCfg = GoalRewardsCfg()
    terminations: GoalTerminationsCfg = GoalTerminationsCfg()

    def __post_init__(self):
        super().__post_init__()

        # Start every episode at reference frame zero. End before the 199-frame
        # motion clip wraps, which prevents a mid-episode MotionCommand teleport.
        self.commands.motion.play = True
        self.episode_length_s = 3.8
        self.commands.motion.debug_vis = False
        self.scene.contact_forces.debug_vis = False

        # Conflicting world-position / world-velocity imitation is disabled.
        for name in (
            "motion_global_anchor_pos",
            "motion_global_anchor_ori",
            "motion_body_pos",
            "motion_body_lin_vel",
            "motion_body_ang_vel",
            "motion_foot_pos",
            "motion_hand_pos",
            "motion_hand_ori",
            "motion_trunk_pos",
            "motion_trunk_ang_vel",
            "long_jump_distance",
        ):
            getattr(self.rewards, name).weight = 0.0

        # Weak pose/style prior only; all values live in config, not reward code.
        self.rewards.motion_body_ori.weight = 0.3
        self.rewards.motion_trunk_ori.weight = 0.5
        self.rewards.motion_foot_ori.weight = 0.1
        self.rewards.mirror_leg.weight = 1.0

        # Safety and regularization for the first fixed-target baseline.
        self.rewards.joint_limit.weight = -10.0
        self.rewards.undesired_contacts.weight = -10.0
        self.rewards.upright_posture.weight = 3.0
        self.rewards.action_rate_l2.weight = -0.3
        self.rewards.alive.weight = 0.5
        self.rewards.feet_air_time.weight = 1.0
        self.rewards.takeoff_velocity.weight = 0.0
        self.rewards.feet_landing_stability.weight = 0.0

        # Goal PPO has no predictor observations or outcome-head supervision.
        self.observations.predict_state = None
        self.observations.outcome_flags = None


@configclass
class K1GoalLongJump015EnvCfg(K1GoalLongJumpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.target_jump_distance.fixed_target_distance = 0.15


@configclass
class K1GoalLongJump030EnvCfg(K1GoalLongJumpEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.target_jump_distance.fixed_target_distance = 0.30
