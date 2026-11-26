"""Continuous landing-bootstrap to distance-curriculum task for Booster K1."""

from __future__ import annotations

import isaaclab.terrains as terrain_gen
from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.managers import EventTermCfg as EventTerm
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.managers import SceneEntityCfg
from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.utils import configclass

import booster_train.tasks.manager_based.beyond_mimic.mdp as mdp
from booster_train.tasks.manager_based.beyond_mimic.mdp.goal_commands import (
    CurriculumTargetJumpDistanceCommandCfg,
    GoalCurriculumMotionCommandCfg,
    TargetJumpDistanceCommandCfg,
    UniformTargetJumpDistanceCommandCfg,
)
from booster_train.tasks.manager_based.beyond_mimic.mdp.goal_curriculum import GoalCurriculumController
from booster_train.tasks.manager_based.beyond_mimic.mdp.goal_curriculum_core import (
    RESET_PHASE_FRAMES,
    RESET_PHASE_NAMES,
)
from booster_train.tasks.manager_based.beyond_mimic.mdp.goal_landing_rewards import (
    fall_event_penalty,
    first_feet_contact_reward,
    impact_quality_reward,
    lateral_landing_penalty,
    phase_aware_takeoff_event_reward,
    phase_aware_target_distance_reward,
    post_contact_recovery_reward,
    prelanding_posture_reward,
    stable_landing_event_reward,
    standing_anti_stagnation_penalty,
    qualified_takeoff_progress_shaping,
    qualified_airborne_push_off_reward,
    no_takeoff_timeout_penalty,
    post_landing_nonfoot_contact_penalty,
    PushOffVelocityShaping,
    LandingRecoveryShaping,
    SquatDepthShaping,
)
from booster_train.tasks.manager_based.beyond_mimic.mdp.goal_rewards import GoalRewardLogger
from booster_train.tasks.manager_based.beyond_mimic.mdp.takeoff_diagnostics import TakeoffFailureDiagnostics

from .goal_env_cfg import (
    GoalObservationsCfg,
    GoalRewardsCfg,
    GoalTerminationsCfg,
    K1GoalLongJumpEnvCfg,
)
from booster_train.tasks.manager_based.beyond_mimic.robots.k1.long_jump.tracking_env_cfg import VELOCITY_RANGE


_OUTCOME = "jump_outcome_metrics"
_MOTION = "motion"
_TARGET = "target_jump_distance"


@configclass
class GoalCurriculumCommandsCfg:
    motion = GoalCurriculumMotionCommandCfg(
        asset_name="robot",
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=False,
        play=False,
        pose_range={"x": (0.0, 0.0), "y": (0.0, 0.0), "z": (0.0, 0.0), "roll": (0.0, 0.0), "pitch": (0.0, 0.0), "yaw": (0.0, 0.0)},
        velocity_range={key: (0.0, 0.0) for key in VELOCITY_RANGE},
        joint_position_range=(0.0, 0.0),
        phase_names=RESET_PHASE_NAMES,
        phase_frames=RESET_PHASE_FRAMES,
    )
    target_jump_distance = CurriculumTargetJumpDistanceCommandCfg(
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=False,
        fixed_target_distance=0.0,
        min_target_distance=0.0,
        max_target_distance=0.80,
        distance_scale=0.80,
    )


@configclass
class GoalCurriculumRewardsCfg(GoalRewardsCfg):
    # Weak pose/style prior. The controller decays these weights with competence.
    motion_body_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=0.3,
        params={"command_name": _MOTION, "std": 0.4},
    )
    motion_trunk_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=0.5,
        params={"command_name": _MOTION, "std": 0.4, "body_names": ["Trunk"]},
    )
    motion_foot_ori = RewTerm(
        func=mdp.motion_relative_body_orientation_error_exp,
        weight=0.1,
        params={
            "command_name": _MOTION,
            "std": 0.4,
            "body_names": ["left_foot_link", "right_foot_link"],
        },
    )
    mirror_leg = RewTerm(
        func=mdp.mirror_leg_motion,
        weight=1.0,
        params={
            "asset_name": "robot",
            "std": 0.5,
            "left_joint_names": [
                "Left_Hip_Pitch", "Left_Hip_Roll", "Left_Hip_Yaw",
                "Left_Knee_Pitch", "Left_Ankle_Pitch", "Left_Ankle_Roll",
            ],
            "right_joint_names": [
                "Right_Hip_Pitch", "Right_Hip_Roll", "Right_Hip_Yaw",
                "Right_Knee_Pitch", "Right_Ankle_Pitch", "Right_Ankle_Roll",
            ],
            "right_signs": [1.0, -1.0, -1.0, 1.0, 1.0, -1.0],
        },
    )

    task_takeoff = RewTerm(
        func=phase_aware_takeoff_event_reward,
        weight=5.0,
        params={"outcome_term_name": _OUTCOME, "motion_command_name": _MOTION, "minimum_phase_id": 3},
    )

    squat_depth = RewTerm(
        func=SquatDepthShaping,
        weight=2.0,
        params={
            "outcome_term_name": _OUTCOME,
            "motion_command_name": _MOTION,
            "asset_cfg": SceneEntityCfg("robot"),
            "standing_phase_id": len(RESET_PHASE_NAMES) - 1,
            "min_safe_root_height": 0.45,
            "target_squat_depth": 0.08,
            "preload_success_depth": 0.05,
            "max_orientation_error": 0.50,
        },
    )
    push_off_velocity = RewTerm(
        func=PushOffVelocityShaping,
        weight=2.0,
        params={
            "outcome_term_name": _OUTCOME,
            "motion_command_name": _MOTION,
            "asset_cfg": SceneEntityCfg(
                "robot", joint_names=["Left_Knee_Pitch", "Right_Knee_Pitch"]
            ),
            "standing_phase_id": len(RESET_PHASE_NAMES) - 1,
            "knee_flexion_threshold": 0.20,
            "push_attempt_velocity": 0.10,
            "max_upward_speed": 1.5,
        },
    )
    anti_stagnation = RewTerm(
        func=standing_anti_stagnation_penalty,
        weight=-0.01,
        params={"outcome_term_name": _OUTCOME, "minimum_steps": 75},
    )
    takeoff_progress = RewTerm(
        func=qualified_takeoff_progress_shaping,
        weight=2.0,
        params={
            "outcome_term_name": _OUTCOME,
            "com_height_scale": 0.05,
            "foot_clearance_scale": 0.03,
        },
    )
    task_distance = RewTerm(
        func=phase_aware_target_distance_reward,
        weight=0.5,
        params={
            "outcome_term_name": _OUTCOME,
            "motion_command_name": _MOTION,
            "target_command_name": _TARGET,
            "standing_phase_id": len(RESET_PHASE_NAMES) - 1,
            "sigma_distance": 0.12,
        },
    )
    task_lateral = RewTerm(
        func=lateral_landing_penalty,
        weight=-1.5,
        params={"outcome_term_name": _OUTCOME, "huber_beta": 0.10},
    )

    landing_preposture = RewTerm(
        func=prelanding_posture_reward,
        weight=2.0,
        params={"outcome_term_name": _OUTCOME, "orientation_sigma": 0.35, "angular_velocity_sigma": 4.0},
    )
    landing_first_contact = RewTerm(
        func=first_feet_contact_reward,
        weight=5.0,
        params={"outcome_term_name": _OUTCOME},
    )
    landing_impact = RewTerm(
        func=impact_quality_reward,
        weight=4.0,
        params={
            "outcome_term_name": _OUTCOME,
            "vertical_velocity_sigma": 1.25,
            "angular_velocity_sigma": 4.0,
        },
    )
    landing_recovery = RewTerm(
        func=post_contact_recovery_reward,
        weight=3.0,
        params={
            "outcome_term_name": _OUTCOME,
            "orientation_sigma": 0.35,
            "vertical_velocity_sigma": 0.8,
            "horizontal_velocity_sigma": 0.8,
            "angular_velocity_sigma": 3.0,
        },
    )
    task_stable = RewTerm(
        func=stable_landing_event_reward,
        weight=10.0,
        params={"outcome_term_name": _OUTCOME},
    )
    task_fall = RewTerm(
        func=fall_event_penalty,
        weight=-10.0,
        params={"outcome_term_name": _OUTCOME},
    )

    joint_limit = RewTerm(
        func=mdp.joint_pos_limits,
        weight=-10.0,
        params={"asset_cfg": SceneEntityCfg("robot", joint_names=[".*"])},
    )
    undesired_contacts = RewTerm(
        func=mdp.undesired_contacts,
        weight=-10.0,
        params={
            "sensor_cfg": SceneEntityCfg(
                "contact_forces",
                body_names=["Trunk", "left_hand_link", "right_hand_link"],
            ),
            "threshold": 1.0,
        },
    )
    upright_posture = RewTerm(
        func=mdp.upright_posture,
        weight=0.25,
        params={"asset_name": "robot", "body_name": "Trunk", "std": 0.6},
    )
    action_rate_l2 = RewTerm(func=mdp.action_rate_l2, weight=-0.01)

    # Logger is deliberately last because it reads current-step reward components.
    curriculum_reward_logger = RewTerm(
        func=GoalRewardLogger,
        weight=1.0,
        params={
            "outcome_term_name": _OUTCOME,
            "command_name": _TARGET,
            "distance_tolerance": 0.08,
            "lateral_tolerance": 0.10,
            "target_buckets": tuple(i * 0.05 for i in range(17)),
            "component_terms": {
                "task_takeoff": "task_takeoff",
                "squat_depth": "squat_depth",
                "push_off_velocity": "push_off_velocity",
                "takeoff_progress": "takeoff_progress",
                "anti_stagnation": "anti_stagnation",
                "task_distance": "task_distance",
                "task_lateral": "task_lateral",
                "landing_preposture": "landing_preposture",
                "landing_first_contact": "landing_first_contact",
                "landing_impact": "landing_impact",
                "landing_recovery": "landing_recovery",
                "task_stable": "task_stable",
                "task_fall": "task_fall",
            },
            "category_terms": {
                "style": ("motion_body_ori", "motion_trunk_ori", "motion_foot_ori", "mirror_leg"),
                "task": (
                    "squat_depth",
                    "push_off_velocity",
                    "takeoff_progress",
                    "anti_stagnation",
                    "task_takeoff",
                    "task_distance",
                    "task_lateral",
                ),
                "landing": (
                    "landing_preposture",
                    "landing_first_contact",
                    "landing_impact",
                    "landing_recovery",
                    "task_stable",
                ),
                "safety": ("task_fall", "joint_limit", "undesired_contacts", "upright_posture", "action_rate_l2"),
            },
        },
    )


@configclass
class GoalCurriculumEventsCfg:
    # Nominal material is installed at startup. CurriculumController changes
    # the already-created material buckets only on competence-stage transitions.
    physics_material = EventTerm(
        func=mdp.randomize_rigid_body_material,
        mode="startup",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=".*"),
            "static_friction_range": (1.0, 1.0),
            "dynamic_friction_range": (1.0, 1.0),
            "restitution_range": (0.0, 0.0),
            "num_buckets": 64,
            "make_consistent": True,
        },
    )
    add_base_mass = EventTerm(
        func=mdp.randomize_rigid_body_mass,
        mode="reset",
        params={
            "asset_cfg": SceneEntityCfg("robot", body_names=["Trunk"]),
            "mass_distribution_params": (0.0, 0.0),
            "operation": "add",
        },
    )
    push_robot = EventTerm(
        func=mdp.push_by_setting_velocity,
        mode="interval",
        interval_range_s=(2.0, 4.0),
        params={"velocity_range": {key: (0.0, 0.0) for key in VELOCITY_RANGE}},
    )


@configclass
class GoalCurriculumCfg:
    goal_progression = CurrTerm(
        func=GoalCurriculumController,
        params={
            "motion_command_name": _MOTION,
            "target_command_name": _TARGET,
            "outcome_term_name": _OUTCOME,
            "phase_names": RESET_PHASE_NAMES,
            # Strict 1000-iteration baseline: train the requested standing jump
            # directly while retaining an explicit landing-reset bootstrap.
            "initial_frontier": len(RESET_PHASE_NAMES) - 1,
            "reset_frontier_fraction": 0.50,
            # Start with an even landing-bootstrap/standing mix. Once strict
            # qualified takeoff exceeds 10%, expose 70% standing resets.
            "early_reset_until_steps": 500 * 24,
            "early_reset_frontier_fraction": 0.50,
            "qualified_takeoff_expand_threshold": 0.10,
            "expanded_reset_frontier_fraction": 0.70,
            "bootstrap_phase_id": 0,
            "enable_distance_curriculum": False,
            "start_distance_enabled": False,
            "initial_d_max": 0.05,
            "distance_step": 0.05,
            "final_distance": 0.80,
            "distance_sampling_fractions": (0.30, 0.60, 0.10),
            "evaluation_interval_steps": 250,
            "min_skill_episodes": 512,
            "min_distance_episodes": 512,
            "promote_stable_rate": 0.70,
            "promote_max_fall_rate": 0.20,
            "regress_stable_rate": 0.35,
            "regress_fall_rate": 0.65,
            "standing_thresholds": {"takeoff": 0.80, "landing": 0.70, "stable": 0.60, "fall": 0.30},
            "distance_thresholds": {
                "success": 0.65,
                "stable": 0.60,
                "fall": 0.30,
                "allowed_success_drop": 0.10,
            },
            "reward_term_names": {
                "task_takeoff": "task_takeoff",
                "task_distance": "task_distance",
                "landing_preposture": "landing_preposture",
                "landing_first_contact": "landing_first_contact",
                "landing_impact": "landing_impact",
                "landing_recovery": "landing_recovery",
                "task_stable": "task_stable",
                "task_fall": "task_fall",
                "motion_body_ori": "motion_body_ori",
                "motion_trunk_ori": "motion_trunk_ori",
                "motion_foot_ori": "motion_foot_ori",
                "mirror_leg": "mirror_leg",
            },
            "domain_event_names": {
                "material": "physics_material",
                "mass": "add_base_mass",
                "push": "push_robot",
            },
            "enable_domain_randomization": False,
            "final_sensor_noise": {
                "motion_anchor_ori_b": (-0.05, 0.05),
                "base_ang_vel": (-0.20, 0.20),
                "joint_pos": (-0.01, 0.01),
                "joint_vel": (-0.50, 0.50),
            },
            "terrain_rough_type_start": 5,
        },
    )


@configclass
class K1GoalCurriculumEnvCfg(K1GoalLongJumpEnvCfg):
    commands: GoalCurriculumCommandsCfg = GoalCurriculumCommandsCfg()
    observations: GoalObservationsCfg = GoalObservationsCfg()
    rewards: GoalCurriculumRewardsCfg = GoalCurriculumRewardsCfg()
    terminations: GoalTerminationsCfg = GoalTerminationsCfg()
    events: GoalCurriculumEventsCfg = GoalCurriculumEventsCfg()
    curriculum: GoalCurriculumCfg = GoalCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.play = False
        self.episode_length_s = 3.8

        # Override the base goal task after its __post_init__ assignments.
        self.rewards.upright_posture.weight = 0.25
        self.rewards.action_rate_l2.weight = -0.01

        # Keep env 0 centered during interactive playback and video capture.
        # These offsets are expressed in the robot root frame's world-aligned
        # origin, so the camera follows translation without rotating with the
        # robot during a jump or fall.
        self.viewer.origin_type = "asset_root"
        self.viewer.env_index = 0
        self.viewer.asset_name = "robot"
        self.viewer.eye = (3.0, -4.5, 1.4)
        self.viewer.lookat = (0.0, 0.0, 0.25)

        # Predictor/Diffusion/imagination groups remain absent.
        self.observations.predict_state = None
        self.observations.outcome_flags = None

        # Early training has no sensor corruption; the controller raises these
        # existing noise configs at DR stages 2 and 3.
        for term in vars(self.observations.policy).values():
            noise = getattr(term, "noise", None)
            if noise is not None and hasattr(noise, "n_min"):
                noise.n_min = 0.0
                noise.n_max = 0.0

        # Pre-generate flat and rough tiles. Controller pins all early resets to
        # flat type 0, then mixes terrain types only in the final robustness stage.
        self.scene.terrain.terrain_type = "generator"
        self.scene.terrain.max_init_terrain_level = 0
        self.scene.terrain.terrain_generator = TerrainGeneratorCfg(
            size=(8.0, 8.0),
            border_width=20.0,
            num_rows=4,
            num_cols=10,
            horizontal_scale=0.1,
            vertical_scale=0.005,
            slope_threshold=0.75,
            use_cache=False,
            curriculum=True,
            sub_terrains={
                "flat": terrain_gen.MeshPlaneTerrainCfg(proportion=0.5),
                "rough": terrain_gen.HfRandomUniformTerrainCfg(
                    proportion=0.5,
                    noise_range=(-0.015, 0.015),
                    noise_step=0.005,
                    border_width=0.25,
                ),
            },
        )

        # No legacy/dense rewards outside the explicitly decomposed mainline.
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
            "feet_air_time",
            "takeoff_velocity",
            "feet_landing_stability",
            "alive",
            "task_landing_velocity",
        ):
            if hasattr(self.rewards, name):
                setattr(self.rewards, name, None)
        self.rewards.goal_reward_logger = None


@configclass
class K1GoalCurriculumEvalEnvCfg(K1GoalCurriculumEnvCfg):
    """Deterministic standing-reset evaluation for curriculum checkpoints."""

    def __post_init__(self):
        super().__post_init__()
        self.curriculum = None
        self.commands.motion.fixed_reset_phase_id = len(RESET_PHASE_NAMES) - 1

        # Evaluate the learned policy itself, without actuator-delay randomization.
        for actuator in self.scene.robot.actuators.values():
            if hasattr(actuator, "min_delay"):
                actuator.min_delay = 0
                actuator.max_delay = 0

        # A flat plane makes fixed-distance videos directly comparable.
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None


@configclass
class K1GoalCurriculumEval000EnvCfg(K1GoalCurriculumEvalEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.target_jump_distance.fixed_target_distance = 0.0


@configclass
class K1GoalCurriculumEval010EnvCfg(K1GoalCurriculumEvalEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.target_jump_distance.fixed_target_distance = 0.10


@configclass
class K1GoalCurriculumEval020EnvCfg(K1GoalCurriculumEvalEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.target_jump_distance.fixed_target_distance = 0.20


@configclass
class K1GoalCurriculumEval025EnvCfg(K1GoalCurriculumEvalEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.target_jump_distance.fixed_target_distance = 0.25


@configclass
class TakeoffPrimitiveRewardsCfg(GoalCurriculumRewardsCfg):
    """Strict v4 reward set: discover airborne takeoff, not landing."""

    task_takeoff = RewTerm(
        func=phase_aware_takeoff_event_reward,
        weight=20.0,
        params={
            "outcome_term_name": _OUTCOME,
            "motion_command_name": _MOTION,
            "minimum_phase_id": len(RESET_PHASE_NAMES) - 1,
        },
    )
    push_off_velocity = RewTerm(
        func=qualified_airborne_push_off_reward,
        weight=2.0,
        params={"outcome_term_name": _OUTCOME, "max_upward_speed": 1.5},
    )
    no_takeoff_timeout = RewTerm(
        func=no_takeoff_timeout_penalty,
        weight=-5.0,
        params={"outcome_term_name": _OUTCOME, "timeout_term_name": "time_out"},
    )
    takeoff_failure_diagnostics = RewTerm(
        func=TakeoffFailureDiagnostics,
        weight=1.0,
        params={
            "outcome_term_name": _OUTCOME,
            "asset_cfg": SceneEntityCfg("robot"),
            "knee_asset_cfg": SceneEntityCfg(
                "robot", joint_names=["Left_Knee_Pitch", "Right_Knee_Pitch"]
            ),
            "hip_asset_cfg": SceneEntityCfg(
                "robot", joint_names=["Left_Hip_Pitch", "Right_Hip_Pitch"]
            ),
            "ankle_asset_cfg": SceneEntityCfg(
                "robot", joint_names=["Left_Ankle_Pitch", "Right_Ankle_Pitch"]
            ),
            "feet_sensor_cfg": SceneEntityCfg(
                "contact_forces", body_names=["left_foot_link", "right_foot_link"]
            ),
            "preload_depth": 0.04,
            "push_velocity_threshold": 0.10,
            "min_root_velocity": 0.30,
            "min_com_gain": 0.05,
            "min_foot_clearance": 0.03,
            "min_knee_extension_velocity": 0.20,
            "min_hip_extension_velocity": 0.20,
            "min_ankle_extension_velocity": 0.20,
            "min_vertical_ground_reaction_impulse": 20.0,
            "max_unloaded_contact_force": 20.0,
            "knee_extension_sign": -1.0,
            "hip_extension_sign": 1.0,
            "ankle_extension_sign": 1.0,
            "histogram_bins": 4,
            "histogram_ranges": {
                "root_vertical_velocity_at_peak": (0.0, 2.0),
                "com_height_gain_at_peak": (0.0, 0.20),
                "foot_clearance_at_peak": (0.0, 0.15),
                "contact_force_before_push": (0.0, 2000.0),
                "minimum_contact_force_after_push": (0.0, 1000.0),
                "knee_extension_velocity": (-2.0, 8.0),
                "hip_extension_velocity": (-2.0, 8.0),
                "ankle_extension_velocity": (-2.0, 8.0),
                "ground_reaction_force_z": (0.0, 2000.0),
                "vertical_ground_reaction_impulse": (0.0, 200.0),
            },
        },
    )


@configclass
class K1TakeoffPrimitiveEnvCfg(K1GoalCurriculumEnvCfg):
    """One-second, standing-only environment for learning a real takeoff primitive."""

    rewards: TakeoffPrimitiveRewardsCfg = TakeoffPrimitiveRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.curriculum = None
        self.commands.motion.fixed_reset_phase_id = len(RESET_PHASE_NAMES) - 1
        self.commands.target_jump_distance.fixed_target_distance = 0.0
        self.episode_length_s = 1.0

        # No reset/domain curriculum in the primitive task.
        for actuator in self.scene.robot.actuators.values():
            if hasattr(actuator, "min_delay"):
                actuator.min_delay = 0
                actuator.max_delay = 0
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None

        # Landing, recovery, distance and the v3 exploration terms are absent.
        for name in (
            "task_distance",
            "task_lateral",
            "landing_preposture",
            "landing_first_contact",
            "landing_impact",
            "landing_recovery",
            "task_stable",
            "takeoff_progress",
            "anti_stagnation",
            "curriculum_reward_logger",
        ):
            setattr(self.rewards, name, None)


@configclass
class TakeoffLandingPrimitiveRewardsCfg(TakeoffPrimitiveRewardsCfg):
    """Phase 7 event rewards for takeoff, bilateral landing and recovery."""

    landing_first_contact = RewTerm(
        func=first_feet_contact_reward,
        weight=5.0,
        params={"outcome_term_name": _OUTCOME},
    )
    task_stable = RewTerm(
        func=stable_landing_event_reward,
        weight=20.0,
        params={"outcome_term_name": _OUTCOME},
    )
    task_fall = RewTerm(
        func=fall_event_penalty,
        weight=-15.0,
        params={"outcome_term_name": _OUTCOME},
    )


@configclass
class K1TakeoffLandingPrimitiveEnvCfg(K1GoalCurriculumEnvCfg):
    """Phase 7 fixed-target task with a 70/30 standing/landing reset mix."""

    rewards: TakeoffLandingPrimitiveRewardsCfg = TakeoffLandingPrimitiveRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.curriculum = None
        self.commands.motion.fixed_reset_phase_id = len(RESET_PHASE_NAMES) - 1
        self.commands.motion.fixed_reset_phase_probabilities = (
            0.30,
            0.0,
            0.0,
            0.0,
            0.0,
            0.0,
            0.70,
        )
        self.commands.target_jump_distance.fixed_target_distance = 0.0
        self.episode_length_s = 2.5

        # Preserve the deterministic primitive dynamics used in Phase 6.
        for actuator in self.scene.robot.actuators.values():
            if hasattr(actuator, "min_delay"):
                actuator.min_delay = 0
                actuator.max_delay = 0
        self.scene.terrain.terrain_type = "plane"
        self.scene.terrain.terrain_generator = None

        # Phase 7 has no target-distance curriculum or extra dense landing
        # objectives. Its landing signal is first contact plus strict recovery.
        for name in (
            "task_distance",
            "task_lateral",
            "landing_preposture",
            "landing_impact",
            "landing_recovery",
            "takeoff_progress",
            "anti_stagnation",
            "curriculum_reward_logger",
        ):
            setattr(self.rewards, name, None)


@configclass
class TakeoffLandingRecoveryRewardsCfg(TakeoffLandingPrimitiveRewardsCfg):
    """Phase 7.1 adds an accessible dense path to strict stable recovery."""

    landing_recovery_dense = RewTerm(
        func=LandingRecoveryShaping,
        weight=3.0,
        params={
            "outcome_term_name": _OUTCOME,
            "asset_cfg": SceneEntityCfg("robot"),
            "min_root_height": 0.45,
            "height_margin": 0.15,
            "orientation_sigma": 0.35,
            "vertical_velocity_sigma": 0.8,
            "horizontal_velocity_sigma": 0.8,
            "angular_velocity_sigma": 3.0,
        },
    )
    landing_nonfoot_contact = RewTerm(
        func=post_landing_nonfoot_contact_penalty,
        weight=-1.0,
        params={"outcome_term_name": _OUTCOME},
    )


@configclass
class K1TakeoffLandingRecoveryEnvCfg(K1TakeoffLandingPrimitiveEnvCfg):
    """Phase 7.1: four-second takeoff, landing and stable recovery task."""

    rewards: TakeoffLandingRecoveryRewardsCfg = TakeoffLandingRecoveryRewardsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.episode_length_s = 4.0


@configclass
class GoalDistance005RewardsCfg(TakeoffLandingRecoveryRewardsCfg):
    """Phase 8.1 adds only the existing landing-distance objective and metrics."""

    task_distance = RewTerm(
        func=phase_aware_target_distance_reward,
        weight=0.5,
        params={
            "outcome_term_name": _OUTCOME,
            "motion_command_name": _MOTION,
            "target_command_name": _TARGET,
            "standing_phase_id": len(RESET_PHASE_NAMES) - 1,
            "sigma_distance": 0.12,
        },
    )
    phase8_goal_logger = RewTerm(
        func=GoalRewardLogger,
        weight=1.0,
        params={
            "outcome_term_name": _OUTCOME,
            "command_name": _TARGET,
            "distance_tolerance": 0.08,
            "lateral_tolerance": 0.10,
            "target_buckets": (0.05,),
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


@configclass
class K1GoalDistance005EnvCfg(K1TakeoffLandingRecoveryEnvCfg):
    """Phase 8.1: fixed 5 cm target initialized from the Phase 7.1 policy."""

    rewards: GoalDistance005RewardsCfg = GoalDistance005RewardsCfg()

    def __post_init__(self):
        # Phase 7 deliberately disables distance. Preserve this config object
        # across its post-init, then restore the exact pre-existing term.
        task_distance = self.rewards.task_distance
        super().__post_init__()
        self.rewards.task_distance = task_distance
        self.commands.target_jump_distance.fixed_target_distance = 0.05


@configclass
class K1GoalDistance005EvalEnvCfg(K1GoalDistance005EnvCfg):
    """Deterministic standing-reset evaluation at a fixed 5 cm target."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.fixed_reset_phase_id = len(RESET_PHASE_NAMES) - 1
        self.commands.motion.fixed_reset_phase_probabilities = None


@configclass
class K1GoalDistance010EnvCfg(K1GoalDistance005EnvCfg):
    """Phase 8.2: preserve Phase 8.1 and move the fixed target to 10 cm."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.target_jump_distance.fixed_target_distance = 0.10


@configclass
class K1GoalDistance010EvalEnvCfg(K1GoalDistance010EnvCfg):
    """Deterministic standing-reset evaluation at a fixed 10 cm target."""

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.fixed_reset_phase_id = len(RESET_PHASE_NAMES) - 1
        self.commands.motion.fixed_reset_phase_probabilities = None

@configclass
class Phase9MultiGoalCommandsCfg(GoalCurriculumCommandsCfg):
    """Sample one continuous target in [0, 5] cm independently per episode."""

    target_jump_distance = UniformTargetJumpDistanceCommandCfg(
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=False,
        fixed_target_distance=0.05,
        min_target_distance=0.0,
        max_target_distance=0.05,
        distance_scale=0.80,
    )


@configclass
class Phase9MultiGoalEvalCommandsCfg(GoalCurriculumCommandsCfg):
    """Fixed-target command used only by deterministic Phase 9 evaluations."""

    target_jump_distance = TargetJumpDistanceCommandCfg(
        resampling_time_range=(1.0e9, 1.0e9),
        debug_vis=False,
        fixed_target_distance=0.05,
        min_target_distance=0.0,
        max_target_distance=0.05,
        distance_scale=0.80,
    )


@configclass
class Phase9MultiGoalRewardsCfg(GoalDistance005RewardsCfg):
    """Phase 8.1 rewards with stricter, target-bucketed zero-value metrics."""

    phase8_goal_logger = RewTerm(
        func=GoalRewardLogger,
        weight=1.0,
        params={
            "outcome_term_name": _OUTCOME,
            "command_name": _TARGET,
            "distance_tolerance": 0.015,
            "lateral_tolerance": 0.10,
            "target_buckets": (0.0, 0.025, 0.05),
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


@configclass
class K1GoalMulti005EnvCfg(K1GoalDistance005EnvCfg):
    """Phase 9: one policy conditioned on continuous targets from 0 to 5 cm."""

    commands: Phase9MultiGoalCommandsCfg = Phase9MultiGoalCommandsCfg()
    rewards: Phase9MultiGoalRewardsCfg = Phase9MultiGoalRewardsCfg()


@configclass
class K1GoalMulti005EvalEnvCfg(K1GoalMulti005EnvCfg):
    """Standing-only deterministic Phase 9 evaluation base."""

    commands: Phase9MultiGoalEvalCommandsCfg = Phase9MultiGoalEvalCommandsCfg()

    def __post_init__(self):
        super().__post_init__()
        self.commands.motion.fixed_reset_phase_id = len(RESET_PHASE_NAMES) - 1
        self.commands.motion.fixed_reset_phase_probabilities = None


@configclass
class K1GoalMulti005Eval000EnvCfg(K1GoalMulti005EvalEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.target_jump_distance.fixed_target_distance = 0.0


@configclass
class K1GoalMulti005Eval025EnvCfg(K1GoalMulti005EvalEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.target_jump_distance.fixed_target_distance = 0.025


@configclass
class K1GoalMulti005Eval050EnvCfg(K1GoalMulti005EvalEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.commands.target_jump_distance.fixed_target_distance = 0.05
