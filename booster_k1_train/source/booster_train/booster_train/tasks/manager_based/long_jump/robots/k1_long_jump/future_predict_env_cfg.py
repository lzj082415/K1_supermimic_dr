"""Train/play environments for the K1 FuturePredict long-jump policy."""

from isaaclab.managers import CurriculumTermCfg as CurrTerm
from isaaclab.utils import configclass

from booster_train.tasks.manager_based.beyond_mimic.robots.k1.long_jump.env_cfg import (
    PlayFlatWoStateEstimationEnvCfg,
    RoughWoStateEstimationEnvCfg,
)
from booster_train.tasks.manager_based.beyond_mimic.robots.k1.long_jump.tracking_env_cfg import (
    CurriculumCfg as BaseCurriculumCfg,
)
import booster_train.tasks.manager_based.beyond_mimic.mdp as mdp

# common_step_counter ≈ learning_iter * num_steps_per_env (80).
# Phase A (~0–600 iter): learn takeoff / air while staying upright.
# Phase B (~600–2500 iter): ramp forward-distance pressure.
_JUMP_CURR_START = 600 * 80   # 48_000
_JUMP_CURR_END = 2500 * 80    # 200_000


@configclass
class FuturePredictCurriculumCfg(BaseCurriculumCfg):
    """First learn to leave the ground, then gradually demand distance."""

    long_jump_distance_weight = CurrTerm(
        func=mdp.ramp_reward_weight,
        params={
            "term_name": "long_jump_distance",
            "start_weight": 1.0,
            "end_weight": 8.0,
            "start_steps": _JUMP_CURR_START,
            "end_steps": _JUMP_CURR_END,
        },
    )
    long_jump_distance_max_speed = CurrTerm(
        func=mdp.ramp_reward_param,
        params={
            "term_name": "long_jump_distance",
            "param_name": "max_speed",
            "start_value": 1.0,
            "end_value": 3.0,
            "start_steps": _JUMP_CURR_START,
            "end_steps": _JUMP_CURR_END,
        },
    )
    feet_air_time_weight = CurrTerm(
        func=mdp.ramp_reward_weight,
        params={
            "term_name": "feet_air_time",
            "start_weight": 6.0,
            "end_weight": 3.0,
            "start_steps": _JUMP_CURR_START,
            "end_steps": _JUMP_CURR_END,
        },
    )
    takeoff_velocity_weight = CurrTerm(
        func=mdp.ramp_reward_weight,
        params={
            "term_name": "takeoff_velocity",
            "start_weight": 10.0,
            "end_weight": 7.0,
            "start_steps": _JUMP_CURR_START,
            "end_steps": _JUMP_CURR_END,
        },
    )


@configclass
class K1FuturePredictTrainEnvCfg(RoughWoStateEstimationEnvCfg):
    """Weak motion tracking + jump curriculum; outcome-head imag as a light bonus."""

    curriculum: FuturePredictCurriculumCfg = FuturePredictCurriculumCfg()

    def __post_init__(self):
        super().__post_init__()

        # Weak reference-motion signal so the policy can discover the jump phase.
        tracking_scale = 0.3
        for name in (
            "motion_global_anchor_pos",
            "motion_global_anchor_ori",
            "motion_body_pos",
            "motion_body_ori",
            "motion_body_lin_vel",
            "motion_body_ang_vel",
            "motion_foot_ori",
            "motion_foot_pos",
            "motion_hand_ori",
            "motion_hand_pos",
            "motion_trunk_ori",
            "motion_trunk_pos",
            "motion_trunk_ang_vel",
        ):
            getattr(self.rewards, name).weight *= tracking_scale

        # Phase-A defaults: get airborne first; distance starts low (curriculum ramps it).
        self.rewards.takeoff_velocity.weight = 10.0
        self.rewards.feet_air_time.weight = 6.0
        self.rewards.long_jump_distance.weight = 1.0
        self.rewards.long_jump_distance.params["max_speed"] = 1.0
        self.rewards.feet_landing_stability.weight = 2.0

        # Fight dive-fall: keep trunk upright / match ref orientation early.
        self.rewards.upright_posture.weight = 4.0
        self.rewards.motion_trunk_ori.weight = 3.0
        self.rewards.motion_body_lin_vel.weight = 2.0
        self.rewards.motion_global_anchor_pos.weight = 2.0

        self.rewards.alive.weight = 5.0

        # Drop mimic height terminations; keep orientation fail.
        self.terminations.anchor_pos = None
        self.terminations.ee_body_pos = None
        # Fail earlier than full lay-flat so dive-fall is less rewarded.
        self.terminations.anchor_ori.params["threshold"] = 0.55


@configclass
class K1FuturePredictPlayEnvCfg(PlayFlatWoStateEstimationEnvCfg):
    """Flat, deterministic evaluation config without debug PointInstancers."""

    def __post_init__(self):
        super().__post_init__()

        self.scene.num_envs = 1
        self.scene.env_spacing = 2.5

        # Play the reference from frame zero and remove training-only randomness.
        self.commands.motion.play = True
        self.commands.motion.debug_vis = False
        self.observations.policy.enable_corruption = False
        self.events.push_robot = None
        self.events.physics_material = None
        self.events.add_joint_default_pos = None
        self.events.base_com = None

        # These marker PointInstancers trigger Fabric prototype mismatch warnings
        # and add substantial per-frame overhead; they are not required by policy.
        self.scene.contact_forces.debug_vis = False
