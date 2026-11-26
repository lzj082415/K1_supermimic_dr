"""Fixed 5 cm baseline: physical validity first, learnable landing recovery."""
from isaaclab.managers import RewardTermCfg as RewTerm
from isaaclab.utils import configclass

from booster_train.tasks.manager_based.beyond_mimic.mdp.recovery_baseline_rewards import (
    recovery_component, landing_distance_event, incomplete_timeout,
)
from .strict_standing_long_jump_env_cfg import _StrictStandingLongJumpBaseEnvCfg
from .ppo_goal_cfg import PPOGoalRunnerCfg


@configclass
class RecoveryBaseline005EnvCfg(_StrictStandingLongJumpBaseEnvCfg):
    target_distance_m = 0.05

    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 4096
        self.episode_length_s = 5.0
        self.actions.joint_pos.initial_pose_hold_steps = 30  # 0.6 s loaded-pose hold
        p = self.terminations.strict_standing_long_jump.params
        p.update(
            recovery_grace_steps=40,  # 0.8 s to correct moderate stance errors
            severe_fore_aft_separation=0.30,
            severe_stance_width_error=0.20,
            minimum_recovery_height=0.45,
            max_landing_contact_gap_steps=10,  # 0.2 s bilateral contact tolerance
            max_post_landing_contact_loss_steps=4,
            max_landing_fore_aft_separation=0.10,
            max_landing_stance_width_error=0.06,
            max_foot_slip=0.08,
            max_recovery_joint_error=0.45,  # approximate pose, not exact imitation
            max_recovery_root_height_error=0.08,
            stable_hold_steps=50,
        )
        self.rewards.strict_recovery = None
        self.rewards.strict_takeoff.weight = 10.0
        self.rewards.strict_landing.weight = 8.0
        self.rewards.strict_stable.weight = 30.0
        self.rewards.strict_distance.weight = 20.0
        self.rewards.strict_distance.params['sigma_distance'] = 0.03
        self.rewards.strict_rule_violation.weight = -20.0
        self.rewards.task_fall.weight = -25.0
        # Remove phase-clock reference imitation and generic airtime/alive pay.
        for name in vars(self.rewards):
            if name.startswith('motion_') or name in ('alive', 'feet_air_time'):
                setattr(self.rewards, name, None)
        self.rewards.mirror_leg.weight = 0.25
        self.rewards.upright_posture.weight = 0.25
        self.rewards.action_rate_l2.weight = -0.01
        for name, component, weight, sigma in (
            ('recovery_width', 'landing_stance_width_error', 2.0, 0.06),
            ('recovery_alignment', 'landing_fore_aft_separation', 2.0, 0.08),
            ('recovery_height', 'recovery_root_height_error', 1.5, 0.08),
            ('recovery_upright', 'recovery_orientation_error', 1.5, 0.20),
            ('recovery_velocity', 'recovery_linear_speed', 1.5, 0.30),
            ('recovery_rotation', 'recovery_angular_speed', 0.5, 0.75),
            ('recovery_pose', 'recovery_joint_error', 0.5, 0.45),
        ):
            setattr(self.rewards, name, RewTerm(func=recovery_component, weight=weight,
                params=dict(strict_term_name='strict_standing_long_jump', component=component, sigma=sigma)))
        self.rewards.landing_distance_feedback = RewTerm(func=landing_distance_event, weight=4.0,
            params=dict(strict_term_name='strict_standing_long_jump',
                        target_command_name='target_jump_distance', sigma=0.04))
        self.rewards.incomplete_timeout = RewTerm(func=incomplete_timeout, weight=-8.0,
            params=dict(strict_term_name='strict_standing_long_jump'))
        self.viewer.origin_type = 'asset_root'
        self.viewer.asset_name = 'robot'
        self.viewer.env_index = 0
        self.viewer.eye = (2.0, 2.0, 1.3)
        self.viewer.lookat = (0.0, 0.0, 0.3)


@configclass
class RecoveryBaseline005EvalEnvCfg(RecoveryBaseline005EnvCfg):
    def __post_init__(self):
        super().__post_init__()
        self.scene.num_envs = 1
        self.observations.policy.enable_corruption = False


@configclass
class RecoveryBaselinePPORunnerCfg(PPOGoalRunnerCfg):
    experiment_name = 'standing_jump_005_recovery'
    max_iterations = 1000
    save_interval = 1000

    def __post_init__(self):
        self.algorithm.gamma = 0.995  # credit across the full 5 s sequence
        self.algorithm.learning_rate = 3.0e-4
