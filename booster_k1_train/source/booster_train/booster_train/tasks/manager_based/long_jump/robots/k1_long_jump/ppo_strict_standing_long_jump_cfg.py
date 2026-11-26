"""Unchanged PPO hyperparameters for rules-compliant standing long jump."""

from isaaclab.utils import configclass

from .ppo_goal_curriculum_cfg import PPOGoalDistance005RunnerCfg


@configclass
class PPOStrictStandingLongJumpRunnerCfg(PPOGoalDistance005RunnerCfg):
    experiment_name = "strict_standing_long_jump"
    max_iterations = 1000
    save_interval = 250
