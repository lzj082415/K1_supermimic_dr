"""Unmodified standard-PPO runner metadata for Phase L1 bridge tasks."""

from isaaclab.utils import configclass

from .ppo_goal_curriculum_cfg import PPOGoalDistance005RunnerCfg


@configclass
class PPOLongRange0075RunnerCfg(PPOGoalDistance005RunnerCfg):
    experiment_name = "long_range_l1_0075"
    max_iterations = 750
    save_interval = 250


@configclass
class PPOLongRange0100RunnerCfg(PPOGoalDistance005RunnerCfg):
    experiment_name = "long_range_l1_0100"
    max_iterations = 1000
    save_interval = 250


@configclass
class PPOLongRange0125RunnerCfg(PPOGoalDistance005RunnerCfg):
    experiment_name = "long_range_l1_0125"
    max_iterations = 1000
    save_interval = 250


@configclass
class PPOLongRange0150RunnerCfg(PPOGoalDistance005RunnerCfg):
    experiment_name = "long_range_l1_0150"
    max_iterations = 1000
    save_interval = 250


@configclass
class PPOLongRange0200RunnerCfg(PPOGoalDistance005RunnerCfg):
    experiment_name = "long_range_l1_0200"
