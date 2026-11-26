"""Standard PPO runner metadata for the 0.25--1.50 m frontier search."""

from isaaclab.utils import configclass

from .ppo_goal_curriculum_cfg import PPOGoalDistance005RunnerCfg


@configclass
class PPOLongRangeFrontierRunnerCfg(PPOGoalDistance005RunnerCfg):
    # The orchestrator overrides the experiment name and iteration budget for
    # each fixed target while leaving all PPO hyperparameters unchanged.
    experiment_name = "long_range_frontier"
    max_iterations = 1500
    save_interval = 250

