"""Traditional PPO runner for the independent goal-conditioned baseline."""

from isaaclab.utils import configclass

from booster_train.tasks.manager_based.long_jump.agents.rsl_rl_ppo_cfg import K1LongJumpPPORunnerCfg


@configclass
class PPOGoalRunnerCfg(K1LongJumpPPORunnerCfg):
    experiment_name = "k1_long_jump_goal"
    obs_groups = {"policy": ["policy"], "critic": ["critic"]}
