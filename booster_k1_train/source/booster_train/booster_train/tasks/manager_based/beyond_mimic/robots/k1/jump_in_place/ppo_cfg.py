"""RSL-RL PPO configuration for Booster K1 jump-in-place imitation."""

from isaaclab.utils import configclass

from booster_train.tasks.manager_based.beyond_mimic.agents.rsl_rl_ppo_cfg import BasePPORunnerCfg


@configclass
class PPORunnerCfg(BasePPORunnerCfg):
    max_iterations = 30000
    save_interval = 200
    experiment_name = "k1_jump_in_place"
