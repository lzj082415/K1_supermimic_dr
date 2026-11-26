"""RSL-RL PPO configuration for Booster K1 short-jump imitation."""

from isaaclab.utils import configclass

from booster_train.tasks.manager_based.beyond_mimic.agents.rsl_rl_ppo_cfg import BasePPORunnerCfg


@configclass
class PPORunnerCfg(BasePPORunnerCfg):
    max_iterations = 30000
    save_interval = 200
    experiment_name = "k1_short_jump"
    run_name = "short_jump_from_jump_in_place_1600"
    resume = True
    load_run = "2026-09-22_16-40-49_jump_in_place_seed42"
    load_checkpoint = "model_1600.pt"
