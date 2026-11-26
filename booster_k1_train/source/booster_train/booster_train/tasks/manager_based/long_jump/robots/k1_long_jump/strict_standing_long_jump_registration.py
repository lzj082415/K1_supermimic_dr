"""Gym registrations for rules-compliant standing-long-jump stages."""

import gymnasium as gym


PACKAGE = __package__

for suffix, cfg_name in (("", "RecoveryBaseline005EnvCfg"), ("-Eval", "RecoveryBaseline005EvalEnvCfg")):
    gym.register(
        id=f"Booster-K1-StandingJump-Recovery005{suffix}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{PACKAGE}.recovery_baseline_env_cfg:{cfg_name}",
            "rsl_rl_cfg_entry_point": f"{PACKAGE}.recovery_baseline_env_cfg:RecoveryBaselinePPORunnerCfg",
        },
    )

for target_mm in range(0, 1501, 50):
    suffix = f"{target_mm:04d}"
    env_cfg_name = f"K1StrictStandingLongJump{suffix}EnvCfg"
    gym.register(
        id=f"Booster-K1-StandingLongJump-Strict-{suffix}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{PACKAGE}.strict_standing_long_jump_env_cfg:{env_cfg_name}",
            "rsl_rl_cfg_entry_point": (
                f"{PACKAGE}.ppo_strict_standing_long_jump_cfg:PPOStrictStandingLongJumpRunnerCfg"
            ),
        },
    )
    gym.register(
        id=f"Booster-K1-StandingLongJump-Strict-{suffix}-Eval-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": (
                f"{PACKAGE}.strict_standing_long_jump_env_cfg:"
                f"{env_cfg_name.replace('EnvCfg', 'EvalEnvCfg')}"
            ),
            "rsl_rl_cfg_entry_point": (
                f"{PACKAGE}.ppo_strict_standing_long_jump_cfg:PPOStrictStandingLongJumpRunnerCfg"
            ),
        },
    )
