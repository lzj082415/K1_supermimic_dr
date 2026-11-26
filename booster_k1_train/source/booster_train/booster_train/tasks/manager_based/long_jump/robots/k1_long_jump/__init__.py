# Copyright (c) 2022-2025, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

import gymnasium as gym
from . import strict_standing_long_jump_registration  # noqa: F401

##
# Register Gym environments.
##

gym.register(
    id="Booster-K1-LongJump-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:K1FlatWalkEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Booster-K1-LongJump-FuturePredict-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.future_predict_env_cfg:K1FuturePredictTrainEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_future_predict_cfg:PPOFuturePredictRunnerCfg",
    },
)

gym.register(
    id="Booster-K1-LongJump-Goal-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_env_cfg:K1GoalLongJumpEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_goal_cfg:PPOGoalRunnerCfg",
    },
)

gym.register(
    id="Booster-K1-LongJump-Goal-015-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_env_cfg:K1GoalLongJump015EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_goal_cfg:PPOGoalRunnerCfg",
    },
)

gym.register(
    id="Booster-K1-LongJump-Goal-030-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_env_cfg:K1GoalLongJump030EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_goal_cfg:PPOGoalRunnerCfg",
    },
)

gym.register(
    id="Booster-K1-LongJump-GoalCurriculum-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_curriculum_env_cfg:K1GoalCurriculumEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_goal_curriculum_cfg:PPOGoalCurriculumRunnerCfg",
    },
)

gym.register(
    id="Booster-K1-LongJump-TakeoffPrimitive-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_curriculum_env_cfg:K1TakeoffPrimitiveEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_goal_curriculum_cfg:PPOTakeoffPrimitiveRunnerCfg",
    },
)

gym.register(
    id="Booster-K1-LongJump-TakeoffLandingPrimitive-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_curriculum_env_cfg:K1TakeoffLandingPrimitiveEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.ppo_goal_curriculum_cfg:PPOTakeoffLandingPrimitiveRunnerCfg"
        ),
    },
)

gym.register(
    id="Booster-K1-LongJump-LandingRecovery-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_curriculum_env_cfg:K1TakeoffLandingRecoveryEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.ppo_goal_curriculum_cfg:PPOTakeoffLandingRecoveryRunnerCfg"
        ),
    },
)

gym.register(
    id="Booster-K1-LongJump-GoalDistance005-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_curriculum_env_cfg:K1GoalDistance005EnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.ppo_goal_curriculum_cfg:PPOGoalDistance005RunnerCfg"
        ),
    },
)

gym.register(
    id="Booster-K1-LongJump-GoalDistance005-Eval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_curriculum_env_cfg:K1GoalDistance005EvalEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.ppo_goal_curriculum_cfg:PPOGoalDistance005RunnerCfg"
        ),
    },
)

gym.register(
    id="Booster-K1-LongJump-GoalDistance010-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_curriculum_env_cfg:K1GoalDistance010EnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.ppo_goal_curriculum_cfg:PPOGoalDistance010RunnerCfg"
        ),
    },
)

gym.register(
    id="Booster-K1-LongJump-GoalDistance010-Eval-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_curriculum_env_cfg:K1GoalDistance010EvalEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.ppo_goal_curriculum_cfg:PPOGoalDistance010RunnerCfg"
        ),
    },
)

# Phase L1: checkpoint-gated bridge from the validated 5 cm primitive to 20 cm.
_LONG_RANGE_BRIDGE_TASKS = (
    ("0075", "K1LongRange0075EnvCfg", "PPOLongRange0075RunnerCfg"),
    ("0100", "K1LongRange0100EnvCfg", "PPOLongRange0100RunnerCfg"),
    ("0125", "K1LongRange0125EnvCfg", "PPOLongRange0125RunnerCfg"),
    ("0150", "K1LongRange0150EnvCfg", "PPOLongRange0150RunnerCfg"),
    ("0200", "K1LongRange0200EnvCfg", "PPOLongRange0200RunnerCfg"),
)
for suffix, env_cfg_name, runner_cfg_name in _LONG_RANGE_BRIDGE_TASKS:
    gym.register(
        id=f"Booster-K1-LongJump-LongRange-{suffix}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.long_range_env_cfg:{env_cfg_name}",
            "rsl_rl_cfg_entry_point": f"{__name__}.ppo_long_range_cfg:{runner_cfg_name}",
        },
    )
    gym.register(
        id=f"Booster-K1-LongJump-LongRange-{suffix}-Eval-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": (
                f"{__name__}.long_range_env_cfg:{env_cfg_name.replace('EnvCfg', 'EvalEnvCfg')}"
            ),
            "rsl_rl_cfg_entry_point": f"{__name__}.ppo_long_range_cfg:{runner_cfg_name}",
        },
    )

# Phase L1 extension: strict 5 cm stages from 0.25 m through 1.50 m.
for target_mm in range(250, 1501, 50):
    suffix = f"{target_mm:04d}"
    env_cfg_name = f"K1LongRange{suffix}EnvCfg"
    gym.register(
        id=f"Booster-K1-LongJump-Frontier-{suffix}-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.long_range_frontier_env_cfg:{env_cfg_name}",
            "rsl_rl_cfg_entry_point": f"{__name__}.ppo_long_range_frontier_cfg:PPOLongRangeFrontierRunnerCfg",
        },
    )
    gym.register(
        id=f"Booster-K1-LongJump-Frontier-{suffix}-Eval-v0",
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": (
                f"{__name__}.long_range_frontier_env_cfg:{env_cfg_name.replace('EnvCfg', 'EvalEnvCfg')}"
            ),
            "rsl_rl_cfg_entry_point": f"{__name__}.ppo_long_range_frontier_cfg:PPOLongRangeFrontierRunnerCfg",
        },
    )

gym.register(
    id="Booster-K1-LongJump-FuturePredict-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.future_predict_env_cfg:K1FuturePredictPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_future_predict_cfg:PPOFuturePredictRunnerCfg",
    },
)

gym.register(
    id="Booster-K1-LongJump-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.env_cfg:K1FlatWalkPlayEnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_cfg:PPORunnerCfg",
    },
)

gym.register(
    id="Booster-K1-LongJump-GoalCurriculum-Eval-000-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_curriculum_env_cfg:K1GoalCurriculumEval000EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_goal_curriculum_cfg:PPOGoalCurriculumRunnerCfg",
    },
)

gym.register(
    id="Booster-K1-LongJump-GoalCurriculum-Eval-010-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_curriculum_env_cfg:K1GoalCurriculumEval010EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_goal_curriculum_cfg:PPOGoalCurriculumRunnerCfg",
    },
)

gym.register(
    id="Booster-K1-LongJump-GoalCurriculum-Eval-020-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_curriculum_env_cfg:K1GoalCurriculumEval020EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_goal_curriculum_cfg:PPOGoalCurriculumRunnerCfg",
    },
)

gym.register(
    id="Booster-K1-LongJump-GoalCurriculum-Eval-025-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_curriculum_env_cfg:K1GoalCurriculumEval025EnvCfg",
        "rsl_rl_cfg_entry_point": f"{__name__}.ppo_goal_curriculum_cfg:PPOGoalCurriculumRunnerCfg",
    },
)

gym.register(
    id="Booster-K1-LongJump-GoalMulti005-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_curriculum_env_cfg:K1GoalMulti005EnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.ppo_goal_curriculum_cfg:PPOGoalMulti005RunnerCfg"
        ),
    },
)

gym.register(
    id="Booster-K1-LongJump-GoalMulti005-Eval000-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_curriculum_env_cfg:K1GoalMulti005Eval000EnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.ppo_goal_curriculum_cfg:PPOGoalMulti005RunnerCfg"
        ),
    },
)

gym.register(
    id="Booster-K1-LongJump-GoalMulti005-Eval025-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_curriculum_env_cfg:K1GoalMulti005Eval025EnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.ppo_goal_curriculum_cfg:PPOGoalMulti005RunnerCfg"
        ),
    },
)

gym.register(
    id="Booster-K1-LongJump-GoalMulti005-Eval050-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.goal_curriculum_env_cfg:K1GoalMulti005Eval050EnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{__name__}.ppo_goal_curriculum_cfg:PPOGoalMulti005RunnerCfg"
        ),
    },
)
