"""Standard PPO runner for the continuous goal/landing curriculum."""

from isaaclab.utils import configclass

from .ppo_goal_cfg import PPOGoalRunnerCfg


@configclass
class PPOGoalCurriculumRunnerCfg(PPOGoalRunnerCfg):
    experiment_name = "strict_goal_v3_1"
    max_iterations = 500
    save_interval = 250


@configclass
class PPOTakeoffPrimitiveRunnerCfg(PPOGoalRunnerCfg):
    """Standard PPO runner metadata for the v4 takeoff primitive."""

    experiment_name = "strict_goal_v4_takeoff_primitive"
    max_iterations = 1000
    save_interval = 250


@configclass
class PPOTakeoffLandingPrimitiveRunnerCfg(PPOGoalRunnerCfg):
    """Standard PPO runner metadata for the Phase 7 jump-cycle primitive."""

    experiment_name = "strict_goal_phase7_takeoff_landing_primitive"
    max_iterations = 1000
    save_interval = 250


@configclass
class PPOTakeoffLandingRecoveryRunnerCfg(PPOGoalRunnerCfg):
    """Standard PPO runner metadata for Phase 7.1 landing recovery."""

    experiment_name = "strict_goal_phase7_1_landing_recovery"
    max_iterations = 1000
    save_interval = 250


@configclass
class PPOGoalDistance005RunnerCfg(PPOGoalRunnerCfg):
    """Standard PPO runner metadata for Phase 8.1 at a fixed 5 cm target."""

    experiment_name = "strict_goal_phase8_005"
    max_iterations = 1000
    save_interval = 250


@configclass
class PPOGoalDistance010RunnerCfg(PPOGoalDistance005RunnerCfg):
    """Standard PPO runner metadata for Phase 8.2 at a fixed 10 cm target."""

    experiment_name = "strict_goal_phase8_010"

@configclass
class PPOGoalMulti005RunnerCfg(PPOGoalDistance005RunnerCfg):
    """Standard PPO runner metadata for the Phase 9 unified 0--5 cm policy."""

    experiment_name = "strict_goal_phase9_multi_005"
    max_iterations = 1000
    save_interval = 250
