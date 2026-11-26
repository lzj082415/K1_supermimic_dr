"""Rewards for the rules-compliant standing-long-jump task."""

from __future__ import annotations

import torch

from .goal_commands import TargetJumpDistanceCommand
from .goal_landing_rewards import _impulse
from .goal_task_core import target_distance_score
from .standing_long_jump import StrictStandingLongJumpTracker


def _tracker(env, term_name: str) -> StrictStandingLongJumpTracker:
    tracker = env.termination_manager.get_term_cfg(term_name).func
    if not isinstance(tracker, StrictStandingLongJumpTracker):
        raise TypeError(f"termination term '{term_name}' is not StrictStandingLongJumpTracker")
    return tracker


def strict_pre_jump_pose_hold_reward(env, strict_term_name: str) -> torch.Tensor:
    """Dense reward only while the required initial-pose hold is valid."""
    state = _tracker(env, strict_term_name).state
    return state.hold_progress / env.step_dt


def strict_pre_jump_hold_complete_reward(env, strict_term_name: str) -> torch.Tensor:
    state = _tracker(env, strict_term_name).state
    return _impulse(env, torch.ones(env.num_envs, device=env.device), state.pre_jump_hold_event)


def strict_takeoff_event_reward(env, strict_term_name: str) -> torch.Tensor:
    state = _tracker(env, strict_term_name).state
    return _impulse(env, torch.ones(env.num_envs, device=env.device), state.strict_takeoff_event)


def strict_landing_event_reward(env, strict_term_name: str) -> torch.Tensor:
    state = _tracker(env, strict_term_name).state
    return _impulse(env, torch.ones(env.num_envs, device=env.device), state.landing_event)


def strict_target_distance_reward(
    env,
    strict_term_name: str,
    target_command_name: str,
    sigma_distance: float,
) -> torch.Tensor:
    """Pay distance only after the full rules-compliant recovery succeeds."""
    state = _tracker(env, strict_term_name).state
    command = env.command_manager.get_term(target_command_name)
    if not isinstance(command, TargetJumpDistanceCommand):
        raise TypeError(f"command term '{target_command_name}' is not TargetJumpDistanceCommand")
    target = command.target_distance[:, 0]
    score = target_distance_score(state.forward_jump_distance, target, sigma_distance)
    return _impulse(env, score, state.stable_landing_event)


def strict_lateral_landing_penalty(
    env,
    strict_term_name: str,
    lateral_scale: float,
) -> torch.Tensor:
    state = _tracker(env, strict_term_name).state
    value = (state.lateral_displacement.abs() / lateral_scale).clamp(max=2.0)
    return _impulse(env, value, state.stable_landing_event)


def strict_recovery_pose_reward(
    env,
    strict_term_name: str,
    joint_sigma: float,
    height_sigma: float,
    orientation_sigma: float,
    linear_speed_sigma: float,
    angular_speed_sigma: float,
) -> torch.Tensor:
    """Recover the reset pose without stepping, sliding, or hopping again."""
    state = _tracker(env, strict_term_name).state
    recovering = state.landing_detected & ~state.stable_landing & ~state.rule_violation
    error = (
        (state.recovery_joint_error / joint_sigma).square()
        + (state.recovery_root_height_error / height_sigma).square()
        + (state.recovery_orientation_error / orientation_sigma).square()
        + 0.5 * (state.recovery_linear_speed / linear_speed_sigma).square()
        + 0.25 * (state.recovery_angular_speed / angular_speed_sigma).square()
    )
    return torch.where(recovering & state.both_feet_contact, torch.exp(-error), torch.zeros_like(error))


def strict_stable_landing_reward(env, strict_term_name: str) -> torch.Tensor:
    state = _tracker(env, strict_term_name).state
    return _impulse(env, torch.ones(env.num_envs, device=env.device), state.stable_landing_event)


def strict_rule_violation_penalty(env, strict_term_name: str) -> torch.Tensor:
    state = _tracker(env, strict_term_name).state
    return _impulse(env, torch.ones(env.num_envs, device=env.device), state.rule_violation_event)
