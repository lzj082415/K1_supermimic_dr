"""Pure-torch kernels shared by landing rewards and unit tests."""

from __future__ import annotations

import torch


def squat_depth_progress(
    root_height: torch.Tensor,
    previous_max_depth: torch.Tensor,
    eligible: torch.Tensor,
    *,
    standing_root_height: float,
    target_squat_depth: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized newly-achieved squat depth and the updated episode maximum."""
    if target_squat_depth <= 0.0:
        raise ValueError("target_squat_depth must be positive")
    depth = (standing_root_height - root_height).clamp(0.0, target_squat_depth)
    candidate = torch.where(eligible, depth, previous_max_depth)
    updated_max = torch.maximum(previous_max_depth, candidate)
    progress = (updated_max - previous_max_depth) / target_squat_depth
    return progress, updated_max


def knee_flexion_depth(
    joint_position: torch.Tensor,
    initial_joint_position: torch.Tensor,
) -> torch.Tensor:
    """Return positive bilateral knee flexion relative to the episode baseline."""
    if joint_position.shape != initial_joint_position.shape:
        raise ValueError("joint_position and initial_joint_position must have the same shape")
    return (joint_position - initial_joint_position).clamp_min(0.0).amin(dim=-1)


def anti_stagnation_mask(
    standing_episode: torch.Tensor,
    episode_step: torch.Tensor,
    qualified_takeoff: torch.Tensor,
    fall: torch.Tensor,
    minimum_steps: int,
) -> torch.Tensor:
    """Select standing episodes that have remained grounded beyond the grace period."""
    if minimum_steps < 0:
        raise ValueError("minimum_steps must be non-negative")
    return standing_episode & (episode_step > minimum_steps) & ~qualified_takeoff & ~fall


def qualified_airborne_vertical_velocity(
    vertical_velocity: torch.Tensor,
    qualified_takeoff: torch.Tensor,
    both_airborne: torch.Tensor,
    fall: torch.Tensor,
    max_upward_speed: float,
) -> torch.Tensor:
    """Normalize upward velocity only after the strict takeoff gate has passed."""
    if max_upward_speed <= 0.0:
        raise ValueError("max_upward_speed must be positive")
    eligible = qualified_takeoff & both_airborne & ~fall
    upward = vertical_velocity.clamp(min=0.0, max=max_upward_speed) / max_upward_speed
    return torch.where(eligible, upward, torch.zeros_like(upward))


def no_takeoff_timeout_mask(
    timed_out: torch.Tensor,
    qualified_takeoff: torch.Tensor,
) -> torch.Tensor:
    """Select timeouts that ended without a strict airborne takeoff."""
    return timed_out & ~qualified_takeoff


def event_impulse(value: torch.Tensor, event: torch.Tensor, step_dt: float) -> torch.Tensor:
    """Return a one-step value whose RewardManager integral equals ``value``."""
    return torch.where(event, value / step_dt, torch.zeros_like(value))


def impact_quality(
    vertical_velocity: torch.Tensor,
    angular_velocity: torch.Tensor,
    vertical_velocity_sigma: float,
    angular_velocity_sigma: float,
) -> torch.Tensor:
    vertical = vertical_velocity.abs() / vertical_velocity_sigma
    angular = angular_velocity / angular_velocity_sigma
    return torch.exp(-(vertical.square() + angular.square()))


def recovery_quality(
    orientation_error: torch.Tensor,
    vertical_velocity: torch.Tensor,
    horizontal_velocity: torch.Tensor,
    angular_velocity: torch.Tensor,
    orientation_sigma: float,
    vertical_velocity_sigma: float,
    horizontal_velocity_sigma: float,
    angular_velocity_sigma: float,
) -> torch.Tensor:
    error = (
        (orientation_error / orientation_sigma).square()
        + (vertical_velocity / vertical_velocity_sigma).square()
        + (horizontal_velocity / horizontal_velocity_sigma).square()
        + 0.25 * (angular_velocity / angular_velocity_sigma).square()
    )
    return torch.exp(-error)


def landing_recovery_components(
    root_height: torch.Tensor,
    orientation_error: torch.Tensor,
    vertical_velocity: torch.Tensor,
    horizontal_velocity: torch.Tensor,
    angular_velocity: torch.Tensor,
    eligible: torch.Tensor,
    *,
    min_root_height: float,
    height_margin: float,
    orientation_sigma: float,
    vertical_velocity_sigma: float,
    horizontal_velocity_sigma: float,
    angular_velocity_sigma: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return dense recovery score and its height, posture and velocity components."""
    scales = (
        height_margin,
        orientation_sigma,
        vertical_velocity_sigma,
        horizontal_velocity_sigma,
        angular_velocity_sigma,
    )
    if any(scale <= 0.0 for scale in scales):
        raise ValueError("landing recovery scales must be positive")
    height = ((root_height - min_root_height) / height_margin).clamp(0.0, 1.0)
    posture = torch.exp(-((orientation_error / orientation_sigma).square()))
    velocity_error = (
        (vertical_velocity / vertical_velocity_sigma).square()
        + (horizontal_velocity / horizontal_velocity_sigma).square()
        + 0.25 * (angular_velocity / angular_velocity_sigma).square()
    )
    velocity = torch.exp(-velocity_error)
    score = (height + posture + velocity) / 3.0
    zero = torch.zeros_like(score)
    return (
        torch.where(eligible, score, zero),
        torch.where(eligible, height, zero),
        torch.where(eligible, posture, zero),
        torch.where(eligible, velocity, zero),
    )
