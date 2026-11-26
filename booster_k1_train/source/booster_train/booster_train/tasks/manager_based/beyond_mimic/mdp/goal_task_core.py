"""Pure-torch helpers for the goal-conditioned long-jump task."""

from __future__ import annotations

from collections.abc import Sequence

import torch


def sample_uniform_target_distances(
    num_samples: int,
    min_distance: float,
    max_distance: float,
    *,
    device: str | torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample one continuous target distance per environment on the requested device."""
    if num_samples < 0:
        raise ValueError("num_samples must be non-negative")
    if min_distance > max_distance:
        raise ValueError("min_distance must not exceed max_distance")
    if min_distance == max_distance:
        return torch.full((num_samples,), min_distance, device=device)
    return torch.empty(num_samples, device=device).uniform_(
        min_distance, max_distance, generator=generator
    )


def normalize_target_distance(target_distance: torch.Tensor, distance_scale: float) -> torch.Tensor:
    """Normalize physical target distances while preserving ``[E, 1]`` shape."""
    if distance_scale <= 0.0:
        raise ValueError("distance_scale must be positive")
    return target_distance / distance_scale


def smooth_l1(value: torch.Tensor, beta: float) -> torch.Tensor:
    """Element-wise smooth-L1 (Huber) penalty centered at zero."""
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    magnitude = value.abs()
    return torch.where(magnitude < beta, 0.5 * magnitude.square() / beta, magnitude - 0.5 * beta)


def target_distance_score(
    actual_distance: torch.Tensor,
    target_distance: torch.Tensor,
    sigma_distance: float,
) -> torch.Tensor:
    """Gaussian landing score, maximized exactly at the requested distance."""
    if sigma_distance <= 0.0:
        raise ValueError("sigma_distance must be positive")
    error = (actual_distance - target_distance) / sigma_distance
    return torch.exp(-error.square())


def landing_velocity_cost(
    vertical_velocity: torch.Tensor,
    horizontal_velocity: torch.Tensor,
    *,
    vertical_beta: float,
    horizontal_beta: float,
) -> torch.Tensor:
    """Direction-independent landing impact and residual-speed cost."""
    return smooth_l1(vertical_velocity, vertical_beta) + smooth_l1(horizontal_velocity, horizontal_beta)


def goal_success_mask(
    *,
    takeoff_detected: torch.Tensor,
    landing_detected: torch.Tensor,
    stable_landing: torch.Tensor,
    fall: torch.Tensor,
    actual_distance: torch.Tensor,
    target_distance: torch.Tensor,
    lateral_displacement: torch.Tensor,
    distance_tolerance: float,
    lateral_tolerance: float,
) -> torch.Tensor:
    """Goal-conditioned success without changing the physical tracker success."""
    if distance_tolerance < 0.0 or lateral_tolerance < 0.0:
        raise ValueError("success tolerances must be non-negative")
    return (
        takeoff_detected
        & landing_detected
        & stable_landing
        & ~fall
        & ((actual_distance - target_distance).abs() < distance_tolerance)
        & (lateral_displacement.abs() < lateral_tolerance)
    )


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask.to(value.dtype)
    return (value * weight).sum() / weight.sum().clamp_min(1.0)


def masked_std(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Population standard deviation, returning zero for an empty selection."""
    mean = masked_mean(value, mask)
    return torch.sqrt(masked_mean((value - mean).square(), mask).clamp_min(0.0))


class EventLatchTensor:
    """Vectorized one-shot edge detector for monotonic episode flags."""

    def __init__(self, num_envs: int, device: str):
        self.consumed = torch.zeros(num_envs, dtype=torch.bool, device=device)

    def pulse(self, detected: torch.Tensor) -> torch.Tensor:
        event = detected & ~self.consumed
        self.consumed |= detected
        return event

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self.consumed[ids] = False
