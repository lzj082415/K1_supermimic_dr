"""Pure-torch state transitions for the goal-conditioned jump curriculum."""

from __future__ import annotations

import torch


RESET_PHASE_NAMES = (
    "landing-10",
    "mid-flight",
    "landing-20",
    "takeoff",
    "landing-30",
    "pre-takeoff",
    "standing",
)
# Calibrated from the 199-frame, 50 Hz K1 long-jump reference:
# takeoff is around 110--115 and first ground contact around 135.
RESET_PHASE_FRAMES = (125, 120, 115, 110, 105, 100, 0)


def phase_sampling_probabilities(
    frontier: int,
    num_phases: int,
    frontier_fraction: float,
    *,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Mix the current frontier with all already-mastered easier reset phases."""
    if not 0 <= frontier < num_phases:
        raise ValueError("frontier must index a configured reset phase")
    if not 0.0 <= frontier_fraction <= 1.0:
        raise ValueError("frontier_fraction must be in [0, 1]")
    probs = torch.zeros(num_phases, device=device)
    if frontier == 0:
        probs[0] = 1.0
    else:
        probs[:frontier] = (1.0 - frontier_fraction) / frontier
        probs[frontier] = frontier_fraction
    return probs


def sample_phase_ids(
    num_samples: int,
    frontier: int,
    num_phases: int,
    frontier_fraction: float,
    *,
    device: str | torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    probs = phase_sampling_probabilities(frontier, num_phases, frontier_fraction, device=device)
    return torch.multinomial(probs, num_samples, replacement=True, generator=generator)


def scheduled_frontier_fraction(
    common_step: int,
    warmup_steps: int,
    warmup_frontier_fraction: float,
    default_frontier_fraction: float,
) -> float:
    """Select the reset-frontier fraction for an environment-step warmup."""
    if warmup_steps < 0:
        raise ValueError("warmup_steps must be non-negative")
    if not 0.0 <= warmup_frontier_fraction <= 1.0:
        raise ValueError("warmup_frontier_fraction must be in [0, 1]")
    if not 0.0 <= default_frontier_fraction <= 1.0:
        raise ValueError("default_frontier_fraction must be in [0, 1]")
    return warmup_frontier_fraction if common_step < warmup_steps else default_frontier_fraction


def qualified_takeoff_reset_fraction(
    qualified_takeoff_rate: float,
    threshold: float,
    initial_standing_fraction: float,
    expanded_standing_fraction: float,
) -> float:
    """Increase standing-reset exposure only after real takeoff is discovered."""
    if not 0.0 <= qualified_takeoff_rate <= 1.0:
        raise ValueError("qualified_takeoff_rate must be in [0, 1]")
    if not 0.0 <= threshold <= 1.0:
        raise ValueError("threshold must be in [0, 1]")
    if not 0.0 <= initial_standing_fraction <= 1.0:
        raise ValueError("initial_standing_fraction must be in [0, 1]")
    if not 0.0 <= expanded_standing_fraction <= 1.0:
        raise ValueError("expanded_standing_fraction must be in [0, 1]")
    return expanded_standing_fraction if qualified_takeoff_rate > threshold else initial_standing_fraction


def distance_bucket_probabilities(
    frontier_index: int,
    max_index: int,
    easy_fraction: float,
    frontier_fraction: float,
    harder_fraction: float,
    *,
    device: str | torch.device = "cpu",
) -> torch.Tensor:
    """Return easy/current/slightly-harder probabilities over discrete distance buckets."""
    if not 0 <= frontier_index <= max_index:
        raise ValueError("frontier_index must be inside the distance bucket range")
    total = easy_fraction + frontier_fraction + harder_fraction
    if abs(total - 1.0) > 1.0e-6 or min(easy_fraction, frontier_fraction, harder_fraction) < 0.0:
        raise ValueError("distance sampling fractions must be non-negative and sum to one")
    probs = torch.zeros(max_index + 1, device=device)
    if frontier_index == 0:
        probs[0] += easy_fraction
    else:
        probs[:frontier_index] += easy_fraction / frontier_index
    probs[frontier_index] += frontier_fraction
    probs[min(frontier_index + 1, max_index)] += harder_fraction
    return probs


def sample_distance_buckets(
    num_samples: int,
    frontier_index: int,
    max_index: int,
    fractions: tuple[float, float, float],
    *,
    device: str | torch.device,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    probs = distance_bucket_probabilities(frontier_index, max_index, *fractions, device=device)
    return torch.multinomial(probs, num_samples, replacement=True, generator=generator)


def skill_frontier_delta(
    *,
    stable_rate: float,
    fall_rate: float,
    promote_stable_rate: float,
    promote_max_fall_rate: float,
    regress_stable_rate: float,
    regress_fall_rate: float,
) -> int:
    """Return +1 promote, -1 regress, or 0 hold for a backward reset frontier."""
    if stable_rate >= promote_stable_rate and fall_rate <= promote_max_fall_rate:
        return 1
    if stable_rate < regress_stable_rate or fall_rate > regress_fall_rate:
        return -1
    return 0


def standing_skill_gate(
    *,
    takeoff_rate: float,
    landing_rate: float,
    stable_rate: float,
    fall_rate: float,
    min_takeoff_rate: float,
    min_landing_rate: float,
    min_stable_rate: float,
    max_fall_rate: float,
) -> bool:
    return (
        takeoff_rate >= min_takeoff_rate
        and landing_rate >= min_landing_rate
        and stable_rate >= min_stable_rate
        and fall_rate <= max_fall_rate
    )


def distance_frontier_can_promote(
    *,
    frontier_success_rate: float,
    stable_rate: float,
    fall_rate: float,
    previous_frontier_success_rate: float,
    min_frontier_success_rate: float,
    min_stable_rate: float,
    max_fall_rate: float,
    allowed_success_drop: float,
) -> bool:
    """Hardest-bucket promotion gate with explicit regression protection."""
    declining = (
        previous_frontier_success_rate >= 0.0
        and frontier_success_rate < previous_frontier_success_rate - allowed_success_drop
    )
    return (
        not declining
        and frontier_success_rate >= min_frontier_success_rate
        and stable_rate >= min_stable_rate
        and fall_rate <= max_fall_rate
    )


def curriculum_stage(frontier: int, num_phases: int, distance_enabled: bool, d_max: float, final_distance: float) -> int:
    """Map competence to the six user-facing workflow stages."""
    if not distance_enabled:
        if frontier == 0:
            return 1
        if frontier < num_phases - 1:
            return 2
        return 3
    if d_max <= 0.10 + 1.0e-6:
        return 4
    if d_max < final_distance - 1.0e-6:
        return 5
    return 6


def scheduled_weights(
    *,
    frontier: int,
    num_phases: int,
    distance_enabled: bool,
    d_max: float,
    final_distance: float,
    high_fall: bool,
) -> dict[str, float]:
    """Competence-driven reward and imitation schedule."""
    skill_progress = frontier / max(num_phases - 1, 1)
    distance_progress = min(max(d_max / max(final_distance, 1.0e-6), 0.0), 1.0) if distance_enabled else 0.0
    competence = skill_progress if not distance_enabled else 1.0 + distance_progress
    style_scale = max(0.05, 1.0 - 0.475 * competence)

    if distance_enabled:
        distance = 4.0 + 6.0 * distance_progress
        dense_scale = 1.0 - 0.75 * distance_progress
    else:
        distance = 2.0
        dense_scale = 1.0

    landing_boost = 1.25 if high_fall else 1.0
    return {
        "task_takeoff": 5.0 if frontier >= 3 else 0.0,
        "task_distance": 0.5 if not distance_enabled else distance,
        "landing_preposture": 2.0 * dense_scale * landing_boost,
        "landing_first_contact": 5.0 * dense_scale,
        "landing_impact": 4.0 * dense_scale * landing_boost,
        "landing_recovery": 3.0 * dense_scale * landing_boost,
        "task_stable": 10.0,
        "task_fall": -10.0,
        "motion_body_ori": 0.3 * style_scale,
        "motion_trunk_ori": 0.5 * style_scale,
        "motion_foot_ori": 0.1 * style_scale,
        "mirror_leg": 1.0 * style_scale,
    }


def domain_randomization_stage(
    *,
    frontier: int,
    num_phases: int,
    distance_enabled: bool,
    d_max: float,
    final_distance: float,
) -> int:
    """0=minimal, 1=delay/mass/friction, 2=push/noise, 3=terrain variation."""
    if not distance_enabled and frontier < num_phases - 1:
        return 0
    if not distance_enabled:
        return 1
    if d_max < 0.5 * final_distance:
        return 2
    return 3


class CurriculumCounters:
    """Vectorized episode counters used by the simulator adapter and pure tests."""

    def __init__(self, num_phases: int, num_distance_buckets: int, device: str):
        self.phase_episode = torch.zeros(num_phases, device=device)
        self.phase_takeoff = torch.zeros(num_phases, device=device)
        self.phase_landing = torch.zeros(num_phases, device=device)
        self.phase_stable = torch.zeros(num_phases, device=device)
        self.phase_fall = torch.zeros(num_phases, device=device)
        self.distance_episode = torch.zeros(num_distance_buckets, device=device)
        self.distance_success = torch.zeros(num_distance_buckets, device=device)
        self.distance_stable = torch.zeros(num_distance_buckets, device=device)
        self.distance_fall = torch.zeros(num_distance_buckets, device=device)

    @staticmethod
    def _add(destination: torch.Tensor, index: torch.Tensor, value: torch.Tensor) -> None:
        destination.scatter_add_(0, index, value.to(destination.dtype))

    def add_skill(
        self,
        phase_id: torch.Tensor,
        valid: torch.Tensor,
        takeoff: torch.Tensor,
        landing: torch.Tensor,
        stable: torch.Tensor,
        fall: torch.Tensor,
    ) -> None:
        ids = phase_id[valid]
        one = torch.ones_like(ids, dtype=self.phase_episode.dtype)
        self._add(self.phase_episode, ids, one)
        self._add(self.phase_takeoff, ids, takeoff[valid])
        self._add(self.phase_landing, ids, landing[valid])
        self._add(self.phase_stable, ids, stable[valid])
        self._add(self.phase_fall, ids, fall[valid])

    def add_distance(
        self,
        bucket_id: torch.Tensor,
        valid: torch.Tensor,
        success: torch.Tensor,
        stable: torch.Tensor,
        fall: torch.Tensor,
    ) -> None:
        ids = bucket_id[valid]
        one = torch.ones_like(ids, dtype=self.distance_episode.dtype)
        self._add(self.distance_episode, ids, one)
        self._add(self.distance_success, ids, success[valid])
        self._add(self.distance_stable, ids, stable[valid])
        self._add(self.distance_fall, ids, fall[valid])

    def clear_skill(self) -> None:
        for value in (self.phase_episode, self.phase_takeoff, self.phase_landing, self.phase_stable, self.phase_fall):
            value.zero_()

    def clear_distance(self) -> None:
        for value in (self.distance_episode, self.distance_success, self.distance_stable, self.distance_fall):
            value.zero_()
