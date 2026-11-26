"""Goal-conditioned rewards backed exclusively by ``JumpOutcomeTracker``."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

from .goal_commands import TargetJumpDistanceCommand
from .goal_task_core import (
    EventLatchTensor,
    goal_success_mask,
    landing_velocity_cost,
    masked_mean,
    masked_std,
    smooth_l1,
    target_distance_score,
)
from .jump_outcomes import JumpOutcomeTracker

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg


def _outcome_tracker(env: ManagerBasedRLEnv, outcome_term_name: str) -> JumpOutcomeTracker:
    tracker = env.termination_manager.get_term_cfg(outcome_term_name).func
    if not isinstance(tracker, JumpOutcomeTracker):
        raise TypeError(f"Termination term '{outcome_term_name}' is not JumpOutcomeTracker")
    return tracker


def _target_command(env: ManagerBasedRLEnv, command_name: str) -> TargetJumpDistanceCommand:
    command = env.command_manager.get_term(command_name)
    if not isinstance(command, TargetJumpDistanceCommand):
        raise TypeError(f"Command term '{command_name}' is not TargetJumpDistanceCommand")
    return command


class _OneShotOutcomeReward(ManagerTermBase):
    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._latch = EventLatchTensor(env.num_envs, env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        self._latch.reset(env_ids)

    def _event(self, detected: torch.Tensor) -> torch.Tensor:
        return self._latch.pulse(detected)

    def _impulse(self, value: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
        # RewardManager multiplies every term by dt. Cancel it so a config
        # weight denotes the total magnitude of this one-frame event.
        return torch.where(event, value / self._env.step_dt, torch.zeros_like(value))


class TakeoffEventReward(_OneShotOutcomeReward):
    def __call__(self, env: ManagerBasedRLEnv, outcome_term_name: str) -> torch.Tensor:
        state = _outcome_tracker(env, outcome_term_name).state
        event = self._event(state.qualified_takeoff)
        return self._impulse(torch.ones(env.num_envs, device=env.device), event)


class TargetLandingDistanceReward(_OneShotOutcomeReward):
    def __call__(
        self,
        env: ManagerBasedRLEnv,
        outcome_term_name: str,
        command_name: str,
        sigma_distance: float,
    ) -> torch.Tensor:
        state = _outcome_tracker(env, outcome_term_name).state
        target = _target_command(env, command_name).target_distance.squeeze(-1)
        score = target_distance_score(state.forward_jump_distance, target, sigma_distance)
        return self._impulse(score, self._event(state.landing_detected))


class LateralLandingPenalty(_OneShotOutcomeReward):
    def __call__(self, env: ManagerBasedRLEnv, outcome_term_name: str, huber_beta: float) -> torch.Tensor:
        state = _outcome_tracker(env, outcome_term_name).state
        cost = smooth_l1(state.lateral_displacement, huber_beta)
        return self._impulse(cost, self._event(state.landing_detected))


class StableLandingReward(_OneShotOutcomeReward):
    def __call__(self, env: ManagerBasedRLEnv, outcome_term_name: str) -> torch.Tensor:
        state = _outcome_tracker(env, outcome_term_name).state
        event = self._event(state.stable_landing)
        return self._impulse(torch.ones(env.num_envs, device=env.device), event)


class FallEventPenalty(_OneShotOutcomeReward):
    def __call__(self, env: ManagerBasedRLEnv, outcome_term_name: str) -> torch.Tensor:
        state = _outcome_tracker(env, outcome_term_name).state
        event = self._event(state.fall)
        return self._impulse(torch.ones(env.num_envs, device=env.device), event)


class LandingVelocityPenalty(_OneShotOutcomeReward):
    def __call__(
        self,
        env: ManagerBasedRLEnv,
        outcome_term_name: str,
        vertical_huber_beta: float,
        horizontal_huber_beta: float,
    ) -> torch.Tensor:
        state = _outcome_tracker(env, outcome_term_name).state
        cost = landing_velocity_cost(
            state.landing_vertical_velocity,
            state.landing_horizontal_velocity,
            vertical_beta=vertical_huber_beta,
            horizontal_beta=horizontal_huber_beta,
        )
        return self._impulse(cost, self._event(state.landing_detected))


class GoalRewardLogger(ManagerTermBase):
    """Zero-valued final reward term recording goal and reward decomposition metrics."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        params = cfg.params
        self._outcome_term_name = params["outcome_term_name"]
        self._command_name = params["command_name"]
        self._distance_tolerance = params["distance_tolerance"]
        self._lateral_tolerance = params["lateral_tolerance"]
        self._target_buckets = tuple(params["target_buckets"])
        self._component_terms = dict(params["component_terms"])
        self._category_terms = {key: tuple(value) for key, value in params["category_terms"].items()}
        tracked_names = set(self._component_terms.values())
        for names in self._category_terms.values():
            tracked_names.update(names)
        self._episode_sums = {
            name: torch.zeros(env.num_envs, device=env.device) for name in tracked_names
        }
        self._term_indices: dict[str, int] | None = None
        self.goal_success = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        env.goal_success = self.goal_success

    def _resolve_indices(self, env: ManagerBasedRLEnv) -> None:
        if self._term_indices is not None:
            return
        active = env.reward_manager.active_terms
        missing = set(self._episode_sums).difference(active)
        if missing:
            raise ValueError(f"GoalRewardLogger references unknown reward terms: {sorted(missing)}")
        self._term_indices = {name: active.index(name) for name in self._episode_sums}

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        outcome_term_name: str,
        command_name: str,
        distance_tolerance: float,
        lateral_tolerance: float,
        target_buckets: tuple[float, ...],
        component_terms: dict[str, str],
        category_terms: dict[str, tuple[str, ...]],
    ) -> torch.Tensor:
        del outcome_term_name, command_name, distance_tolerance, lateral_tolerance
        del target_buckets, component_terms, category_terms
        self._resolve_indices(env)
        assert self._term_indices is not None
        for name, index in self._term_indices.items():
            self._episode_sums[name] += env.reward_manager._step_reward[:, index] * env.step_dt

        state = _outcome_tracker(env, self._outcome_term_name).state
        target = _target_command(env, self._command_name).target_distance.squeeze(-1)
        self.goal_success.copy_(
            goal_success_mask(
                takeoff_detected=state.qualified_takeoff,
                landing_detected=state.landing_detected,
                stable_landing=state.stable_landing,
                fall=state.fall,
                actual_distance=state.forward_jump_distance,
                target_distance=target,
                lateral_displacement=state.lateral_displacement,
                distance_tolerance=self._distance_tolerance,
                lateral_tolerance=self._lateral_tolerance,
            )
        )
        return torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        state = _outcome_tracker(self._env, self._outcome_term_name).state
        target = _target_command(self._env, self._command_name).target_distance.squeeze(-1)
        target_i = target[ids]
        landing = state.landing_detected[ids]
        actual = state.forward_jump_distance[ids]
        lateral = state.lateral_displacement[ids].abs()
        abs_error = (actual - target_i).abs()
        log = self._env.extras["log"]
        log.update(
            {
                # Canonical Phase-8 names. Keep the older explicit aggregation
                # suffixes below for backward-compatible dashboards.
                "goal/target_distance": target_i.mean(),
                "goal/actual_distance": masked_mean(actual, landing),
                "goal/distance_error": masked_mean(abs_error, landing),
                "goal/target_distance_mean": target_i.mean(),
                "goal/actual_distance_mean": masked_mean(actual, landing),
                "goal/actual_distance_std": masked_std(actual, landing),
                "goal/absolute_distance_error_mean": masked_mean(abs_error, landing),
                "goal/absolute_distance_error_std": masked_std(abs_error, landing),
                "goal/lateral_error_mean": masked_mean(lateral, landing),
                "goal/takeoff_rate": state.qualified_takeoff[ids].float().mean(),
                "goal/first_contact_rate": landing.float().mean(),
                "goal/landing_rate": landing.float().mean(),
                "goal/stable_landing_rate": state.stable_landing[ids].float().mean(),
                "goal/fall_rate": state.fall[ids].float().mean(),
                "goal/success_rate": self.goal_success[ids].float().mean(),
                "goal/impact_vz": masked_mean(state.landing_vertical_velocity[ids].abs(), landing),
                "goal/impact_ang_vel": masked_mean(state.landing_angular_velocity[ids], landing),
                "goal/recovery_steps": masked_mean(
                    state.recovery_steps[ids].clamp_min(0).float(), state.stable_landing[ids]
                ),
            }
        )
        controller = getattr(self._env, "goal_curriculum", None)
        if controller is not None:
            log.update(
                {
                    "curriculum/stage": float(controller.stage),
                    "curriculum/reset_phase_frontier": float(controller.frontier),
                    "curriculum/d_max": float(controller.d_max if controller.distance_enabled else 0.0),
                    "curriculum/frontier_success_rate": float(controller.frontier_success_rate),
                    "curriculum/domain_randomization_stage": float(controller.domain_stage),
                }
            )

        normalizer = self._env.max_episode_length_s
        for log_name, term_name in self._component_terms.items():
            log[f"reward/{log_name}"] = self._episode_sums[term_name][ids].mean() / normalizer
        for category, term_names in self._category_terms.items():
            total = torch.zeros_like(self._episode_sums[term_names[0]][ids])
            for term_name in term_names:
                total += self._episode_sums[term_name][ids]
            log[f"reward/{category}_total"] = total.mean() / normalizer

        for bucket in self._target_buckets:
            bucket_mask = torch.isclose(target_i, torch.as_tensor(bucket, device=target_i.device), atol=1.0e-6)
            key = f"goal_bucket/{bucket:.2f}"
            log[f"{key}/env_fraction"] = bucket_mask.float().mean()
            log[f"{key}/success_rate"] = masked_mean(self.goal_success[ids].float(), bucket_mask)
            log[f"{key}/actual_distance_mean"] = masked_mean(actual, bucket_mask & landing)
            log[f"{key}/absolute_distance_error_mean"] = masked_mean(abs_error, bucket_mask & landing)

        for values in self._episode_sums.values():
            values[ids] = 0.0
        self.goal_success[ids] = False
