"""Phase-aware landing and task rewards for the continuous goal curriculum."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from .goal_commands import GoalCurriculumMotionCommand, TargetJumpDistanceCommand
from .goal_landing_rewards_core import (
    anti_stagnation_mask,
    event_impulse,
    impact_quality,
    knee_flexion_depth,
    landing_recovery_components,
    no_takeoff_timeout_mask,
    qualified_airborne_vertical_velocity,
    recovery_quality,
    squat_depth_progress,
)
from .goal_task_core import masked_mean, smooth_l1, target_distance_score
from .jump_outcomes import JumpOutcomeTracker

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _tracker(env: ManagerBasedRLEnv, term_name: str) -> JumpOutcomeTracker:
    tracker = env.termination_manager.get_term_cfg(term_name).func
    if not isinstance(tracker, JumpOutcomeTracker):
        raise TypeError(f"Termination term '{term_name}' is not JumpOutcomeTracker")
    return tracker


def _motion(env: ManagerBasedRLEnv, command_name: str) -> GoalCurriculumMotionCommand:
    command = env.command_manager.get_term(command_name)
    if not isinstance(command, GoalCurriculumMotionCommand):
        raise TypeError(f"Command term '{command_name}' is not GoalCurriculumMotionCommand")
    return command


def _target(env: ManagerBasedRLEnv, command_name: str) -> TargetJumpDistanceCommand:
    command = env.command_manager.get_term(command_name)
    if not isinstance(command, TargetJumpDistanceCommand):
        raise TypeError(f"Command term '{command_name}' is not TargetJumpDistanceCommand")
    return command


def _impulse(env: ManagerBasedRLEnv, value: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Cancel RewardManager's dt so a configured event weight is a total impulse."""
    return event_impulse(value, event, env.step_dt)


def phase_aware_takeoff_event_reward(
    env: ManagerBasedRLEnv,
    outcome_term_name: str,
    motion_command_name: str,
    minimum_phase_id: int,
) -> torch.Tensor:
    state = _tracker(env, outcome_term_name).state
    phase = _motion(env, motion_command_name).reset_phase_id
    event = state.qualified_takeoff_event & (phase >= minimum_phase_id)
    return _impulse(env, torch.ones(env.num_envs, device=env.device), event)


def bilateral_push_off_shaping(
    env: ManagerBasedRLEnv,
    outcome_term_name: str,
    max_upward_speed: float,
) -> torch.Tensor:
    """Dense pre-takeoff shaping for upward motion while both feet still support the robot."""
    state = _tracker(env, outcome_term_name).state
    eligible = ~state.qualified_takeoff & ~state.fall & state.both_feet_contact
    upward = (state.current_vertical_velocity.clamp(min=0.0, max=max_upward_speed) / max_upward_speed)
    return torch.where(eligible, upward, torch.zeros_like(upward))


class SquatDepthShaping(ManagerTermBase):
    """Reward only newly achieved, safe squat depth on standing-reset episodes."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._max_depth = torch.zeros(env.num_envs, device=env.device)
        self._standing_com_height = torch.zeros(env.num_envs, device=env.device)
        self._baseline_initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._standing_episode = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._preload_success_depth = float(cfg.params["preload_success_depth"])
        asset_name = cfg.params["asset_cfg"].name
        self._body_masses = env.scene[asset_name].data.default_mass.to(env.device)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        outcome_term_name: str,
        motion_command_name: str,
        asset_cfg: SceneEntityCfg,
        standing_phase_id: int,
        min_safe_root_height: float,
        target_squat_depth: float,
        preload_success_depth: float,
        max_orientation_error: float,
    ) -> torch.Tensor:
        state = _tracker(env, outcome_term_name).state
        phase = _motion(env, motion_command_name).reset_phase_id
        del preload_success_depth
        robot = env.scene[asset_cfg.name]
        masses = self._body_masses
        com_height = (
            robot.data.body_com_pos_w[:, :, 2] * masses
        ).sum(dim=-1) / masses.sum(dim=-1).clamp_min(1.0e-6)
        root_height = robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
        standing = phase == standing_phase_id
        initialize = standing & ~self._baseline_initialized
        self._standing_com_height = torch.where(initialize, com_height, self._standing_com_height)
        self._baseline_initialized |= standing
        self._standing_episode |= standing
        eligible = (
            standing
            & state.both_feet_contact
            & ~state.qualified_takeoff
            & ~state.fall
            & (root_height >= min_safe_root_height)
            & (state.current_orientation_error <= max_orientation_error)
        )
        progress, updated_max = squat_depth_progress(
            com_height,
            self._max_depth,
            eligible,
            standing_root_height=self._standing_com_height,
            target_squat_depth=target_squat_depth,
        )
        self._max_depth.copy_(updated_max)
        # RewardManager integrates by dt; cancel it so the configured weight is
        # the total reward for reaching the full target depth once per episode.
        return progress / env.step_dt

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        standing = self._standing_episode[ids]
        log = self._env.extras.setdefault("log", {})
        log["exploration/squat_depth"] = masked_mean(self._max_depth[ids], standing)
        log["jump/squat_depth"] = masked_mean(self._max_depth[ids], standing)
        log["jump/preload_success"] = masked_mean(
            (self._max_depth[ids] >= self._preload_success_depth).float(), standing
        )
        self._max_depth[ids] = 0.0
        self._standing_com_height[ids] = 0.0
        self._baseline_initialized[ids] = False
        self._standing_episode[ids] = False


class PushOffVelocityShaping(ManagerTermBase):
    """Dense upward-velocity reward after a safe standing preload."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._initial_knee_position = torch.zeros((env.num_envs, 2), device=env.device)
        self._baseline_initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._knee_flexed = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._push_attempt = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._standing_episode = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._max_upward_velocity = torch.zeros(env.num_envs, device=env.device)
        self._knee_flexion_threshold = float(cfg.params["knee_flexion_threshold"])
        self._push_attempt_velocity = float(cfg.params["push_attempt_velocity"])

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        outcome_term_name: str,
        motion_command_name: str,
        asset_cfg: SceneEntityCfg,
        standing_phase_id: int,
        knee_flexion_threshold: float,
        push_attempt_velocity: float,
        max_upward_speed: float,
    ) -> torch.Tensor:
        if max_upward_speed <= 0.0:
            raise ValueError("max_upward_speed must be positive")
        state = _tracker(env, outcome_term_name).state
        phase = _motion(env, motion_command_name).reset_phase_id
        del knee_flexion_threshold, push_attempt_velocity
        robot = env.scene[asset_cfg.name]
        knee_position = robot.data.joint_pos[:, asset_cfg.joint_ids]
        standing = phase == standing_phase_id
        initialize = standing & ~self._baseline_initialized
        self._initial_knee_position = torch.where(
            initialize[:, None], knee_position, self._initial_knee_position
        )
        self._baseline_initialized |= standing
        self._standing_episode |= standing
        flexion = knee_flexion_depth(knee_position, self._initial_knee_position)
        self._knee_flexed |= (
            standing
            & state.both_feet_contact
            & ~state.fall
            & (flexion >= self._knee_flexion_threshold)
        )
        eligible = (
            standing
            & self._knee_flexed
            & state.both_feet_contact
            & ~state.qualified_takeoff
            & ~state.fall
        )
        upward = state.current_vertical_velocity.clamp(min=0.0, max=max_upward_speed)
        self._push_attempt |= eligible & (upward >= self._push_attempt_velocity)
        self._max_upward_velocity = torch.where(
            eligible,
            torch.maximum(self._max_upward_velocity, upward),
            self._max_upward_velocity,
        )
        return torch.where(eligible, upward / max_upward_speed, torch.zeros_like(upward))

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        standing = self._standing_episode[ids]
        log = self._env.extras.setdefault("log", {})
        log["exploration/push_off_velocity"] = masked_mean(self._max_upward_velocity[ids], standing)
        log["jump/push_off_attempt"] = masked_mean(self._push_attempt[ids].float(), standing)
        self._initial_knee_position[ids] = 0.0
        self._baseline_initialized[ids] = False
        self._knee_flexed[ids] = False
        self._push_attempt[ids] = False
        self._standing_episode[ids] = False
        self._max_upward_velocity[ids] = 0.0


def standing_anti_stagnation_penalty(
    env: ManagerBasedRLEnv,
    outcome_term_name: str,
    minimum_steps: int,
) -> torch.Tensor:
    """Return a per-step unit penalty after a standing jump exploration grace period."""
    state = _tracker(env, outcome_term_name).state
    mask = anti_stagnation_mask(
        state.normal_standing_episode,
        env.episode_length_buf,
        state.qualified_takeoff,
        state.fall,
        minimum_steps,
    )
    # Cancel RewardManager's dt so weight=-0.01 is exactly -0.01 per step.
    return mask.float() / env.step_dt


def qualified_airborne_push_off_reward(
    env: ManagerBasedRLEnv,
    outcome_term_name: str,
    max_upward_speed: float,
) -> torch.Tensor:
    """Reward upward velocity only after Qualified Takeoff is already true."""
    state = _tracker(env, outcome_term_name).state
    return qualified_airborne_vertical_velocity(
        state.current_vertical_velocity,
        state.qualified_takeoff,
        state.both_airborne,
        state.fall,
        max_upward_speed,
    )


def no_takeoff_timeout_penalty(
    env: ManagerBasedRLEnv,
    outcome_term_name: str,
    timeout_term_name: str,
) -> torch.Tensor:
    """One-shot timeout penalty when a standing episode never qualified."""
    state = _tracker(env, outcome_term_name).state
    event = no_takeoff_timeout_mask(
        env.termination_manager.get_term(timeout_term_name),
        state.qualified_takeoff,
    )
    # Landing-bootstrap episodes intentionally begin post-takeoff and must not
    # be penalized for lacking a takeoff event fabricated by the reset.
    event &= state.normal_standing_episode
    return _impulse(env, torch.ones(env.num_envs, device=env.device), event)


def qualified_takeoff_progress_shaping(
    env: ManagerBasedRLEnv,
    outcome_term_name: str,
    com_height_scale: float,
    foot_clearance_scale: float,
) -> torch.Tensor:
    """Shape only physical progress toward the existing Qualified Takeoff gates."""
    state = _tracker(env, outcome_term_name).state
    eligible = (
        state.takeoff_detected
        & state.both_airborne
        & ~state.qualified_takeoff
        & ~state.fall
    )
    com_score = (state.max_com_height_gain / com_height_scale).clamp(0.0, 1.0)
    foot_score = (state.min_foot_clearance / foot_clearance_scale).clamp(0.0, 1.0)
    progress = 0.5 * (com_score + foot_score)
    return torch.where(eligible, progress, torch.zeros_like(progress))



def phase_aware_target_distance_reward(
    env: ManagerBasedRLEnv,
    outcome_term_name: str,
    motion_command_name: str,
    target_command_name: str,
    standing_phase_id: int,
    sigma_distance: float,
) -> torch.Tensor:
    state = _tracker(env, outcome_term_name).state
    phase = _motion(env, motion_command_name).reset_phase_id
    target = _target(env, target_command_name).target_distance[:, 0]
    score = target_distance_score(state.forward_jump_distance, target, sigma_distance)
    event = state.landing_event & (phase == standing_phase_id)
    return _impulse(env, score, event)


def lateral_landing_penalty(
    env: ManagerBasedRLEnv,
    outcome_term_name: str,
    huber_beta: float,
) -> torch.Tensor:
    state = _tracker(env, outcome_term_name).state
    return _impulse(env, smooth_l1(state.lateral_displacement, huber_beta), state.landing_event)


def prelanding_posture_reward(
    env: ManagerBasedRLEnv,
    outcome_term_name: str,
    orientation_sigma: float,
    angular_velocity_sigma: float,
) -> torch.Tensor:
    state = _tracker(env, outcome_term_name).state
    airborne = state.qualified_takeoff & ~state.landing_detected & ~state.fall
    orientation = state.current_orientation_error / orientation_sigma
    angular = state.current_angular_velocity / angular_velocity_sigma
    score = torch.exp(-(orientation.square() + 0.25 * angular.square()))
    return torch.where(airborne, score, torch.zeros_like(score))


def first_feet_contact_reward(env: ManagerBasedRLEnv, outcome_term_name: str) -> torch.Tensor:
    state = _tracker(env, outcome_term_name).state
    return _impulse(
        env,
        torch.ones(env.num_envs, device=env.device),
        state.landing_event,
    )


def impact_quality_reward(
    env: ManagerBasedRLEnv,
    outcome_term_name: str,
    vertical_velocity_sigma: float,
    angular_velocity_sigma: float,
) -> torch.Tensor:
    state = _tracker(env, outcome_term_name).state
    score = impact_quality(
        state.landing_vertical_velocity,
        state.landing_angular_velocity,
        vertical_velocity_sigma,
        angular_velocity_sigma,
    )
    return _impulse(env, score, state.landing_event)


def post_contact_recovery_reward(
    env: ManagerBasedRLEnv,
    outcome_term_name: str,
    orientation_sigma: float,
    vertical_velocity_sigma: float,
    horizontal_velocity_sigma: float,
    angular_velocity_sigma: float,
) -> torch.Tensor:
    state = _tracker(env, outcome_term_name).state
    recovering = state.landing_detected & ~state.stable_landing & ~state.fall & state.both_feet_contact
    score = recovery_quality(
        state.current_orientation_error,
        state.current_vertical_velocity,
        state.current_horizontal_velocity,
        state.current_angular_velocity,
        orientation_sigma,
        vertical_velocity_sigma,
        horizontal_velocity_sigma,
        angular_velocity_sigma,
    )
    return torch.where(recovering, score, torch.zeros_like(score))


class LandingRecoveryShaping(ManagerTermBase):
    """Dense post-landing recovery reward plus episode-level physical logs."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        n, device = env.num_envs, env.device
        self._robot = env.scene[cfg.params["asset_cfg"].name]
        self._height_sum = torch.zeros(n, device=device)
        self._velocity_sum = torch.zeros(n, device=device)
        self._recovery_steps = torch.zeros(n, device=device)
        self._nonfoot_contact_steps = torch.zeros(n, device=device)
        self._max_stable_progress = torch.zeros(n, device=device)
        self._had_landing = torch.zeros(n, dtype=torch.bool, device=device)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        outcome_term_name: str,
        asset_cfg: SceneEntityCfg,
        min_root_height: float,
        height_margin: float,
        orientation_sigma: float,
        vertical_velocity_sigma: float,
        horizontal_velocity_sigma: float,
        angular_velocity_sigma: float,
    ) -> torch.Tensor:
        del asset_cfg
        state = _tracker(env, outcome_term_name).state
        root_height = self._robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
        landed = state.landing_detected
        eligible = landed & state.both_feet_contact & ~state.invalid_contact & ~state.fall
        score, _, _, _ = landing_recovery_components(
            root_height,
            state.current_orientation_error,
            state.current_vertical_velocity,
            state.current_horizontal_velocity,
            state.current_angular_velocity,
            eligible,
            min_root_height=min_root_height,
            height_margin=height_margin,
            orientation_sigma=orientation_sigma,
            vertical_velocity_sigma=vertical_velocity_sigma,
            horizontal_velocity_sigma=horizontal_velocity_sigma,
            angular_velocity_sigma=angular_velocity_sigma,
        )
        linear_speed = torch.sqrt(
            state.current_vertical_velocity.square() + state.current_horizontal_velocity.square()
        )
        landed_weight = landed.to(root_height.dtype)
        self._height_sum += root_height * landed_weight
        self._velocity_sum += linear_speed * landed_weight
        self._recovery_steps += landed_weight
        post_landing_nonfoot = landed & state.invalid_contact & state.fall_event
        self._nonfoot_contact_steps += post_landing_nonfoot.to(root_height.dtype)
        self._max_stable_progress = torch.maximum(self._max_stable_progress, state.stable_progress)
        self._had_landing |= landed
        return score

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        count = self._recovery_steps[ids].clamp_min(1.0)
        had_landing = self._had_landing[ids]
        log = self._env.extras.setdefault("log", {})
        log["landing/recovery_height"] = masked_mean(self._height_sum[ids] / count, had_landing)
        log["landing/recovery_velocity"] = masked_mean(self._velocity_sum[ids] / count, had_landing)
        log["landing/nonfoot_contact_duration"] = (
            self._nonfoot_contact_steps[ids].mean() * self._env.step_dt
        )
        log["landing/stable_progress"] = masked_mean(self._max_stable_progress[ids], had_landing)
        self._height_sum[ids] = 0.0
        self._velocity_sum[ids] = 0.0
        self._recovery_steps[ids] = 0.0
        self._nonfoot_contact_steps[ids] = 0.0
        self._max_stable_progress[ids] = 0.0
        self._had_landing[ids] = False


def post_landing_nonfoot_contact_penalty(
    env: ManagerBasedRLEnv,
    outcome_term_name: str,
) -> torch.Tensor:
    """Small per-step penalty for a non-foot contact after landing."""
    state = _tracker(env, outcome_term_name).state
    return (state.landing_detected & state.invalid_contact & state.fall_event).float()


def stable_landing_event_reward(env: ManagerBasedRLEnv, outcome_term_name: str) -> torch.Tensor:
    state = _tracker(env, outcome_term_name).state
    return _impulse(
        env,
        torch.ones(env.num_envs, device=env.device),
        state.stable_landing_event,
    )


def fall_event_penalty(env: ManagerBasedRLEnv, outcome_term_name: str) -> torch.Tensor:
    state = _tracker(env, outcome_term_name).state
    return _impulse(
        env,
        torch.ones(env.num_envs, device=env.device),
        state.fall_event,
    )
