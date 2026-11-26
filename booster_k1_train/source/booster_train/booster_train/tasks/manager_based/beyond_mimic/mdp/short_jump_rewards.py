"""Phase-aware rewards for reference-guided short jumps."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply_inverse, quat_error_magnitude

from .commands import MotionCommand
from .goal_task_core import smooth_l1, target_distance_score
from .jump_outcomes import JumpOutcomeTracker
from .jump_outcomes_core import heading_xy_from_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _motion(env: ManagerBasedRLEnv, command_name: str) -> MotionCommand:
    command = env.command_manager.get_term(command_name)
    if not isinstance(command, MotionCommand):
        raise TypeError(f"Command term '{command_name}' is not MotionCommand")
    return command


def _tracker(env: ManagerBasedRLEnv, term_name: str) -> JumpOutcomeTracker:
    tracker = env.termination_manager.get_term_cfg(term_name).func
    if not isinstance(tracker, JumpOutcomeTracker):
        raise TypeError(f"Termination term '{term_name}' is not JumpOutcomeTracker")
    return tracker


def _event_impulse(env: ManagerBasedRLEnv, value: torch.Tensor, event: torch.Tensor) -> torch.Tensor:
    """Cancel RewardManager's dt so event weights are episode-level impulses."""
    return value * event.to(value.dtype) / env.step_dt


def _phase(command: MotionCommand, start_frame: int, end_frame: int) -> torch.Tensor:
    return (command.time_steps >= start_frame) & (command.time_steps <= end_frame)


def _contact_state(
    env: ManagerBasedRLEnv,
    feet_sensor_cfg: SceneEntityCfg,
    invalid_contact_sensor_cfg: SceneEntityCfg,
    force_threshold: float,
    invalid_contact_threshold: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    feet_sensor: ContactSensor = env.scene.sensors[feet_sensor_cfg.name]
    foot_forces = (
        feet_sensor.data.net_forces_w_history[:, :, feet_sensor_cfg.body_ids]
        .norm(dim=-1)
        .amax(dim=1)
    )
    invalid_sensor: ContactSensor = env.scene.sensors[invalid_contact_sensor_cfg.name]
    invalid_forces = (
        invalid_sensor.data.net_forces_w_history[:, :, invalid_contact_sensor_cfg.body_ids]
        .norm(dim=-1)
        .amax(dim=1)
    )
    both_contact = (foot_forces > force_threshold).all(dim=-1)
    both_airborne = (foot_forces <= force_threshold).all(dim=-1)
    no_invalid_contact = (invalid_forces <= invalid_contact_threshold).all(dim=-1)
    return both_contact, both_airborne, no_invalid_contact


def preparation_bilateral_contact_reward(
    env: ManagerBasedRLEnv,
    command_name: str,
    feet_sensor_cfg: SceneEntityCfg,
    invalid_contact_sensor_cfg: SceneEntityCfg,
    start_frame: int,
    end_frame: int,
    force_threshold: float = 1.0,
    invalid_contact_threshold: float = 10.0,
) -> torch.Tensor:
    """Keep both feet planted throughout the preparation and squat phase."""
    command = _motion(env, command_name)
    both_contact, _, valid = _contact_state(
        env, feet_sensor_cfg, invalid_contact_sensor_cfg, force_threshold, invalid_contact_threshold
    )
    return (_phase(command, start_frame, end_frame) & both_contact & valid).float()


def reference_forward_velocity_tracking(
    env: ManagerBasedRLEnv,
    command_name: str,
    start_frame: int,
    end_frame: int,
    std: float,
    feet_sensor_cfg: SceneEntityCfg,
    invalid_contact_sensor_cfg: SceneEntityCfg,
    contact_mode: str,
    force_threshold: float = 1.0,
    invalid_contact_threshold: float = 10.0,
) -> torch.Tensor:
    """Track signed forward speed in each pose's heading frame."""
    if std <= 0.0:
        raise ValueError("std must be positive")
    if contact_mode not in {"contact", "airborne", "any"}:
        raise ValueError("contact_mode must be 'contact', 'airborne', or 'any'")
    command = _motion(env, command_name)
    both_contact, both_airborne, valid = _contact_state(
        env, feet_sensor_cfg, invalid_contact_sensor_cfg, force_threshold, invalid_contact_threshold
    )
    reference_heading = heading_xy_from_quat(command.anchor_quat_w)
    robot_heading = heading_xy_from_quat(command.robot_anchor_quat_w)
    reference_speed = (command.anchor_lin_vel_w[:, :2] * reference_heading).sum(dim=-1)
    robot_speed = (command.robot_anchor_lin_vel_w[:, :2] * robot_heading).sum(dim=-1)
    score = torch.exp(-((robot_speed - reference_speed) / std).square())
    contact_gate = {
        "contact": both_contact,
        "airborne": both_airborne,
        "any": torch.ones_like(valid),
    }[contact_mode]
    active = _phase(command, start_frame, end_frame) & contact_gate & valid
    return torch.where(active, score, torch.zeros_like(score))


def reference_vertical_velocity_tracking(
    env: ManagerBasedRLEnv,
    command_name: str,
    start_frame: int,
    end_frame: int,
    std: float,
) -> torch.Tensor:
    """Track root vertical velocity through push-off without a contact hard gate."""
    if std <= 0.0:
        raise ValueError("std must be positive")
    command = _motion(env, command_name)
    error = command.robot_anchor_lin_vel_w[:, 2] - command.anchor_lin_vel_w[:, 2]
    score = torch.exp(-((error / std).square()))
    return torch.where(_phase(command, start_frame, end_frame), score, torch.zeros_like(score))


def airborne_trunk_orientation_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    feet_sensor_cfg: SceneEntityCfg,
    invalid_contact_sensor_cfg: SceneEntityCfg,
    beta: float,
    start_frame: int,
    end_frame: int,
    force_threshold: float = 1.0,
    invalid_contact_threshold: float = 10.0,
) -> torch.Tensor:
    """Non-saturating trunk orientation error while both feet are airborne."""
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    command = _motion(env, command_name)
    _, both_airborne, valid = _contact_state(
        env, feet_sensor_cfg, invalid_contact_sensor_cfg, force_threshold, invalid_contact_threshold
    )
    error = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w)
    penalty = smooth_l1(error, beta) / beta
    active = _phase(command, start_frame, end_frame) & both_airborne & valid
    return torch.where(active, penalty, torch.zeros_like(penalty))


def airborne_trunk_angular_velocity_error(
    env: ManagerBasedRLEnv,
    command_name: str,
    feet_sensor_cfg: SceneEntityCfg,
    invalid_contact_sensor_cfg: SceneEntityCfg,
    beta: float,
    start_frame: int,
    end_frame: int,
    force_threshold: float = 1.0,
    invalid_contact_threshold: float = 10.0,
) -> torch.Tensor:
    """Non-saturating body-frame trunk angular-velocity error in flight."""
    if beta <= 0.0:
        raise ValueError("beta must be positive")
    command = _motion(env, command_name)
    _, both_airborne, valid = _contact_state(
        env, feet_sensor_cfg, invalid_contact_sensor_cfg, force_threshold, invalid_contact_threshold
    )
    reference_local = quat_apply_inverse(command.anchor_quat_w, command.anchor_ang_vel_w)
    robot_local = quat_apply_inverse(command.robot_anchor_quat_w, command.robot_anchor_ang_vel_w)
    error = torch.linalg.vector_norm(robot_local - reference_local, dim=-1)
    penalty = smooth_l1(error, beta) / beta
    active = _phase(command, start_frame, end_frame) & both_airborne & valid
    return torch.where(active, penalty, torch.zeros_like(penalty))


def airborne_trunk_orientation_tracking(
    env: ManagerBasedRLEnv,
    command_name: str,
    feet_sensor_cfg: SceneEntityCfg,
    invalid_contact_sensor_cfg: SceneEntityCfg,
    std: float,
    start_frame: int,
    end_frame: int,
    force_threshold: float = 1.0,
    invalid_contact_threshold: float = 10.0,
) -> torch.Tensor:
    """Track the reference trunk orientation only while both feet are airborne."""
    command = _motion(env, command_name)
    _, both_airborne, valid = _contact_state(
        env, feet_sensor_cfg, invalid_contact_sensor_cfg, force_threshold, invalid_contact_threshold
    )
    error = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w)
    score = torch.exp(-(error / std).square())
    active = _phase(command, start_frame, end_frame) & both_airborne & valid
    return torch.where(active, score, torch.zeros_like(score))


def airborne_trunk_angular_velocity_tracking(
    env: ManagerBasedRLEnv,
    command_name: str,
    feet_sensor_cfg: SceneEntityCfg,
    invalid_contact_sensor_cfg: SceneEntityCfg,
    std: float,
    start_frame: int,
    end_frame: int,
    force_threshold: float = 1.0,
    invalid_contact_threshold: float = 10.0,
) -> torch.Tensor:
    """Track body-frame trunk angular velocity during flight."""
    command = _motion(env, command_name)
    _, both_airborne, valid = _contact_state(
        env, feet_sensor_cfg, invalid_contact_sensor_cfg, force_threshold, invalid_contact_threshold
    )
    reference_local = quat_apply_inverse(command.anchor_quat_w, command.anchor_ang_vel_w)
    robot_local = quat_apply_inverse(command.robot_anchor_quat_w, command.robot_anchor_ang_vel_w)
    error = (robot_local - reference_local).square().sum(dim=-1)
    score = torch.exp(-error / std**2)
    active = _phase(command, start_frame, end_frame) & both_airborne & valid
    return torch.where(active, score, torch.zeros_like(score))


def airborne_lateral_velocity_penalty(
    env: ManagerBasedRLEnv,
    command_name: str,
    feet_sensor_cfg: SceneEntityCfg,
    invalid_contact_sensor_cfg: SceneEntityCfg,
    velocity_scale: float,
    start_frame: int,
    end_frame: int,
    force_threshold: float = 1.0,
    invalid_contact_threshold: float = 10.0,
) -> torch.Tensor:
    """Penalize sideways velocity without penalizing desired forward flight."""
    command = _motion(env, command_name)
    _, both_airborne, valid = _contact_state(
        env, feet_sensor_cfg, invalid_contact_sensor_cfg, force_threshold, invalid_contact_threshold
    )
    heading = heading_xy_from_quat(command.robot_anchor_quat_w)
    lateral = torch.stack((-heading[:, 1], heading[:, 0]), dim=-1)
    lateral_speed = (command.robot_anchor_lin_vel_w[:, :2] * lateral).sum(dim=-1)
    penalty = (lateral_speed / velocity_scale).square().clamp(max=4.0)
    active = _phase(command, start_frame, end_frame) & both_airborne & valid
    return torch.where(active, penalty, torch.zeros_like(penalty))


def qualified_takeoff_event_reward(env: ManagerBasedRLEnv, outcome_term_name: str) -> torch.Tensor:
    state = _tracker(env, outcome_term_name).state
    value = torch.ones(env.num_envs, device=env.device)
    return _event_impulse(env, value, state.qualified_takeoff_event)


def landing_event_reward(env: ManagerBasedRLEnv, outcome_term_name: str) -> torch.Tensor:
    state = _tracker(env, outcome_term_name).state
    value = torch.ones(env.num_envs, device=env.device)
    return _event_impulse(env, value, state.landing_event)


def landing_impact_quality_reward(
    env: ManagerBasedRLEnv,
    outcome_term_name: str,
    orientation_std: float,
    vertical_velocity_std: float,
    angular_velocity_std: float,
) -> torch.Tensor:
    """Reward an upright, low-impact first bilateral landing contact."""
    state = _tracker(env, outcome_term_name).state
    error = (
        (state.landing_orientation_error / orientation_std).square()
        + (state.landing_vertical_velocity / vertical_velocity_std).square()
        + 0.25 * (state.landing_angular_velocity / angular_velocity_std).square()
    )
    return _event_impulse(env, torch.exp(-error), state.landing_event)


def post_landing_stability_reward(
    env: ManagerBasedRLEnv,
    outcome_term_name: str,
    orientation_std: float,
    vertical_velocity_std: float,
    horizontal_velocity_std: float,
    angular_velocity_std: float,
) -> torch.Tensor:
    """Dense recovery reward after landing and before a stable stance is certified."""
    state = _tracker(env, outcome_term_name).state
    active = state.landing_detected & state.both_feet_contact & ~state.stable_landing & ~state.fall
    error = (
        (state.current_orientation_error / orientation_std).square()
        + (state.current_vertical_velocity / vertical_velocity_std).square()
        + (state.current_horizontal_velocity / horizontal_velocity_std).square()
        + 0.25 * (state.current_angular_velocity / angular_velocity_std).square()
    )
    score = torch.exp(-error)
    return torch.where(active, score, torch.zeros_like(score))


def stable_landing_event_reward(env: ManagerBasedRLEnv, outcome_term_name: str) -> torch.Tensor:
    state = _tracker(env, outcome_term_name).state
    value = torch.ones(env.num_envs, device=env.device)
    return _event_impulse(env, value, state.stable_landing_event)


def stable_landing_distance_reward(
    env: ManagerBasedRLEnv,
    outcome_term_name: str,
    target_distance: float,
    std: float,
) -> torch.Tensor:
    """Pay signed forward takeoff-to-landing distance only after stable recovery."""
    state = _tracker(env, outcome_term_name).state
    target = torch.full_like(state.forward_jump_distance, target_distance)
    score = target_distance_score(state.forward_jump_distance, target, std)
    return _event_impulse(env, score, state.stable_landing_event)


def stable_landing_lateral_penalty(
    env: ManagerBasedRLEnv,
    outcome_term_name: str,
    beta: float,
) -> torch.Tensor:
    state = _tracker(env, outcome_term_name).state
    penalty = smooth_l1(state.lateral_displacement, beta)
    return _event_impulse(env, penalty, state.stable_landing_event)


def post_landing_bounce_slide_penalty(
    env: ManagerBasedRLEnv,
    outcome_term_name: str,
    slide_speed_scale: float,
) -> torch.Tensor:
    """Penalize a second flight and residual horizontal foot-supported motion."""
    state = _tracker(env, outcome_term_name).state
    post_landing = state.landing_detected & ~state.fall
    bounce = post_landing & state.both_airborne
    slide = (state.current_horizontal_velocity / slide_speed_scale).square().clamp(max=4.0)
    slide = torch.where(post_landing & state.both_feet_contact, slide, torch.zeros_like(slide))
    return bounce.float() + slide


def jump_fall_event_penalty(env: ManagerBasedRLEnv, outcome_term_name: str) -> torch.Tensor:
    state = _tracker(env, outcome_term_name).state
    value = torch.ones(env.num_envs, device=env.device)
    return _event_impulse(env, value, state.fall_event)
