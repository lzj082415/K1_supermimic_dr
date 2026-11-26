"""Pure-torch jump outcome state machine.

This module intentionally has no Isaac Lab imports so the debouncing and metric
logic can be tested without starting the simulator.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch


def heading_xy_from_quat(quat_w: torch.Tensor) -> torch.Tensor:
    """Return the robot local +X axis projected into world XY for wxyz quaternions."""
    w, x, y, z = quat_w.unbind(dim=-1)
    heading = torch.stack((1.0 - 2.0 * (y.square() + z.square()), 2.0 * (x * y + w * z)), dim=-1)
    norm = torch.linalg.vector_norm(heading, dim=-1, keepdim=True)
    fallback = torch.zeros_like(heading)
    fallback[..., 0] = 1.0
    return torch.where(norm > 1.0e-6, heading / norm.clamp_min(1.0e-6), fallback)


def upright_error_from_quat(quat_w: torch.Tensor) -> torch.Tensor:
    """Return root tilt from world-up in radians for normalized wxyz quaternions."""
    _, x, y, _ = quat_w.unbind(dim=-1)
    local_z_dot_world_z = 1.0 - 2.0 * (x.square() + y.square())
    return torch.acos(local_z_dot_world_z.clamp(-1.0, 1.0))


def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Device-side conditional mean that is zero when the mask is empty."""
    weight = mask.to(value.dtype)
    return (value * weight).sum() / weight.sum().clamp_min(1.0)


def masked_max(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Device-side conditional max that is zero when the mask is empty."""
    minimum = torch.full_like(value, -torch.inf)
    selected_max = torch.where(mask, value, minimum).max()
    return torch.where(mask.any(), selected_max, torch.zeros_like(selected_max))


class JumpOutcomeTensorState:
    """Vectorized per-environment jump event and outcome state."""

    def __init__(
        self,
        num_envs: int,
        device: str,
        *,
        takeoff_debounce_steps: int,
        landing_debounce_steps: int,
        stability_window_steps: int,
        history_length: int,
        max_landing_vertical_speed: float,
        max_landing_horizontal_speed: float,
        max_landing_orientation_error: float,
        min_stable_root_height: float,
        min_takeoff_vertical_velocity: float,
        min_com_height_gain: float,
        min_foot_clearance: float,
        pre_takeoff_window_steps: int,
        step_dt: float = 1.0,
    ):
        if min(takeoff_debounce_steps, landing_debounce_steps, stability_window_steps) < 1:
            raise ValueError("Debounce and stability windows must be at least one step.")
        if history_length < 1:
            raise ValueError("history_length must be at least one.")
        if pre_takeoff_window_steps < 1:
            raise ValueError("pre_takeoff_window_steps must be at least one.")
        if min(min_takeoff_vertical_velocity, min_com_height_gain, min_foot_clearance) < 0.0:
            raise ValueError("Qualified takeoff thresholds must be non-negative.")
        if step_dt <= 0.0:
            raise ValueError("step_dt must be positive.")

        self.num_envs = num_envs
        self.device = device
        self.takeoff_debounce_steps = takeoff_debounce_steps
        self.landing_debounce_steps = landing_debounce_steps
        self.stability_window_steps = stability_window_steps
        self.history_length = history_length
        self.max_landing_vertical_speed = max_landing_vertical_speed
        self.max_landing_horizontal_speed = max_landing_horizontal_speed
        self.max_landing_orientation_error = max_landing_orientation_error
        self.min_stable_root_height = min_stable_root_height
        self.min_takeoff_vertical_velocity = min_takeoff_vertical_velocity
        self.min_com_height_gain = min_com_height_gain
        self.required_foot_clearance = min_foot_clearance
        self.pre_takeoff_window_steps = pre_takeoff_window_steps
        self.step_dt = step_dt

        # Legacy contact-loss event retained for diagnostics only.
        self.takeoff_detected = self._bool()
        self.takeoff_event = self._bool()
        self.qualified_takeoff = self._bool()
        self.qualified_takeoff_event = self._bool()
        self.landing_detected = self._bool()
        self.landing_event = self._bool()
        self.stable_landing = self._bool()
        self.stable_landing_event = self._bool()
        self.trunk_contact = self._bool()
        self.invalid_contact = self._bool()
        self.fall = self._bool()
        self.fall_event = self._bool()
        self.success = self._bool()

        # Explicit per-episode mode. Bootstrap episodes begin after takeoff and
        # may enter landing/recovery immediately, but never synthesize a
        # takeoff event or qualified takeoff.
        self.normal_standing_episode = self._bool()
        self.normal_standing_episode.fill_(True)
        self.landing_bootstrap_episode = self._bool()
        self.post_takeoff = self._bool()

        # Current physical state used by phase-aware landing shaping. Keeping
        # these values here prevents reward terms from duplicating detection.
        self.both_feet_contact = self._bool()
        self.both_airborne = self._bool()
        self.current_orientation_error = self._float()
        self.current_vertical_velocity = self._float()
        self.current_horizontal_velocity = self._float()
        self.current_angular_velocity = self._float()

        self.takeoff_step = self._long(fill=-1)
        self.qualified_takeoff_step = self._long(fill=-1)
        self.landing_step = self._long(fill=-1)
        self.takeoff_position_xy = self._float2()
        self.landing_position_xy = self._float2()
        self.takeoff_heading_xy = self._float2()
        self.forward_jump_distance = self._float()
        self.lateral_displacement = self._float()
        self.max_com_height = self._float()
        self.takeoff_root_vz = self._float()
        self.takeoff_com_height = self._float()
        self.max_com_height_gain = self._float()
        self.min_foot_clearance = self._float()
        # Raw episode maxima used by the takeoff-primitive audit. They do not
        # participate in the strict detector or any detector threshold.
        self.max_episode_com_height_gain = self._float()
        self.max_episode_root_vertical_velocity = self._float()
        self.max_episode_foot_clearance = self._float()
        self.max_episode_contact_force_drop = self._float()
        self._episode_initial_com_height = self._float()
        self._episode_initial_foot_height = torch.zeros(num_envs, 2, device=device)
        self._episode_max_foot_contact_force = self._float()
        self._episode_diagnostic_initialized = self._bool()
        self.landing_vertical_velocity = self._float()
        self.landing_horizontal_velocity = self._float()
        self.landing_orientation_error = self._float()
        self.landing_angular_velocity = self._float()
        self.air_time_steps = self._long(fill=-1)
        self.air_time = self._float()
        self.root_height_after_landing = self._float()
        self.stable_landing_step = self._long(fill=-1)
        self.recovery_steps = self._long(fill=-1)

        self._airborne_streak = self._long()
        self._landing_contact_streak = self._long()
        self._stable_streak = self._long()
        self._candidate_takeoff_step = self._long(fill=-1)
        self._candidate_takeoff_position_xy = self._float2()
        self._candidate_takeoff_heading_xy = self._float2()
        self._candidate_takeoff_root_vz = self._float()
        self._candidate_takeoff_com_height = self._float()
        self._candidate_max_com_height = self._float()
        self._candidate_min_foot_clearance = self._float()
        self._candidate_landing_step = self._long(fill=-1)
        self._candidate_landing_position_xy = self._float2()
        self._candidate_landing_vertical_velocity = self._float()
        self._candidate_landing_horizontal_velocity = self._float()
        self._candidate_landing_orientation_error = self._float()
        self._candidate_landing_angular_velocity = self._float()

        # Exact rolling pre-takeoff COM baseline. All environments advance in
        # lockstep, so the circular column index can be shared.
        self._com_height_history = torch.zeros(num_envs, pre_takeoff_window_steps, device=device)
        self._foot_height_history = torch.zeros(num_envs, pre_takeoff_window_steps, 2, device=device)
        self._com_height_history_count = self._long()
        self._com_height_history_index = 0

        self.last_seen_resample_serial = self._long()
        self.motion_resample_count = self._long()
        self.resample_without_done_count = self._long()
        self.history_cross_resample_count = self._long()
        self._history_cross_remaining = self._long()
        self.max_root_jump_on_resample = self._float()
        self.max_orientation_jump_on_resample = self._float()
        self.max_joint_jump_on_resample = self._float()
        self.max_root_velocity_jump_on_resample = self._float()

    def _bool(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _long(self, fill: int = 0) -> torch.Tensor:
        return torch.full((self.num_envs,), fill, dtype=torch.long, device=self.device)

    def _float(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, device=self.device)

    def _float2(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, 2, device=self.device)

    @property
    def stable_progress(self) -> torch.Tensor:
        """Fraction of the unchanged strict stability window currently achieved."""
        return (self._stable_streak.to(torch.float32) / self.stability_window_steps).clamp(0.0, 1.0)

    def configure_episode_mode(
        self,
        landing_bootstrap_episode: torch.Tensor,
        episode_start: torch.Tensor | None = None,
    ) -> None:
        """Set episode mode without fabricating takeoff state or events."""
        bootstrap = landing_bootstrap_episode.to(device=self.device, dtype=torch.bool)
        if bootstrap.shape != (self.num_envs,):
            raise ValueError("landing_bootstrap_episode must have shape [num_envs]")
        if episode_start is None:
            update = torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
        else:
            update = episode_start.to(device=self.device, dtype=torch.bool)
            if update.shape != (self.num_envs,):
                raise ValueError("episode_start must have shape [num_envs]")
        self.landing_bootstrap_episode.copy_(
            torch.where(update, bootstrap, self.landing_bootstrap_episode)
        )
        self.normal_standing_episode.copy_(
            torch.where(update, ~bootstrap, self.normal_standing_episode)
        )
        self.post_takeoff.copy_(torch.where(update, bootstrap, self.post_takeoff))

    def update_resamples(
        self,
        serial: torch.Tensor,
        was_reset: torch.Tensor,
        root_pos_delta: torch.Tensor,
        orientation_delta: torch.Tensor,
        joint_pos_delta: torch.Tensor,
        root_lin_vel_delta: torch.Tensor,
    ) -> None:
        event_delta = (serial - self.last_seen_resample_serial).clamp_min(0)
        new_event = event_delta > 0
        without_done = new_event & ~was_reset
        self.motion_resample_count += event_delta
        self.resample_without_done_count += without_done.long()
        self.max_root_jump_on_resample = torch.where(
            without_done,
            torch.maximum(self.max_root_jump_on_resample, root_pos_delta),
            self.max_root_jump_on_resample,
        )
        self.max_orientation_jump_on_resample = torch.where(
            without_done,
            torch.maximum(self.max_orientation_jump_on_resample, orientation_delta),
            self.max_orientation_jump_on_resample,
        )
        self.max_joint_jump_on_resample = torch.where(
            without_done,
            torch.maximum(self.max_joint_jump_on_resample, joint_pos_delta),
            self.max_joint_jump_on_resample,
        )
        self.max_root_velocity_jump_on_resample = torch.where(
            without_done,
            torch.maximum(self.max_root_velocity_jump_on_resample, root_lin_vel_delta),
            self.max_root_velocity_jump_on_resample,
        )
        cross_window = max(self.history_length - 1, 0)
        self._history_cross_remaining = torch.where(
            without_done, torch.full_like(self._history_cross_remaining, cross_window), self._history_cross_remaining
        )
        crossing = self._history_cross_remaining > 0
        self.history_cross_resample_count += crossing.long()
        self._history_cross_remaining = torch.where(
            crossing, self._history_cross_remaining - 1, self._history_cross_remaining
        )
        self.last_seen_resample_serial.copy_(serial)

    def step(
        self,
        *,
        both_airborne: torch.Tensor,
        both_feet_contact: torch.Tensor,
        trunk_contact_now: torch.Tensor,
        invalid_contact_now: torch.Tensor,
        root_position_xy: torch.Tensor,
        root_quat_w: torch.Tensor,
        root_lin_vel_w: torch.Tensor,
        root_ang_vel_w: torch.Tensor,
        com_height: torch.Tensor,
        foot_height: torch.Tensor,
        root_height: torch.Tensor,
        episode_step: torch.Tensor,
        termination_fall: torch.Tensor,
        foot_contact_force: torch.Tensor | None = None,
    ) -> None:
        self.takeoff_event.zero_()
        self.qualified_takeoff_event.zero_()
        self.landing_event.zero_()
        self.stable_landing_event.zero_()
        self.fall_event.zero_()
        self.max_com_height = torch.maximum(self.max_com_height, com_height)
        diagnostic_start = ~self._episode_diagnostic_initialized
        self._episode_initial_com_height = torch.where(
            diagnostic_start, com_height, self._episode_initial_com_height
        )
        self._episode_initial_foot_height = torch.where(
            diagnostic_start[:, None], foot_height, self._episode_initial_foot_height
        )
        self._episode_diagnostic_initialized |= diagnostic_start
        episode_com_gain = (com_height - self._episode_initial_com_height).clamp_min(0.0)
        episode_foot_clearance = (
            foot_height - self._episode_initial_foot_height
        ).amin(dim=-1).clamp_min(0.0)
        self.max_episode_com_height_gain = torch.maximum(
            self.max_episode_com_height_gain, episode_com_gain
        )
        self.max_episode_root_vertical_velocity = torch.maximum(
            self.max_episode_root_vertical_velocity, root_lin_vel_w[:, 2].clamp_min(0.0)
        )
        self.max_episode_foot_clearance = torch.maximum(
            self.max_episode_foot_clearance, episode_foot_clearance
        )
        if foot_contact_force is not None:
            if foot_contact_force.shape != (self.num_envs, 2):
                raise ValueError("foot_contact_force must have shape [num_envs, 2]")
            total_foot_force = foot_contact_force.sum(dim=-1)
            self._episode_max_foot_contact_force = torch.maximum(
                self._episode_max_foot_contact_force, total_foot_force
            )
            force_drop = (
                self._episode_max_foot_contact_force - total_foot_force
            ).clamp_min(0.0)
            self.max_episode_contact_force_drop = torch.maximum(
                self.max_episode_contact_force_drop, force_drop
            )
        self.both_feet_contact.copy_(both_feet_contact)
        self.both_airborne.copy_(both_airborne)
        self.trunk_contact |= trunk_contact_now
        self.invalid_contact |= invalid_contact_now
        fall_now = trunk_contact_now | invalid_contact_now | termination_fall
        self.fall_event.copy_(fall_now & ~self.fall)
        self.fall |= fall_now
        self.stable_landing &= ~fall_now

        history_count = self._com_height_history_count.clamp_min(1).to(com_height.dtype)
        history_mean = self._com_height_history.sum(dim=-1) / history_count
        foot_history_mean = self._foot_height_history.sum(dim=1) / history_count[:, None]
        history_valid = self._com_height_history_count > 0
        com_height_before = torch.where(history_valid, history_mean, com_height)
        foot_height_before = torch.where(history_valid[:, None], foot_history_mean, foot_height)

        # A landing bootstrap starts in flight. Its initial airborne frames must
        # not become contact-loss takeoff or qualified takeoff observations.
        eligible_qualified_takeoff = self.normal_standing_episode & ~self.qualified_takeoff
        takeoff_contact = eligible_qualified_takeoff & both_airborne
        starting_takeoff = takeoff_contact & (self._airborne_streak == 0)
        self._candidate_takeoff_step = torch.where(
            starting_takeoff, episode_step, self._candidate_takeoff_step
        )
        self._candidate_takeoff_position_xy = torch.where(
            starting_takeoff[:, None], root_position_xy, self._candidate_takeoff_position_xy
        )
        current_heading = heading_xy_from_quat(root_quat_w)
        self._candidate_takeoff_heading_xy = torch.where(
            starting_takeoff[:, None], current_heading, self._candidate_takeoff_heading_xy
        )
        self._candidate_takeoff_root_vz = torch.where(
            starting_takeoff, root_lin_vel_w[:, 2], self._candidate_takeoff_root_vz
        )
        self._candidate_takeoff_com_height = torch.where(
            starting_takeoff, com_height_before, self._candidate_takeoff_com_height
        )
        self._candidate_max_com_height = torch.where(
            starting_takeoff, com_height, self._candidate_max_com_height
        )
        # Link origins are not sole surfaces. Subtract the grounded rolling
        # baseline so this measures actual bilateral lift above the pre-jump pose.
        bilateral_foot_clearance = (foot_height - foot_height_before).amin(dim=-1)
        self._candidate_min_foot_clearance = torch.where(
            starting_takeoff, bilateral_foot_clearance, self._candidate_min_foot_clearance
        )
        self._candidate_takeoff_root_vz = torch.where(
            takeoff_contact,
            torch.maximum(self._candidate_takeoff_root_vz, root_lin_vel_w[:, 2]),
            self._candidate_takeoff_root_vz,
        )
        track_airborne = both_airborne & ~self.landing_detected
        self._candidate_max_com_height = torch.where(
            track_airborne,
            torch.maximum(self._candidate_max_com_height, com_height),
            self._candidate_max_com_height,
        )
        self._candidate_min_foot_clearance = torch.where(
            track_airborne,
            torch.maximum(self._candidate_min_foot_clearance, bilateral_foot_clearance),
            self._candidate_min_foot_clearance,
        )
        self._airborne_streak = torch.where(takeoff_contact, self._airborne_streak + 1, 0)

        new_takeoff = ~self.takeoff_detected & (self._airborne_streak >= self.takeoff_debounce_steps)
        self.takeoff_event.copy_(new_takeoff)
        self.takeoff_detected |= new_takeoff
        self.takeoff_step = torch.where(new_takeoff, self._candidate_takeoff_step, self.takeoff_step)

        candidate_com_gain = (
            self._candidate_max_com_height - self._candidate_takeoff_com_height
        ).clamp_min(0.0)
        new_qualified_takeoff = (
            eligible_qualified_takeoff
            & (self._airborne_streak >= self.takeoff_debounce_steps)
            & (self._candidate_takeoff_root_vz > self.min_takeoff_vertical_velocity)
            & (candidate_com_gain > self.min_com_height_gain)
            & (self._candidate_min_foot_clearance > self.required_foot_clearance)
        )
        self.qualified_takeoff_event.copy_(new_qualified_takeoff)
        self.qualified_takeoff |= new_qualified_takeoff
        self.post_takeoff |= new_qualified_takeoff
        self.qualified_takeoff_step = torch.where(
            new_qualified_takeoff, self._candidate_takeoff_step, self.qualified_takeoff_step
        )
        self.takeoff_position_xy = torch.where(
            new_qualified_takeoff[:, None], self._candidate_takeoff_position_xy, self.takeoff_position_xy
        )
        self.takeoff_heading_xy = torch.where(
            new_qualified_takeoff[:, None], self._candidate_takeoff_heading_xy, self.takeoff_heading_xy
        )
        self.takeoff_root_vz = torch.where(
            new_qualified_takeoff, self._candidate_takeoff_root_vz, self.takeoff_root_vz
        )
        self.takeoff_com_height = torch.where(
            new_qualified_takeoff, self._candidate_takeoff_com_height, self.takeoff_com_height
        )
        qualified_or_candidate = track_airborne | self.qualified_takeoff
        self.max_com_height_gain = torch.where(
            qualified_or_candidate,
            torch.maximum(self.max_com_height_gain, candidate_com_gain),
            self.max_com_height_gain,
        )
        self.min_foot_clearance = torch.where(
            qualified_or_candidate,
            torch.maximum(self.min_foot_clearance, self._candidate_min_foot_clearance),
            self.min_foot_clearance,
        )

        eligible_landing = self.post_takeoff & ~self.landing_detected
        landing_contact = eligible_landing & both_feet_contact
        starting_landing = landing_contact & (self._landing_contact_streak == 0)
        landing_orientation = upright_error_from_quat(root_quat_w)
        landing_horizontal_speed = torch.linalg.vector_norm(root_lin_vel_w[:, :2], dim=-1)
        landing_angular_speed = torch.linalg.vector_norm(root_ang_vel_w, dim=-1)
        self.current_orientation_error.copy_(landing_orientation)
        self.current_vertical_velocity.copy_(root_lin_vel_w[:, 2])
        self.current_horizontal_velocity.copy_(landing_horizontal_speed)
        self.current_angular_velocity.copy_(landing_angular_speed)
        self._candidate_landing_step = torch.where(
            starting_landing, episode_step, self._candidate_landing_step
        )
        self._candidate_landing_position_xy = torch.where(
            starting_landing[:, None], root_position_xy, self._candidate_landing_position_xy
        )
        self._candidate_landing_vertical_velocity = torch.where(
            starting_landing, root_lin_vel_w[:, 2], self._candidate_landing_vertical_velocity
        )
        self._candidate_landing_horizontal_velocity = torch.where(
            starting_landing, landing_horizontal_speed, self._candidate_landing_horizontal_velocity
        )
        self._candidate_landing_orientation_error = torch.where(
            starting_landing, landing_orientation, self._candidate_landing_orientation_error
        )
        self._candidate_landing_angular_velocity = torch.where(
            starting_landing, landing_angular_speed, self._candidate_landing_angular_velocity
        )
        self._landing_contact_streak = torch.where(landing_contact, self._landing_contact_streak + 1, 0)
        new_landing = eligible_landing & (self._landing_contact_streak >= self.landing_debounce_steps)
        self.landing_event.copy_(new_landing)
        self.landing_detected |= new_landing
        self.landing_step = torch.where(new_landing, self._candidate_landing_step, self.landing_step)
        self.landing_position_xy = torch.where(
            new_landing[:, None], self._candidate_landing_position_xy, self.landing_position_xy
        )
        self.landing_vertical_velocity = torch.where(
            new_landing, self._candidate_landing_vertical_velocity, self.landing_vertical_velocity
        )
        self.landing_horizontal_velocity = torch.where(
            new_landing, self._candidate_landing_horizontal_velocity, self.landing_horizontal_velocity
        )
        self.landing_orientation_error = torch.where(
            new_landing, self._candidate_landing_orientation_error, self.landing_orientation_error
        )
        self.landing_angular_velocity = torch.where(
            new_landing, self._candidate_landing_angular_velocity, self.landing_angular_velocity
        )
        landing_air_time_steps = torch.where(
            self.landing_bootstrap_episode,
            self._candidate_landing_step.clamp_min(0),
            (self._candidate_landing_step - self.qualified_takeoff_step).clamp_min(0),
        )
        self.air_time_steps = torch.where(new_landing, landing_air_time_steps, self.air_time_steps)
        self.air_time = torch.where(
            new_landing, self.air_time_steps.to(self.air_time.dtype) * self.step_dt, self.air_time
        )
        self.root_height_after_landing = torch.where(
            self.landing_detected, root_height, self.root_height_after_landing
        )

        displacement = self.landing_position_xy - self.takeoff_position_xy
        lateral_heading = torch.stack((-self.takeoff_heading_xy[:, 1], self.takeoff_heading_xy[:, 0]), dim=-1)
        self.forward_jump_distance = torch.where(
            new_landing, (displacement * self.takeoff_heading_xy).sum(dim=-1), self.forward_jump_distance
        )
        self.lateral_displacement = torch.where(
            new_landing, (displacement * lateral_heading).sum(dim=-1), self.lateral_displacement
        )

        stable_now = (
            self.post_takeoff
            & self.landing_detected
            & both_feet_contact
            & ~trunk_contact_now
            & ~invalid_contact_now
            & ~self.fall
            & (root_height >= self.min_stable_root_height)
            & (landing_orientation <= self.max_landing_orientation_error)
            & (root_lin_vel_w[:, 2].abs() <= self.max_landing_vertical_speed)
            & (landing_horizontal_speed <= self.max_landing_horizontal_speed)
        )
        self._stable_streak = torch.where(stable_now, self._stable_streak + 1, 0)
        new_stable = ~self.stable_landing & (self._stable_streak >= self.stability_window_steps)
        self.stable_landing_event.copy_(new_stable)
        self.stable_landing |= new_stable
        self.stable_landing_step = torch.where(new_stable, episode_step, self.stable_landing_step)
        self.recovery_steps = torch.where(
            new_stable, (episode_step - self.landing_step).clamp_min(0), self.recovery_steps
        )
        self.success = self.qualified_takeoff & self.landing_detected & self.stable_landing & ~self.fall

        # Update the standing/pre-takeoff baseline only while grounded and
        # before a qualified jump. Airborne samples can never inflate it.
        record_baseline = ~both_airborne & ~self.qualified_takeoff
        history_column = self._com_height_history[:, self._com_height_history_index]
        self._com_height_history[:, self._com_height_history_index] = torch.where(
            record_baseline, com_height, history_column
        )
        foot_history_column = self._foot_height_history[:, self._com_height_history_index]
        self._foot_height_history[:, self._com_height_history_index] = torch.where(
            record_baseline[:, None], foot_height, foot_history_column
        )
        self._com_height_history_count = torch.where(
            record_baseline,
            (self._com_height_history_count + 1).clamp_max(self.pre_takeoff_window_steps),
            self._com_height_history_count,
        )
        self._com_height_history_index = (
            self._com_height_history_index + 1
        ) % self.pre_takeoff_window_steps

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        for value in vars(self).values():
            if isinstance(value, torch.Tensor) and value.shape[:1] == (self.num_envs,):
                value[ids] = False if value.dtype == torch.bool else 0
        self.takeoff_step[ids] = -1
        self.qualified_takeoff_step[ids] = -1
        self.landing_step[ids] = -1
        self._candidate_takeoff_step[ids] = -1
        self._candidate_landing_step[ids] = -1
        self.stable_landing_step[ids] = -1
        self.recovery_steps[ids] = -1
        self.air_time_steps[ids] = -1
        self.normal_standing_episode[ids] = True
        self.landing_bootstrap_episode[ids] = False
        self.post_takeoff[ids] = False


def episode_metrics(
    state: JumpOutcomeTensorState,
    env_ids: Sequence[int] | None = None,
    *,
    step_dt: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Aggregate completed episode outcomes without moving values to the CPU."""
    ids = slice(None) if env_ids is None else env_ids
    contact_loss = state.takeoff_detected[ids]
    takeoff = state.qualified_takeoff[ids]
    landing = state.landing_detected[ids]
    bootstrap = state.landing_bootstrap_episode[ids]
    return {
        "jump/takeoff_rate": contact_loss.float().mean(),
        "jump/contact_loss_rate": contact_loss.float().mean(),
        "jump/qualified_takeoff_rate": takeoff.float().mean(),
        "jump/false_takeoff_rate": (contact_loss & ~takeoff).float().mean(),
        "jump/landing_rate": landing.float().mean(),
        "jump/first_contact_rate": landing.float().mean(),
        "jump/stable_landing_rate": state.stable_landing[ids].float().mean(),
        "jump/bootstrap_landing_detected": masked_mean(landing.float(), bootstrap),
        "jump/bootstrap_stable_landing": masked_mean(state.stable_landing[ids].float(), bootstrap),
        "jump/fall_rate": state.fall[ids].float().mean(),
        "jump/success_rate": state.success[ids].float().mean(),
        "jump/forward_distance_mean": masked_mean(state.forward_jump_distance[ids], landing),
        "jump/forward_distance_max": masked_max(state.forward_jump_distance[ids], landing),
        "jump/lateral_displacement_mean": masked_mean(state.lateral_displacement[ids].abs(), landing),
        "jump/impact_vz": masked_mean(state.landing_vertical_velocity[ids].abs(), landing),
        "jump/impact_ang_vel": masked_mean(state.landing_angular_velocity[ids], landing),
        "jump/recovery_steps": masked_mean(
            state.recovery_steps[ids].clamp_min(0).float(), state.stable_landing[ids]
        ),
        "jump/recovery_time": masked_mean(
            state.recovery_steps[ids].clamp_min(0).float() * step_dt, state.stable_landing[ids]
        ),
        "jump/air_time": masked_mean(state.air_time[ids], landing),
        "jump/max_height_mean": masked_mean(state.max_com_height[ids], takeoff),
        "jump/com_height_gain": masked_mean(state.max_com_height_gain[ids], takeoff),
        "jump/min_foot_clearance": masked_mean(state.min_foot_clearance[ids], takeoff),
        "jump/takeoff_vertical_velocity": masked_mean(state.takeoff_root_vz[ids], takeoff),
        "jump/time_to_takeoff": masked_mean(
            state.qualified_takeoff_step[ids].clamp_min(0).float() * step_dt, takeoff
        ),
        "jump/max_com_height_gain_before_episode_end": state.max_episode_com_height_gain[ids].mean(),
        # Phase-6 canonical names. COM gain is the strict detector's raw
        # candidate maximum and is intentionally not masked by qualification.
        "jump/max_com_height_gain": state.max_com_height_gain[ids].mean(),
        "jump/max_root_vertical_velocity": state.max_episode_root_vertical_velocity[ids].mean(),
        "jump/max_takeoff_velocity": state.max_episode_root_vertical_velocity[ids].mean(),
        "jump/max_foot_clearance": state.max_episode_foot_clearance[ids].mean(),
        "jump/max_contact_force_drop": state.max_episode_contact_force_drop[ids].mean(),
        "jump/qualified_takeoff_attempt": contact_loss.float().mean(),
        "jump/root_height_after_landing": masked_mean(state.root_height_after_landing[ids], landing),
        "jump/landing_vertical_velocity_mean": masked_mean(state.landing_vertical_velocity[ids].abs(), landing),
        "jump/landing_velocity": masked_mean(state.landing_vertical_velocity[ids].abs(), landing),
        "jump/landing_orientation_error_mean": masked_mean(state.landing_orientation_error[ids], landing),
        "debug/motion_resample_count": state.motion_resample_count[ids].float().mean(),
        "debug/resample_without_done_count": state.resample_without_done_count[ids].float().mean(),
        "debug/history_cross_resample_count": state.history_cross_resample_count[ids].float().mean(),
        "debug/max_root_jump_on_resample": state.max_root_jump_on_resample[ids].max(),
        "debug/max_orientation_jump_on_resample": state.max_orientation_jump_on_resample[ids].max(),
        "debug/max_joint_jump_on_resample": state.max_joint_jump_on_resample[ids].max(),
        "debug/max_root_velocity_jump_on_resample": state.max_root_velocity_jump_on_resample[ids].max(),
    }


def episode_mode_metrics(
    state: JumpOutcomeTensorState,
    env_ids: Sequence[int] | None = None,
) -> dict[str, torch.Tensor]:
    """Aggregate subsets from the mode stored for the ending episode."""
    ids = slice(None) if env_ids is None else env_ids
    standing = state.normal_standing_episode[ids]
    bootstrap = state.landing_bootstrap_episode[ids]

    def subset_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        weight = mask.to(value.dtype)
        return (value * weight).sum() / weight.sum().clamp_min(1.0)

    return {
        "standing/qualified_takeoff_rate": subset_mean(state.qualified_takeoff[ids].float(), standing),
        "standing/landing_rate": subset_mean(state.landing_detected[ids].float(), standing),
        "standing/stable_landing_rate": subset_mean(state.stable_landing[ids].float(), standing),
        "standing/fall_rate": subset_mean(state.fall[ids].float(), standing),
        "bootstrap/landing_rate": subset_mean(state.landing_detected[ids].float(), bootstrap),
        "bootstrap/stable_landing_rate": subset_mean(state.stable_landing[ids].float(), bootstrap),
        "bootstrap/fall_rate": subset_mean(state.fall[ids].float(), bootstrap),
        "reset/standing_fraction": standing.float().mean(),
        "reset/bootstrap_fraction": bootstrap.float().mean(),
    }
