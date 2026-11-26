"""Pure-torch state machine for rules-compliant standing long jump.

The competition-style distance is deliberately conservative: it is measured
from the foremost take-off foot edge to the nearest rear foot edge that touches
down.  Consequently a split-step landing cannot increase the result.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

def masked_mean(value: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    weight = mask.to(value.dtype)
    return (value * weight).sum() / weight.sum().clamp_min(1.0)



class StandingLongJumpTensorState:
    """Tensorized standing-long-jump rules for thousands of parallel envs."""

    def __init__(
        self,
        num_envs: int,
        device: str,
        *,
        pre_jump_hold_steps: int,
        landing_debounce_steps: int,
        stable_hold_steps: int,
        max_landing_contact_gap_steps: int,
        max_post_landing_contact_loss_steps: int,
        max_landing_fore_aft_separation: float,
        max_landing_stance_width_error: float,
        max_foot_slip: float,
        max_recovery_joint_error: float,
        max_recovery_root_height_error: float,
        max_recovery_orientation_error: float,
        max_recovery_vertical_speed: float,
        max_recovery_horizontal_speed: float,
        max_recovery_angular_speed: float,
        step_dt: float,
        recovery_grace_steps: int = 0,
        severe_fore_aft_separation: float = 0.30,
        severe_stance_width_error: float = 0.20,
        minimum_recovery_height: float = 0.45,
    ):
        integer_limits = (
            pre_jump_hold_steps,
            landing_debounce_steps,
            stable_hold_steps,
            max_landing_contact_gap_steps,
            max_post_landing_contact_loss_steps,
        )
        if min(integer_limits) < 1:
            raise ValueError("standing-long-jump windows must be positive")
        if step_dt <= 0.0:
            raise ValueError("step_dt must be positive")

        self.num_envs = num_envs
        self.device = device
        self.pre_jump_hold_steps = pre_jump_hold_steps
        self.landing_debounce_steps = landing_debounce_steps
        self.stable_hold_steps = stable_hold_steps
        self.max_landing_contact_gap_steps = max_landing_contact_gap_steps
        self.max_post_landing_contact_loss_steps = max_post_landing_contact_loss_steps
        self.max_landing_fore_aft_separation = max_landing_fore_aft_separation
        self.max_landing_stance_width_error = max_landing_stance_width_error
        self.max_foot_slip = max_foot_slip
        self.max_recovery_joint_error = max_recovery_joint_error
        self.max_recovery_root_height_error = max_recovery_root_height_error
        self.max_recovery_orientation_error = max_recovery_orientation_error
        self.max_recovery_vertical_speed = max_recovery_vertical_speed
        self.max_recovery_horizontal_speed = max_recovery_horizontal_speed
        self.max_recovery_angular_speed = max_recovery_angular_speed
        self.step_dt = step_dt
        self.recovery_grace_steps = recovery_grace_steps
        self.severe_fore_aft_separation = severe_fore_aft_separation
        self.severe_stance_width_error = severe_stance_width_error
        self.minimum_recovery_height = minimum_recovery_height

        self.pre_jump_hold_complete = self._bool()
        self.pre_jump_hold_event = self._bool()
        self.strict_takeoff = self._bool()
        self.strict_takeoff_event = self._bool()
        self.landing_detected = self._bool()
        self.landing_event = self._bool()
        self.compliant_landing = self._bool()
        self.stable_landing = self._bool()
        self.stable_landing_event = self._bool()
        self.rule_violation = self._bool()
        self.rule_violation_event = self._bool()
        self.success = self._bool()

        self.hold_valid_now = self._bool()
        self.hold_progress = self._float()
        self.both_feet_contact = self._bool()
        self.forward_jump_distance = self._float()
        self.lateral_displacement = self._float()
        self.takeoff_line_coordinate = self._float()
        self.nearest_landing_coordinate = self._float(fill=torch.inf)
        self.landing_contact_gap_steps = self._long(fill=-1)
        self.landing_fore_aft_separation = self._float()
        self.landing_stance_width_error = self._float()
        self.max_landing_foot_slip = self._float()
        self.recovery_joint_error = self._float()
        self.recovery_root_height_error = self._float()
        self.recovery_orientation_error = self._float()
        self.recovery_linear_speed = self._float()
        self.recovery_angular_speed = self._float()
        self.takeoff_step = self._long(fill=-1)
        self.landing_step = self._long(fill=-1)
        self.stable_step = self._long(fill=-1)

        self._hold_streak = self._long()
        self._max_hold_streak = self._long()
        self._landing_streak = self._long()
        self._stable_streak = self._long()
        self._post_landing_contact_loss_streak = self._long()
        self._first_contact_step = torch.full((num_envs, 2), -1, dtype=torch.long, device=device)
        self._last_support_front_xy = self._float22()
        self._last_support_center_xy = self._float22()
        self._takeoff_center_xy = self._float2()
        self._takeoff_heading_xy = self._float2()
        self._takeoff_lateral_xy = self._float2()
        self._initial_stance_width = self._float()
        self._landing_anchor_xy = self._float22()
        self._landing_anchor_valid = self._bool()
        self._reset_stance_width = self._float()
        self._reset_stance_seen = self._bool()
        self.recovery_valid_now = self._bool()

    def _bool(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

    def _long(self, fill: int = 0) -> torch.Tensor:
        return torch.full((self.num_envs,), fill, dtype=torch.long, device=self.device)

    def _float(self, fill: float = 0.0) -> torch.Tensor:
        return torch.full((self.num_envs,), fill, device=self.device)

    def _float2(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, 2, device=self.device)

    def _float22(self) -> torch.Tensor:
        return torch.zeros(self.num_envs, 2, 2, device=self.device)

    @property
    def stable_progress(self) -> torch.Tensor:
        return (self._stable_streak.float() / self.stable_hold_steps).clamp(0.0, 1.0)

    def step(
        self,
        *,
        qualified_takeoff_event: torch.Tensor,
        foot_contact: torch.Tensor,
        foot_center_xy: torch.Tensor,
        foot_front_xy: torch.Tensor,
        foot_rear_xy: torch.Tensor,
        root_heading_xy: torch.Tensor,
        hold_pose_valid: torch.Tensor,
        physical_fall: torch.Tensor,
        joint_pose_error: torch.Tensor,
        root_height_error: torch.Tensor,
        orientation_error: torch.Tensor,
        root_vertical_speed: torch.Tensor,
        root_horizontal_speed: torch.Tensor,
        root_angular_speed: torch.Tensor,
        episode_step: torch.Tensor,
        root_height: torch.Tensor | None = None,
    ) -> None:
        if foot_contact.shape != (self.num_envs, 2):
            raise ValueError("foot_contact must have shape [num_envs, 2]")
        for name, value in {
            "foot_center_xy": foot_center_xy,
            "foot_front_xy": foot_front_xy,
            "foot_rear_xy": foot_rear_xy,
        }.items():
            if value.shape != (self.num_envs, 2, 2):
                raise ValueError(f"{name} must have shape [num_envs, 2, 2]")

        self.pre_jump_hold_event.zero_()
        self.strict_takeoff_event.zero_()
        self.landing_event.zero_()
        self.stable_landing_event.zero_()
        self.rule_violation_event.zero_()
        self.hold_progress.zero_()
        both_contact = foot_contact.all(dim=-1)
        both_airborne = (~foot_contact).all(dim=-1)
        self.both_feet_contact.copy_(both_contact)
        self.hold_valid_now.copy_(hold_pose_valid & both_contact & ~physical_fall)
        self.recovery_joint_error.copy_(joint_pose_error)
        self.recovery_root_height_error.copy_(root_height_error)
        self.recovery_orientation_error.copy_(orientation_error)
        self.recovery_linear_speed.copy_(
            torch.sqrt(root_vertical_speed.square() + root_horizontal_speed.square())
        )
        self.recovery_angular_speed.copy_(root_angular_speed)

        waiting = ~self.pre_jump_hold_complete & ~self.strict_takeoff & ~self.rule_violation
        # Accumulate valid double-support pose samples inside the enforced
        # opening hold window.  A one-frame contact-sensor dropout must not
        # erase the already demonstrated standing time.  Early qualified
        # takeoff is still rejected, and the action gate prevents movement
        # before the complete opening window has elapsed.
        valid_hold_sample = waiting & self.hold_valid_now
        self._hold_streak = self._hold_streak + valid_hold_sample.long()
        previous_hold_max = self._max_hold_streak.clone()
        self._max_hold_streak = torch.maximum(self._max_hold_streak, self._hold_streak)
        self.hold_progress.copy_((self._max_hold_streak - previous_hold_max).float() / self.pre_jump_hold_steps)
        hold_time_elapsed = (episode_step + 1) >= self.pre_jump_hold_steps
        new_hold = waiting & hold_time_elapsed & self.hold_valid_now
        if self.recovery_grace_steps:
            new_hold &= self._hold_streak >= self.pre_jump_hold_steps
        self.pre_jump_hold_event.copy_(new_hold)
        self.pre_jump_hold_complete |= new_hold

        # The last valid double-support geometry defines the take-off line.
        support = both_contact & ~self.strict_takeoff & ~qualified_takeoff_event
        reset_width_sample = support & ~self._reset_stance_seen
        reset_lateral = torch.stack((-root_heading_xy[:, 1], root_heading_xy[:, 0]), dim=-1)
        reset_width = ((foot_center_xy[:, 1] - foot_center_xy[:, 0]) * reset_lateral).sum(-1).abs()
        self._reset_stance_width = torch.where(reset_width_sample, reset_width, self._reset_stance_width)
        self._reset_stance_seen |= reset_width_sample
        self._last_support_front_xy = torch.where(
            support[:, None, None], foot_front_xy, self._last_support_front_xy
        )
        self._last_support_center_xy = torch.where(
            support[:, None, None], foot_center_xy, self._last_support_center_xy
        )

        early_takeoff = qualified_takeoff_event & ~self.pre_jump_hold_complete
        new_takeoff = qualified_takeoff_event & self.pre_jump_hold_complete & ~self.rule_violation
        self.strict_takeoff_event.copy_(new_takeoff)
        self.strict_takeoff |= new_takeoff
        self.takeoff_step = torch.where(new_takeoff, episode_step, self.takeoff_step)
        lateral = torch.stack((-root_heading_xy[:, 1], root_heading_xy[:, 0]), dim=-1)
        self._takeoff_heading_xy = torch.where(
            new_takeoff[:, None], root_heading_xy, self._takeoff_heading_xy
        )
        self._takeoff_lateral_xy = torch.where(new_takeoff[:, None], lateral, self._takeoff_lateral_xy)
        support_front_projection = (
            self._last_support_front_xy * root_heading_xy[:, None, :]
        ).sum(dim=-1)
        self.takeoff_line_coordinate = torch.where(
            new_takeoff, support_front_projection.amax(dim=-1), self.takeoff_line_coordinate
        )
        takeoff_center = self._last_support_center_xy.mean(dim=1)
        self._takeoff_center_xy = torch.where(
            new_takeoff[:, None], takeoff_center, self._takeoff_center_xy
        )
        takeoff_delta = self._last_support_center_xy[:, 1] - self._last_support_center_xy[:, 0]
        initial_width = (takeoff_delta * lateral).sum(dim=-1).abs()
        if self.recovery_grace_steps:
            initial_width = self._reset_stance_width
        self._initial_stance_width = torch.where(new_takeoff, initial_width, self._initial_stance_width)

        active = self.strict_takeoff & ~self.stable_landing & ~self.rule_violation & ~physical_fall
        unseen = self._first_contact_step < 0
        new_foot_contact = active[:, None] & foot_contact & unseen
        self._first_contact_step = torch.where(
            new_foot_contact, episode_step[:, None], self._first_contact_step
        )

        rear_projection = (foot_rear_xy * self._takeoff_heading_xy[:, None, :]).sum(dim=-1)
        contact_projection = torch.where(
            active[:, None] & foot_contact,
            rear_projection,
            torch.full_like(rear_projection, torch.inf),
        ).amin(dim=-1)
        has_contact = torch.isfinite(contact_projection)
        self.nearest_landing_coordinate = torch.where(
            has_contact,
            torch.minimum(self.nearest_landing_coordinate, contact_projection),
            self.nearest_landing_coordinate,
        )
        has_mark = torch.isfinite(self.nearest_landing_coordinate)
        measured_distance = (self.nearest_landing_coordinate - self.takeoff_line_coordinate).clamp_min(0.0)
        self.forward_jump_distance = torch.where(has_mark, measured_distance, self.forward_jump_distance)

        first_known = self._first_contact_step >= 0
        both_known = first_known.all(dim=-1)
        first_step = torch.where(first_known, self._first_contact_step, episode_step[:, None]).amin(dim=-1)
        waiting_second = active & first_known.any(dim=-1) & ~both_known
        missing_second_too_long = waiting_second & (
            episode_step - first_step > self.max_landing_contact_gap_steps
        )
        contact_gap = (self._first_contact_step[:, 0] - self._first_contact_step[:, 1]).abs()
        self.landing_contact_gap_steps = torch.where(
            both_known, contact_gap, self.landing_contact_gap_steps
        )
        synchronized = both_known & (contact_gap <= self.max_landing_contact_gap_steps)

        foot_delta = foot_center_xy[:, 1] - foot_center_xy[:, 0]
        fore_aft = (foot_delta * self._takeoff_heading_xy).sum(dim=-1).abs()
        width = (foot_delta * self._takeoff_lateral_xy).sum(dim=-1).abs()
        width_error = (width - self._initial_stance_width).abs()
        self.landing_fore_aft_separation.copy_(fore_aft)
        self.landing_stance_width_error.copy_(width_error)
        stance_valid = (
            (fore_aft <= self.max_landing_fore_aft_separation)
            & (width_error <= self.max_landing_stance_width_error)
        )
        invalid_first_landing = active & both_known & both_contact & (~synchronized | ~stance_valid)

        landing_contact = active & both_contact & synchronized & stance_valid
        if self.recovery_grace_steps:
            # Contact detection and final recovery quality are separate.
            severe_stance = (fore_aft > self.severe_fore_aft_separation) | (width_error > self.severe_stance_width_error)
            grace_expired = first_known.any(-1) & (episode_step - first_step > self.recovery_grace_steps)
            invalid_first_landing = active & both_contact & (
                severe_stance | (grace_expired & ~stance_valid)
            )
            landing_contact = active & both_contact & synchronized
        starting_landing = landing_contact & (self._landing_streak == 0)
        if self.recovery_grace_steps:
            starting_landing &= ~self._landing_anchor_valid
        self._landing_anchor_xy = torch.where(
            starting_landing[:, None, None], foot_center_xy, self._landing_anchor_xy
        )
        self._landing_anchor_valid |= starting_landing
        self._landing_streak = torch.where(
            landing_contact, self._landing_streak + 1, torch.zeros_like(self._landing_streak)
        )
        new_landing = active & ~self.landing_detected & (self._landing_streak >= self.landing_debounce_steps)
        self.landing_event.copy_(new_landing)
        self.landing_detected |= new_landing
        self.compliant_landing |= new_landing
        self.landing_step = torch.where(new_landing, episode_step, self.landing_step)
        landing_center = foot_center_xy.mean(dim=1)
        self.lateral_displacement = torch.where(
            new_landing,
            ((landing_center - self._takeoff_center_xy) * self._takeoff_lateral_xy).sum(dim=-1),
            self.lateral_displacement,
        )

        post_landing = self.landing_detected & ~self.stable_landing
        contact_loss = post_landing & ~both_contact
        self._post_landing_contact_loss_streak = torch.where(
            contact_loss,
            self._post_landing_contact_loss_streak + 1,
            torch.zeros_like(self._post_landing_contact_loss_streak),
        )
        repeated_hop = post_landing & (
            both_airborne
            | (self._post_landing_contact_loss_streak > self.max_post_landing_contact_loss_steps)
        )
        slip = torch.linalg.vector_norm(foot_center_xy - self._landing_anchor_xy, dim=-1).amax(dim=-1)
        if self.recovery_grace_steps:
            # Reject a re-hop even before the landing debounce completes.
            repeated_hop |= active & first_known.any(-1) & both_airborne
        self.max_landing_foot_slip = torch.where(
            post_landing & self._landing_anchor_valid,
            torch.maximum(self.max_landing_foot_slip, slip),
            self.max_landing_foot_slip,
        )
        excessive_slip = post_landing & (self.max_landing_foot_slip > self.max_foot_slip)

        violation_now = (
            early_takeoff
            | missing_second_too_long
            | invalid_first_landing
            | repeated_hop
            | excessive_slip
        )
        new_violation = violation_now & ~self.rule_violation
        self.rule_violation_event.copy_(new_violation)
        self.rule_violation |= violation_now

        recovery_valid = (
            post_landing
            & both_contact
            & self.compliant_landing
            & ~self.rule_violation
            & ~physical_fall
            & stance_valid
            & (joint_pose_error <= self.max_recovery_joint_error)
            & (root_height_error <= self.max_recovery_root_height_error)
            & (orientation_error <= self.max_recovery_orientation_error)
            & (root_vertical_speed.abs() <= self.max_recovery_vertical_speed)
            & (root_horizontal_speed <= self.max_recovery_horizontal_speed)
            & (root_angular_speed <= self.max_recovery_angular_speed)
        )
        if self.recovery_grace_steps and root_height is not None:
            recovery_valid &= root_height > self.minimum_recovery_height
        self._stable_streak = torch.where(
            recovery_valid, self._stable_streak + 1, torch.zeros_like(self._stable_streak)
        )
        self.recovery_valid_now.copy_(recovery_valid)
        new_stable = ~self.stable_landing & (self._stable_streak >= self.stable_hold_steps)
        self.stable_landing_event.copy_(new_stable)
        self.stable_landing |= new_stable
        self.stable_step = torch.where(new_stable, episode_step, self.stable_step)
        self.success = self.strict_takeoff & self.compliant_landing & self.stable_landing & ~self.rule_violation

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        for value in vars(self).values():
            if isinstance(value, torch.Tensor) and value.shape[:1] == (self.num_envs,):
                value[ids] = False if value.dtype == torch.bool else 0
        self.nearest_landing_coordinate[ids] = torch.inf
        self.takeoff_step[ids] = -1
        self.landing_step[ids] = -1
        self.stable_step[ids] = -1
        self.landing_contact_gap_steps[ids] = -1
        self._first_contact_step[ids] = -1


def standing_long_jump_metrics(
    state: StandingLongJumpTensorState,
    env_ids: Sequence[int] | None = None,
) -> dict[str, torch.Tensor]:
    ids = slice(None) if env_ids is None else env_ids
    landed = state.landing_detected[ids]
    return {
        "standing_long_jump/pre_jump_hold_rate": state.pre_jump_hold_complete[ids].float().mean(),
        "standing_long_jump/takeoff_rate": state.strict_takeoff[ids].float().mean(),
        "standing_long_jump/landing_rate": landed.float().mean(),
        "standing_long_jump/stable_rate": state.stable_landing[ids].float().mean(),
        "standing_long_jump/success_rate": state.success[ids].float().mean(),
        "standing_long_jump/rule_violation_rate": state.rule_violation[ids].float().mean(),
        "standing_long_jump/distance_mean": masked_mean(state.forward_jump_distance[ids], landed),
        "standing_long_jump/lateral_mean": masked_mean(state.lateral_displacement[ids].abs(), landed),
        "standing_long_jump/contact_gap_steps": masked_mean(
            state.landing_contact_gap_steps[ids].clamp_min(0).float(), landed
        ),
        "standing_long_jump/fore_aft_separation": masked_mean(
            state.landing_fore_aft_separation[ids], landed
        ),
        "standing_long_jump/stance_width_error": masked_mean(
            state.landing_stance_width_error[ids], landed
        ),
        "standing_long_jump/foot_slip": masked_mean(state.max_landing_foot_slip[ids], landed),
        "standing_long_jump/recovery_joint_error": masked_mean(
            state.recovery_joint_error[ids], landed
        ),
        "standing_long_jump/recovery_height_error": masked_mean(state.recovery_root_height_error[ids], landed),
        "standing_long_jump/recovery_orientation_error": masked_mean(state.recovery_orientation_error[ids], landed),
        "standing_long_jump/recovery_speed": masked_mean(state.recovery_linear_speed[ids], landed),
        "standing_long_jump/stable_progress": masked_mean(state.stable_progress[ids], landed),
    }
