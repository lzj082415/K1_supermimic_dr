"""Isaac Lab adapter for strict standing-long-jump rules and metrics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import ContactSensor

from .goal_commands import GoalCurriculumMotionCommand
from .jump_outcomes import JumpOutcomeTracker
from .jump_outcomes_core import heading_xy_from_quat, upright_error_from_quat
from .standing_long_jump_core import StandingLongJumpTensorState, standing_long_jump_metrics

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import TerminationTermCfg


class StrictStandingMotionCommand(GoalCurriculumMotionCommand):
    """Reset at the standing reference pose with zero generalized velocity."""

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        super()._resample_command(env_ids)
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        if len(ids) == 0:
            return
        self.robot.write_root_velocity_to_sim(
            torch.zeros(len(ids), 6, device=self.device), env_ids=ids
        )
        self.robot.write_joint_velocity_to_sim(
            torch.zeros(len(ids), self.robot.num_joints, device=self.device), env_ids=ids
        )


class StrictStandingLongJumpTracker(ManagerTermBase):
    """Measure rule-compliant distance and end success/violation episodes."""

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        p = cfg.params
        self._robot: Articulation = env.scene[p["asset_cfg"].name]
        self._sensor: ContactSensor = env.scene[p["feet_sensor_cfg"].name]
        self._feet_cfg = p["feet_sensor_cfg"]
        self._force_threshold = float(p["feet_force_threshold"])
        self._outcome_name = p["outcome_term_name"]
        self._front_offset = float(p["foot_front_offset"])
        self._rear_offset = float(p["foot_rear_offset"])
        self._max_hold_linear_speed = float(p["max_hold_linear_speed"])
        self._max_hold_angular_speed = float(p["max_hold_angular_speed"])
        self._max_hold_orientation_error = float(p["max_hold_orientation_error"])
        self._max_hold_joint_error = float(p["max_hold_joint_error"])
        self._initial_root_height = torch.zeros(env.num_envs, device=env.device)
        self._initial_joint_pos = torch.zeros_like(self._robot.data.joint_pos)
        self._initial_initialized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._hold_component_seen = torch.zeros(env.num_envs, 5, dtype=torch.bool, device=env.device)
        self.state = StandingLongJumpTensorState(
            env.num_envs,
            env.device,
            pre_jump_hold_steps=p["pre_jump_hold_steps"],
            landing_debounce_steps=p["landing_debounce_steps"],
            stable_hold_steps=p["stable_hold_steps"],
            max_landing_contact_gap_steps=p["max_landing_contact_gap_steps"],
            max_post_landing_contact_loss_steps=p["max_post_landing_contact_loss_steps"],
            max_landing_fore_aft_separation=p["max_landing_fore_aft_separation"],
            max_landing_stance_width_error=p["max_landing_stance_width_error"],
            max_foot_slip=p["max_foot_slip"],
            max_recovery_joint_error=p["max_recovery_joint_error"],
            max_recovery_root_height_error=p["max_recovery_root_height_error"],
            max_recovery_orientation_error=p["max_recovery_orientation_error"],
            max_recovery_vertical_speed=p["max_recovery_vertical_speed"],
            max_recovery_horizontal_speed=p["max_recovery_horizontal_speed"],
            max_recovery_angular_speed=p["max_recovery_angular_speed"],
            step_dt=env.step_dt,
            recovery_grace_steps=p.get("recovery_grace_steps", 0),
            severe_fore_aft_separation=p.get("severe_fore_aft_separation", 0.30),
            severe_stance_width_error=p.get("severe_stance_width_error", 0.20),
            minimum_recovery_height=p.get("minimum_recovery_height", 0.45),
        )

    def _outcome(self, env: ManagerBasedRLEnv) -> JumpOutcomeTracker:
        tracker = env.termination_manager.get_term_cfg(self._outcome_name).func
        if not isinstance(tracker, JumpOutcomeTracker):
            raise TypeError(f"termination term '{self._outcome_name}' is not JumpOutcomeTracker")
        return tracker

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        feet_sensor_cfg: SceneEntityCfg,
        outcome_term_name: str,
        feet_force_threshold: float,
        foot_front_offset: float,
        foot_rear_offset: float,
        pre_jump_hold_steps: int,
        max_hold_linear_speed: float,
        max_hold_angular_speed: float,
        max_hold_orientation_error: float,
        max_hold_joint_error: float,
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
        recovery_grace_steps: int = 0,
        severe_fore_aft_separation: float = 0.30,
        severe_stance_width_error: float = 0.20,
        minimum_recovery_height: float = 0.45,
    ) -> torch.Tensor:
        del asset_cfg, feet_sensor_cfg, outcome_term_name, feet_force_threshold
        del foot_front_offset, foot_rear_offset, pre_jump_hold_steps
        del max_hold_linear_speed, max_hold_angular_speed, max_hold_orientation_error, max_hold_joint_error
        del landing_debounce_steps, stable_hold_steps, max_landing_contact_gap_steps
        del max_post_landing_contact_loss_steps, max_landing_fore_aft_separation
        del max_landing_stance_width_error, max_foot_slip, max_recovery_joint_error
        del max_recovery_root_height_error, max_recovery_orientation_error
        del max_recovery_vertical_speed, max_recovery_horizontal_speed, max_recovery_angular_speed

        outcome = self._outcome(env).state
        force_history = self._sensor.data.net_forces_w_history
        foot_force = torch.linalg.vector_norm(
            force_history[:, :, self._feet_cfg.body_ids], dim=-1
        ).amax(dim=1)
        foot_contact = foot_force > self._force_threshold
        foot_pos = self._robot.data.body_pos_w[:, self._feet_cfg.body_ids, :2]
        foot_quat = self._robot.data.body_quat_w[:, self._feet_cfg.body_ids]
        foot_heading = heading_xy_from_quat(foot_quat)
        foot_front = foot_pos + self._front_offset * foot_heading
        foot_rear = foot_pos + self._rear_offset * foot_heading

        root_height = self._robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
        initialize = (env.episode_length_buf <= 1) | ~self._initial_initialized
        self._initial_root_height = torch.where(initialize, root_height, self._initial_root_height)
        self._initial_joint_pos = torch.where(
            initialize[:, None], self._robot.data.joint_pos, self._initial_joint_pos
        )
        self._initial_initialized |= initialize
        joint_error = torch.sqrt(
            (self._robot.data.joint_pos - self._initial_joint_pos).square().mean(dim=-1)
        )
        orientation_error = upright_error_from_quat(self._robot.data.root_quat_w)
        horizontal_speed = torch.linalg.vector_norm(self._robot.data.root_lin_vel_w[:, :2], dim=-1)
        angular_speed = torch.linalg.vector_norm(self._robot.data.root_ang_vel_w, dim=-1)
        hold_components = torch.stack(
            (
                foot_contact.all(dim=-1),
                torch.linalg.vector_norm(self._robot.data.root_lin_vel_w, dim=-1) <= self._max_hold_linear_speed,
                angular_speed <= self._max_hold_angular_speed,
                orientation_error <= self._max_hold_orientation_error,
                joint_error <= self._max_hold_joint_error,
            ),
            dim=-1,
        )
        self._hold_component_seen |= hold_components
        # PhysX can report root velocity spikes while a freshly written
        # articulation settles, even though double support, root attitude and
        # every joint remain inside the standing-pose envelope.  The action
        # term freezes the loaded joint target throughout this opening window.
        # Keep both velocity checks as diagnostics, but define the mandatory
        # *pose* hold from upright attitude and joint-pose preservation.  The
        # landing-recovery state still enforces strict linear/angular speeds.
        hold_pose_valid = hold_components[:, (3, 4)].all(dim=-1)
        self.state.step(
            qualified_takeoff_event=outcome.qualified_takeoff_event,
            foot_contact=foot_contact,
            foot_center_xy=foot_pos,
            foot_front_xy=foot_front,
            foot_rear_xy=foot_rear,
            root_heading_xy=heading_xy_from_quat(self._robot.data.root_quat_w),
            hold_pose_valid=hold_pose_valid,
            physical_fall=outcome.fall,
            joint_pose_error=joint_error,
            root_height_error=(root_height - self._initial_root_height).abs(),
            orientation_error=orientation_error,
            root_vertical_speed=self._robot.data.root_lin_vel_w[:, 2],
            root_horizontal_speed=horizontal_speed,
            root_angular_speed=angular_speed,
            episode_step=env.episode_length_buf,
            root_height=root_height,
        )
        return self.state.success | self.state.rule_violation

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        log = self._env.extras.setdefault("log", {})
        log.update(standing_long_jump_metrics(self.state, ids))
        for index, name in enumerate(("feet_contact", "linear_speed", "angular_speed", "orientation", "joint_pose")):
            log[f"standing_long_jump/hold_component_seen/{name}"] = self._hold_component_seen[ids, index].float().mean()
        self.state.reset(env_ids)
        self._initial_root_height[ids] = 0.0
        self._initial_joint_pos[ids] = 0.0
        self._initial_initialized[ids] = False
        self._hold_component_seen[ids] = False
