"""Isaac Lab adapter for vectorized jump outcome and resample diagnostics."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import ContactSensor

from .commands import MotionCommand
from .jump_outcomes_core import JumpOutcomeTensorState, episode_metrics, episode_mode_metrics
from .observations import predict_roll_state_v2

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import TerminationTermCfg


class JumpOutcomeTracker(ManagerTermBase):
    """Collect physical jump outcomes while always returning a false termination.

    Using a stateful termination term provides one call after physics and before an
    episode reset. The returned all-false tensor guarantees this tracker cannot
    terminate an environment or change reward/observation/model inputs.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        params = cfg.params
        self._asset_cfg = params["asset_cfg"]
        self._feet_sensor_cfg = params["feet_sensor_cfg"]
        self._feet_force_threshold = params["feet_force_threshold"]
        self._invalid_contact_force_threshold = params["invalid_contact_force_threshold"]
        self._robot: Articulation = env.scene[params["asset_cfg"].name]
        self._body_masses = self._robot.data.default_mass.to(env.device)
        self._contact_sensor: ContactSensor = env.scene[params["feet_sensor_cfg"].name]
        self._command: MotionCommand = env.command_manager.get_term(params["command_name"])
        self._fall_termination_terms = tuple(params["fall_termination_terms"])
        self._fall_terms_validated = False
        self._bootstrap_phase_id = params.get("bootstrap_phase_id")
        self._standing_phase_id = params.get("standing_phase_id")

        self.state = JumpOutcomeTensorState(
            env.num_envs,
            env.device,
            takeoff_debounce_steps=params["takeoff_debounce_steps"],
            landing_debounce_steps=params["landing_debounce_steps"],
            stability_window_steps=params["stability_window_steps"],
            history_length=params["history_length"],
            max_landing_vertical_speed=params["max_landing_vertical_speed"],
            max_landing_horizontal_speed=params["max_landing_horizontal_speed"],
            max_landing_orientation_error=params["max_landing_orientation_error"],
            min_stable_root_height=params["min_stable_root_height"],
            min_takeoff_vertical_velocity=params["min_takeoff_vertical_velocity"],
            min_com_height_gain=params["min_com_height_gain"],
            min_foot_clearance=params["min_foot_clearance"],
            pre_takeoff_window_steps=params["pre_takeoff_window_steps"],
            step_dt=env.step_dt,
        )

        # Predictor-only provider state. It is intentionally not registered as an
        # observation group, so PPO RolloutStorage and Actor/Critic remain unchanged.
        self._predictor_boundary_id = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._predictor_last_resample_serial = self._command.resample_serial.clone()
        self._outcome_finalized = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._completed_outcome_mask = torch.zeros_like(self._outcome_finalized)
        self._completed_outcome_boundary_id = torch.zeros_like(self._predictor_boundary_id)
        self._completed_forward_distance = torch.zeros(env.num_envs, device=env.device)
        self._completed_max_com_height = torch.zeros(env.num_envs, device=env.device)
        self._completed_landing_vertical_velocity = torch.zeros(env.num_envs, device=env.device)
        self._completed_takeoff_step = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        self._completed_landing_step = torch.full((env.num_envs,), -1, dtype=torch.long, device=env.device)
        self._completed_takeoff_detected = torch.zeros_like(self._outcome_finalized)
        self._completed_landing_detected = torch.zeros_like(self._outcome_finalized)
        self._completed_stable_landing = torch.zeros_like(self._outcome_finalized)
        self._completed_fall = torch.zeros_like(self._outcome_finalized)
        self._completed_success = torch.zeros_like(self._outcome_finalized)
        env.predictor_data_provider = self

    @property
    def takeoff_detected(self) -> torch.Tensor:
        return self.state.takeoff_detected

    @property
    def takeoff_step(self) -> torch.Tensor:
        return self.state.takeoff_step

    @property
    def qualified_takeoff(self) -> torch.Tensor:
        return self.state.qualified_takeoff

    @property
    def normal_standing_episode(self) -> torch.Tensor:
        return self.state.normal_standing_episode

    @property
    def landing_bootstrap_episode(self) -> torch.Tensor:
        return self.state.landing_bootstrap_episode

    @property
    def qualified_takeoff_step(self) -> torch.Tensor:
        return self.state.qualified_takeoff_step

    @property
    def takeoff_root_vz(self) -> torch.Tensor:
        return self.state.takeoff_root_vz

    @property
    def takeoff_com_height(self) -> torch.Tensor:
        return self.state.takeoff_com_height

    @property
    def max_com_height_gain(self) -> torch.Tensor:
        return self.state.max_com_height_gain

    @property
    def min_foot_clearance(self) -> torch.Tensor:
        return self.state.min_foot_clearance

    @property
    def air_time(self) -> torch.Tensor:
        return self.state.air_time

    @property
    def landing_detected(self) -> torch.Tensor:
        return self.state.landing_detected

    @property
    def landing_step(self) -> torch.Tensor:
        return self.state.landing_step

    @property
    def takeoff_position_xy(self) -> torch.Tensor:
        return self.state.takeoff_position_xy

    @property
    def landing_position_xy(self) -> torch.Tensor:
        return self.state.landing_position_xy

    @property
    def forward_jump_distance(self) -> torch.Tensor:
        return self.state.forward_jump_distance

    @property
    def lateral_displacement(self) -> torch.Tensor:
        return self.state.lateral_displacement

    @property
    def max_com_height(self) -> torch.Tensor:
        return self.state.max_com_height

    @property
    def landing_vertical_velocity(self) -> torch.Tensor:
        return self.state.landing_vertical_velocity

    @property
    def landing_horizontal_velocity(self) -> torch.Tensor:
        return self.state.landing_horizontal_velocity

    @property
    def landing_orientation_error(self) -> torch.Tensor:
        return self.state.landing_orientation_error

    @property
    def stable_landing(self) -> torch.Tensor:
        return self.state.stable_landing

    @property
    def trunk_contact(self) -> torch.Tensor:
        return self.state.trunk_contact

    @property
    def fall(self) -> torch.Tensor:
        return self.state.fall

    @property
    def success(self) -> torch.Tensor:
        return self.state.success

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        feet_sensor_cfg: SceneEntityCfg,
        trunk_sensor_cfg: SceneEntityCfg,
        invalid_contact_sensor_cfg: SceneEntityCfg,
        command_name: str,
        feet_force_threshold: float,
        trunk_force_threshold: float,
        invalid_contact_force_threshold: float,
        takeoff_debounce_steps: int,
        landing_debounce_steps: int,
        stability_window_steps: int,
        max_landing_vertical_speed: float,
        max_landing_horizontal_speed: float,
        max_landing_orientation_error: float,
        min_stable_root_height: float,
        min_takeoff_vertical_velocity: float,
        min_com_height_gain: float,
        min_foot_clearance: float,
        pre_takeoff_window_steps: int,
        history_length: int,
        fall_termination_terms: tuple[str, ...],
        bootstrap_phase_id: int | None = None,
        standing_phase_id: int | None = None,
    ) -> torch.Tensor:
        del command_name, takeoff_debounce_steps, landing_debounce_steps, stability_window_steps
        del max_landing_vertical_speed, max_landing_horizontal_speed, max_landing_orientation_error
        del min_stable_root_height, invalid_contact_force_threshold
        del min_takeoff_vertical_velocity, min_com_height_gain, min_foot_clearance
        del pre_takeoff_window_steps, history_length, fall_termination_terms, bootstrap_phase_id, standing_phase_id

        force_history = self._contact_sensor.data.net_forces_w_history
        foot_force = torch.linalg.vector_norm(force_history[:, :, feet_sensor_cfg.body_ids], dim=-1).amax(dim=1)
        trunk_force = torch.linalg.vector_norm(force_history[:, :, trunk_sensor_cfg.body_ids], dim=-1).amax(dim=1)
        invalid_force = torch.linalg.vector_norm(
            force_history[:, :, invalid_contact_sensor_cfg.body_ids], dim=-1
        ).amax(dim=1)
        both_feet_contact = torch.all(foot_force > feet_force_threshold, dim=-1)
        both_airborne = torch.all(foot_force < feet_force_threshold, dim=-1)
        trunk_contact_now = torch.any(trunk_force > trunk_force_threshold, dim=-1)
        invalid_contact_now = torch.any(invalid_force > self._invalid_contact_force_threshold, dim=-1)
        foot_height = (
            self._robot.data.body_pos_w[:, feet_sensor_cfg.body_ids, 2]
            - env.scene.env_origins[:, None, 2]
        )

        masses = self._body_masses
        com_height = (self._robot.data.body_com_pos_w[:, :, 2] * masses).sum(dim=-1) / masses.sum(dim=-1)

        if not self._fall_terms_validated:
            missing_terms = set(self._fall_termination_terms).difference(env.termination_manager.active_terms)
            if missing_terms:
                raise ValueError(f"Unknown fall termination terms: {sorted(missing_terms)}")
            self._fall_terms_validated = True

        termination_fall = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        for term_name in self._fall_termination_terms:
            termination_fall |= env.termination_manager.get_term(term_name)

        self.state.update_resamples(
            self._command.resample_serial,
            self._command.last_resample_was_reset,
            self._command.last_resample_root_pos_delta,
            self._command.last_resample_root_orientation_delta,
            self._command.last_resample_joint_pos_delta,
            self._command.last_resample_root_lin_vel_delta,
        )
        if self._bootstrap_phase_id is not None:
            episode_start = env.episode_length_buf <= 1
            bootstrap_episode = self._command.reset_phase_id == self._bootstrap_phase_id
            self.state.configure_episode_mode(bootstrap_episode, episode_start)
        self.state.step(
            both_airborne=both_airborne,
            both_feet_contact=both_feet_contact,
            trunk_contact_now=trunk_contact_now,
            invalid_contact_now=invalid_contact_now,
            root_position_xy=self._robot.data.root_pos_w[:, :2],
            root_quat_w=self._robot.data.root_quat_w,
            root_lin_vel_w=self._robot.data.root_lin_vel_w,
            root_ang_vel_w=self._robot.data.root_ang_vel_w,
            com_height=com_height,
            foot_height=foot_height,
            root_height=self._robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2],
            episode_step=env.episode_length_buf,
            termination_fall=termination_fall,
            foot_contact_force=foot_force,
        )
        outcome_ready = (self.state.stable_landing | self.state.fall) & ~self._outcome_finalized
        self._capture_completed_outcomes(outcome_ready)
        self._outcome_finalized |= outcome_ready

        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        metrics = episode_metrics(self.state, ids, step_dt=self._env.step_dt)
        metrics.update(
            {
                "motion/air_time": metrics["jump/air_time"],
                "motion/max_height": metrics["jump/max_height_mean"],
                "motion/com_height_gain": metrics["jump/com_height_gain"],
                "motion/min_foot_clearance": metrics["jump/min_foot_clearance"],
                "motion/takeoff_vertical_velocity": metrics["jump/takeoff_vertical_velocity"],
                "motion/landing_velocity": metrics["jump/landing_vertical_velocity_mean"],
                "motion/root_height_after_landing": metrics["jump/root_height_after_landing"],
                "motion/episode_length": self._env.episode_length_buf[ids].float().mean(),
                "Train/mean_episode_length": self._env.episode_length_buf[ids].float().mean(),
            }
        )
        failure_terms = {
            "failure/nonfoot_contact_fall": "nonfoot_contact_fall",
            "failure/trunk_contact_fall": "trunk_contact_fall",
            "failure/orientation_fall": "bad_orientation",
            "failure/timeout": "time_out",
        }
        active_terms = set(self._env.termination_manager.active_terms)
        for metric_name, term_name in failure_terms.items():
            if term_name in active_terms:
                metrics[metric_name] = self._env.termination_manager.get_term(term_name)[ids].float().mean()
            else:
                metrics[metric_name] = torch.zeros((), device=self.device)
        # Short aliases are the canonical v3 failure names. Keep the legacy
        # names above for existing TensorBoard dashboards and evaluations.
        metrics["failure/nonfoot_contact"] = metrics["failure/nonfoot_contact_fall"]
        metrics["failure/trunk_contact"] = metrics["failure/trunk_contact_fall"]
        metrics["failure/orientation"] = metrics["failure/orientation_fall"]

        if self._standing_phase_id is not None and self._bootstrap_phase_id is not None:
            metrics.update(episode_mode_metrics(self.state, ids))
        self._env.extras["log"].update(metrics)

        incomplete_takeoff = self.state.takeoff_detected[ids] & ~self._outcome_finalized[ids]
        self._capture_completed_outcomes_for_ids(ids, incomplete_takeoff)

        previous_serial = self.state.last_seen_resample_serial[ids].clone()
        current_serial = self._command.resample_serial[ids]
        reset_resample = (current_serial != previous_serial) & self._command.last_resample_was_reset[ids]
        self.state.reset(ids)
        self.state.last_seen_resample_serial[ids] = current_serial
        self.state.motion_resample_count[ids] = reset_resample.long()
        # Reset-associated teleports are valid episode boundaries. Keep them in
        # motion_resample_count, but exclude them from cross-history jump maxima.
        self.state.max_root_jump_on_resample[ids] = 0.0
        self.state.max_orientation_jump_on_resample[ids] = 0.0
        self.state.max_joint_jump_on_resample[ids] = 0.0
        self.state.max_root_velocity_jump_on_resample[ids] = 0.0
        self._outcome_finalized[ids] = False

    def initialize_predictor_data(self) -> None:
        """Synchronize the provider after the wrapper's initial environment reset."""
        self._predictor_boundary_id.zero_()
        self._predictor_last_resample_serial.copy_(self._command.resample_serial)
        self._completed_outcome_mask.zero_()

    def get_predictor_frame(self) -> dict[str, torch.Tensor]:
        """Return the current post-reset/post-resample frame on the simulation device."""
        return {
            "state": predict_roll_state_v2(
                self._env,
                self._asset_cfg,
                self._feet_sensor_cfg,
                self._feet_force_threshold,
            ),
            "boundary_id": self._predictor_boundary_id,
            "takeoff_event": self.state.takeoff_event,
        }

    def update_predictor_boundaries(self, dones: torch.Tensor) -> dict[str, torch.Tensor]:
        """Advance sequence ids after an environment transition."""
        dones = dones.to(device=self.device, dtype=torch.bool).view(-1)
        resample_event = self._command.resample_serial != self._predictor_last_resample_serial
        boundary_event = dones | resample_event
        self._predictor_boundary_id += boundary_event.long()
        self._predictor_last_resample_serial.copy_(self._command.resample_serial)
        return {
            "boundary_event": boundary_event,
            "resample_event": resample_event,
        }

    def consume_completed_outcomes(self) -> dict[str, torch.Tensor]:
        """Return at most one completed outcome per env and clear only its event mask."""
        result = {
            "mask": self._completed_outcome_mask.clone(),
            "boundary_id": self._completed_outcome_boundary_id,
            "forward_jump_distance": self._completed_forward_distance,
            "max_com_height": self._completed_max_com_height,
            "landing_vertical_velocity": self._completed_landing_vertical_velocity,
            "takeoff_step": self._completed_takeoff_step,
            "landing_step": self._completed_landing_step,
            "takeoff_detected": self._completed_takeoff_detected,
            "landing_detected": self._completed_landing_detected,
            "stable_landing": self._completed_stable_landing,
            "fall": self._completed_fall,
            "success": self._completed_success,
        }
        self._completed_outcome_mask.zero_()
        return result

    def _capture_completed_outcomes(self, mask: torch.Tensor) -> None:
        self._completed_outcome_mask |= mask
        self._completed_outcome_boundary_id = torch.where(
            mask, self._predictor_boundary_id, self._completed_outcome_boundary_id
        )
        self._completed_forward_distance = torch.where(
            mask, self.state.forward_jump_distance, self._completed_forward_distance
        )
        self._completed_max_com_height = torch.where(mask, self.state.max_com_height, self._completed_max_com_height)
        self._completed_landing_vertical_velocity = torch.where(
            mask, self.state.landing_vertical_velocity, self._completed_landing_vertical_velocity
        )
        self._completed_takeoff_step = torch.where(mask, self.state.takeoff_step, self._completed_takeoff_step)
        self._completed_landing_step = torch.where(mask, self.state.landing_step, self._completed_landing_step)
        self._completed_takeoff_detected = torch.where(
            mask, self.state.takeoff_detected, self._completed_takeoff_detected
        )
        self._completed_landing_detected = torch.where(
            mask, self.state.landing_detected, self._completed_landing_detected
        )
        self._completed_stable_landing = torch.where(
            mask, self.state.stable_landing, self._completed_stable_landing
        )
        self._completed_fall = torch.where(mask, self.state.fall, self._completed_fall)
        self._completed_success = torch.where(mask, self.state.success, self._completed_success)

    def _capture_completed_outcomes_for_ids(self, env_ids: Sequence[int], mask: torch.Tensor) -> None:
        full_mask = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        full_mask[env_ids] = mask
        self._capture_completed_outcomes(full_mask)
