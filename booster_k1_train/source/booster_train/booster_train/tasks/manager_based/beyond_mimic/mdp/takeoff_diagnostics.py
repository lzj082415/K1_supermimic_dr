"""Tensorized Phase-6 diagnostics for successful and failed push attempts."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch
from isaaclab.managers import ManagerTermBase, SceneEntityCfg

from .jump_outcomes import JumpOutcomeTracker
from .takeoff_diagnostics_core import failure_mode_masks, fixed_histogram_probabilities, masked_mean

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


_PHASE_NAMES = ("squat", "push", "contact_loss", "recovery")


class TakeoffFailureDiagnostics(ManagerTermBase):
    """Zero-valued reward term that records per-attempt takeoff mechanics."""

    def __init__(self, cfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        p = cfg.params
        self._outcome_term_name = p["outcome_term_name"]
        tracker = env.termination_manager.get_term_cfg(self._outcome_term_name).func
        if not isinstance(tracker, JumpOutcomeTracker):
            raise TypeError("TakeoffFailureDiagnostics requires JumpOutcomeTracker")
        self._tracker = tracker
        self._robot = env.scene[p["asset_cfg"].name]
        self._contact_sensor = env.scene[p["feet_sensor_cfg"].name]
        self._knee_ids = p["knee_asset_cfg"].joint_ids
        self._hip_ids = p["hip_asset_cfg"].joint_ids
        self._ankle_ids = p["ankle_asset_cfg"].joint_ids
        self._feet_body_ids = p["feet_sensor_cfg"].body_ids
        self._masses = self._robot.data.default_mass.to(env.device)

        self._preload_depth = float(p["preload_depth"])
        self._push_velocity_threshold = float(p["push_velocity_threshold"])
        self._min_root_velocity = float(p["min_root_velocity"])
        self._min_com_gain = float(p["min_com_gain"])
        self._min_foot_clearance = float(p["min_foot_clearance"])
        self._min_knee_extension_velocity = float(p["min_knee_extension_velocity"])
        self._min_hip_extension_velocity = float(p["min_hip_extension_velocity"])
        self._min_ankle_extension_velocity = float(p["min_ankle_extension_velocity"])
        self._min_vertical_ground_reaction_impulse = float(p["min_vertical_ground_reaction_impulse"])
        self._max_unloaded_contact_force = float(p["max_unloaded_contact_force"])
        self._knee_extension_sign = float(p["knee_extension_sign"])
        self._hip_extension_sign = float(p["hip_extension_sign"])
        self._ankle_extension_sign = float(p["ankle_extension_sign"])
        self._histogram_bins = int(p["histogram_bins"])
        self._histogram_ranges = dict(p["histogram_ranges"])
        if self._histogram_bins < 2:
            raise ValueError("histogram_bins must be at least two")
        for metric_name, (lo, hi) in self._histogram_ranges.items():
            if hi <= lo:
                raise ValueError(f"invalid histogram range for {metric_name}: {(lo, hi)}")

        n, device = env.num_envs, env.device
        self._initialized = torch.zeros(n, dtype=torch.bool, device=device)
        self._initial_com_height = torch.zeros(n, device=device)
        self._initial_foot_height = torch.zeros(n, 2, device=device)
        self._minimum_com_height = torch.zeros(n, device=device)
        self._preloaded = torch.zeros(n, dtype=torch.bool, device=device)
        self._attempted = torch.zeros(n, dtype=torch.bool, device=device)
        self._had_contact_loss = torch.zeros(n, dtype=torch.bool, device=device)
        self._phase = torch.zeros(n, dtype=torch.long, device=device)

        self._peak_root_velocity = torch.zeros(n, device=device)
        self._peak_com_gain = torch.zeros(n, device=device)
        self._peak_foot_clearance = torch.zeros(n, device=device)
        self._minimum_contact_force = torch.full((n,), torch.inf, device=device)
        self._peak_knee_extension_velocity = torch.zeros(n, device=device)
        self._peak_hip_extension_velocity = torch.zeros(n, device=device)
        self._peak_ankle_extension_velocity = torch.zeros(n, device=device)
        self._peak_ground_reaction_force_z = torch.zeros(n, device=device)
        self._contact_force_before_push = torch.zeros(n, device=device)
        self._previous_contact_force = torch.zeros(n, device=device)
        self._vertical_ground_reaction_impulse = torch.zeros(n, device=device)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        outcome_term_name: str,
        asset_cfg: SceneEntityCfg,
        knee_asset_cfg: SceneEntityCfg,
        hip_asset_cfg: SceneEntityCfg,
        ankle_asset_cfg: SceneEntityCfg,
        feet_sensor_cfg: SceneEntityCfg,
        preload_depth: float,
        push_velocity_threshold: float,
        min_root_velocity: float,
        min_com_gain: float,
        min_foot_clearance: float,
        min_knee_extension_velocity: float,
        min_hip_extension_velocity: float,
        min_ankle_extension_velocity: float,
        min_vertical_ground_reaction_impulse: float,
        max_unloaded_contact_force: float,
        knee_extension_sign: float,
        hip_extension_sign: float,
        ankle_extension_sign: float,
        histogram_bins: int,
        histogram_ranges: dict[str, tuple[float, float]],
    ) -> torch.Tensor:
        del outcome_term_name, asset_cfg, knee_asset_cfg, hip_asset_cfg, ankle_asset_cfg, feet_sensor_cfg
        del preload_depth, push_velocity_threshold, min_root_velocity, min_com_gain, min_foot_clearance
        del min_knee_extension_velocity, min_hip_extension_velocity, min_ankle_extension_velocity
        del min_vertical_ground_reaction_impulse, max_unloaded_contact_force
        del knee_extension_sign, hip_extension_sign, ankle_extension_sign, histogram_bins, histogram_ranges

        state = self._tracker.state
        com_height = (
            self._robot.data.body_com_pos_w[:, :, 2] * self._masses
        ).sum(dim=-1) / self._masses.sum(dim=-1).clamp_min(1.0e-6)
        foot_height = (
            self._robot.data.body_pos_w[:, self._feet_body_ids, 2]
            - env.scene.env_origins[:, None, 2]
        )
        root_velocity = self._robot.data.root_lin_vel_w[:, 2]
        knee_extension_velocity = (
            self._knee_extension_sign * self._robot.data.joint_vel[:, self._knee_ids]
        ).mean(dim=-1)
        hip_extension_velocity = (
            self._hip_extension_sign * self._robot.data.joint_vel[:, self._hip_ids]
        ).mean(dim=-1)
        ankle_extension_velocity = (
            self._ankle_extension_sign * self._robot.data.joint_vel[:, self._ankle_ids]
        ).mean(dim=-1)

        force_history = self._contact_sensor.data.net_forces_w_history[:, :, self._feet_body_ids]
        contact_force = torch.linalg.vector_norm(force_history, dim=-1).amax(dim=1).sum(dim=-1)
        ground_reaction_force_z = force_history[..., 2].clamp_min(0.0).amax(dim=1).sum(dim=-1)

        start = ~self._initialized
        self._initial_com_height = torch.where(start, com_height, self._initial_com_height)
        self._initial_foot_height = torch.where(start[:, None], foot_height, self._initial_foot_height)
        self._minimum_com_height = torch.where(start, com_height, torch.minimum(self._minimum_com_height, com_height))
        self._previous_contact_force = torch.where(start, contact_force, self._previous_contact_force)
        self._initialized |= start
        self._minimum_com_height = torch.minimum(self._minimum_com_height, com_height)
        self._preloaded |= (self._initial_com_height - self._minimum_com_height) >= self._preload_depth

        new_attempt = (
            ~self._attempted
            & self._preloaded
            & state.both_feet_contact
            & (root_velocity >= self._push_velocity_threshold)
        )
        self._contact_force_before_push = torch.where(
            new_attempt, self._previous_contact_force, self._contact_force_before_push
        )
        self._attempted |= new_attempt
        self._phase = torch.where(new_attempt, torch.ones_like(self._phase), self._phase)
        push_contact = self._attempted & ~self._had_contact_loss & state.both_feet_contact
        self._vertical_ground_reaction_impulse += (
            ground_reaction_force_z * env.step_dt * push_contact.to(ground_reaction_force_z.dtype)
        )
        self._had_contact_loss |= self._attempted & (state.both_airborne | state.takeoff_detected)
        self._phase = torch.where(
            self._attempted & (state.both_airborne | state.takeoff_detected),
            torch.full_like(self._phase, 2),
            self._phase,
        )

        after_push = self._attempted
        self._minimum_contact_force = torch.where(
            after_push,
            torch.minimum(self._minimum_contact_force, contact_force),
            self._minimum_contact_force,
        )
        com_gain = (com_height - self._minimum_com_height).clamp_min(0.0)
        foot_clearance = (foot_height - self._initial_foot_height).amin(dim=-1).clamp_min(0.0)
        new_peak = after_push & (root_velocity > self._peak_root_velocity)
        self._peak_root_velocity = torch.where(new_peak, root_velocity, self._peak_root_velocity)
        self._peak_com_gain = torch.where(new_peak, com_gain, self._peak_com_gain)
        self._peak_foot_clearance = torch.where(new_peak, foot_clearance, self._peak_foot_clearance)
        self._peak_knee_extension_velocity = torch.where(
            new_peak, knee_extension_velocity, self._peak_knee_extension_velocity
        )
        self._peak_hip_extension_velocity = torch.where(
            new_peak, hip_extension_velocity, self._peak_hip_extension_velocity
        )
        self._peak_ankle_extension_velocity = torch.where(
            new_peak, ankle_extension_velocity, self._peak_ankle_extension_velocity
        )
        self._peak_ground_reaction_force_z = torch.where(
            new_peak, ground_reaction_force_z, self._peak_ground_reaction_force_z
        )

        recovery = self._attempted & (
            (self._had_contact_loss & state.both_feet_contact)
            | ((self._peak_root_velocity > 0.0) & (root_velocity <= 0.0) & ~state.both_airborne)
        )
        self._phase = torch.where(recovery, torch.full_like(self._phase, 3), self._phase)
        self._previous_contact_force = contact_force
        return torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        attempted = self._attempted[ids]
        qualified = self._tracker.state.qualified_takeoff[ids]
        successful = attempted & qualified
        failed = attempted & ~qualified
        minimum_contact_force = torch.where(
            torch.isfinite(self._minimum_contact_force[ids]), self._minimum_contact_force[ids], 0.0
        )
        values = {
            "root_vertical_velocity_at_peak": self._peak_root_velocity[ids],
            "com_height_gain_at_peak": self._peak_com_gain[ids],
            "foot_clearance_at_peak": self._peak_foot_clearance[ids],
            "contact_force_before_push": self._contact_force_before_push[ids],
            "minimum_contact_force_after_push": minimum_contact_force,
            "knee_extension_velocity": self._peak_knee_extension_velocity[ids],
            "hip_extension_velocity": self._peak_hip_extension_velocity[ids],
            "ankle_extension_velocity": self._peak_ankle_extension_velocity[ids],
            "ground_reaction_force_z": self._peak_ground_reaction_force_z[ids],
            "vertical_ground_reaction_impulse": self._vertical_ground_reaction_impulse[ids],
        }
        log = self._env.extras.setdefault("log", {})
        log["takeoff_diag/push_attempt_rate"] = attempted.float().mean()
        log["takeoff_diag/successful_candidate_rate"] = successful.float().mean()
        log["takeoff_diag/failed_candidate_rate"] = failed.float().mean()
        for phase_id, phase_name in enumerate(_PHASE_NAMES):
            log[f"takeoff_diag/episode_phase/{phase_name}"] = (self._phase[ids] == phase_id).float().mean()
        for group_name, mask in (("successful", successful), ("failed", failed)):
            for metric_name, value in values.items():
                log[f"takeoff_diag/{group_name}/{metric_name}_mean"] = masked_mean(value, mask)
                lo, hi = self._histogram_ranges[metric_name]
                edges = torch.linspace(lo, hi, self._histogram_bins + 1, device=value.device)
                histogram = fixed_histogram_probabilities(value, mask, edges)
                for bin_id in range(self._histogram_bins):
                    log[f"takeoff_diag/hist/{group_name}/{metric_name}/bin_{bin_id:02d}"] = histogram[bin_id]

        modes = failure_mode_masks(
            attempted,
            qualified,
            self._had_contact_loss[ids],
            self._peak_root_velocity[ids],
            self._peak_com_gain[ids],
            self._peak_foot_clearance[ids],
            self._peak_knee_extension_velocity[ids],
            self._peak_hip_extension_velocity[ids],
            self._peak_ankle_extension_velocity[ids],
            self._vertical_ground_reaction_impulse[ids],
            minimum_contact_force,
            min_root_velocity=self._min_root_velocity,
            min_com_gain=self._min_com_gain,
            min_foot_clearance=self._min_foot_clearance,
            min_knee_extension_velocity=self._min_knee_extension_velocity,
            min_hip_extension_velocity=self._min_hip_extension_velocity,
            min_ankle_extension_velocity=self._min_ankle_extension_velocity,
            min_vertical_ground_reaction_impulse=self._min_vertical_ground_reaction_impulse,
            max_unloaded_contact_force=self._max_unloaded_contact_force,
        )
        for name, mask in modes.items():
            log[f"takeoff_diag/failure_mode/{name}"] = masked_mean(mask.float(), failed)
        for suffix, name in {
            "A": "velocity_without_com_rise",
            "B": "insufficient_impulse",
            "C": "feet_never_unload",
            "D": "insufficient_leg_extension",
        }.items():
            log[f"takeoff/failure_type_{suffix}"] = masked_mean(modes[name].float(), failed)

        for value in (
            self._initialized,
            self._preloaded,
            self._attempted,
            self._had_contact_loss,
        ):
            value[ids] = False
        for value in (
            self._initial_com_height,
            self._initial_foot_height,
            self._minimum_com_height,
            self._phase,
            self._peak_root_velocity,
            self._peak_com_gain,
            self._peak_foot_clearance,
            self._peak_knee_extension_velocity,
            self._peak_hip_extension_velocity,
            self._peak_ankle_extension_velocity,
            self._peak_ground_reaction_force_z,
            self._contact_force_before_push,
            self._previous_contact_force,
            self._vertical_ground_reaction_impulse,
        ):
            value[ids] = 0
        self._minimum_contact_force[ids] = torch.inf
