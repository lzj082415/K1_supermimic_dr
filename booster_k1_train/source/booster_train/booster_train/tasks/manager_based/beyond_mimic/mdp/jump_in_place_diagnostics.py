"""Episode-level physical diagnostics for the jump-in-place task."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.assets import Articulation
from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import ContactSensor

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import TerminationTermCfg


class JumpInPlaceDiagnostics(ManagerTermBase):
    """Track jump diagnostics without affecting episode termination.

    The term is registered as a stateful termination term so it runs after
    physics and can publish completed-episode metrics during manager reset.
    It always returns false and therefore cannot terminate an environment.
    """

    def __init__(self, cfg: TerminationTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        params = cfg.params
        self._robot: Articulation = env.scene[params["asset_cfg"].name]
        self._contact_sensor: ContactSensor = env.scene[params["feet_sensor_cfg"].name]
        self._foot_body_ids = torch.tensor(
            [self._robot.body_names.index(name) for name in params["foot_body_names"]],
            dtype=torch.long,
            device=env.device,
        )
        self._trunk_body_id = self._robot.body_names.index(params["trunk_body_name"])
        self._force_threshold = float(params["force_threshold"])

        self._episode_steps = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)
        self._airborne_steps = torch.zeros_like(self._episode_steps)
        self._airborne_streak = torch.zeros_like(self._episode_steps)
        self._max_airborne_streak = torch.zeros_like(self._episode_steps)
        self._ever_airborne = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._min_foot_force = torch.full((env.num_envs, 2), torch.inf, device=env.device)
        self._max_foot_clearance = torch.zeros(env.num_envs, device=env.device)
        self._max_trunk_vertical_speed = torch.zeros(env.num_envs, device=env.device)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        asset_cfg: SceneEntityCfg,
        feet_sensor_cfg: SceneEntityCfg,
        foot_body_names: tuple[str, str],
        trunk_body_name: str,
        force_threshold: float,
    ) -> torch.Tensor:
        del asset_cfg, foot_body_names, trunk_body_name, force_threshold

        force_history = self._contact_sensor.data.net_forces_w_history
        foot_force = torch.linalg.vector_norm(
            force_history[:, :, feet_sensor_cfg.body_ids], dim=-1
        ).amax(dim=1)
        both_airborne = torch.all(foot_force <= self._force_threshold, dim=-1)

        self._episode_steps += 1
        self._airborne_steps += both_airborne.long()
        self._airborne_streak = torch.where(
            both_airborne,
            self._airborne_streak + 1,
            torch.zeros_like(self._airborne_streak),
        )
        self._max_airborne_streak = torch.maximum(
            self._max_airborne_streak, self._airborne_streak
        )
        self._ever_airborne |= both_airborne
        self._min_foot_force = torch.minimum(self._min_foot_force, foot_force)

        foot_height = (
            self._robot.data.body_pos_w[:, self._foot_body_ids, 2]
            - env.scene.env_origins[:, None, 2]
        )
        bilateral_clearance = foot_height.amin(dim=-1)
        self._max_foot_clearance = torch.maximum(
            self._max_foot_clearance, bilateral_clearance
        )

        trunk_vertical_speed = self._robot.data.body_lin_vel_w[:, self._trunk_body_id, 2]
        self._max_trunk_vertical_speed = torch.maximum(
            self._max_trunk_vertical_speed, trunk_vertical_speed.clamp_min(0.0)
        )

        return torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        episode_steps = self._episode_steps[ids].clamp_min(1)
        min_foot_force = self._min_foot_force[ids]
        min_foot_force = torch.where(
            torch.isfinite(min_foot_force), min_foot_force, torch.zeros_like(min_foot_force)
        )

        log = self._env.extras["log"]
        log["jump_in_place/both_feet_airborne_ratio"] = (
            self._airborne_steps[ids].float() / episode_steps
        ).mean()
        log["jump_in_place/episode_airborne_rate"] = self._ever_airborne[ids].float().mean()
        log["jump_in_place/max_continuous_air_time"] = (
            self._max_airborne_streak[ids].float() * self._env.step_dt
        ).mean()
        log["jump_in_place/min_left_foot_contact_force"] = min_foot_force[:, 0].mean()
        log["jump_in_place/min_right_foot_contact_force"] = min_foot_force[:, 1].mean()
        log["jump_in_place/max_bilateral_foot_clearance"] = self._max_foot_clearance[ids].mean()
        log["jump_in_place/max_trunk_vertical_speed"] = self._max_trunk_vertical_speed[ids].mean()

        self._episode_steps[ids] = 0
        self._airborne_steps[ids] = 0
        self._airborne_streak[ids] = 0
        self._max_airborne_streak[ids] = 0
        self._ever_airborne[ids] = False
        self._min_foot_force[ids] = torch.inf
        self._max_foot_clearance[ids] = 0.0
        self._max_trunk_vertical_speed[ids] = 0.0
