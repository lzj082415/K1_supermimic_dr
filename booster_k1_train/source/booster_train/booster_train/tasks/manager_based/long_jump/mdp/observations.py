"""Long Jump 粗未来特征观测（供 FuturePredict 算法使用）。"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def coarse_future_phi(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("contact_forces", body_names=["left_foot_link", "right_foot_link"]),
    force_threshold: float = 1.0,
) -> torch.Tensor:
    """当前时刻粗未来特征 ``φ``，约 9 维。

    组成（与多秒未来预测目标一致）：
      - 相对默认站立高度 (1)
      - 世界系线速度 x, z (2)
      - 世界系角速度 z (1)
      - 投影重力 (3)
      - 左右脚是否接触 (2)

    Returns:
        Tensor of shape ``(num_envs, 9)``.
    """
    asset = env.scene[asset_cfg.name]
    height = (asset.data.root_pos_w[:, 2] - asset.data.default_root_state[:, 2]).unsqueeze(-1)
    lin_xz = asset.data.root_lin_vel_w[:, [0, 2]]
    ang_z = asset.data.root_ang_vel_w[:, 2:3]
    projected_gravity = quat_apply_inverse(asset.data.root_quat_w, asset.data.GRAVITY_VEC_W)

    contact_sensor = env.scene.sensors[sensor_cfg.name]
    # net_forces_w: (N, B, 3) for selected bodies
    forces = contact_sensor.data.net_forces_w[:, sensor_cfg.body_ids, :]
    in_contact = (torch.norm(forces, dim=-1) > force_threshold).to(dtype=height.dtype)

    return torch.cat([height, lin_xz, ang_z, projected_gravity, in_contact], dim=-1)
