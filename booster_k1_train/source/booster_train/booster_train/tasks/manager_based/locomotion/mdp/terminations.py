"""Locomotion 专用终止条件函数。"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.assets import Articulation
from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def bad_orientation(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg,
    limit_angle: float = 60.0,
) -> torch.Tensor:
    """躯干倾斜超过 limit_angle 度时终止。

    通过投影重力方向判断：躯干本体坐标系中重力 z 分量越接近 -1 越竖直。
    当 projected_gravity_z > cos(180° - limit_angle) 时返回 True。
    默认 60° 对应 cos120° = -0.5。
    """
    asset: Articulation = env.scene[asset_cfg.name]
    body_quat = asset.data.body_quat_w[:, asset_cfg.body_ids[0]]
    projected_gravity = quat_apply_inverse(body_quat, asset.data.GRAVITY_VEC_W)
    threshold = torch.cos(torch.tensor(180.0 - limit_angle, device=env.device).deg2rad())
    return projected_gravity[:, 2] > threshold