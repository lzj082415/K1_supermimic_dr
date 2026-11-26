"""机器人跳远（Long Jump）专用奖励函数。

适配双足 K1 机器人的立定跳远任务。
"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import quat_apply_inverse

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


# ---------------------------------------------------------------------------
# 通用奖励
# ---------------------------------------------------------------------------


def alive_bonus(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """存活奖励：躯干越竖直奖励越高。

    投影重力 z 分量：直立时为 -1 → 奖励 1.0（上限），
    倾斜 90° 时变为 0 → 奖励 0。
    """
    asset = env.scene[asset_cfg.name]
    body_idx = asset_cfg.body_ids[0]
    quat = asset.data.body_quat_w[:, body_idx]
    projected_gravity = quat_apply_inverse(quat, asset.data.GRAVITY_VEC_W)
    return -projected_gravity[:, 2].clamp(max=0.0)


# ---------------------------------------------------------------------------
# 立定跳远专用奖励
# ---------------------------------------------------------------------------


def long_jump_forward_vel(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """奖励向前的线速度（世界系 x 轴正方向）。

    使用 ReLU 截断负速度（后退不扣分），开方避免速度过大饱和过快。
    """
    asset = env.scene[asset_cfg.name]
    vel_x = asset.data.root_lin_vel_w[:, 0]
    return torch.sqrt(torch.clamp(vel_x, min=0.0))


def long_jump_height(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
    target_height: float = 0.3,
    std: float = 0.3,
) -> torch.Tensor:
    """奖励躯干达到目标腾空高度（鼓励跳离地面）。

    target_height: 躯干相对初始 z 高度的目标增量（约 30 cm 腾空）。
    """
    asset = env.scene[asset_cfg.name]
    current_z = asset.data.root_pos_w[:, 2]
    default_z = asset.data.default_root_state[0, 2]
    height = current_z - default_z
    height_error = torch.square(height - target_height)
    return torch.exp(-height_error / std**2)


def long_jump_distance(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """奖励从起始位置向前的最大位移（世界系 x 轴，单位 m）。

    缓存 episode 起始 x 位置到 ``env._jump_start_x``，
    每步返回当前位移；episode 重置时自动更新起点。
    """
    asset = env.scene[asset_cfg.name]
    current_x = asset.data.root_pos_w[:, 0]

    if not hasattr(env, "_jump_start_x"):
        env._jump_start_x = current_x.clone()

    # episode 刚重置的环境更新起始位置
    just_reset = env.episode_length_buf == 0
    if just_reset.any():
        env._jump_start_x[just_reset] = current_x[just_reset]

    distance = current_x - env._jump_start_x
    return torch.clamp(distance, min=0.0)


def long_jump_landing_stability(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """惩罚落地后的晃动：躯干 xy 线速度 + 绕 xy 角速度。

    前半段（起跳）速度大时指数核自然惩罚小，不影响学习；
    后半段（落地）速度越小奖励越高。
    """
    asset = env.scene[asset_cfg.name]
    lin_vel_xy = torch.norm(asset.data.root_lin_vel_w[:, :2], dim=1)
    ang_vel_xy = torch.norm(asset.data.root_ang_vel_w[:, :2], dim=1)
    instability = lin_vel_xy + ang_vel_xy
    return torch.exp(-instability)