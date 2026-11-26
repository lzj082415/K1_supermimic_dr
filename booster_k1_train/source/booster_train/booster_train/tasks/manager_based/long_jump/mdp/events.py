"""Long Jump 专用事件函数（域随机化）。"""

from __future__ import annotations

import torch
from typing import TYPE_CHECKING, Literal

import isaaclab.utils.math as math_utils
from isaaclab.assets import Articulation
from isaaclab.envs.mdp.events import _randomize_prop_by_op
from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def randomize_joint_default_pos(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
    pos_distribution_params: tuple[float, float] | None = None,
    operation: Literal["add", "scale", "abs"] = "abs",
    distribution: Literal["uniform", "log_uniform", "gaussian"] = "uniform",
):
    """随机化关节默认位置（模拟标定误差）。"""
    asset: Articulation = env.scene[asset_cfg.name]
    asset.data.default_joint_pos_nominal = torch.clone(asset.data.default_joint_pos[0])

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    if asset_cfg.joint_ids == slice(None):
        joint_ids = slice(None)
    else:
        joint_ids = torch.tensor(asset_cfg.joint_ids, dtype=torch.int, device=asset.device)

    if pos_distribution_params is not None:
        pos = asset.data.default_joint_pos.to(asset.device).clone()
        pos = _randomize_prop_by_op(
            pos, pos_distribution_params, env_ids, joint_ids, operation=operation, distribution=distribution
        )[env_ids][:, joint_ids]

        if env_ids != slice(None) and joint_ids != slice(None):
            env_ids = env_ids[:, None]
        asset.data.default_joint_pos[env_ids, joint_ids] = pos
        env.action_manager.get_term("joint_pos")._offset[env_ids, joint_ids] = pos


def randomize_rigid_body_com(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    com_range: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg,
):
    """随机化刚体质心位置（使用 com_range 字典指定各轴范围）。"""
    asset: Articulation = env.scene[asset_cfg.name]

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device="cpu")
    else:
        env_ids = env_ids.cpu()

    if asset_cfg.body_ids == slice(None):
        body_ids = torch.arange(asset.num_bodies, dtype=torch.int, device="cpu")
    else:
        body_ids = torch.tensor(asset_cfg.body_ids, dtype=torch.int, device="cpu")

    range_list = [com_range.get(key, (0.0, 0.0)) for key in ["x", "y", "z"]]
    ranges = torch.tensor(range_list, device="cpu")
    rand_samples = math_utils.sample_uniform(ranges[:, 0], ranges[:, 1], (len(env_ids), 3), device="cpu").unsqueeze(1)

    coms = asset.root_physx_view.get_coms().clone()
    coms[:, body_ids, :3] += rand_samples
    asset.root_physx_view.set_coms(coms, env_ids)


def reset_to_default_standing(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg,
):
    """重置机器人到 URDF 默认站立状态（零速度）。

    仿照 beyond_mimic 的 write_joint_state_to_sim + write_root_state_to_sim 模式，
    直接将关节设为默认值、根状态设为零速度，不依赖物理仿真慢慢稳定。
    """
    asset: Articulation = env.scene[asset_cfg.name]

    if env_ids is None:
        env_ids = torch.arange(env.scene.num_envs, device=asset.device)

    # 默认关节位置（URDF 定义），速度清零
    default_joint_pos = asset.data.default_joint_pos[env_ids]
    default_joint_vel = torch.zeros_like(default_joint_pos)

    # 默认根状态：URDF init_state + 环境原点偏移，速度清零
    root_state = asset.data.default_root_state[env_ids].clone()
    root_state[:, 0:3] += env.scene.env_origins[env_ids, :3]   # 位置加环境原点偏移
    root_state[:, 7:13] = 0.0                                   # 线速度 + 角速度全部清零

    asset.write_root_state_to_sim(root_state, env_ids=env_ids)
    asset.write_joint_state_to_sim(default_joint_pos, default_joint_vel, env_ids=env_ids)


def apply_gravity_compensation(
    env: ManagerBasedEnv,
    env_ids: torch.Tensor | None,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
):
    """对机器人躯干施加向上的补偿力，模拟降低的重力。

    从 ``env.cfg.curriculum.gravity_factor`` 动态读取当前重力因子。
    gravity_factor=0.3 → 等效 0.3g；gravity_factor=1.0 → 真实重力（不补偿）。

    该函数作为 interval 事件每步调用，
    训练时通过修改 ``env.cfg.curriculum.gravity_factor`` 逐步增加重力。
    """
    gravity_factor = getattr(env.cfg.curriculum, "gravity_factor", 1.0)
    if gravity_factor >= 1.0:
        return

    asset: Articulation = env.scene[asset_cfg.name]
    masses = asset.root_physx_view.get_masses()        # (num_envs, num_bodies)
    total_mass = masses.sum(dim=1)                       # (num_envs,)

    # 需要抵消的重力 = (1 - factor) * m * g，方向 +z
    g = abs(env.sim.cfg.gravity[2])
    compensation = (1.0 - gravity_factor) * g * total_mass

    if env_ids is None:
        env_ids_device = torch.arange(env.scene.num_envs, device=env.device)
    else:
        env_ids_device = env_ids.to(env.device)

    forces = torch.zeros(len(env_ids_device), 3, device=env.device)
    forces[:, 2] = compensation[env_ids_device]

    asset.root_physx_view.apply_forces_and_torques_at_position(
        force_data=forces,
        position_data=asset.data.root_pos_w[env_ids_device],
        indices=env_ids_device,
        is_global=True,
    )