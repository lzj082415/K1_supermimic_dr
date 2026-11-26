from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import matrix_from_quat, subtract_frame_transforms

from booster_train.tasks.manager_based.beyond_mimic.mdp.commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv


def motion_phase(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    """参考动作的归一化相位时钟，编码为 (sin, cos) 避免回放循环处的不连续。

    给无记忆的 MLP 策略提供时间上下文，帮助其对齐起跳/落地等单一瞬间的爆发动作。
    这是一个纯确定性时钟（不依赖状态估计），对 sim2real 友好。
    """
    command: MotionCommand = env.command_manager.get_term(command_name)
    denom = max(int(command.motion.time_step_total) - 1, 1)
    phase = (command.time_steps.float() / denom).clamp(0.0, 1.0)
    angle = 2.0 * torch.pi * phase
    return torch.stack([torch.sin(angle), torch.cos(angle)], dim=-1)


def motion_future_joint_targets(
    env: ManagerBasedEnv,
    command_name: str,
    frame_offsets: Sequence[int],
) -> torch.Tensor:
    """Return future reference joint positions and velocities.

    Each requested frame is laid out as ``[joint_pos, joint_vel]`` and the
    frames are concatenated in ``frame_offsets`` order. Indices beyond the
    motion clip are clamped to its final frame, which keeps the observation
    shape and final target deterministic.

    This observation only depends on the known reference trajectory, so it is
    available both during training and on the deployed policy.
    """
    if len(frame_offsets) == 0:
        raise ValueError("frame_offsets must contain at least one future frame")
    if any(offset <= 0 for offset in frame_offsets):
        raise ValueError("frame_offsets must contain only positive integers")

    command: MotionCommand = env.command_manager.get_term(command_name)
    offsets = torch.as_tensor(frame_offsets, dtype=torch.long, device=command.time_steps.device)
    future_steps = command.time_steps.unsqueeze(-1) + offsets.unsqueeze(0)
    future_steps = future_steps.clamp(max=command.motion.time_step_total - 1)

    joint_pos = command.motion.joint_pos[future_steps]
    joint_vel = command.motion.joint_vel[future_steps]
    final_frame = future_steps == command.motion.time_step_total - 1
    joint_vel = joint_vel.masked_fill(final_frame.unsqueeze(-1), 0.0)

    return torch.cat((joint_pos, joint_vel), dim=-1).reshape(env.num_envs, -1)


def robot_anchor_ori_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    mat = matrix_from_quat(command.robot_anchor_quat_w)
    return mat[..., :2].reshape(mat.shape[0], -1)


def robot_anchor_lin_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, :3].view(env.num_envs, -1)


def robot_anchor_ang_vel_w(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    return command.robot_anchor_vel_w[:, 3:6].view(env.num_envs, -1)


def robot_body_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    pos_b, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )

    return pos_b.view(env.num_envs, -1)


def robot_body_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    num_bodies = len(command.cfg.body_names)
    _, ori_b = subtract_frame_transforms(
        command.robot_anchor_pos_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_anchor_quat_w[:, None, :].repeat(1, num_bodies, 1),
        command.robot_body_pos_w,
        command.robot_body_quat_w,
    )
    mat = matrix_from_quat(ori_b)
    return mat[..., :2].reshape(mat.shape[0], -1)


def motion_anchor_pos_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    pos, _ = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )

    return pos.view(env.num_envs, -1)


def motion_anchor_ori_b(env: ManagerBasedEnv, command_name: str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)

    _, ori = subtract_frame_transforms(
        command.robot_anchor_pos_w,
        command.robot_anchor_quat_w,
        command.anchor_pos_w,
        command.anchor_quat_w,
    )
    mat = matrix_from_quat(ori)
    return mat[..., :2].reshape(mat.shape[0], -1)


def predict_roll_state(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Roll-predict state frame: root_pos(3) + root_quat_xyzw(4) + joint_pos(N) + joint_vel(N).

    For K1 (22 DoF) this is 51-D. Root position is relative to env origin.
    Isaac ``root_quat_w`` is wxyz and is converted to xyzw here.
    """
    asset = env.scene[asset_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    # Isaac Lab stores quaternions as (w, x, y, z)
    quat_wxyz = asset.data.root_quat_w
    quat_xyzw = quat_wxyz[:, [1, 2, 3, 0]]
    joint_pos = asset.data.joint_pos
    joint_vel = asset.data.joint_vel
    return torch.cat([root_pos, quat_xyzw, joint_pos, joint_vel], dim=-1)


def predict_roll_state_v2(
    env: ManagerBasedEnv,
    asset_cfg: SceneEntityCfg,
    feet_sensor_cfg: SceneEntityCfg,
    force_threshold: float = 1.0,
) -> torch.Tensor:
    """Predictor-only physical state, independent of policy observations.

    Layout for K1 is 59-D: root position relative to the environment origin
    (3), root quaternion in Isaac's native wxyz convention (4), root linear
    velocity (3), root angular velocity (3), joint position (22), joint
    velocity (22), and individual left/right foot contact flags (2).
    """
    asset = env.scene[asset_cfg.name]
    contact_sensor = env.scene.sensors[feet_sensor_cfg.name]
    root_pos = asset.data.root_pos_w - env.scene.env_origins
    foot_forces = torch.linalg.vector_norm(
        contact_sensor.data.net_forces_w_history[:, :, feet_sensor_cfg.body_ids], dim=-1
    ).amax(dim=1)
    foot_contact = (foot_forces > force_threshold).to(dtype=asset.data.root_pos_w.dtype)
    return torch.cat(
        (
            root_pos,
            asset.data.root_quat_w,
            asset.data.root_lin_vel_w,
            asset.data.root_ang_vel_w,
            asset.data.joint_pos,
            asset.data.joint_vel,
            foot_contact,
        ),
        dim=-1,
    )


def both_feet_airborne_flag(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    force_threshold: float = 1.0,
) -> torch.Tensor:
    """Binary flag: 1 if both feet are below the contact-force threshold."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]
    airborne = (forces <= force_threshold).all(dim=1)
    return airborne.float().unsqueeze(-1)


def trunk_contact_flag(
    env: ManagerBasedEnv,
    sensor_cfg: SceneEntityCfg,
    force_threshold: float = 10.0,
) -> torch.Tensor:
    """Binary flag: 1 if trunk contact force exceeds the threshold (fall proxy)."""
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]
    contacted = forces > force_threshold
    if contacted.ndim > 1:
        contacted = contacted.any(dim=-1)
    return contacted.float().unsqueeze(-1)
