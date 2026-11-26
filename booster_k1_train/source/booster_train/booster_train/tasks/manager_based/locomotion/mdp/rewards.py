"""机器人行走（Locomotion）专用奖励函数。

参考 IsaacLab manager_based/locomotion/velocity 实现，适配双足 K1 机器人。

扩散运动先验奖励：
  使用预训练的 DiT 扩散模型评估关节轨迹的"自然度"。
  轨迹越接近运动捕获分布 → 扩散噪声预测损失越小 → 奖励越高。
"""

from __future__ import annotations

import math
import os
import torch
import torch.nn.functional as F
from typing import TYPE_CHECKING

from isaaclab.managers import SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply_inverse, yaw_quat

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def track_lin_vel_xy_yaw_frame_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """奖励在重力对齐（只绕 z 旋转）的机器人本体坐标系中跟踪线速度指令（xy）。

    使用指数核，速度误差越小奖励越接近 1。
    """
    asset = env.scene[asset_cfg.name]
    # 将世界系线速度旋转到本体-yaw 对齐系（忽略 roll/pitch）
    vel_yaw = quat_apply_inverse(yaw_quat(asset.data.root_quat_w), asset.data.root_lin_vel_w[:, :3])
    lin_vel_error = torch.sum(
        torch.square(env.command_manager.get_command(command_name)[:, :2] - vel_yaw[:, :2]),
        dim=1,
    )
    return torch.exp(-lin_vel_error / std**2)


def track_ang_vel_z_world_exp(
    env: ManagerBasedRLEnv,
    command_name: str,
    std: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """奖励在世界系中跟踪偏航角速度指令（z 轴）。

    使用指数核。
    """
    asset = env.scene[asset_cfg.name]
    ang_vel_error = torch.square(
        env.command_manager.get_command(command_name)[:, 2] - asset.data.root_ang_vel_w[:, 2]
    )
    return torch.exp(-ang_vel_error / std**2)


def feet_air_time_positive_biped(
    env: ManagerBasedRLEnv,
    command_name: str,
    threshold: float,
    sensor_cfg: SceneEntityCfg,
) -> torch.Tensor:
    """双足行走步态奖励：鼓励单脚支撑、双脚交替离地。

    奖励 min(air_time, contact_time)（取决于当前是滞空还是着地），
    只对单脚支撑（恰好一只脚着地）给奖，奖励上限为 threshold。
    当速度指令接近零时不奖励。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    contact_time = contact_sensor.data.current_contact_time[:, sensor_cfg.body_ids]
    in_contact = contact_time > 0.0
    in_mode_time = torch.where(in_contact, contact_time, air_time)
    single_stance = torch.sum(in_contact.int(), dim=1) == 1
    reward = torch.min(torch.where(single_stance.unsqueeze(-1), in_mode_time, 0.0), dim=1)[0]
    reward = torch.clamp(reward, max=threshold)
    # 速度指令过小时不鼓励踏步
    reward *= torch.norm(env.command_manager.get_command(command_name)[:, :2], dim=1) > 0.1
    return reward


def feet_slide(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """惩罚足部滑动：足部着地时的水平线速度范数越大惩罚越大。"""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    contacts = (
        contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :]
        .norm(dim=-1)
        .max(dim=1)[0]
        > 1.0
    )
    asset = env.scene[asset_cfg.name]
    body_vel = asset.data.body_lin_vel_w[:, asset_cfg.body_ids, :2]
    reward = torch.sum(body_vel.norm(dim=-1) * contacts, dim=1)
    return reward


def joint_deviation_l1_legs(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """惩罚腿部关节（髋、膝、踝）偏离默认角度。

    保持关节位置接近默认值，避免异常姿态。
    """
    asset = env.scene[asset_cfg.name]
    deviation = torch.sum(
        torch.abs(asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]),
        dim=1,
    )
    return deviation


def stand_still_joint_deviation_l1(
    env: ManagerBasedRLEnv,
    command_name: str,
    command_threshold: float = 0.06,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """速度指令接近零时惩罚关节偏离默认值。

    避免机器人在静止时做无意义的小幅震荡。
    """
    command = env.command_manager.get_command(command_name)
    asset = env.scene[asset_cfg.name]
    deviation = torch.sum(
        torch.abs(asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]),
        dim=1,
    )
    return deviation * (torch.norm(command[:, :2], dim=1) < command_threshold)


# ---------------------------------------------------------------------------
# Diffusion motion prior reward
# ---------------------------------------------------------------------------


def _compute_alphas_cumprod_squaredcos(num_timesteps: int, device: torch.device = torch.device("cpu")) -> torch.Tensor:
    """计算 squaredcos_cap_v2 噪声调度的 α_cumprod。

    与 ``diffusers.DDPMScheduler(beta_schedule="squaredcos_cap_v2")`` 等价。
    """
    alphas_cumprod = []
    for t in range(num_timesteps):
        t_norm = t / num_timesteps
        alpha_bar = math.cos((t_norm + 0.008) / 1.008 * math.pi / 2) ** 2
        alphas_cumprod.append(alpha_bar)
    return torch.tensor(alphas_cumprod, dtype=torch.float32, device=device)


def _load_diffusion_model(env, checkpoint_path: str) -> None:
    """延迟加载 DiT 扩散模型到 ``env._diffusion_*`` 属性上。

    同时设置：
      - env._diffusion_model : DiTDiffusionModel (eval mode)
      - env._normalizer_mean  : 归一化均值，shape (num_frames * per_frame_dim,)
      - env._normalizer_std   : 归一化标准差
      - env._alphas_cumprod   : DDPM α_cumprod 噪声调度
      - env._diffusion_quat_order : 训练数据四元数约定（默认 xyzw）
      - env._diffusion_num_frames / _diffusion_per_frame_dim
    """
    if not os.path.isfile(checkpoint_path):
        raise FileNotFoundError(f"Diffusion checkpoint not found: {checkpoint_path}")

    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=False)

    # 从 checkpoint 推断模型参数
    args = ckpt.get("args", {})
    per_frame_dim = int(args.get("per_frame_dim", ckpt["model_state_dict"]["input_conv.weight"].shape[0]))
    num_frames = int(args.get("num_frames", args.get("seq_len", 16)))
    hidden_dim = args.get("hidden_dim", 256)
    num_heads = args.get("num_heads", 4)
    num_layers = args.get("num_layers", 2)
    dropout = args.get("dropout", 0.0)
    total_dim = num_frames * per_frame_dim

    from rsl_rl.networks import DiTDiffusionModel

    model = DiTDiffusionModel(
        per_frame_dim=per_frame_dim,
        num_frames=num_frames,
        hidden_dim=hidden_dim,
        num_heads=num_heads,
        num_layers=num_layers,
        dropout=dropout,
    )
    model.load_state_dict(ckpt["model_state_dict"])
    model.to(env.device)
    model.eval()

    env._diffusion_model = model
    env._diffusion_num_frames = num_frames
    env._diffusion_per_frame_dim = per_frame_dim
    # GMR CSV / train_diffusion 默认 xyzw；与 Isaac root_quat_w (wxyz) 不同
    env._diffusion_quat_order = args.get("quat_order", "xyzw")
    env._normalizer_mean = ckpt.get("normalizer_mean", torch.zeros(total_dim)).to(env.device)
    env._normalizer_std = ckpt.get("normalizer_std", torch.ones(total_dim)).to(env.device)
    if env._normalizer_mean.numel() != total_dim:
        raise ValueError(
            f"Diffusion normalizer dim {env._normalizer_mean.numel()} != "
            f"num_frames*per_frame_dim ({total_dim}). Retrain or check checkpoint."
        )
    env._alphas_cumprod = _compute_alphas_cumprod_squaredcos(
        args.get("num_timesteps", 50), device=env.device
    )


def diffusion_motion_prior_reward(
    env: ManagerBasedRLEnv,
    asset_name: str = "robot",
    checkpoint_path: str = "",
    num_frames: int = 16,
    num_timesteps: int = 50,
    std: float = 0.3,
) -> torch.Tensor:
    """扩散运动先验奖励：轨迹越符合运动捕获分布，奖励越高。

    核心流程：
      1. 维护长度为 ``num_frames`` 的状态滑动窗口
      2. 归一化后送入 DiT 扩散模型
      3. 随机采样 timestep，加噪 → 预测噪声 → 计算 MSE 损失
      4. 奖励 = exp(-MSE / std²)，值域 (0, 1]

    帧布局须与训练一致（GMR long-jump CSV / ``diffusion_k1_long_jump.yaml``）：
      root_pos(3) + root_quat_xyzw(4) + dof_pos(22) = 29

    训练时请将数据重采样到与控制频率一致（例如 source_fps=30 → target_fps=50），
    这样本 reward 按控制步堆叠的窗口才与模型时间尺度对齐。

    Args:
        env: 强化学习环境。
        asset_name: 机器人 articulation 名称。
        checkpoint_path: DiT 扩散模型 checkpoint 路径（.pt）。
        num_frames: 轨迹窗口帧数；若 checkpoint 含 num_frames 则以 checkpoint 为准。
        num_timesteps: 扩散总步数，需与训练一致。
        std: 指数核的标准差，控制奖励敏感度。

    Returns:
        每环境的扩散似然奖励，shape ``(num_envs,)``。

    Note:
        窗口未满 num_frames 时返回全零奖励。
    """
    # ---- 延迟加载扩散模型 ----
    if not hasattr(env, "_diffusion_model"):
        _load_diffusion_model(env, checkpoint_path)

    # Prefer checkpoint window length when available
    num_frames = int(getattr(env, "_diffusion_num_frames", num_frames))

    # ---- 获取关节位置和 root 数据 ----
    robot = env.scene.articulations[asset_name]
    joint_pos = robot.data.joint_pos  # (num_envs, 22)
    root_pos = robot.data.root_pos_w  # (num_envs, 3)
    root_quat = robot.data.root_quat_w  # (num_envs, 4) Isaac: wxyz
    quat_order = getattr(env, "_diffusion_quat_order", "xyzw")
    if quat_order == "xyzw":
        root_quat = root_quat[:, [1, 2, 3, 0]]  # wxyz → xyzw (GMR CSV)
    elif quat_order != "wxyz":
        raise ValueError(f"Unsupported diffusion quat_order: {quat_order}")
    # 拼接为与训练数据一致的 29 维：root_pos(3) + root_rot(4) + dof_pos(22)
    frame_data = torch.cat([root_pos, root_quat, joint_pos], dim=-1)  # (num_envs, 29)
    frame_dim = frame_data.shape[-1]
    expected_dim = int(getattr(env, "_diffusion_per_frame_dim", frame_dim))
    if frame_dim != expected_dim:
        raise ValueError(
            f"Frame dim {frame_dim} != diffusion per_frame_dim {expected_dim}. "
            "Train the prior on root+quat+dof (29-D), not joint-only npz."
        )

    # ---- 初始化 / 维护滑动窗口缓冲区 ----
    if not hasattr(env, "_frame_history"):
        env._frame_history = torch.zeros(
            env.num_envs, num_frames, frame_dim, device=env.device
        )
        env._frame_history_ptr = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    ptr = env._frame_history_ptr % num_frames
    env._frame_history[torch.arange(env.num_envs, device=env.device), ptr] = frame_data
    env._frame_history_ptr += 1

    # ---- 对缓冲区已满的环境计算扩散奖励，未满的给 0 ----
    mask_full = env._frame_history_ptr >= num_frames  # (num_envs,)
    if not mask_full.any():
        return torch.zeros(env.num_envs, device=env.device)

    # 只取已满环境的帧历史（按环形缓冲区的时间顺序重建）
    n_full = mask_full.sum()
    # 对每个已满环境，按时间顺序读取：[最旧, ..., 最新]
    ptr_full = env._frame_history_ptr[mask_full]  # (n_full,)
    offsets = torch.arange(num_frames, device=env.device).unsqueeze(0)  # (1, num_frames)
    indices = (ptr_full.unsqueeze(1) + offsets + 1) % num_frames  # (n_full, num_frames)
    env_idx = torch.arange(n_full, device=env.device).unsqueeze(1)     # (n_full, 1)
    x_0 = env._frame_history[mask_full][env_idx, indices].reshape(n_full, -1)  # (n_full, total_dim)
    x_0 = (x_0 - env._normalizer_mean) / env._normalizer_std.clamp(min=1e-8)

    # ---- 随机采样 timestep 并加噪（DDPM 前向） ----
    t = torch.randint(0, num_timesteps, (n_full,), device=env.device)
    noise = torch.randn_like(x_0)
    alpha_bar = env._alphas_cumprod[t]  # (n_full,)
    x_t = torch.sqrt(alpha_bar)[:, None] * x_0 + torch.sqrt(1.0 - alpha_bar)[:, None] * noise

    # ---- 扩散模型预测噪声 ----
    with torch.no_grad():
        noise_pred = env._diffusion_model(x_t, t)

    # ---- MSE → 指数奖励 ----
    error = F.mse_loss(noise_pred, noise, reduction="none").mean(dim=-1)

    reward = torch.zeros(env.num_envs, device=env.device)
    reward[mask_full] = torch.exp(-error / std**2)
    return reward


def alive_bonus(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """存活奖励：躯干越竖直奖励越高。

    投影重力 z 分量：直立时为 -1 → 奖励 1.0（上限），
    倾斜 90° 时变为 0 → 奖励 0。
    参考 beyond_mimic 的 upright_posture。
    """
    asset = env.scene[asset_cfg.name]
    body_idx = asset_cfg.body_ids[0]
    quat = asset.data.body_quat_w[:, body_idx]
    projected_gravity = quat_apply_inverse(quat, asset.data.GRAVITY_VEC_W)
    return -projected_gravity[:, 2].clamp(max=0.0)

