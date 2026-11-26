from __future__ import annotations

import torch
from collections.abc import Sequence
from typing import TYPE_CHECKING, Union

from isaaclab.managers import ManagerTermBase, SceneEntityCfg
from isaaclab.sensors import ContactSensor
from isaaclab.utils.math import quat_apply_inverse, quat_error_magnitude

from booster_train.tasks.manager_based.beyond_mimic.mdp.commands import MotionCommand

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import RewardTermCfg
 

def _get_body_indexes(command: MotionCommand, body_names: list[str] | None) -> list[int]:
    return [i for i, name in enumerate(command.cfg.body_names) if (body_names is None) or (name in body_names)]


def _get_cached_total_mass(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg
) -> torch.Tensor:
    cache = getattr(env, "_jump_reward_total_mass", None)
    if cache is None:
        cache = {}
        env._jump_reward_total_mass = cache
    if asset_cfg.name not in cache:
        robot = env.scene.articulations[asset_cfg.name]
        cache[asset_cfg.name] = robot.data.default_mass.to(env.device).sum(dim=-1).clamp_min(1.0e-6)
    return cache[asset_cfg.name]


def _get_adaptive_sigma(env, key: str | float, error: Union[float, torch.Tensor]):
    if isinstance(key, float):
        return key
    sigma_update_rate = 0.9
    if not hasattr(env, 'reward_sigmas_ema'):
        env.reward_sigmas_ema = {}
        env.reward_sigmas = {}

    env.reward_sigmas_ema[key] = (
        sigma_update_rate * env.reward_sigmas_ema.get(key, torch.tensor([100.], device=env.device)) + (1 - sigma_update_rate) * error
    )
    env.reward_sigmas[key] = torch.minimum(env.reward_sigmas_ema[key], env.reward_sigmas.get(key, torch.tensor([100.], device=env.device))).clip(min=1e-8)
    return torch.sqrt(env.reward_sigmas[key])


def motion_global_anchor_position_error_exp(env: ManagerBasedRLEnv, command_name: str, std: float | str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = torch.sum(torch.square(command.anchor_pos_w - command.robot_anchor_pos_w), dim=-1)
    std = _get_adaptive_sigma(env, std, error.mean())
    return torch.exp(-error / std**2)


def motion_global_anchor_orientation_error_exp(
        env: ManagerBasedRLEnv, command_name: str, std: float | str) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    error = quat_error_magnitude(command.anchor_quat_w, command.robot_anchor_quat_w) ** 2
    std = _get_adaptive_sigma(env, std, error.mean())
    return torch.exp(-error / std**2)


def motion_relative_body_position_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float | str, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_pos_relative_w[:, body_indexes] - command.robot_body_pos_w[:, body_indexes]), dim=-1
    ).mean(dim=-1)
    std = _get_adaptive_sigma(env, std, error.mean())
    return torch.exp(-error / std**2)


def motion_relative_body_orientation_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float | str, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = (
        quat_error_magnitude(command.body_quat_relative_w[:, body_indexes], command.robot_body_quat_w[:, body_indexes])
        ** 2
    ).mean(dim=-1)
    std = _get_adaptive_sigma(env, std, error.mean())
    return torch.exp(-error / std**2)


def motion_global_body_linear_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float | str, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_lin_vel_w[:, body_indexes] - command.robot_body_lin_vel_w[:, body_indexes]), dim=-1
    ).mean(dim=-1)
    std = _get_adaptive_sigma(env, std, error.mean())
    return torch.exp(-error / std**2)


def motion_global_body_angular_velocity_error_exp(
    env: ManagerBasedRLEnv, command_name: str, std: float | str, body_names: list[str] | None = None
) -> torch.Tensor:
    command: MotionCommand = env.command_manager.get_term(command_name)
    body_indexes = _get_body_indexes(command, body_names)
    error = torch.sum(
        torch.square(command.body_ang_vel_w[:, body_indexes] - command.robot_body_ang_vel_w[:, body_indexes]), dim=-1
    ).mean(dim=-1)
    std = _get_adaptive_sigma(env, std, error.mean())
    return torch.exp(-error / std**2)


def feet_stance_time(
        env: ManagerBasedRLEnv, asset_name: str, feet_names: list[str], vel_threshold: float, desired_time: float
) -> torch.Tensor:
    if not hasattr(env, '_buf_feet_stance_time'):
        env._buf_feet_stance_time = torch.zeros(env.num_envs, 2, device=env.device)

    robot = env.scene.articulations[asset_name]
    feet_indexes = [robot.body_names.index(name) for name in feet_names]

    stance = robot.data.body_link_lin_vel_w[:, feet_indexes].norm(dim=-1) < vel_threshold

    first_slide = (env._buf_feet_stance_time > 0.) * (~stance)
    rew_stanceTime = torch.sum((env._buf_feet_stance_time - desired_time).clip(max=0.) * first_slide, dim=1)

    env._buf_feet_stance_time += env.step_dt
    env._buf_feet_stance_time *= stance
    return rew_stanceTime

#long jump define rewards ----------------------------------------------------------------------------------------------------------

def mirror_leg_motion(
    env: ManagerBasedRLEnv, asset_name: str,std: float | str, left_joint_names: list[str], right_joint_names: list[str], right_signs: list[float] | None = None,
) -> torch.Tensor:
    robot = env.scene.articulations[asset_name]
    left_joint_indexes = [robot.joint_names.index(name) for name in left_joint_names]
    right_joint_indexes = [robot.joint_names.index(name) for name in right_joint_names]

    left_joint_state = (
        robot.data.joint_pos[:, left_joint_indexes] - robot.data.default_joint_pos[:, left_joint_indexes]
    )
    right_joint_state = (
        robot.data.joint_pos[:, right_joint_indexes] - robot.data.default_joint_pos[:, right_joint_indexes]
    )

    if right_signs is None:
        right_signs = [1.0] * len(right_joint_names)
    sign = torch.tensor(right_signs, device=env.device, dtype=left_joint_state.dtype)
    right_joint_state = right_joint_state * sign

    error = torch.sum(torch.abs(left_joint_state - right_joint_state), dim=-1)
    std = _get_adaptive_sigma(env, std, error.mean())
    return torch.exp(-error / std**2)


# def both_feet_airborne(
#     env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, force_threshold: float = 1.0,
# ) -> torch.Tensor:
#     """双脚同时离地时给 1，否则 0。"""
#     contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
#     forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]
#     in_contact = forces > force_threshold
#     return (~in_contact).all(dim=1).float()


def both_feet_air_time(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg,
    force_threshold: float = 1.0,
    target_air_time: float = 0.0,
) -> torch.Tensor:
    """双脚同时离地时，按较短那只脚的 current_air_time 给奖励（鼓励滞空）。"""
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    if not contact_sensor.cfg.track_air_time:
        raise RuntimeError("ContactSensor 需要 track_air_time=True")
    forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]
    in_contact = forces > force_threshold
    airborne = ~in_contact
    air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
    # 只有双脚都离地才计奖；取 min 避免单脚点地仍拿满奖励
    both_air = airborne.all(dim=1)
    air_t = air_time.min(dim=1).values
    if target_air_time > 0.0:
        air_t = torch.clamp(air_t, max=target_air_time) #奖励上限 防止刷分
    return torch.where(both_air, air_t, torch.zeros_like(both_air, dtype=air_time.dtype))


def pre_takeoff_upward_velocity(
    env: ManagerBasedRLEnv,
    command_name: str,
    feet_sensor_cfg: SceneEntityCfg,
    invalid_contact_sensor_cfg: SceneEntityCfg,
    start_frame: int = 30,
    end_frame: int = 37,
    force_threshold: float = 1.0,
    invalid_contact_threshold: float = 10.0,
    max_upward_speed: float = 1.2,
) -> torch.Tensor:
    """Reward upward velocity during the inclusive reference push-off frame window."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    reference_push_off = (command.time_steps >= start_frame) & (command.time_steps <= end_frame)

    feet_sensor: ContactSensor = env.scene.sensors[feet_sensor_cfg.name]
    foot_forces = (
        feet_sensor.data.net_forces_w_history[:, :, feet_sensor_cfg.body_ids, :]
        .norm(dim=-1)
        .amax(dim=1)
    )
    both_feet_contact = (foot_forces > force_threshold).all(dim=-1)

    invalid_sensor: ContactSensor = env.scene.sensors[invalid_contact_sensor_cfg.name]
    invalid_forces = (
        invalid_sensor.data.net_forces_w_history[
            :, :, invalid_contact_sensor_cfg.body_ids, :
        ]
        .norm(dim=-1)
        .amax(dim=1)
    )
    no_invalid_contact = (invalid_forces <= invalid_contact_threshold).all(dim=-1)

    upward_progress = (
        command.robot_anchor_lin_vel_w[:, 2].clamp(min=0.0, max=max_upward_speed)
        / max_upward_speed
    )
    return torch.where(
        reference_push_off & both_feet_contact & no_invalid_contact,
        upward_progress,
        torch.zeros_like(upward_progress),
    )


def pre_takeoff_vertical_impulse(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    feet_sensor_cfg: SceneEntityCfg,
    invalid_contact_sensor_cfg: SceneEntityCfg,
    start_frame: int = 30,
    end_frame: int = 37,
    force_threshold: float = 1.0,
    invalid_contact_threshold: float = 10.0,
    gravity_magnitude: float = 9.81,
    target_takeoff_speed: float = 1.2,
    max_impulse_rate: float = 5.0,
) -> torch.Tensor:
    """Shape net upward ground-reaction impulse during reference push-off.

    The returned value is the positive vertical force above the robot's weight,
    divided by mass times target takeoff speed. RewardManager integrates this
    rate over time, so its episode sum is the normalized net vertical impulse.
    """
    command: MotionCommand = env.command_manager.get_term(command_name)
    reference_push_off = (command.time_steps >= start_frame) & (command.time_steps <= end_frame)

    feet_sensor: ContactSensor = env.scene.sensors[feet_sensor_cfg.name]
    force_history = feet_sensor.data.net_forces_w_history[:, :, feet_sensor_cfg.body_ids, :]
    foot_forces = torch.linalg.vector_norm(force_history, dim=-1).amax(dim=1)
    both_feet_contact = (foot_forces > force_threshold).all(dim=-1)
    ground_reaction_force_z = force_history[..., 2].clamp_min(0.0).amax(dim=1).sum(dim=-1)

    invalid_sensor: ContactSensor = env.scene.sensors[invalid_contact_sensor_cfg.name]
    invalid_forces = torch.linalg.vector_norm(
        invalid_sensor.data.net_forces_w_history[
            :, :, invalid_contact_sensor_cfg.body_ids, :
        ],
        dim=-1,
    ).amax(dim=1)
    no_invalid_contact = (invalid_forces <= invalid_contact_threshold).all(dim=-1)

    total_mass = _get_cached_total_mass(env, asset_cfg)
    excess_vertical_force = (ground_reaction_force_z - total_mass * gravity_magnitude).clamp_min(0.0)
    impulse_rate = excess_vertical_force / (total_mass * target_takeoff_speed)
    impulse_rate = impulse_rate.clamp(max=max_impulse_rate)

    active = reference_push_off & both_feet_contact & no_invalid_contact
    return torch.where(active, impulse_rate, torch.zeros_like(impulse_rate))


def reference_squat_depth_tracking(
    env: ManagerBasedRLEnv,
    command_name: str,
    feet_sensor_cfg: SceneEntityCfg,
    invalid_contact_sensor_cfg: SceneEntityCfg,
    start_frame: int = 15,
    end_frame: int = 29,
    force_threshold: float = 1.0,
    invalid_contact_threshold: float = 10.0,
    std: float = 0.03,
) -> torch.Tensor:
    """Track the reference trunk height during the bilateral squat phase."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    phase_active = (command.time_steps >= start_frame) & (command.time_steps <= end_frame)

    feet_sensor: ContactSensor = env.scene.sensors[feet_sensor_cfg.name]
    foot_forces = torch.linalg.vector_norm(
        feet_sensor.data.net_forces_w_history[:, :, feet_sensor_cfg.body_ids, :], dim=-1
    ).amax(dim=1)
    both_feet_contact = (foot_forces > force_threshold).all(dim=-1)

    invalid_sensor: ContactSensor = env.scene.sensors[invalid_contact_sensor_cfg.name]
    invalid_forces = torch.linalg.vector_norm(
        invalid_sensor.data.net_forces_w_history[:, :, invalid_contact_sensor_cfg.body_ids, :], dim=-1
    ).amax(dim=1)
    no_invalid_contact = (invalid_forces <= invalid_contact_threshold).all(dim=-1)

    height_error = command.robot_anchor_pos_w[:, 2] - command.anchor_pos_w[:, 2]
    score = torch.exp(-height_error.square() / std**2)
    active = phase_active & both_feet_contact & no_invalid_contact
    return torch.where(active, score, torch.zeros_like(score))


def pre_takeoff_vertical_velocity_tracking(
    env: ManagerBasedRLEnv,
    command_name: str,
    feet_sensor_cfg: SceneEntityCfg,
    invalid_contact_sensor_cfg: SceneEntityCfg,
    start_frame: int = 30,
    end_frame: int = 37,
    force_threshold: float = 1.0,
    invalid_contact_threshold: float = 10.0,
    std: float = 0.25,
) -> torch.Tensor:
    """Track the reference trunk vertical velocity during push-off."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    phase_active = (command.time_steps >= start_frame) & (command.time_steps <= end_frame)

    feet_sensor: ContactSensor = env.scene.sensors[feet_sensor_cfg.name]
    foot_forces = torch.linalg.vector_norm(
        feet_sensor.data.net_forces_w_history[:, :, feet_sensor_cfg.body_ids, :], dim=-1
    ).amax(dim=1)
    both_feet_contact = (foot_forces > force_threshold).all(dim=-1)

    invalid_sensor: ContactSensor = env.scene.sensors[invalid_contact_sensor_cfg.name]
    invalid_forces = torch.linalg.vector_norm(
        invalid_sensor.data.net_forces_w_history[:, :, invalid_contact_sensor_cfg.body_ids, :], dim=-1
    ).amax(dim=1)
    no_invalid_contact = (invalid_forces <= invalid_contact_threshold).all(dim=-1)

    velocity_error = command.robot_anchor_lin_vel_w[:, 2] - command.anchor_lin_vel_w[:, 2]
    score = torch.exp(-velocity_error.square() / std**2)
    active = phase_active & both_feet_contact & no_invalid_contact
    return torch.where(active, score, torch.zeros_like(score))


def pre_takeoff_leg_extension_velocity_tracking(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    feet_sensor_cfg: SceneEntityCfg,
    invalid_contact_sensor_cfg: SceneEntityCfg,
    start_frame: int = 30,
    end_frame: int = 37,
    force_threshold: float = 1.0,
    invalid_contact_threshold: float = 10.0,
    std: float = 3.0,
) -> torch.Tensor:
    """Track reference hip, knee, and ankle extension speed during push-off."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    phase_active = (command.time_steps >= start_frame) & (command.time_steps <= end_frame)

    feet_sensor: ContactSensor = env.scene.sensors[feet_sensor_cfg.name]
    foot_forces = torch.linalg.vector_norm(
        feet_sensor.data.net_forces_w_history[:, :, feet_sensor_cfg.body_ids, :], dim=-1
    ).amax(dim=1)
    both_feet_contact = (foot_forces > force_threshold).all(dim=-1)

    invalid_sensor: ContactSensor = env.scene.sensors[invalid_contact_sensor_cfg.name]
    invalid_forces = torch.linalg.vector_norm(
        invalid_sensor.data.net_forces_w_history[:, :, invalid_contact_sensor_cfg.body_ids, :], dim=-1
    ).amax(dim=1)
    no_invalid_contact = (invalid_forces <= invalid_contact_threshold).all(dim=-1)

    joint_ids = asset_cfg.joint_ids
    velocity_error = command.robot_joint_vel[:, joint_ids] - command.joint_vel[:, joint_ids]
    mean_squared_error = velocity_error.square().mean(dim=-1)
    score = torch.exp(-mean_squared_error / std**2)
    active = phase_active & both_feet_contact & no_invalid_contact
    return torch.where(active, score, torch.zeros_like(score))


def takeoff_contact_unloading(
    env: ManagerBasedRLEnv,
    command_name: str,
    asset_cfg: SceneEntityCfg,
    feet_sensor_cfg: SceneEntityCfg,
    invalid_contact_sensor_cfg: SceneEntityCfg,
    start_frame: int = 38,
    end_frame: int = 42,
    force_threshold: float = 1.0,
    invalid_contact_threshold: float = 10.0,
    gravity_magnitude: float = 9.81,
    airborne_fraction: float = 0.75,
) -> torch.Tensor:
    """Reward unloading both feet and completing bilateral contact loss."""
    command: MotionCommand = env.command_manager.get_term(command_name)
    phase_active = (command.time_steps >= start_frame) & (command.time_steps <= end_frame)

    feet_sensor: ContactSensor = env.scene.sensors[feet_sensor_cfg.name]
    force_history = feet_sensor.data.net_forces_w_history[:, :, feet_sensor_cfg.body_ids, :]
    foot_forces = torch.linalg.vector_norm(force_history, dim=-1).amax(dim=1)
    both_feet_airborne = (foot_forces <= force_threshold).all(dim=-1)
    ground_reaction_force_z = force_history[..., 2].clamp_min(0.0).amax(dim=1).sum(dim=-1)

    invalid_sensor: ContactSensor = env.scene.sensors[invalid_contact_sensor_cfg.name]
    invalid_forces = torch.linalg.vector_norm(
        invalid_sensor.data.net_forces_w_history[:, :, invalid_contact_sensor_cfg.body_ids, :], dim=-1
    ).amax(dim=1)
    no_invalid_contact = (invalid_forces <= invalid_contact_threshold).all(dim=-1)

    total_mass = _get_cached_total_mass(env, asset_cfg)
    support_ratio = ground_reaction_force_z / (total_mass * gravity_magnitude)
    unloading_score = (1.0 - support_ratio).clamp(min=0.0, max=1.0)
    score = (1.0 - airborne_fraction) * unloading_score
    score += airborne_fraction * both_feet_airborne.to(score.dtype)
    active = phase_active & no_invalid_contact
    return torch.where(active, score, torch.zeros_like(score))


class MissedTakeoffPenalty(ManagerTermBase):
    """Emit one fixed episode penalty if bilateral takeoff misses its deadline."""

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._ever_airborne = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
        self._evaluated = torch.zeros_like(self._ever_airborne)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        command_name: str,
        feet_sensor_cfg: SceneEntityCfg,
        invalid_contact_sensor_cfg: SceneEntityCfg,
        earliest_takeoff_frame: int = 30,
        deadline_frame: int = 42,
        force_threshold: float = 1.0,
        invalid_contact_threshold: float = 10.0,
    ) -> torch.Tensor:
        command: MotionCommand = env.command_manager.get_term(command_name)
        feet_sensor: ContactSensor = env.scene.sensors[feet_sensor_cfg.name]
        foot_forces = torch.linalg.vector_norm(
            feet_sensor.data.net_forces_w_history[:, :, feet_sensor_cfg.body_ids, :], dim=-1
        ).amax(dim=1)
        both_feet_airborne = (foot_forces <= force_threshold).all(dim=-1)

        invalid_sensor: ContactSensor = env.scene.sensors[invalid_contact_sensor_cfg.name]
        invalid_forces = torch.linalg.vector_norm(
            invalid_sensor.data.net_forces_w_history[:, :, invalid_contact_sensor_cfg.body_ids, :], dim=-1
        ).amax(dim=1)
        no_invalid_contact = (invalid_forces <= invalid_contact_threshold).all(dim=-1)

        takeoff_window = (command.time_steps >= earliest_takeoff_frame) & (
            command.time_steps <= deadline_frame
        )
        self._ever_airborne |= takeoff_window & both_feet_airborne & no_invalid_contact
        evaluate = (command.time_steps >= deadline_frame) & ~self._evaluated
        missed = evaluate & ~self._ever_airborne
        self._evaluated |= evaluate

        # RewardManager multiplies by dt; cancel it so the configured negative
        # weight is the total one-shot episode penalty.
        return missed.to(torch.float32) / env.step_dt

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        ids = slice(None) if env_ids is None else env_ids
        self._ever_airborne[ids] = False
        self._evaluated[ids] = False


def reference_gated_airborne(
    env: ManagerBasedRLEnv,
    command_name: str,
    feet_sensor_cfg: SceneEntityCfg,
    invalid_contact_sensor_cfg: SceneEntityCfg,
    foot_body_names: list[str],
    force_threshold: float = 1.0,
    invalid_contact_threshold: float = 10.0,
    min_reference_foot_lift: float = 0.02,
) -> torch.Tensor:
    """Reward real bilateral flight throughout the reference airborne phase."""
    command: MotionCommand = env.command_manager.get_term(command_name)

    foot_indexes = [command.cfg.body_names.index(name) for name in foot_body_names]
    reference_foot_z = command.motion.body_pos_w[
        command.time_steps[:, None], foot_indexes, 2
    ]
    initial_foot_z = command.motion.body_pos_w[0, foot_indexes, 2]
    reference_foot_lift = (reference_foot_z - initial_foot_z).amin(dim=-1)
    reference_airborne = reference_foot_lift > min_reference_foot_lift

    feet_sensor: ContactSensor = env.scene.sensors[feet_sensor_cfg.name]
    foot_forces = (
        feet_sensor.data.net_forces_w_history[:, :, feet_sensor_cfg.body_ids, :]
        .norm(dim=-1)
        .amax(dim=1)
    )
    both_feet_airborne = (foot_forces <= force_threshold).all(dim=-1)

    invalid_sensor: ContactSensor = env.scene.sensors[invalid_contact_sensor_cfg.name]
    invalid_forces = (
        invalid_sensor.data.net_forces_w_history[
            :, :, invalid_contact_sensor_cfg.body_ids, :
        ]
        .norm(dim=-1)
        .amax(dim=1)
    )
    no_invalid_contact = (invalid_forces <= invalid_contact_threshold).all(dim=-1)

    return (reference_airborne & both_feet_airborne & no_invalid_contact).float()


def reference_gated_takeoff_reward(
    env: ManagerBasedRLEnv,
    command_name: str,
    feet_sensor_cfg: SceneEntityCfg,
    invalid_contact_sensor_cfg: SceneEntityCfg,
    foot_body_names: list[str],
    force_threshold: float = 1.0,
    invalid_contact_threshold: float = 10.0,
    min_reference_vertical_speed: float = 0.1,
    min_reference_foot_lift: float = 0.002,
    max_upward_speed: float = 1.2,
    airborne_bonus: float = 0.5,
) -> torch.Tensor:
    """Reward a real upward takeoff only during the reference push-off phase.

    The dense upward-speed component supplies a pre-contact-loss exploration
    signal, while the airborne bonus requires both feet to leave the ground.
    Reference-phase gating prevents the initial hold and landing rebound from
    becoming repeated-hop opportunities. Non-foot contact suppresses the
    complete reward.
    """
    command: MotionCommand = env.command_manager.get_term(command_name)

    foot_indexes = [command.cfg.body_names.index(name) for name in foot_body_names]
    reference_foot_z = command.motion.body_pos_w[
        command.time_steps[:, None], foot_indexes, 2
    ]
    initial_foot_z = command.motion.body_pos_w[0, foot_indexes, 2]
    reference_foot_lift = (reference_foot_z - initial_foot_z).amin(dim=-1)
    reference_upward_speed = command.anchor_lin_vel_w[:, 2]
    reference_push_off = (
        (reference_upward_speed > min_reference_vertical_speed)
        & (reference_foot_lift > min_reference_foot_lift)
    )

    feet_sensor: ContactSensor = env.scene.sensors[feet_sensor_cfg.name]
    foot_forces = (
        feet_sensor.data.net_forces_w_history[:, :, feet_sensor_cfg.body_ids, :]
        .norm(dim=-1)
        .amax(dim=1)
    )
    both_feet_airborne = (foot_forces <= force_threshold).all(dim=-1)

    invalid_sensor: ContactSensor = env.scene.sensors[invalid_contact_sensor_cfg.name]
    invalid_forces = (
        invalid_sensor.data.net_forces_w_history[
            :, :, invalid_contact_sensor_cfg.body_ids, :
        ]
        .norm(dim=-1)
        .amax(dim=1)
    )
    no_invalid_contact = (invalid_forces <= invalid_contact_threshold).all(dim=-1)

    upward_progress = (
        command.robot_anchor_lin_vel_w[:, 2].clamp(min=0.0, max=max_upward_speed)
        / max_upward_speed
    )
    score = upward_progress + airborne_bonus * both_feet_airborne.float()
    return torch.where(
        reference_push_off & no_invalid_contact,
        score,
        torch.zeros_like(score),
    )


# def motion_gated_both_feet_air_time(
#     env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg, foot_body_names: list[str], foot_height_threshold: float = 0.05, force_threshold: float = 1.0,
# ) -> torch.Tensor:
#     """仅在参考动作双脚也离地时，奖励机器人双脚腾空时长。"""
#     command: MotionCommand = env.command_manager.get_term(command_name)
#     contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
#     foot_indexes = _get_body_indexes(command, foot_body_names)
#     # 参考 motion 脚的高度（相对 env 原点 z）
#     ref_foot_z = command.body_pos_w[:, foot_indexes, 2]
#     motion_airborne = (ref_foot_z > foot_height_threshold).all(dim=1)
#     forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]
#     robot_airborne = (forces <= force_threshold).all(dim=1)
#     air_time = contact_sensor.data.current_air_time[:, sensor_cfg.body_ids]
#     reward = torch.where(robot_airborne, air_time.min(dim=1).values, torch.zeros_like(robot_airborne, dtype=air_time.dtype))
#     return reward * motion_airborne.float()


# def jump_height_reward(
#     env: ManagerBasedRLEnv, asset_name: str, body_name: str = "Trunk"
# ) -> torch.Tensor:
#     """奖励Trunk（躯干）在跳跃过程中达到的高度。"""
#     robot = env.scene.articulations[asset_name]
#     body_idx = robot.body_names.index(body_name)
#     trunk_z = robot.data.body_pos_w[:, body_idx, 2]  # 世界坐标系Z
#     # 取移动窗口内的最大值，或者直接奖励当前高度


# def jump_apex_reward(
#     env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg,
#     force_threshold: float = 1.0,
# ) -> torch.Tensor:
#     """仅在双脚离地时，奖励躯干与地面的距离。"""
#     command: MotionCommand = env.command_manager.get_term(command_name)
#     contact_sensor = env.scene.sensors[sensor_cfg.name]
#     forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]
#     airborne = (forces <= force_threshold).all(dim=1)  # 双脚离地

#     # 相对环境原点的高度
#     trunk_z = command.robot_anchor_pos_w[:, 2]
#     # 或者用 body_pos_w 减去地面高度（0）
#     return airborne.float() * trunk_z.clamp(min=0.0)


def long_jump_distance_reward(
    env: ManagerBasedRLEnv, command_name: str, sensor_cfg: SceneEntityCfg,
    force_threshold: float = 1.0, max_speed: float = 2.5,
) -> torch.Tensor:
    """飞行阶段奖励躯干前向水平速度（带上限）。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    contact_sensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]
    airborne = (forces <= force_threshold).all(dim=1)

    # 世界坐标系下的水平速度（XY 平面），并 clip 到上限
    trunk_vel = command.robot_anchor_lin_vel_w
    horizontal_speed = torch.norm(trunk_vel[:, :2], dim=-1)
    horizontal_speed = torch.clamp(horizontal_speed, max=max_speed) #奖励上限 防止刷分
    return airborne.float() * horizontal_speed


def takeoff_velocity_reward(
    env: ManagerBasedRLEnv, command_name: str, max_speed: float = 3.0,
) -> torch.Tensor:
    """起跳阶段奖励躯干向上速度（向上为正，带上限）。"""
    command: MotionCommand = env.command_manager.get_term(command_name)
    upward_vel = command.robot_anchor_lin_vel_w[:, 2]
    return upward_vel.clamp(min=0.0, max=max_speed)


def feet_landing_stability(
    env: ManagerBasedRLEnv, asset_name: str, sensor_cfg: SceneEntityCfg,
    body_name: str = "Trunk", force_threshold: float = 1.0, std: float = 1.0,
    landing_window: float = 0.0,
) -> torch.Tensor:
    """落地后短时间窗内，奖励躯干水平速度小，鼓励稳定落地、吸收冲击。

    落地瞬间水平速度越接近 0, 奖励越接近 1, 速度越大奖励越小。

    当 landing_window > 0 时，仅在“双脚腾空 -> 双脚触地”这一下降沿之后的
    landing_window 秒内给奖；否则会在起跳助跑/站立等所有触地阶段奖励“躯干慢”，
    退化为奖励原地不动, 阻碍起跳。landing_window <= 0 时退回旧行为（所有触地帧给奖）。
    """
    contact_sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    forces = contact_sensor.data.net_forces_w_history[:, :, sensor_cfg.body_ids, :].norm(dim=-1).max(dim=1)[0]
    grounded = (forces > force_threshold).all(dim=1)

    robot = env.scene.articulations[asset_name]
    body_idx = robot.body_names.index(body_name)
    horizontal_vel = torch.norm(robot.data.body_lin_vel_w[:, body_idx, :2], dim=-1)
    reward = torch.exp(-torch.square(horizontal_vel) / std**2)

    if landing_window <= 0.0:
        return grounded.float() * reward

    airborne = (forces <= force_threshold).all(dim=1)
    if not hasattr(env, "_buf_landing_timer"):
        env._buf_landing_timer = torch.zeros(env.num_envs, device=env.device)
        env._buf_prev_airborne = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)

    # 检测“腾空 -> 触地”的下降沿，触发落地计时窗
    just_landed = env._buf_prev_airborne & grounded
    env._buf_landing_timer = torch.where(
        just_landed, torch.full_like(env._buf_landing_timer, landing_window), env._buf_landing_timer
    )
    env._buf_prev_airborne = airborne

    in_landing = (env._buf_landing_timer > 0.0) & grounded
    env._buf_landing_timer = (env._buf_landing_timer - env.step_dt).clamp(min=0.0)
    return in_landing.float() * reward


def upright_posture(
    env: ManagerBasedRLEnv, asset_name: str, body_name: str = "Trunk", std: float = 0.3,
) -> torch.Tensor:
    """奖励躯干保持竖直（投影重力的 z 分量接近 -1），防止机器人躺下。"""
    robot = env.scene.articulations[asset_name]
    body_idx = robot.body_names.index(body_name)
    quat = robot.data.body_quat_w[:, body_idx]
    projected_gravity = quat_apply_inverse(quat, robot.data.GRAVITY_VEC_W)
    # 竖直时 projected_gravity[:, 2] == -1，误差为 0
    error = 1.0 + projected_gravity[:, 2]
    return torch.exp(-torch.square(error) / std**2)
