"""Place the reference at the robot's pose from the reset, then track that.

Deployment has no compass and no global position. The clip's world yaw is
therefore not a target. Each episode keeps the motion's displacement and its
change in heading, expressed from the trunk pose that was written at reset:

    target = R_yaw (reference - reference_root_at_reset) + robot_root_at_reset

R_yaw turns the clip heading at that reset frame onto the robot's heading.
Roll and pitch stay on the reference, because gravity measures them. The
placed target does not follow the robot again later in the episode.
"""
import torch
from booster_train.tasks.manager_based.supermimic_legacy.math_utils import conjugate, heading, multiply, rotate
from booster_train.tasks.manager_based.supermimic_legacy.rewards import TrackingRewardCfg, tracking_reward_terms


def robust_reward_cfg(dt):
    """Same eight terms. Positive weights still sum to 5, so a perfect step is 0.1."""
    return TrackingRewardCfg(
        dt=dt,
        std_body_pos=0.2,
        std_body_ori=0.25,
        std_body_lin_vel=0.6,
        std_body_ang_vel=1.5,
        std_root_pos=0.3,
        std_root_ori=0.4,
        w_body_pos=1.0,
        w_body_ori=1.2,
        w_body_lin_vel=1.3,
        w_body_ang_vel=1.1,
        w_root_pos=0.2,
        w_root_ori=0.2,
        w_action_rate=-0.03,
        w_joint_limit=-2.0,
    )


def motion_origin(robot_pos, robot_quat, ref_pos, ref_quat):
    """Ten numbers: robot position, reference position, yaw quaternion that aligns them."""
    delta_yaw = multiply(heading(robot_quat), conjugate(heading(ref_quat)))
    return torch.cat((robot_pos, ref_pos, delta_yaw), -1)


def command_origin(command):
    return motion_origin(command.robot_init_pos, command.robot_init_quat,
                         command.ref_init_pos, command.ref_init_quat)


def _parts(origin):
    return origin[..., 0:3], origin[..., 3:6], origin[..., 6:10]


def _align(part, tensor):
    while part.ndim < tensor.ndim:
        part = part.unsqueeze(-2)
    return part


def place_points(points, origin):
    robot_pos, ref_pos, delta_yaw = _parts(origin)
    robot_pos, ref_pos, delta_yaw = _align(robot_pos, points), _align(ref_pos, points), _align(delta_yaw, points)
    return robot_pos + rotate(delta_yaw, points - ref_pos)


def place_quats(quats, origin):
    delta_yaw = _align(_parts(origin)[2], quats)
    return multiply(delta_yaw, quats)


def place_vectors(vectors, origin):
    delta_yaw = _align(_parts(origin)[2], vectors)
    return rotate(delta_yaw, vectors)


def place_bodies(pos, quat, lin, ang, origin):
    return place_points(pos, origin), place_quats(quat, origin), place_vectors(lin, origin), place_vectors(ang, origin)


def placed_reward(task, origin, state, action, previous, phase, bodies=None):
    if bodies is None:
        bodies = task.kinematics(state)
    robot_pos, robot_quat, robot_lin, robot_ang = bodies
    ref = task.reference.at(phase)
    ref_pos, ref_quat, ref_lin, ref_ang = place_bodies(ref['p'], ref['r'], ref['v'], ref['w'], origin)
    return tracking_reward_terms(
        robot_body_pos_w=robot_pos, robot_body_quat_w=robot_quat,
        robot_body_lin_vel_w=robot_lin, robot_body_ang_vel_w=robot_ang,
        ref_body_pos_w=ref_pos, ref_body_quat_w=ref_quat,
        ref_body_lin_vel_w=ref_lin, ref_body_ang_vel_w=ref_ang,
        anchor_index=task.reference.root, joint_pos=state[..., 7:7 + task.n],
        action=action, prev_action=previous, soft_limits=task.joint_limits,
        cfg=task.reward_cfg, reanchor=False)


def bind_initial_frame(env, dt):
    """Record the reset pose and score the simulator reward in that frame."""
    command = env.command_manager.get_term('motion')
    command.track_origin = True
    if getattr(command, '_robust_reward_bound', False):
        return
    task = env.backend()
    task.reward_cfg = robust_reward_cfg(dt)

    def reward_terms(state, action, previous_action, phase, bodies=None):
        return placed_reward(task, command_origin(command), state, action, previous_action, phase, bodies)

    task.reward_terms = reward_terms
    command._robust_reward_bound = True
