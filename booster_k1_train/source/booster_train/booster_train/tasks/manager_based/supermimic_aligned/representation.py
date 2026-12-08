"""Gencoord state, strided goal, and analytic termination from /root/supermimic.

The K1 simulator stores root angular velocity in the trunk frame. The official
full state stores it in the world frame and rotates it into the body on the
way into the representation. This module accepts the K1 layout directly.
"""
import math
import torch
from booster_train.tasks.manager_based.supermimic_legacy.math_utils import (
    conjugate, gravity, multiply, rotate, rotation6, unit,
)


def split_state(state):
    n = (state.shape[-1] - 13) // 2
    return (state[..., :3], state[..., 3:7], state[..., 7:7 + n],
            state[..., 7 + n:10 + n], state[..., 10 + n:13 + n], state[..., 13 + n:])


def split_rep(rep):
    n = (rep.shape[-1] - 10) // 2
    return (rep[..., 0:1], rep[..., 1:4], rep[..., 4:7], rep[..., 7:10],
            rep[..., 10:10 + n], rep[..., 10 + n:])


def represent(state):
    """Rep state [z, gravity_b, v_b, w_b, q, dq]. Angular velocity is already body-frame."""
    pos, quat, joints, lin_w, ang_b, dq = split_state(state)
    quat = unit(quat)
    return torch.cat((pos[..., 2:3], gravity(quat), rotate(conjugate(quat), lin_w),
                      ang_b, joints, dq), -1)


def actor_obs_dim(joints, mode='proprio'):
    """Policy observation width. ``proprio`` drops privileged z and body linear velocity."""
    if mode == 'rep_state':
        return 10 + 2 * joints
    if mode == 'proprio':
        return 6 + 3 * joints
    raise ValueError(f'Unknown actor_obs mode {mode!r}')


def actor_observation(rep, last_action, default_q, mode='proprio'):
    """Build the actor sensor frame. Critic / WM keep full ``rep``; the policy does not.

    ``proprio`` matches the official deployable layout:
    ``[g_b(3), w_b(3), q-q0(N), dq(N), last_action(N)]`` — no root height, no v_b.
    """
    if mode == 'rep_state':
        return rep
    if mode != 'proprio':
        raise ValueError(f'Unknown actor_obs mode {mode!r}')
    _, gravity_b, _, ang_b, joints, dq = split_rep(rep)
    return torch.cat((gravity_b, ang_b, joints - default_q, dq, last_action), -1)


def aux_state(state):
    return state[..., :7]


def full_state(aux, rep):
    """Rebuild the K1 state layout: world linear velocity, body angular velocity."""
    height, _, vel_b, ang_b, joints, dq = split_rep(rep)
    pos = torch.cat((aux[..., :2], height), -1)
    quat = unit(aux[..., 3:7])
    return torch.cat((pos, quat, joints, rotate(quat, vel_b), ang_b, dq), -1)


def substep_coeff(decimation):
    return (decimation + 1) / (2 * decimation)


def quat_integrate(quat, ang_vel_w, dt):
    """Left-multiply the axis-angle increment. ang_vel_w is world-frame."""
    omega = ang_vel_w * dt
    half = omega.norm(dim=-1, keepdim=True).clamp_min(1e-8) / 2
    delta = torch.cat((half.cos(), half.sin() * omega / (2 * half)), -1)
    return unit(multiply(delta, quat))


def integrate(aux, rep, prediction, dt, coeff):
    """Semi-implicit integration of [Δv_b, Δw_b, Δdq]. Pose uses the substep coefficient."""
    n = prediction.shape[-1] - 6
    dv, dw, ddq = prediction[..., :3], prediction[..., 3:6], prediction[..., 6:]
    _, _, vel_b, ang_b, joints, dq = split_rep(rep)
    next_vel_cur, next_ang_cur = vel_b + dv, ang_b + dw
    next_dq = dq + ddq
    next_q = joints + (dq + coeff * ddq) * dt
    quat = unit(aux[..., 3:7])
    vel_w = rotate(quat, next_vel_cur)
    ang_w = rotate(quat, next_ang_cur)
    pose_vel = rotate(quat, vel_b + coeff * dv)
    pose_ang = rotate(quat, ang_b + coeff * dw)
    next_pos = aux[..., :3] + pose_vel * dt
    next_quat = quat_integrate(quat, pose_ang, dt)
    next_vel_b = rotate(conjugate(next_quat), vel_w)
    next_ang_b = rotate(conjugate(next_quat), ang_w)
    next_aux = torch.cat((next_pos, next_quat), -1)
    next_rep = torch.cat((next_pos[..., 2:3], gravity(next_quat), next_vel_b, next_ang_b, next_q, next_dq), -1)
    return next_aux, next_rep


def goal_pair(joint_pos, joint_vel, root_pos, root_quat, target_pos, target_quat, mask=None):
    """Actor goal drops the relative position. Both goals are frame-major.

    ``mask`` (frames) is for windows whose indices clamp at a clip end and so
    repeat a frame; the average then counts each frame once, which keeps the
    flattened goal identical to the unmasked one built from distinct frames.
    """
    content = torch.cat((joint_pos, joint_vel), -1)
    inverse = conjugate(unit(root_quat))[:, None]
    relative_pos = rotate(inverse, target_pos - root_pos[:, None])
    relative_ori = rotation6(multiply(inverse, unit(target_quat)))
    if mask is not None:
        weight = mask.to(content.dtype)[..., None]
        count = weight.sum(-2).clamp_min(1.0)
        content = (content * weight).sum(-2) / count
        relative_pos = (relative_pos * weight).sum(-2) / count
        relative_ori = (relative_ori * weight).sum(-2) / count
    world_goal = torch.cat((content, relative_pos, relative_ori), -1)
    actor_goal = torch.cat((content, relative_ori), -1)
    return world_goal.flatten(1), actor_goal.flatten(1)


def goals_from_reference(reference, phase, root_pos, root_quat, frames=10, stride=5):
    phase = phase.long()
    last = reference.last_frame_of(phase)
    offsets = torch.arange(frames, device=phase.device) * stride
    ids = torch.minimum(phase[:, None] + offsets, last[:, None])
    anchor = reference.root
    return goal_pair(reference.q[ids], reference.dq[ids], root_pos, root_quat,
                     reference.p[ids, anchor], reference.r[ids, anchor])


def archived_goals_from_reference(reference, phase, root_pos, root_quat, frames=10, stride=5):
    """Block-major goals used by the deployed K1 DR checkpoint."""
    phase = phase.long()
    offsets = torch.arange(frames, device=phase.device) * stride
    ids = torch.minimum(phase[:, None] + offsets, reference.last_frame_of(phase)[:, None])
    inv = conjugate(unit(root_quat))[:, None]
    content = torch.cat((reference.q[ids], reference.dq[ids]), -1).flatten(1)
    relative_pos = rotate(inv, reference.p[ids, reference.root] - root_pos[:, None]).flatten(1)
    relative_ori = rotation6(multiply(inv, unit(reference.r[ids, reference.root]))).flatten(1)
    return torch.cat((content, relative_pos, relative_ori), -1), torch.cat((content, relative_ori), -1)


def reference_bodies(reference, phase):
    frame = reference.at(phase.long())
    return frame['p'], frame['r'], frame['v'], frame['w']


def termination_probability(root_pos, root_quat, ref_pos, ref_quat, pos_threshold, ori_threshold, softness):
    """Soft version of the hard height and projected-gravity termination."""
    height = (ref_pos[..., 2] - root_pos[..., 2]).abs()
    tilt = (gravity(ref_quat)[..., 2] - gravity(root_quat)[..., 2]).abs()
    normalized = torch.maximum(height / pos_threshold, tilt / ori_threshold)
    return torch.sigmoid((normalized - 1) / softness)


def loss_blocks(aux, rep):
    _, _, _, _, joints, dq = split_rep(rep)
    rotation = rotation6(aux[..., 3:7]).reshape(*aux.shape[:-1], 3, 2)
    # First two columns, scaled so a squared difference matches radians.
    matrix = torch.zeros(*rotation.shape[:-1], 3, device=aux.device, dtype=aux.dtype)
    matrix[..., 0] = rotation[..., 0]
    matrix[..., 1] = rotation[..., 1]
    matrix[..., 2] = torch.linalg.cross(rotation[..., 0], rotation[..., 1])
    return {
        'root_pos': aux[..., :3],
        'root_ori': matrix.flatten(-2) * math.sqrt(0.5),
        'joint_pos': joints,
        'joint_vel': dq,
    }


def normalize_context(context):
    """Map the K1 context onto O(1): friction μ∈[0.30,0.80], encoder bias, COM."""
    n = context.shape[-1] - 4
    offset = context.new_zeros(context.shape[-1])
    offset[..., 0] = 0.55
    scale = context.new_ones(context.shape[-1])
    scale[..., 0] = 0.25
    scale[..., 1:1 + n] = 0.01
    scale[..., -3:] = 0.05
    return (context - offset) / scale
