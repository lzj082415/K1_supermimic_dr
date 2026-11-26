"""Ten-frame sensor history and a reference-only strided goal.

Joint position, joint velocity, trunk angular velocity and projected gravity
are the quantities a real IMU and the joint encoders provide. Linear velocity
and root height are not in this vector: on the robot those channels would be
a constant zero and the reference height, which noise on the simulator values
would not reproduce. The last command is included so the policy can see a
target that has been sent but not yet applied.
"""
import torch
from booster_train.tasks.manager_based.supermimic_legacy.math_utils import conjugate, gravity, heading, multiply, rotation6


def sensor_dim(joints):
    return 3 * joints + 6


def noise_half_widths(joints, device=None, dtype=None):
    """Uniform half-widths. The last command is not noised."""
    parts = (
        torch.full((joints,), 0.01, device=device, dtype=dtype),
        torch.full((joints,), 0.5, device=device, dtype=dtype),
        torch.full((3,), 0.2, device=device, dtype=dtype),
        torch.full((3,), 0.05, device=device, dtype=dtype),
        torch.zeros(joints, device=device, dtype=dtype),
    )
    return torch.cat(parts)


def split_joints(state, joints):
    return state[..., 7:7 + joints], state[..., 10 + joints:13 + joints], state[..., 13 + joints:]


def encoder_bias(context, joints):
    """Undo the official context scale of 0.01 on the encoder-bias block."""
    return context[..., 1:1 + joints] * 0.01


def sensor_observation(state, action, bias, default_q):
    """One frame: relative joint position, joint velocity, body rate, gravity, last command."""
    joints = default_q.shape[-1]
    position, angular, velocity = split_joints(state, joints)
    return torch.cat((position + bias - default_q, velocity, angular, gravity(state[..., 3:7]), action), -1)


def add_sensor_noise(observation, half):
    return observation + (torch.rand_like(observation) * 2 - 1) * half


def reference_actor_goal(reference, phase, frames=10, stride=5):
    """Joint targets plus reference heading orientation. The robot pose is not used.

    Frames are ``t, t+stride, ...``. Orientation is the reference trunk at each
    of those frames, expressed in the heading of the reference trunk at ``t``.
    """
    phase = phase.long()
    last = reference.last_frame_of(phase)
    offsets = torch.arange(frames, device=phase.device) * stride
    ids = torch.minimum(phase[:, None] + offsets, last[:, None])
    anchor = reference.root
    content = torch.cat((reference.q[ids], reference.dq[ids]), -1).flatten(1)
    inverse = conjugate(heading(reference.r[phase, anchor]))[:, None]
    orientation = rotation6(multiply(inverse, reference.r[ids, anchor])).flatten(1)
    return torch.cat((content, orientation), -1)
