"""Differentiable rotations. Quaternions inside SuperMimic are wxyz.

Isaac Lab 3 PhysX tensors use xyzw, so convert at the simulator boundary.
"""
import torch
from torch.nn import functional as F


def xyzw_to_wxyz(q):
    return q[..., [3, 0, 1, 2]]


def wxyz_to_xyzw(q):
    return q[..., [1, 2, 3, 0]]


def unit(q):
    identity = torch.zeros_like(q)
    identity[..., 0] = 1
    return F.normalize(torch.where(q.norm(dim=-1, keepdim=True) > 1e-8, q, identity), dim=-1)


def conjugate(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def multiply(a, b):
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return torch.cat((aw*bw-(av*bv).sum(-1, keepdim=True),
                      aw*bv+bw*av+torch.linalg.cross(av, bv)), -1)


def rotate(q, v):
    q = unit(q)
    qv, v = torch.broadcast_tensors(q[..., 1:], v)
    uv = torch.linalg.cross(qv, v)
    return v + 2*(q[..., :1]*uv+torch.linalg.cross(qv, uv))


def angle(a, b):
    d = unit(multiply(conjugate(unit(a)), unit(b)))
    # atan2 avoids the infinite derivative of acos at equal rotations.
    return 2*torch.atan2(d[..., 1:].norm(dim=-1), d[..., 0].abs().clamp_min(1e-8))


def heading(q):
    w, x, y, z = unit(q).unbind(-1)
    yaw = torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))
    zero = torch.zeros_like(yaw)
    return torch.stack(((yaw/2).cos(), zero, zero, (yaw/2).sin()), -1)


def rotation6(q):
    x = torch.zeros((*q.shape[:-1], 3), device=q.device, dtype=q.dtype)
    x[..., 0] = 1
    y = torch.zeros_like(x)
    y[..., 1] = 1
    # First two matrix columns, row-major flatten: [R00,R01,R10,R11,R20,R21].
    return torch.stack((rotate(q, x), rotate(q, y)), -1).flatten(-2)


def gravity(q):
    v = torch.zeros((*q.shape[:-1], 3), device=q.device, dtype=q.dtype)
    v[..., 2] = -1
    return rotate(conjugate(unit(q)), v)


def quat_exp(v):
    a2 = v.square().sum(-1, keepdim=True)
    a = a2.clamp_min(1e-30).sqrt()
    small = a < 1e-4
    k = torch.where(small, .5-a2/48, (.5*a).sin()/a)
    w = torch.where(small, 1-a2/8, (.5*a).cos())
    return torch.cat((w, v*k), -1)


def quat_log(q):
    q = unit(q)
    q = torch.where(q[..., :1] < 0, -q, q)
    xyz, w = q[..., 1:], q[..., :1]
    size = xyz.norm(dim=-1, keepdim=True)
    theta = 2*torch.atan2(size, w)
    small = size < 1e-6
    k = torch.where(small, 2+theta.square()/12, theta/torch.where(small, torch.ones_like(size), size))
    return xyz*k


def yaw(q):
    w, x, y, z = unit(q).unbind(-1)
    return torch.atan2(2*(w*z+x*y), 1-2*(y*y+z*z))


def wrap_pi(x):
    return torch.remainder(x+torch.pi, 2*torch.pi)-torch.pi
