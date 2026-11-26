"""Deployable proprio noise (IMU gravity / gyro + joint q / dq)."""
import torch


def proprio_noise_half(joints, device=None, dtype=None):
    """Half-widths for ``[g_b(3), w_b(3), q(N), dq(N), last_a(N)]``."""
    return torch.cat((
        torch.full((3,), 0.05, device=device, dtype=dtype),
        torch.full((3,), 0.2, device=device, dtype=dtype),
        torch.full((joints,), 0.01, device=device, dtype=dtype),
        torch.full((joints,), 0.5, device=device, dtype=dtype),
        torch.zeros(joints, device=device, dtype=dtype),
    ))


def apply_encoder_bias(obs, context, joints):
    """Add privileged encoder bias into the joint-position block of proprio."""
    out = obs.clone()
    out[..., 6:6 + joints] = out[..., 6:6 + joints] + context[..., 1:1 + joints]
    return out


def add_proprio_noise(obs, half):
    return obs + (torch.rand_like(obs) * 2 - 1) * half
