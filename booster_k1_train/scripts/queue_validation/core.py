"""Tensor-only pieces of the frozen-actor delay experiment (no Isaac imports)."""

import torch
from torch import nn

SCHEMA = 1
LOSS_BLOCKS = ('root_pos', 'root_ori', 'joint_pos', 'joint_vel')


def schedule(target, history, count, lag, substeps):
    """Return [..., substep, joint] PD targets. History is newest first.

    Phase k reads command index floor((k - lag) / substeps), relative to
    the current control tick. On reset Isaac returns the oldest available
    sample. count is the valid history length, not an absolute clock.
    """
    available = torch.cat((target.unsqueeze(-2), history), dim=-2)
    k = torch.arange(substeps, device=target.device)
    age = -torch.div(k - lag[..., None], substeps, rounding_mode='floor')
    age = torch.minimum(age, count[..., None])
    return available.gather(-2, age[..., None].expand(*age.shape, target.shape[-1]))


def enqueue(target, history, count, reset=None):
    history = torch.cat((target.unsqueeze(-2), history[..., :-1, :]), dim=-2)
    count = (count + 1).clamp_max(history.shape[-2])
    if reset is not None:
        history = history.masked_fill(reset[..., None, None], 0)
        count = count.masked_fill(reset, 0)
    return history, count


def historical_goal(q, dq, orientation6):
    # Archive-compatible: all q/dq frames, followed by all orientation frames.
    return torch.cat((torch.cat((q, dq), -1).flatten(1), orientation6.flatten(1)), -1)


def _conj(q):
    return torch.cat((q[..., :1], -q[..., 1:]), -1)


def _mul(a, b):
    aw, av, bw, bv = a[..., :1], a[..., 1:], b[..., :1], b[..., 1:]
    return torch.cat((aw * bw - (av * bv).sum(-1, keepdim=True),
                      aw * bv + bw * av + torch.linalg.cross(av, bv)), -1)


def _rotate(q, v):
    uv = torch.linalg.cross(q[..., 1:], v)
    return v + 2 * (q[..., :1] * uv + torch.linalg.cross(q[..., 1:], uv))


def _gravity(q):
    down = torch.zeros_like(q[..., 1:])
    down[..., 2] = -1
    return _rotate(_conj(q), down)


def represent(state):
    """Same layout as supermimic_aligned, kept Isaac-free for offline fitting."""
    n = (state.shape[-1] - 13) // 2
    p, r, joints, v, w, dq = state.split([3, 4, n, 3, 3, n], -1)
    r = torch.nn.functional.normalize(r, dim=-1)
    return torch.cat((p[..., 2:3], _gravity(r), _rotate(_conj(r), v), w, joints, dq), -1)


def integrate(aux, rep, change, dt, substeps):
    """Aligned semi-implicit integrator: predict [Δv_b, Δw_b, Δdq]."""
    n = change.shape[-1] - 6
    v, w, q, dq = rep[..., 4:].split([3, 3, n, n], -1)
    dv, dw, ddq = change.split([3, 3, n], -1)
    p, r = aux.split([3, 4], -1)
    r = torch.nn.functional.normalize(r, dim=-1)
    c = (substeps + 1) / (2 * substeps)
    next_p = p + _rotate(r, v + c * dv) * dt
    omega = _rotate(r, w + c * dw) * dt
    half = omega.norm(dim=-1, keepdim=True).clamp_min(1e-8) * 0.5
    delta = torch.cat((half.cos(), half.sin() * omega / (2 * half)), -1)
    next_r = torch.nn.functional.normalize(_mul(delta, r), dim=-1)
    inv = _conj(next_r)
    next_v = _rotate(inv, _rotate(r, v + dv))
    next_w = _rotate(inv, _rotate(r, w + dw))
    return (torch.cat((next_p, next_r), -1),
            torch.cat((next_p[..., 2:3], _gravity(next_r), next_v, next_w,
                       q + (dq + c * ddq) * dt, dq + ddq), -1))


def errors(aux, rep, truth, truth_rep):
    """Component errors, including the same chordal orientation loss as aligned."""
    n = (rep.shape[-1] - 10) // 2
    r = torch.nn.functional.normalize(aux[..., 3:7], dim=-1)
    ref = torch.nn.functional.normalize(truth[..., 3:7], dim=-1)
    xyz = torch.eye(3, device=r.device, dtype=r.dtype).expand(*r.shape[:-1], 3, 3)
    rotation_error = (_rotate(r[..., None, :], xyz) - _rotate(ref[..., None, :], xyz))
    return (aux[..., :3] - truth[..., :3], rotation_error.flatten(-2) * (0.5 ** 0.5),
            rep[..., 10:10+n] - truth_rep[..., 10:10+n], rep[..., -n:] - truth_rep[..., -n:])


class WorldModel(nn.Module):
    def __init__(self, joints, context_dim, hidden, substeps, dt, queue,
                 state_mean, state_std, target_mean, target_std):
        super().__init__()
        self.joints, self.substeps, self.dt, self.queue = joints, substeps, dt, queue
        self.rep_dim = 10 + 2 * joints
        for name, value in (('state_mean', state_mean), ('state_std', state_std),
                            ('target_mean', target_mean), ('target_std', target_std)):
            self.register_buffer(name, value.clone())
        self.common_width = self.rep_dim + joints + context_dim
        width = self.common_width + (substeps - 1) * joints if queue else self.common_width
        layers = []
        for size in hidden:
            layers.extend((nn.Linear(width, size), nn.LayerNorm(size), nn.GELU()))
            width = size
        layers.append(nn.Linear(width, 6 + joints))
        self.net = nn.Sequential(*layers)

    def advance(self, aux, rep, target, bias, context, lag, history, count):
        # Add back the constant encoder offset to match the archival vanilla
        # Dynamics.proc(raw). There is no action clipping in this experiment.
        norm = lambda x, mean, std: (x - mean) / (std + 1e-2)
        state = norm(rep, self.state_mean, self.state_std)
        if self.queue:
            active = schedule(target, history, count, lag, self.substeps)
            act = norm(active + bias.unsqueeze(-2), self.target_mean, self.target_std)
            features = torch.cat((state, act[..., 0, :], context, act[..., 1:, :].flatten(-2)), -1)
        else:
            act = norm(target + bias, self.target_mean, self.target_std)
            features = torch.cat((state, act, context), -1)
        return integrate(aux, rep, self.net(features), self.dt, self.substeps)

    def rollout(self, state, targets, raw_context, context, lag, history, count):
        aux, rep = state[..., :7], represent(state)
        bias = raw_context[..., 1:1+self.joints]
        poses, reps = [], []
        for target in targets.unbind(dim=1):
            aux, rep = self.advance(aux, rep, target, bias, context, lag, history, count)
            poses.append(aux)
            reps.append(rep)
            history, count = enqueue(target, history, count)
        return torch.stack(poses, 1), torch.stack(reps, 1)


def valid_starts(boundary, pushed, horizon):
    """A window may end at a termination/push; it must not cross one."""
    size = boundary.shape[0] - horizon + 1
    if horizon < 1 or size < 1:
        raise ValueError('Horizon must fit the collected trajectory')
    index = torch.ones_like(boundary[:size])
    interrupted = boundary | pushed
    for k in range(horizon - 1):
        index &= ~interrupted[k:k+size]
    return index.nonzero()
