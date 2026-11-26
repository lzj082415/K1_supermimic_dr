"""World model = past encoder + official dynamics trunk.

The actor and critic stay on supermimic_aligned. The encoder compresses the
0.1 s-strided past gencoord window to 32-d tanh features; the dynamics net
reads (rep, past_latent, action, context).
"""
import torch
from torch import nn
from booster_train.tasks.manager_based.supermimic_aligned.models import RunningNorm, mlp


class PastEncoder(nn.Module):
    def __init__(self, joints, past_length, latent_dim, hidden):
        super().__init__()
        self.rep_dim = 10 + 2 * joints
        self.past_length = past_length
        self.obs_norm = RunningNorm(self.rep_dim)
        self.net = mlp(past_length * self.rep_dim, hidden, latent_dim)

    def forward(self, past):
        """past is [batch, past_length, gencoord]. Output is in (-1, 1)."""
        flat = self.obs_norm(past).flatten(1)
        return torch.tanh(self.net(flat))


class PastDynamics(nn.Module):
    def __init__(self, joints, context_dim, latent_dim, past_length, hidden, scale, offset):
        super().__init__()
        self.rep_dim = 10 + 2 * joints
        self.prediction_dim = 6 + joints
        self.latent_dim = latent_dim
        self.past_encoder = PastEncoder(joints, past_length, latent_dim, hidden)
        self.state_norm = RunningNorm(self.rep_dim)
        self.action_norm = RunningNorm(joints)
        self.net = mlp(self.rep_dim + latent_dim + joints + context_dim, hidden, self.prediction_dim)
        self.register_buffer('action_scale', scale.detach().float().reshape(-1))
        self.register_buffer('action_offset', offset.detach().float().reshape(-1))

    def proc(self, action):
        return action * self.action_scale + self.action_offset

    def encode_past(self, past):
        return self.past_encoder(past)

    def forward(self, rep, action, context, past_latent):
        features = torch.cat(
            (self.state_norm(rep), past_latent, self.action_norm(self.proc(action)), context), -1)
        return self.net(features)


__all__ = ['PastDynamics', 'PastEncoder', 'RunningNorm']
