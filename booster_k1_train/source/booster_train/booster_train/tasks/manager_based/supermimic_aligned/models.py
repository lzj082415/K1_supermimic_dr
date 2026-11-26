"""LayerNorm-GELU world model and actor, with running normalization.

The Gaussian actor adds a clamped log-std head on the same hidden state.
Its forward() returns the mean. Training calls sample().
"""
import math
import torch
from torch import nn


class RunningNorm(nn.Module):
    def __init__(self, dim, eps=1e-2):
        super().__init__()
        self.eps = eps
        self.register_buffer('mean', torch.zeros(dim))
        self.register_buffer('var', torch.ones(dim))
        self.register_buffer('count', torch.zeros((), dtype=torch.long))

    def forward(self, x):
        return (x - self.mean) / (self.var.sqrt() + self.eps)

    @torch.no_grad()
    def update(self, x):
        if not self.training:
            return
        flat = x.detach().reshape(-1, self.mean.numel())
        count = flat.shape[0]
        if count == 0:
            return
        mean = flat.mean(0)
        var = flat.var(0, unbiased=False)
        self.count += count
        rate = count / self.count.float()
        delta = mean - self.mean
        self.mean.add_(rate * delta)
        self.var.add_(rate * (var - self.var + delta * (mean - self.mean)))


def mlp(input_dim, hidden, output_dim):
    layers, width = [], input_dim
    for size in hidden:
        layers += [nn.Linear(width, size), nn.LayerNorm(size), nn.GELU()]
        width = size
    layers.append(nn.Linear(width, output_dim))
    return nn.Sequential(*layers)


def trunk(input_dim, hidden):
    layers, width = [], input_dim
    for size in hidden:
        layers += [nn.Linear(width, size), nn.LayerNorm(size), nn.GELU()]
        width = size
    return nn.Sequential(*layers), width


class Dynamics(nn.Module):
    def __init__(self, joints, context_dim, hidden, scale, offset):
        super().__init__()
        self.rep_dim = 10 + 2 * joints
        self.prediction_dim = 6 + joints
        self.state_norm = RunningNorm(self.rep_dim)
        self.action_norm = RunningNorm(joints)
        self.net = mlp(self.rep_dim + joints + context_dim, hidden, self.prediction_dim)
        self.register_buffer('action_scale', scale.detach().float().reshape(-1))
        self.register_buffer('action_offset', offset.detach().float().reshape(-1))

    def proc(self, action):
        return action * self.action_scale + self.action_offset

    def forward(self, rep, action, context):
        features = torch.cat((self.state_norm(rep), self.action_norm(self.proc(action)), context), -1)
        return self.net(features)


class Actor(nn.Module):
    def __init__(self, joints, goal_dim, latent_dim, hidden, stochastic=False,
                 log_std_min=-5., log_std_max=-1., log_std_init=-2.302585092994046,
                 obs_dim=None):
        super().__init__()
        self.stochastic = stochastic
        self.log_std_min, self.log_std_max = log_std_min, log_std_max
        # Default is deployable proprio (no z / body linear velocity).
        self.obs_dim = 6 + 3 * joints if obs_dim is None else obs_dim
        self.obs_norm = RunningNorm(self.obs_dim)
        self.goal_norm = RunningNorm(goal_dim)
        self.encoder = mlp(goal_dim, hidden, latent_dim)
        self.decoder, width = trunk(latent_dim + self.obs_dim, hidden)
        self.mean_head = nn.Linear(width, joints)
        if stochastic:
            self.log_std_head = nn.Linear(width, joints)
            nn.init.zeros_(self.log_std_head.weight)
            nn.init.constant_(self.log_std_head.bias, log_std_init)

    def hidden(self, history, goal):
        latent = torch.tanh(self.encoder(self.goal_norm(goal)))
        obs = self.obs_norm(history[:, -1])
        return self.decoder(torch.cat((latent, obs), -1))

    def distribution(self, history, goal):
        features = self.hidden(history, goal)
        mean = self.mean_head(features)
        if not self.stochastic:
            return mean, None
        return mean, self.log_std_head(features).clamp(self.log_std_min, self.log_std_max)

    def forward(self, history, goal):
        return self.distribution(history, goal)[0]

    def sample(self, history, goal):
        mean, log_std = self.distribution(history, goal)
        if log_std is None:
            return mean, mean.new_zeros(mean.shape[:-1])
        action = mean + log_std.exp() * torch.randn_like(mean)
        entropy = (0.5 * math.log(2 * math.pi * math.e) + log_std).sum(-1)
        return action, entropy


class Critic(nn.Module):
    def __init__(self, input_dim, hidden):
        super().__init__()
        self.norm = RunningNorm(input_dim)
        self.net = mlp(input_dim, hidden, 1)

    def forward(self, features):
        return self.net(self.norm(features)).squeeze(-1)
