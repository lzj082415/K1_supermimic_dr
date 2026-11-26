"""Gaussian actor over a sensor history. Dynamics and critic stay the official ones."""
import math
import torch
from torch import nn
from booster_train.tasks.manager_based.supermimic_aligned.models import Critic, Dynamics, RunningNorm, mlp, trunk
from .sensors import sensor_dim


class SensorActor(nn.Module):
    def __init__(self, joints, goal_dim, latent_dim, hidden, history_length,
                 log_std_min=-5., log_std_max=-1., log_std_init=-2.302585092994046):
        super().__init__()
        self.history_length = history_length
        self.sensor_dim = sensor_dim(joints)
        self.log_std_min, self.log_std_max = log_std_min, log_std_max
        self.obs_norm = RunningNorm(self.sensor_dim)
        self.goal_norm = RunningNorm(goal_dim)
        self.encoder = mlp(goal_dim, hidden, latent_dim)
        self.decoder, width = trunk(latent_dim + history_length * self.sensor_dim, hidden)
        self.mean_head = nn.Linear(width, joints)
        self.log_std_head = nn.Linear(width, joints)
        nn.init.zeros_(self.log_std_head.weight)
        nn.init.constant_(self.log_std_head.bias, log_std_init)

    def hidden(self, history, goal):
        latent = torch.tanh(self.encoder(self.goal_norm(goal)))
        observed = self.obs_norm(history).flatten(1)
        return self.decoder(torch.cat((latent, observed), -1))

    def distribution(self, history, goal):
        features = self.hidden(history, goal)
        mean = self.mean_head(features)
        log_std = self.log_std_head(features).clamp(self.log_std_min, self.log_std_max)
        return mean, log_std

    def forward(self, history, goal):
        return self.distribution(history, goal)[0]

    def sample(self, history, goal):
        mean, log_std = self.distribution(history, goal)
        action = mean + log_std.exp() * torch.randn_like(mean)
        entropy = (0.5 * math.log(2 * math.pi * math.e) + log_std).sum(-1)
        return action, entropy


__all__ = ['Critic', 'Dynamics', 'RunningNorm', 'SensorActor', 'mlp', 'trunk']
