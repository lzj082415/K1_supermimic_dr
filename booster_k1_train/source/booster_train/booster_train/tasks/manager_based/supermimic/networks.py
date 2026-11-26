"""Local K1 MLP policy, canonical world model, and drift-aware Critic."""
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint
from .state_spec import StateSpec


def mlp(input_dim, hidden, output_dim):
    layers = []
    for width in hidden:
        layers.extend((nn.Linear(input_dim, width), nn.SiLU()))
        input_dim = width
    layers.append(nn.Linear(input_dim, output_dim))
    return nn.Sequential(*layers)


class WorldModel(nn.Module):
    def __init__(self, task, cfg):
        super().__init__()
        self.spec = StateSpec(task.n, cfg)
        self.use_checkpoint = cfg.activation_checkpointing
        self.dynamics = mlp(self.spec.feature_dim+task.n+task.context_dim, cfg.model_hidden, self.spec.delta_dim)
        self.termination = mlp(4, cfg.termination_hidden, 1)
        self.register_buffer('termination_scale', torch.tensor([1/.25, 1/.8]))
        nn.init.zeros_(self.dynamics[-1].weight)
        nn.init.zeros_(self.dynamics[-1].bias)

    def forward(self, state, action, context):
        inputs = torch.cat((self.spec.canonical(state), action, self.spec.normalize_context(context)), -1)
        delta = checkpoint(self.dynamics, inputs, use_reentrant=False) if self.use_checkpoint and torch.is_grad_enabled() else self.dynamics(inputs)
        return self.spec.integrate(state, delta)

    def termination_logits(self, features):
        x = features*self.termination_scale
        return self.termination(torch.cat((x, x.abs()), -1)).squeeze(-1)


class MotionPolicy(nn.Module):
    def __init__(self, task, cfg):
        super().__init__()
        self.encoder = mlp(task.goal_dim, cfg.policy_hidden, cfg.latent_dim)
        self.decoder = mlp(cfg.latent_dim+cfg.history*task.observation_dim, cfg.policy_hidden, task.n)
        self.use_checkpoint = cfg.activation_checkpointing
        self.sizes = (task.n, task.n, 3, 3, task.n)
        self.register_buffer('obs_scale', torch.cat([torch.full((cfg.history*size,), 1/scale)
                                                    for size, scale in zip(self.sizes, cfg.observation_scales)]))
        self.register_buffer('goal_scale', task.goal_scale.clone())
        nn.init.orthogonal_(self.decoder[-1].weight, gain=cfg.decoder_last_gain)
        nn.init.zeros_(self.decoder[-1].bias)

    def flatten_history(self, history):
        return torch.cat([chunk.flatten(-2) for chunk in history.split(self.sizes, dim=-1)], -1)

    def forward(self, history, goal):
        def evaluate(history, goal):
            z = torch.tanh(self.encoder(goal*self.goal_scale))
            obs = self.flatten_history(history)*self.obs_scale
            return self.decoder(torch.cat((z, obs), -1))
        return checkpoint(evaluate, history, goal, use_reentrant=False) if self.use_checkpoint and torch.is_grad_enabled() else evaluate(history, goal)


class Critic(nn.Module):
    def __init__(self, task, cfg):
        super().__init__()
        self.spec = StateSpec(task.n, cfg)
        self.register_buffer('goal_scale', task.goal_scale.clone())
        self.net = mlp(self.spec.feature_dim+task.goal_dim+task.context_dim+4, cfg.critic_hidden, 1)

    def forward(self, state, goal, context, root_error):
        x = torch.cat((self.spec.canonical(state), goal*self.goal_scale, self.spec.normalize_context(context), root_error), -1)
        return self.net(x).squeeze(-1)
