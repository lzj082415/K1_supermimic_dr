"""Local K1 MLP policy, canonical world model, and drift-aware Critic."""
import math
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
        self.stochastic_policy = cfg.stochastic_policy
        self.log_std_min, self.log_std_max = cfg.log_std_min, cfg.log_std_max
        if self.stochastic_policy:
            self.log_std_head = nn.Linear(cfg.policy_hidden[-1], task.n)
            nn.init.zeros_(self.log_std_head.weight)
            nn.init.constant_(self.log_std_head.bias, cfg.log_std_init)
        self.use_checkpoint = cfg.activation_checkpointing
        self.sizes = (task.n, task.n, 3, 3, task.n)
        self.register_buffer('obs_scale', torch.cat([torch.full((cfg.history*size,), 1/scale)
                                                    for size, scale in zip(self.sizes, cfg.observation_scales)]))
        self.register_buffer('goal_scale', task.goal_scale.clone())
        nn.init.orthogonal_(self.decoder[-1].weight, gain=cfg.decoder_last_gain)
        nn.init.zeros_(self.decoder[-1].bias)

    def flatten_history(self, history):
        return torch.cat([chunk.flatten(-2) for chunk in history.split(self.sizes, dim=-1)], -1)

    def distribution_parameters(self, history, goal):
        def evaluate(history, goal):
            z = torch.tanh(self.encoder(goal*self.goal_scale))
            obs = self.flatten_history(history)*self.obs_scale
            hidden = self.decoder[:-1](torch.cat((z, obs), -1))
            mean = self.decoder[-1](hidden)
            if not self.stochastic_policy:
                return mean, torch.zeros_like(mean)
            return mean, self.log_std_head(hidden).clamp(self.log_std_min, self.log_std_max)
        return checkpoint(evaluate, history, goal, use_reentrant=False) if self.use_checkpoint and torch.is_grad_enabled() else evaluate(history, goal)

    def forward(self, history, goal):
        """Deterministic mean action for evaluation; training must call sample()."""
        return self.distribution_parameters(history, goal)[0]

    def sample(self, history, goal, epsilon=None):
        """Reparameterized diagonal Gaussian in raw joint-target action coordinates.

        No tanh or clipping: matches the local unbounded joint-position action adapter.
        Density is summed over action dimensions, not averaged. Log-std is bounded.
        Optional epsilon makes pathwise gradient and microbatch checks reproducible.
        """
        mean, log_std = self.distribution_parameters(history, goal)
        if not self.stochastic_policy:
            return mean, mean.new_zeros(mean.shape[:-1]), torch.zeros_like(mean)
        sigma = log_std.exp()
        epsilon = torch.randn_like(mean) if epsilon is None else epsilon
        action = mean+sigma*epsilon
        # Use the sampled action without detach: retain the pathwise derivative.
        log_prob = (-.5*((action-mean)/sigma).square()-log_std-.5*math.log(2*math.pi)).sum(-1)
        return action, log_prob, sigma


class Critic(nn.Module):
    def __init__(self, task, cfg):
        super().__init__()
        self.spec = StateSpec(task.n, cfg)
        self.register_buffer('goal_scale', task.goal_scale.clone())
        self.net = mlp(self.spec.feature_dim+task.goal_dim+task.context_dim+4, cfg.critic_hidden, 1)

    def forward(self, state, goal, context, root_error):
        x = torch.cat((self.spec.canonical(state), goal*self.goal_scale, self.spec.normalize_context(context), root_error), -1)
        return self.net(x).squeeze(-1)
