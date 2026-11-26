"""Deploy-oriented actor: 1-layer self-attention over future reference frames.

Actor goals from the aligned stack are frame-major but laid out as
``[content(all frames), relative_ori(all frames)]``. This module reshapes to
per-frame tokens ``[q, dq, rel_ori6]``, runs one Pre-LN MHA block, mean-pools,
then maps to a tanh latent for the action decoder.
"""
import math
import torch
from torch import nn
from booster_train.tasks.manager_based.supermimic_aligned.models import RunningNorm, trunk


def reshape_actor_goal(goal, frames, joints):
    """Flat actor goal → (..., frames, 2*joints+6) tokens."""
    *batch, flat = goal.shape
    content_w = frames * 2 * joints
    ori_w = frames * 6
    if flat != content_w + ori_w:
        raise ValueError(f'goal width {flat} != frames*({2 * joints}+6)')
    content = goal[..., :content_w].reshape(*batch, frames, 2 * joints)
    ori = goal[..., content_w:].reshape(*batch, frames, 6)
    return torch.cat((content, ori), -1)


class GoalFrameAttention(nn.Module):
    """Single Pre-LN self-attention block + mean pool → latent."""

    def __init__(self, frame_dim, frames, d_model, n_heads, ff_mult, latent_dim):
        super().__init__()
        self.frames = frames
        self.frame_dim = frame_dim
        self.proj = nn.Linear(frame_dim, d_model)
        self.pos = nn.Parameter(torch.zeros(1, frames, d_model))
        nn.init.normal_(self.pos, std=0.02)
        self.norm1 = nn.LayerNorm(d_model)
        self.attn = nn.MultiheadAttention(d_model, n_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(d_model)
        hidden = d_model * ff_mult
        self.ff = nn.Sequential(
            nn.Linear(d_model, hidden),
            nn.GELU(),
            nn.Linear(hidden, d_model),
        )
        self.out_norm = nn.LayerNorm(d_model)
        self.out = nn.Linear(d_model, latent_dim)

    def forward(self, tokens):
        # tokens: (B, T, frame_dim)
        x = self.proj(tokens) + self.pos
        h = self.norm1(x)
        attn_out, _ = self.attn(h, h, h, need_weights=False)
        x = x + attn_out
        x = x + self.ff(self.norm2(x))
        pooled = self.out_norm(x).mean(1)
        return torch.tanh(self.out(pooled))


class GoalAttnActor(nn.Module):
    def __init__(self, joints, goal_frames, goal_d_model, goal_n_heads, goal_ff_mult,
                 latent_dim, hidden, stochastic=False,
                 log_std_min=-5., log_std_max=-1., log_std_init=-2.302585092994046,
                 obs_dim=None):
        super().__init__()
        self.stochastic = stochastic
        self.log_std_min, self.log_std_max = log_std_min, log_std_max
        self.joints = joints
        self.goal_frames = goal_frames
        frame_dim = 2 * joints + 6
        goal_dim = goal_frames * frame_dim
        self.obs_dim = 6 + 3 * joints if obs_dim is None else obs_dim
        self.obs_norm = RunningNorm(self.obs_dim)
        self.goal_norm = RunningNorm(goal_dim)
        self.encoder = GoalFrameAttention(
            frame_dim, goal_frames, goal_d_model, goal_n_heads, goal_ff_mult, latent_dim)
        self.decoder, width = trunk(latent_dim + self.obs_dim, hidden)
        self.mean_head = nn.Linear(width, joints)
        if stochastic:
            self.log_std_head = nn.Linear(width, joints)
            nn.init.zeros_(self.log_std_head.weight)
            nn.init.constant_(self.log_std_head.bias, log_std_init)

    def encode_goal(self, goal):
        flat = self.goal_norm(goal)
        tokens = reshape_actor_goal(flat, self.goal_frames, self.joints)
        return self.encoder(tokens)

    def hidden(self, history, goal):
        latent = self.encode_goal(goal)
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
