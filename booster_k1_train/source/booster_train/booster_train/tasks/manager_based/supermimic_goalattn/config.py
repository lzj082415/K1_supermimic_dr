"""Goal-attention actor on top of the aligned SuperMimic schedule.

The goal encoder is a 1-layer frame self-attention with a small token width.
The action decoder is also narrowed relative to the 2048 MLP actor for deploy.
"""
from dataclasses import dataclass
from booster_train.tasks.manager_based.supermimic_aligned.config import AlignedCfg


@dataclass
class GoalAttnCfg(AlignedCfg):
    # Per-frame token width / attention. Kept small for deploy latency & size.
    goal_d_model: int = 64
    goal_n_heads: int = 4
    goal_ff_mult: int = 2
    # Match aligned decoder width; only the goal path uses small attention.
    actor_hidden: tuple = (2048, 1024, 512, 256)
    latent_dim: int = 32

    def validate(self):
        super().validate()
        if self.goal_d_model < 8 or self.goal_d_model % self.goal_n_heads != 0:
            raise ValueError('goal_d_model must be divisible by goal_n_heads')
        if self.goal_n_heads < 1 or self.goal_ff_mult < 1:
            raise ValueError('Invalid goal attention width')

    def smoke(self):
        super().smoke()
        self.goal_d_model = 16
        self.goal_n_heads = 2
        self.goal_ff_mult = 2
        return self


@dataclass
class GoalAttnGaussCfg(GoalAttnCfg):
    stochastic_policy: bool = True
    action_noise_std: float = 0.0
    entropy_alpha: float = 0.0
    # Initial diagonal Gaussian std = 0.2
    log_std_init: float = -1.6094379124341003
