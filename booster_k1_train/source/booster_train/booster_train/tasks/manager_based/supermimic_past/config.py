"""Official schedule. Past frames at 0.1 s over 0.9 s feed a 32-d world-model encoder."""
from dataclasses import dataclass
from booster_train.tasks.manager_based.supermimic_aligned.config import AlignedCfg


@dataclass
class PastCfg(AlignedCfg):
    # 0.9 s of history sampled every 0.1 s -> 10 frames at 50 Hz control (stride 5).
    past_length: int = 10
    past_interval: float = 0.1

    def validate(self):
        super().validate()
        if self.past_length < 1:
            raise ValueError('past_length must be positive')
        if self.past_interval <= 0:
            raise ValueError('past_interval must be positive')
        stride = self.past_interval / self.dt
        if abs(stride - round(stride)) > 1e-9:
            raise ValueError('past_interval must be an integer multiple of dt')
        if self.latent_dim != 32:
            raise ValueError('The past encoder emits 32 dimensions')

    @property
    def past_stride_steps(self):
        return int(round(self.past_interval / self.dt))

    @property
    def past_dense_length(self):
        return self.past_length * self.past_stride_steps


@dataclass
class PastGaussCfg(PastCfg):
    stochastic_policy: bool = True
    action_noise_std: float = 0.0
    entropy_alpha: float = 0.0
    # Initial diagonal Gaussian std = 0.1.
    log_std_init: float = -2.302585092994046
