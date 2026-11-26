"""Gaussian sensor-history policy on the official world-model schedule."""
from dataclasses import dataclass
from booster_train.tasks.manager_based.supermimic_aligned.config import AlignedGaussCfg


@dataclass
class RobustCfg(AlignedGaussCfg):
    history_length: int = 10
    observation_noise: bool = True
    push_interval_s: tuple = (2.0, 4.0)
    push_speed_range: tuple = (0.2, 0.3)
    actuator_delay_steps: tuple = (2, 8)
    stochastic_policy: bool = True
    action_noise_std: float = 0.0
    entropy_alpha: float = 0.0

    def validate(self):
        if self.history_length != 10:
            raise ValueError('The actor reads exactly 10 sensor frames')
        if self.goal_frames != 10 or self.goal_stride != 5:
            raise ValueError('The goal is 10 frames at stride 5')
        if not self.stochastic_policy or self.action_noise_std != 0:
            raise ValueError('Actions are Gaussian samples, with no second execution noise')
        if self.entropy_alpha < 0:
            raise ValueError('entropy_alpha must be nonnegative')
        if not self.log_std_min < self.log_std_init < self.log_std_max:
            raise ValueError('log_std_init must lie inside its bounds')
        if not 0 < self.gamma < 1 or not 0 <= self.gae_lambda <= 1:
            raise ValueError('Invalid discount')
        if self.replay_steps <= self.model_window:
            raise ValueError('Replay is shorter than a world-model window')
        if self.termination_softness <= 0:
            raise ValueError('termination_softness must be positive')
        if self.push_interval_s[0] <= 0 or self.push_interval_s[0] > self.push_interval_s[1]:
            raise ValueError('Invalid push interval')
        low, high = self.push_speed_range
        if not 0 <= low < high:
            raise ValueError('Invalid push speed')
        delay_lo, delay_hi = self.actuator_delay_steps
        if not 0 <= delay_lo <= delay_hi:
            raise ValueError('Invalid actuator delay')
