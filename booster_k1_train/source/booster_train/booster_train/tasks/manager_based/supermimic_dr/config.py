"""Aligned proprio vanilla + LAFAN1 deploy DR / push."""
from dataclasses import dataclass
from booster_train.tasks.manager_based.supermimic_aligned.config import AlignedCfg


@dataclass
class DrCfg(AlignedCfg):
    # Same deterministic proprio policy as the delay20–40 vanilla pack.
    actor_obs: str = 'proprio'
    stochastic_policy: bool = False
    action_noise_std: float = 0.1
    # Physics-step delay @ 5 ms: (4, 8) ≈ 20–40 ms, shared across actuators + in context.
    actuator_delay_steps: tuple = (4, 8)
    # IMU / joint encoder noise on the deployable proprio frame.
    observation_noise: bool = True
    # push_trunk interval event.
    push_interval_s: tuple = (2.0, 4.0)
    push_speed_range: tuple = (0.2, 0.3)
    # Reset DR ranges (also wired into the event params).
    # Terrazzo / polished concrete site: was (0.3, 1.2); 1.2 is unrealistic there.
    friction_range: tuple = (0.3, 0.8)
    mass_scale_range: tuple = (0.9, 1.1)
    com_scale: float = 0.1
    motor_scale_range: tuple = (0.8, 1.2)

    def validate(self):
        super().validate()
        if self.push_interval_s[0] <= 0 or self.push_interval_s[0] > self.push_interval_s[1]:
            raise ValueError('Invalid push interval')
        low, high = self.push_speed_range
        if not 0 <= low < high:
            raise ValueError('Invalid push speed')
        flo, fhi = self.friction_range
        if not 0 < flo <= fhi:
            raise ValueError('Invalid friction range')
        mlo, mhi = self.mass_scale_range
        if not 0 < mlo <= mhi:
            raise ValueError('Invalid mass scale')
        elo, ehi = self.motor_scale_range
        if not 0 < elo <= ehi:
            raise ValueError('Invalid motor scale')
        if self.com_scale <= 0:
            raise ValueError('com_scale must be positive')
