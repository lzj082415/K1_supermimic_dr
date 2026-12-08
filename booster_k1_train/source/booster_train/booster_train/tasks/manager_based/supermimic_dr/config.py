"""Aligned proprio vanilla + LAFAN1 deploy DR / push."""
from dataclasses import dataclass
from booster_train.tasks.manager_based.supermimic_aligned.config import AlignedCfg


@dataclass
class DrCfg(AlignedCfg):
    # Same deterministic proprio policy as the delay20–40 vanilla pack.
    actor_obs: str = 'proprio'
    stochastic_policy: bool = False
    action_noise_std: float = 0.1
    # Physics-step delay @ 5 ms: (2, 6) = 10–30 ms, shared across actuators + in context.
    actuator_delay_steps: tuple = (2, 6)
    # IMU / joint encoder noise on the deployable proprio frame.
    observation_noise: bool = True
    # push_trunk interval event.
    push_interval_s: tuple = (2.0, 4.0)
    push_speed_range: tuple = (0.2, 0.3)
    # Reset DR ranges (also wired into the event params).
    friction_range: tuple = (0.5, 0.8)
    mass_scale_range: tuple = (0.9, 1.1)
    com_scale: float = 0.1
    motor_scale_range: tuple = (0.9, 1.1)
    online_world: str | None = None

    def validate(self):
        super().validate()
        if self.online_world not in (None, 'vanilla', 'queue'):
            raise ValueError('Invalid online world model mode')
        if self.online_world and (self.rho_table or self.rho_multi or
                                  self.rho_probe_weighted or self.grad_kf or self.start_draw or
                                  self.model_ranked_reset or self.actor_obs != 'proprio'):
            raise ValueError('online_world supports proprio with cap_mode off/hard/soft only')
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
