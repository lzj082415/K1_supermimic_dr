"""Official replay rows plus the sensor window the actor actually read."""
import torch
from booster_train.tasks.manager_based.supermimic_aligned.replay import Replay


class SensorReplay(Replay):
    def append(self, **row):
        required = {'state', 'action', 'prev_action', 'context', 'phase', 'boundary', 'sensor_history', 'origin'}
        if set(row) != required:
            raise ValueError(f'Replay fields mismatch: {set(row) ^ required}')
        if not self.data:
            self.data = {key: torch.empty((self.capacity, self.envs, *value.shape[1:]),
                                          dtype=value.dtype, device=self.device)
                         for key, value in row.items()}
        slot = self.count % self.capacity
        for key, value in row.items():
            self.data[key][slot].copy_(value.detach().to(self.device))
        self.count += 1

    def sample_seeds(self, batch, device):
        slots, env = self._draw(batch, 1)
        slots = slots[:, 0]
        return {key: self.data[key][slots, env].to(device)
                for key in ('state', 'context', 'phase', 'prev_action', 'sensor_history', 'origin')}
