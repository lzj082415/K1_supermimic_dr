"""Official replay rows plus the strided past window the world-model encoder reads."""
import torch
from booster_train.tasks.manager_based.supermimic_aligned.replay import Replay


class PastReplay(Replay):
    def append(self, **row):
        required = {'state', 'action', 'prev_action', 'context', 'phase', 'boundary', 'past'}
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

    def sample_window(self, batch, window, device):
        chosen_slots, chosen_env = [], []
        for _ in range(32):
            slots, env = self._draw(batch, window)
            valid = ~self.data['boundary'][slots[:, :-1], env[:, None]].any(-1)
            if valid.any():
                chosen_slots.append(slots[valid])
                chosen_env.append(env[valid])
            if sum(item.shape[0] for item in chosen_slots) >= batch:
                break
        if sum(item.shape[0] for item in chosen_slots) < batch:
            raise RuntimeError('Could not sample a contiguous world-model window')
        slots = torch.cat(chosen_slots)[:batch]
        env = torch.cat(chosen_env)[:batch]
        env_ids = env[:, None].expand_as(slots)
        states = self.data['state'][slots, env_ids].to(device)
        actions = self.data['action'][slots, env_ids].to(device)
        context = self.data['context'][slots[:, 0], env].to(device)
        past = self.data['past'][slots[:, 0], env].to(device)
        return states, actions, context, past

    def sample_seeds(self, batch, device):
        slots, env = self._draw(batch, 1)
        slots = slots[:, 0]
        return {key: self.data[key][slots, env].to(device)
                for key in ('state', 'context', 'phase', 'prev_action', 'past')}
