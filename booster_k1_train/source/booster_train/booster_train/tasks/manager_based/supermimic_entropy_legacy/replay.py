"""Local FIFO: full same-episode k-step windows and raw-state observation history.

Each transition keeps its actual pre-reset successor. This avoids inserting
terminal dummy rows and avoids shifting a termination label onto the next row.
"""
import torch


class Replay:
    def __init__(self, envs, capacity, history, device='cpu'):
        self.envs, self.capacity, self.history = envs, capacity, history
        self.device = torch.device(device)
        self.count, self.data = 0, {}

    def append(self, **row):
        required = {'state', 'next_state', 'action', 'clean_action', 'prev_action', 'context',
                    'phase', 'episode', 'done', 'boundary', 'reward'}
        if set(row) != required:
            raise ValueError(f'Replay fields mismatch: {set(row)^required}')
        if not self.data:
            self.data = {k: torch.empty((self.capacity, self.envs, *v.shape[1:]), dtype=v.dtype, device=self.device)
                         for k, v in row.items()}
        for key, value in row.items():
            self.data[key][self.count % self.capacity].copy_(value.detach().to(self.device))
        self.count += 1

    def indices(self, batch, window=1):
        oldest = max(0, self.count-self.capacity)
        if self.count-oldest < window:
            raise RuntimeError('Replay has no full window yet')
        return (torch.randint(oldest, self.count-window+1, (batch,), device=self.device),
                torch.randint(self.envs, (batch,), device=self.device))

    def sample_window(self, batch, window, device):
        accepted_time, accepted_env, have = [], [], 0
        for _ in range(100):
            time, env = self.indices(max(2*(batch-have), 32), window)
            slots = (time[:, None]+torch.arange(window, device=self.device)) % self.capacity
            # Terminal at the LAST transition is valid; anything after a boundary is not.
            valid = ~self.data['boundary'][slots[:, :-1], env[:, None]].any(-1)
            valid &= self.data['episode'][slots, env[:, None]].eq(self.data['episode'][slots[:, :1], env[:, None]]).all(-1)
            chosen = valid.nonzero().flatten()[:batch-have]
            accepted_time.append(time[chosen]); accepted_env.append(env[chosen]); have += len(chosen)
            if have == batch:
                break
        if have != batch:
            raise RuntimeError('Replay has too few complete same-episode model windows')
        time, env = torch.cat(accepted_time), torch.cat(accepted_env)
        slots = (time[:, None]+torch.arange(window, device=self.device)) % self.capacity
        return {k: v[slots, env[:, None]].to(device) for k, v in self.data.items()}

    def sample_seeds(self, batch, device):
        time, env = self.indices(batch)
        slots = time % self.capacity
        result = {k: self.data[k][slots, env].to(device) for k in ('state', 'context', 'phase', 'prev_action')}
        oldest = max(0, self.count-self.capacity)
        current_episode = self.data['episode'][slots, env]
        states, actions = [], []
        fallback_state = self.data['state'][slots, env]
        fallback_action = self.data['prev_action'][slots, env]
        for lag in range(self.history):
            age = time-lag
            ids = age.clamp_min(oldest) % self.capacity
            good = (age >= oldest) & (self.data['episode'][ids, env] == current_episode)
            fallback_state = torch.where(good[:, None], self.data['state'][ids, env], fallback_state)
            fallback_action = torch.where(good[:, None], self.data['prev_action'][ids, env], fallback_action)
            states.append(fallback_state); actions.append(fallback_action)
        result['hist_states'] = torch.stack(states[::-1], 1).to(device)
        result['hist_actions'] = torch.stack(actions[::-1], 1).to(device)
        return result
