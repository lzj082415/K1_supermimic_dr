"""One-second return sampling with the reproduction's EMA and truncation handling."""
import torch


class ReturnSampler:
    def __init__(self, frames, dt=.02, gamma=.99, device='cpu', ema=.05, memory_ema=.01):
        self.gamma = gamma
        self.bin_frames = round(1/dt)
        self.library = None if isinstance(frames, int) else frames
        if self.library is None:
            self.frames = frames
            self.bins = (frames+self.bin_frames-1)//self.bin_frames
            device_t = device
            self.bin_start = torch.arange(self.bins, device=device_t)*self.bin_frames
            self.bin_end = (self.bin_start+self.bin_frames).clamp_max(frames)
        else:
            self.frames = self.library.length
            self.bins = self.library.num_bins
            device_t = self.library.q.device
            self.bin_start = self.library.bin_start
            self.bin_end = self.library.bin_end
        self.maximum_return = 5*dt/(1-gamma)
        self.returns = torch.full((self.bins,), self.maximum_return, device=device_t)
        self.past_weights = torch.full_like(self.returns, 1/self.bins)
        self.visits = torch.zeros_like(self.returns)
        self.ema, self.memory_ema = ema, memory_ema

    def probabilities(self, update_memory=False):
        current = torch.softmax(-25*self.returns/self.maximum_return, 0)
        if update_memory:
            self.past_weights.lerp_(current, self.memory_ema)
        p = .5/self.bins+.4*current+.1*self.past_weights/self.past_weights.sum()
        return p/p.sum()

    def sample(self, count):
        bins = torch.multinomial(self.probabilities(True), count, replacement=True)
        width = (self.bin_end[bins]-self.bin_start[bins]).clamp(min=1)
        frame = self.bin_start[bins]+(torch.rand(count, device=bins.device)*width.float()).long()
        if self.library is None:
            return frame.clamp_max(self.frames-3)
        last = self.library.last_frame_of(frame)
        start = self.library.clip_start[self.library.frame_clip[frame]]
        return torch.minimum(frame, (last-2).clamp_min(start)).clamp_min(start)

    @torch.no_grad()
    def update(self, phases, returns):
        if self.library is None:
            ids = (phases//self.bin_frames).clamp_max(self.bins-1)
        else:
            ids = self.library.bin_of_frame(phases)
        sums = torch.zeros_like(self.returns).scatter_add_(0, ids, returns)
        counts = torch.zeros_like(self.visits).scatter_add_(0, ids, torch.ones_like(returns))
        touched = counts > 0
        self.returns[touched] = (1-self.ema)*self.returns[touched]+self.ema*sums[touched]/counts[touched]
        self.visits += counts

    def state_dict(self):
        return {key: getattr(self, key) for key in ('returns', 'visits', 'past_weights')}

    def load_state_dict(self, values):
        for key, value in values.items():
            getattr(self, key).copy_(value)


class EpisodeReturnTracker:
    def __init__(self, env, sampler, min_remaining=100):
        self.env, self.sampler, self.min_remaining = env, sampler, min_remaining
        length = max(2, min(sampler.frames+2, int(env.max_episode_length)+2))
        self.rewards = torch.zeros(length, env.num_envs, device=env.device)
        self.phases = torch.zeros(length, env.num_envs, dtype=torch.long, device=env.device)
        self.lengths = torch.zeros(env.num_envs, dtype=torch.long, device=env.device)

    @torch.no_grad()
    def record(self, reward, phase, done, timeout, clip_end):
        env = self.env
        ids = torch.arange(env.num_envs, device=env.device)
        self.rewards[self.lengths, ids] = reward
        self.phases[self.lengths, ids] = phase
        self.lengths += 1
        ended = (done | timeout).nonzero().flatten()
        if not len(ended):
            return reward.new_empty(0), self.lengths.new_empty(0)
        lengths = self.lengths[ended].clone()
        count = int(lengths.max())
        steps = torch.arange(count, device=env.device)[:, None]
        valid = steps < lengths[None]
        rewards = self.rewards[:count, ended].double()*valid
        powers = self.sampler.gamma**steps.double()
        returns = (rewards*powers).flip(0).cumsum(0).flip(0)/powers
        truncated = timeout[ended] & ~done[ended] & ~clip_end[ended]
        valid &= ~(truncated[None] & ((lengths[None]-steps) < self.min_remaining))
        self.sampler.update(self.phases[:count, ended][valid], returns[valid].float())
        self.lengths[ended] = 0
        return rewards.sum(0).float(), lengths
