"""CPU checks for WM+critic model-ranked hard-bin resets."""
import torch

from booster_train.tasks.manager_based.supermimic_legacy.reset_sampling import ReturnSampler


class _FakeLibrary:
    """Minimal motion-library stub for no-reset-tail sampling checks."""

    def __init__(self, clip_len=200, n_clips=1, bin_frames=50, device='cpu'):
        self.device = torch.device(device)
        self.bin_frames = bin_frames
        # ReturnSampler reads device from library.q
        self.q = torch.zeros(1, device=self.device)
        lens = torch.full((n_clips,), int(clip_len), device=self.device, dtype=torch.long)
        starts = torch.cumsum(torch.cat([lens.new_zeros(1), lens[:-1]]), 0)
        self.clip_start = starts
        self.clip_len = lens
        self.clip_last = starts + lens - 1
        bins_per = (lens + bin_frames - 1) // bin_frames
        offset = torch.cumsum(torch.cat([bins_per.new_zeros(1), bins_per[:-1]]), 0)
        self.bin_clip = torch.repeat_interleave(torch.arange(n_clips, device=self.device), bins_per)
        local = torch.arange(int(bins_per.sum()), device=self.device) - offset[self.bin_clip]
        self.bin_start = starts[self.bin_clip] + local * bin_frames
        self.bin_end = torch.minimum(self.bin_start + bin_frames, starts[self.bin_clip] + lens[self.bin_clip])
        self.num_bins = int(self.bin_start.numel())
        self.length = int(starts[-1] + lens[-1])
        self.frame_clip = torch.zeros(self.length, dtype=torch.long, device=self.device)
        for i in range(n_clips):
            s, e = int(starts[i]), int(starts[i] + lens[i])
            self.frame_clip[s:e] = i

    def last_frame_of(self, frame):
        return self.clip_last[self.frame_clip[frame.long().clamp(0, self.length - 1)]]

    def bin_of_frame(self, phases):
        return (phases // self.bin_frames).clamp_max(self.num_bins - 1)


def test_hard_mask_lowest_five_percent():
    frames = 1000  # 20 bins at 50 frames / 1s
    sampler = ReturnSampler(frames, dt=0.02, device='cpu')
    sampler.enable_model_ranked(hard_frac=0.05, no_reset_tail=0)
    scores = torch.arange(sampler.bins, dtype=torch.float32)
    sampler.set_hard_from_imagined(scores)
    k = max(1, int(round(sampler.bins * 0.05)))
    assert int(sampler.hard_mask.sum()) == k
    # Lowest scores must be hard.
    hard_ids = sampler.hard_mask.nonzero().flatten()
    assert hard_ids.max() < k


def test_probabilities_mix_when_hard_set():
    sampler = ReturnSampler(200, dt=0.02, device='cpu')
    sampler.enable_model_ranked(hard_frac=0.25, no_reset_tail=0)
    scores = torch.linspace(0, 1, sampler.bins)
    sampler.set_hard_from_imagined(scores)
    p = sampler.probabilities()
    assert torch.isclose(p.sum(), torch.tensor(1.0), atol=1e-5)
    assert float(p[sampler.hard_mask].sum()) > float(p[~sampler.hard_mask].sum())


def test_no_reset_tail_frames_not_sampled():
    lib = _FakeLibrary(clip_len=200, n_clips=1, bin_frames=50)
    sampler = ReturnSampler(lib, dt=0.02, device='cpu')
    sampler.enable_model_ranked(hard_frac=0.05, no_reset_tail=50)
    # Mark all bins hard so sampling is forced through the mix / hard set.
    sampler.set_hard_from_imagined(torch.zeros(sampler.bins))
    torch.manual_seed(0)
    starts = torch.cat([sampler.sample(512) for _ in range(8)])
    last = int(lib.clip_last[0])
    assert int(starts.max()) <= last - 50
    # Episode-return update must not rewrite hard mask under model_ranked.
    before = sampler.hard_mask.clone()
    sampler.update(torch.tensor([10, 60]), torch.tensor([1.0, 2.0]))
    assert torch.equal(sampler.hard_mask, before)


def test_tail_bins_excluded_from_hard_when_possible():
    lib = _FakeLibrary(clip_len=120, n_clips=1, bin_frames=50)
    sampler = ReturnSampler(lib, dt=0.02, device='cpu')
    sampler.enable_model_ranked(hard_frac=0.5, no_reset_tail=50)
    # Make the last bin the lowest score; it may lack usable runway.
    scores = torch.ones(sampler.bins)
    scores[-1] = -100.0
    sampler.set_hard_from_imagined(scores)
    last = lib.clip_last[lib.bin_clip]
    usable = (last - sampler.bin_start) >= 50
    if bool((~usable).any()) and bool(usable.any()):
        assert not bool(sampler.hard_mask[~usable].any())
