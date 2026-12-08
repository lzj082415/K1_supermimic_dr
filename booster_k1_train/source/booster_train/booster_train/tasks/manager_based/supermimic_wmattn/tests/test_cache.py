"""CPU checks: the rollout cache returns the aligned numbers exactly.

The cache only removes repeated gathers, so the acceptance test is element-wise
equality with the aligned functions for every horizon step of a rollout, and a
cold fallback for any phase outside it.  A toy ``Reference`` with the two
attributes the cache touches (``p/r/v/w`` tables, ``last_frame_of``, ``root``,
``length``) keeps it runnable without Isaac.
"""
import torch

from booster_train.tasks.manager_based.supermimic_aligned import representation
from booster_train.tasks.manager_based.supermimic_wmattn.cache import RolloutCache


class FakeReference:
    """Clip libary: 2 clips of 9 and 7 frames, 4 bodies, 5 joints."""

    def __init__(self, frames=16, bodies=4, joints=5, device='cpu'):
        g = torch.Generator(device=device).manual_seed(0)
        self.length = frames
        self.root = 1
        self.q = torch.randn(frames, joints, generator=g)
        self.dq = torch.randn(frames, joints, generator=g)
        self.p = torch.randn(frames, bodies, 3, generator=g)
        self.r = torch.randn(frames, bodies, 4, generator=g)
        self.v = torch.randn(frames, bodies, 3, generator=g)
        self.w = torch.randn(frames, bodies, 3, generator=g)
        self.clip_last = torch.tensor([8, 15])
        self.frame_clip = torch.tensor([0] * 9 + [1] * 7)

    def at(self, phase):
        ids = phase.long().clamp(0, self.length - 1)
        return {key: getattr(self, key)[ids] for key in ('q', 'dq', 'p', 'r', 'v', 'w')}

    def last_frame_of(self, frame):
        return self.clip_last[self.frame_clip[frame.long().clamp(0, self.length - 1)]]


class FakeLearner:
    def __init__(self, reference, horizon=5, frames=4, stride=2):
        self.reference = reference
        self.anchor = reference.root
        self.cfg = type('Cfg', (), {'goal_frames': frames, 'goal_stride': stride})()


def _compare(reference, base, horizon, frames=4, stride=2):
    learner = FakeLearner(reference, horizon, frames, stride)
    cache = RolloutCache(learner)
    cache.begin(None, None, base, None, None, horizon)
    root_pos = torch.randn(base.shape[0], 3)
    root_quat = torch.randn(base.shape[0], 4)
    for t in range(horizon):
        # The loop's phase cursor is clamped against each row's clip end.
        phase = torch.minimum(base + t, reference.last_frame_of(base))
        got = cache.bodies(phase)
        want = representation.reference_bodies(reference, phase)
        for a, b in zip(got, want):
            assert torch.equal(a, b), f'bodies mismatch at step {t}'
        got_goals = cache.goals(phase, root_pos, root_quat)
        want_goals = representation.goals_from_reference(
            reference, phase, root_pos, root_quat, frames, stride)
        for a, b in zip(got_goals, want_goals):
            assert torch.equal(a, b), f'goals mismatch at step {t}'
    # Outside the rollout (another batch shape, or a stale phase) -> fallback.
    assert cache.bodies(base[:1]) is None
    assert cache.bodies(base + horizon + 1) is None
    # Mixed rows (not a single step) must not be served from one slot.
    mixed = base.clone()
    if mixed.numel() > 1:
        mixed[0] = mixed[0] + 2
        assert cache.bodies(mixed) is None
    return True


def test_matches_aligned_every_step():
    reference = FakeReference()
    base = torch.tensor([0, 3, 7, 9, 14])
    assert _compare(reference, base, horizon=5)


def test_clamps_at_clip_end():
    reference = FakeReference()
    # Start two frames before the first clip's last frame: later steps clamp.
    base = torch.tensor([6, 13])
    assert _compare(reference, base, horizon=6)


def test_install_shadows_only_the_learner():
    reference = FakeReference()
    learner = FakeLearner(reference)
    module_before = representation.goals_from_reference
    RolloutCache(learner).install()
    # The module function is untouched; the instance gained the hook.
    assert representation.goals_from_reference is module_before
    assert 'goals_from_reference' in learner.__dict__
    # Without an active rollout the hook is the aligned function.
    phase = torch.tensor([2, 5])
    root_pos = torch.randn(2, 3)
    root_quat = torch.randn(2, 4)
    got = learner.goals_from_reference(reference, phase, root_pos, root_quat, 4, 2)
    want = module_before(reference, phase, root_pos, root_quat, 4, 2)
    for a, b in zip(got, want):
        assert torch.equal(a, b)
    bodies = learner.reference_bodies(reference, phase)
    for a, b in zip(bodies, representation.reference_bodies(reference, phase)):
        assert torch.equal(a, b)


if __name__ == '__main__':
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print('ok  ', name)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print('FAIL', name, repr(exc))
    raise SystemExit(1 if failed else 0)
