"""CPU check of the fixed-horizon supplementary metric.

The legacy ``episode_norm_return`` divides by the steps actually executed, so a
policy that falls early keeps only its good opening frames and is rewarded for
terminating. The fixed-horizon metric must be immune to that: equal per-step
rewards give the same value whatever the episode length, and a fall inside the
window contributes zeros rather than shortening the denominator.

    python -m booster_train.tasks.manager_based.supermimic_aligned.tests.test_fixed_horizon
"""
import torch

from booster_train.tasks.manager_based.supermimic_aligned.runner import AlignedRunner


class _Stub:
    """Only the attributes ``_fixed_horizon_tail`` touches."""

    fixed_horizon = 8
    _fh_step_reward = 0.1

    class cfg:
        gamma = 0.99

    def __init__(self, discount=False):
        self._fh_reward = None
        self._fh_step = 0
        self._fh_fill = 0
        self._fh_discount = discount
        self.tail = AlignedRunner._fixed_horizon_tail.__get__(self)

    def run(self, rows):
        out = []
        for row in rows:
            out.append(self.tail(torch.tensor(row, dtype=torch.float32), None))
        return [value for value in out if value is not None]


def test_warmup_then_flat_window():
    stub = _Stub()
    results = stub.run([[0.1, 0.1]] * 8)
    assert len(results) == 1, 'exactly one score once H steps are buffered'
    score = results[0]
    expected = 1.0                       # max reward every step, H steps, H normalizer
    assert abs(score[0] - expected) < 1e-6, (score[0], expected)
    assert abs(score[1] - expected) < 1e-6


def test_undiscounted_counts_every_step_equally():
    stub = _Stub()
    # One reward of 0.1 walks through the window. Undiscounted, the score only
    # depends on *how many* rewards are in the window, not where they sit, which
    # is the property a measurement needs.
    scores = []
    for index in range(9):
        row = [0.1, 0.0] if index == 0 else [0.0, 0.0]
        result = stub.run([row])
        if result:
            scores.append(result[0][0])
    assert len(scores) == 2, scores                     # window full at t=7, empty at t=8
    assert abs(scores[0] - 1 / 8) < 1e-6, scores[0]     # the reward is still inside
    assert abs(scores[1] - 0.0) < 1e-6, scores[1]       # it has slid out


def test_discounted_matches_score_clips_convention():
    stub = _Stub(discount=True)
    scores = []
    for index in range(9):
        row = [0.1, 0.0] if index == 0 else [0.0, 0.0]
        result = stub.run([row])
        if result:
            scores.append(result[0][0])
    # The reward written first is seven steps behind the newest entry when the
    # window first fills, so it carries gamma**7; by the second score it has
    # slid out and the window holds nothing. Undiscounted those would be 1/8
    # and 1/8.
    assert abs(scores[0] - 0.99 ** 7 / 8) < 1e-6, scores[0]
    assert abs(scores[1]) < 1e-6, scores[1]


def test_fall_zeroes_inside_window():
    stub = _Stub()
    rows = [[0.1, 0.1]] * 4 + [[0.1, 0.0]] * 4
    score = stub.run(rows)[0]
    assert score[0] > score[1], (score[0], score[1])
    assert abs(score[0] - 1.0) < 1e-6
    assert abs(score[1] - 0.5) < 1e-6, score[1]


def test_legacy_metric_bias_documented():
    """The bias the supplementary metric exists to remove."""
    max_step = 0.1
    assert abs(0.08 / max_step - 0.8) < 1e-9
    assert abs((0.08 * 100) / (max_step * 100) - 0.8) < 1e-9
    # A policy whose opening frames beat its steady state scores higher in the
    # legacy metric purely because it terminated sooner.
    assert (0.09 * 100) / (max_step * 100) > (0.085 * 1000) / (max_step * 1000)


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(f'ok  {name}')
