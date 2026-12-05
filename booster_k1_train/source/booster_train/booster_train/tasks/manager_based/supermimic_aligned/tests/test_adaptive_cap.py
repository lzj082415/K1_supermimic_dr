"""CPU tests for the online cap constant (adaptive_cap.py).

What has to hold, in the order the paper's argument needs it:

1. ``beta = 0`` reproduces uncapped training exactly;
2. the controller is silent until enough probes have been taken, so the first
   cap is computed from a measurement rather than from ``k_max``;
3. ``a_j`` recovers the planted signal-to-noise ratio -- it stands in for the
   paper's redraw-based ``rho``, so it has to measure the same thing, and it
   has to hit ``0`` exactly on a pure-noise band instead of the EMA's floor;
4. a batch that repeats is not capped, a batch with noisy rows is, and the cap
   is ordered by ``beta`` on a noisy batch;
5. the level follows a mid-run change in repeatability, which a fixed ``k``
   cannot do -- this is the paper's own untested prediction;
6. weights never amplify a row and the cap does not shrink the step;
7. the level does not chatter, and state round-trips for resume.

Run with a single BLAS thread, or the small solves cost more than the test:

    OMP_NUM_THREADS=1 python -m ...supermimic_aligned.tests.test_adaptive_cap
"""
import math

import torch

from booster_train.tasks.manager_based.supermimic_aligned.adaptive_cap import (
    AdaptiveCap, apply_level, band_edges, empirical_ratio, level_to_k, solve_level,
)


def _record(seed=0, starts=96, repeat=3, dim=24, snr=1.0, extra_snr=None,
            noise=1.0,
            spike=0.0, heavy_fraction=0.5):
    """Starts whose signal is planted and whose draw noise is unit variance.

    ``snr`` is ``|mu| / |n|`` per entry, so the planted agreement is
    ``snr^2 / (snr^2 + 1)``.  ``spike`` lifts a fraction of the starts without
    giving them a signal, like a contact event.  ``extra_snr`` overrides ``snr``
    for the top ``heavy_fraction`` of the starts by signal size, so one run can
    have quiet and noisy bands.
    """
    generator = torch.Generator().manual_seed(seed)
    mu = torch.randn(starts, dim, generator=generator) * snr
    if extra_snr is not None:
        heavy = mu.norm(dim=-1) >= mu.norm(dim=-1).median()
        order = torch.argsort(-mu.norm(dim=-1))
        heavy = torch.zeros(starts, dtype=torch.bool)
        heavy[order[:max(1, int(starts * heavy_fraction))]] = True
        mu = torch.where(heavy[:, None], mu * (extra_snr / snr), mu)
    if spike:
        mu = mu.clone()
        mu[:max(1, starts // 4)] *= 1.0 + spike
    draws = mu.unsqueeze(0) + noise * torch.randn(
        repeat, starts, dim, generator=generator)
    clean = mu.clone()
    return {'clean': clean, 'draws': draws, 'groups': torch.arange(starts)}


def _batch(record, norms=None):
    """Training-batch gradients with the same norms as the probe's starts."""
    drawn = record['draws'].mean(0)
    norms = drawn.norm(dim=-1) if norms is None else norms
    return drawn, norms


def _closed_loop(controller, seed=0, updates=60, records=None, every=1, **kwargs):
    """Mimic cap.py: observe the batch, apply this update's level, report the keep."""
    for index in range(int(updates)):
        if records is not None:
            record = records(index, **kwargs)
        else:
            record = _record(seed + index, **kwargs)
        drawn, norms = _batch(record)
        paired = record if (index % every == 0 and every > 0) else None
        controller.observe(drawn, norms, paired=paired)
        weights, _ = controller.weights(norms)
        kept = float((weights * norms).sum() / norms.sum())
        controller.record(kept=kept)
    return controller


def test_beta_zero_is_plain_uncapped():
    controller = _closed_loop(AdaptiveCap(beta=0.0, warmup=5), updates=40)
    assert controller.k == controller.k_max
    weights, _ = apply_level(torch.ones(64), controller.k)
    assert float(weights.min()) == 1.0 and float(weights.max()) == 1.0


def test_silent_until_measured():
    controller = AdaptiveCap(beta=0.9, warmup=10)
    _closed_loop(controller, updates=5)
    assert controller.k == controller.k_max, 'no probe, no cap'
    _closed_loop(controller, updates=60, snr=0.3)
    assert controller.k < controller.k_max, controller.k


def test_agreement_recovers_planted_snr():
    # beta = 0 so the statistics are not shaped by the cap under test.
    for snr, noise in ((0.3, 1.0), (1.0, 1.0), (3.0, 1.0)):
        controller = AdaptiveCap(beta=0.0, warmup=0, decay=1.0)
        _closed_loop(controller, updates=1, starts=512, dim=48, snr=snr,
                     noise=noise)
        planted = snr ** 2 / (snr ** 2 + noise ** 2)
        counts = controller.counts.clamp_min(0)
        measured = float((controller.agreement * counts).sum() / counts.sum())
        assert abs(measured - planted) < 0.08, (snr, measured, planted)


def test_pure_noise_band_reads_zero_not_a_floor():
    # The estimate must be about 0 on a band with no signal: an EMA-based
    # estimate floors at its own memory, which makes a tight cap unreachable.
    controller = AdaptiveCap(beta=0.5, warmup=0, decay=1.0)
    for index in range(4):
        record = _record(index, starts=96, dim=40, snr=0.0)
        drawn, norms = _batch(record)
        controller.observe(drawn, norms, paired=record)
    # Bands too sparse for the probe keep the unmeasured default of 1.0.
    live = controller.counts >= max(8, 96 // (4 * controller.bands))
    assert bool(live.any())
    assert float(controller.agreement[live].max()) < 0.1, controller.agreement
    assert controller.target() < 2.0, controller.target()
    # With gain 1 the level moves to the target on the next update.
    controller.gain = 1.0
    controller.record()
    assert controller.k < 2.5, controller.k


def test_repeating_batch_is_not_capped():
    # A batch whose gradients repeat has nothing to remove, so the weights must
    # be exactly 1 -- the update has to be the uncapped one, bit for bit.
    for beta in (0.2, 0.5, 0.9):
        controller = _closed_loop(AdaptiveCap(beta=beta, warmup=0, gain=1.0),
                                  updates=20, snr=8.0)
        drawn, norms = _batch(_record(0, snr=8.0))
        weights, _ = controller.weights(norms)
        assert float(weights.min()) == 1.0, (beta, controller.k)
        assert controller.history[-1][2] > 0.999, controller.history[-1]


def test_noisy_batch_is_capped():
    for beta in (0.2, 0.5, 0.9):
        controller = _closed_loop(AdaptiveCap(beta=beta, warmup=0, gain=1.0),
                                  updates=20, snr=0.0)
        assert controller.k < 3.0, (beta, controller.k)


def test_larger_beta_caps_harder():
    levels = []
    for beta in (0.05, 0.2, 0.5, 0.9):
        controller = _closed_loop(AdaptiveCap(beta=beta, warmup=0, gain=1.0),
                                  updates=20, snr=0.0)
        levels.append(controller.k)
    assert levels == sorted(levels), levels
    assert levels[-1] > levels[0], levels


def test_estimate_is_unbiased_and_precise():
    # Same construction the controller sees: K draws of each start, unit noise.
    for repeat in (2, 3, 4):
        for snr in (0.0, 1.0, 3.0):
            errors = []
            for seed in range(12):
                agreement, counts = empirical_ratio(
                    _record(seed, starts=128, repeat=repeat, dim=20, snr=snr), bands=1)
                planted = snr ** 2 / (snr ** 2 + 1.0)
                errors.append(float(agreement[0]) - planted)
            bias = sum(errors) / len(errors)
            rmse = (sum(e * e for e in errors) / len(errors)) ** 0.5
            # K = 2 is the noisiest setting and sits at the edge of the
            # detection limit by design (the controller's default is K = 3).
            # "Unbiased" to within the sampling error of the mean over the 12
            # seeds used here (~rmse / sqrt(12)), not to three decimals.
            assert abs(bias) < (0.04 if repeat > 2 else 0.08), (repeat, snr, bias)
            assert rmse < (0.06 if repeat > 2 else 0.10), (repeat, snr, rmse)


def test_estimate_needs_repeats():
    record = _record(0, repeat=1)
    agreement, counts = empirical_ratio(record)
    assert float(agreement.min()) == 1.0, 'one draw cannot separate signal from noise'


def test_estimate_bands_follow_norm_ratio():
    record = _record(0, starts=256, dim=20, snr=0.5, extra_snr=8.0)
    agreement, counts = empirical_ratio(record, bands=4)
    live = counts > 0
    assert int(live.sum()) >= 2, counts
    # Heavy starts are nearly noise-free, light ones are mostly noise.
    assert float(agreement[live][-1]) > float(agreement[live][0]), agreement


def test_level_follows_a_shift_in_repeatability():
    # The paper's stated promise: "the model measures its own cap on each
    # update, rather than fitting it offline once."  For the first half the
    # batch is noise; then part of it becomes repeatable, the removed mass
    # falls, and the cap must give the trust back.  The gain is high on purpose:
    # with the shipped gain (0.1) the level moves about a band per 25 probes.
    def records(index, **kwargs):
        return _record(index, snr=0.0 if index < 30 else 6.0, starts=96, dim=20)

    controller = AdaptiveCap(beta=0.9, warmup=3, gain=1.0)
    _closed_loop(controller, updates=60, records=records)
    levels = [row[1] for row in controller.history]
    early = sum(levels[8:28]) / 20
    assert levels[-1] > early * 1.5, (early, levels[-1])
    assert levels[-1] <= controller.k_max


def test_weights_never_amplify_and_are_ordered_by_level():
    # Nothing is ever inflated (w <= 1), and a tighter level never keeps more
    # of the batch's norm than a looser one: tighter k is a tighter trust
    # region, with the step magnitude falling with it.
    norms = torch.cat([torch.ones(400), torch.linspace(2, 50, 100)])
    kept = []
    for k in (1.0, 2.0, 3.0, 10.0):
        weights, median = apply_level(norms, k)
        assert float(weights.max()) <= 1.0 + 1e-5, (k, float(weights.max()))
        assert float(weights.min()) > 0.0
        kept.append(float((weights * norms).sum() / norms.sum()))
    assert kept == sorted(kept), kept


def test_unbound_cap_is_the_paper_update():
    # Tail-binding is the usual case: the cleared rows stay at weight 1, so the
    # adaptive arm is the uncapped update plus the cap on the tail.
    norms = torch.cat([torch.ones(900), torch.linspace(2, 50, 100)])
    weights, _ = apply_level(norms, 10.0)
    assert float(weights[:900].min()) == 1.0
    assert float(weights[-1]) < 1.0
    assert float((weights * norms).sum() / norms.sum()) > 0.5


def test_level_does_not_chatter():
    controller = _closed_loop(AdaptiveCap(beta=0.5, warmup=0, gain=0.1),
                              updates=60, snr=0.2)
    tail = [row[1] for row in controller.history[-20:]]
    assert max(tail) - min(tail) < 0.2, (max(tail) - min(tail), tail)


def test_solve_level_tracks_the_noise_budget():
    # The level is where the cap may start to bind.  A batch whose noise lives
    # in the heavy half (bands 4-7) spends its budget inside that block: the
    # threshold starts at the block's edge and walks *up* through it as beta
    # grows, and only at beta = 1 is the whole block bought.  Below the block
    # every band is clean, so no beta can push the cap into the light rows.
    counts = [64, 64, 64, 64, 256, 256, 256, 256]
    agreement = [0.97, 0.97, 0.97, 0.97, 0.2, 0.1, 0.05, 0.05]
    levels = [solve_level(counts, agreement, beta)
              for beta in (0.05, 0.2, 0.5, 1.0)]
    assert levels == sorted(levels), levels
    assert 3.0 <= levels[0] <= 5.0, levels
    assert levels[-1] == 8.0, levels


def test_solve_level_spends_nothing_at_beta_zero():
    counts = [64, 64, 64, 64, 256, 256, 256, 256]
    agreement = [0.1] * 8
    assert solve_level(counts, agreement, 0.0) == 0.0


def test_level_to_k_spans_the_grid():
    assert math.isclose(level_to_k(0.0), 1.0, rel_tol=1e-9)
    assert math.isclose(level_to_k(0.5), 2 ** (0.5 / 8), rel_tol=1e-9)
    assert math.isclose(level_to_k(3.5), 2 ** (3.5 / 8), rel_tol=1e-9)
    # "No cap": level BANDS maps to 2x the median, well above any adaptive k.
    assert level_to_k(8.0) == 2.0
    assert len(band_edges()) == 7


def test_state_dict_round_trip():
    controller = _closed_loop(AdaptiveCap(beta=0.3, warmup=0), updates=20)
    clone = AdaptiveCap(beta=0.3, warmup=0)
    clone.load_state_dict(controller.state_dict())
    assert clone.updates == controller.updates
    assert clone.measured == controller.measured
    assert math.isclose(clone.k, controller.k)
    assert torch.allclose(clone.agreement, controller.agreement)
    assert math.isclose(clone.target(), controller.target())


if __name__ == '__main__':
    for name, fn in list(globals().items()):
        if name.startswith('test_'):
            fn()
            print(f'ok  {name}')
