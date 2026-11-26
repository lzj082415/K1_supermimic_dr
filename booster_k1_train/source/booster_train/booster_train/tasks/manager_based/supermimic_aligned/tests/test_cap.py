"""CPU checks for hard/soft cap weights and the calibration fit."""
import torch

from ..cap import fit_softcap, hard_weights, soft_weights


def test_hard_weights_shape_and_bounds():
    norms = torch.tensor([0.1, 1.0, 10.0, 100.0])
    weights, median = hard_weights(norms, k=10.0)
    assert torch.isclose(median, norms.median())
    assert torch.all(weights > 0) and torch.all(weights <= 1)
    assert torch.isclose(weights[-1], torch.tensor(10.0 * median / 100.0), atol=1e-6)


def test_soft_weights_monotone():
    norms = torch.logspace(-1, 2, 64)
    weights, median = soft_weights(norms, {'x0': 5.0, 'alpha': 2.0})
    assert torch.all(weights > 0) and torch.all(weights <= 1)
    assert torch.all(weights[1:] <= weights[:-1] + 1e-6)
    assert torch.isclose(weights[norms.argmin()], torch.tensor(1.0), atol=1e-2)


def test_fit_softcap_recovers_scale():
    x = torch.logspace(-1, 2, 256)
    true_x0, true_alpha = 5.0, 2.0
    w = 1.0 / (1.0 + (x / true_x0).pow(true_alpha))
    den = x.square()
    dot = w * den
    curve = fit_softcap(x, dot, den, bands=8)
    assert 0.4 * true_x0 < curve['x0'] < 2.5 * true_x0
    assert 0.5 * true_alpha < curve['alpha'] < 2.0 * true_alpha
    assert len(curve['bands']) >= 4
