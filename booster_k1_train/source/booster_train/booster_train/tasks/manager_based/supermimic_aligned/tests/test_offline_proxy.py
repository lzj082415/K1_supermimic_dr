"""CPU checks for the Stage-A within-rollout proxy.

``proxy_states``: (H, B, A) per-timestep action grads of one imagined rollout.
Each proxy factor is checked on hand-built trajectories, then the whole proxy.
"""
from pathlib import Path
import sys

import torch

_SCRIPTS = next(
    p for p in Path(__file__).resolve().parents
    if (p / 'booster_k1_train/scripts/offline_proxy_math.py').exists()
) / 'booster_k1_train/scripts'
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from offline_proxy_math import (  # noqa: E402
    proxy_adds_over_logG, proxy_components, proxy_r2, proxy_spearman, r2_ols, r2_simple,
)


def _tile(vec, steps):
    return torch.stack([vec] * steps, 0)[:, None]


def test_constant_rollout_is_perfect():
    g = _tile(torch.tensor([3.0, 4.0]), 8)
    out = proxy_components(g)
    assert torch.allclose(out['proxy'], torch.ones(()), atol=1e-6)
    assert torch.allclose(out['coh'], torch.ones(1), atol=1e-6)
    assert torch.allclose(out['smooth'], torch.ones(1), atol=1e-6)
    assert torch.allclose(out['stable'], torch.ones(1), atol=1e-6)


def test_jitter_lowers_smooth_only():
    base = _tile(torch.tensor([1.0, 0.0]), 16)
    sign = torch.ones(16, 1)
    sign[1::2] = -1.0
    out = proxy_components(base * sign[:, :, None])
    assert torch.allclose(out['coh'], torch.zeros(1), atol=1e-6)  # mean cancels
    assert torch.allclose(out['smooth'], torch.zeros(1), atol=1e-6)  # 2-step jumps
    assert torch.allclose(out['stable'], torch.ones(1), atol=1e-6)  # constant magnitude


def test_magnitude_growth_lowers_stable_only():
    mags = torch.linspace(1.0, 2.0, 16)  # same direction: unit vectors are smooth
    g = mags[:, None, None] * torch.tensor([1.0, 0.0])
    out = proxy_components(g)
    assert torch.allclose(out['coh'], torch.ones(1), atol=1e-6)
    # a growing magnitude alone costs the most through `stable`, not `smooth`
    assert out['smooth'].item() > out['stable'].item()
    assert out['stable'].item() < 0.9


def test_all_zero_grads_score_zero():
    out = proxy_components(torch.zeros(8, 5, 12))
    assert torch.allclose(out['proxy'], torch.zeros(5))


def test_batch_states_are_independent():
    clean = _tile(torch.tensor([1.0, 0.0]), 8)  # B=1
    dead = torch.zeros_like(clean)              # B=1, all-zero grads
    out = proxy_components(torch.cat([clean, dead], 1))
    assert out['proxy'].shape == (2,)
    assert torch.allclose(out['proxy'][0], torch.ones(()), atol=1e-6)
    assert torch.allclose(out['proxy'][1], torch.zeros(()), atol=1e-6)
    assert out['live'].tolist() == [True, False]


def test_r2_simple_zero_for_constant_predictor():
    y = torch.linspace(0.0, 1.0, 32)
    assert abs(r2_simple(torch.full_like(y, 0.3), y)) < 1e-6


def test_r2_ols_nests_and_gain_is_nonnegative():
    gen = torch.Generator().manual_seed(0)
    y = torch.rand(64, generator=gen)
    x = y + 0.2 * torch.randn(64, generator=gen)
    base = r2_ols([x], y)
    full = r2_ols([x, y], y)
    assert full >= base - 1e-9
    assert full > 0.99


def test_spearman_invariant_to_monotone_map():
    x = torch.linspace(0.05, 0.95, 40)
    y = torch.log(x) + 0.3 * torch.sin(10 * x)
    assert abs(proxy_spearman(x, y) - proxy_spearman(torch.exp(x), y)) < 1e-6


def test_adds_over_logG_only_when_proxy_is_not_a_restatement():
    gen = torch.Generator().manual_seed(0)
    logg = torch.randn(64, generator=gen)
    proxy = torch.rand(64, generator=gen)
    rho = 0.2 + 0.6 * proxy + 0.1 * logg + 0.01 * torch.randn(64, generator=gen)
    assert proxy_adds_over_logG(rho, proxy, logg.exp())
    # proxy monotone in G: no gain over log G alone
    assert not proxy_adds_over_logG(rho, (logg - logg.min()) / (logg.max() - logg.min()), logg.exp())


def test_proxy_r2_positive_when_rho_tracks_proxy():
    gen = torch.Generator().manual_seed(0)
    # shared direction per step + noise that varies across states: like a real
    # rollout whose within-rollout coherence differs from state to state
    direction = torch.randn(1, 3, generator=gen)
    directions = direction + 0.5 * torch.randn(64, 1, 3, generator=gen)  # per-state aim
    g = directions + 0.1 * torch.randn(64, 16, 3, generator=gen)        # (B, H, A)
    proxy = proxy_components(g)['proxy']
    rho = (proxy + 0.003 * torch.randn(proxy.shape, generator=gen)).clamp(0.0, 1.0)
    assert proxy_r2(proxy, rho) > 0.8
    assert proxy_spearman(proxy, rho) > 0.9  # the analyzer reports both
