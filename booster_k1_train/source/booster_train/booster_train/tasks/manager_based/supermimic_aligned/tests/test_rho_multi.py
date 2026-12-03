"""CPU tests for the cap → drop → K-Rollout rho update."""
import torch

from booster_train.tasks.manager_based.supermimic_aligned.rho_table import estimate_rho_multi


def test_rho_multi_zero_noise_is_one():
    g = torch.randn(1, 16, 8).repeat(7, 1, 1)
    rho = estimate_rho_multi(g)
    assert torch.all(rho > 0.999), rho.min()


def test_rho_multi_pure_noise_is_zero():
    torch.manual_seed(0)
    g = torch.randn(7, 64, 32)
    rho = estimate_rho_multi(g)
    assert rho.max() < 0.1, rho.max()


def test_rho_multi_unbiased_on_known_snr():
    """||mu||^2 = s, per-sample noise power n -> rho = s / (s + n)."""
    torch.manual_seed(1)
    k, b, d = 7, 400, 64
    signal = torch.randn(b, d)
    signal = signal * (1.0 / signal.norm(dim=-1, keepdim=True))  # ||mu|| = 1
    noise_std = 0.5  # per-coordinate noise variance 0.25 -> power d*0.25 = 16
    grads = signal.unsqueeze(0) + noise_std * torch.randn(k, b, d)
    rho = estimate_rho_multi(grads)
    expected = 1.0 / (1.0 + d * noise_std ** 2)
    assert abs(rho.mean().item() - expected) < 0.05, (rho.mean(), expected)
    assert rho.std().item() < 0.05


def test_rho_multi_matches_estimate_rho_for_k2():
    from booster_train.tasks.manager_based.supermimic_aligned.rho_table import estimate_rho
    torch.manual_seed(2)
    g1, g2 = torch.randn(32, 16), torch.randn(32, 16)
    a = estimate_rho(g1, g2)
    b = estimate_rho_multi(torch.stack([g1, g2], 0))
    assert torch.allclose(a, b, atol=1e-6)


def test_rho_multi_accepts_list_and_flattens():
    rows = [torch.randn(8, 3, 4) for _ in range(7)]
    rho = estimate_rho_multi(rows)
    assert rho.shape == (8,)
    assert torch.all((rho >= 0) & (rho <= 1))


def test_rho_multi_rejects_single_sample():
    try:
        estimate_rho_multi(torch.randn(1, 4, 4))
    except ValueError:
        pass
    else:
        raise AssertionError('K < 2 must raise')
