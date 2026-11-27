"""CPU checks for post-cap isotropic Kalman fusion weights."""
import torch

from ..cap import kalman_fuse_weights


def test_identical_observations_uniform_weights():
    z = torch.ones(8, 16)
    omega = kalman_fuse_weights(z, r_min=1e-6)
    assert omega.shape == (8,)
    assert torch.allclose(omega, torch.full((8,), 1 / 8), atol=1e-5)
    assert torch.isclose(omega.sum(), torch.tensor(1.0), atol=1e-6)
    assert torch.all(omega >= 0)


def test_outlier_gets_smaller_weight():
    z = torch.randn(16, 32)
    z[-1] = z[-1] + 50.0  # clear outlier vs batch mean
    omega = kalman_fuse_weights(z, r_min=1e-6)
    assert torch.isclose(omega.sum(), torch.tensor(1.0), atol=1e-5)
    assert torch.all(omega >= 0)
    assert float(omega[-1]) < float(omega[:-1].mean())


def test_single_sample_weight_one():
    z = torch.randn(1, 8)
    omega = kalman_fuse_weights(z)
    assert torch.isclose(omega, torch.ones(1)).all()
