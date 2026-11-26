"""CPU checks for deploy-DR config and proprio noise. No Isaac Sim."""
import torch
from booster_train.tasks.manager_based.supermimic_dr.config import DrCfg
from booster_train.tasks.manager_based.supermimic_dr.context import (
    CONTEXT_EXTRAS, context_width, normalize_context,
)
from booster_train.tasks.manager_based.supermimic_dr.noise import (
    add_proprio_noise, apply_encoder_bias, proprio_noise_half,
)


def test_dr_cfg_matches_request():
    cfg = DrCfg()
    cfg.validate()
    assert cfg.actor_obs == 'proprio'
    assert not cfg.stochastic_policy
    assert cfg.actuator_delay_steps == (4, 8)
    assert cfg.observation_noise
    assert cfg.friction_range == (0.3, 0.8)
    assert cfg.mass_scale_range == (0.9, 1.1)
    assert cfg.motor_scale_range == (0.8, 1.2)
    assert cfg.com_scale == 0.1
    assert cfg.push_interval_s == (2.0, 4.0)


def test_extended_context_layout_and_normalize():
    joints = 22
    assert context_width(joints) == joints + 4 + CONTEXT_EXTRAS
    raw = torch.zeros(3, context_width(joints))
    raw[:, 0] = 0.55
    raw[:, 4 + joints] = 1.0
    raw[:, 5 + joints] = 1.0
    raw[:, 6 + joints] = 6.0
    out = normalize_context(raw)
    assert out.shape == raw.shape
    assert torch.allclose(out[:, 0], torch.zeros(3), atol=1e-5)
    raw[:, 0] = 0.80
    assert torch.allclose(normalize_context(raw)[:, 0], torch.ones(3), atol=1e-5)
    raw[:, 0] = 0.55
    assert torch.allclose(out[:, 4 + joints], torch.zeros(3), atol=1e-5)
    assert torch.allclose(out[:, 5 + joints], torch.zeros(3), atol=1e-5)
    assert torch.allclose(out[:, 6 + joints], torch.zeros(3), atol=1e-5)
    raw[:, 6 + joints] = 8.0
    assert torch.allclose(normalize_context(raw)[:, 6 + joints], torch.ones(3), atol=1e-5)


def test_proprio_noise_layout():
    joints = 22
    half = proprio_noise_half(joints)
    assert half.shape == (6 + 3 * joints,)
    assert torch.allclose(half[:3], torch.full((3,), 0.05))
    assert torch.allclose(half[3:6], torch.full((3,), 0.2))
    assert torch.allclose(half[-joints:], torch.zeros(joints))
    obs = torch.zeros(4, half.numel())
    noisy = add_proprio_noise(obs, half)
    assert noisy.shape == obs.shape
    # last_action block stays clean
    assert torch.allclose(noisy[..., -joints:], obs[..., -joints:])


def test_encoder_bias_hits_joint_pos():
    joints = 22
    obs = torch.zeros(2, 6 + 3 * joints)
    context = torch.zeros(2, joints + 4)
    context[:, 1:1 + joints] = 0.01
    out = apply_encoder_bias(obs, context, joints)
    assert torch.allclose(out[..., 6:6 + joints], torch.full((2, joints), 0.01))
    assert torch.allclose(out[..., :6], torch.zeros(2, 6))
