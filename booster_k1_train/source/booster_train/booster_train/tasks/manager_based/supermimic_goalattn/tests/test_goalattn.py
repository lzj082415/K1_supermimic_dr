"""CPU checks for the goal-frame attention actor. No Isaac Sim."""
import math
import torch
from booster_train.tasks.manager_based.supermimic_goalattn.config import GoalAttnCfg, GoalAttnGaussCfg
from booster_train.tasks.manager_based.supermimic_goalattn.models import (
    GoalAttnActor, reshape_actor_goal,
)


def test_cfg_defaults_and_schedule():
    cfg = GoalAttnCfg()
    cfg.validate()
    assert cfg.actor_obs == 'proprio'
    assert cfg.actuator_delay_steps == (4, 8)
    assert cfg.goal_d_model == 64 and cfg.goal_n_heads == 4
    assert cfg.actor_hidden == (2048, 1024, 512, 256)
    assert abs(cfg.updates_per_vector_step - 0.4) < 1e-12
    gauss = GoalAttnGaussCfg()
    gauss.validate()
    assert gauss.stochastic_policy and gauss.action_noise_std == 0
    assert abs(math.exp(gauss.log_std_init) - 0.2) < 1e-12
    smoke = GoalAttnCfg().smoke()
    smoke.validate()
    assert smoke.goal_d_model == 16 and smoke.goal_n_heads == 2


def test_reshape_actor_goal_frame_major():
    batch, frames, joints = 3, 10, 22
    content = torch.arange(batch * frames * 2 * joints, dtype=torch.float32).reshape(
        batch, frames, 2 * joints)
    ori = torch.arange(batch * frames * 6, dtype=torch.float32).reshape(batch, frames, 6) + 1000
    flat = torch.cat((content.flatten(1), ori.flatten(1)), -1)
    tokens = reshape_actor_goal(flat, frames, joints)
    assert tokens.shape == (batch, frames, 2 * joints + 6)
    assert torch.allclose(tokens[..., :2 * joints], content)
    assert torch.allclose(tokens[..., 2 * joints:], ori)


def test_goal_attn_actor_forward_and_sample():
    joints, frames = 22, 10
    cfg = GoalAttnCfg().smoke()
    actor = GoalAttnActor(
        joints, frames, cfg.goal_d_model, cfg.goal_n_heads, cfg.goal_ff_mult,
        cfg.latent_dim, cfg.actor_hidden, stochastic=False, obs_dim=6 + 3 * joints)
    history = torch.randn(4, 1, 6 + 3 * joints)
    goal = torch.randn(4, frames * (2 * joints + 6))
    mean = actor(history, goal)
    assert mean.shape == (4, joints)
    action, entropy = actor.sample(history, goal)
    assert action.shape == mean.shape and entropy.shape == (4,)
    assert torch.allclose(action, mean)

    gauss = GoalAttnActor(
        joints, frames, cfg.goal_d_model, cfg.goal_n_heads, cfg.goal_ff_mult,
        cfg.latent_dim, cfg.actor_hidden, stochastic=True,
        log_std_init=math.log(0.2), obs_dim=6 + 3 * joints)
    sampled, ent = gauss.sample(history, goal)
    assert sampled.shape == (4, joints) and ent.shape == (4,)
    _, log_std = gauss.distribution(history, goal)
    assert abs(log_std.exp().mean().item() - 0.2) < 0.05


def test_goal_attn_actor_param_count_smaller_than_mlp_encoder_budget():
    """Attention goal path should stay well under a flat 2048 MLP encoder."""
    joints, frames = 22, 10
    goal_dim = frames * (2 * joints + 6)
    actor = GoalAttnActor(
        joints, frames, 64, 4, 2, 32, (2048, 1024, 512, 256), stochastic=False,
        obs_dim=6 + 3 * joints)
    enc = sum(p.numel() for p in actor.encoder.parameters())
    # Flat MLP goal_dim→2048→…→32 is millions of params; keep encoder << 200k.
    assert enc < 200_000, enc
    # Decoder matches aligned width; total still below a full MLP actor (~6.8M).
    total = sum(p.numel() for p in actor.parameters())
    assert total < 4_000_000, total
    assert actor.goal_norm.mean.numel() == goal_dim
