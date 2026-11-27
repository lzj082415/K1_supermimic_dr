"""Offline rho check: is per-rollout repeatability more than gradient norm?

No training.  Loads one checkpoint, fills the replay buffer, samples states,
runs two independent noisy rollouts per state, and saves G / rho / V /
tracking errors.  This is the cheap first stage of the L2-B check; the
simulator-trust stage is separate.

Run through the Isaac launcher, e.g.:

  run_isaacsim_python.sh offline_rho.py \
    --checkpoint .../h_15k/model_final.pt \
    --motion_dir .../k1_cmu_lafan1_accad_50hz_train \
    --states 512 --noise act --sigma 0.05 --output .../offline_rho_h15
"""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path

import torch

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument('--checkpoint', type=Path, required=True)
parser.add_argument('--motion_dir', type=Path, required=True)
parser.add_argument('--output', type=Path, required=True)
parser.add_argument('--task', default='Booster-K1-MultiMotion-SuperMimicAligned-v0')
parser.add_argument('--actor_obs', choices=('rep_state', 'proprio'), default='rep_state')
parser.add_argument('--num_envs', type=int, default=4096)
parser.add_argument('--states', type=int, default=512)
parser.add_argument('--noise', choices=('act', 'obs', 'none'), default='act')
parser.add_argument('--sigma', type=float, default=0.05)
parser.add_argument('--seed', type=int, default=42)
parser.add_argument('--compile_mode', choices=('off', 'default', 'reduce-overhead'), default='default')
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

app = AppLauncher(args).app
output = args.output.resolve()
output.mkdir(parents=True, exist_ok=True)

try:
    import gymnasium as gym
    import numpy as np
    import booster_train.tasks
    from isaaclab_tasks.utils import load_cfg_from_registry
    from booster_train.tasks.manager_based.supermimic_aligned.runner import AlignedRunner
    from booster_train.tasks.manager_based.supermimic_aligned.cap import grad_norm
    from booster_train.tasks.manager_based.supermimic_aligned.representation import (
        aux_state, goals_from_reference, represent,
    )
    from booster_train.tasks.manager_based.supermimic_legacy.math_utils import angle

    cfg = load_cfg_from_registry(args.task, 'supermimic_cfg_entry_point')
    env_cfg = load_cfg_from_registry(args.task, 'env_cfg_entry_point')
    cfg.seed = args.seed
    cfg.num_envs = args.num_envs
    cfg.actor_obs = args.actor_obs
    cfg.actuator_delay_steps = (0, 0)
    cfg.cap_mode = 'off'
    cfg.compile_mode = None if args.compile_mode == 'off' else args.compile_mode
    cfg.validate()

    env_cfg.scene.num_envs = cfg.num_envs
    env_cfg.seed = cfg.seed
    env_cfg.actions.joint_pos.noise_std = 0.
    env_cfg.commands.motion.motion_files = None
    env_cfg.commands.motion.motion_dir = str(args.motion_dir.resolve())
    env_cfg.commands.motion.motion_file = str(args.motion_dir.resolve())
    if getattr(args, 'device', None):
        env_cfg.sim.device = args.device
    env_cfg.sim.log_dir = str(output / 'sim')

    env = gym.make(args.task, cfg=env_cfg).unwrapped
    env.reset(seed=cfg.seed)
    env.scene.write_data_to_sim()
    env.sim.forward()
    env.scene.update(env.step_dt)

    runner = AlignedRunner(env, cfg, output)
    runner.load(args.checkpoint.resolve())
    runner.actor.eval()
    runner.dynamics.eval()

    # Fill replay without changing the actor's normalization buffers.
    runner._calibrating = True
    try:
        while runner.replay.count < cfg.replay_steps:
            runner.collect()
    finally:
        runner._calibrating = False

    seeds = runner.replay.sample_seeds(int(args.states), runner.device)
    state, context = seeds['state'], seeds['context']
    phase, previous = seeds['phase'], seeds['prev_action']

    g1 = runner.learner.rollout_grads(state, context, phase, previous, noise=args.noise, sigma=args.sigma)
    g2 = runner.learner.rollout_grads(state, context, phase, previous, noise=args.noise, sigma=args.sigma)

    G1, G2 = grad_norm(g1), grad_norm(g2)
    dot = sum((a * b).sum(-1) for a, b in zip(g1, g2))
    mu_sq = sum((0.5 * (a + b)).square().sum(-1) for a, b in zip(g1, g2))
    diff_sq = sum((a - b).square().sum(-1) for a, b in zip(g1, g2))
    noise_sq = 0.5 * diff_sq
    signal_sq = (mu_sq - 0.5 * noise_sq).clamp_min(0.0)
    rho = signal_sq / (signal_sq + noise_sq + 1e-8)

    aux, rep = aux_state(state), represent(state)
    world_goal, _ = goals_from_reference(
        runner.reference, phase, aux[..., :3], aux[..., 3:7],
        cfg.goal_frames, cfg.goal_stride)
    value = runner.critic(runner.learner._critic_features(rep, world_goal, context)).detach()

    frame = runner.reference.at(phase)
    root = runner.reference.root
    joints = int(runner.env.scene['robot'].num_joints)
    root_err = (state[:, :3] - frame['p'][:, root]).norm(dim=-1)
    ori_err = angle(state[:, 3:7], frame['r'][:, root])
    joint_err = (state[:, 7:7 + joints] - frame['q']).norm(dim=-1)
    clip_idx = runner.reference.frame_clip[phase.long()]

    G = 0.5 * (G1 + G2)
    median = G.median().clamp_min(1e-12)
    x = torch.log(G.clamp_min(1e-12))
    xm, ym = x - x.mean(), rho - rho.mean()
    r2 = float(1 - (ym - (xm * ym).sum() / xm.square().sum().clamp_min(1e-12) * xm).square().sum()
               / ym.square().sum().clamp_min(1e-12))

    np.savez(output / 'rho_states.npz',
             state=state.cpu().numpy(), context=context.cpu().numpy(),
             phase=phase.cpu().numpy(), prev_action=previous.cpu().numpy(),
             G1=G1.cpu().numpy(), G2=G2.cpu().numpy(), G=G.cpu().numpy(),
             dot=dot.cpu().numpy(), rho=rho.cpu().numpy(), value=value.cpu().numpy(),
             root_err=root_err.cpu().numpy(), ori_err=ori_err.cpu().numpy(),
             joint_err=joint_err.cpu().numpy(), clip_idx=clip_idx.cpu().numpy())

    summary = {
        'created': datetime.now().isoformat(),
        'checkpoint': str(args.checkpoint.resolve()),
        'motion_dir': str(args.motion_dir.resolve()),
        'actor_obs': cfg.actor_obs,
        'states': int(args.states),
        'noise': args.noise,
        'sigma': float(args.sigma),
        'seed': int(args.seed),
        'config': asdict(cfg),
        'G_median': float(median),
        'G_p99': float(G.quantile(0.99)),
        'G_max_over_median': float(G.max() / median),
        'hard_cap_binding_k10': float((G > 10 * median).float().mean()),
        'rho_mean': float(rho.mean()),
        'rho_p10': float(rho.quantile(0.10)),
        'rho_p50': float(rho.median()),
        'rho_p90': float(rho.quantile(0.90)),
        'rho_vs_logG_r2': r2,
        'value_mean': float(value.mean()),
        'root_err_mean': float(root_err.mean()),
        'ori_err_mean': float(ori_err.mean()),
        'joint_err_mean': float(joint_err.mean()),
        'clip_names': runner.reference.clip_names,
    }
    (output / 'rho_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f'[INFO] saved {output / "rho_states.npz"}', flush=True)
finally:
    if 'runner' in locals():
        runner.close()
    if 'env' in locals():
        env.close()
    app.close()
