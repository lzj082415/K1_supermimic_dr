"""Offline validation: can a cheap within-rollout proxy predict true rho?

For each of N replay states:
  * main rollout (clean / one Gaussian sample) -> per-step action grads -> proxy
  * two independent noisy rollouts -> true rho

Proxy (no extra rollout, no table):
  coh    = ||mean_t g_t|| / mean_t ||g_t||
  smooth = 1 - mean_t ||g_{t+1}-g_t|| / (||g_t||+eps)
  stable = 1 / (1 + std_t ||g_t|| / (mean_t ||g_t||+eps))
  proxy  = coh * smooth * stable

Run through the Isaac launcher.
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
parser.add_argument('--actor_obs', choices=('rep_state', 'proprio'), default='proprio')
parser.add_argument('--stochastic', action='store_true',
                    help='checkpoint uses a Gaussian actor (sample actions)')
parser.add_argument('--noise', choices=('auto', 'act', 'obs', 'none'), default='auto',
                    help='noise for the two rho rollouts; auto=act for deterministic, none for Gaussian')
parser.add_argument('--sigma', type=float, default=0.1,
                    help='action noise std for deterministic probes')
parser.add_argument('--num_envs', type=int, default=4096)
parser.add_argument('--states', type=int, default=512)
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
    from booster_train.tasks.manager_based.supermimic_aligned.rho_table import (
        estimate_rho, stack_action_grads,
    )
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
    cfg.rho_table = False
    cfg.stochastic_policy = bool(args.stochastic)
    cfg.action_noise_std = 0.0 if args.stochastic else float(args.sigma)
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

    runner._calibrating = True
    try:
        while runner.replay.count < cfg.replay_steps:
            runner.collect()
    finally:
        runner._calibrating = False

    seeds = runner.replay.sample_seeds(int(args.states), runner.device)
    state, context = seeds['state'], seeds['context']
    phase, previous = seeds['phase'], seeds['prev_action']

    noise = args.noise
    if noise == 'auto':
        noise = 'none' if args.stochastic else 'act'
    sigma = float(args.sigma)
    if not args.stochastic and sigma <= 0:
        raise ValueError('deterministic probe requires --sigma > 0')

    main = runner.learner.rollout_grads(
        state, context, phase, previous, noise='none', sigma=0.0)
    g1 = runner.learner.rollout_grads(
        state, context, phase, previous, noise=noise, sigma=sigma)
    g2 = runner.learner.rollout_grads(
        state, context, phase, previous, noise=noise, sigma=sigma)

    rho = estimate_rho(
        stack_action_grads([g.detach() for g in g1]),
        stack_action_grads([g.detach() for g in g2]))

    # ---- cheap within-rollout proxy ----
    steps = torch.stack([g.detach().flatten(1) for g in main], 0)  # H,B,A
    magnitudes = steps.norm(dim=-1)                              # H,B
    mean_mag = magnitudes.mean(0).clamp_min(1e-12)
    mean_grad = steps.mean(0)
    coh = (mean_grad.norm(dim=-1) / mean_mag).clamp(0.0, 1.0)

    if steps.shape[0] > 1:
        jump = (steps[1:] - steps[:-1]).norm(dim=-1) / magnitudes[:-1].clamp_min(1e-12)
        smooth = (1.0 - jump.mean(0)).clamp(0.0, 1.0)
    else:
        smooth = torch.ones_like(coh)

    cv = magnitudes.std(0, unbiased=False) / mean_mag
    stable = 1.0 / (1.0 + cv)
    proxy = (coh * smooth * stable).clamp(0.0, 1.0)

    G_main = grad_norm([g.detach() for g in main])
    G_true = grad_norm([g.detach() for g in g1])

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

    # descriptive R2 of rho ~ proxy / log G
    def r2(x, y):
        x = x.double(); y = y.double()
        xm, ym = x - x.mean(), y - y.mean()
        denom = xm.square().sum().clamp_min(1e-12)
        slope = (xm * ym).sum() / denom
        resid = ym - slope * xm
        ss = ym.square().sum().clamp_min(1e-12)
        return float(1.0 - resid.square().sum() / ss)

    r2_proxy = r2(proxy, rho)
    r2_logg = r2(torch.log(G_main.clamp_min(1e-12)), rho)
    r2_coh = r2(coh, rho)
    r2_smooth = r2(smooth, rho)
    r2_stable = r2(stable, rho)

    np.savez(output / 'proxy_states.npz',
             state=state.cpu().numpy(), context=context.cpu().numpy(),
             phase=phase.cpu().numpy(), prev_action=previous.cpu().numpy(),
             rho=rho.cpu().numpy(), proxy=proxy.cpu().numpy(),
             coh=coh.cpu().numpy(), smooth=smooth.cpu().numpy(),
             stable=stable.cpu().numpy(), G_main=G_main.cpu().numpy(),
             G_true=G_true.cpu().numpy(), value=value.cpu().numpy(),
             root_err=root_err.cpu().numpy(), ori_err=ori_err.cpu().numpy(),
             joint_err=joint_err.cpu().numpy(), clip_idx=clip_idx.cpu().numpy())

    summary = {
        'created': datetime.now().isoformat(),
        'checkpoint': str(args.checkpoint.resolve()),
        'motion_dir': str(args.motion_dir.resolve()),
        'actor_obs': cfg.actor_obs,
        'stochastic': bool(args.stochastic),
        'states': int(args.states),
        'noise': noise,
        'sigma': float(sigma),
        'seed': int(args.seed),
        'config': asdict(cfg),
        'rho_mean': float(rho.mean()),
        'rho_p10': float(rho.quantile(0.10)),
        'rho_p50': float(rho.median()),
        'rho_p90': float(rho.quantile(0.90)),
        'proxy_mean': float(proxy.mean()),
        'proxy_p10': float(proxy.quantile(0.10)),
        'proxy_p50': float(proxy.median()),
        'proxy_p90': float(proxy.quantile(0.90)),
        'coh_mean': float(coh.mean()),
        'smooth_mean': float(smooth.mean()),
        'stable_mean': float(stable.mean()),
        'G_main_median': float(G_main.median()),
        'G_true_median': float(G_true.median()),
        'r2_rho_proxy': r2_proxy,
        'r2_rho_logG': r2_logg,
        'r2_rho_coh': r2_coh,
        'r2_rho_smooth': r2_smooth,
        'r2_rho_stable': r2_stable,
        'proxy_passes_r2_0.5': bool(r2_proxy >= 0.5),
        'clip_names': runner.reference.clip_names,
    }
    (output / 'proxy_summary.json').write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f'[INFO] saved {output / "proxy_states.npz"}', flush=True)
finally:
    if 'runner' in locals():
        runner.close()
    if 'env' in locals():
        env.close()
    app.close()
