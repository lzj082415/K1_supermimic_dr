"""Paired full-clip PhysX evaluation of the archive and offline or online arms."""

import argparse
import json
import math
from pathlib import Path
import traceback

import torch

from collect import save, tensor
from finetune import ARMS, Observation, build_actor, create_env, sha256, write_json
from fit import load

BASELINE = 'archived_actor'


def mean(value):
    return value.float().mean().item() if value.numel() else None


def paired_comparison(a, b, common, seed):
    # Pair by clip/DR across actors. A clip contributes once to the bootstrap.
    delta = (b['normalized_full_return'] - a['normalized_full_return']).cpu()
    rng = torch.Generator().manual_seed(seed)
    sample = torch.randint(len(delta), (4000, len(delta)), generator=rng)
    lo, hi = delta[sample].mean(1).quantile(torch.tensor([0.025, 0.975])).tolist()
    return dict(normalized_full_return_delta=mean(delta), return_delta_ci95=[lo, hi],
                falls_only_first=int((a['fell'] & ~b['fell']).sum()),
                falls_only_second=int((b['fell'] & ~a['fell']).sum()),
                recovery_rate_delta=mean(b['recovered'][common].float() - a['recovered'][common].float())
                if common is not None else None)


def matched_reset(env, frames, seed):
    command = env.command_manager.get_term('motion')
    sampler = command.return_sampler
    original = sampler.sample

    def fixed_start(count):
        if count != len(frames):
            raise RuntimeError('Expected a full parallel reset for matched starts')
        return frames

    sampler.sample = fixed_start
    try:
        env.reset(seed=seed)
    finally:
        # Restore the class method; later autorestarts are ignored by scoring.
        del sampler.sample
        if sampler.sample != original:
            raise RuntimeError('Did not restore original reference sampling')
    command.time_steps.copy_(frames)
    robot = env.scene['robot']
    robot.set_joint_position_target_index(target=tensor(robot.data.joint_pos).clone())
    env.sim.forward()
    env.scene.update(env.step_dt)
    for actuator in robot.actuators.values():
        for key in ('positions', 'velocities', 'efforts'):
            getattr(actuator, key + '_delay_buffer').reset()
        if not torch.equal(actuator.positions_delay_buffer.time_lags.long(), env._sm_context[:, -1].long()):
            raise RuntimeError('Actuator and DR context have mismatched delay')
    if not torch.equal(command.time_steps, frames):
        raise RuntimeError('Clip evaluation did not begin at the prescribed reference frame')


def select_cohort(obs, data_dir, meta, args):
    _, data = load(data_dir / 'transitions.pt')
    pulse_meta, pulses = load(data_dir / 'pulses.pt')
    if pulse_meta['checkpoint_sha256'] != meta['checkpoint_sha256']:
        raise ValueError('Pulse data belong to a different archive')
    ref = obs.ref
    used = ref.frame_clip[torch.cat((data['phase'].flatten(), pulses['phase'])).to(ref.q.device)].unique()
    reserved = torch.ones(ref.num_clips, dtype=torch.bool, device=ref.q.device)
    reserved[used] = False
    needed = args.push_tick + args.recovery_ticks + 2
    enough = (ref.clip_len >= needed) & (ref.clip_len <= args.max_clip_ticks)
    # Some retargeted clips have a first-frame finite-difference spike (e.g.
    # 18 m/s); exact state resets then inject an unrelated launch impulse.
    # This gate uses only the reference, never any actor's evaluation outcome.
    offsets = torch.arange(args.max_start_trim + 1, device=ref.q.device)
    frames = (ref.clip_start[:, None] + offsets).minimum(ref.clip_last[:, None])
    speed = ref.v[frames, ref.root].norm(dim=-1)
    omega = ref.w[frames, ref.root].norm(dim=-1)
    plausible = ((speed <= args.max_start_speed) & (omega <= args.max_start_omega)
                 & (ref.clip_len[:, None] - offsets >= needed))
    trim = torch.where(plausible, offsets, args.max_start_trim + 1).amin(1)
    found = trim <= args.max_start_trim
    candidates = (reserved & enough & found).nonzero().flatten().cpu()
    rng = torch.Generator().manual_seed(args.seed)
    if len(candidates) < args.num_envs:
        raise RuntimeError(f'Only {len(candidates)} unused clips satisfy the length bounds')
    clips = candidates[torch.randperm(len(candidates), generator=rng)[:args.num_envs]].to(ref.q.device)
    angles = 2 * math.pi * torch.rand(len(clips), generator=rng)
    lo, hi = meta['agent']['push_speed_range']
    speed = lo + (hi - lo) * torch.rand(len(clips), generator=rng)
    kicks = torch.stack((angles.cos(), angles.sin()), -1) * speed[:, None]
    return clips, trim[clips], kicks.to(ref.q.device), len(candidates), int((reserved & enough & ~found).sum())


@torch.no_grad()
def trial(env, obs, actor, clips, trim, kicks, args, start):
    from booster_train.tasks.manager_based.supermimic_legacy.math_utils import angle, gravity
    from booster_train.tasks.manager_based.supermimic_legacy.sim_mdp import full_state
    from booster_train.tasks.manager_based.supermimic_legacy.rewards import TrackingRewardCfg

    ref = obs.ref
    first, last = ref.clip_start[clips] + trim, ref.clip_last[clips]
    planned_steps = last - first + 1
    max_reward = TrackingRewardCfg(dt=env.step_dt).max_step_reward
    matched_reset(env, first, args.seed)
    init_state, init_context = full_state(env), env._sm_context.clone()
    if start is not None:
        torch.testing.assert_close(init_state, start[0], atol=1e-5, rtol=0)
        torch.testing.assert_close(init_context, start[1], atol=0, rtol=0)
    else:
        start = (init_state.clone(), init_context.clone())
    command = env.command_manager.get_term('motion')
    robot = env.scene['robot']
    previous = torch.zeros(len(clips), obs.joints, device=env.device)
    active = torch.ones_like(first, dtype=torch.bool)
    falls, finished, exposed = (torch.zeros_like(active) for _ in range(3))
    count, streak = torch.zeros_like(first), torch.zeros_like(first)
    recovery = torch.full_like(first, -1)
    score, joint_sq, root_sq, rot_sq = (torch.zeros_like(first, dtype=torch.float) for _ in range(4))
    for tick in range(int(planned_steps.max())):
        if kicks is not None and tick == args.push_tick:
            exposed = active.clone()
            ids = exposed.nonzero().flatten()
            if len(ids):
                vel = tensor(robot.data.root_vel_w)[ids].clone()
                vel[:, :2] += kicks[ids]
                robot.write_root_velocity_to_sim_index(root_velocity=vel, env_ids=ids)
        state = full_state(env)
        phase = command.time_steps.clone()
        # Finished lanes still advance in the manager; never score or evaluate
        # their replacement episode against the original clip.
        target_phase = torch.where(active, phase, last)
        _, goal = obs.goals(target_phase, state[:, :7], last)
        frame = obs.sensors(obs.represent(state), previous, env._sm_context)
        action = actor(frame, goal).masked_fill(~active[:, None], 0)
        _, _, done, timeout, extras = env.step(action)
        row = extras['supermimic']
        truth = row['next_state']
        q_sq = (truth[:, 7:7+obs.joints] - ref.q[target_phase]).square().mean(-1)
        p_error = truth[:, :3] - ref.p[target_phase, ref.root]
        r_ref = ref.r[target_phase, ref.root]
        r_error = angle(truth[:, 3:7], r_ref)
        score += torch.where(active, row['reward_terms']['total'], 0)
        count += active.long()
        joint_sq += torch.where(active, q_sq, 0)
        root_sq += torch.where(active, p_error.square().sum(-1), 0)
        rot_sq += torch.where(active, r_error.square(), 0)
        falls |= active & done
        finished |= active & ~done & (phase == last)
        if kicks is not None and args.push_tick <= tick < args.push_tick + args.recovery_ticks:
            tilt_error = (gravity(truth[:, 3:7]) - gravity(r_ref)).norm(dim=-1)
            on_track = ((p_error[:, 2].abs() <= 0.12) & (tilt_error <= 0.30) & (q_sq <= 0.25**2))
            streak = torch.where(exposed & active & ~done & on_track, streak + 1, 0)
            new = (recovery < 0) & (streak >= 10)
            recovery = torch.where(new, tick - args.push_tick + 1, recovery)
        active &= ~(done | timeout | (phase >= last))
        previous = row['action'].masked_fill(~active[:, None], 0)
        if not active.any():
            break
    results = dict(fell=falls, completed=finished, steps=count, exposed=exposed,
                   recovered=(recovery >= 0), recovery_confirmation_ticks=recovery,
                   normalized_full_return=score/(max_reward * planned_steps),
                   joint_rmse_rad=(joint_sq/count.clamp_min(1)).sqrt(),
                   root_position_rmse_m=(root_sq/count.clamp_min(1)).sqrt(),
                   root_orientation_rmse_rad=(rot_sq/count.clamp_min(1)).sqrt())
    if not (falls | finished).all():
        raise RuntimeError('Evaluation stopped before either completing the clip or detecting a fall')
    return {k: v.cpu() for k, v in results.items()}, start


def summarize(results, common, dt):
    recovered = results['recovered']
    return dict(clips=len(recovered), completed=int(results['completed'].sum()), falls=int(results['fell'].sum()),
                fall_rate=mean(results['fell']), normalized_full_return=mean(results['normalized_full_return']),
                clip_mean_joint_rmse_rad=mean(results['joint_rmse_rad']),
                clip_mean_root_position_rmse_m=mean(results['root_position_rmse_m']),
                clip_mean_root_orientation_rmse_rad=mean(results['root_orientation_rmse_rad']),
                push_exposed=int(results['exposed'].sum()) if common is not None else None,
                common_exposed=int(common.sum()) if common is not None else None,
                recovery_rate_common=mean(recovered[common]) if common is not None else None,
                recovery_confirmation_s_common=(
                    mean(dt * results['recovery_confirmation_ticks'][common & recovered])
                    if common is not None else None))


def evaluate(args, pair, archive):
    meta = pair['meta']
    cfg = meta['agent']
    env = create_env(args, cfg, meta, evaluation=True)
    try:
        # Initial throw-away reset pins the friction bucket table; subsequent
        # resets for all six trials then have the same RNG call sequence.
        env.reset(seed=args.seed)
        obs = Observation(env, cfg)
        data_dir = Path(meta['options']['data_dir'])
        clips, trim, kicks, candidates, excluded = select_cohort(obs, data_dir, meta, args)
        print(f'Cohort: {len(clips)} clips from {candidates} candidates, '
              f'{int((trim > 0).sum())} with invalid prefixes trimmed', flush=True)
        actor_configs = pair.get('actor_configs', {})
        actors = {name: build_actor(actor_configs.get(name, cfg), obs.joints, weights, env.device).requires_grad_(False)
                  for name, weights in {BASELINE: archive['actor'], **pair['actors']}.items()}
        arm_names = list(actors.keys())
        pair_order = [(arm_names[i], arm_names[j]) for i in range(len(arm_names)) for j in range(i + 1, len(arm_names))]
        all_results, summary = {}, {}
        start = None
        for profile in ('clean', 'push'):
            runs = {}
            for name, actor in actors.items():
                runs[name], start = trial(env, obs, actor, clips, trim, kicks if profile == 'push' else None, args, start)
                print(f'{profile} {name}: falls={int(runs[name]["fell"].sum())}/{len(clips)} '
                      f'return={mean(runs[name]["normalized_full_return"]):.5f}', flush=True)
            common = torch.stack([x['exposed'] for x in runs.values()]).all(0) if profile == 'push' else None
            summary[profile] = dict(
                arms={name: summarize(results, common, env.step_dt) for name, results in runs.items()},
                paired={f'{a}_to_{b}': paired_comparison(runs[a], runs[b], common, args.seed)
                        for a, b in pair_order})
            all_results[profile] = runs
        names = [obs.ref.clip_names[i] for i in clips.tolist()]
        save(args.output / 'trials.pt', dict(clips=names, starts=clips.cpu(), kicks_m_s=kicks.cpu(),
                                            trimmed_prefix_ticks=trim.cpu(),
                                            init_state=start[0].cpu(), init_context=start[1].cpu(),
                                            by_profile=all_results))
        write_json(args.output / 'report.json', dict(
            checkpoint=pair.get('checkpoints', str(args.pair)), checkpoint_update=pair['update'],
            archive_sha256=meta['checkpoint_sha256'],
            **({'comparison': pair['comparison']} if 'comparison' in pair else {}),
            world_initialization=meta.get('world_initialization', {'mode': 'scratch'}),
            seed=args.seed, clips=len(clips), candidate_unseen_clips=candidates, clip_names=names,
            excluded_start_velocity_clips=excluded, max_start_speed_m_s=args.max_start_speed,
            max_start_omega_rad_s=args.max_start_omega, max_start_trim_ticks=args.max_start_trim,
            trimmed_prefix_ticks=trim.tolist(),
            action_delta_rmse=pair['action_delta_rmse'], push_tick=args.push_tick, dt=env.step_dt,
            observation_noise=False, action_noise=False,
            push_speeds_m_s=cfg['push_speed_range'], delay_steps=cfg['actuator_delay_steps'],
            recovery=dict(ticks=args.recovery_ticks, consecutive=10, height_m=0.12,
                          gravity_vector_l2=0.30, joint_rmse_rad=0.25), profiles=summary))
        print(f'Report: {args.output / "report.json"}', flush=True)
    finally:
        env.close()


def load_online_pair(args):
    """Convert matched online runs (A/B, and optional Gaussian C) to evaluator inputs."""
    archive_path = args.archive.resolve() / 'model_final.pt'
    config = json.loads((archive_path.parent / 'agent.json').read_text())
    digest = sha256(archive_path)
    specs = [
        ('A_vanilla', args.vanilla_checkpoint.resolve(), 'vanilla', False),
        ('B_queue', args.queue_checkpoint.resolve(), 'queue', False),
    ]
    gauss_ckpt = getattr(args, 'gauss_checkpoint', None)
    if gauss_ckpt is not None:
        specs.append(('C_queue_gauss', gauss_ckpt.resolve(), 'queue', True))
    actors, actor_configs, schedules, sources, steps, paths = {}, {}, {}, {}, {}, {}
    shared_keys = ('dt', 'decimation', 'actuator_delay_steps', 'push_speed_range', 'push_interval_s',
                   'friction_range', 'mass_scale_range', 'motor_scale_range', 'com_scale',
                   'actor_obs', 'history_length', 'goal_frames', 'goal_stride', 'latent_dim', 'actor_hidden')
    policy_dist_keys = ('stochastic_policy', 'action_noise_std', 'entropy_alpha',
                        'log_std_min', 'log_std_max', 'log_std_init')
    for arm, path, mode, expect_stochastic in specs:
        run = torch.load(path, weights_only=True, mmap=True, map_location='cpu')
        provenance = run.get('online_study', {})
        if provenance.get('world') != mode:
            raise ValueError(f'{path} does not match the requested online mode')
        if provenance.get('archive_sha256') not in (None, digest):
            raise ValueError(f'{path} does not match the requested archive')
        planned = dict(run['config'])
        if planned.pop('online_world') != mode:
            raise ValueError(f'{path} disagrees with its recorded world-model mode')
        for key in shared_keys:
            if json.dumps(planned[key]) != json.dumps(config[key]):
                raise ValueError(f'{path} differs from the original {key} used for PhysX evaluation')
        if expect_stochastic:
            if not planned.get('stochastic_policy', False):
                raise ValueError(f'{path} must use stochastic_policy=True for the Gaussian C arm')
        else:
            if json.dumps(planned['stochastic_policy']) != json.dumps(config['stochastic_policy']):
                raise ValueError(f'{path} differs from the original stochastic_policy used for PhysX evaluation')
        actors[arm], actor_configs[arm] = run['actor'], dict(planned)
        schedules[arm], sources[arm], steps[arm], paths[arm] = planned, provenance, run['steps'], path
    if len(set(steps.values())) != 1 or schedules['A_vanilla'] != schedules['B_queue']:
        raise ValueError('Compare online checkpoints trained with the same configuration and step budget')
    if 'C_queue_gauss' in schedules:
        # C differs from B solely in the stochastic Gaussian policy parameters.
        b_core = {k: v for k, v in schedules['B_queue'].items() if k not in policy_dist_keys}
        c_core = {k: v for k, v in schedules['C_queue_gauss'].items() if k not in policy_dist_keys}
        if b_core != c_core:
            raise ValueError('Gaussian C checkpoint must match B_queue on all non-policy-distribution settings')
    archive = torch.load(archive_path, weights_only=True, mmap=True, map_location='cpu')
    step = steps['A_vanilla']
    archive_hashes = {p.get('archive_sha256') for p in sources.values()}
    if len(archive_hashes) != 1:
        raise ValueError('Compare online checkpoints from the same initialization mode')
    from_scratch = next(iter(archive_hashes)) is None
    if from_scratch:
        if step <= 0 or any(p.get('archive_step', 0) != 0 for p in sources.values()):
            raise ValueError('From-scratch online checkpoints must have positive steps and archive_step == 0')
        init_mode = 'online_scratch'
        update_steps = step
    else:
        if step <= archive['steps'] or any(p['archive_step'] != archive['steps'] for p in sources.values()):
            raise ValueError('Online checkpoints must have trained past the matching archive step')
        init_mode = 'online_archive'
        update_steps = step - archive['steps']
    data_dir = args.data_dir.resolve()
    collection, _ = load(data_dir / 'transitions.pt')
    if collection['checkpoint_sha256'] != digest or Path(collection['motion_dir']).resolve() != args.motion_dir.resolve():
        raise ValueError('Use evaluation cohort data for the same archive and motion library')
    pair = dict(meta={**collection, 'agent': config, 'motion_dir': str(args.motion_dir.resolve()),
                      'options': {'data_dir': str(data_dir)},
                      'world_initialization': {'mode': init_mode, 'arms': sources}},
                update=update_steps, actors=actors, actor_configs=actor_configs, action_delta_rmse=None,
                checkpoints={arm: str(path) for arm, path in paths.items()},
                comparison=dict(protocol='matched_online', archive_step=0 if from_scratch else archive['steps'],
                                final_step=step,
                                cohort='same_as_offline_evaluation_not_held_out_from_online_training'))
    return pair, archive, archive_path


def main():
    from isaaclab.app import AppLauncher

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--pair', type=Path, help='Offline paired checkpoint')
    online = ('archive', 'motion-dir', 'data-dir', 'vanilla-checkpoint', 'queue-checkpoint')
    for arg in online:
        parser.add_argument('--' + arg, type=Path)
    parser.add_argument('--gauss-checkpoint', type=Path,
                        help='Optional Gaussian queue policy checkpoint (arm C_queue_gauss) for 4-way paired eval')
    parser.add_argument('--num-envs', type=int, default=128)
    parser.add_argument('--seed', type=int, default=7043)
    parser.add_argument('--push-tick', type=int, default=100)
    parser.add_argument('--recovery-ticks', type=int, default=50)
    parser.add_argument('--max-clip-ticks', type=int, default=450)
    parser.add_argument('--max-start-speed', type=float, default=3.0)
    parser.add_argument('--max-start-omega', type=float, default=8.0)
    parser.add_argument('--max-start-trim', type=int, default=4, help='Maximum invalid prefix removed, in control frames')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    args.output = args.output.resolve()
    provided = [getattr(args, field.replace('-', '_')) is not None for field in online]
    if args.pair is not None and not any(provided) and args.gauss_checkpoint is None:
        args.pair = args.pair.resolve()
        pair = torch.load(args.pair, weights_only=True, map_location='cpu')
        original = Path(pair['meta']['archive']).resolve() / 'model_final.pt'
        if set(pair['actors']) != set(ARMS) or sha256(original) != pair['meta']['checkpoint_sha256']:
            parser.error('Paired checkpoint or actor archive does not match')
        archive = torch.load(original, weights_only=True, mmap=True, map_location='cpu')
    elif args.pair is None and all(provided):
        pair, archive, original = load_online_pair(args)
    else:
        parser.error('Supply --pair, or all five online archive, motion, data and checkpoint arguments')
    if args.output == original.parent or original.parent in args.output.parents:
        parser.error('Output must not be in the archive')
    if (args.push_tick < 1 or args.recovery_ticks < 10 or args.num_envs < 2
            or args.max_clip_ticks < args.push_tick + args.recovery_ticks + 2
            or args.max_clip_ticks >= 10/pair['meta']['agent']['dt'] or args.max_start_trim < 0
            or any(not math.isfinite(x) or x <= 0 for x in (args.max_start_speed, args.max_start_omega))):
        parser.error('Invalid cohort lengths or push timing')
    args.output.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(args).app
    exit_code = 0
    try:
        evaluate(args, pair, archive)
    except KeyboardInterrupt:
        exit_code = 130
    except Exception:
        exit_code = 1
        traceback.print_exc()
    finally:
        app.close(exit_code=exit_code)
    if exit_code:
        raise SystemExit(exit_code)


if __name__ == '__main__':
    main()
