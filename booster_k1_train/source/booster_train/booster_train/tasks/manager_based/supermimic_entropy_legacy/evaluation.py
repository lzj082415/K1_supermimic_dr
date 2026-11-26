"""Appendix F first-frame, no-noise, no-randomization evaluation for one K1 clip."""
import torch
from . import sim_mdp
from .math_utils import angle


@torch.no_grad()
def evaluate(runner, maximum_steps, app):
    env, task, cfg = runner.env, runner.algorithm.task, runner.cfg
    finished = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    failed = finished.clone()
    episodes_return = torch.zeros(env.num_envs, device=env.device)
    lengths = torch.zeros(env.num_envs, device=env.device)
    errors = dict(root_position=0., root_orientation=0., joint_position=0.)
    count = 0
    for _ in range(maximum_steps):
        if not app.is_running() or finished.all():
            break
        command = env.command_manager.get_term('motion')
        phase = command.time_steps.clone()
        state = sim_mdp.full_state(env)
        action = runner.algorithm.actor(runner.history, task.goal(state, phase))
        _, reward, done, timeout, extras = env.step(action)
        physical = extras['supermimic']['next_state']
        reference = task.reference.at(phase)
        active = ~finished
        n, root = task.n, task.reference.root
        per_step = dict(
            root_position=(physical[:, :3]-reference['p'][:, root]).square().sum(-1),
            root_orientation=angle(physical[:, 3:7], reference['r'][:, root]).square(),
            joint_position=(physical[:, 7:7+n]-reference['q']).square().mean(-1),
        )
        for key in errors:
            errors[key] += per_step[key][active].sum().item()
        count += active.sum().item()
        episodes_return += reward*active
        lengths += active
        failed |= done & active
        finished |= done | timeout
        obs = task.observation(sim_mdp.full_state(env), env.action_manager.action, env._sm_context, noise=False)
        runner.history = torch.cat((runner.history[:, 1:], obs[:, None]), 1)
        runner.history[done | timeout] = obs[done | timeout, None].expand(-1, cfg.history, -1)
    return dict(protocol='Appendix F adapted to K1/PhysX: first-frame, friction=1, no DR/no noise',
                completed=int(finished.sum()), failed=int(failed.sum()), censored=int((~finished).sum()),
                trials=env.num_envs, mean_return=episodes_return.mean().item(),
                mean_length_steps=lengths.mean().item(), mean_length_seconds=lengths.mean().item()*cfg.dt,
                **{f'{key}_rmse': (value/max(count, 1))**.5 for key, value in errors.items()},
                note='Evaluates the clips loaded for this run from their first frames; not a held-out motion split.')


@torch.no_grad()
def play_in_viewer(runner, app, maximum_steps=None, realtime=False):
    """Drive the Kit viewport so the K1 mesh is rendered, and encode an Isaac mp4."""
    import time
    import subprocess
    from pathlib import Path
    import numpy as np
    env, task, cfg = runner.env, runner.algorithm.task, runner.cfg
    env.reset()
    obs = task.observation(sim_mdp.full_state(env), env.action_manager.action, env._sm_context, noise=False)
    runner.history = obs[:, None].expand(-1, cfg.history, -1).contiguous()
    limit = maximum_steps if maximum_steps is not None else 10**9
    visualizer = next((item for item in getattr(env.sim, 'visualizers', [])
                       if getattr(getattr(item, 'cfg', None), 'visualizer_type', None) == 'kit'), None)
    frames_dir = Path(runner.output)/'isaac_frames'
    frames_dir.mkdir(parents=True, exist_ok=True)
    print(f'[INFO] Isaac viewport: playing K1 for up to {limit} steps.', flush=True)
    next_tick = time.perf_counter()
    step = 0
    saved = 0
    from booster_train.tasks.manager_based.supermimic_legacy.ghost import write_reference_ghost
    while app.is_running() and step < limit:
        command = env.command_manager.get_term('motion')
        write_reference_ghost(env)
        action = runner.algorithm.actor(runner.history, task.goal(sim_mdp.full_state(env), command.time_steps))
        _, _, done, timeout, _ = env.step(action)
        obs = task.observation(sim_mdp.full_state(env), env.action_manager.action, env._sm_context, noise=False)
        runner.history = torch.cat((runner.history[:, 1:], obs[:, None]), 1)
        ended = done | timeout
        if ended.any():
            env.reset()
            obs = task.observation(sim_mdp.full_state(env), env.action_manager.action, env._sm_context, noise=False)
            runner.history[ended] = obs[ended, None].expand(-1, cfg.history, -1)
        if visualizer is not None:
            frame = visualizer.render_rgb_array()
            if frame is not None and getattr(frame, 'size', 0) and frame.max() > 0:
                from PIL import Image
                Image.fromarray(np.asarray(frame)[..., :3]).save(frames_dir/f'{saved:05d}.png')
                saved += 1
        if realtime:
            next_tick += cfg.dt
            delay = next_tick - time.perf_counter()
            if delay > 0:
                time.sleep(delay)
            else:
                next_tick = time.perf_counter()
        step += 1
    video = Path(runner.output)/'isaac_k1.mp4'
    if saved:
        subprocess.run(['ffmpeg', '-y', '-framerate', '25', '-i', str(frames_dir/'%05d.png'),
                        '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '18', str(video)],
                       check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        print(f'[INFO] Wrote Isaac viewport video {video} ({saved} frames)', flush=True)
    else:
        print('[INFO] Isaac viewport finished with no captured frames.', flush=True)
    print(f'[INFO] Isaac viewport finished after {step} steps.', flush=True)
