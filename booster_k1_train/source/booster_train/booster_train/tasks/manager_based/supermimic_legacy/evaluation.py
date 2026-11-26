"""Appendix F first-frame, no-noise, no-randomization evaluation for one K1 clip."""
from pathlib import Path
import subprocess
import numpy as np
import torch
from . import sim_mdp
from .math_utils import angle

_SKELETON = (
    ('Trunk', 'Head_2'),
    ('Trunk', 'Left_Hip_Roll'), ('Left_Hip_Roll', 'Left_Shank'), ('Left_Shank', 'left_foot_link'),
    ('Trunk', 'Right_Hip_Roll'), ('Right_Hip_Roll', 'Right_Shank'), ('Right_Shank', 'right_foot_link'),
    ('Trunk', 'Left_Arm_2'), ('Left_Arm_2', 'Left_Arm_3'), ('Left_Arm_3', 'left_hand_link'),
    ('Trunk', 'Right_Arm_2'), ('Right_Arm_2', 'Right_Arm_3'), ('Right_Arm_3', 'right_hand_link'),
)


def write_tracking_video(robot, reference, names, path, fps=25):
    """Overlay tracked vs reference skeletons. Playback is half realtime so a short clip is watchable."""
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    frames_dir = path.parent/'frames'
    frames_dir.mkdir(exist_ok=True)
    index = {name: i for i, name in enumerate(names)}
    edges = [(index[a], index[b]) for a, b in _SKELETON if a in index and b in index]
    points = np.concatenate((robot.reshape(-1, 3), reference.reshape(-1, 3)), 0)
    center = np.nanmedian(points, 0)
    span = max(float(np.nanmax(np.linalg.norm(points-center, axis=-1))), .6)
    for step, (rp, rf) in enumerate(zip(robot, reference)):
        fig = plt.figure(figsize=(7.2, 5.4), dpi=120)
        ax = fig.add_subplot(111, projection='3d')
        ax.scatter(*rf.T, c='#7aa2f7', s=18, depthshade=False, label='reference')
        ax.scatter(*rp.T, c='#f7768e', s=22, depthshade=False, label='policy')
        for i, j in edges:
            ax.plot(*rf[[i, j]].T, color='#7aa2f7', linewidth=1.6, alpha=.85)
            ax.plot(*rp[[i, j]].T, color='#f7768e', linewidth=2.0)
        ax.set_xlim(center[0]-span, center[0]+span)
        ax.set_ylim(center[1]-span, center[1]+span)
        ax.set_zlim(max(center[2]-span, -0.1), center[2]+span)
        ax.view_init(elev=18, azim=-70)
        ax.set_xticks([]); ax.set_yticks([]); ax.set_zticks([])
        ax.legend(loc='upper right', fontsize=8)
        ax.set_title(f'tracking  t={step/50:.2f}s', fontsize=10)
        fig.tight_layout()
        fig.savefig(frames_dir/f'{step:05d}.png')
        plt.close(fig)
    subprocess.run(['ffmpeg', '-y', '-framerate', str(fps), '-i', str(frames_dir/'%05d.png'),
                    '-c:v', 'libx264', '-pix_fmt', 'yuv420p', '-crf', '20', str(path)],
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return path


@torch.no_grad()
def evaluate(runner, maximum_steps, app, write_video=True):
    env, task, cfg = runner.env, runner.algorithm.task, runner.cfg
    finished = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    failed = finished.clone()
    episodes_return = torch.zeros(env.num_envs, device=env.device)
    lengths = torch.zeros(env.num_envs, device=env.device)
    errors = dict(root_position=0., root_orientation=0., joint_position=0.)
    count = 0
    tracked_robot, tracked_ref = [], []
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
        if active[0] and reference['p'].shape[1] > 1:
            bodies = task.kinematics(physical)[0]
            tracked_robot.append(bodies[0].detach().cpu().numpy())
            tracked_ref.append(reference['p'][0].detach().cpu().numpy())
        obs = task.observation(sim_mdp.full_state(env), env.action_manager.action, env._sm_context, noise=False)
        runner.history = torch.cat((runner.history[:, 1:], obs[:, None]), 1)
        runner.history[done | timeout] = obs[done | timeout, None].expand(-1, cfg.history, -1)
    report = dict(protocol='Appendix F adapted to K1/PhysX: first-frame, friction=0.55, no DR/no noise',
                completed=int(finished.sum()), failed=int(failed.sum()), censored=int((~finished).sum()),
                trials=env.num_envs, mean_return=episodes_return.mean().item(),
                mean_length_steps=lengths.mean().item(), mean_length_seconds=lengths.mean().item()*cfg.dt,
                **{f'{key}_rmse': (value/max(count, 1))**.5 for key, value in errors.items()},
                note='Evaluates the clips loaded for this run from their first frames; not a held-out motion split.')
    if tracked_robot and write_video:
        video = runner.output/'tracking.mp4'
        write_tracking_video(np.stack(tracked_robot), np.stack(tracked_ref),
                             env.command_manager.get_term('motion').cfg.body_names, video)
        report['video'] = str(video)
        print(f'[INFO] Wrote tracking video {video}', flush=True)
    return report


@torch.no_grad()
def play_in_viewer(runner, app, maximum_steps=None, realtime=False):
    """Drive the Kit viewport so the K1 mesh is rendered, and encode an Isaac mp4."""
    import time
    import subprocess
    from pathlib import Path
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
