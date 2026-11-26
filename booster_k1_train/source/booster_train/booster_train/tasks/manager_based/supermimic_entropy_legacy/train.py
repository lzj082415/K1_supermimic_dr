"""Standalone local entry point. AppLauncher MUST precede task imports.

Use this file's absolute path; no PPO runner or Hydra overrides are involved.
"""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
from pathlib import Path
import signal


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num_envs', type=int)
    parser.add_argument('--iterations', type=int)
    parser.add_argument('--save_interval', type=int)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--checkpoint', type=Path)
    parser.add_argument('--entropy_alpha', type=float, default=0.)
    parser.add_argument('--deterministic_policy', action='store_true', help='Matched no-entropy baseline in this package')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--play', action='store_true')
    parser.add_argument('--play_steps', type=int, default=1000)
    parser.add_argument('--compile_mode', choices=('default', 'reduce-overhead', 'max-autotune-no-cudagraphs', 'off'))
    parser.add_argument('--imagination_microbatch', type=int)
    parser.add_argument('--imagination_batch_size', type=int)
    parser.add_argument('--model_batch_size', type=int)
    parser.add_argument('--task', default='Booster-K1-Fight001-SuperMimicEntropyLegacy-v0')
    parser.add_argument('--motion_dir', type=Path)
    parser.add_argument('--motion_files', nargs='+')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.play and args.checkpoint is None:
        parser.error('--play requires a SuperMimic --checkpoint')
    if args.play and getattr(args, 'visualizer', None) is None:
        args.visualizer = ['kit']
    if args.play:
        args.enable_cameras = True
        if not getattr(args, 'experience', None):
            args.experience = 'isaaclab.python.rendering.kit'
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    # Kit's supported fast shutdown exits natively with code 0. The lightweight
    # supervisor below maps the durable status.json to the correct exit status.
    # Disabling fast shutdown causes a native teardown SIGSEGV in this Kit build.
    app = AppLauncher(args).app
    signal.signal(signal.SIGINT, signal.default_int_handler)
    env = runner = None
    exit_code = 0
    status = dict(state='initializing', started=datetime.now().isoformat())
    def write_status(**items):
        status.update(items)
        temp = output/'status.tmp'
        temp.write_text(json.dumps(status, indent=2, ensure_ascii=False))
        temp.replace(output/'status.json')
    write_status()
    try:
        import torch
        import gymnasium as gym
        import booster_train.tasks
        from isaaclab_tasks.utils import load_cfg_from_registry
        from isaaclab.utils.io import dump_yaml
        from booster_train.tasks.manager_based.supermimic_entropy_legacy.runner import SuperMimicRunner
        from booster_train.tasks.manager_based.supermimic_entropy_legacy import sim_mdp
        task_id = args.task
        cfg = load_cfg_from_registry(task_id, 'supermimic_cfg_entry_point')
        env_cfg = load_cfg_from_registry(task_id, 'env_cfg_entry_point')
        if args.smoke:
            cfg.smoke()
        if args.play and args.num_envs is None:
            cfg.num_envs = 1
        for key in ('num_envs', 'iterations', 'save_interval'):
            if getattr(args, key) is not None:
                setattr(cfg, key, getattr(args, key))
        if args.compile_mode is not None:
            cfg.compile_mode = None if args.compile_mode == 'off' else args.compile_mode
        if args.imagination_microbatch is not None:
            cfg.imagination_microbatch = args.imagination_microbatch
        if args.imagination_batch_size is not None:
            cfg.imagination_batch_size = args.imagination_batch_size
        if args.model_batch_size is not None:
            cfg.model_batch_size = args.model_batch_size
        cfg.entropy_alpha = args.entropy_alpha
        cfg.stochastic_policy = not args.deterministic_policy
        cfg.action_noise_std = 0. if cfg.stochastic_policy else .1
        if not cfg.stochastic_policy:
            cfg.entropy_alpha = 0.
        cfg.seed = args.seed
        cfg.validate()
        torch.manual_seed(cfg.seed)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        env_cfg.scene.num_envs = cfg.num_envs
        env_cfg.seed = cfg.seed
        env_cfg.actions.joint_pos.noise_std = cfg.action_noise_std
        if args.motion_files:
            env_cfg.commands.motion.motion_files = [str(Path(p).resolve()) for p in args.motion_files]
            env_cfg.commands.motion.motion_file = env_cfg.commands.motion.motion_files[0]
        elif args.motion_dir is not None:
            env_cfg.commands.motion.motion_files = None
            env_cfg.commands.motion.motion_dir = str(args.motion_dir.resolve())
            env_cfg.commands.motion.motion_file = env_cfg.commands.motion.motion_dir
        if args.play:
            # Appendix F: first frame, friction=1, no DR/no sensor noise.
            env_cfg.evaluation = True
            env_cfg.commands.motion.play = True
            env_cfg.episode_length_s = 1e5
            env_cfg.sim.physics.enable_enhanced_determinism = True
            from isaaclab_visualizers.kit import KitVisualizerCfg
            from booster_train.tasks.manager_based.supermimic_legacy.ghost import attach_reference_ghost
            env_cfg.sim.visualizer_cfgs = [
                KitVisualizerCfg(eye=(2.4, -2.8, 1.4), lookat=(0.0, 0.0, 0.75), origin_type='env',
                                 window_width=1280, window_height=720),
            ]
            attach_reference_ghost(env_cfg)
        if args.device:
            env_cfg.sim.device = args.device
        fraction = float(__import__('os').environ.get('SUPERMIMIC_GPU_FRACTION', '0') or 0)
        if fraction > 0:
            torch.cuda.set_per_process_memory_fraction(fraction, env_cfg.sim.device)
        env_cfg.sim.log_dir = str(output/'sim')
        env = gym.make(task_id, cfg=env_cfg).unwrapped
        if abs(env.step_dt-cfg.dt) > 1e-9:
            raise ValueError('Dynamics integration dt must match the 50 Hz physical control step')
        env.reset(seed=cfg.seed)
        env.backend().configure(cfg)
        # Reset writes poses to PhysX; update link transforms before the FK audit.
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.scene.update(env.step_dt)
        # PhysX's child-link velocity cache is not rebuilt by forward() alone
        # after a COM/reset write. Audit an actual physics step, then reset again
        # so training/evaluation still starts at the selected reference frame.
        env.sim.step(render=False)
        env.scene.update(env.physics_dt)
        fk = env.check_kinematics()
        env.reset(seed=cfg.seed)
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.scene.update(env.step_dt)
        (output/'kinematics_audit.json').write_text(json.dumps(fk, indent=2))
        from booster_train.tasks.manager_based.supermimic_entropy_legacy.validation import context_audit, terminal_transition_audit
        audit = {'context': context_audit(env)}
        if args.smoke and not args.play:
            audit['terminal_transition'] = terminal_transition_audit(env)
            env.reset(seed=cfg.seed)
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(env.step_dt)
        (output/'transition_audit.json').write_text(json.dumps(audit, indent=2))
        dump_yaml(str(output/'env.yaml'), env_cfg)
        (output/'agent.json').write_text(json.dumps(asdict(cfg), indent=2))
        runner = SuperMimicRunner(env, cfg, output)
        if args.checkpoint:
            runner.load(args.checkpoint, for_play=args.play)
        write_status(state='running', num_envs=cfg.num_envs, iterations=cfg.iterations, smoke=args.smoke,
                     iteration_unit='vector simulator steps', updates=runner.algorithm.updates)
        if args.play:
            from booster_train.tasks.manager_based.supermimic_entropy_legacy.evaluation import evaluate, play_in_viewer
            show_kit = 'kit' in (getattr(args, 'visualizer', None) or [])
            with torch.inference_mode():
                report = evaluate(runner, args.play_steps, app)
            (output/'evaluation.json').write_text(json.dumps(report, indent=2))
            print(json.dumps(report, indent=2), flush=True)
            if show_kit:
                with torch.inference_mode():
                    play_in_viewer(runner, app, maximum_steps=min(args.play_steps, 360), realtime=False)
        else:
            runner.learn(lambda row: write_status(iteration=row['iteration'], updates=row['updates'], latest_metrics=row))
        write_status(state='complete')
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if runner is not None:
            runner.save('model_interrupt.pt')
        write_status(state='stopped_by_user')
        print(f'Ctrl+C: checkpoint saved under {output}', flush=True)
        exit_code = 130
    except BaseException as exc:
        import traceback
        traceback.print_exc()
        write_status(state='failed', error=repr(exc))
        exit_code = 1
    finally:
        if runner is not None:
            runner.close()
        if env is not None:
            env.close()
        app.close()
    if exit_code:
        raise SystemExit(exit_code)


def supervise():
    """Forward Ctrl+C to our own worker, preserve status across Kit's native exit."""
    import os
    import subprocess
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        return subprocess.call([sys.executable, __file__, '--_worker', *sys.argv[1:]])
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output', type=Path, required=True)
    args, _ = parser.parse_known_args()
    worker = subprocess.Popen([sys.executable, __file__, '--_worker', *sys.argv[1:]], start_new_session=True)
    requested_signal = None
    def stop_on_term(signum, frame):
        nonlocal requested_signal
        requested_signal = signum
        raise KeyboardInterrupt
    signal.signal(signal.SIGTERM, stop_on_term)
    try:
        try:
            code = worker.wait()
        except KeyboardInterrupt:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
            if worker.poll() is None:
                os.killpg(worker.pid, signal.SIGINT)
            code = worker.wait()
    finally:
        if worker.poll() is None:
            os.killpg(worker.pid, signal.SIGTERM)
            worker.wait()
    if code != 0:
        return code if code > 0 else 128-code
    status_file = args.output.resolve()/'status.json'
    status = json.loads(status_file.read_text()) if status_file.exists() else {}
    if requested_signal is not None and status.get('state') == 'stopped_by_user':
        return 128+requested_signal
    return {'complete': 0, 'stopped_by_user': 130, 'failed': 1}.get(status.get('state'), 1)


if __name__ == '__main__':
    import sys
    if '--_worker' in sys.argv:
        sys.argv.remove('--_worker')
        main()
    else:
        raise SystemExit(supervise())
