"""Standalone entry for aligned SuperMimic + LAFAN1 deploy DR / push."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
import math
from pathlib import Path
import signal


def _apply_actuator_delay(env_cfg, cfg):
    delay_lo, delay_hi = cfg.actuator_delay_steps
    for actuator in env_cfg.scene.robot.actuators.values():
        if hasattr(actuator, 'min_delay'):
            actuator.min_delay = int(delay_lo)
            actuator.max_delay = int(delay_hi)


def _apply_push_and_dr(env_cfg, cfg):
    env_cfg.events.push_trunk.interval_range_s = tuple(cfg.push_interval_s)
    env_cfg.events.push_trunk.params['speed_range'] = tuple(cfg.push_speed_range)
    params = env_cfg.events.context.params
    params['friction_range'] = tuple(cfg.friction_range)
    params['mass_scale_range'] = tuple(cfg.mass_scale_range)
    params['com_scale'] = float(cfg.com_scale)
    params['motor_scale_range'] = tuple(cfg.motor_scale_range)


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num_envs', type=int)
    parser.add_argument('--iterations', type=int)
    parser.add_argument('--save_interval', type=int)
    parser.add_argument('--seed', type=int)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--task', default='Booster-K1-MultiMotion-SuperMimicDr-v0')
    parser.add_argument('--motion_dir', type=Path)
    parser.add_argument('--motion_files', nargs='+')
    parser.add_argument('--actuator_delay_steps', type=int, nargs=2, metavar=('LO', 'HI'),
                        help='Physics-step actuator delay range (5 ms each). Default from cfg.')
    parser.add_argument('--friction_range', type=float, nargs=2, metavar=('LO', 'HI'),
                        help='Foot dynamic friction range for reset DR. Default from cfg (0.5 0.8).')
    parser.add_argument('--motor_scale_range', type=float, nargs=2, metavar=('LO', 'HI'),
                        help='Motor / PD gain scale range for reset DR. Default from cfg.')
    parser.add_argument('--policy_batch_size', type=int,
                        help='Start states per policy update (default 4096; rho_multi uses 512/1024)')
    parser.add_argument('--learning_rate', type=float)
    parser.add_argument('--horizon', type=int,
                        help='Imagined rollout length for the policy update (default from cfg).')
    parser.add_argument('--compile_mode', choices=['none', 'default', 'reduce-overhead', 'max-autotune'])
    # --- cap / repeatability (rho) weighting ---
    parser.add_argument('--cap_mode', choices=['off', 'hard', 'soft'])
    parser.add_argument('--cap_k', type=float)
    parser.add_argument('--rho_table', action='store_true', default=None,
                        help='Enable the value x relative-norm repeatability table')
    parser.add_argument('--no_rho_table', dest='rho_table', action='store_false')
    parser.add_argument('--rho_probe_size', type=int)
    parser.add_argument('--rho_probe_interval', type=int)
    parser.add_argument('--rho_no_value', action='store_true', default=None,
                        help='Drop the critic-value axis: rho becomes 1-D in logG')
    parser.add_argument('--rho_mode', choices=['scale', 'tau'], default=None,
                        help='scale: w = cap * rho_hat; tau: the table sets the cap level')
    parser.add_argument('--rho_multi', action='store_true', default=None,
                        help='Weight grads by measured multi-rollout repeatability (no table)')
    parser.add_argument('--rho_multi_k', type=int, help='Noisy rollouts per start (K >= 2)')
    parser.add_argument('--rho_multi_sigma', type=float, help='Action-noise std used for the probes')
    parser.add_argument('--rho_multi_floor', type=float)
    parser.add_argument('--rho_probe_weighted', action='store_true', default=None,
                        help='Pair each start with --rho_repeats rollouts inside the '
                             'same policy batch: the repeats supply rho and both are '
                             'updated with the same capped weight')
    parser.add_argument('--rho_repeats', type=int,
                        help='Rollouts per start for --rho_probe_weighted (default 2)')
    parser.add_argument('--stochastic_policy', action='store_true', default=None)
    parser.add_argument('--deterministic_policy', dest='stochastic_policy', action='store_false')
    parser.add_argument('--action_noise_std', type=float)
    parser.add_argument('--init_action_std', type=float,
                        help='Initial diagonal Gaussian std; enables stochastic_policy=True, '
                             'sets action_noise_std=0.0 and log_std_init=ln(std).')
    parser.add_argument('--log_std_max', type=float,
                        help='Upper clamp for the actor log-std head.')
    parser.add_argument('--checkpoint', type=Path,
                        help='Resume dynamics/actor/critic/optimizers and step counter from this .pt')
    parser.add_argument('--extra_iterations', type=int,
                        help='If set with --checkpoint, train this many more steps past the ckpt step.')
    parser.add_argument('--archive-config', type=Path, help='Use the archived agent.json as the configuration base.')
    parser.add_argument('--online-world', choices=['vanilla', 'queue'],
                        help='Online DR world model mode (vanilla MLP or explicit action queue) '
                             'with archive-compatible goals and radian encoder bias.')
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.online_world and args.checkpoint is not None and args.extra_iterations is None and args.iterations is None:
        parser.error('--online-world with --checkpoint requires --extra_iterations or --iterations')
    if args.archive_config is not None and not args.archive_config.is_file():
        parser.error(f'--archive-config not found: {args.archive_config}')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    app = AppLauncher(args).app
    signal.signal(signal.SIGINT, signal.default_int_handler)
    env = runner = None
    exit_code = 0
    status = dict(state='initializing', started=datetime.now().isoformat())

    def write_status(**items):
        status.update(items)
        temp = output / 'status.tmp'
        temp.write_text(json.dumps(status, indent=2, ensure_ascii=False))
        temp.replace(output / 'status.json')

    write_status()
    try:
        import torch
        import gymnasium as gym
        import booster_train.tasks
        from isaaclab_tasks.utils import load_cfg_from_registry
        from isaaclab.utils.io import dump_yaml
        from booster_train.tasks.manager_based.supermimic_dr.runner import DrRunner
        cfg = load_cfg_from_registry(args.task, 'supermimic_cfg_entry_point')
        env_cfg = load_cfg_from_registry(args.task, 'env_cfg_entry_point')
        if args.archive_config:
            cfg = type(cfg)(**json.loads(args.archive_config.read_text()))
        if args.online_world:
            cfg.online_world = args.online_world
        if args.smoke:
            widths = cfg.dynamics_hidden, cfg.actor_hidden, cfg.critic_hidden
            cfg.smoke()
            if args.online_world and args.checkpoint is not None:
                # Exercise full checkpoint migration with the short smoke budget.
                cfg.dynamics_hidden, cfg.actor_hidden, cfg.critic_hidden = widths
        for key in ('num_envs', 'iterations', 'save_interval'):
            if getattr(args, key) is not None:
                setattr(cfg, key, getattr(args, key))
        if args.seed is not None:
            cfg.seed = args.seed
        if args.actuator_delay_steps is not None:
            cfg.actuator_delay_steps = tuple(args.actuator_delay_steps)
        if args.friction_range is not None:
            cfg.friction_range = tuple(args.friction_range)
        if args.motor_scale_range is not None:
            cfg.motor_scale_range = tuple(args.motor_scale_range)
        for key in ('policy_batch_size', 'learning_rate', 'compile_mode', 'cap_mode',
                    'cap_k', 'rho_probe_size', 'rho_probe_interval', 'rho_multi',
                    'rho_multi_k', 'rho_multi_sigma', 'rho_multi_floor',
                    'rho_probe_weighted', 'rho_repeats', 'horizon',
                    'stochastic_policy', 'action_noise_std', 'log_std_max', 'rho_table',
                    'rho_no_value', 'rho_mode'):
            value = getattr(args, key)
            if value is not None:
                if key == 'compile_mode' and value == 'none':
                    value = None
                setattr(cfg, key, value)
        if args.init_action_std is not None:
            if args.init_action_std <= 0:
                raise ValueError('init_action_std must be positive')
            # Gaussian policy: sample from N(mean, std^2) with no second execution noise.
            cfg.stochastic_policy = True
            cfg.action_noise_std = 0.0
            cfg.log_std_init = math.log(args.init_action_std)
        checkpoint = args.checkpoint.resolve() if args.checkpoint is not None else None
        if checkpoint is not None and not checkpoint.is_file():
            raise FileNotFoundError(f'checkpoint not found: {checkpoint}')
        extra_iterations = None
        if args.extra_iterations is not None:
            if checkpoint is None:
                raise ValueError('--extra_iterations requires --checkpoint')
            if args.extra_iterations <= 0:
                raise ValueError('extra_iterations must be positive')
            extra_iterations = int(args.extra_iterations)
        cfg.validate()
        torch.manual_seed(cfg.seed)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        env_cfg.scene.num_envs = cfg.num_envs
        env_cfg.seed = cfg.seed
        env_cfg.actions.joint_pos.noise_std = 0.
        _apply_actuator_delay(env_cfg, cfg)
        _apply_push_and_dr(env_cfg, cfg)
        if args.motion_files:
            env_cfg.commands.motion.motion_files = [str(Path(p).resolve()) for p in args.motion_files]
            env_cfg.commands.motion.motion_file = env_cfg.commands.motion.motion_files[0]
        elif args.motion_dir is not None:
            env_cfg.commands.motion.motion_files = None
            env_cfg.commands.motion.motion_dir = str(args.motion_dir.resolve())
            env_cfg.commands.motion.motion_file = env_cfg.commands.motion.motion_dir
        if args.device:
            env_cfg.sim.device = args.device
        env_cfg.sim.log_dir = str(output / 'sim')
        env = gym.make(args.task, cfg=env_cfg).unwrapped
        if abs(env.step_dt - cfg.dt) > 1e-9:
            raise ValueError('Control step must stay at 50 Hz')
        env.reset(seed=cfg.seed)
        env.scene.write_data_to_sim()
        env.sim.forward()
        env.scene.update(env.step_dt)
        dump_yaml(str(output / 'env.yaml'), env_cfg)
        runner_type = DrRunner
        if args.online_world:
            from booster_train.tasks.manager_based.supermimic_dr.online_queue import OnlineDrRunner
            runner_type = OnlineDrRunner
        runner = runner_type(env, cfg, output)
        if checkpoint is not None:
            runner.load(checkpoint)
            if extra_iterations is not None:
                cfg.iterations = runner.steps + extra_iterations
            elif args.iterations is not None:
                cfg.iterations = args.iterations
            if runner.steps >= cfg.iterations:
                raise ValueError(f'checkpoint step {runner.steps} already reached iterations {cfg.iterations}')
        if args.online_world:
            # A larger first layer consumes a different number of random draws
            # during construction. Start matched stochastic streams at collection.
            torch.manual_seed(cfg.seed)
        (output / 'agent.json').write_text(json.dumps(asdict(cfg), indent=2))
        write_status(state='running', num_envs=cfg.num_envs, iterations=cfg.iterations,
                     stochastic=cfg.stochastic_policy,
                     action_noise_std=cfg.action_noise_std,
                     log_std_init=cfg.log_std_init,
                     updates_per_step=cfg.updates_per_vector_step,
                     compile_mode=cfg.compile_mode,
                     cap_mode=cfg.cap_mode, cap_k=cfg.cap_k,
                     actuator_delay_steps=list(cfg.actuator_delay_steps),
                     actor_obs=cfg.actor_obs,
                     observation_noise=cfg.observation_noise,
                     push_interval_s=list(cfg.push_interval_s),
                     friction_range=list(cfg.friction_range),
                     mass_scale_range=list(cfg.mass_scale_range),
                     motor_scale_range=list(cfg.motor_scale_range),
                     resume_from=str(checkpoint) if checkpoint is not None else None,
                     resume_step=runner.steps, **runner._checkpoint_metadata())
        runner.learn(lambda row: write_status(iteration=row['iteration'], updates=row['updates']))
        if hasattr(runner, 'sync_tensorboard'):
            runner.sync_tensorboard()
        write_status(state='complete')
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if runner is not None and (not args.online_world or hasattr(runner, 'online_study')):
            runner.save('model_interrupt.pt')
        write_status(state='stopped_by_user')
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
    import os
    import subprocess
    import sys
    if '--help' in sys.argv or '-h' in sys.argv:
        return subprocess.call([sys.executable, __file__, '--_worker', *sys.argv[1:]])
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--output', type=Path, required=True)
    args, _ = parser.parse_known_args()
    worker = subprocess.Popen([sys.executable, __file__, '--_worker', *sys.argv[1:]], start_new_session=True)
    try:
        try:
            code = worker.wait()
        except KeyboardInterrupt:
            signal.signal(signal.SIGINT, signal.SIG_IGN)
            if worker.poll() is None:
                os.killpg(worker.pid, signal.SIGINT)
            code = worker.wait()
    finally:
        if worker.poll() is None:
            os.killpg(worker.pid, signal.SIGTERM)
            worker.wait()
    if code != 0:
        return code if code > 0 else 128 - code
    status_file = args.output.resolve() / 'status.json'
    status = json.loads(status_file.read_text()) if status_file.exists() else {}
    return {'complete': 0, 'stopped_by_user': 130, 'failed': 1}.get(status.get('state'), 1)


if __name__ == '__main__':
    import sys
    if '--_worker' in sys.argv:
        sys.argv.remove('--_worker')
        main()
    else:
        raise SystemExit(supervise())
