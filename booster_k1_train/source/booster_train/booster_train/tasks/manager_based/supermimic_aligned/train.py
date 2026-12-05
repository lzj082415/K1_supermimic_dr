"""Standalone entry. AppLauncher must run before the task imports."""
import argparse
from dataclasses import asdict
from datetime import datetime
import json
import os
from pathlib import Path
import signal


def _apply_actuator_delay(env_cfg, cfg):
    """Override paper-matched zero delay with physics-step delay (5 ms each)."""
    delay_lo, delay_hi = cfg.actuator_delay_steps
    for actuator in env_cfg.scene.robot.actuators.values():
        if hasattr(actuator, 'min_delay'):
            actuator.min_delay = int(delay_lo)
            actuator.max_delay = int(delay_hi)


def main():
    from isaaclab.app import AppLauncher
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--num_envs', type=int)
    parser.add_argument('--iterations', type=int)
    parser.add_argument('--save_interval', type=int)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--task', default='Booster-K1-MultiMotion-SuperMimicAligned-v0')
    parser.add_argument('--motion_dir', type=Path)
    parser.add_argument('--motion_files', nargs='+')
    parser.add_argument('--init_action_std', type=float,
                        help='Initial diagonal Gaussian std; sets log_std_init = ln(std).')
    parser.add_argument('--log_std_max', type=float,
                        help='Upper clamp for the actor log-std head.')
    parser.add_argument('--actuator_delay_steps', type=int, nargs=2, metavar=('LO', 'HI'),
                        help='Physics-step actuator delay range (5 ms each). Default from cfg.')
    parser.add_argument('--actor_obs', choices=('proprio', 'rep_state'),
                        help='Actor observation; rep_state reproduces the official 11-16 run.')
    parser.add_argument('--checkpoint', type=Path, help='Load weights/optimizers/step from a .pt')
    parser.add_argument('--cap_mode', choices=('off', 'hard', 'soft', 'adaptive'),
                        help='Per-rollout gradient weighting: off | hard cap | soft calibrated cap')
    parser.add_argument('--cap_k', type=float, help='Hard-cap k (default 10)')
    parser.add_argument('--softcap_json', type=Path, help='Calibration JSON produced by --calibrate')
    # --- P1: online adaptive cap constant (cap_mode=adaptive) ---
    parser.add_argument('--adaptive_beta', type=float,
                        help='Fraction of the estimated noise budget the cap may spend (0..1)')
    parser.add_argument('--adaptive_bands', type=int,
                        help='Per-band agreement resolution over G/median (default 8)')
    parser.add_argument('--adaptive_ema', type=float,
                        help='EMA memory of the smoothed gradient used as the "repeat" (default 0.05)')
    parser.add_argument('--adaptive_warmup', type=int,
                        help='Updates to run uncapped before the controller starts (default 20)')
    parser.add_argument('--adaptive_k_min', type=float)
    parser.add_argument('--adaptive_k_max', type=float)
    parser.add_argument('--adaptive_gain', type=float,
                        help='EMA memory of the level (default 0.1 ~ ten updates)')
    parser.add_argument('--adaptive_probe_size', type=int,
                        help='Starts probed each time the controller measures (default 512)')
    parser.add_argument('--adaptive_repeat', type=int,
                        help='Independent rollouts per probed start (default 3)')
    parser.add_argument('--adaptive_probe_every', type=int,
                        help='Measure every N policy updates (default 1)')
    parser.add_argument('--adaptive_decay', type=float,
                        help='EMA memory of the per-band agreement (default 0.7)')
    parser.add_argument('--cap_target_mean', type=float,
                        help='Rescale cap weights to this mean (optional fairness control)')
    parser.add_argument('--calibrate', action='store_true',
                        help='Run offline softcap calibration from --checkpoint and exit')
    parser.add_argument('--calib_states', type=int, default=512)
    parser.add_argument('--calib_noise', choices=('obs', 'act', 'none'), default='obs')
    parser.add_argument('--calib_sigma', type=float, default=0.05)
    parser.add_argument('--calib_output', type=Path)
    parser.add_argument('--compile_mode', choices=('off', 'default', 'reduce-overhead'),
                        help='Override cfg.compile_mode; use off to debug the second pass')
    parser.add_argument('--learning_rate', type=float,
                        help='Override cfg.learning_rate (paper Ours uses 4e-4 = 2x baseline)')
    parser.add_argument('--start_draw', action='store_true',
                        help='Paper §IV-B: draw imagination starts by predicted grad norm')
    parser.add_argument('--model_ranked_reset', action='store_true',
                        help='Paper §IV-C: rank motion bins with WM+critic for resets')
    parser.add_argument('--grad_kf', action='store_true',
                        help='After cap: isotropic Kalman fuse of per-rollout action grads')
    parser.add_argument('--grad_kf_r_min', type=float,
                        help='KF measurement-noise floor (default 1e-6)')
    parser.add_argument('--rho_table', action='store_true',
                        help='Weight actor grads by predicted repeatability ρ̂(V,logG)×cap')
    parser.add_argument('--rho_no_value', action='store_true',
                        help='Drop the critic-value axis: ρ̂ becomes a 1-D function of logG only')
    parser.add_argument('--rho_mode', choices=['scale', 'tau'], default=None,
                        help="scale: w = cap * rho_hat (legacy); tau: the table sets the cap level")
    parser.add_argument('--rho_probe_size', type=int, default=None,
                        help='Probe subset size for ρ (default 512)')
    parser.add_argument('--rho_probe_interval', type=int, default=None,
                        help='Probe every N policy updates (default 1)')
    parser.add_argument('--policy_batch_size', type=int,
                        help='Start states per policy update (default 4096; rho_multi uses 512)')
    parser.add_argument('--rho_multi', action='store_true',
                        help='Cap, drop capped starts, then weight survivors by rho from K noisy rollouts')
    parser.add_argument('--rho_multi_k', type=int, help='Noisy rollouts per surviving start (default 7)')
    parser.add_argument('--rho_multi_sigma', type=float,
                        help='Action noise for the rho probes (default cfg.action_noise_std)')
    parser.add_argument('--rho_multi_floor', type=float, help='Lower clamp on rho (default 0)')
    parser.add_argument('--fixed_horizon', type=int, default=None,
                        help='Log a fixed-horizon normalized return over this many env steps '
                             '(supplementary; does not change Train/episode_norm_return)')
    parser.add_argument('--fixed_horizon_discount', action='store_true',
                        help='Discount the fixed-horizon window like score_clips instead of '
                             'counting every step equally')
    parser.add_argument('--eval', action='store_true',
                        help='Deterministic full-clip evaluation from --checkpoint; no training')
    parser.add_argument('--evo', '--eval_only', dest='eval_only', action='store_true',
                        help='Write one evaluation.json from --checkpoint and exit '
                             '(alias of --eval; --evo is what the arm scripts call)')
    parser.add_argument('--calibrate_adaptive', action='store_true',
                        help='Probe the adaptive cap estimator on --checkpoint and exit')
    parser.add_argument('--calibrate_states', type=int, default=256)
    parser.add_argument('--eval_output', type=Path)
    parser.add_argument('--eval_max_steps', type=int, default=20000)
    AppLauncher.add_app_launcher_args(parser)
    args = parser.parse_args()
    if args.calibrate and args.checkpoint is None:
        parser.error('--calibrate requires --checkpoint')
    if args.evo:
        args.eval = True
    if args.eval and args.calibrate:
        parser.error('--eval and --calibrate are mutually exclusive')
    if args.calibrate_adaptive and args.checkpoint is None:
        parser.error('--calibrate_adaptive requires --checkpoint')
    if args.eval and args.checkpoint is None:
        parser.error('--eval requires --checkpoint')
    if args.eval and not (args.motion_files or args.motion_dir):
        parser.error('--eval requires --motion_files or --motion_dir')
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
        import math
        import torch
        import gymnasium as gym
        import booster_train.tasks
        from isaaclab_tasks.utils import load_cfg_from_registry
        from isaaclab.utils.io import dump_yaml
        from booster_train.tasks.manager_based.supermimic_aligned.runner import AlignedRunner
        cfg = load_cfg_from_registry(args.task, 'supermimic_cfg_entry_point')
        env_cfg = load_cfg_from_registry(args.task, 'env_cfg_entry_point')
        if args.smoke:
            # Enough starts that the cap actually drops some, so the rho path is
            # exercised rather than trivially all-kept.
            cfg.smoke(policy_batch_size=int(os.environ.get('SMOKE_POLICY_BATCH', '64')))
            # smoke() disables compile; keep it on when explicitly requested.
            if args.compile_mode is not None:
                cfg.compile_mode = None if args.compile_mode == 'off' else args.compile_mode
        for key in ('num_envs', 'iterations', 'save_interval'):
            if getattr(args, key) is not None:
                setattr(cfg, key, getattr(args, key))
        cfg.seed = args.seed
        if args.actor_obs is not None:
            cfg.actor_obs = args.actor_obs
        if args.fixed_horizon is not None:
            cfg.fixed_horizon = args.fixed_horizon
        if args.fixed_horizon_discount:
            cfg.fixed_horizon_discount = True
        if args.cap_mode is not None:
            cfg.cap_mode = args.cap_mode
        for key in ('adaptive_beta', 'adaptive_bands', 'adaptive_ema', 'adaptive_warmup',
                    'adaptive_k_min', 'adaptive_k_max', 'adaptive_gain',
                    'adaptive_probe_size', 'adaptive_repeat',
                    'adaptive_probe_every', 'adaptive_decay'):
            if getattr(args, key, None) is not None:
                setattr(cfg, key, getattr(args, key))
        if args.cap_k is not None:
            cfg.cap_k = args.cap_k
        if args.softcap_json is not None:
            cfg.softcap_json = str(args.softcap_json.resolve())
        if args.cap_target_mean is not None:
            cfg.cap_target_mean = args.cap_target_mean
        if args.compile_mode is not None:
            cfg.compile_mode = None if args.compile_mode == 'off' else args.compile_mode
        if args.learning_rate is not None:
            cfg.learning_rate = float(args.learning_rate)
        if args.start_draw:
            cfg.start_draw = True
        if args.model_ranked_reset:
            cfg.model_ranked_reset = True
        if args.grad_kf:
            cfg.grad_kf = True
        if args.grad_kf_r_min is not None:
            cfg.grad_kf_r_min = float(args.grad_kf_r_min)
        if args.rho_table:
            cfg.rho_table = True
        if args.rho_no_value:
            cfg.rho_no_value = True
        if args.rho_mode is not None:
            cfg.rho_mode = args.rho_mode
        if args.rho_probe_size is not None:
            cfg.rho_probe_size = int(args.rho_probe_size)
        if args.rho_probe_interval is not None:
            cfg.rho_probe_interval = int(args.rho_probe_interval)
        if args.policy_batch_size is not None:
            cfg.policy_batch_size = int(args.policy_batch_size)
        if args.rho_multi:
            cfg.rho_multi = True
        if args.rho_multi_k is not None:
            cfg.rho_multi_k = int(args.rho_multi_k)
        if args.rho_multi_sigma is not None:
            cfg.rho_multi_sigma = float(args.rho_multi_sigma)
        if args.rho_multi_floor is not None:
            cfg.rho_multi_floor = float(args.rho_multi_floor)
        if args.log_std_max is not None:
            cfg.log_std_max = args.log_std_max
        if args.init_action_std is not None:
            if args.init_action_std <= 0:
                raise ValueError('init_action_std must be positive')
            # Gaussian policy for ρ probing / exploration; no second execution noise.
            cfg.stochastic_policy = True
            cfg.action_noise_std = 0.0
            cfg.log_std_init = math.log(args.init_action_std)
        if args.actuator_delay_steps is not None:
            cfg.actuator_delay_steps = tuple(args.actuator_delay_steps)
        cfg.validate()
        torch.manual_seed(cfg.seed)
        torch.set_num_threads(2)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        env_cfg.scene.num_envs = cfg.num_envs
        env_cfg.seed = cfg.seed
        env_cfg.actions.joint_pos.noise_std = 0.
        _apply_actuator_delay(env_cfg, cfg)
        if args.motion_files:
            env_cfg.commands.motion.motion_files = [str(Path(p).resolve()) for p in args.motion_files]
            env_cfg.commands.motion.motion_file = env_cfg.commands.motion.motion_files[0]
        elif args.motion_dir is not None:
            env_cfg.commands.motion.motion_files = None
            env_cfg.commands.motion.motion_dir = str(args.motion_dir.resolve())
            env_cfg.commands.motion.motion_file = env_cfg.commands.motion.motion_dir
        if args.eval:
            if args.motion_files:
                eval_clips = len(args.motion_files)
            else:
                eval_clips = len(sorted(Path(args.motion_dir).rglob('*.npz')))
            if eval_clips < 1:
                raise ValueError('no evaluation clips found')
            env_cfg.evaluation = True
            env_cfg.commands.motion.play = True
            env_cfg.episode_length_s = 1e5
            env_cfg.actions.joint_pos.noise_std = 0.
            env_cfg.scene.num_envs = eval_clips
            cfg.num_envs = eval_clips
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
        (output / 'agent.json').write_text(json.dumps(asdict(cfg), indent=2))
        runner = AlignedRunner(env, cfg, output)
        if args.checkpoint is not None:
            if args.eval or args.calibrate or args.calibrate_adaptive:
                runner.load_scorer(args.checkpoint.resolve())
            else:
                runner.load(args.checkpoint.resolve())
        if not args.calibrate and not args.calibrate_adaptive and not args.eval and args.checkpoint is not None:
            if args.iterations is None:
                raise ValueError('training from --checkpoint requires --iterations > checkpoint step')
            if cfg.iterations <= runner.steps:
                raise ValueError(f'--iterations {cfg.iterations} must exceed checkpoint step {runner.steps}')
        write_status(state='running', num_envs=cfg.num_envs, iterations=cfg.iterations,
                     stochastic=cfg.stochastic_policy, updates_per_step=cfg.updates_per_vector_step,
                     compile_mode=cfg.compile_mode, learning_rate=cfg.learning_rate,
                     actuator_delay_steps=list(cfg.actuator_delay_steps),
                     actor_obs=cfg.actor_obs, cap_mode=cfg.cap_mode,
                     start_draw=cfg.start_draw, model_ranked_reset=cfg.model_ranked_reset,
                     grad_kf=cfg.grad_kf, rho_table=cfg.rho_table,
                     resume_from=str(args.checkpoint) if args.checkpoint is not None else None)
        if args.eval:
            report = runner.evaluate(args.eval_max_steps)
            path = args.eval_output.resolve() if args.eval_output is not None else output / 'evaluation.json'
            path.write_text(json.dumps(report, indent=2))
            write_status(state='evaluated', evaluation=report)
        elif args.calibrate_adaptive:
            report = runner.calibrate_adaptive_cap(
                states=args.calibrate_states,
                output=args.eval_output.resolve() if args.eval_output is not None else None)
            write_status(state='calibrated_adaptive', report=report)
        elif args.calibrate:
            curve = runner.calibrate_softcap(
                states=args.calib_states, noise=args.calib_noise, sigma=args.calib_sigma,
                output=args.calib_output.resolve() if args.calib_output is not None else None)
            write_status(state='calibrated', softcap=curve)
        else:
            runner.learn(lambda row: write_status(iteration=row['iteration'], updates=row['updates']))
            write_status(state='complete')
    except KeyboardInterrupt:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if runner is not None:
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
    # calibrated / evaluated are successful non-training exits
    return {
        'complete': 0,
        'calibrated': 0,
        'evaluated': 0,
        'stopped_by_user': 130,
        'failed': 1,
    }.get(status.get('state'), 1)


if __name__ == '__main__':
    import sys
    if '--_worker' in sys.argv:
        sys.argv.remove('--_worker')
        main()
    else:
        raise SystemExit(supervise())
