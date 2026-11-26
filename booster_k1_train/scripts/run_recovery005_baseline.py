#!/usr/bin/env python3
"""Fixed 5 cm PPO, 1000-update videos, >=10 hours of training processes.

Run under a user systemd service. Each block is evaluated before the next one;
no target promotion occurs, even when the numerical gate passes.
"""
import argparse
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import time

from run_strict_standing_long_jump_curriculum import ROOT, PYTHON, environment, sha256

EXPERIMENT = 'standing_jump_005_recovery'
TASK = 'Booster-K1-StandingJump-Recovery005-v0'
EVAL_TASK = 'Booster-K1-StandingJump-Recovery005-Eval-v0'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--min_training_hours', type=float, default=10.0)
    parser.add_argument('--num_envs', type=int, default=4096)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--episodes', type=int, default=100)
    args = parser.parse_args()
    if args.min_training_hours < 10:
        raise ValueError('This experiment requires at least 10 training hours')
    output = args.output.resolve()
    output.mkdir(parents=True, exist_ok=True)
    status_path = output / 'status.json'
    if status_path.exists():
        raise RuntimeError('Output already has a run; use a new output to avoid overwriting')
    env = environment()
    numpy_runtime = ROOT / 'outputs/recovery005_runtime/numpy126'
    if not (numpy_runtime / 'numpy/__init__.py').is_file():
        raise RuntimeError('Missing isolated NumPy 1.26 runtime required for Isaac video')
    env['PYTHONPATH'] = str(numpy_runtime) + os.pathsep + env['PYTHONPATH']
    state = dict(task=TASK, target_distance_m=0.05, seed=args.seed, num_envs=args.num_envs,
                 fresh=True, min_training_hours=args.min_training_hours, interval_updates=1000,
                 created_at=datetime.now(timezone.utc).isoformat(), training_seconds=0.0,
                 updates_completed=0, blocks=[], status='INITIALIZING')
    state['numpy_runtime'] = str(numpy_runtime)
    # Snapshot only relevant source/config, not checkpoints or the whole repo.
    snapshot = output / 'config_source'
    snapshot.mkdir()
    paths = [Path(__file__), ROOT / 'scripts/eval_strict_standing_long_jump.py']
    mdp = ROOT / 'source/booster_train/booster_train/tasks/manager_based/beyond_mimic/mdp'
    cfg = ROOT / 'source/booster_train/booster_train/tasks/manager_based/long_jump/robots/k1_long_jump'
    paths += [mdp / name for name in ('standing_long_jump_core.py', 'standing_long_jump.py',
              'standing_long_jump_actions.py', 'standing_long_jump_rewards.py', 'recovery_baseline_rewards.py')]
    paths += [cfg / 'recovery_baseline_env_cfg.py', cfg / 'strict_standing_long_jump_env_cfg.py']
    state['source_sha256'] = {str(path.relative_to(ROOT)): sha256(path) for path in paths}
    for path in paths:
        shutil.copy2(path, snapshot / path.name)
    source = None

    def save():
        state['updated_at'] = datetime.now(timezone.utc).isoformat()
        temp = output / 'status.tmp'
        temp.write_text(json.dumps(state, indent=2) + '\n')
        temp.replace(status_path)

    def run(cmd, log, phase):
        state['status'] = phase
        state['active_log'] = str(log)
        state['active_command'] = cmd
        save()
        with log.open('w') as stream:
            proc = subprocess.Popen(cmd, cwd=ROOT, env=env, stdout=stream, stderr=subprocess.STDOUT)
            state['child_pid'] = proc.pid
            save()
            try:
                result = proc.wait(timeout=14400 if phase == 'TRAINING' else 3600)
            except BaseException:
                proc.terminate()
                try:
                    proc.wait(timeout=30)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
                raise
        state['child_pid'] = None
        if result:
            raise RuntimeError(f'{phase} exited {result}; see {log}')

    try:
        while state['training_seconds'] < args.min_training_hours * 3600:
            if shutil.disk_usage(ROOT).free < 12 * 1024**3:
                raise RuntimeError('Disk below 12 GiB: stop before next block, preserve all artifacts')
            index = len(state['blocks']) + 1
            block = output / f'updates_{index * 1000:06d}'
            block.mkdir()
            run_name = f'recovery005_{output.name}_block{index:03d}_seed{args.seed}'
            cmd = [str(PYTHON), str(ROOT / 'scripts/rsl_rl/train.py'), '--task', TASK,
                   '--num_envs', str(args.num_envs), '--max_iterations', '1000',
                   '--seed', str(args.seed), '--run_name', run_name, '--headless']
            if source:
                cmd += ['--resume', '--load_run', source.parent.name, '--checkpoint', source.name]
            began = time.monotonic()
            run(cmd, block / 'training.log', 'TRAINING')
            state['training_seconds'] += time.monotonic() - began
            state['updates_completed'] += 1000
            runs = list((ROOT / 'logs/rsl_rl' / EXPERIMENT).glob(f'*_{run_name}'))
            if len(runs) != 1:
                raise RuntimeError(f'Ambiguous run: {runs}')
            checkpoints = list(runs[0].glob('model_*.pt'))
            source = max(checkpoints, key=lambda p: int(re.search(r'model_(\d+)', p.name)[1]))
            state['latest_checkpoint'] = str(source)
            record = dict(updates=state['updates_completed'], checkpoint=str(source),
                          checkpoint_sha256=sha256(source), training_seconds=state['training_seconds'])
            state['blocks'].append(record)
            # Evaluation renders independently; training never pays rendering cost.
            cmd = [str(PYTHON), str(ROOT / 'scripts/eval_strict_standing_long_jump.py'),
                   '--task', EVAL_TASK, '--checkpoint', str(source), '--output_dir', str(block / 'evaluation'),
                   '--target_distance', '0.05', '--max_distance_error', '0.02',
                   '--episodes', str(args.episodes), '--seed', str(args.seed), '--headless', '--disable_video']
            run(cmd, block / 'evaluation.log', 'EVALUATING')
            report_path = block / 'evaluation/evaluation.json'
            record['evaluation'] = str(report_path)
            record['report'] = json.loads(report_path.read_text())
            video_cmd = cmd[:-1]
            video_cmd[video_cmd.index('--episodes') + 1] = '3'
            video_cmd[video_cmd.index('--output_dir') + 1] = str(block / 'video_preview')
            run(video_cmd, block / 'video.log', 'RECORDING')
            videos = list((block / 'video_preview/videos').glob('*.mp4'))
            if not videos or any(p.stat().st_size == 0 for p in videos):
                raise RuntimeError('Evaluation did not produce the required video')
            record['videos'] = [str(p) for p in videos]
            record['visual_acceptance'] = 'PENDING_USER_REVIEW'
            save()
        state['status'] = 'COMPLETED_AWAITING_VISUAL_REVIEW'
        save()
    except BaseException as exc:
        state['status'] = 'STOPPED_ERROR'
        state['error'] = repr(exc)
        save()
        raise


if __name__ == '__main__':
    main()
