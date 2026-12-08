"""Fit two world models on one replay and score held-out trajectories and pulses."""

import argparse
from hashlib import file_digest
import json
import math
from pathlib import Path

import torch
from torch.nn import functional as F

from core import LOSS_BLOCKS, SCHEMA, WorldModel, errors, represent, valid_starts


MODEL_NAMES = ('vanilla', 'queue')


def load(path):
    payload = torch.load(path, weights_only=True, map_location='cpu')
    if payload['meta']['schema'] != SCHEMA:
        raise ValueError(f'Unsupported dataset schema: {path}')
    return payload['meta'], payload['rows']


def split(rows, horizon, seed, fraction):
    n = rows['lag'].shape[1]
    generator = torch.Generator().manual_seed(seed)
    heldout = torch.randperm(n, generator=generator)[:min(n - 1, max(1, round(n * fraction)))].sort().values
    test = torch.zeros(n, dtype=torch.bool)
    test[heldout] = True
    starts = valid_starts(rows['boundary'], rows['pushed'], horizon)
    is_test = test[starts[:, 1]]
    train_starts, test_starts = starts[~is_test], starts[is_test]
    if not len(train_starts) or not len(test_starts):
        raise ValueError('Not enough uninterrupted train/test windows; collect more or reduce the horizon')
    return ~test, train_starts, test_starts


def models_for(rows, train_env, cfg, hidden, device, archived_dynamics=None):
    n = rows['target'].shape[-1]
    if archived_dynamics is None:
        state = represent(rows['state'][:, train_env])
        nominal = rows['target'][:, train_env] + rows['raw_context'][:, train_env, 1:1+n]
        state_std, state_mean = torch.std_mean(state.flatten(0, 1), dim=0, unbiased=False)
        target_std, target_mean = torch.std_mean(nominal.flatten(0, 1), dim=0, unbiased=False)
    else:
        state_mean, state_std, target_mean, target_std = [
            archived_dynamics[f'{kind}_norm.{field}'].sqrt() if field == 'var'
            else archived_dynamics[f'{kind}_norm.{field}']
            for kind in ('state', 'action') for field in ('mean', 'var')]
        nominal = rows['raw_target'] * archived_dynamics['action_scale'] + archived_dynamics['action_offset']
        actual = rows['target'] + rows['raw_context'][..., 1:1+n]
        torch.testing.assert_close(actual, nominal, atol=1e-6, rtol=1e-6)
    common = (n, rows['context'].shape[-1], hidden, cfg['decimation'], cfg['dt'])
    stats = (state_mean, state_std, target_mean, target_std)
    vanilla = WorldModel(*common, False, *stats)
    queue = WorldModel(*common, True, *stats)
    if archived_dynamics is not None:
        vanilla.net.load_state_dict({k.removeprefix('net.'): v for k, v in archived_dynamics.items()
                                     if k.startswith('net.')}, strict=True)
    with torch.no_grad():
        queue.net[0].weight.zero_()
        queue.net[0].weight[:, :vanilla.common_width].copy_(vanilla.net[0].weight)
        queue.net[0].bias.copy_(vanilla.net[0].bias)
        queue.net[1:].load_state_dict(vanilla.net[1:].state_dict())
        if archived_dynamics is not None:
            # At initialization, average the four effective PD targets in the
            # transferred action pathway. When all four equal the original
            # target this exactly preserves the original affine map.
            lo, hi = vanilla.rep_dim, vanilla.rep_dim + n
            shared = vanilla.net[0].weight[:, lo:hi] / cfg['decimation']
            queue.net[0].weight[:, lo:hi].copy_(shared)
            for k in range(1, cfg['decimation']):
                j = vanilla.common_width + (k - 1) * n
                queue.net[0].weight[:, j:j+n].copy_(shared)
    return dict(vanilla=vanilla.to(device), queue=queue.to(device))


def load_archived_dynamics(path, meta):
    with path.open('rb') as ckpt:
        checksum = file_digest(ckpt, 'sha256').hexdigest()
    if checksum != meta['checkpoint_sha256']:
        raise ValueError('Warm-start archive must match the actor checkpoint used to collect these data')
    data = torch.load(path, weights_only=True, map_location='cpu', mmap=True)
    if data['steps'] != meta['checkpoint_step']:
        raise ValueError('Warm-start checkpoint has the wrong training step')
    return data['dynamics'], dict(mode='archive', checkpoint=str(path), step=data['steps'], sha256=checksum,
                                  normalization='archive_frozen', queue_initialization='equal_weight_substep_mean',
                                  optimizer='fresh_adam_both_arms')


def batch(rows, starts, horizon, device):
    t, e = starts.unbind(1)
    ticks = t[:, None] + torch.arange(horizon)
    args = [rows[key][t, e].to(device) for key in ('state', 'raw_context', 'context', 'lag', 'history', 'count')]
    target = rows['target'][ticks, e[:, None]].to(device)
    args.insert(1, target)
    truth = rows['next_state'][ticks, e[:, None]].to(device)
    return args, truth


def fit(rows, models, starts, cfg, args, device):
    optimizers = {key: torch.optim.Adam(model.parameters(), lr=args.learning_rate) for key, model in models.items()}
    generator = torch.Generator().manual_seed(args.seed + 11)
    scales = [cfg[f'nominal_{key}'] for key in LOSS_BLOCKS]
    loss_log = []
    for step in range(1, args.updates + 1):
        draw = starts[torch.randint(len(starts), (args.batch_size,), generator=generator)]
        inputs, truth = batch(rows, draw, args.fit_horizon, device)
        truth_rep = represent(truth)
        for key, model in models.items():
            residuals = errors(*model.rollout(*inputs), truth, truth_rep)
            loss = sum((x / s).square().sum(-1).mean() for x, s in zip(residuals, scales))
            loss = loss / sum(x.shape[-1] for x in residuals)
            opt = optimizers[key]
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg['grad_norm'])
            opt.step()
            if step == 1 or step % 100 == 0 or step == args.updates:
                loss_log.append({'update': step, 'model': key, 'loss': loss.item()})
        if step == 1 or step % 100 == 0 or step == args.updates:
            values = {row['model']: round(row['loss'], 6) for row in loss_log[-len(models):]}
            if not all(torch.isfinite(torch.tensor(list(values.values())))):
                raise RuntimeError(f'Non-finite training loss at update {step}: {values}')
            print(f'Update {step}/{args.updates}: {values}', flush=True)
    return loss_log


@torch.no_grad()
def heldout(rows, models, starts, cfg, args, device):
    start_lags = rows['lag'][starts[:, 0], starts[:, 1]]
    horizon = args.eval_horizon
    generator = torch.Generator().manual_seed(args.split_seed + 12)
    results = {}
    for lag in range(cfg['actuator_delay_steps'][0], cfg['actuator_delay_steps'][1] + 1):
        group = starts[start_lags == lag]
        total = len(group)
        group = group[torch.randperm(total, generator=generator)[:args.eval_samples_per_delay]]
        result = {'available': total, 'scored': len(group)}
        if len(group):
            sums = {key: torch.zeros(len(LOSS_BLOCKS), horizon, device=device) for key in models}
            for samples in group.split(args.batch_size):
                inputs, truth = batch(rows, samples, horizon, device)
                truth_rep = represent(truth)
                for key, model in models.items():
                    residuals = errors(*model.rollout(*inputs), truth, truth_rep)
                    for i, error in enumerate(residuals):
                        sums[key][i] += error.square().mean(-1).sum(0)
            for key, value in sums.items():
                result[key] = dict(zip(LOSS_BLOCKS, (value / len(group)).sqrt().tolist()))
        results[str(lag)] = result
    return results


def onset(response, threshold):
    """Zero is the control tick containing the pulse; -1 is not detected."""
    hit = response.norm(dim=-1) > threshold[:, None]
    ticks = torch.arange(response.shape[1], device=response.device)
    first = torch.where(hit, ticks, len(ticks)).amin(dim=1)
    return first.masked_fill(first == len(ticks), -1)


def mean(x):
    return x.float().mean().item() if x.numel() else None


def median(x):
    return x.median().item() if x.numel() else None


def pulse_report(pulses, predictions, cfg, threshold, max_noop):
    n = pulses['targets'].shape[-1]
    plus, minus, base_a, base_b = (pulses[key][..., -n:] for key in ('plus', 'minus', 'base_a', 'base_b'))
    measured = (plus - minus) * 0.5
    no_op = (base_a - base_b).norm(dim=-1).amax(1)
    floor = (5 * no_op).clamp_min(threshold)
    expected = pulses['lag'] // cfg['decimation']
    earlier = torch.arange(measured.shape[1], device=measured.device)[None, :] < expected[:, None]
    # A pulse branch can diverge from both no-op branches even when the two
    # no-ops agree. Before the pulse reaches PhysX, all branches must agree.
    prefix_error = torch.maximum((plus - base_a).norm(dim=-1), (minus - base_a).norm(dim=-1))
    prefix_peak = prefix_error.masked_fill(~earlier, 0).amax(1)
    prefix_match = prefix_peak <= floor
    finite = measured.isfinite().all(dim=(1, 2)) & no_op.isfinite()
    noop_ok = finite & (pulses['restore_error'] <= 1e-4) & (no_op <= max_noop)
    stable = noop_ok & prefix_match
    true_onset = onset(measured, floor)
    available = stable & (true_onset >= 0)
    results = {}
    for lag in range(cfg['actuator_delay_steps'][0], cfg['actuator_delay_steps'][1] + 1):
        group = pulses['lag'] == lag
        kept = stable & group
        detected = available & group
        tick = true_onset[detected]
        truth_first = measured[detected, tick]
        truth_norm = truth_first.norm(dim=-1)
        joint = pulses['joint'][detected, None]
        true_joint = truth_first.gather(1, joint).squeeze(1)
        sign_valid = true_joint.abs() > floor[detected]
        result = dict(total=int(group.sum()), repeatable=int(kept.sum()), detected=int(detected.sum()),
                      rejected_prefix_mismatch=int((group & noop_ok & ~prefix_match).sum()),
                      expected_tick=lag // cfg['decimation'],
                      physx_onset_match=mean(tick == expected[detected]),
                      physx_early_rate=mean((true_onset[kept] >= 0) & (true_onset[kept] < expected[kept])),
                      physx_onset_l2_rad_s=median(truth_norm),
                      median_noop_l2_rad_s=median(no_op[group & no_op.isfinite()]))
        for key, predicted in predictions.items():
            first = onset(predicted, floor)
            pred_first = predicted[detected, tick]
            pred_joint = pred_first.gather(1, joint).squeeze(1)
            early_peak = predicted.norm(dim=-1).masked_fill(~earlier, 0).amax(1)
            result[key] = {
                'first_tick_match': mean(first[detected] == tick),
                'early_rate': mean(early_peak[kept] > floor[kept]),
                'median_early_peak_l2_rad_s': median(early_peak[kept]),
                'cosine_at_physx_onset': mean(F.cosine_similarity(pred_first, truth_first)),
                'pulsed_joint_sign_match': mean(pred_joint[sign_valid].sign() == true_joint[sign_valid].sign()),
                'pulsed_joint_sign_scored': int(sign_valid.sum()),
                'median_pred_to_physx_l2_at_onset': median(pred_first.norm(dim=-1) / truth_norm),
                'delta_dq_rmse_rad_s': mean((predicted[detected] - measured[detected]).square()) ** 0.5
                if detected.any() else None,
            }
        results[str(lag)] = result
    return results, dict(physx=measured, stable=stable, physically_detected=available,
                         pulse_to_baseline_prefix_l2_rad_s=prefix_peak, prefix_match=prefix_match,
                         physx_onset=true_onset, detection_floor=floor, **predictions)


@torch.no_grad()
def predict_pulses(pulses, models, args, device):
    predictions = {}
    for key, model in models.items():
        chunks = []
        for k in range(0, len(pulses['lag']), args.batch_size):
            x = {name: pulses[name][k:k+args.batch_size].to(device) for name in (
                'state', 'targets', 'raw_context', 'context', 'lag', 'history', 'count', 'delta')}
            tail = [x[name] for name in ('raw_context', 'context', 'lag', 'history', 'count')]
            delta = torch.zeros_like(x['targets'])
            delta[:, 0] = x['delta']
            wave = []
            for sign in (1, -1):
                _, rep = model.rollout(x['state'], x['targets'] + sign * delta, *tail)
                wave.append(rep[..., -model.joints:])
            chunks.append(((wave[0] - wave[1]) * 0.5).cpu())
        predictions[key] = torch.cat(chunks)
    return predictions


def parse():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--data-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--seed', type=int, default=42, help='Model initialization and training draws')
    parser.add_argument('--split-seed', type=int, default=42, help='Held-out environments and scoring draws')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--threads', type=int, default=4, help='PyTorch intraop CPU threads')
    parser.add_argument('--updates', type=int, default=3000)
    parser.add_argument('--batch-size', type=int, default=256)
    parser.add_argument('--fit-horizon', type=int, help='Default: archive replay window minus one')
    parser.add_argument('--eval-horizon', type=int, default=8)
    parser.add_argument('--eval-samples-per-delay', type=int, default=2048)
    parser.add_argument('--hidden', nargs='+', type=int, help='Override both hidden-width lists for a smoke run')
    parser.add_argument('--warm-start-archive', type=Path, help='Restore dynamics from this original model_final.pt')
    parser.add_argument('--learning-rate', type=float, help='Shared dynamics LR (default: archived value)')
    parser.add_argument('--heldout-fraction', type=float, default=0.25)
    parser.add_argument('--response-floor', type=float, default=0.01, help='Minimum pulse L2, rad/s')
    parser.add_argument('--max-noop', type=float, default=0.01, help='Maximum no-op replay L2, rad/s')
    return parser.parse_args()


def main(args):
    meta, rows = load(args.data_dir / 'transitions.pt')
    pulse_meta, pulses = load(args.data_dir / 'pulses.pt')
    for key in ('checkpoint_sha256', 'agent', 'joint_names', 'motion_dir', 'seed'):
        if meta[key] != pulse_meta[key]:
            raise ValueError(f'Transitions and pulses disagree on {key}')
    cfg = meta['agent']
    if getattr(args, 'learning_rate', None) is None:
        args.learning_rate = cfg['learning_rate']
    warm_path = getattr(args, 'warm_start_archive', None)
    args.fit_horizon = cfg['model_window'] - 1 if args.fit_horizon is None else args.fit_horizon
    hidden = cfg['dynamics_hidden'] if args.hidden is None else args.hidden
    if (min(args.fit_horizon, args.eval_horizon, args.batch_size, args.updates,
            args.eval_samples_per_delay, args.threads, *hidden) < 1
            or not 0 < args.heldout_fraction < 1 or not args.response_floor > 0 or not args.max_noop > 0
            or not math.isfinite(args.learning_rate) or args.learning_rate <= 0):
        raise ValueError('Invalid fit or evaluation parameters')
    if max(args.fit_horizon, args.eval_horizon) > len(rows['state']):
        raise ValueError('Rollout horizon exceeds available control ticks')
    output = args.output.resolve()
    archive = Path(meta['archive']).resolve()
    if output == archive or archive in output.parents:
        raise ValueError('Use a new output directory outside the frozen archive')
    output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    torch.manual_seed(args.seed)
    train_env, train_starts, _ = split(rows, args.fit_horizon, args.split_seed, args.heldout_fraction)
    _, _, test_starts = split(rows, args.eval_horizon, args.split_seed, args.heldout_fraction)
    original, initialization = None, dict(mode='scratch')
    if warm_path is not None:
        if list(hidden) != list(cfg['dynamics_hidden']):
            raise ValueError('Warm start requires the original hidden widths')
        original, initialization = load_archived_dynamics(warm_path.resolve(), meta)
    models = models_for(rows, train_env, cfg, hidden, device, original)
    before = None
    if original is not None:
        initial_test = heldout(rows, models, test_starts, cfg, args, device)
        initial_pred = predict_pulses(pulses, models, args, device)
        initial_pulse, initial_traces = pulse_report(pulses, initial_pred, cfg, args.response_floor, args.max_noop)
        before = dict(heldout_by_delay_steps=initial_test, pulses_by_delay_steps=initial_pulse)
        torch.save(initial_traces, output / 'pulse_predictions_before_fit.pt')
        print(f'Evaluated archived dynamics and expanded queue before fitting, step {initialization["step"]}', flush=True)
    losses = fit(rows, models, train_starts, cfg, args, device)
    test = heldout(rows, models, test_starts, cfg, args, device)
    pred = predict_pulses(pulses, models, args, device)
    pulse, traces = pulse_report(pulses, pred, cfg, args.response_floor, args.max_noop)
    warnings = []
    for lag in pulse:
        if test[lag]['scored'] == 0:
            warnings.append(f'{lag} substeps: no held-out trajectory windows')
        if pulse[lag]['detected'] < 10:
            warnings.append(f'{lag} substeps: fewer than 10 repeatable, detectable PhysX pulses')
        if pulse[lag]['rejected_prefix_mismatch']:
            warnings.append(f'{lag} substeps: rejected pulse branches that diverged before command arrival')
        if pulse[lag]['physx_early_rate']:
            warnings.append(f'{lag} substeps: early PhysX response exceeded the noise floor')
    report = dict(
        schema=SCHEMA, data=str(args.data_dir.resolve()), checkpoint_sha256=meta['checkpoint_sha256'],
        control_dt=cfg['dt'], physics_dt=cfg['dt']/cfg['decimation'], epsilon_rad=pulse_meta['epsilon_rad'],
        collection_queue_max_abs_error_rad=meta['collection_queue_max_abs_error_rad'],
        probe_queue_max_abs_error_rad=pulse_meta['probe_queue_max_abs_error_rad'],
        heldout_envs=(~train_env).nonzero().flatten().tolist(), train_windows=len(train_starts),
        hidden=hidden, parameters={key: sum(p.numel() for p in model.parameters()) for key, model in models.items()},
        initialization=initialization, before_fit=before,
        options={key: value for key, value in vars(args).items() if not isinstance(value, Path)},
        losses=losses, heldout_by_delay_steps=test, pulses_by_delay_steps=pulse, warnings=warnings,
    )
    torch.save(dict(schema=SCHEMA, hidden=hidden, initialization=initialization, models={key: model.cpu().state_dict()
                    for key, model in models.items()}), output / 'world_models.pt')
    torch.save(traces, output / 'pulse_predictions.pt')
    (output / 'report.json').write_text(json.dumps(report, indent=2, allow_nan=False) + '\n')
    print(f'Report: {output / "report.json"}', flush=True)


if __name__ == '__main__':
    main(parse())
