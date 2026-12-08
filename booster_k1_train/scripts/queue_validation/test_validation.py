import importlib.util
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch

from collect import save
from core import SCHEMA, enqueue, historical_goal, integrate, represent, schedule, valid_starts
from evaluate_finetune import paired_comparison
import fit


def check_schedule(lag, expected):
    history = torch.tensor([[[2.], [1.]]])
    target = torch.tensor([[3.]])
    actual = schedule(target, history, torch.tensor([2]), torch.tensor([lag]), 4)
    assert actual.flatten().tolist() == expected


def check_reset_fallback_and_gradient():
    history = torch.tensor([[[2.], [1.]], [[9.], [8.]], [[8.], [7.]]])
    target = torch.tensor([[3.], [3.], [3.]], requires_grad=True)
    lag, count = torch.tensor([6, 6, 6]), torch.tensor([2, 1, 0])
    active = schedule(target, history, count, lag, 4)
    assert active.squeeze(-1).tolist() == [[1, 1, 2, 2], [9, 9, 9, 9], [3, 3, 3, 3]]
    grad = torch.autograd.grad(active.sum(), target)[0]
    assert grad.flatten().tolist() == [0, 0, 4]
    history, count = enqueue(target, history, count, torch.tensor([False, True, False]))
    later = schedule(torch.zeros_like(target), history, count, lag, 4)
    assert later.squeeze(-1).tolist() == [[2, 2, 3, 3], [0, 0, 0, 0], [3, 3, 3, 3]]
    assert torch.autograd.grad(later.sum(), target)[0].flatten().tolist() == [2, 0, 4]


def check_installed_isaac_delay(delay_buffer):
    lags = torch.arange(9, dtype=torch.int)
    buf = delay_buffer(history_length=8, batch_size=len(lags), device='cpu')
    buf.set_time_lag(lags)
    history = torch.zeros(len(lags), 2, 3)
    count = torch.zeros_like(lags, dtype=torch.long)
    gen = torch.Generator().manual_seed(7)
    for k in range(10):
        x = torch.randn(len(lags), 3, generator=gen)
        actual = torch.stack([buf.compute(x) for _ in range(4)], 1)
        torch.testing.assert_close(schedule(x, history, count, lags, 4), actual, atol=0, rtol=0)
        reset = (lags + k) % 4 == 0
        buf.reset(reset.nonzero().flatten())
        history, count = enqueue(x, history, count, reset)


def check_historical_goal_layout():
    q, dq = torch.tensor([[[1], [3]]]), torch.tensor([[[2], [4]]])
    orientation = torch.tensor([[[5, 6], [7, 8]]])
    assert historical_goal(q, dq, orientation).tolist() == [[1, 2, 3, 4, 5, 6, 7, 8]]


def check_window_ends_but_does_not_cross_boundary_or_push():
    boundary = torch.tensor([[False], [True], [False], [False], [False], [False]])
    pushed = torch.tensor([[False], [False], [False], [True], [False], [False]])
    assert valid_starts(boundary, pushed, 2).tolist() == [[0, 0], [2, 0], [4, 0]]
    assert len(valid_starts(boundary, pushed, 1)) == len(boundary)


def check_integrator():
    source = (Path(__file__).resolve().parents[2] / 'source/booster_train/booster_train/tasks/manager_based')

    def module(name, filename):
        spec = importlib.util.spec_from_file_location(name, source / filename)
        result = importlib.util.module_from_spec(spec)
        sys.modules[name] = result
        spec.loader.exec_module(result)
        return result

    # Load pure source modules only; importing booster_train registers Isaac tasks.
    module('booster_train.tasks.manager_based.supermimic_legacy.math_utils', 'supermimic_legacy/math_utils.py')
    ref = module('_reference_repr', 'supermimic_aligned/representation.py')
    gen = torch.Generator().manual_seed(7)
    state = torch.randn(4, 5, 13 + 2 * 22, generator=gen)
    change = torch.randn(4, 5, 6 + 22, generator=gen)
    rep = represent(state)
    torch.testing.assert_close(rep, ref.represent(state), atol=1e-6, rtol=1e-6)
    out = integrate(state[..., :7], rep, change, 0.02, 4)
    expected = ref.integrate(state[..., :7], rep, change, 0.02, 0.625)
    for actual, truth in zip(out, expected):
        torch.testing.assert_close(actual, truth, atol=2e-6, rtol=2e-6)
    expected_errors = tuple(ref.loss_blocks(*out)[k] - ref.loss_blocks(state[..., :7], rep)[k]
                            for k in ('root_pos', 'root_ori', 'joint_pos', 'joint_vel'))
    for actual, truth in zip(fit.errors(*out, state, rep), expected_errors):
        # Offline rotations are flattened column-major; the chordal L2 is identical.
        torch.testing.assert_close(actual.square().sum(-1), truth.square().sum(-1), atol=2e-6, rtol=2e-6)


def synthetic(folder):
    rng = torch.Generator().manual_seed(100)
    n, envs, steps = 3, 12, 14
    lag = torch.arange(envs) % 5 + 4
    raw_context = torch.zeros(envs, n + 7)
    raw_context[:, -1] = lag
    context = raw_context.clone()
    context[:, -1] = (lag - 4) / 2
    state = torch.zeros(envs, 13 + 2*n)
    state[:, 2:4] = torch.tensor([0.6, 1.0])
    history = torch.zeros(envs, 2, n)
    count = torch.zeros(envs, dtype=torch.long)

    def oracle(cur, h, c, u):
        active = schedule(u, h, c, lag, 4)
        out = cur.clone()
        out[:, -n:] += active.sum(1)
        out[:, 7:7+n] += (cur[:, -n:] + 0.625 * active.sum(1)) * 0.02
        return out

    rows = []
    for t in range(steps):
        target = torch.randn(envs, n, generator=rng) * 0.1
        next_state = oracle(state, history, count, target)
        boundary = torch.full((envs,), t == 5)
        pushed = torch.full((envs,), t == 10)
        rows.append(dict(state=state, next_state=next_state, raw_context=raw_context,
                         context=context, lag=lag, history=history, count=count, target=target,
                         boundary=boundary, pushed=pushed))
        history, count = enqueue(target, history, count, boundary)
        state = next_state
    cfg = dict(decimation=4, dt=0.02, actuator_delay_steps=[4, 8], model_window=4,
               dynamics_hidden=[16, 16], learning_rate=0.005, grad_norm=1,
               nominal_root_pos=0.01, nominal_root_ori=0.02,
               nominal_joint_pos=0.1, nominal_joint_vel=3.14)
    meta = dict(schema=SCHEMA, agent=cfg, archive=str(folder / 'archive'), joint_names=['x', 'y', 'z'],
                checkpoint_sha256='synthetic', seed=100, motion_dir='synthetic',
                collection_queue_max_abs_error_rad=0)
    save(folder / 'transitions.pt', dict(meta=meta, rows={
        name: torch.stack([row[name] for row in rows]) for name in rows[0]
    }))
    targets = torch.randn(envs, 5, n, generator=rng) * 0.1
    delta = torch.zeros(envs, n)
    delta[:, 0] = 0.03

    def branch(sign):
        cur, h, c, wave = state, history, count, []
        for k, u in enumerate(targets.unbind(1)):
            u = u + sign * delta if k == 0 else u
            cur = oracle(cur, h, c, u)
            h, c = enqueue(u, h, c)
            wave.append(cur)
        return torch.stack(wave, 1)

    save(folder / 'pulses.pt', dict(meta={**meta, 'epsilon_rad': 0.03, 'probe_queue_max_abs_error_rad': 0},
         rows=dict(state=state, raw_context=raw_context, context=context, lag=lag, history=history,
                   count=count, joint=torch.zeros_like(lag), delta=delta, targets=targets,
                   base_a=branch(0), base_b=branch(0), plus=branch(1), minus=branch(-1),
                   restore_error=torch.zeros(envs))))
    return cfg


def check_cpu_fit(tmp_path):
    synthetic(tmp_path)
    _, rows = fit.load(tmp_path / 'transitions.pt')
    _, train, test = fit.split(rows, 3, 42, .25)
    assert not (set(train[:, 1].tolist()) & set(test[:, 1].tolist()))
    output = tmp_path / 'results'
    args = SimpleNamespace(data_dir=tmp_path, output=output, seed=42, split_seed=42, device='cpu', threads=1,
                           updates=3, batch_size=8, fit_horizon=None, eval_horizon=3,
                           eval_samples_per_delay=8, hidden=None, heldout_fraction=0.5,
                           response_floor=0.01, max_noop=0.01)
    fit.main(args)
    report = json.loads((output / 'report.json').read_text())
    assert report['parameters']['queue'] > report['parameters']['vanilla']
    assert (output / 'world_models.pt').is_file()
    traces = torch.load(output / 'pulse_predictions.pt', weights_only=True)
    assert traces['stable'].all() and traces['physically_detected'].all()
    for group in report['pulses_by_delay_steps'].values():
        assert group['physx_onset_match'] == 1
        assert group['queue']['early_rate'] == 0
        assert group['queue']['median_early_peak_l2_rad_s'] == 0


class ValidationTests(unittest.TestCase):
    def test_schedule(self):
        examples = [(0, [3, 3, 3, 3]), (2, [2, 2, 3, 3]), (4, [2, 2, 2, 2]),
                    (5, [1, 2, 2, 2]), (6, [1, 1, 2, 2]), (7, [1, 1, 1, 2]), (8, [1, 1, 1, 1])]
        for lag, expected in examples:
            with self.subTest(lag=lag):
                check_schedule(lag, expected)

    def test_reset_and_gradient(self):
        check_reset_fallback_and_gradient()

    def test_isaac_buffer(self):
        try:
            from isaaclab.utils.buffers import DelayBuffer
        except ImportError as exc:
            self.skipTest(str(exc))
        check_installed_isaac_delay(DelayBuffer)

    def test_goal_layout(self):
        check_historical_goal_layout()

    def test_episode_and_push_boundaries(self):
        check_window_ends_but_does_not_cross_boundary_or_push()

    def test_representation_parity(self):
        with patch.dict(sys.modules):
            check_integrator()

    def test_warm_start_preserves_archived_dynamics_for_equal_targets(self):
        source = (Path(__file__).resolve().parents[2] /
                  'source/booster_train/booster_train/tasks/manager_based/supermimic_aligned/models.py')
        spec = importlib.util.spec_from_file_location('_archive_models', source)
        archived_module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(archived_module)
        n, width, batch = 3, 10, 5
        scale, offset = torch.tensor([0.3, 0.6, 0.8]), torch.tensor([0.4, -0.5, 0.1])
        archived = archived_module.Dynamics(n, width, [16, 16], scale, offset)
        with torch.no_grad():
            archived.state_norm.update(torch.randn(40, 10+2*n) + 2.0)
            archived.action_norm.update(torch.randn(40, n) * 2.0)
        raw = torch.randn(batch, n)
        raw_context = torch.randn(batch, width) * 0.01
        bias = raw_context[:, 1:1+n]
        target = archived.proc(raw) - bias
        cohort = dict(raw_target=raw[None], target=target[None], raw_context=raw_context[None],
                      context=raw_context[None])
        model = fit.models_for(cohort, None, dict(decimation=4, dt=0.02), [16, 16], 'cpu',
                               archived.state_dict())
        rep = torch.randn(batch, 10+2*n)
        aux = torch.randn(batch, 7)
        history = target[:, None].expand(batch, 2, n)
        lag = torch.tensor([4, 5, 6, 7, 8])
        count = torch.full((batch,), 2)
        ref = integrate(aux, rep, archived(rep, raw, raw_context), 0.02, 4)
        for system in model.values():
            actual = system.advance(aux, rep, target, bias, raw_context, lag, history, count)
            for prediction, expected in zip(actual, ref):
                torch.testing.assert_close(prediction, expected, atol=1e-6, rtol=1e-6)

    def test_pulse_branch_prefix_mismatch_despite_identical_noops(self):
        with TemporaryDirectory() as folder:
            path = Path(folder)
            cfg = synthetic(path)
            _, pulses = fit.load(path / 'pulses.pt')
            pulses['plus'][0, 0, -1] += 0.1
            # A common-mode drift cancels in +/- and must also be rejected.
            pulses['plus'][1, 0, -1] += 0.1
            pulses['minus'][1, 0, -1] += 0.1
            results, traces = fit.pulse_report(pulses, {}, cfg, 0.01, 0.01)
            assert traces['stable'].tolist() == [False, False] + [True] * 10
            assert results['4']['rejected_prefix_mismatch'] == 1
            assert results['5']['rejected_prefix_mismatch'] == 1
            assert results['4']['median_noop_l2_rad_s'] == 0

    def test_paired_fall_and_recovery_denominators(self):
        a = dict(normalized_full_return=torch.tensor([0.3, 0.5, 0.6]),
                 fell=torch.tensor([True, False, False]), recovered=torch.tensor([False, True, False]))
        b = dict(normalized_full_return=torch.tensor([0.2, 0.6, 0.6]),
                 fell=torch.tensor([False, True, False]), recovered=torch.tensor([True, True, True]))
        common = torch.tensor([False, True, False])
        report = paired_comparison(a, b, common, seed=3)
        assert abs(report['normalized_full_return_delta']) < 1e-6
        assert report['falls_only_first'] == report['falls_only_second'] == 1
        assert report['recovery_rate_delta'] == 0
        assert report['return_delta_ci95'][0] < 0 < report['return_delta_ci95'][1]

    def test_cpu_pipeline(self):
        with TemporaryDirectory() as folder:
            check_cpu_fit(Path(folder))


if __name__ == '__main__':
    unittest.main()
