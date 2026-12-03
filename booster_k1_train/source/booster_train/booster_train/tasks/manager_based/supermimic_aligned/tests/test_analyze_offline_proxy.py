"""CPU checks for scripts/k1_multi/offline_rho/analyze_offline_proxy.py.

Builds a synthetic proxy_states.npz whose rho is a known function of the
proxy, runs the analyzer, and checks the gate fields it reports.
"""
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
import json
import sys

import numpy as np

_SCRIPT = next(
    p for p in Path(__file__).resolve().parents
    if (p / 'scripts/k1_multi/offline_rho/analyze_offline_proxy.py').exists()
) / 'scripts/k1_multi/offline_rho/analyze_offline_proxy.py'


def _load_analyzer():
    spec = spec_from_file_location('analyze_offline_proxy', _SCRIPT)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _write_npz(tmp_path, rho, proxy, G_main, name='proxy_states.npz'):
    n = len(rho)
    npz = tmp_path / name
    np.savez(
        npz, rho=rho, proxy=proxy, coh=np.full(n, 0.8), smooth=np.full(n, 0.9),
        stable=np.full(n, 0.95), G_main=G_main,
        state=np.zeros((n, 7)), context=np.zeros((n, 3)), phase=np.zeros(n, dtype=np.int64),
        prev_action=np.zeros((n, 2)), G_true=G_main, value=np.zeros(n),
        root_err=np.zeros(n), ori_err=np.zeros(n), joint_err=np.zeros(n),
        clip_idx=np.zeros(n, dtype=np.int64),
    )
    return npz


def _run(tmp_path, args, monkeypatch):
    module = _load_analyzer()
    out = tmp_path / 'report.json'
    monkeypatch.setattr(sys, 'argv', [
        'analyze_offline_proxy.py', '--npz', str(args), '--out', str(out),
    ])
    module.main()
    return json.loads(out.read_text())


def test_gate_passes_when_proxy_explains_rho_differently_from_G(tmp_path, monkeypatch):
    gen = np.random.default_rng(0)
    proxy = gen.uniform(0.0, 1.0, 512)
    G_main = np.exp(gen.normal(0.0, 1.0, 512))  # independent of proxy
    rho = np.clip(0.1 + 0.8 * proxy + gen.normal(0.0, 0.02, 512), 0.0, 1.0)
    report = _run(tmp_path, _write_npz(tmp_path, rho, proxy, G_main), monkeypatch)
    assert report['r2_rho_proxy'] >= 0.5
    assert report['proxy_adds_over_logG'] is True
    assert report['passes_strict'] is True
    assert report['spearman_proxy'] > 0.5


def test_gate_rejects_proxy_that_is_just_logG(tmp_path, monkeypatch):
    gen = np.random.default_rng(1)
    G_main = np.exp(gen.normal(0.0, 1.0, 512))
    logg = np.log(G_main)
    proxy = (logg - logg.min()) / (logg.max() - logg.min())  # monotone in G
    rho = np.clip(0.15 - 0.1 * logg + gen.normal(0.0, 0.03, 512), 0.0, 1.0)
    report = _run(tmp_path, _write_npz(tmp_path, rho, proxy, G_main), monkeypatch)
    assert report['r2_rho_proxy'] >= 0.5
    assert report['r2_rho_logG'] >= 0.5
    assert report['proxy_adds_over_logG'] is False
    assert report['passes_strict'] is False


def test_nan_when_rho_has_no_spread(tmp_path, monkeypatch):
    proxy = np.linspace(0.0, 1.0, 128)
    rng = np.random.default_rng(0)
    rho = 0.99 + 1e-9 * rng.standard_normal(128)  # "all 0.99" plus float noise
    report = _run(tmp_path, _write_npz(tmp_path, rho, proxy, np.ones(128)), monkeypatch)
    assert report['rho_has_spread'] is False
    # rho is rank-degenerate, so an R^2 measured against float noise means nothing
    assert np.isnan(report['spearman_proxy'])
    assert report['passes_strict'] is False
    assert report['rho_has_spread'] is False


def test_bands_are_monotone_when_rho_tracks_proxy(tmp_path, monkeypatch):
    proxy = np.linspace(0.0, 1.0, 100)
    rho = 0.2 + 0.6 * proxy
    report = _run(tmp_path, _write_npz(tmp_path, rho, proxy, np.ones(100)), monkeypatch)
    means = [band['rho_mean'] for band in report['bands']]
    assert len(means) == 10
    assert all(b > a for a, b in zip(means, means[1:]))


def test_r2_simple_and_spearman_helpers():
    module = _load_analyzer()
    y = np.linspace(0.0, 1.0, 50)
    assert abs(module.r2_simple(np.full(50, 0.5), y)) < 1e-9
    assert np.isnan(module.r2_simple(np.full(50, 0.5), np.full(50, 0.5)))
    assert abs(module.spearman(y, np.exp(y)) - 1.0) < 1e-9
    assert abs(module.r2_ols([y], np.exp(y)) - 1.0) < 0.05
