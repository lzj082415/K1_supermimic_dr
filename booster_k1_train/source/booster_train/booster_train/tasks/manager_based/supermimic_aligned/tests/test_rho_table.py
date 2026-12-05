"""CPU checks for repeatability ρ and the V×logG table."""
import math

import torch

from ..rho_table import (
    RepeatabilityTable, estimate_rho, logg_col_ids, stack_action_grads, value_row_ids,
)


def test_estimate_rho_identical_is_one():
    g = torch.randn(16, 64)
    rho = estimate_rho(g, g.clone())
    assert torch.allclose(rho, torch.ones_like(rho), atol=1e-5)


def test_estimate_rho_orthogonal_noise_in_unit():
    g1 = torch.randn(32, 128)
    g2 = torch.randn(32, 128)
    rho = estimate_rho(g1, g2)
    assert torch.all(rho >= 0) and torch.all(rho <= 1 + 1e-5)


def test_value_rows_clamp_and_edges():
    values = torch.tensor([-1.0, 0.0, 1.24, 1.25, 10.0, 99.0])
    rows = value_row_ids(values, v_max=10.0, v_bins=8)
    assert rows.tolist() == [0, 0, 0, 1, 7, 7]


def test_logg_columns_boundaries():
    median = torch.tensor(1.0)
    # ratios: 0.2, 0.5, 2, 5, 20 → log10 ≈ -0.7, -0.3, 0.3, 0.7, 1.3
    norms = torch.tensor([0.2, 0.5, 2.0, 5.0, 20.0])
    cols = logg_col_ids(norms, median)
    assert cols.tolist() == [0, 1, 2, 3, 4]


def test_table_fallback_then_fill():
    table = RepeatabilityTable(v_bins=8, v_max=10.0, ema=0.05, init_value=0.9)
    values = torch.linspace(0, 9, 40)
    norms = torch.logspace(-1, 1.2, 40)
    median = norms.median()
    # Prior-filled table → all 0.9 before any probe write
    pred = table.lookup(values, norms, median)
    assert torch.allclose(pred, torch.full_like(pred, 0.9))
    rho = torch.full((40,), 0.7)
    table.update(values, norms, median, rho)
    pred2 = table.lookup(values[:5], norms[:5], median)
    assert torch.all(pred2 > 0.5)
    assert torch.isfinite(table.table).all()


def test_table_ema_blends():
    table = RepeatabilityTable(ema=0.05)
    v = torch.zeros(8)
    g = torch.ones(8)
    med = torch.tensor(1.0)
    col = int(logg_col_ids(g[:1], med)[0])
    table.update(v, g, med, torch.ones(8))
    first = float(table.table[0, col])  # G/med=1 → log10=0
    table.update(v, g, med, torch.zeros(8))
    second = float(table.table[0, col])
    assert abs(second - (0.95 * first + 0.05 * 0.0)) < 1e-5


def test_stack_action_grads_shape():
    grads = [torch.randn(4, 6) for _ in range(3)]
    stacked = stack_action_grads(grads)
    assert stacked.shape == (4, 18)


def test_no_value_table_is_one_dimensional():
    torch.manual_seed(0)
    table = RepeatabilityTable(use_value=False)
    # A single row of 5 logG cells, regardless of the cfg's v_bins.
    assert table.table.shape == (1, 5)
    assert table.v_bins == 1
    g = torch.randn(64, 32)
    med = g.norm(dim=-1).median()
    table.update(torch.rand(64) * 10, g.norm(dim=-1), med, torch.rand(64))
    # The critic value must not change the prediction anymore.
    norms = torch.rand(64) * 5
    a = table.lookup(torch.zeros(64), norms, med)
    b = table.lookup(torch.full((64,), 9.9), norms, med)
    assert torch.allclose(a, b)


def test_value_table_still_uses_value():
    torch.manual_seed(0)
    table = RepeatabilityTable(use_value=True)
    assert table.table.shape == (8, 5)
    g = torch.randn(64, 32)
    med = g.norm(dim=-1).median()
    table.update(torch.rand(64) * 10, g.norm(dim=-1), med, torch.rand(64))
    norms = torch.rand(64) * 5
    a = table.lookup(torch.zeros(64), norms, med)
    b = table.lookup(torch.full((64,), 9.9), norms, med)
    assert not torch.allclose(a, b)
