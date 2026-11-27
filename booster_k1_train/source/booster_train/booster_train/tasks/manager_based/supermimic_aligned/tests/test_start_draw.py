"""CPU checks for start-draw quantile table and IS weighting."""
import torch

from ..cap import hard_weights
from ..start_draw import StartDrawTable, quantile_ids_from_values


def test_uniform_table_rates_are_one():
    table = StartDrawTable(quantiles=32, q_clip=30.0, ema_updates=200)
    rates = table.rates()
    assert rates.shape == (32,)
    assert torch.allclose(rates, torch.ones_like(rates))


def test_q_clip_bounds_relative_to_median():
    table = StartDrawTable(quantiles=8, q_clip=30.0, ema_updates=10)
    table.table = torch.tensor([1e-6, 1.0, 1.0, 1.0, 1.0, 1.0, 1.0, 1e6])
    rates = table.rates()
    median = table.table.median()
    assert float(rates.min()) >= 1.0 / 30.0 - 1e-6
    assert float(rates.max()) <= 30.0 + 1e-6
    # Extreme entries are clamped, not left raw.
    assert float(table.table[-1] / median) > 30.0
    assert torch.isclose(rates[-1], torch.tensor(30.0))


def test_quantile_ids_cover_full_range():
    values = torch.linspace(-2, 2, 64)
    ids = quantile_ids_from_values(values, 32)
    assert ids.min() == 0
    assert ids.max() == 31
    assert ids.dtype == torch.long


def test_table_ema_update_moves_touched_bins():
    table = StartDrawTable(quantiles=4, q_clip=30.0, ema_updates=2, norm_clip=30.0)
    before = table.table.clone()
    q = torch.tensor([0, 0, 1])
    norms = torch.tensor([10.0, 12.0, 4.0])
    table.update(q, norms, norms.median())
    assert not torch.allclose(table.table, before)
    assert table.table[0] > before[0]
    assert table.table[2] == before[2]  # untouched


def test_constant_is_preserves_hard_cap_direction():
    """Constant IS scales norms and median equally; hard weights unchanged, scale ∝ c."""
    norms = torch.tensor([0.5, 2.0, 8.0, 40.0])
    w0, med0 = hard_weights(norms, k=10.0)
    c = 3.0
    w1, med1 = hard_weights(norms * c, k=10.0)
    assert torch.allclose(w0, w1, atol=1e-6)
    assert torch.isclose(med1, med0 * c, atol=1e-5)
    scale0 = w0
    scale1 = w1 * c
    # Direction of per-sample scale matches; only a global factor differs.
    assert torch.allclose(scale1 / scale1.mean(), scale0 / scale0.mean(), atol=1e-5)
