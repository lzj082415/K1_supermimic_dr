"""CPU checks: the attention world model is a drop-in for the aligned MLP.

What has to hold for the swap to be a fair ablation:

* same signature and same output shape (``6 + J`` increments), so ``integrate``,
  ``fit_world``'s open-loop window and ``improve``'s imagined horizon run
  unchanged;
* the same running-normalisation buffers (``state_norm``, ``action_norm``) and
  the same action scale/offset, so normalisation statistics and the action frame
  match the MLP run it is compared with;
* gradient flows to every parameter through a multi-step open loop, because the
  imagined backward pass differentiates through the whole horizon;
* attention actually mixes: perturbing only the action token changes the
  prediction (a concatenation MLP would too, but a bug that drops the command
  token would not);
* the output does not depend on batch size (no cross-sample leakage through a
  per-batch statistic).
"""
import torch

from booster_train.tasks.manager_based.supermimic_aligned.models import Dynamics
from booster_train.tasks.manager_based.supermimic_wmattn.models import AttnDynamics


def _make(joints=7, context=5, d=32, heads=4):
    scale = torch.rand(joints) + 0.5
    offset = torch.randn(joints) * 0.1
    attn = AttnDynamics(joints, context, d_model=d, n_heads=heads, ff_mult=2)
    attn.action_scale.copy_(scale)
    attn.action_offset.copy_(offset)
    mlp = Dynamics(joints, context, (64, 64), scale, offset)
    return attn, mlp, joints, context


def test_shapes_match_the_aligned_model():
    attn, mlp, joints, context = _make()
    rep = torch.randn(5, 10 + 2 * joints)
    action = torch.randn(5, joints)
    ctx = torch.randn(5, context)
    a, m = attn(rep, action, ctx), mlp(rep, action, ctx)
    assert a.shape == m.shape == (5, 6 + joints)


def test_same_buffers_and_action_frame():
    attn, mlp, joints, _ = _make()
    assert attn.rep_dim == mlp.rep_dim and attn.prediction_dim == mlp.prediction_dim
    assert attn.state_norm.mean.shape == mlp.state_norm.mean.shape
    assert attn.action_norm.mean.shape == mlp.action_norm.mean.shape
    assert torch.allclose(attn.proc(torch.ones(3, joints)), mlp.proc(torch.ones(3, joints)))


def test_gradient_reaches_every_parameter_through_an_open_loop():
    attn, _, joints, context = _make()
    rep = torch.randn(4, 10 + 2 * joints)
    ctx = torch.randn(4, context)
    actions = [torch.randn(4, joints, requires_grad=True) for _ in range(8)]
    state = rep
    total = 0.0
    # Open loop like fit_world: the prediction feeds the next step.
    for action in actions:
        delta = attn(state, action, ctx)
        state = state.clone()
        state[:, :3] = state[:, :3] + delta[:, :3]
        total = total + delta.square().mean()
    total.backward()
    missing = [name for name, p in attn.named_parameters() if p.grad is None or not torch.isfinite(p.grad).all()]
    assert not missing, missing
    assert all(a.grad is not None and torch.isfinite(a.grad).all() for a in actions)


def test_command_token_is_used():
    attn, _, joints, context = _make()
    rep = torch.randn(6, 10 + 2 * joints)
    action = torch.randn(6, joints)
    ctx = torch.randn(6, context)
    base = attn(rep, action, ctx)
    moved = attn(rep, action + 1.0, ctx)
    assert not torch.allclose(base, moved)
    # Context is the privileged DR vector: changing it must matter too.
    assert not torch.allclose(base, attn(rep, action, ctx + 1.0))


def test_prediction_is_batch_independent():
    attn, _, joints, context = _make()
    attn.eval()
    rep = torch.randn(8, 10 + 2 * joints)
    action = torch.randn(8, joints)
    ctx = torch.randn(8, context)
    full = attn(rep, action, ctx)
    with torch.no_grad():
        single = attn(rep[3:4], action[3:4], ctx[3:4])
    assert torch.allclose(full[3:4], single, atol=1e-6)


def test_cfg_rejects_bad_head_split():
    from booster_train.tasks.manager_based.supermimic_wmattn.config import WmAttnCfg
    cfg = WmAttnCfg()
    cfg.wm_d_model, cfg.wm_n_heads = 30, 4
    try:
        cfg.validate()
    except ValueError:
        return
    raise AssertionError('d_model not divisible by n_heads must be rejected')


def test_smoke_keeps_dims_small():
    from booster_train.tasks.manager_based.supermimic_wmattn.config import WmAttnCfg
    cfg = WmAttnCfg().smoke(policy_batch_size=4)
    assert cfg.wm_d_model % cfg.wm_n_heads == 0
    assert cfg.wm_d_model <= 64


if __name__ == '__main__':
    failed = 0
    for name, fn in sorted(globals().items()):
        if name.startswith('test_') and callable(fn):
            try:
                fn()
                print('ok  ', name)
            except Exception as exc:  # noqa: BLE001
                failed += 1
                print('FAIL', name, repr(exc))
    raise SystemExit(1 if failed else 0)
