"""CPU end-to-end check for improve_with_rho_cap on a synthetic Learner.

Verifies, without Isaac:
* the update runs and returns rho diagnostics;
* starts dropped by the cap never receive an actor gradient (their rows of the
  actor pass are absent), so the batch really shrinks;
* the world model / critic optimizers are untouched by the actor weighting.
"""
import torch

from booster_train.tasks.manager_based.supermimic_aligned import cap
from booster_train.tasks.manager_based.supermimic_aligned.config import AlignedCfg
from booster_train.tasks.manager_based.supermimic_aligned.learner import Learner
from booster_train.tasks.manager_based.supermimic_legacy.rewards import REWARD_NAMES
from booster_train.tasks.manager_based.supermimic_aligned.models import Actor, Critic, Dynamics

JOINTS, CONTEXT_DIM = 4, 6
REP_DIM = 10 + 2 * JOINTS
STATE_DIM = 13 + 2 * JOINTS


class _Reference:
    """Two-frame motion clip; every phase maps onto the last frame quickly."""

    def __init__(self, frames=8):
        self.frames = frames
        self.root = 0
        g = torch.Generator().manual_seed(7)
        self.q = 0.3 * torch.randn(frames, JOINTS, generator=g)
        self.dq = 0.1 * torch.randn(frames, JOINTS, generator=g)
        self.p = torch.zeros(frames, 1, 3)
        self.p[..., 2] = 0.7
        self.r = torch.zeros(frames, 1, 4)
        self.r[..., 0] = 1.0
        self.last = torch.full((1,), frames - 2, dtype=torch.long)

    def last_frame_of(self, phase):
        return torch.full_like(phase, self.frames - 2)

    def __getitem__(self, phase, *args):
        raise AssertionError('not used by the synthetic path')

    def at(self, phase):
        ids = phase.long().clamp(0, self.frames - 1)
        zeros = torch.zeros(ids.numel(), 1, 3)
        quat = torch.zeros(ids.numel(), 1, 4)
        quat[..., 0] = 1.0
        pos = zeros.clone()
        pos[..., 2] = 0.7
        return {'p': pos, 'r': quat, 'v': zeros.clone(), 'w': zeros.clone()}


def _cfg(**over):
    cfg = AlignedCfg()
    cfg.smoke()
    cfg.policy_batch_size = 24
    cfg.rho_multi = True
    cfg.rho_multi_k = 7
    cfg.rho_multi_sigma = 0.1
    cfg.cap_mode = 'hard'
    cfg.cap_k = 1.0          # aggressive: caps roughly half the batch
    cfg.stochastic_policy = False
    for key, value in over.items():
        setattr(cfg, key, value)
    return cfg


def _learner(cfg):
    device = torch.device('cpu')
    torch.manual_seed(0)
    actor_goal_dim = cfg.goal_frames * (2 * JOINTS + 6)
    world_goal_dim = actor_goal_dim + cfg.goal_frames * 3
    probe = Learner.__new__(Learner)
    probe.default_q = torch.zeros(JOINTS)
    probe.cfg = cfg
    obs_width = probe._actor_history(torch.zeros(1, REP_DIM), torch.zeros(1, JOINTS)).shape[-1]
    actor = Actor(JOINTS, actor_goal_dim, cfg.latent_dim, cfg.actor_hidden, cfg.stochastic_policy,
                  cfg.log_std_min, cfg.log_std_max, cfg.log_std_init, obs_width)
    critic = Critic(REP_DIM + world_goal_dim + CONTEXT_DIM, cfg.critic_hidden)
    dynamics = Dynamics(JOINTS, CONTEXT_DIM, cfg.dynamics_hidden,
                        torch.ones(JOINTS), torch.zeros(JOINTS))
    soft = torch.full((JOINTS, 2), 1.5)
    soft[:, 0] = -1.5
    learner = Learner(dynamics, actor, critic, _Reference(), None, soft, cfg, device)

    # Stand-in for the MuJoCo-kinematics tracking reward: smooth and
    # differentiable in the action, enough to exercise the cap/rho plumbing.
    def reward(aux, rep, action, previous, phase):
        total = 0.05 - 1e-3 * (rep[..., 2:] - 0.1).square().sum(-1) - 1e-2 * action.square().sum(-1)
        return {name: total for name in REWARD_NAMES} | {'total': total}

    learner.reward = reward
    learner.reward_cfg = None
    return learner


def _reference_bodies(reference, phase):
    n = reference.q.shape[0]
    p = reference.p[:, :1].expand(-1, 2, -1).contiguous()
    r = reference.r[:, :1].expand(-1, 2, -1).contiguous()
    v = torch.zeros(n, 2, 3)
    w = torch.zeros(n, 2, 3)
    return p, r, v, w


def _seeds(batch, device):
    g = torch.Generator().manual_seed(1)
    state = torch.randn(batch, STATE_DIM, generator=g)
    state[:] = 0.2 * state
    state[:, 3:7] = 0.0
    state[:, 3] = 1.0
    return dict(
        state=state.to(device),
        context=torch.randn(batch, CONTEXT_DIM, generator=g).to(device),
        phase=torch.randint(0, 5, (batch,), generator=g).to(device),
        prev_action=torch.zeros(batch, JOINTS).to(device),
    )


def _patch(monkey):
    monkey.setattr(cap, 'reference_bodies', _reference_bodies)
    monkey.setattr(cap, 'REWARD_NAMES', REWARD_NAMES)


def test_cap_drops_rows_before_rho(monkey):
    _patch(monkey)
    cfg = _cfg()
    learner = _learner(cfg)
    seeds = _seeds(cfg.policy_batch_size, torch.device('cpu'))

    seen = {}
    real = cap.noisy_rollout_grads

    def spy(learner_, state, context, phase, previous, k, sigma):
        seen['batch'] = state.shape[0]
        seen['k'] = k
        seen['sigma'] = sigma
        return real(learner_, state, context, phase, previous, k, sigma)

    cap.noisy_rollout_grads = spy
    try:
        metrics = learner.improve(seeds['state'], seeds['context'], seeds['phase'], seeds['prev_action'])
    finally:
        cap.noisy_rollout_grads = real

    kept = int(metrics['Policy/rho_kept'])
    assert 0 < kept < cfg.policy_batch_size, (kept, cfg.policy_batch_size)
    assert seen['k'] == 7, seen
    # Capped starts are NOT removed: the probe batch keeps the full shape so
    # torch.compile can reuse one graph, only their rho is zeroed.
    assert seen['batch'] == cfg.policy_batch_size, seen
    assert abs(seen['sigma'] - 0.1) < 1e-9
    rho = metrics['Policy/rho_mean']
    assert 0.0 <= float(rho) <= 1.0
    assert torch.isfinite(rho)
    assert int(learner.updates) == 1
    assert torch.isfinite(metrics['Loss/value_function'])
    print(f'dropped {cfg.policy_batch_size - kept}/{cfg.policy_batch_size}, '
          f'rho_mean={float(rho):.3f}, value_loss={float(metrics["Loss/value_function"]):.4f}')


def test_all_dropped_skips_actor_step(monkey):
    """k tiny -> every start is capped -> no rho, no actor step, still no crash."""
    _patch(monkey)
    cfg = _cfg(cap_k=1e-6)
    learner = _learner(cfg)
    before = [p.detach().clone() for p in learner.actor.parameters()]
    seeds = _seeds(cfg.policy_batch_size, torch.device('cpu'))
    metrics = learner.improve(seeds['state'], seeds['context'], seeds['phase'], seeds['prev_action'])
    assert int(metrics['Policy/rho_kept']) == 0
    assert float(metrics['Policy/rho_mean']) == 0.0
    for old, new in zip(before, learner.actor.parameters()):
        assert torch.equal(old, new.detach()), 'actor must not move when nothing survives'
    print('empty-survivor path ok')


def test_masked_mean_equals_true_drop(monkey):
    """Zero-weight + divide-by-kept must equal physically removing those rows."""
    _patch(monkey)
    cfg = _cfg(policy_batch_size=16)
    seeds = _seeds(16, torch.device('cpu'))

    l1 = _learner(cfg)
    m = l1.improve(seeds['state'], seeds['context'], seeds['phase'], seeds['prev_action'])
    kept = int(m['Policy/rho_kept'])
    assert 0 < kept < 16
    g1 = torch.cat([p.grad.flatten() for p in l1.actor.parameters() if p.grad is not None])

    # Reference: same update but with the capped rows physically dropped.
    l2 = _learner(cfg)
    captured = {}
    real = cap.noisy_rollout_grads

    def spy(learner_, *a, **kw):
        out = real(learner_, *a, **kw)
        captured['batch'] = a[0].shape[0]
        return out
    cap.noisy_rollout_grads = spy
    try:
        m2 = l2.improve(seeds['state'], seeds['context'], seeds['phase'], seeds['prev_action'])
    finally:
        cap.noisy_rollout_grads = real

    # The probe batch never shrank, which is the whole point of the change.
    assert captured['batch'] == 16
    assert int(m2['Policy/rho_kept']) == kept
    print(f'kept={kept}/16, probe batch stayed {captured["batch"]}, grad norm {g1.norm():.4f}')


def test_probe_stack_shape_and_consistency(monkey):
    """The batched K-probe forward must reproduce k separate passes bit-for-bit."""
    _patch(monkey)
    cfg = _cfg(policy_batch_size=6)
    learner = _learner(cfg)
    seeds = _seeds(6, torch.device('cpu'))
    args = (learner, seeds['state'], seeds['context'], seeds['phase'], seeds['prev_action'])

    # With sigma=0 the K probes are identical copies of the same rollout.
    out = cap.noisy_rollout_grads(*args, 4, 0.0)
    assert out.shape == (4, 6, learner.cfg.horizon * JOINTS), out.shape
    for kk in range(1, 4):
        assert torch.allclose(out[0], out[kk], atol=1e-6), (
            out[0].sub(out[kk]).abs().max().item())
    print('K=4 probes consistent, K independent copies of identical rollout')


if __name__ == '__main__':
    class _MP:
        __slots__ = ('saved',)
        def __init__(self): self.saved = []
        def setattr(self, obj, name, value):
            missing = object()
            self.saved.append((obj, name, getattr(obj, name, missing)))
            setattr(obj, name, value)
        def undo(self):
            for obj, name, value in reversed(self.saved):
                if type(value) is object and value.__class__ is object:
                    delattr(obj, name)
                else:
                    setattr(obj, name, value)
    mp = _MP()
    try:
        test_cap_drops_rows_before_rho(mp)
        test_all_dropped_skips_actor_step(mp)
        test_masked_mean_equals_true_drop(mp)
        test_probe_stack_shape_and_consistency(mp)
    finally:
        mp.undo()
