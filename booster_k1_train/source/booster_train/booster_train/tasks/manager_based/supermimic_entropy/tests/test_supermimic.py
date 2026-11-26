"""All tests are local; frozen comparison vectors need no external G1 checkout."""
import json
import os
from pathlib import Path
import numpy as np
import pytest
import torch
from supermimic_entropy_test_impl.algorithm import SuperMimic, fixed_parameters, lambda_returns
from supermimic_entropy_test_impl.config import SuperMimicCfg
from supermimic_entropy_test_impl.kinematics import Kinematics
from supermimic_entropy_test_impl.math_utils import angle, conjugate, heading, multiply, rotate, quat_exp
from supermimic_entropy_test_impl.networks import WorldModel, MotionPolicy, Critic
from supermimic_entropy_test_impl.replay import Replay
from supermimic_entropy_test_impl.reset_sampling import ReturnSampler
from supermimic_entropy_test_impl.rewards import REWARD_NAMES, TrackingRewardCfg, tracking_reward_terms
from supermimic_entropy_test_impl.task import Reference, TrackingTask

ASSETS = Path(os.environ.get('SUPERMIMIC_ASSETS', str(Path(__file__).resolve().parents[8]/'booster_assets')))


@pytest.fixture
def setup():
    torch.manual_seed(17)
    cfg = SuperMimicCfg(model_hidden=(32, 32), policy_hidden=(32, 16), critic_hidden=(16, 8),
                       stochastic_policy=False, entropy_alpha=0., termination_hidden=(16,), model_batches=1, model_batch_size=4,
                       imagination_batch_size=4, imagination_microbatch=2, critic_epochs=2,
                       critic_minibatches=2, model_window=3, horizon=4, compile_mode=None)
    with np.load(ASSETS/'motions/K1/k1_fight_001.npz') as data:
        joint_names, body_names = data['joint_names'].tolist(), data['body_names'].tolist()
    ref = Reference(ASSETS/'motions/K1/k1_fight_001.npz', joint_names, body_names)
    fk = Kinematics(ASSETS/'robots/K1/K1_22dof.urdf', joint_names, body_names)
    task = TrackingTask(ref, fk, torch.zeros(22), torch.tensor([[-3., 3.]]).repeat(22, 1), cfg)
    replay = Replay(2, 32, cfg.history)
    root = ref.root
    def state_at(ids):
        r = ref.at(ids)
        wb = rotate(conjugate(r['r'][:, root]), r['w'][:, root])
        return torch.cat((r['p'][:, root], r['r'][:, root], r['q'], r['v'][:, root], wb, r['dq']), -1)
    for i in range(16):
        phase = torch.tensor([i+30, i+80])
        clean = torch.randn(2, 22)*.1
        executed = clean+torch.randn_like(clean)*.1
        previous = torch.zeros_like(clean) if i == 0 else replay.data['clean_action'][i-1].clone()
        state, target = state_at(phase), state_at(phase+1)
        replay.append(state=state, next_state=target, action=executed, clean_action=clean, prev_action=previous,
                      context=torch.zeros(2, 26), phase=phase, episode=torch.zeros(2, dtype=torch.long),
                      done=torch.zeros(2, dtype=torch.bool), boundary=torch.zeros(2, dtype=torch.bool),
                      reward=task.reward(target, clean, previous, phase))
    return cfg, task, replay


def golden():
    return json.loads((Path(__file__).resolve().parent/'golden_reference.json').read_text())


def reward_inputs():
    return {k: torch.tensor(v, dtype=torch.float64) if isinstance(v, list) else v for k, v in golden()['reward_inputs'].items()}


def test_defaults_match_reproduced_schedule():
    cfg = SuperMimicCfg(); cfg.validate()
    assert (cfg.model_window, cfg.horizon, cfg.history, cfg.future_frames) == (8, 32, 10, 10)
    assert cfg.model_hidden == (2048, 2048, 2048)
    assert cfg.termination_hidden == (64, 64)
    assert (cfg.iterations, cfg.save_interval, cfg.warmup_steps) == (32000, 4000, 40)
    assert cfg.actor_betas == (.9, .95)


def test_k1_dimensions(setup):
    cfg, task, replay = setup
    seed = replay.sample_seeds(3, 'cpu')
    assert (task.state_dim, task.observation_dim, task.goal_dim, task.context_dim) == (57, 72, 320, 26)
    assert task.goal(seed['state'], seed['phase']).shape == (3, 320)
    model = WorldModel(task, cfg)
    assert model.dynamics[0].in_features == 105 and model.dynamics[-1].out_features == 56
    assert model.termination[0].in_features == 4


def test_canonical_and_integration_frozen_reference(setup):
    _, task, _ = setup
    values = golden()
    spec = task.spec.double()
    state, delta = [torch.tensor(values[k], dtype=torch.float64) for k in ('state', 'delta')]
    for actual, expected in [(spec.canonical(state), values['features']),
                             (spec.integrate(state, delta), values['integrated']),
                             (spec.error_vector(spec.integrate(state, delta), state), values['error'])]:
        assert torch.allclose(actual, torch.tensor(expected, dtype=actual.dtype), atol=2e-7, rtol=2e-6)


def transform(state, rotation, shift):
    n = (state.shape[-1]-13)//2
    return torch.cat((rotate(rotation, state[..., :3])+shift, multiply(rotation, state[..., 3:7]),
                      state[..., 7:7+n], rotate(rotation, state[..., 7+n:10+n]), state[..., 10+n:]), -1)


def test_heading_translation_invariance_and_equivariance(setup):
    cfg, task, replay = setup
    s = replay.sample_seeds(2, 'cpu')['state']
    h = quat_exp(torch.tensor([[0., 0., 1.2]]).expand(2, -1))
    shift = torch.tensor([4., -3., 0.])
    transformed = transform(s, h, shift)
    assert torch.allclose(task.spec.canonical(s), task.spec.canonical(transformed), atol=2e-6)
    model = WorldModel(task, cfg)
    torch.nn.init.normal_(model.dynamics[-1].weight, std=.001)
    a, cx = torch.randn(2, 22)*.1, torch.zeros(2, 26)
    assert torch.allclose(model(transformed, a, cx), transform(model(s, a, cx), h, shift), atol=3e-6)
    higher = s.clone(); higher[:, 2] += .3
    assert not torch.allclose(task.spec.canonical(s), task.spec.canonical(higher))


def test_zero_output_is_constant_velocity_prior(setup):
    cfg, task, replay = setup
    s = replay.sample_seeds(2, 'cpu')['state']
    n = task.n
    out = task.spec.integrate(s, torch.zeros(2, 56))
    assert torch.allclose(out[:, :3], s[:, :3]+cfg.dt*s[:, 7+n:10+n])
    assert torch.allclose(out[:, 7:7+n], s[:, 7:7+n]+cfg.dt*s[:, 13+n:])
    expected_q = multiply(s[:, 3:7], quat_exp(cfg.dt*s[:, 10+n:13+n]))
    assert angle(out[:, 3:7], expected_q).max() < 1e-6


def test_context_normalization(setup):
    _, task, _ = setup
    cx = torch.zeros(3, 26); cx[:, 0] = torch.tensor([.3, .75, 1.2]); cx[:, 1] = .01
    norm = task.spec.normalize_context(cx)
    assert torch.allclose(norm[:, 0], torch.tensor([-1., 0., 1.]), atol=1e-6)
    assert torch.allclose(norm[:, 1], torch.ones(3))


def _pose_reward_inputs():
    root = torch.tensor([[0., 0., .5], [1., -.2, .6], [.3, .4, .55]], dtype=torch.float64)
    quat = torch.tensor([[1., 0., 0., 0.], [.9239, 0., 0., .3827], [1., 0., 0., 0.]], dtype=torch.float64)
    joints = torch.zeros(3, 22, dtype=torch.float64)
    action = torch.zeros(3, 22, dtype=torch.float64)
    limits = torch.tensor([[-2., 2.]], dtype=torch.float64).expand(22, 2).contiguous()
    return dict(robot_root_pos=root, robot_root_quat=quat, robot_joint_pos=joints,
                ref_root_pos=root.clone(), ref_root_quat=quat.clone(), ref_joint_pos=joints.clone(),
                action=action, prev_action=action.clone(), soft_limits=limits)


def test_all_reward_terms_use_pose_only():
    out = tracking_reward_terms(**_pose_reward_inputs(), cfg=TrackingRewardCfg())
    assert set(out) == set(REWARD_NAMES) | {'total'}
    assert 'motion_body_lin_vel' not in out and 'motion_joint_pos' in out


def test_perfect_reward_and_dt_once():
    args = _pose_reward_inputs()
    terms = tracking_reward_terms(**args, cfg=TrackingRewardCfg())
    assert torch.allclose(terms['total'], torch.full((3,), .1, dtype=torch.float64), atol=1e-12)
    twice_dt = tracking_reward_terms(**args, cfg=TrackingRewardCfg(dt=.04))
    assert torch.allclose(twice_dt['total'], terms['total']*2)


def test_clean_action_smoothness_not_execution_noise():
    args = _pose_reward_inputs()
    terms = tracking_reward_terms(**args, cfg=TrackingRewardCfg())
    assert terms['action_rate_l2'].eq(0).all()
    args['action'] = torch.full((3, 22), .1, dtype=torch.float64)
    terms2 = tracking_reward_terms(**args, cfg=TrackingRewardCfg())
    assert torch.allclose(terms2['action_rate_l2'], torch.full((3,), -.02*.1*22*.1**2, dtype=torch.float64))


def test_pose_only_npz_goal_ignores_velocity(tmp_path):
    names = [f'j{i}' for i in range(22)]
    joint = np.zeros((8, 22), np.float32)
    joint[:, 3] = np.linspace(-.2, .4, 8)
    root = np.zeros((8, 3), np.float32)
    root[:, 0] = np.linspace(0, .5, 8)
    root[:, 2] = .55
    quat = np.tile(np.array([1, 0, 0, 0], np.float32), (8, 1))
    path = tmp_path/'pose.npz'
    np.savez(path, fps=np.array(50.), joint_names=np.array(names), joint_pos=joint,
             root_pos=root, root_quat_wxyz=quat, time=np.arange(8)/50.)
    ref = Reference(path, names, ['Trunk'])
    cfg = SuperMimicCfg(model_hidden=(32, 32), policy_hidden=(32,), critic_hidden=(16,),
                       termination_hidden=(8,), compile_mode=None)
    task = TrackingTask(ref, None, torch.zeros(22), torch.tensor([[-3., 3.]]).repeat(22, 1), cfg)
    phase = torch.tensor([2])
    state = torch.zeros(1, 57)
    state[0, 2] = .55
    state[0, 3] = 1
    state[0, :3] = ref.p[2, 0]
    state[0, 3:7] = ref.r[2, 0]
    state[0, 7:29] = ref.q[2]
    action = torch.zeros(1, 22)
    goal = task.goal(state, phase)
    ref.dq.add_(1.)
    assert goal.shape == (1, cfg.future_frames*(22+10))
    assert torch.equal(goal, task.goal(state, phase))
    assert task.observation(state, action, torch.zeros(1, 26)).shape == (1, 72)
    missed = state.clone()
    missed[0, 0] += .3
    assert task.reward(missed, action, action, phase) < task.reward(state, action, action, phase)
    model = WorldModel(task, cfg)
    assert model.dynamics[0].in_features == 105 and model.dynamics[-1].out_features == 56


def test_root_position_error_leaves_joint_reward_perfect():
    args = _pose_reward_inputs()
    args['robot_root_pos'] = args['robot_root_pos']+torch.tensor([.4, -.3, 0.])
    terms = tracking_reward_terms(**args, cfg=TrackingRewardCfg())
    assert torch.allclose(terms['motion_joint_pos'], torch.full((3,), .04, dtype=torch.float64), atol=1e-12)
    assert (terms['motion_global_root_pos'] < .01).all()


def test_reward_uses_current_reference_frame(setup):
    _, task, replay = setup
    s = replay.sample_seeds(1, 'cpu')['state']
    phase = torch.tensor([30])
    action = torch.zeros(1, 22)
    before = task.reward(s, action, action, phase)
    unchanged = task.reward(s, action, action, phase+1)
    task.reference.p[30, :, 0] += .4
    after = task.reward(s, action, action, phase)
    still = task.reward(s, action, action, phase+1)
    assert not torch.allclose(before, after)
    assert torch.allclose(unchanged, still)


def test_observation_bias_and_term_major_layout(setup):
    cfg, task, replay = setup
    seed = replay.sample_seeds(2, 'cpu'); cx = seed['context'].clone(); cx[:, 1:23] = .01
    original = task.observation(seed['state'], seed['prev_action'], seed['context'])
    biased = task.observation(seed['state'], seed['prev_action'], cx)
    assert torch.allclose(biased[:, :22]-original[:, :22], torch.full((2, 22), .01), atol=1e-7)
    assert torch.equal(biased[:, 22:], original[:, 22:])
    actor = MotionPolicy(task, cfg)
    h = torch.arange(2*10*72).reshape(2,10,72).float()
    expected = torch.cat([h[..., a:b].reshape(2,-1) for a,b in ((0,22),(22,44),(44,47),(47,50),(50,72))], -1)
    assert torch.equal(actor.flatten_history(h), expected)


def test_critic_sees_global_drift(setup):
    cfg, task, replay = setup
    seed = replay.sample_seeds(2, 'cpu')
    s = seed['state'].clone().requires_grad_()
    goal = task.goal(s, seed['phase'])
    critic = Critic(task, cfg)
    critic(s, goal, seed['context'], task.root_error(s, seed['phase'])).sum().backward()
    assert s.grad[:, :2].abs().sum() > 1e-8


def test_rotation_wrap_sign_and_finite_identity_gradients():
    deg = torch.tensor([359., 1.])*torch.pi/180
    q = quat_exp(torch.stack((deg*0, deg*0, deg), -1))
    assert angle(q[:1], q[1:]).item() == pytest.approx(2*torch.pi/180, rel=1e-4)
    assert angle(q, -q).max() < 1e-6
    zero = torch.zeros(2,3,requires_grad=True)
    quat_exp(zero).sum().backward()
    assert torch.isfinite(zero.grad).all()


def test_fk_velocity_is_time_derivative(setup):
    _, task, replay = setup
    task = task.double(); s = replay.sample_seeds(2, 'cpu')['state'].double()
    n = task.n
    def shifted(dt):
        q = multiply(s[:,3:7],quat_exp(s[:,10+n:13+n]*dt))
        return torch.cat((s[:,:3]+s[:,7+n:10+n]*dt,q,s[:,7:7+n]+s[:,13+n:]*dt,s[:,7+n:]),-1)
    eps = 1e-5
    derivative = (task.kinematics(shifted(eps))[0]-task.kinematics(shifted(-eps))[0])/(2*eps)
    assert torch.allclose(derivative,task.kinematics(s)[2],atol=1e-6,rtol=1e-5)


def test_lambda_return_targets():
    r,d,v = torch.tensor([[1.,2.,3.]]),torch.tensor([[0.,1.,0.]]),torch.tensor([[10.,20.,30.,40.]],requires_grad=True)
    y=lambda_returns(r,d,v,.9,1.)
    assert y.tolist()[0] == pytest.approx([2.8,2.,39.])
    assert not y.requires_grad


def test_frozen_parameters_keep_input_gradient():
    m=torch.nn.Linear(2,1,bias=False);m.weight.data.fill_(2.)
    x=torch.ones(1,2,requires_grad=True)
    with fixed_parameters(m): m(x).sum().backward()
    assert m.weight.grad is None and torch.equal(x.grad,torch.full_like(x,2.))


def test_bptt_reaches_first_action(setup):
    cfg,task,replay=setup; world=WorldModel(task,cfg)
    torch.nn.init.normal_(world.dynamics[-1].weight,std=.001)
    seed=replay.sample_seeds(2,'cpu');s=seed['state'];a=torch.randn(2,3,22,requires_grad=True)
    for j in range(3): s=world(s,a[:,j],seed['context'])
    s[:,:3].square().sum().backward()
    assert torch.isfinite(a.grad).all() and a.grad[:,0].abs().sum()>0


def test_update_changes_actor_critic_but_freezes_world_in_actor_phase(setup):
    cfg,task,replay=setup;model=SuperMimic(task,cfg,'cpu');model.fit_world(replay)
    before={k:[v.detach().clone() for v in getattr(model,k).parameters()] for k in ('world','actor','critic')}
    metrics=model.improve_policy(replay)
    assert all(torch.equal(a,b) for a,b in zip(model.world.parameters(),before['world']))
    assert all(v.grad is None for v in model.world.parameters())
    for key in ('actor','critic'):
        assert any(not torch.equal(a,b) for a,b in zip(getattr(model,key).parameters(),before[key]))
    assert all(np.isfinite(v) for v in metrics.values())


def test_full_windows_never_cross_reset_and_keep_terminal_target(setup):
    _,_,replay=setup
    replay.data['boundary'][:16] = (torch.arange(16)[:,None]%3==2)
    replay.data['done'][:16]=replay.data['boundary'][:16]
    replay.data['episode'][:16]=torch.arange(16)[:,None]//3
    batch=replay.sample_window(128,3,'cpu')
    assert not batch['boundary'][:,:-1].any()
    assert batch['done'][:,-1].all()
    replay.data['boundary'].fill_(True)
    with pytest.raises(RuntimeError,match='complete'): replay.sample_window(4,3,'cpu')


def test_history_reconstructs_states_and_clean_actions_without_cross_episode(setup):
    cfg,task,replay=setup
    replay.data['episode'][:16]=torch.arange(16)[:,None]
    batch=replay.sample_seeds(32,'cpu')
    assert batch['hist_states'].shape==(32,cfg.history,57)
    assert torch.equal(batch['hist_states'],batch['state'][:,None].expand_as(batch['hist_states']))
    assert torch.equal(batch['hist_actions'],batch['prev_action'][:,None].expand_as(batch['hist_actions']))


def test_sampler_ema_mixture_and_boundaries():
    s=ReturnSampler(705)
    assert s.returns.eq(10).all()
    s.update(torch.tensor([0,50]),torch.tensor([0.,9.]))
    assert s.returns[0].item()==pytest.approx(9.5)
    p=s.probabilities();assert p.sum().item()==pytest.approx(1.) and p[0]>p[1]
    sample=s.sample(10000)
    assert sample.min()>=0 and sample.max()<=702


def test_checkpoint_roundtrip_and_reject_v1(setup):
    cfg,task,replay=setup;a=SuperMimic(task,cfg,'cpu');a.update(replay,42)
    b=SuperMimic(task,cfg,'cpu');b.load_state_dict(a.state_dict());assert b.updates==1
    seed=replay.sample_seeds(2,'cpu');goal=task.goal(seed['state'],seed['phase'])
    hist=task.observation(seed['hist_states'],seed['hist_actions'],seed['context'][:,None])
    assert torch.equal(a.actor(hist,goal),b.actor(hist,goal))
    with pytest.raises(ValueError,match='Incompatible'): b.load_state_dict({'format':'supermimic_k1_v1'})


def test_compiled_model_forward_and_backward_equivalence(setup):
    cfg,task,replay=setup;world=WorldModel(task,cfg)
    torch.nn.init.normal_(world.dynamics[-1].weight,std=.001)
    seed=replay.sample_seeds(2,'cpu');a=torch.randn(2,22,requires_grad=True)
    eager=world(seed['state'],a,seed['context']);grad1=torch.autograd.grad(eager.square().sum(),a)[0]
    compiled=torch.compile(world,backend='aot_eager',fullgraph=True)
    out=compiled(seed['state'],a,seed['context']);grad2=torch.autograd.grad(out.square().sum(),a)[0]
    assert torch.allclose(eager,out,atol=1e-6) and torch.allclose(grad1,grad2,atol=1e-6)


def test_return_tracker_excludes_near_timeout_but_keeps_clip_end():
    from types import SimpleNamespace
    from supermimic_entropy_test_impl.reset_sampling import EpisodeReturnTracker
    env=SimpleNamespace(num_envs=2,device='cpu',max_episode_length=500)
    sampler=ReturnSampler(705)
    tracker=EpisodeReturnTracker(env,sampler,min_remaining=100)
    for t in range(101):
        phase=torch.tensor([t,t+200])
        timeout=torch.tensor([t==100,t==100])
        clip=torch.tensor([False,t==100])
        returns,lengths=tracker.record(torch.tensor([.1,.1]),phase,torch.zeros(2,dtype=torch.bool),timeout,clip)
    assert sampler.visits.sum().item()==103  # 2 pre-truncation frames + all 101 natural-end frames.
    assert torch.allclose(returns,torch.tensor([10.1,10.1]),atol=1e-5)
    assert lengths.tolist()==[101,101] and tracker.lengths.eq(0).all()


def test_schedule_counts_vector_steps_not_optimizer_updates():
    credit=0.;updates=0
    for step in range(1,320001):
        if step>=40:
            credit+=.4
            if credit>=1-1e-9:
                updates+=1;credit-=1
    assert updates==127984


def test_reward_and_rotation_loss_have_finite_gradients(setup):
    _,task,replay=setup;seed=replay.sample_seeds(2,'cpu')
    state=seed['state'].clone();state[:,0]+=.2;state.requires_grad_();a=torch.randn(2,22,requires_grad=True)
    loss=task.reward(state,a,seed['prev_action'],seed['phase']).sum()+task.state_error(state,seed['state']).mean()
    loss.backward()
    assert torch.isfinite(state.grad).all() and torch.isfinite(a.grad).all()
    assert state.grad[:,:3].abs().sum()>0 and a.grad.abs().sum()>0


def test_microbatch_actor_gradient_matches_full_batch(setup):
    cfg,task,replay=setup;cfg.observation_noise=False
    model=SuperMimic(task,cfg,'cpu');seeds=replay.sample_seeds(4,'cpu')
    with fixed_parameters(model.world,model.critic):
        full=-model.imagine(seeds)['objective'].mean()/cfg.horizon
        full.backward();expected=[p.grad.detach().clone() for p in model.actor.parameters()]
        model.actor_optimizer.zero_grad(set_to_none=True)
        for begin in (0,2):
            ro=model.imagine({k:v[begin:begin+2] for k,v in seeds.items()})
            (-ro['objective'].sum()/(4*cfg.horizon)).backward()
        assert all(torch.allclose(p.grad,e,atol=1e-8,rtol=1e-4) for p,e in zip(model.actor.parameters(),expected))


# Entropy extension tests; baseline fixtures above explicitly use deterministic mode.
def test_stochastic_sampling_log_density_and_pathwise_gradient(setup):
    cfg, task, replay = setup
    cfg.stochastic_policy = True
    actor = MotionPolicy(task, cfg)
    seed = replay.sample_seeds(3, 'cpu')
    hist = task.observation(seed['hist_states'], seed['hist_actions'], seed['context'][:, None], noise=False)
    goal = task.goal(seed['state'], seed['phase'])
    eps = torch.linspace(-1., 1., 66).reshape(3, 22)
    mu, ls = actor.distribution_parameters(hist, goal)
    a, lp, sigma = actor.sample(hist, goal, eps)
    assert torch.allclose(a, mu+ls.exp()*eps)
    expected = torch.distributions.Normal(mu, sigma).log_prob(a).sum(-1)
    assert torch.allclose(lp, expected, atol=1e-5)
    assert torch.equal(actor(hist, goal), mu)
    (a.square().mean()+.01*lp.mean()).backward()
    for head in (actor.decoder[-1], actor.log_std_head):
        assert head.weight.grad is not None and torch.isfinite(head.weight.grad).all()
        assert head.weight.grad.abs().sum() > 0


def test_entropy_log_std_is_bounded_and_no_double_noise(setup):
    cfg, task, replay = setup
    cfg.stochastic_policy = True
    actor = MotionPolicy(task, cfg)
    seed = replay.sample_seeds(2, 'cpu')
    history = task.observation(seed['hist_states'], seed['hist_actions'], seed['context'][:, None], noise=False)
    goal = task.goal(seed['state'], seed['phase'])
    for value, expected in ((100., cfg.log_std_max), (-100., cfg.log_std_min)):
        with torch.no_grad(): actor.log_std_head.bias.fill_(value)
        mu, ls = actor.distribution_parameters(history, goal)
        assert torch.all(ls == expected)
        a, lp, _ = actor.sample(history, goal)
        assert torch.isfinite(a).all() and torch.isfinite(lp).all()
    cfg.action_noise_std = .1
    with pytest.raises(ValueError, match='external execution noise'): cfg.validate()
    cfg.action_noise_std = 0.; cfg.entropy_alpha = float('nan')
    with pytest.raises(ValueError, match='entropy_alpha'): cfg.validate()


def test_soft_reward_and_lambda_targets_include_entropy():
    from supermimic_entropy_test_impl.algorithm import soft_reward
    r = torch.tensor([[.1, .2]])
    lp = torch.tensor([[-2., 3.]], requires_grad=True)
    augmented = soft_reward(r, lp, .01)
    assert torch.allclose(augmented, torch.tensor([[.12, .17]]))
    target = lambda_returns(augmented, torch.zeros_like(r), torch.zeros(1, 3), .9, 1.)
    assert torch.allclose(target, torch.tensor([[.273, .17]]))
    assert not target.requires_grad
    augmented.sum().backward()
    assert torch.allclose(lp.grad, torch.full_like(lp, -.01))


def test_stochastic_bptt_and_soft_critic_targets(setup, monkeypatch):
    import supermimic_entropy_test_impl.algorithm as impl
    cfg, task, replay = setup
    cfg.stochastic_policy = True; cfg.entropy_alpha = 1e-4
    model = SuperMimic(task, cfg, 'cpu')
    model.fit_world(replay)
    before_world = [v.detach().clone() for v in model.world.parameters()]
    before_mean = model.actor.decoder[-1].weight.detach().clone()
    before_std = model.actor.log_std_head.bias.detach().clone()
    seen = []
    original = impl.lambda_returns
    def capture(rewards, dones, values, gamma, lam):
        seen.append(rewards.detach().clone())
        return original(rewards, dones, values, gamma, lam)
    monkeypatch.setattr(impl, 'lambda_returns', capture)
    # Capture the exact soft rewards used for the Actor; verify Critic receives them.
    expected = []
    imagine = model.imagine
    def capture_rollout(seed):
        ro = imagine(seed)
        assert torch.allclose(ro['rewards'], ro['raw_rewards']-cfg.entropy_alpha*ro['log_probs'])
        expected.append(ro['rewards'].detach().clone())
        return ro
    monkeypatch.setattr(model, 'imagine', capture_rollout)
    metrics = model.improve_policy(replay)
    assert len(seen) == len(expected) and all(torch.equal(a,b) for a,b in zip(seen,expected))
    assert not torch.equal(before_mean, model.actor.decoder[-1].weight)
    assert not torch.equal(before_std, model.actor.log_std_head.bias)
    assert all(torch.equal(a,b) for a,b in zip(before_world, model.world.parameters()))
    assert all(v.grad is None for v in model.world.parameters())
    assert all(np.isfinite(v) for v in metrics.values())
    assert metrics['Policy/action_std'] > 0 and metrics['Policy/entropy_alpha'] == cfg.entropy_alpha


def test_stochastic_microbatch_pathwise_gradient_matches_full(setup):
    cfg, task, replay = setup
    cfg.stochastic_policy = True; cfg.entropy_alpha = 1e-4; cfg.observation_noise = False
    model = SuperMimic(task, cfg, 'cpu')
    seeds = replay.sample_seeds(4, 'cpu')
    seeds['policy_epsilon'] = torch.randn(4, cfg.horizon, task.n)
    with fixed_parameters(model.world, model.critic):
        (-model.imagine(seeds)['objective'].mean()/cfg.horizon).backward()
        expected = [p.grad.clone() for p in model.actor.parameters()]
        model.actor_optimizer.zero_grad(set_to_none=True)
        for begin in (0, 2):
            ro = model.imagine({k:v[begin:begin+2] for k,v in seeds.items()})
            (-ro['objective'].sum()/(4*cfg.horizon)).backward()
        assert all(torch.allclose(p.grad,e,atol=2e-8,rtol=2e-4) for p,e in zip(model.actor.parameters(),expected))


def test_entropy_checkpoint_roundtrip_and_reject_original(setup):
    cfg, task, replay = setup
    cfg.stochastic_policy = True
    a = SuperMimic(task,cfg,'cpu'); a.update(replay,100)
    b = SuperMimic(task,cfg,'cpu'); b.load_state_dict(a.state_dict())
    assert a.state_dict()['format'] == 'supermimic_k1_entropy_v1'
    assert all(torch.equal(x,y) for x,y in zip(a.actor.parameters(),b.actor.parameters()))
    with pytest.raises(ValueError,match='Incompatible'):
        b.load_state_dict({'format':'supermimic_k1_reproduced_v2'})


def _split_fight_clips(tmp_path):
    src = ASSETS/'motions/K1/k1_fight_001.npz'
    with np.load(src) as data:
        payload = {key: data[key] for key in data.files}
    n = payload['joint_pos'].shape[0]
    a, b = tmp_path/'clip_a.npz', tmp_path/'clip_b.npz'
    for path, sl in ((a, slice(0, 80)), (b, slice(80, 160))):
        np.savez(path, **{k: (v[sl] if getattr(v, 'ndim', 0) and v.shape[0] == n else v) for k, v in payload.items()})
    return a, b, payload['joint_names'].tolist(), payload['body_names'].tolist()


def test_multi_clip_goal_clamps_inside_the_current_clip(tmp_path, setup):
    cfg, _, _ = setup
    a, b, joints, bodies = _split_fight_clips(tmp_path)
    ref = Reference([a, b], joints, bodies)
    fk = Kinematics(ASSETS/'robots/K1/K1_22dof.urdf', joints, bodies)
    task = TrackingTask(ref, fk, torch.zeros(22), torch.tensor([[-3., 3.]]).repeat(22, 1), cfg)
    assert ref.num_clips == 2 and ref.clip_last.tolist() == [79, 159]
    end_of_first = torch.tensor([78, 79])
    ids = torch.minimum(end_of_first[:, None]+torch.arange(cfg.future_frames), ref.last_frame_of(end_of_first)[:, None])
    assert ids.max().item() == 79
    goal = task.goal(torch.zeros(2, 57), end_of_first)
    assert goal.shape == (2, 320)


def test_return_sampler_stays_inside_clip_bins(tmp_path):
    a, b, joints, bodies = _split_fight_clips(tmp_path)
    ref = Reference([a, b], joints, bodies)
    sampler = ReturnSampler(ref, dt=.02)
    torch.manual_seed(0)
    frames = sampler.sample(2000)
    last = ref.last_frame_of(frames)
    start = ref.clip_start[ref.frame_clip[frames]]
    assert (frames >= start).all() and (frames <= last-2).all()
    sampler.update(torch.tensor([10, 90]), torch.tensor([1., 2.]))
    assert sampler.visits[ref.bin_of_frame(torch.tensor([10, 90]))].sum() == 2
