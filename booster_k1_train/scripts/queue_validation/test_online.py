"""CPU tests for the original online learner's queue-enabled path."""

import importlib
from dataclasses import asdict
import json
import math
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import ModuleType, SimpleNamespace
import unittest

import torch

from core import SCHEMA, schedule as offline_schedule
from evaluate_finetune import load_online_pair
from finetune import sha256


SOURCE = Path(__file__).resolve().parents[2] / 'source/booster_train/booster_train'
PREFIX = 'booster_train.tasks.manager_based'


def sources():
    # Do not import the task registration tree on CPU-only machines.
    for package, path in (('booster_train', SOURCE), ('booster_train.tasks', SOURCE / 'tasks'),
                          (PREFIX, SOURCE / 'tasks/manager_based')):
        mod = ModuleType(package)
        mod.__path__ = [str(path)]
        sys.modules[package] = mod
    for name in ('supermimic_aligned', 'supermimic_legacy', 'supermimic_dr'):
        full = f'{PREFIX}.{name}'
        mod = ModuleType(full)
        mod.__path__ = [str(SOURCE / 'tasks/manager_based' / name)]
        sys.modules[full] = mod
    return lambda name: importlib.import_module(f'{PREFIX}.{name}')


class OnlineQueueTests(unittest.TestCase):
    def setUp(self):
        def relevant(key):
            return key == 'booster_train' or key.startswith('booster_train.')

        before = {key: value for key, value in sys.modules.copy().items() if relevant(key)}

        def restore():
            for key in list(sys.modules):
                if relevant(key):
                    sys.modules.pop(key)
            sys.modules.update(before)

        self.addCleanup(restore)
        self.src = sources()

    def test_equal_input_matches_archived_weights(self):
        old_type = self.src('supermimic_aligned.models').Dynamics
        queue_type = self.src('supermimic_dr.queue_dynamics').QueueDynamics
        j, c = 3, 10
        affine = torch.rand(j), torch.randn(j)
        old = old_type(j, c, [16, 16], *affine)
        old.state_norm.update(torch.randn(12, 10 + 2*j))
        old.action_norm.update(torch.randn(12, j))
        queue = queue_type(j, c, [16, 16], *affine, 4)
        queue.load_vanilla(old.state_dict())
        rep, action, context = torch.randn(5, 10 + 2*j), torch.randn(5, j), torch.randn(5, c)
        context[:, -1] = torch.linspace(0, 2, 5)
        history = old.proc(action)[:, None].expand(-1, 2, -1)
        count = torch.full((len(rep),), 2)
        torch.testing.assert_close(queue(rep, action, context, history, count), old(rep, action, context),
                                   atol=1e-6, rtol=1e-6)

    def test_step_delays_match_validated_experiment_and_keep_gradient(self):
        mod = self.src('supermimic_dr.queue_dynamics')
        model = mod.QueueDynamics(2, 9, [8], torch.ones(2), torch.zeros(2), 4)
        context = torch.zeros(5, 9)
        context[:, -1] = torch.linspace(0, 2, 5)
        lag = torch.arange(4, 9)
        history = torch.randn(5, 2, 2)
        count = torch.full((5,), 2)
        action = torch.randn(5, 2, requires_grad=True)
        expected = offline_schedule(action, history, count, lag, 4)
        actual = model.effective(action, context, history, count)
        torch.testing.assert_close(actual, expected)
        self.assertEqual(torch.autograd.grad(actual.sum(), action)[0].abs().sum().item(), 0)
        history, count = model.enqueue(action, history, count)
        later = model.effective(torch.zeros_like(action), context, history, count)
        self.assertEqual(torch.autograd.grad(later.sum(), action)[0][:, 0].tolist(), [4, 3, 2, 1, 0])
        history, count = model.enqueue(action, history, count, reset=lag < 7)
        self.assertEqual(count.tolist(), [0, 0, 0, 2, 2])
        self.assertTrue((history[:3] == 0).all().item())

    def test_real_delay_buffer_with_encoder_bias_and_selective_reset(self):
        try:
            from isaaclab.utils.buffers import DelayBuffer
        except ImportError as exc:
            self.skipTest(str(exc))
        lag = torch.arange(9, dtype=torch.int)
        model = self.src('supermimic_dr.queue_dynamics').QueueDynamics(
            3, 10, [8], torch.rand(3), torch.randn(3), 4)
        norm = self.src('supermimic_dr.context').normalize_context
        raw_context = torch.zeros(9, 10)
        raw_context[:, -1] = lag
        delay = DelayBuffer(history_length=8, batch_size=len(lag), device='cpu')
        delay.set_time_lag(lag)
        history = torch.zeros(9, 2, 3)
        count = torch.zeros(9, dtype=torch.long)
        for i in range(12):
            action = torch.randn(9, 3)
            bias = raw_context[:, 1:4].clone()
            sent = model.proc(action) - bias
            actual = torch.stack([delay.compute(sent) for _ in range(4)], 1)
            expected = model.effective(action, norm(raw_context), history, count) - bias[:, None]
            torch.testing.assert_close(actual, expected, atol=1e-6, rtol=0)
            reset = (lag + i) % 4 == 0
            delay.reset(reset.nonzero().flatten())
            history, count = model.enqueue(action, history, count, reset=reset)
            raw_context[reset, 1:4] = torch.randn_like(raw_context[reset, 1:4]) * 0.01

    def test_memory_wrap_keeps_initial_queue_paired_with_state(self):
        replay_type = self.src('supermimic_aligned.replay').Replay
        replay = replay_type(2, 5, start_fields=('queue_history', 'queue_count'))
        for i in range(9):
            x = torch.tensor([[2*i], [2*i + 1]])
            replay.append(state=x, action=x, context=x, prev_action=x, phase=x,
                          boundary=torch.tensor([i % 3 == 2, False]),
                          queue_history=(x * 10)[:, None], queue_count=x[:, 0] % 3)
        state, _, _, history, count = replay.sample_window(16, 3, 'cpu')
        torch.testing.assert_close(history[:, 0], state[:, 0] * 10)
        torch.testing.assert_close(count, state[:, 0, 0] % 3)
        seeds = replay.sample_seeds(16, 'cpu')
        torch.testing.assert_close(seeds['queue_history'][:, 0], seeds['state'] * 10)

    def test_paired_eval_rejects_mismatched_training_budget(self):
        config = asdict(self.src('supermimic_dr.config').DrCfg())
        with TemporaryDirectory() as folder:
            root = Path(folder)
            archive, motions, data = (root / sub for sub in ('archive', 'motion', 'cohort'))
            for path in (archive, motions, data):
                path.mkdir()
            (archive / 'agent.json').write_text(json.dumps(config))
            origin = archive / 'model_final.pt'
            torch.save(dict(steps=32000, actor={}), origin)
            digest = sha256(origin)
            torch.save(dict(meta=dict(schema=SCHEMA, checkpoint_sha256=digest, motion_dir=str(motions)),
                            rows={}), data / 'transitions.pt')
            args = SimpleNamespace(archive=archive, motion_dir=motions, data_dir=data,
                                   vanilla_checkpoint=root / 'a.pt', queue_checkpoint=root / 'b.pt')

            def checkpoint(path, mode, step):
                torch.save(dict(steps=step, actor={}, config={**config, 'online_world': mode},
                                online_study=dict(world=mode, archive_sha256=digest, archive_step=32000)), path)

            checkpoint(args.vanilla_checkpoint, 'vanilla', 36000)
            checkpoint(args.queue_checkpoint, 'queue', 36001)
            with self.assertRaisesRegex(ValueError, 'same configuration and step budget'):
                load_online_pair(args)
            checkpoint(args.queue_checkpoint, 'queue', 36000)
            pair, base, _ = load_online_pair(args)
            self.assertEqual((base['steps'], pair['update']), (32000, 4000))
            self.assertEqual(set(pair['actors']), {'A_vanilla', 'B_queue'})

    def test_online_model_and_policy_update(self):
        cfg = self.src('supermimic_dr.config').DrCfg(online_world='queue')
        cfg.smoke()
        cfg.validate()
        mod = self.src('supermimic_aligned.models')
        goals = self.src('supermimic_aligned.representation').archived_goals_from_reference
        queue_type = self.src('supermimic_dr.queue_dynamics').QueueDynamics
        learner_type = self.src('supermimic_aligned.learner').Learner
        n, b, t = 3, 4, 6
        c, rep = n + 7, 10 + 2*n
        q = torch.arange(t*n, dtype=torch.float32).reshape(t, n) / 30
        xy = torch.zeros(t, 1, 3)
        quat = torch.zeros(t, 1, 4)
        quat[..., 0] = 1
        reference = SimpleNamespace(root=0, p=xy, r=quat, v=xy, w=xy, q=q, dq=q + 1,
                                    at=lambda idx: dict(p=xy[idx], r=quat[idx], v=xy[idx], w=xy[idx]),
                                    last_frame_of=lambda i: torch.full_like(i, t-1))

        def kinematics(state):
            return (state[:, None, :3], state[:, None, 3:7], state[:, None, 7+n:10+n],
                    state[:, None, 10+n:13+n])

        dyn = queue_type(n, c, cfg.dynamics_hidden, torch.full((n,), 0.3), torch.zeros(n), 4)
        actor = mod.Actor(n, cfg.goal_frames * (2*n+6), cfg.latent_dim, cfg.actor_hidden)
        critic = mod.Critic(rep + cfg.goal_frames * (2*n+9) + c, cfg.critic_hidden)
        learner = learner_type(dyn, actor, critic, reference, kinematics,
                               torch.tensor([[-2., 2.]] * n), cfg, torch.device('cpu'))
        learner.goal_features = goals
        states = torch.zeros(b, t, 13 + 2*n)
        states[..., 3] = 1
        actions, history = torch.randn(b, t, n) * 0.05, torch.zeros(b, 2, n)
        context, count = torch.zeros(b, c), torch.full((b,), 2)
        context[:, -1] = 2
        phase = torch.zeros(b, dtype=torch.long)
        _, actor_goal = goals(reference, phase, states[:, 0, :3], states[:, 0, 3:7], 2, 1)
        torch.testing.assert_close(actor_goal[0, :4*n], torch.cat([q[:2], q[:2] + 1], -1).flatten())
        initial_world, initial_actor = dyn.net[0].weight.clone(), actor.mean_head.weight.clone()
        world = learner.fit_world(states, actions, context, history, count)
        policy = learner.improve(states[:, 0], context, phase, actions[:, 0], queue=(history, count))
        self.assertTrue(all(torch.isfinite(x) for x in (*world.values(), *policy.values())))
        self.assertFalse(torch.equal(initial_world, dyn.net[0].weight))
        self.assertFalse(torch.equal(initial_actor, actor.mean_head.weight))
        self.assertEqual(learner.updates, 2)

    def _tiny_queue_setup(self, cap_mode='off', cap_k=10.0, horizon=4,
                          stochastic=False, init_std=0.15):
        cfg = self.src('supermimic_dr.config').DrCfg(
            online_world='queue', cap_mode=cap_mode, cap_k=cap_k, horizon=horizon)
        cfg.smoke()
        cfg.horizon = horizon
        cfg.cap_mode = cap_mode
        cfg.cap_k = cap_k
        if stochastic:
            cfg.stochastic_policy = True
            cfg.action_noise_std = 0.0
            cfg.log_std_init = math.log(init_std)
        cfg.validate()
        mod = self.src('supermimic_aligned.models')
        goals = self.src('supermimic_aligned.representation').archived_goals_from_reference
        queue_type = self.src('supermimic_dr.queue_dynamics').QueueDynamics
        learner_type = self.src('supermimic_aligned.learner').Learner
        n, b, t = 3, 6, horizon + 4
        c, rep = n + 7, 10 + 2*n
        q = torch.arange(t*n, dtype=torch.float32).reshape(t, n) / 20
        xy = torch.zeros(t, 1, 3)
        quat = torch.zeros(t, 1, 4)
        quat[..., 0] = 1
        reference = SimpleNamespace(root=0, p=xy, r=quat, v=xy, w=xy, q=q, dq=q + 1,
                                    at=lambda idx: dict(p=xy[idx], r=quat[idx], v=xy[idx], w=xy[idx]),
                                    last_frame_of=lambda i: torch.full_like(i, t - 1))

        def kinematics(state):
            return (state[:, None, :3], state[:, None, 3:7], state[:, None, 7+n:10+n],
                    state[:, None, 10+n:13+n])

        torch.manual_seed(123)
        dyn = queue_type(n, c, cfg.dynamics_hidden, torch.full((n,), 0.3), torch.zeros(n), 4)
        actor = mod.Actor(n, cfg.goal_frames * (2*n+6), cfg.latent_dim, cfg.actor_hidden,
                          stochastic=cfg.stochastic_policy,
                          log_std_min=cfg.log_std_min, log_std_max=cfg.log_std_max,
                          log_std_init=cfg.log_std_init)
        critic = mod.Critic(rep + cfg.goal_frames * (2*n+9) + c, cfg.critic_hidden)
        learner = learner_type(dyn, actor, critic, reference, kinematics,
                               torch.tensor([[-2., 2.]] * n), cfg, torch.device('cpu'))
        learner.goal_features = goals
        state = torch.zeros(b, 13 + 2*n)
        state[:, 3] = 1
        state[:, 7:7+n] = torch.linspace(-0.5, 1.5, b)[:, None]
        context = torch.zeros(b, c)
        context[:, -1] = torch.linspace(0.0, 2.0, b)  # delays 4..8
        phase = torch.zeros(b, dtype=torch.long)
        prev = torch.randn(b, n) * 0.1
        history = torch.randn(b, 2, n) * 0.1
        count = torch.full((b,), 2)
        return learner, (state, context, phase, prev, history, count)

    def test_cap_with_queue_matches_uncapped_and_truncates_grads(self):
        uncapped, batch = self._tiny_queue_setup(cap_mode='off', horizon=4)
        capped, batch_cap = self._tiny_queue_setup(cap_mode='hard', cap_k=1e9, horizon=4)
        state, context, phase, prev, history, count = batch
        m_uncap = uncapped.improve(state, context, phase, prev, queue=(history, count))
        m_cap = capped.improve(state, context, phase, prev, queue=(history, count))
        self.assertEqual(float(m_cap['Policy/cap_binding']), 0.0)
        self.assertAlmostEqual(float(m_cap['Policy/imagined_return']),
                               float(m_uncap['Policy/imagined_return']), places=5)
        for (_, p1), (_, p2) in zip(uncapped.actor.named_parameters(), capped.actor.named_parameters()):
            torch.testing.assert_close(p1, p2, atol=1e-5, rtol=1e-5)

        # Strict cap_k < 1 forces truncation on above-median trajectories and keeps queue grads active.
        tight, _ = self._tiny_queue_setup(cap_mode='hard', cap_k=0.5, horizon=4)
        state_skew = state.clone()
        state_skew[-1, 7:10] = 3.0
        context_a = context.clone()
        context_b = context.clone()
        context_b[:, -1] = 2.0  # all 8-step lag
        grads_a = torch.stack(tight.rollout_grads(state_skew, context_a, phase, prev, queue=(history, count)), 0)
        grads_b = torch.stack(tight.rollout_grads(state_skew, context_b, phase, prev, queue=(history, count)), 0)
        self.assertGreater((grads_a - grads_b).abs().max().item(), 1e-6)
        before = tight.actor.mean_head.weight.clone()
        metrics = tight.improve(state_skew, context_a, phase, prev, queue=(history, count))
        self.assertGreater(float(metrics['Policy/cap_binding']), 0.0)
        self.assertTrue(all(torch.isfinite(torch.as_tensor(v)).all().item() for v in metrics.values()))
        self.assertFalse(torch.equal(before, tight.actor.mean_head.weight))

    def test_matched_seed_preserves_actor_and_critic_init(self):
        mod = self.src('supermimic_aligned.models')
        queue_type = self.src('supermimic_dr.queue_dynamics').QueueDynamics
        n, c = 4, 11
        rep = 10 + 2*n
        scale, offset = torch.full((n,), 0.3), torch.zeros(n)

        torch.manual_seed(42)
        dyn_v = mod.Dynamics(n, c, (32, 32), scale, offset)
        actor_v = mod.Actor(n, 2 * (2*n + 6), 32, (32, 16))
        critic_v = mod.Critic(rep + 2 * (2*n + 9) + c, (32, 16))

        torch.manual_seed(42)
        dyn_q = queue_type(n, c, (32, 32), scale, offset, 4)
        actor_q = mod.Actor(n, 2 * (2*n + 6), 32, (32, 16))
        critic_q = mod.Critic(rep + 2 * (2*n + 9) + c, (32, 16))

        for k in actor_v.state_dict():
            torch.testing.assert_close(actor_v.state_dict()[k], actor_q.state_dict()[k], atol=0, rtol=0)
        for k in critic_v.state_dict():
            torch.testing.assert_close(critic_v.state_dict()[k], critic_q.state_dict()[k], atol=0, rtol=0)
        rep_x, act_x, ctx_x = torch.randn(5, rep), torch.randn(5, n), torch.randn(5, c)
        ctx_x[:, -1] = torch.linspace(0.0, 2.0, 5)
        const_hist = dyn_v.proc(act_x)[:, None].expand(-1, 2, -1)
        count = torch.full((5,), 2)
        torch.testing.assert_close(dyn_q(rep_x, act_x, ctx_x, const_hist, count),
                                   dyn_v(rep_x, act_x, ctx_x), atol=1e-6, rtol=1e-6)

    def test_deploy_config_accepts_online_world_with_hard_cap(self):
        dr_cfg = self.src('supermimic_dr.config').DrCfg
        deployed = Path('/root/gpufree-data/'
                        'k1_cmu_lafan_accad_proprio_dr_push_delay20_40_vanilla_s42_i32000_20261125-214548/'
                        'agent.json')
        base = json.loads(deployed.read_text()) if deployed.is_file() else asdict(dr_cfg())
        for world in ('vanilla', 'queue'):
            cfg = dr_cfg(**base)
            cfg.online_world = world
            cfg.cap_mode = 'hard'
            cfg.cap_k = 10.0
            cfg.compile_mode = 'default'
            cfg.validate()
            if deployed.is_file():
                self.assertEqual(tuple(cfg.actuator_delay_steps), (4, 8))
                self.assertEqual(tuple(cfg.friction_range), (0.3, 0.8))
                self.assertEqual(tuple(cfg.motor_scale_range), (0.8, 1.2))
                self.assertEqual(tuple(cfg.mass_scale_range), (0.9, 1.1))
                self.assertEqual(tuple(cfg.push_interval_s), (2.0, 4.0))
                self.assertEqual(tuple(cfg.push_speed_range), (0.2, 0.3))
                self.assertEqual(cfg.actor_obs, 'proprio')
                self.assertFalse(cfg.stochastic_policy)
        bad = dr_cfg(**base)
        bad.online_world = 'queue'
        bad.cap_mode = 'hard'
        bad.rho_multi = True
        with self.assertRaises(ValueError):
            bad.validate()

    def test_paired_eval_accepts_from_scratch_cap_checkpoints(self):
        config = asdict(self.src('supermimic_dr.config').DrCfg())
        with TemporaryDirectory() as folder:
            root = Path(folder)
            archive, motions, data = (root / sub for sub in ('archive', 'motion', 'cohort'))
            for path in (archive, motions, data):
                path.mkdir()
            (archive / 'agent.json').write_text(json.dumps(config))
            origin = archive / 'model_final.pt'
            torch.save(dict(steps=32000, actor={}), origin)
            digest = sha256(origin)
            torch.save(dict(meta=dict(schema=SCHEMA, checkpoint_sha256=digest, motion_dir=str(motions)),
                            rows={}), data / 'transitions.pt')
            args = SimpleNamespace(archive=archive, motion_dir=motions, data_dir=data,
                                   vanilla_checkpoint=root / 'exp1.pt', queue_checkpoint=root / 'exp2.pt')

            def scratch_ckpt(path, mode, step, **overrides):
                cfg_dict = {**config, 'online_world': mode, 'cap_mode': 'hard', 'cap_k': 10.0, **overrides}
                torch.save(dict(steps=step, actor={}, config=cfg_dict,
                                online_study=dict(world=mode, archive=None, archive_sha256=None,
                                                  archive_step=0, world_optimizer_init='scratch')), path)

            scratch_ckpt(args.vanilla_checkpoint, 'vanilla', 32000)
            scratch_ckpt(args.queue_checkpoint, 'queue', 32000, cap_k=3.0)
            with self.assertRaisesRegex(ValueError, 'same configuration and step budget'):
                load_online_pair(args)

            scratch_ckpt(args.queue_checkpoint, 'queue', 32000, actor_hidden=[64, 64])
            with self.assertRaisesRegex(ValueError, 'actor_hidden'):
                load_online_pair(args)

            scratch_ckpt(args.queue_checkpoint, 'queue', 32000)
            pair, base, _ = load_online_pair(args)
            self.assertEqual((base['steps'], pair['update']), (32000, 32000))
            self.assertEqual(pair['meta']['world_initialization']['mode'], 'online_scratch')
            self.assertEqual(pair['comparison']['archive_step'], 0)
            self.assertEqual(pair['comparison']['final_step'], 32000)

    def test_gaussian_init_std_015_with_queue_and_hard_cap(self):
        dr_cfg = self.src('supermimic_dr.config').DrCfg
        deployed = Path('/root/gpufree-data/'
                        'k1_cmu_lafan_accad_proprio_dr_push_delay20_40_vanilla_s42_i32000_20261125-214548/'
                        'agent.json')
        base = json.loads(deployed.read_text()) if deployed.is_file() else asdict(dr_cfg())
        cfg = dr_cfg(**base)
        cfg.online_world = 'queue'
        cfg.cap_mode = 'hard'
        cfg.cap_k = 10.0
        cfg.compile_mode = 'default'
        cfg.stochastic_policy = True
        cfg.action_noise_std = 0.0
        cfg.log_std_init = math.log(0.15)
        cfg.validate()

        learner, batch = self._tiny_queue_setup(cap_mode='hard', cap_k=10.0, horizon=4,
                                                stochastic=True, init_std=0.15)
        state, context, phase, prev, history, count = batch
        n = prev.shape[-1]
        dummy_hist = torch.zeros(2, 1, 6 + 3 * n)
        dummy_goal = torch.zeros(2, learner.cfg.goal_frames * (2 * n + 6))
        _, init_log_std = learner.actor.distribution(dummy_hist, dummy_goal)
        torch.testing.assert_close(init_log_std.exp(), torch.full_like(init_log_std, 0.15), atol=1e-6, rtol=0)

        mean_before = learner.actor.mean_head.weight.clone()
        std_before = learner.actor.log_std_head.bias.clone()
        metrics = learner.improve(state, context, phase, prev, queue=(history, count))
        self.assertTrue(all(torch.isfinite(torch.as_tensor(v)).all().item() for v in metrics.values()))
        self.assertNotEqual(float(metrics['Policy/entropy']), 0.0)
        self.assertFalse(torch.equal(mean_before, learner.actor.mean_head.weight))
        self.assertFalse(torch.equal(std_before, learner.actor.log_std_head.bias))

    def test_paired_eval_supports_four_way_with_gaussian_c_arm(self):
        from finetune import build_actor
        mod = self.src('supermimic_aligned.models')
        config = asdict(self.src('supermimic_dr.config').DrCfg())
        config['actor_hidden'] = [16, 16]
        config['goal_frames'] = 2
        config['latent_dim'] = 8
        joints = 3
        goal_dim = config['goal_frames'] * (2 * joints + 6)
        det_actor = mod.Actor(joints, goal_dim, config['latent_dim'], config['actor_hidden'], stochastic=False)
        gauss_actor = mod.Actor(joints, goal_dim, config['latent_dim'], config['actor_hidden'],
                                stochastic=True, log_std_init=math.log(0.15))

        with TemporaryDirectory() as folder:
            root = Path(folder)
            archive, motions, data = (root / sub for sub in ('archive', 'motion', 'cohort'))
            for path in (archive, motions, data):
                path.mkdir()
            (archive / 'agent.json').write_text(json.dumps(config))
            origin = archive / 'model_final.pt'
            torch.save(dict(steps=32000, actor=det_actor.state_dict()), origin)
            digest = sha256(origin)
            torch.save(dict(meta=dict(schema=SCHEMA, checkpoint_sha256=digest, motion_dir=str(motions)),
                            rows={}), data / 'transitions.pt')
            args = SimpleNamespace(archive=archive, motion_dir=motions, data_dir=data,
                                   vanilla_checkpoint=root / 'expA.pt',
                                   queue_checkpoint=root / 'expB.pt',
                                   gauss_checkpoint=root / 'expC.pt')

            def scratch_ckpt(path, mode, actor_state, **overrides):
                cfg_dict = {**config, 'online_world': mode, 'cap_mode': 'hard', 'cap_k': 10.0, **overrides}
                torch.save(dict(steps=32000, actor=actor_state, config=cfg_dict,
                                online_study=dict(world=mode, archive=None, archive_sha256=None,
                                                  archive_step=0, world_optimizer_init='scratch')), path)

            scratch_ckpt(args.vanilla_checkpoint, 'vanilla', det_actor.state_dict())
            scratch_ckpt(args.queue_checkpoint, 'queue', det_actor.state_dict())
            # Reject deterministic C arm.
            scratch_ckpt(args.gauss_checkpoint, 'queue', det_actor.state_dict(), stochastic_policy=False)
            with self.assertRaisesRegex(ValueError, 'stochastic_policy=True'):
                load_online_pair(args)

            # Accept Gaussian C arm with init std 0.15 and verify build_actor loads strictly.
            scratch_ckpt(args.gauss_checkpoint, 'queue', gauss_actor.state_dict(),
                         stochastic_policy=True, action_noise_std=0.0, log_std_init=math.log(0.15))
            pair, _, _ = load_online_pair(args)
            self.assertEqual(list(pair['actors'].keys()), ['A_vanilla', 'B_queue', 'C_queue_gauss'])
            loaded_c = build_actor(pair['actor_configs']['C_queue_gauss'], joints,
                                   pair['actors']['C_queue_gauss'], torch.device('cpu'))
            self.assertTrue(loaded_c.stochastic)
            obs = torch.randn(4, 1, 6 + 3 * joints)
            goal = torch.randn(4, goal_dim)
            # Evaluation calls forward(), which returns the deterministic Gaussian mean.
            torch.testing.assert_close(loaded_c(obs, goal), loaded_c.distribution(obs, goal)[0], atol=0, rtol=0)


if __name__ == '__main__':
    unittest.main()
