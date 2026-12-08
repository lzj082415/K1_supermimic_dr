"""Online paired study on top of the original DR collector and learner."""

from hashlib import file_digest
import math
from pathlib import Path

import torch

from booster_train.tasks.manager_based.supermimic_aligned.representation import archived_goals_from_reference
from .context import ENCODER_BIAS_SCALE
from .queue_dynamics import QueueDynamics, delay_steps
from .runner import DrRunner


class PhysicalQueueAudit:
    """Compare replay/model inputs with the actual actuator at audited ticks."""

    def __init__(self, env):
        robot = env.scene['robot']
        self.groups, self.recording = [], False
        indices = torch.arange(robot.num_joints, device=env.device)
        for actuator in robot.actuators.values():
            buf = actuator.positions_delay_buffer
            raw_ids = actuator.joint_indices
            ids = indices[raw_ids.torch if hasattr(raw_ids, 'torch') else raw_ids]
            trace = []
            self.groups.append((ids, trace, buf))
            buf.compute = self._observe(buf.compute, trace)
        if not torch.equal(torch.cat([entry[0] for entry in self.groups]).sort().values, indices):
            raise RuntimeError('Delayed actuator groups must cover every joint exactly once')

    def _observe(self, compute, trace):
        def capture(data, *args, **kwargs):
            result = compute(data, *args, **kwargs)
            if self.recording and kwargs.get('update_history', True):
                trace.append(result.clone())
            return result
        return capture

    def begin(self, lag):
        self.recording = True
        for _, trace, buf in self.groups:
            trace.clear()
            torch.testing.assert_close(buf.time_lags.long(), lag, msg='PhysX delay differs from replay context')

    def finish(self, expected):
        self.recording = False
        for ids, trace, _ in self.groups:
            if len(trace) != expected.shape[-2]:
                raise RuntimeError(f'Expected {expected.shape[-2]} physics writes, found {len(trace)}')
            torch.testing.assert_close(torch.stack(trace, dim=1), expected[..., ids],
                                       atol=2e-6, rtol=0, msg='Predicted and PhysX substep targets differ')
            trace.clear()


class OnlineDrRunner(DrRunner):
    """Matched no-queue/queue continuation; the deployable actor is unchanged."""

    def __init__(self, env, cfg, output):
        self.uses_queue = cfg.online_world == 'queue'
        if self.uses_queue:
            self.replay_start_fields = ('queue_history', 'queue_count')
        super().__init__(env, cfg, output)
        self.learner.goal_features = archived_goals_from_reference
        term = env.action_manager.get_term('joint_pos')
        robot = env.scene['robot']
        if term.action_dim != robot.num_joints or term._joint_ids != slice(None) or term.cfg.clip is not None:
            raise ValueError('Online study requires unclipped actions in articulation joint order')
        if self.uses_queue:
            depth = max(1, math.ceil(cfg.actuator_delay_steps[1] / cfg.decimation))
            self.queue_history = self.previous_action.new_zeros(env.num_envs, depth, robot.num_joints)
            self.queue_count = torch.zeros(env.num_envs, dtype=torch.long, device=self.device)
            self.audit = PhysicalQueueAudit(env)
        # Startup's manual scene write is not a control action. Both arms
        # start from an empty actuator history, as they do on episode reset.
        for actuator in robot.actuators.values():
            for name in ('positions', 'velocities', 'efforts'):
                getattr(actuator, name + '_delay_buffer').reset()
        self.online_study = dict(
            world=cfg.online_world,
            archive=None,
            archive_sha256=None,
            archive_step=0,
            world_optimizer_init='scratch',
            imagined_encoder_bias='radians_both_arms',
        )

    def _make_dynamics(self, joints, context_dim, scale, offset):
        if not self.uses_queue:
            return super()._make_dynamics(joints, context_dim, scale, offset)
        return QueueDynamics(joints, context_dim, self.cfg.dynamics_hidden, scale, offset, self.cfg.decimation)

    def _goals(self, state, phase):
        return archived_goals_from_reference(self.reference, phase, state[..., :3], state[..., 3:7],
                                             self.cfg.goal_frames, self.cfg.goal_stride)

    def _imagined_context(self, context):
        # The world model/critic use normalized context; proprio takes radians.
        # Apply the same unit conversion in both arms of the paired study.
        raw = context.clone()
        raw[..., 1:1 + self.previous_action.shape[-1]] *= ENCODER_BIAS_SCALE
        return raw

    def _start_transition(self):
        if not self.uses_queue:
            return ()
        elapsed = self.replay.count
        if elapsed < 32 or elapsed % 256 == 0:
            self.audit.begin(self.env._sm_context[..., -1].long())
        return self.queue_history, self.queue_count

    def _finish_transition(self, start, action, boundary, context):
        if not self.uses_queue:
            return {}
        if self.audit.recording:
            bias = context[..., 1:1 + self.dynamics.joints] * ENCODER_BIAS_SCALE
            expected = self.dynamics.effective(action, context, *start) - bias.unsqueeze(-2)
            self.audit.finish(expected)
        self.queue_history, self.queue_count = self.dynamics.enqueue(action, *start, reset=boundary)
        return dict(zip(self.replay_start_fields, start))

    def _improve_replay(self, seeds, is_weight):
        return self.learner.improve(seeds['state'], seeds['context'], seeds['phase'], seeds['prev_action'],
                                    is_weight=is_weight, queue=tuple(seeds[k] for k in self.replay_start_fields))

    def load(self, path):
        self._load_path = Path(path).resolve()
        super().load(self._load_path)

    def _restore_world(self, data):
        state = data['dynamics']
        for key in ('action_scale', 'action_offset'):
            torch.testing.assert_close(state[key], getattr(self.dynamics, key), atol=1e-6, rtol=0)
        if 'online_study' in data:
            self.online_study = data['online_study']
            if self.online_study['world'] != self.cfg.online_world:
                raise ValueError('Resume with the same --online-world mode as the checkpoint')
            super()._restore_world(data)
            return
        with self._load_path.open('rb') as ckpt:
            digest = file_digest(ckpt, 'sha256').hexdigest()
        self.online_study = dict(world=self.cfg.online_world, archive=str(self._load_path),
                                 archive_sha256=digest, archive_step=int(data['steps']),
                                 world_optimizer_init='fresh_both_arms', imagined_encoder_bias='radians_both_arms')
        if self.uses_queue:
            self.dynamics.load_vanilla(state)
        else:
            self.dynamics.load_state_dict(state, strict=True)
        # Both arms reset only the world Adam when starting from vanilla.
        # The actor/critic and their optimizers are restored by the parent.

    def _checkpoint_metadata(self):
        return dict(online_study=self.online_study)
