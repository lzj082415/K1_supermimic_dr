"""Preserve terminal physical transitions BEFORE Isaac Lab autoreset."""
import torch
from isaaclab.envs import ManagerBasedRLEnv
from . import sim_mdp
from .math_utils import xyzw_to_wxyz
from .config import SuperMimicCfg
from .kinematics import Kinematics
from .task import Reference, TrackingTask
from .reset_sampling import EpisodeReturnTracker


class SuperMimicEnv(ManagerBasedRLEnv):
    def _reset_idx(self, env_ids):
        # Explicit resets (startup, audit, evaluation) must also clear unfinished
        # return traces; otherwise the reset sampler would span two episodes.
        if hasattr(self, '_sm_return_tracker'):
            self._sm_return_tracker.lengths[env_ids] = 0
        super()._reset_idx(env_ids)

    def backend(self):
        if not hasattr(self, '_sm_backend'):
            robot = self.scene['robot']
            command = self.command_manager.get_term('motion')
            paths = command.cfg.motion_files or command.cfg.motion_dir or command.cfg.motion_file
            reference = Reference(paths, robot.joint_names, command.cfg.body_names, self.device)
            kinematics = Kinematics(self.cfg.supermimic_urdf, robot.joint_names, command.cfg.body_names).to(self.device)
            nominal = getattr(self, '_sm_nominal_q', robot.data.default_joint_pos[0])
            self._sm_backend = TrackingTask(reference, kinematics, nominal,
                                             robot.data.soft_joint_pos_limits[0], SuperMimicCfg()).to(self.device)
        return self._sm_backend

    def supermimic_reward_terms(self):
        if getattr(self, '_sm_reward_cache', None) is None:
            state = sim_mdp.full_state(self)
            command = self.command_manager.get_term('motion')
            self._sm_reward_cache = self.backend().reward_terms(
                state, self.action_manager.action, self._sm_previous_action, command.time_steps)
        return self._sm_reward_cache

    def load_managers(self):
        super().load_managers()
        self._sm_compute_reward = self.reward_manager.compute
        def capture(dt):
            # Terminations are already computed; command phase and sim context
            # still refer to the physical transition, not the next reset episode.
            self._sm_post_state = sim_mdp.full_state(self).clone()
            self._sm_applied_action = self.action_manager.get_term('joint_pos').executed_raw.clone()
            self._sm_clean_action = self.action_manager.action.clone()
            command = self.command_manager.get_term('motion')
            reward = self._sm_compute_reward(dt)
            if not hasattr(self, '_sm_return_tracker'):
                self._sm_return_tracker = EpisodeReturnTracker(self, command.return_sampler,
                                                               self.backend().cfg.sampler_min_remaining)
            self._sm_completed = self._sm_return_tracker.record(reward, command.time_steps,
                    self.reset_terminated, self.reset_time_outs, command._clip_end)
            return reward
        self.reward_manager.compute = capture

    def step(self, action):
        command = self.command_manager.get_term('motion')
        command._skip_advance.zero_()
        self._sm_previous_action = self.action_manager.action.clone()
        self._sm_reward_cache = None
        phase = command.time_steps.clone()
        context = self._sm_context.clone()
        result = super().step(action)
        result[-1]['supermimic'] = dict(next_state=self._sm_post_state, action=self._sm_applied_action,
                                       clean_action=self._sm_clean_action, prev_action=self._sm_previous_action,
                                       phase=phase, context=context, completed=self._sm_completed,
                                       reward_terms={k: v.clone() for k, v in self._sm_reward_cache.items()})
        return result

    @torch.no_grad()
    def check_kinematics(self, tolerance=2e-3):
        command = self.command_manager.get_term('motion')
        predicted = self.backend().kinematics(sim_mdp.full_state(self))
        d, ids = self.scene['robot'].data, command.body_indexes
        observed = (d.body_link_pos_w[:, ids]-self.scene.env_origins[:, None],
                    xyzw_to_wxyz(d.body_link_quat_w[:, ids]), d.body_link_lin_vel_w[:, ids], d.body_link_ang_vel_w[:, ids])
        from .math_utils import angle
        errors = dict(position=(predicted[0]-observed[0]).norm(dim=-1).max().item(),
                      orientation=angle(predicted[1], observed[1]).max().item(),
                      linear_velocity=(predicted[2]-observed[2]).norm(dim=-1).max().item(),
                      angular_velocity=(predicted[3]-observed[3]).norm(dim=-1).max().item())
        if max(errors.values()) > tolerance:
            velocity_delta = (predicted[2]-observed[2])[0].cpu().tolist()
            raise RuntimeError(f'URDF/PhysX link-frame mismatch; do not train with inconsistent rewards: {errors}; '
                               f'body_names={command.cfg.body_names}; env0_velocity_delta={velocity_delta}')
        return errors
