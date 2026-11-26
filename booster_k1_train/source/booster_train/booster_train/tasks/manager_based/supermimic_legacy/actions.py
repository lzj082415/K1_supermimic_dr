"""Local Isaac Lab clean-action/noisy-execution adapter with encoder bias."""
import torch
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction
from isaaclab.envs.mdp.actions.actions_cfg import JointPositionActionCfg
from isaaclab.utils import configclass


class NoisyJointPositionAction(JointPositionAction):
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._env = env
        self._executed_raw = torch.zeros_like(self._raw_actions)

    @property
    def executed_raw(self):
        return self._executed_raw

    def process_actions(self, actions):
        self._raw_actions.copy_(actions)
        sigma = 0. if self._env.cfg.evaluation else self.cfg.noise_std
        self._executed_raw = actions+sigma*torch.randn_like(actions) if sigma else actions.clone()
        bias = self._env._sm_context[:, 1:1+self.action_dim]
        self._processed_actions = self._executed_raw*self._scale+self._offset-bias
        if self.cfg.clip is not None:
            self._processed_actions = torch.clamp(self._processed_actions, self._clip[..., 0], self._clip[..., 1])

    def reset(self, env_ids=None):
        super().reset(env_ids)
        if env_ids is None or env_ids == slice(None):
            self._executed_raw.zero_()
        else:
            self._executed_raw[env_ids] = 0.


@configclass
class NoisyJointPositionActionCfg(JointPositionActionCfg):
    class_type: type = NoisyJointPositionAction
    noise_std: float = .1
