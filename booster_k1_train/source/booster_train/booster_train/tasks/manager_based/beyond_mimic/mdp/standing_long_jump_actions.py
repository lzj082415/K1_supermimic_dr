"""Action terms used only by the strict standing-long-jump task."""

from __future__ import annotations

import torch
from isaaclab.envs.mdp.actions.joint_actions import JointPositionAction


class InitialPoseHoldJointPositionAction(JointPositionAction):
    """Hold the actual loaded reset pose before releasing the PPO action.

    The Actor still emits the unchanged 22-dimensional action.  During the
    configured opening window only the physical target is replaced by the
    per-environment reset joint pose; afterwards the normal action term is
    bit-for-bit identical to :class:`JointPositionAction`.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._env = env
        self._hold_steps = int(getattr(cfg, "initial_pose_hold_steps"))
        if self._hold_steps < 1:
            raise ValueError("initial_pose_hold_steps must be positive")
        self._loaded_pose = torch.zeros_like(self._processed_actions)

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        initialize = self._env.episode_length_buf <= 1
        current = self._asset.data.joint_pos[:, self._joint_ids]
        self._loaded_pose = torch.where(initialize[:, None], current, self._loaded_pose)
        holding = self._env.episode_length_buf < self._hold_steps
        self._processed_actions = torch.where(
            holding[:, None], self._loaded_pose, self._processed_actions
        )
