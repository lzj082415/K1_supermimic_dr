"""Target-distance command for the goal-conditioned long-jump baseline."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import CommandTerm, CommandTermCfg
from isaaclab.utils import configclass
from isaaclab.utils.math import quat_apply, quat_inv, quat_mul, yaw_quat

from .commands import MotionCommand, MotionCommandCfg

from .goal_task_core import normalize_target_distance, sample_uniform_target_distances

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


class TargetJumpDistanceCommand(CommandTerm):
    """Store one fixed physical target distance independently for every env.

    Phase 5 deliberately performs no automatic curriculum or range sampling.
    ``min_target_distance`` and ``max_target_distance`` only validate the fixed
    experiment target and reserve the future command interface.
    """

    cfg: TargetJumpDistanceCommandCfg

    def __init__(self, cfg: TargetJumpDistanceCommandCfg, env: ManagerBasedRLEnv):
        if cfg.distance_scale <= 0.0:
            raise ValueError("distance_scale must be positive")
        if cfg.min_target_distance > cfg.max_target_distance:
            raise ValueError("min_target_distance must not exceed max_target_distance")
        if not cfg.min_target_distance <= cfg.fixed_target_distance <= cfg.max_target_distance:
            raise ValueError("fixed_target_distance must lie inside the configured target range")
        super().__init__(cfg, env)
        self.target_distance = torch.full(
            (self.num_envs, 1), cfg.fixed_target_distance, dtype=torch.float32, device=self.device
        )

    @property
    def command(self) -> torch.Tensor:
        return self.target_distance

    @property
    def normalized_command(self) -> torch.Tensor:
        return normalize_target_distance(self.target_distance, self.cfg.distance_scale)

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        self.target_distance[env_ids] = self.cfg.fixed_target_distance

    def _update_metrics(self) -> None:
        pass

    def _update_command(self) -> None:
        pass


@configclass
class TargetJumpDistanceCommandCfg(CommandTermCfg):
    class_type: type = TargetJumpDistanceCommand
    fixed_target_distance: float = 0.0
    min_target_distance: float = 0.0
    max_target_distance: float = 0.30
    distance_scale: float = 0.30


class UniformTargetJumpDistanceCommand(TargetJumpDistanceCommand):
    """Sample an independent continuous target for each environment reset."""

    cfg: "UniformTargetJumpDistanceCommandCfg"

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        self.target_distance[ids, 0] = sample_uniform_target_distances(
            len(ids),
            self.cfg.min_target_distance,
            self.cfg.max_target_distance,
            device=self.device,
        )


@configclass
class UniformTargetJumpDistanceCommandCfg(TargetJumpDistanceCommandCfg):
    class_type: type = UniformTargetJumpDistanceCommand


def normalized_target_jump_distance(env: ManagerBasedRLEnv, command_name: str) -> torch.Tensor:
    """Return normalized ``target_distance`` with shape ``[E, 1]``."""
    command: TargetJumpDistanceCommand = env.command_manager.get_term(command_name)
    return command.normalized_command


class GoalCurriculumMotionCommand(MotionCommand):
    """Reset from a competence-selected reference frame and never write state mid-episode."""

    cfg: "GoalCurriculumMotionCommandCfg"

    def __init__(self, cfg: "GoalCurriculumMotionCommandCfg", env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.reset_phase_id = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.reset_frame = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._fixed_reset_phase_probabilities: torch.Tensor | None = None
        if cfg.fixed_reset_phase_probabilities is not None:
            probabilities = torch.as_tensor(
                cfg.fixed_reset_phase_probabilities, dtype=torch.float32, device=self.device
            )
            if probabilities.shape != (len(cfg.phase_frames),):
                raise ValueError("fixed_reset_phase_probabilities must match phase_frames")
            if torch.any(probabilities < 0.0) or probabilities.sum() <= 0.0:
                raise ValueError("fixed_reset_phase_probabilities must be non-negative with a positive sum")
            self._fixed_reset_phase_probabilities = probabilities / probabilities.sum()

    def _adaptive_sampling(self, env_ids: Sequence[int]) -> None:
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        controller = getattr(self._env, "goal_curriculum", None)
        if controller is None:
            if self._fixed_reset_phase_probabilities is None:
                phase_ids = torch.full(
                    (len(ids),), self.cfg.fixed_reset_phase_id, dtype=torch.long, device=self.device
                )
            else:
                phase_ids = torch.multinomial(
                    self._fixed_reset_phase_probabilities, len(ids), replacement=True
                )
        else:
            phase_ids = controller.sample_reset_phases(len(ids))
        frames = torch.as_tensor(self.cfg.phase_frames, dtype=torch.long, device=self.device)[phase_ids]
        frames = frames.clamp(0, self.motion.time_step_total - 1)
        self.reset_phase_id[ids] = phase_ids
        self.reset_frame[ids] = frames
        self.time_steps[ids] = frames
        self.metrics["sampling_entropy"][ids] = 0.0
        self.metrics["sampling_top1_prob"][ids] = 1.0
        self.metrics["sampling_top1_bin"][ids] = phase_ids.float() / max(len(self.cfg.phase_frames) - 1, 1)

    def _update_command(self) -> None:
        # The reference is only a phase/style condition after reset. Clamp it at
        # the final frame instead of invoking MotionCommand._resample_command,
        # which would write a new simulator state in the middle of an episode.
        self.time_steps = torch.minimum(
            self.time_steps + 1,
            torch.full_like(self.time_steps, self.motion.time_step_total - 1),
        )

        anchor_pos = self.anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        anchor_quat = self.anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_pos = self.robot_anchor_pos_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        robot_anchor_quat = self.robot_anchor_quat_w[:, None, :].repeat(1, len(self.cfg.body_names), 1)
        delta_pos = robot_anchor_pos.clone()
        delta_pos[..., 2] = anchor_pos[..., 2]
        delta_ori = yaw_quat(quat_mul(robot_anchor_quat, quat_inv(anchor_quat)))
        self.body_quat_relative_w = quat_mul(delta_ori, self.body_quat_w)
        self.body_pos_relative_w = delta_pos + quat_apply(delta_ori, self.body_pos_w - anchor_pos)
        self._current_bin_failed.zero_()


@configclass
class GoalCurriculumMotionCommandCfg(MotionCommandCfg):
    class_type: type = GoalCurriculumMotionCommand
    phase_names: tuple[str, ...] = (
        "landing-10",
        "mid-flight",
        "landing-20",
        "takeoff",
        "landing-30",
        "pre-takeoff",
        "standing",
    )
    phase_frames: tuple[int, ...] = (125, 120, 115, 110, 105, 100, 0)
    fixed_reset_phase_probabilities: tuple[float, ...] | None = None


class CurriculumTargetJumpDistanceCommand(TargetJumpDistanceCommand):
    fixed_reset_phase_id: int = 0
    """Sample the target distribution owned by GoalCurriculumController."""

    cfg: "CurriculumTargetJumpDistanceCommandCfg"

    def _resample_command(self, env_ids: Sequence[int]) -> None:
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        controller = getattr(self._env, "goal_curriculum", None)
        if controller is None:
            self.target_distance[ids] = self.cfg.fixed_target_distance
        else:
            self.target_distance[ids, 0] = controller.sample_target_distances(len(ids))


@configclass
class CurriculumTargetJumpDistanceCommandCfg(TargetJumpDistanceCommandCfg):
    class_type: type = CurriculumTargetJumpDistanceCommand
