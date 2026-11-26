# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Curriculum helpers for FuturePredict long-jump training."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

from isaaclab.managers import CurriculumTermCfg, ManagerTermBase

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _lerp(start: float, end: float, t: int, start_steps: int, end_steps: int) -> float:
    if t <= start_steps:
        return start
    if t >= end_steps:
        return end
    progress = (t - start_steps) / float(max(1, end_steps - start_steps))
    return start + progress * (end - start)


class ramp_reward_weight(ManagerTermBase):
    """Linearly ramp a reward term weight between two env-step milestones."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        term_name = cfg.params["term_name"]
        self._term_cfg = env.reward_manager.get_term_cfg(term_name)
        start_weight = float(cfg.params["start_weight"])
        self._term_cfg.weight = start_weight
        env.reward_manager.set_term_cfg(term_name, self._term_cfg)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        term_name: str,
        start_weight: float,
        end_weight: float,
        start_steps: int,
        end_steps: int,
    ) -> float:
        weight = _lerp(
            float(start_weight),
            float(end_weight),
            int(env.common_step_counter),
            int(start_steps),
            int(end_steps),
        )
        self._term_cfg.weight = weight
        env.reward_manager.set_term_cfg(term_name, self._term_cfg)
        return weight


class ramp_reward_param(ManagerTermBase):
    """Linearly ramp a scalar reward term parameter (e.g. max_speed)."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        term_name = cfg.params["term_name"]
        param_name = cfg.params["param_name"]
        self._term_cfg = env.reward_manager.get_term_cfg(term_name)
        self._param_name = param_name
        start_value = float(cfg.params["start_value"])
        self._term_cfg.params[param_name] = start_value
        env.reward_manager.set_term_cfg(term_name, self._term_cfg)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        term_name: str,
        param_name: str,
        start_value: float,
        end_value: float,
        start_steps: int,
        end_steps: int,
    ) -> float:
        value = _lerp(
            float(start_value),
            float(end_value),
            int(env.common_step_counter),
            int(start_steps),
            int(end_steps),
        )
        self._term_cfg.params[param_name] = value
        env.reward_manager.set_term_cfg(term_name, self._term_cfg)
        return value
