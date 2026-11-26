"""Isaac Lab adapter for the backward-skill and distance curricula."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase

from .goal_commands import CurriculumTargetJumpDistanceCommand, GoalCurriculumMotionCommand
from .goal_curriculum_core import (
    CurriculumCounters,
    RESET_PHASE_NAMES,
    curriculum_stage,
    distance_frontier_can_promote,
    domain_randomization_stage,
    qualified_takeoff_reset_fraction,
    sample_distance_buckets,
    sample_phase_ids,
    scheduled_frontier_fraction,
    scheduled_weights,
    skill_frontier_delta,
    standing_skill_gate,
)
from .jump_outcomes import JumpOutcomeTracker

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import CurriculumTermCfg


class GoalCurriculumController(ManagerTermBase):
    """One continuous, competence-gated curriculum shared by reset and target commands."""

    def __init__(self, cfg: CurriculumTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        p = cfg.params
        self.motion: GoalCurriculumMotionCommand = env.command_manager.get_term(p["motion_command_name"])
        self.target: CurriculumTargetJumpDistanceCommand = env.command_manager.get_term(p["target_command_name"])
        tracker = env.termination_manager.get_term_cfg(p["outcome_term_name"]).func
        if not isinstance(tracker, JumpOutcomeTracker):
            raise TypeError("Goal curriculum requires the configured JumpOutcomeTracker")
        self.tracker = tracker

        self.phase_names = tuple(p["phase_names"])
        if self.phase_names != RESET_PHASE_NAMES:
            raise ValueError("phase_names must use the calibrated backward-curriculum ordering")
        self.frontier = int(p["initial_frontier"])
        self.frontier_fraction = float(p["reset_frontier_fraction"])
        self.early_reset_until_steps = int(p["early_reset_until_steps"])
        self.early_reset_frontier_fraction = float(p["early_reset_frontier_fraction"])
        self.qualified_takeoff_expand_threshold = float(p["qualified_takeoff_expand_threshold"])
        self.expanded_reset_frontier_fraction = float(p["expanded_reset_frontier_fraction"])
        self.bootstrap_phase_id = int(p["bootstrap_phase_id"])
        if not 0 <= self.bootstrap_phase_id < len(self.phase_names):
            raise ValueError("bootstrap_phase_id must index phase_names")
        self.distance_step = float(p["distance_step"])
        self.final_distance = float(p["final_distance"])
        self.max_distance_index = int(round(self.final_distance / self.distance_step))
        self.enable_distance_curriculum = bool(p["enable_distance_curriculum"])
        self.distance_enabled = bool(p["start_distance_enabled"])
        if self.distance_enabled and not self.enable_distance_curriculum:
            raise ValueError("start_distance_enabled requires enable_distance_curriculum")
        self.d_max_index = int(round(float(p["initial_d_max"]) / self.distance_step))
        self.d_max_index = max(1, min(self.d_max_index, self.max_distance_index))
        self.distance_fractions = tuple(p["distance_sampling_fractions"])

        self.min_skill_episodes = int(p["min_skill_episodes"])
        self.min_distance_episodes = int(p["min_distance_episodes"])
        self.evaluation_interval_steps = int(p["evaluation_interval_steps"])
        self._last_evaluation_step = -self.evaluation_interval_steps
        self._last_frontier_success = -1.0

        self.promote_stable_rate = float(p["promote_stable_rate"])
        self.promote_max_fall_rate = float(p["promote_max_fall_rate"])
        self.regress_stable_rate = float(p["regress_stable_rate"])
        self.regress_fall_rate = float(p["regress_fall_rate"])
        self.standing_thresholds = dict(p["standing_thresholds"])
        self.distance_thresholds = dict(p["distance_thresholds"])

        self.reward_term_names = dict(p["reward_term_names"])
        self.final_sensor_noise = dict(p["final_sensor_noise"])
        self.domain_event_names = dict(p["domain_event_names"])
        self.enable_domain_randomization = bool(p["enable_domain_randomization"])
        self.terrain_rough_type_start = int(p["terrain_rough_type_start"])

        self.counters = CurriculumCounters(len(self.phase_names), self.max_distance_index + 1, env.device)
        self.recent_takeoff_rate = 0.0
        self.recent_landing_rate = 0.0
        self.recent_stable_rate = 0.0
        self.recent_fall_rate = 0.0
        self.frontier_success_rate = 0.0
        self._domain_stage = -1
        self._high_fall = False

        env.goal_curriculum = self
        self._apply_reward_schedule()
        self._apply_domain_stage(force=True)

    @property
    def d_max(self) -> float:
        return self.d_max_index * self.distance_step

    @property
    def stage(self) -> int:
        return curriculum_stage(
            self.frontier, len(self.phase_names), self.distance_enabled, self.d_max, self.final_distance
        )

    @property
    def domain_stage(self) -> int:
        return self._domain_stage

    def sample_reset_phases(self, count: int) -> torch.Tensor:
        frontier_fraction = scheduled_frontier_fraction(
            int(self._env.common_step_counter),
            self.early_reset_until_steps,
            self.early_reset_frontier_fraction,
            self.frontier_fraction,
        )
        frontier_fraction = qualified_takeoff_reset_fraction(
            self.recent_takeoff_rate,
            self.qualified_takeoff_expand_threshold,
            frontier_fraction,
            self.expanded_reset_frontier_fraction,
        )
        if self.frontier != self.bootstrap_phase_id:
            probabilities = torch.zeros(len(self.phase_names), device=self.device)
            probabilities[self.bootstrap_phase_id] = 1.0 - frontier_fraction
            probabilities[self.frontier] = frontier_fraction
            return torch.multinomial(probabilities, count, replacement=True)
        return sample_phase_ids(
            count,
            self.frontier,
            len(self.phase_names),
            frontier_fraction,
            device=self.device,
        )

    def sample_target_distances(self, count: int) -> torch.Tensor:
        if not self.distance_enabled:
            return torch.zeros(count, device=self.device)
        buckets = sample_distance_buckets(
            count,
            self.d_max_index,
            self.max_distance_index,
            self.distance_fractions,
            device=self.device,
        )
        return buckets.to(torch.float32) * self.distance_step

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: Sequence[int],
        motion_command_name: str,
        target_command_name: str,
        outcome_term_name: str,
        phase_names: tuple[str, ...],
        initial_frontier: int,
        reset_frontier_fraction: float,
        early_reset_until_steps: int,
        early_reset_frontier_fraction: float,
        qualified_takeoff_expand_threshold: float,
        expanded_reset_frontier_fraction: float,
        bootstrap_phase_id: int,
        enable_distance_curriculum: bool,
        start_distance_enabled: bool,
        initial_d_max: float,
        distance_step: float,
        final_distance: float,
        distance_sampling_fractions: tuple[float, float, float],
        evaluation_interval_steps: int,
        min_skill_episodes: int,
        min_distance_episodes: int,
        promote_stable_rate: float,
        promote_max_fall_rate: float,
        regress_stable_rate: float,
        regress_fall_rate: float,
        standing_thresholds: dict[str, float],
        distance_thresholds: dict[str, float],
        reward_term_names: dict[str, str],
        domain_event_names: dict[str, str],
        enable_domain_randomization: bool,
        final_sensor_noise: dict[str, tuple[float, float]],
        terrain_rough_type_start: int,
    ) -> dict[str, float]:
        del (
            motion_command_name,
            target_command_name,
            outcome_term_name,
            phase_names,
            initial_frontier,
            reset_frontier_fraction,
            early_reset_until_steps,
            early_reset_frontier_fraction,
            qualified_takeoff_expand_threshold,
            expanded_reset_frontier_fraction,
            bootstrap_phase_id,
            enable_distance_curriculum,
            start_distance_enabled,
            initial_d_max,
            distance_step,
            final_distance,
            distance_sampling_fractions,
            evaluation_interval_steps,
            min_skill_episodes,
            min_distance_episodes,
            promote_stable_rate,
            promote_max_fall_rate,
            regress_stable_rate,
            regress_fall_rate,
            standing_thresholds,
            distance_thresholds,
            reward_term_names,
            domain_event_names,
            enable_domain_randomization,
            final_sensor_noise,
            terrain_rough_type_start,
        )
        ids = torch.as_tensor(env_ids, dtype=torch.long, device=self.device)
        valid = env.episode_length_buf[ids] > 0
        state = self.tracker.state

        self.counters.add_skill(
            self.motion.reset_phase_id[ids],
            valid,
            state.qualified_takeoff[ids],
            state.landing_detected[ids],
            state.stable_landing[ids],
            state.fall[ids],
        )
        if self.distance_enabled:
            bucket = torch.round(self.target.target_distance[ids, 0] / self.distance_step).long()
            bucket.clamp_(0, self.max_distance_index)
            goal_success = getattr(env, "goal_success", state.success)
            self.counters.add_distance(
                bucket,
                valid,
                goal_success[ids],
                state.stable_landing[ids],
                state.fall[ids],
            )

        self._maybe_evaluate()
        self._apply_domain_stage()
        self._assign_terrain(ids)
        return {
            "stage": float(self.stage),
            "reset_phase_frontier": float(self.frontier),
            "d_max": float(self.d_max if self.distance_enabled else 0.0),
            "frontier_success_rate": float(self.frontier_success_rate),
            "takeoff_rate": float(self.recent_takeoff_rate),
            "landing_rate": float(self.recent_landing_rate),
            "stable_landing_rate": float(self.recent_stable_rate),
            "fall_rate": float(self.recent_fall_rate),
            "domain_randomization_stage": float(self.domain_stage),
        }

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        # Statistics are global curriculum state and intentionally survive
        # individual environment resets.
        pass

    def _maybe_evaluate(self) -> None:
        step = int(self._env.common_step_counter)
        if step - self._last_evaluation_step < self.evaluation_interval_steps:
            return
        self._last_evaluation_step = step
        if self.distance_enabled:
            self._evaluate_distance()
        else:
            self._evaluate_skill()

    def _evaluate_skill(self) -> None:
        index = self.frontier
        count = float(self.counters.phase_episode[index].item())
        if count < self.min_skill_episodes:
            return
        denom = max(count, 1.0)
        self.recent_takeoff_rate = float(self.counters.phase_takeoff[index].item()) / denom
        self.recent_landing_rate = float(self.counters.phase_landing[index].item()) / denom
        self.recent_stable_rate = float(self.counters.phase_stable[index].item()) / denom
        self.recent_fall_rate = float(self.counters.phase_fall[index].item()) / denom
        self._high_fall = self.recent_fall_rate > self.promote_max_fall_rate

        last_phase = len(self.phase_names) - 1
        if index == last_phase:
            passed = standing_skill_gate(
                takeoff_rate=self.recent_takeoff_rate,
                landing_rate=self.recent_landing_rate,
                stable_rate=self.recent_stable_rate,
                fall_rate=self.recent_fall_rate,
                min_takeoff_rate=self.standing_thresholds["takeoff"],
                min_landing_rate=self.standing_thresholds["landing"],
                min_stable_rate=self.standing_thresholds["stable"],
                max_fall_rate=self.standing_thresholds["fall"],
            )
            if passed and self.enable_distance_curriculum:
                self.distance_enabled = True
                self.d_max_index = max(1, self.d_max_index)
                self.frontier_success_rate = 0.0
                self.counters.clear_distance()
        else:
            delta = skill_frontier_delta(
                stable_rate=self.recent_stable_rate,
                fall_rate=self.recent_fall_rate,
                promote_stable_rate=self.promote_stable_rate,
                promote_max_fall_rate=self.promote_max_fall_rate,
                regress_stable_rate=self.regress_stable_rate,
                regress_fall_rate=self.regress_fall_rate,
            )
            self.frontier = max(0, min(last_phase, self.frontier + delta))
        self.counters.clear_skill()
        self._apply_reward_schedule()

    def _evaluate_distance(self) -> None:
        index = self.d_max_index
        count = float(self.counters.distance_episode[index].item())
        if count < self.min_distance_episodes:
            return
        denom = max(count, 1.0)
        self.frontier_success_rate = float(self.counters.distance_success[index].item()) / denom
        self.recent_stable_rate = float(self.counters.distance_stable[index].item()) / denom
        self.recent_fall_rate = float(self.counters.distance_fall[index].item()) / denom
        self._high_fall = self.recent_fall_rate > self.distance_thresholds["fall"]
        can_promote = distance_frontier_can_promote(
            frontier_success_rate=self.frontier_success_rate,
            stable_rate=self.recent_stable_rate,
            fall_rate=self.recent_fall_rate,
            previous_frontier_success_rate=self._last_frontier_success,
            min_frontier_success_rate=self.distance_thresholds["success"],
            min_stable_rate=self.distance_thresholds["stable"],
            max_fall_rate=self.distance_thresholds["fall"],
            allowed_success_drop=self.distance_thresholds["allowed_success_drop"],
        )
        if can_promote and self.d_max_index < self.max_distance_index:
            self.d_max_index += 1
        self._last_frontier_success = self.frontier_success_rate
        self.counters.clear_distance()
        self._apply_reward_schedule()

    def _apply_reward_schedule(self) -> None:
        weights = scheduled_weights(
            frontier=self.frontier,
            num_phases=len(self.phase_names),
            distance_enabled=self.distance_enabled,
            d_max=self.d_max,
            final_distance=self.final_distance,
            high_fall=self._high_fall,
        )
        for schedule_name, weight in weights.items():
            term_name = self.reward_term_names[schedule_name]
            term_cfg = self._env.reward_manager.get_term_cfg(term_name)
            term_cfg.weight = weight
            self._env.reward_manager.set_term_cfg(term_name, term_cfg)

    def _apply_domain_stage(self, force: bool = False) -> None:
        stage = domain_randomization_stage(
            frontier=self.frontier,
            num_phases=len(self.phase_names),
            distance_enabled=self.distance_enabled,
            d_max=self.d_max,
            final_distance=self.final_distance,
        )
        if not self.enable_domain_randomization:
            stage = 0
        if stage == self._domain_stage and not force:
            return
        self._domain_stage = stage

        delay_ranges = ((0, 0), (0, 2), (0, 4), (2, 8))
        low_delay, high_delay = delay_ranges[stage]
        robot = self._env.scene["robot"]
        for actuator in robot.actuators.values():
            if hasattr(actuator, "positions_delay_buffer"):
                actuator.cfg.min_delay = low_delay
                actuator.cfg.max_delay = high_delay

        mass_ranges = ((0.0, 0.0), (-0.5, 0.5), (-1.0, 1.0), (-2.0, 2.0))
        mass_cfg = self._env.event_manager.get_term_cfg(self.domain_event_names["mass"])
        mass_cfg.params["mass_distribution_params"] = mass_ranges[stage]
        self._env.event_manager.set_term_cfg(self.domain_event_names["mass"], mass_cfg)

        push_scales = (0.0, 0.0, 0.35, 1.0)
        push_cfg = self._env.event_manager.get_term_cfg(self.domain_event_names["push"])
        scale = push_scales[stage]
        push_cfg.params["velocity_range"] = {
            "x": (-0.7 * scale, 0.7 * scale),
            "y": (-0.7 * scale, 0.7 * scale),
            "z": (-0.2 * scale, 0.2 * scale),
            "roll": (-0.3 * scale, 0.3 * scale),
            "pitch": (-0.3 * scale, 0.3 * scale),
            "yaw": (-0.5 * scale, 0.5 * scale),
        }
        self._env.event_manager.set_term_cfg(self.domain_event_names["push"], push_cfg)

        material_cfg = self._env.event_manager.get_term_cfg(self.domain_event_names["material"])
        material_term = material_cfg.func
        buckets = material_term.material_buckets
        if stage == 0:
            buckets[:, 0] = 1.0
            buckets[:, 1] = 1.0
            buckets[:, 2] = 0.0
        else:
            friction_ranges = ((0.9, 1.1), (0.7, 1.2), (0.5, 1.3))
            lo, hi = friction_ranges[stage - 1]
            values = torch.linspace(lo, hi, len(buckets), device=buckets.device)
            buckets[:, 0] = values
            buckets[:, 1] = torch.minimum(values, torch.full_like(values, 1.0))
            buckets[:, 2] = 0.0

        # Material buckets are inexpensive to change, but assigning them uses a
        # PhysX CPU call. Do that once per competence-stage transition, never per
        # environment step.
        if not force:
            all_ids = torch.arange(self._env.num_envs, device=self.device)
            material_term(self._env, all_ids, **material_cfg.params)

        noise_scale = (0.0, 0.0, 0.5, 1.0)[stage]
        names = self._env.observation_manager.active_terms["policy"]
        cfgs = self._env.observation_manager._group_obs_term_cfgs["policy"]
        for term_name, final_range in self.final_sensor_noise.items():
            if term_name not in names:
                continue
            term_cfg = cfgs[names.index(term_name)]
            if term_cfg.noise is not None:
                term_cfg.noise.n_min = final_range[0] * noise_scale
                term_cfg.noise.n_max = final_range[1] * noise_scale

    def _assign_terrain(self, env_ids: torch.Tensor) -> None:
        terrain = self._env.scene.terrain
        if terrain.terrain_origins is None or len(env_ids) == 0:
            return
        if self._domain_stage < 3:
            terrain.terrain_types[env_ids] = 0
            terrain.terrain_levels[env_ids] = 0
        else:
            num_types = terrain.terrain_origins.shape[1]
            terrain.terrain_types[env_ids] = torch.randint(0, num_types, (len(env_ids),), device=self.device)
            terrain.terrain_levels[env_ids] = torch.randint(
                0, terrain.terrain_origins.shape[0], (len(env_ids),), device=self.device
            )
        terrain.env_origins[env_ids] = terrain.terrain_origins[
            terrain.terrain_levels[env_ids], terrain.terrain_types[env_ids]
        ]
