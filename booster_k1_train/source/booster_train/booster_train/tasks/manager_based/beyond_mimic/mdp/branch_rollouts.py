"""Full-state snapshot adapter for credible single-environment branch rollouts.

The adapter intentionally targets the concrete K1/Isaac Lab state used by this
repository.  It restores public simulator state through articulation writers and
restores controller/manager histories in-place.  PhysX solver warm-start caches are
not exposed; callers must gate interventions with the no-op consistency test.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import torch


@dataclass
class SimulatorSnapshot:
    tensors: dict[str, torch.Tensor]
    scalars: dict[str, int | float | bool | None]
    static_fingerprint: dict[str, torch.Tensor]
    cpu_rng_state: torch.Tensor
    cuda_rng_state: torch.Tensor | None


def _tensor_attrs(obj: Any) -> dict[str, torch.Tensor]:
    return {name: value.clone() for name, value in vars(obj).items() if isinstance(value, torch.Tensor)}


def _restore_tensor_attrs(obj: Any, values: dict[str, torch.Tensor]) -> None:
    for name, saved in values.items():
        current = getattr(obj, name, None)
        if not isinstance(current, torch.Tensor):
            raise RuntimeError(f"Snapshot target {type(obj).__name__}.{name} is no longer a tensor")
        if current.shape != saved.shape:
            raise RuntimeError(f"Shape changed for {type(obj).__name__}.{name}: {current.shape} != {saved.shape}")
        current.copy_(saved)


def _capture_circular(prefix: str, delay_buffer: Any, tensors: dict[str, torch.Tensor], scalars: dict[str, Any]) -> None:
    circular = delay_buffer._circular_buffer
    tensors[f"{prefix}.time_lags"] = delay_buffer._time_lags.clone()
    tensors[f"{prefix}.num_pushes"] = circular._num_pushes.clone()
    if circular._buffer is not None:
        tensors[f"{prefix}.buffer"] = circular._buffer.clone()
    scalars[f"{prefix}.pointer"] = circular._pointer
    scalars[f"{prefix}.min_time_lag"] = delay_buffer._min_time_lag
    scalars[f"{prefix}.max_time_lag"] = delay_buffer._max_time_lag


def _restore_circular(prefix: str, delay_buffer: Any, tensors: dict[str, torch.Tensor], scalars: dict[str, Any]) -> None:
    circular = delay_buffer._circular_buffer
    delay_buffer._time_lags.copy_(tensors[f"{prefix}.time_lags"])
    circular._num_pushes.copy_(tensors[f"{prefix}.num_pushes"])
    saved_buffer = tensors.get(f"{prefix}.buffer")
    if saved_buffer is None:
        circular._buffer = None
    elif circular._buffer is None or circular._buffer.shape != saved_buffer.shape:
        circular._buffer = saved_buffer.clone()
    else:
        circular._buffer.copy_(saved_buffer)
    circular._pointer = int(scalars[f"{prefix}.pointer"])
    delay_buffer._min_time_lag = int(scalars[f"{prefix}.min_time_lag"])
    delay_buffer._max_time_lag = int(scalars[f"{prefix}.max_time_lag"])


class K1BranchSnapshotter:
    """Capture/restore every project-visible state affecting a K1 future branch."""

    DELAY_NAMES = ("positions_delay_buffer", "velocities_delay_buffer", "efforts_delay_buffer")

    def __init__(
        self,
        env: Any,
        *,
        asset_name: str = "robot",
        command_name: str = "motion",
        sensor_name: str = "contact_forces",
        outcome_term_name: str = "jump_outcome_metrics",
        verbose: bool = False,
    ):
        if env.num_envs != 1:
            raise ValueError("Sequential branch restore currently requires num_envs=1.")
        self.env = env
        self.robot = env.scene[asset_name]
        self.command = env.command_manager.get_term(command_name)
        self.sensor = env.scene[sensor_name]
        self.verbose = verbose
        self._env_ids = torch.arange(env.num_envs, dtype=torch.long, device=env.device)
        term_cfg = env.termination_manager.get_term_cfg(outcome_term_name)
        self.tracker = term_cfg.func
        # Startup randomization is static for a sequential branch experiment.
        # PhysX getters synchronize, so read them once rather than on every ring frame.
        self._initial_static_fingerprint = self._static_fingerprint()

    def _log(self, message: str) -> None:
        if self.verbose:
            print(f"[RESTORE] {message}", flush=True)

    @staticmethod
    def schema() -> dict[str, list[str]]:
        return {
            "robot": ["root_state_w[1,13]", "joint_pos/vel[1,J]", "joint targets", "external wrench"],
            "actuator": ["computed/applied effort", "joint velocity cache", "3 delay rings per actuator"],
            "action": ["current/previous action", "term raw/processed action"],
            "motion": ["phase/time", "relative targets", "adaptive sampler", "resample instrumentation"],
            "episode": ["episode/reset/reward buffers", "sim/common step counters"],
            "termination": ["term dones", "last episode dones", "terminated/time-out buffers"],
            "contact": ["force histories", "air/contact timers", "sensor timestamps/outdated flags"],
            "jump_outcome": ["debounce/candidate/outcome state", "boundary/completed-outcome provider state"],
            "events_rng": ["interval/reset timers", "torch CPU RNG", "torch CUDA RNG"],
            "static_check": ["mass", "COM", "default joint position", "runtime joint mapping"],
        }

    def _static_fingerprint(self) -> dict[str, torch.Tensor]:
        result = {
            "default_mass": self.robot.data.default_mass.clone(),
            "body_com_pos_b": self.robot.data.body_com_pos_b.clone(),
            "default_joint_pos": self.robot.data.default_joint_pos.clone(),
        }
        view = self.robot.root_physx_view
        for name, method_name in (
            ("runtime_mass", "get_masses"),
            ("runtime_com", "get_coms"),
            ("runtime_material", "get_material_properties"),
        ):
            method = getattr(view, method_name, None)
            if method is not None:
                result[name] = method().clone()
        return result

    def capture(self) -> SimulatorSnapshot:
        t: dict[str, torch.Tensor] = {}
        s: dict[str, int | float | bool | None] = {}
        t["robot.root_state"] = self.robot.data.root_state_w.clone()
        t["robot.joint_pos"] = self.robot.data.joint_pos.clone()
        t["robot.joint_vel"] = self.robot.data.joint_vel.clone()
        for name in (
            "_joint_pos_target_sim", "_joint_vel_target_sim", "_joint_effort_target_sim",
            "_external_force_b", "_external_torque_b", "_external_wrench_positions_b",
        ):
            t[f"robot.{name}"] = getattr(self.robot, name).clone()
        for name in ("joint_pos_target", "joint_vel_target", "joint_effort_target", "_previous_joint_vel", "joint_acc"):
            value = getattr(self.robot.data, name, None)
            if isinstance(value, torch.Tensor):
                t[f"robot.data.{name}"] = value.clone()

        for actuator_name, actuator in self.robot.actuators.items():
            for name, value in _tensor_attrs(actuator).items():
                t[f"actuator.{actuator_name}.attr.{name}"] = value
            for delay_name in self.DELAY_NAMES:
                _capture_circular(f"actuator.{actuator_name}.{delay_name}", getattr(actuator, delay_name), t, s)

        action_manager = self.env.action_manager
        t["action.manager.action"] = action_manager._action.clone()
        t["action.manager.prev_action"] = action_manager._prev_action.clone()
        for term_name, term in action_manager._terms.items():
            for name, value in _tensor_attrs(term).items():
                t[f"action.term.{term_name}.{name}"] = value

        for name, value in _tensor_attrs(self.command).items():
            t[f"motion.{name}"] = value
        for name, value in self.command.metrics.items():
            if isinstance(value, torch.Tensor):
                t[f"motion.metrics.{name}"] = value.clone()

        for name in ("episode_length_buf", "reset_buf", "reset_terminated", "reset_time_outs", "reward_buf"):
            value = getattr(self.env, name, None)
            if isinstance(value, torch.Tensor):
                t[f"env.{name}"] = value.clone()
        s["env.common_step_counter"] = int(self.env.common_step_counter)
        s["env.sim_step_counter"] = int(self.env._sim_step_counter)

        for name, value in _tensor_attrs(self.env.termination_manager).items():
            t[f"termination.{name}"] = value

        for name, value in vars(self.sensor._data).items():
            if isinstance(value, torch.Tensor):
                t[f"contact.data.{name}"] = value.clone()
        for name in ("_timestamp", "_timestamp_last_update", "_is_outdated"):
            t[f"contact.{name}"] = getattr(self.sensor, name).clone()

        for name, value in _tensor_attrs(self.tracker.state).items():
            t[f"outcome.state.{name}"] = value
        for name, value in _tensor_attrs(self.tracker).items():
            t[f"outcome.tracker.{name}"] = value
        s["outcome.fall_terms_validated"] = bool(self.tracker._fall_terms_validated)

        event_manager = self.env.event_manager
        for index, value in enumerate(getattr(event_manager, "_interval_term_time_left", [])):
            t[f"events.interval.{index}"] = value.clone()
        for name in ("_reset_term_last_triggered_step_id", "_reset_term_last_triggered_once"):
            for index, value in enumerate(getattr(event_manager, name, [])):
                t[f"events.{name}.{index}"] = value.clone()

        # Observation histories are normally disabled for this task, but capture any
        # configured CircularBuffer so the adapter remains correct if that changes.
        for group_name, group in self.env.observation_manager._group_obs_term_history_buffer.items():
            for term_name, circular in group.items():
                prefix = f"observation.{group_name}.{term_name}"
                t[f"{prefix}.num_pushes"] = circular._num_pushes.clone()
                if circular._buffer is not None:
                    t[f"{prefix}.buffer"] = circular._buffer.clone()
                s[f"{prefix}.pointer"] = circular._pointer

        cpu_rng = torch.get_rng_state().clone()
        cuda_rng = torch.cuda.get_rng_state(self.env.device).clone() if torch.cuda.is_available() else None
        static = {name: value.clone() for name, value in self._initial_static_fingerprint.items()}
        return SimulatorSnapshot(t, s, static, cpu_rng, cuda_rng)

    def restore(self, snapshot: SimulatorSnapshot) -> None:
        # Startup terms are not invoked by ManagerBasedRLEnv._reset_idx, so static
        # PhysX properties cannot change during these sequential branches.  Avoid
        # synchronous get_masses/get_coms calls here; verify the mutable cached
        # defaults that reset events can observe instead.
        for name, current in (
            ("default_mass", self.robot.data.default_mass),
            ("default_joint_pos", self.robot.data.default_joint_pos),
        ):
            if not torch.equal(current, snapshot.static_fingerprint[name]):
                raise RuntimeError(f"Static/domain-randomization state changed for {name}; branch comparison refused")
        self._log("static-check")

        t, s = snapshot.tensors, snapshot.scalars
        # Isaac Lab's working state-write path resets scene elements before
        # articulation writes.  This clears PhysX-side transient ownership; all
        # changed actuator/sensor state is restored from the snapshot below.
        self.env.scene.reset(self._env_ids)
        self._log("scene-reset")
        self.robot.write_root_pose_to_sim(t["robot.root_state"][:, :7], env_ids=self._env_ids)
        self._log("root-pose")
        self.robot.write_root_velocity_to_sim(t["robot.root_state"][:, 7:], env_ids=self._env_ids)
        self._log("root-velocity")
        self.robot.write_joint_state_to_sim(t["robot.joint_pos"], t["robot.joint_vel"], env_ids=self._env_ids)
        self._log("joints")
        for name in (
            "_joint_pos_target_sim", "_joint_vel_target_sim", "_joint_effort_target_sim",
            "_external_force_b", "_external_torque_b", "_external_wrench_positions_b",
        ):
            getattr(self.robot, name).copy_(t[f"robot.{name}"])
        for name in ("joint_pos_target", "joint_vel_target", "joint_effort_target", "_previous_joint_vel", "joint_acc"):
            key = f"robot.data.{name}"
            if key in t:
                getattr(self.robot.data, name).copy_(t[key])

        for actuator_name, actuator in self.robot.actuators.items():
            attrs = {
                key.rsplit(".", 1)[-1]: value
                for key, value in t.items()
                if key.startswith(f"actuator.{actuator_name}.attr.")
            }
            _restore_tensor_attrs(actuator, attrs)
            for delay_name in self.DELAY_NAMES:
                _restore_circular(f"actuator.{actuator_name}.{delay_name}", getattr(actuator, delay_name), t, s)
        self._log("actuators")

        self.env.action_manager._action.copy_(t["action.manager.action"])
        self.env.action_manager._prev_action.copy_(t["action.manager.prev_action"])
        for term_name, term in self.env.action_manager._terms.items():
            attrs = {
                key.rsplit(".", 1)[-1]: value
                for key, value in t.items()
                if key.startswith(f"action.term.{term_name}.")
            }
            _restore_tensor_attrs(term, attrs)
        self._log("actions")

        motion_attrs = {key[len("motion."):]: value for key, value in t.items() if key.startswith("motion.") and not key.startswith("motion.metrics.")}
        _restore_tensor_attrs(self.command, motion_attrs)
        for name in self.command.metrics:
            key = f"motion.metrics.{name}"
            if key in t:
                self.command.metrics[name].copy_(t[key])
        self._log("motion")

        for key, value in t.items():
            if key.startswith("env."):
                getattr(self.env, key[len("env."):]).copy_(value)
        self.env.common_step_counter = int(s["env.common_step_counter"])
        self.env._sim_step_counter = int(s["env.sim_step_counter"])
        _restore_tensor_attrs(
            self.env.termination_manager,
            {key[len("termination."):]: value for key, value in t.items() if key.startswith("termination.")},
        )
        self._log("env-termination")

        for key, value in t.items():
            if key.startswith("contact.data."):
                getattr(self.sensor._data, key[len("contact.data."):]).copy_(value)
        for name in ("_timestamp", "_timestamp_last_update", "_is_outdated"):
            getattr(self.sensor, name).copy_(t[f"contact.{name}"])
        _restore_tensor_attrs(
            self.tracker.state,
            {key[len("outcome.state."):]: value for key, value in t.items() if key.startswith("outcome.state.")},
        )
        _restore_tensor_attrs(
            self.tracker,
            {key[len("outcome.tracker."):]: value for key, value in t.items() if key.startswith("outcome.tracker.")},
        )
        self.tracker._fall_terms_validated = bool(s["outcome.fall_terms_validated"])
        self._log("contact-outcome")

        for index, value in enumerate(getattr(self.env.event_manager, "_interval_term_time_left", [])):
            value.copy_(t[f"events.interval.{index}"])
        for name in ("_reset_term_last_triggered_step_id", "_reset_term_last_triggered_once"):
            for index, value in enumerate(getattr(self.env.event_manager, name, [])):
                value.copy_(t[f"events.{name}.{index}"])
        for group_name, group in self.env.observation_manager._group_obs_term_history_buffer.items():
            for term_name, circular in group.items():
                prefix = f"observation.{group_name}.{term_name}"
                circular._num_pushes.copy_(t[f"{prefix}.num_pushes"])
                saved = t.get(f"{prefix}.buffer")
                circular._buffer = None if saved is None else saved.clone()
                circular._pointer = int(s[f"{prefix}.pointer"])

        torch.set_rng_state(snapshot.cpu_rng_state)
        if snapshot.cuda_rng_state is not None:
            torch.cuda.set_rng_state(snapshot.cuda_rng_state, self.env.device)
        self._log("events-observation-rng")

    def assert_restored(self, snapshot: SimulatorSnapshot, atol: float = 1.0e-7) -> None:
        checks = {
            "root_state": self.robot.data.root_state_w,
            "joint_pos": self.robot.data.joint_pos,
            "joint_vel": self.robot.data.joint_vel,
        }
        for name, current in checks.items():
            saved = snapshot.tensors[f"robot.{name}"]
            if not torch.allclose(current, saved, atol=atol, rtol=0.0):
                error = float((current - saved).abs().max())
                raise RuntimeError(f"Restore verification failed for {name}: max_abs={error:.3e}")
