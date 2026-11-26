"""Reset-boundary initial-condition injection for counterfactual cohorts.

Unlike :mod:`branch_rollouts`, this adapter never rewinds a running episode. It
schedules robot state in ``MotionCommand.reset`` and invokes the ordinary
``ManagerBasedEnv.reset`` path, then restores reset-time controller state before
the first simulation step.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any

import torch


_MOTION_ENV_TENSORS = (
    "time_steps",
    "body_pos_relative_w",
    "body_quat_relative_w",
    "resample_serial",
    "last_resample_was_reset",
    "last_resample_root_pos_delta",
    "last_resample_root_orientation_delta",
    "last_resample_joint_pos_delta",
    "last_resample_root_lin_vel_delta",
    "_resample_from_reset",
)
_DELAY_NAMES = ("positions_delay_buffer", "velocities_delay_buffer", "efforts_delay_buffer")


def _one(value: torch.Tensor, source_env_id: int) -> torch.Tensor:
    return value[source_env_id : source_env_id + 1].detach().clone()


def _repeat(value: torch.Tensor, count: int, dim: int = 0) -> torch.Tensor:
    repeats = [1] * value.ndim
    repeats[dim] = count
    return value.repeat(*repeats)


def _per_env_tensor_attrs(obj: Any, num_envs: int, source_env_id: int) -> dict[str, torch.Tensor]:
    return {
        name: _one(value, source_env_id)
        for name, value in vars(obj).items()
        if isinstance(value, torch.Tensor) and value.ndim > 0 and value.shape[0] == num_envs
    }


def _copy_repeated(target: torch.Tensor, source: torch.Tensor, env_ids: torch.Tensor) -> None:
    target[env_ids] = _repeat(source.to(device=target.device, dtype=target.dtype), len(env_ids))


def _clone_nested_source(value: Any, source_env_id: int) -> Any:
    if isinstance(value, torch.Tensor):
        return _one(value, source_env_id)
    if isinstance(value, dict):
        return {key: _clone_nested_source(child, source_env_id) for key, child in value.items()}
    return value


def _cpu_nested(value: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu()
    if isinstance(value, dict):
        return {key: _cpu_nested(child) for key, child in value.items()}
    return value


def _nested_equal(left: Any, right: Any) -> bool:
    if isinstance(left, torch.Tensor) and isinstance(right, torch.Tensor):
        return torch.equal(left.detach().cpu(), right.detach().cpu())
    if isinstance(left, dict) and isinstance(right, dict):
        return left.keys() == right.keys() and all(_nested_equal(left[key], right[key]) for key in left)
    return left == right


def _hash_nested(digest: Any, value: Any) -> None:
    if isinstance(value, torch.Tensor):
        tensor = value.detach().cpu().contiguous()
        digest.update(str((tuple(tensor.shape), tensor.dtype)).encode())
        digest.update(tensor.numpy().tobytes())
    elif isinstance(value, dict):
        for key in sorted(value):
            digest.update(str(key).encode())
            _hash_nested(digest, value[key])
    else:
        digest.update(repr(value).encode())


@dataclass
class EpisodeInitialCondition:
    """Actual sampled state at an episode reset boundary, not a PhysX snapshot."""

    uid: str
    source_env_id: int
    scene_state_relative: dict[str, Any]
    motion_state: dict[str, torch.Tensor]
    motion_metrics: dict[str, torch.Tensor]
    action_manager_state: dict[str, torch.Tensor]
    action_term_state: dict[str, dict[str, torch.Tensor]]
    actuator_state: dict[str, dict[str, torch.Tensor]]
    actuator_delay_state: dict[str, dict[str, dict[str, Any]]]
    randomization_state: dict[str, torch.Tensor]
    event_timer_state: dict[str, torch.Tensor]
    reset_rng_state: dict[str, torch.Tensor | None]
    metadata: dict[str, Any]

    @staticmethod
    def schema() -> dict[str, list[str]]:
        return {
            "robot": ["root pose/velocity relative to env origin", "joint position/velocity"],
            "motion": ["motion file identity", "initial phase/time", "relative body target state"],
            "actuator": ["sampled delay", "reset-time delay ring", "per-env actuator internal state"],
            "action": ["manager current/previous action", "per-term raw/processed state"],
            "domain_randomization": ["runtime mass", "COM", "friction/material", "default joint position"],
            "disturbance": ["enabled event modes/terms", "interval schedule/timer"],
            "rng": ["CPU RNG", "CUDA RNG at source reset; sampled values are injected directly"],
        }

    def as_cpu_dict(self) -> dict[str, Any]:
        return _cpu_nested(vars(self))

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> "EpisodeInitialCondition":
        """Recreate a reset IC loaded from a ``torch.save`` artifact."""
        missing = set(cls.__dataclass_fields__).difference(payload)
        if missing:
            raise ValueError(f"EpisodeInitialCondition is missing fields: {sorted(missing)}")
        return cls(**{name: payload[name] for name in cls.__dataclass_fields__})


class K1EpisodeInitialConditionAdapter:
    """Capture one reset IC and inject it into a preallocated vector cohort."""

    def __init__(self, env: Any, *, asset_name: str = "robot", command_name: str = "motion"):
        self.env = env
        self.robot = env.scene[asset_name]
        self.command = env.command_manager.get_term(command_name)
        self.num_envs = env.num_envs
        self.device = env.device
        self._all_env_ids = torch.arange(self.num_envs, dtype=torch.long, device=self.device)
        self._static_ic_uid: str | None = None
        self._static_properties_preexisting_exact = False
        self._fresh_replay_started = False

    def capture(self, source_env_id: int = 0) -> EpisodeInitialCondition:
        if not 0 <= source_env_id < self.num_envs:
            raise IndexError(f"source_env_id={source_env_id} outside [0,{self.num_envs})")
        scene_state = _clone_nested_source(self.env.scene.get_state(is_relative=True), source_env_id)
        motion_state = {name: _one(getattr(self.command, name), source_env_id) for name in _MOTION_ENV_TENSORS}
        motion_metrics = {
            name: _one(value, source_env_id)
            for name, value in self.command.metrics.items()
            if isinstance(value, torch.Tensor) and value.shape[0] == self.num_envs
        }
        action_manager_state = {
            "action": _one(self.env.action_manager._action, source_env_id),
            "prev_action": _one(self.env.action_manager._prev_action, source_env_id),
        }
        action_term_state = {
            name: _per_env_tensor_attrs(term, self.num_envs, source_env_id)
            for name, term in self.env.action_manager._terms.items()
        }

        actuator_state: dict[str, dict[str, torch.Tensor]] = {}
        delay_state: dict[str, dict[str, dict[str, Any]]] = {}
        for actuator_name, actuator in self.robot.actuators.items():
            actuator_state[actuator_name] = _per_env_tensor_attrs(actuator, self.num_envs, source_env_id)
            delay_state[actuator_name] = {}
            for delay_name in _DELAY_NAMES:
                delay = getattr(actuator, delay_name)
                circular = delay._circular_buffer
                delay_state[actuator_name][delay_name] = {
                    "time_lag": _one(delay._time_lags, source_env_id),
                    "num_pushes": _one(circular._num_pushes, source_env_id),
                    "buffer": None if circular._buffer is None else circular._buffer[:, source_env_id : source_env_id + 1].clone(),
                    "pointer": int(circular._pointer),
                }

        view = self.robot.root_physx_view
        randomization = {
            "default_mass": _one(self.robot.data.default_mass, source_env_id),
            "default_joint_pos": _one(self.robot.data.default_joint_pos, source_env_id),
            "body_com_pos_b": _one(self.robot.data.body_com_pos_b, source_env_id),
            "runtime_mass": _one(view.get_masses(), source_env_id),
            "runtime_com": _one(view.get_coms(), source_env_id),
            "runtime_material": _one(view.get_material_properties(), source_env_id),
        }
        event_timers = {
            f"interval.{index}": _one(value, source_env_id)
            for index, value in enumerate(getattr(self.env.event_manager, "_interval_term_time_left", []))
        }
        cpu_rng = torch.get_rng_state().clone()
        cuda_rng = torch.cuda.get_rng_state(self.device).clone() if torch.cuda.is_available() else None
        metadata = {
            "schema_version": 1,
            "motion_file": str(self.command.cfg.motion_file),
            "motion_play": bool(self.command.cfg.play),
            "active_event_modes": list(self.env.event_manager.available_modes),
            "active_event_terms": {
                mode: list(names) for mode, names in self.env.event_manager.active_terms.items()
            },
            "injection_api": "fresh-process MotionCommand.reset + ManagerBasedEnv.reset",
        }
        unhashed = {
            "scene": scene_state,
            "motion": motion_state,
            "action": action_manager_state,
            "actuator_delay": delay_state,
            "randomization": randomization,
            "events": event_timers,
        }
        digest = hashlib.sha256()
        _hash_nested(digest, unhashed)
        uid = digest.hexdigest()[:20]
        return EpisodeInitialCondition(
            uid=uid,
            source_env_id=source_env_id,
            scene_state_relative=scene_state,
            motion_state=motion_state,
            motion_metrics=motion_metrics,
            action_manager_state=action_manager_state,
            action_term_state=action_term_state,
            actuator_state=actuator_state,
            actuator_delay_state=delay_state,
            randomization_state=randomization,
            event_timer_state=event_timers,
            reset_rng_state={"cpu": cpu_rng, "cuda": cuda_rng},
            metadata=metadata,
        )

    def _inject_randomization(self, ic: EpisodeInitialCondition, env_ids: torch.Tensor) -> None:
        state = ic.randomization_state
        _copy_repeated(self.robot.data.default_mass, state["default_mass"], env_ids)
        _copy_repeated(self.robot.data.default_joint_pos, state["default_joint_pos"], env_ids)
        _copy_repeated(self.robot.data.body_com_pos_b, state["body_com_pos_b"], env_ids)
        view = self.robot.root_physx_view
        physx_ids = env_ids.detach().cpu()
        current = {
            "runtime_mass": view.get_masses(),
            "runtime_com": view.get_coms(),
            "runtime_material": view.get_material_properties(),
        }
        self._static_properties_preexisting_exact = all(
            torch.equal(
                value,
                _repeat(state[name], len(env_ids)).to(device=value.device, dtype=value.dtype),
            )
            for name, value in current.items()
        )
        if self._static_properties_preexisting_exact:
            return
        # Property tensor views use their own native device (CPU in this PhysX
        # build), while indices are always CPU.
        view.set_masses(
            _repeat(state["runtime_mass"], len(env_ids)).to(current["runtime_mass"]), physx_ids
        )
        view.set_coms(
            _repeat(state["runtime_com"], len(env_ids)).to(current["runtime_com"]), physx_ids
        )
        view.set_material_properties(
            _repeat(state["runtime_material"], len(env_ids)).to(current["runtime_material"]), physx_ids
        )

    def _inject_manager_state(self, ic: EpisodeInitialCondition, env_ids: torch.Tensor) -> None:
        for name, value in ic.motion_state.items():
            _copy_repeated(getattr(self.command, name), value, env_ids)
        for name, value in ic.motion_metrics.items():
            _copy_repeated(self.command.metrics[name], value, env_ids)
        _copy_repeated(self.env.action_manager._action, ic.action_manager_state["action"], env_ids)
        _copy_repeated(self.env.action_manager._prev_action, ic.action_manager_state["prev_action"], env_ids)
        for term_name, attrs in ic.action_term_state.items():
            term = self.env.action_manager._terms[term_name]
            for name, value in attrs.items():
                _copy_repeated(getattr(term, name), value, env_ids)

        for actuator_name, attrs in ic.actuator_state.items():
            actuator = self.robot.actuators[actuator_name]
            for name, value in attrs.items():
                _copy_repeated(getattr(actuator, name), value, env_ids)
            for delay_name, saved in ic.actuator_delay_state[actuator_name].items():
                delay = getattr(actuator, delay_name)
                circular = delay._circular_buffer
                delays = _repeat(saved["time_lag"], len(env_ids)).to(device=self.device, dtype=torch.int)
                delay.set_time_lag(delays, env_ids)
                _copy_repeated(circular._num_pushes, saved["num_pushes"], env_ids)
                if saved["buffer"] is not None:
                    if circular._buffer is None:
                        shape = list(saved["buffer"].shape)
                        shape[1] = self.num_envs
                        circular._buffer = torch.zeros(shape, dtype=saved["buffer"].dtype, device=self.device)
                    circular._buffer[:, env_ids] = _repeat(saved["buffer"], len(env_ids), dim=1)
                circular._pointer = int(saved["pointer"])

        for key, value in ic.event_timer_state.items():
            index = int(key.rsplit(".", 1)[1])
            _copy_repeated(self.env.event_manager._interval_term_time_left[index], value, env_ids)

    def adopt_matching_fresh_reset(self, ic: EpisodeInitialCondition) -> dict[str, Any]:
        """Adopt an already identical first reset without any simulator writes."""
        if self.num_envs != 1:
            raise ValueError("Process-isolated replay requires num_envs=1")
        if self._fresh_replay_started:
            raise RuntimeError("Fresh reset may only be adopted once")
        current = self.capture(0)
        compared_fields = (
            "scene_state_relative",
            "motion_state",
            "motion_metrics",
            "action_manager_state",
            "action_term_state",
            "actuator_state",
            "actuator_delay_state",
            "randomization_state",
            "event_timer_state",
            "reset_rng_state",
        )
        mismatches = [
            name for name in compared_fields
            if not _nested_equal(getattr(current, name), getattr(ic, name))
        ]
        if current.uid != ic.uid or mismatches:
            raise RuntimeError(
                f"Fresh reset does not match IC {ic.uid}: current_uid={current.uid}, fields={mismatches}"
            )
        self._static_ic_uid = ic.uid
        self._static_properties_preexisting_exact = True
        self._fresh_replay_started = True
        return {
            "current_uid": current.uid,
            "saved_uid": ic.uid,
            "all_serialized_fields_exact": True,
            "compared_fields": compared_fields,
            "simulator_state_writes": 0,
            "additional_resets": 0,
        }

    def inject_at_reset(self, ic: EpisodeInitialCondition, env_ids: torch.Tensor | None = None) -> dict[str, Any]:
        """Inject ``ic`` before the first physics step of a fresh process."""
        ids = self._all_env_ids if env_ids is None else env_ids.to(device=self.device, dtype=torch.long)
        if self._fresh_replay_started:
            raise RuntimeError("Replay requires a fresh simulator process; repeated reset is hard-gated")
        # Startup properties do not change in ManagerBasedEnv._reset_idx. Apply
        # them once while the freshly-created environment is already at a reset
        # boundary; repeating PhysX property setters after a rollout is both
        # unnecessary and unsupported by this replay path.
        if self._static_ic_uid is None:
            self._inject_randomization(ic, ids)
            self._static_ic_uid = ic.uid
        elif self._static_ic_uid != ic.uid:
            raise RuntimeError("One adapter may replay only one static EpisodeInitialCondition")
        robot_state = ic.scene_state_relative["articulation"]["robot"]
        self.command.schedule_reset_initial_condition(
            ids,
            root_pose_relative=_repeat(robot_state["root_pose"], len(ids)),
            root_velocity=_repeat(robot_state["root_velocity"], len(ids)),
            joint_pos=_repeat(robot_state["joint_position"], len(ids)),
            joint_vel=_repeat(robot_state["joint_velocity"], len(ids)),
            time_steps=_repeat(ic.motion_state["time_steps"], len(ids)),
        )
        if len(ids) != self.num_envs or not torch.equal(ids, self._all_env_ids):
            raise NotImplementedError("Phase 4.5B-R injects only a full preallocated cohort")
        # No physics step has occurred since construction/capture. This is the
        # only explicit reset in the process and consumes the scheduled IC in
        # MotionCommand's ordinary reset writer.
        self.env.reset(env_ids=ids)
        self._fresh_replay_started = True
        self._inject_manager_state(ic, ids)
        self.env.observation_manager.reset(ids)
        if hasattr(self.env, "predictor_data_provider"):
            self.env.predictor_data_provider.initialize_predictor_data()
        self.env.obs_buf = self.env.observation_manager.compute(update_history=True)
        return self.env.obs_buf

    def current_state(self) -> dict[str, torch.Tensor]:
        """Return cohort state with root position expressed relative to env origins."""
        return {
            "root_pos": self.robot.data.root_pos_w - self.env.scene.env_origins,
            "root_vel": self.robot.data.root_vel_w,
            "joint_pos": self.robot.data.joint_pos,
            "joint_vel": self.robot.data.joint_vel,
        }

    def reset_match_report(self, ic: EpisodeInitialCondition) -> dict[str, float]:
        state = self.env.scene.get_state(is_relative=True)["articulation"]["robot"]
        saved = ic.scene_state_relative["articulation"]["robot"]
        report = {
            key: float((value - _repeat(saved[key], self.num_envs)).abs().amax().item())
            for key, value in state.items()
        }
        report["motion_time_step"] = float(
            (self.command.time_steps - ic.motion_state["time_steps"].expand(self.num_envs)).abs().amax().item()
        )
        report["static_properties_preexisting_exact"] = self._static_properties_preexisting_exact
        return report
