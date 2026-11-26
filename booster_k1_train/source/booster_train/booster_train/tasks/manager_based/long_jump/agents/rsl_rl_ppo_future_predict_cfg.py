"""PPO + 滚动未来预测 + 可学习结果头 / 可选 DiT —— 跳远 FuturePredict 配置。

超参数来源：
  ``source/booster_train/config/future_predict_k1_long_jump.yaml``
"""

from __future__ import annotations

from pathlib import Path

import yaml
from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)

_DEFAULT_YAML = (
    Path(__file__).resolve().parents[5] / "config" / "future_predict_k1_long_jump.yaml"
)


def _load_future_predict_yaml(path: Path | None = None) -> dict:
    cfg_path = path or _DEFAULT_YAML
    if not cfg_path.is_file():
        raise FileNotFoundError(f"FuturePredict yaml not found: {cfg_path}")
    with open(cfg_path, "r", encoding="utf-8") as f:
        data = yaml.safe_load(f) or {}
    if not isinstance(data, dict):
        raise TypeError(f"Expected mapping in {cfg_path}, got {type(data)}")
    print(f"[INFO] Loaded FuturePredict hyperparameters from {cfg_path}", flush=True)
    return data


_FP = _load_future_predict_yaml()
_SEQ_LEN = int(_FP["seq_len"])
_ROLL_STEPS = int(_FP["roll_steps"])
_OUTCOME_H = int(_FP.get("outcome_horizon", 40))
_OUTCOME_HIDDEN = [int(x) for x in _FP.get("outcome_hidden_dims", [256, 128])]
print(
    f"[INFO] FuturePredict cfg: seq_len={_SEQ_LEN}, roll_steps={_ROLL_STEPS}, "
    f"reward_mode={_FP.get('reward_mode', 'outcome')}, outcome_horizon={_OUTCOME_H}",
    flush=True,
)


@configclass
class RslRlPpoRollPredictActorCriticCfg(RslRlPpoActorCriticCfg):
    class_name: str = "ActorCriticRollPredict"

    seq_len: int = _SEQ_LEN
    roll_steps: int = _ROLL_STEPS
    predictor_hidden_dim: int = 256
    predictor_num_heads: int = 4
    predictor_num_layers: int = 2
    predictor_dropout: float = 0.0
    score_window: int = 16
    score_hidden_dim: int = 256
    score_num_heads: int = 4
    score_num_layers: int = 2
    score_dropout: float = 0.0
    outcome_hidden_dims: list = _OUTCOME_HIDDEN


@configclass
class RslRlPpoRollPredictAlgorithmCfg(RslRlPpoAlgorithmCfg):
    class_name: str = "PPORollPredict"

    seq_len: int = _SEQ_LEN
    roll_steps: int = _ROLL_STEPS

    aux_loss_coef: float = float(_FP.get("aux_loss_coef", 1.0))
    predictor_learning_rate: float = float(_FP.get("predictor_learning_rate", 3.0e-4))
    predictor_num_epochs: int = int(_FP.get("predictor_num_epochs", 1))
    predictor_num_mini_batches: int = int(_FP.get("predictor_num_mini_batches", 4))
    predictor_max_mini_batch_size: int = int(_FP.get("predictor_max_mini_batch_size", 1024))
    predictor_max_samples: int = int(_FP.get("predictor_max_samples", 32768))
    predictor_rollout_steps: int = int(_FP.get("predictor_rollout_steps", 3))
    predictor_rollout_discount: float = float(_FP.get("predictor_rollout_discount", 0.5))
    predictor_max_grad_norm: float = float(_FP.get("predictor_max_grad_norm", 1.0))
    pred_root_pos_coef: float = float(_FP.get("pred_root_pos_coef", 1.0))
    pred_quat_coef: float = float(_FP.get("pred_quat_coef", 2.0))
    pred_joint_pos_coef: float = float(_FP.get("pred_joint_pos_coef", 1.0))
    pred_joint_vel_coef: float = float(_FP.get("pred_joint_vel_coef", 0.25))
    pred_frame_discount: float = float(_FP.get("pred_frame_discount", 0.98))

    imag_reward_coef: float = float(_FP.get("imag_reward_coef", 0.5))
    score_checkpoint_path: str = str(_FP.get("score_checkpoint_path", ""))
    score_reward_std: float = float(_FP.get("score_reward_std", 0.5))
    score_warmup_iters: int = int(_FP.get("score_warmup_iters", 200))
    score_ramp_iters: int = int(_FP.get("score_ramp_iters", 500))
    score_max_batch_size: int = int(_FP.get("score_max_batch_size", 2048))

    imag_every_n_steps: int = int(_FP.get("imag_every_n_steps", 4))
    imag_roll_steps: int | None = _FP.get("imag_roll_steps", None)
    score_stride: int = int(_FP.get("score_stride", 1))
    score_max_windows: int = int(_FP.get("score_max_windows", 0))
    score_window_discount: float = float(_FP.get("score_window_discount", 0.99))
    score_target: str = str(_FP.get("score_target", "real_short"))
    score_t_mode: str = str(_FP.get("score_t_mode", "fixed"))
    score_t_fixed: int = int(_FP.get("score_t_fixed", 10))
    score_t_mean_samples: int = int(_FP.get("score_t_mean_samples", 4))
    score_phase_gate: bool = bool(_FP.get("score_phase_gate", True))
    score_phase_index: int = int(_FP.get("score_phase_index", 44))
    score_phase_min: float = float(_FP.get("score_phase_min", 0.15))
    score_phase_max: float = float(_FP.get("score_phase_max", 0.85))

    reward_mode: str = str(_FP.get("reward_mode", "outcome"))
    outcome_horizon: int = _OUTCOME_H
    outcome_alpha: float = float(_FP.get("outcome_alpha", 1.0))
    outcome_beta: float = float(_FP.get("outcome_beta", 1.5))
    outcome_gamma: float = float(_FP.get("outcome_gamma", 1.0))
    outcome_learning_rate: float = float(_FP.get("outcome_learning_rate", 3.0e-4))
    outcome_loss_coef: float = float(_FP.get("outcome_loss_coef", 1.0))
    outcome_num_epochs: int = int(_FP.get("outcome_num_epochs", 1))
    outcome_num_mini_batches: int = int(_FP.get("outcome_num_mini_batches", 4))
    outcome_max_samples: int = int(_FP.get("outcome_max_samples", 32768))
    outcome_max_mini_batch_size: int = int(_FP.get("outcome_max_mini_batch_size", 1024))
    outcome_max_grad_norm: float = float(_FP.get("outcome_max_grad_norm", 1.0))

    max_mini_batch_size: int = 4096


@configclass
class BaseLongJumpPPOFuturePredictRunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 80
    max_iterations = 30000
    save_interval = 100
    experiment_name = "long_jump_future_predict"
    empirical_normalization = True

    obs_groups = {
        "policy": ["policy"],
        "critic": ["critic"],
        "predict_state": ["predict_state"],
    }

    # Phase-2 dataset infrastructure only. These new buffers are not read by PPO
    # or by any existing predictor/outcome optimizer.
    predictor_data = {
        "enabled": True,
        "history_len": 16,
        "horizons": (5, 10, 20, 30, 50),
        "outcome_anchors": (-15, -10, -5, 0, 5, 10),
        "dynamics_capacity": 32768,
        "outcome_capacity": 32768,
        "print_sample_once": True,
    }

    # Phase-3 model definition only. It remains disabled and is not constructed
    # by OnPolicyRunner, PPO, or the Phase-2 collector.
    predictor_v2 = {
        "enabled": False,
        "history_len": 16,
        "horizons": (5, 10, 20, 30, 50),
        "embedding_dim": 256,
        "num_layers": 2,
        "num_heads": 4,
        "ffn_dim": 1024,
        "dropout": 0.0,
        "outcome_hidden_dim": 128,
        "huber_delta": 1.0,
        "dynamics_loss_weights": {
            "position": 1.0,
            "rotation": 1.0,
            "linear_velocity": 1.0,
            "angular_velocity": 1.0,
            "joint_position": 1.0,
            "joint_velocity": 1.0,
            "contact": 1.0,
        },
        "outcome_loss_weights": {
            "forward_jump_distance": 1.0,
            "max_com_height": 1.0,
            "landing_vertical_velocity": 1.0,
            "stable_landing": 1.0,
            "fall": 1.0,
            "success": 1.0,
        },
        "classification_pos_weights": None,
        "classification_class_weights": None,
        "normalize_state": False,
        "normalize_action": False,
        "normalize_dynamics_targets": False,
        "normalize_outcome_targets": False,
        "normalization_eps": 1.0e-2,
    }

    policy = RslRlPpoRollPredictActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        seq_len=_SEQ_LEN,
        roll_steps=_ROLL_STEPS,
        predictor_hidden_dim=256,
        predictor_num_heads=4,
        predictor_num_layers=2,
        outcome_hidden_dims=_OUTCOME_HIDDEN,
    )
    algorithm = RslRlPpoRollPredictAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        seq_len=_SEQ_LEN,
        roll_steps=_ROLL_STEPS,
        aux_loss_coef=float(_FP.get("aux_loss_coef", 1.0)),
        predictor_learning_rate=float(_FP.get("predictor_learning_rate", 3.0e-4)),
        predictor_num_epochs=int(_FP.get("predictor_num_epochs", 1)),
        predictor_num_mini_batches=int(_FP.get("predictor_num_mini_batches", 4)),
        predictor_max_mini_batch_size=int(_FP.get("predictor_max_mini_batch_size", 1024)),
        predictor_max_samples=int(_FP.get("predictor_max_samples", 32768)),
        predictor_rollout_steps=int(_FP.get("predictor_rollout_steps", 3)),
        predictor_rollout_discount=float(_FP.get("predictor_rollout_discount", 0.5)),
        predictor_max_grad_norm=float(_FP.get("predictor_max_grad_norm", 1.0)),
        pred_root_pos_coef=float(_FP.get("pred_root_pos_coef", 1.0)),
        pred_quat_coef=float(_FP.get("pred_quat_coef", 2.0)),
        pred_joint_pos_coef=float(_FP.get("pred_joint_pos_coef", 1.0)),
        pred_joint_vel_coef=float(_FP.get("pred_joint_vel_coef", 0.25)),
        pred_frame_discount=float(_FP.get("pred_frame_discount", 0.98)),
        imag_reward_coef=float(_FP.get("imag_reward_coef", 0.5)),
        score_checkpoint_path=str(_FP.get("score_checkpoint_path", "")),
        score_reward_std=float(_FP.get("score_reward_std", 0.5)),
        score_warmup_iters=int(_FP.get("score_warmup_iters", 200)),
        score_ramp_iters=int(_FP.get("score_ramp_iters", 500)),
        score_max_batch_size=int(_FP.get("score_max_batch_size", 2048)),
        imag_every_n_steps=int(_FP.get("imag_every_n_steps", 4)),
        imag_roll_steps=_FP.get("imag_roll_steps", None),
        score_stride=int(_FP.get("score_stride", 1)),
        score_max_windows=int(_FP.get("score_max_windows", 0)),
        score_window_discount=float(_FP.get("score_window_discount", 0.99)),
        score_target=str(_FP.get("score_target", "real_short")),
        score_t_mode=str(_FP.get("score_t_mode", "fixed")),
        score_t_fixed=int(_FP.get("score_t_fixed", 10)),
        score_t_mean_samples=int(_FP.get("score_t_mean_samples", 4)),
        score_phase_gate=bool(_FP.get("score_phase_gate", True)),
        score_phase_index=int(_FP.get("score_phase_index", 44)),
        score_phase_min=float(_FP.get("score_phase_min", 0.15)),
        score_phase_max=float(_FP.get("score_phase_max", 0.85)),
        reward_mode=str(_FP.get("reward_mode", "outcome")),
        outcome_horizon=_OUTCOME_H,
        outcome_alpha=float(_FP.get("outcome_alpha", 1.0)),
        outcome_beta=float(_FP.get("outcome_beta", 1.5)),
        outcome_gamma=float(_FP.get("outcome_gamma", 1.0)),
        outcome_learning_rate=float(_FP.get("outcome_learning_rate", 3.0e-4)),
        outcome_loss_coef=float(_FP.get("outcome_loss_coef", 1.0)),
        outcome_num_epochs=int(_FP.get("outcome_num_epochs", 1)),
        outcome_num_mini_batches=int(_FP.get("outcome_num_mini_batches", 4)),
        outcome_max_samples=int(_FP.get("outcome_max_samples", 32768)),
        outcome_max_mini_batch_size=int(_FP.get("outcome_max_mini_batch_size", 1024)),
        outcome_max_grad_norm=float(_FP.get("outcome_max_grad_norm", 1.0)),
        max_mini_batch_size=4096,
    )


@configclass
class K1LongJumpPPOFuturePredictRunnerCfg(BaseLongJumpPPOFuturePredictRunnerCfg):
    experiment_name = "k1_long_jump_future_predict"
