"""PPO + SelfAttention 未来状态预测 —— 行走任务训练配置。

Actor 使用 FutureStateEncoder：过去 seq_len 帧预测未来 seq_len 帧；
第 1 帧经 MLP 出动作（PPO），第 2..L 帧用延迟辅助损失拟合真实状态。
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import (
    RslRlOnPolicyRunnerCfg,
    RslRlPpoActorCriticCfg,
    RslRlPpoAlgorithmCfg,
)


@configclass
class RslRlPpoFutureAttnActorCriticCfg(RslRlPpoActorCriticCfg):
    """Actor-Critic 配置：SelfAttention 未来状态编码器 + MLP 动作头。"""

    class_name: str = "ActorCriticFutureAttn"

    seq_len: int = 16
    """过去 / 未来状态序列长度。"""

    encoder_hidden_dim: int = 256
    """Transformer 内部隐层维度。"""

    encoder_num_heads: int = 4
    """SelfAttention 头数。"""

    encoder_num_layers: int = 2
    """Transformer block 层数。"""

    encoder_feedforward_dim: int | None = None
    """FFN 隐层维度；None 时默认为 4 * encoder_hidden_dim。"""

    encoder_dropout: float = 0.0
    """Encoder dropout。"""


@configclass
class RslRlPpoFutureAttnAlgorithmCfg(RslRlPpoAlgorithmCfg):
    """PPOFutureAttn 算法配置（含延迟辅助损失）。"""

    class_name: str = "PPOFutureAttn"

    seq_len: int = 16
    """须与 policy.seq_len 一致。"""

    aux_loss_coef: float = 1.0
    """未来状态 MSE 辅助损失系数。"""


@configclass
class BaseLocomotionPPOFutureAttnRunnerCfg(RslRlOnPolicyRunnerCfg):
    """行走任务的 PPOFutureAttn 训练超参数。

    采集步数与标准 PPO 一致。跨 rollout 历史补齐 past 窗口后，每轮可监督
    ``T - seq_len`` 个决策（仅比满长度 PPO 少约 ``seq_len`` 对）。
    """

    num_steps_per_env = 24
    max_iterations = 15000
    save_interval = 500
    experiment_name = "locomotion_future_attn"
    empirical_normalization = True

    policy = RslRlPpoFutureAttnActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
        seq_len=16,
        encoder_hidden_dim=256,
        encoder_num_heads=4,
        encoder_num_layers=2,
    )
    algorithm = RslRlPpoFutureAttnAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=4,
        num_mini_batches=16,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
        seq_len=16,
        aux_loss_coef=1.0,
    )


@configclass
class K1WalkPPOFutureAttnRunnerCfg(BaseLocomotionPPOFutureAttnRunnerCfg):
    """K1 平地行走的 PPOFutureAttn runner。"""

    max_iterations = 15000
    save_interval = 200
    experiment_name = "k1_walk_future_attn"
