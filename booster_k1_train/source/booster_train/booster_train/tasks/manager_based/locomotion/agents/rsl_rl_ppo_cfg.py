"""PPO 训练配置 —— 机器人行走（Locomotion）任务。

提供 BaseLocomotionPPORunnerCfg（基础 PPO runner）和 K1WalkPPORunnerCfg（K1 专用）。
"""

from isaaclab.utils import configclass
from isaaclab_rl.rsl_rl import RslRlOnPolicyRunnerCfg, RslRlPpoActorCriticCfg, RslRlPpoAlgorithmCfg


@configclass
class BaseLocomotionPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """行走任务的 PPO 训练超参数。

    网络规模适配 K1 的 22 自由度；控制频率通过 decimation=4（sim dt=0.005，控制 dt=0.02）。
    """

    num_steps_per_env = 24
    max_iterations = 15000
    save_interval = 500
    experiment_name = "locomotion"
    empirical_normalization = True

    policy = RslRlPpoActorCriticCfg(
        init_noise_std=1.0,
        noise_std_type="log",
        actor_hidden_dims=[512, 256, 128],
        critic_hidden_dims=[512, 256, 128],
        activation="elu",
    )
    algorithm = RslRlPpoAlgorithmCfg(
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
    )


@configclass
class K1WalkPPORunnerCfg(BaseLocomotionPPORunnerCfg):
    """K1 平地行走的 PPO runner。

    相比基类，减少了最大迭代数并提高了保存频率，便于快速迭代。
    """

    max_iterations = 15000
    save_interval = 200
    experiment_name = "k1_walk"