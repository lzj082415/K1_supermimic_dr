"""Register K1 fight_001 without changing the existing PPO/SAC task."""
import gymnasium as gym

gym.register(
    id='Booster-K1-Fight001-SuperMimicEntropyLegacy-v0',
    entry_point='booster_train.tasks.manager_based.supermimic_entropy_legacy.env:SuperMimicEnv',
    disable_env_checker=True,
    kwargs={
        'env_cfg_entry_point': f'{__name__}.env_cfg:SuperMimicFightEnvCfg',
        'supermimic_cfg_entry_point': f'{__name__}.agent_cfg:SuperMimicFightCfg',
    },
)
