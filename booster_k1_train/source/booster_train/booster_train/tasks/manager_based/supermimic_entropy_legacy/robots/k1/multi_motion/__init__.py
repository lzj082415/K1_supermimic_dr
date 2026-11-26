"""Register K1 multi-clip entropy SuperMimic without replacing fight_001."""
import gymnasium as gym

gym.register(
    id='Booster-K1-MultiMotion-SuperMimicEntropyLegacy-v0',
    entry_point='booster_train.tasks.manager_based.supermimic_entropy_legacy.env:SuperMimicEnv',
    disable_env_checker=True,
    kwargs={
        'env_cfg_entry_point': f'{__name__}.env_cfg:SuperMimicMultiMotionEnvCfg',
        'supermimic_cfg_entry_point': f'{__name__}.agent_cfg:SuperMimicMultiMotionCfg',
    },
)
