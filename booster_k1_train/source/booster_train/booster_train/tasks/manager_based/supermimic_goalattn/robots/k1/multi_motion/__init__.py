"""Deterministic and diagonal-Gaussian SuperMimic with goal-frame attention."""
import gymnasium as gym

_ENV = 'booster_train.tasks.manager_based.supermimic_legacy.env:SuperMimicEnv'
_SCENE = ('booster_train.tasks.manager_based.supermimic_legacy.robots.k1.multi_motion.env_cfg:'
          'SuperMimicMultiMotionEnvCfg')

gym.register(
    id='Booster-K1-MultiMotion-SuperMimicGoalAttn-v0',
    entry_point=_ENV,
    disable_env_checker=True,
    kwargs={
        'env_cfg_entry_point': _SCENE,
        'supermimic_cfg_entry_point':
            'booster_train.tasks.manager_based.supermimic_goalattn.config:GoalAttnCfg',
    },
)

gym.register(
    id='Booster-K1-MultiMotion-SuperMimicGoalAttnGauss-v0',
    entry_point=_ENV,
    disable_env_checker=True,
    kwargs={
        'env_cfg_entry_point': _SCENE,
        'supermimic_cfg_entry_point':
            'booster_train.tasks.manager_based.supermimic_goalattn.config:GoalAttnGaussCfg',
    },
)
