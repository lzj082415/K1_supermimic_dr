"""Algorithm parameters live locally, independently of rsl_rl PPO/SAC configs."""
from dataclasses import dataclass
from ....config import SuperMimicCfg


@dataclass
class SuperMimicFightCfg(SuperMimicCfg):
    experiment_name: str = 'k1_fight_001_supermimic_entropy'
