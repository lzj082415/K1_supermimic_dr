from dataclasses import dataclass
from ....config import SuperMimicCfg


@dataclass
class SuperMimicMultiMotionCfg(SuperMimicCfg):
    experiment_name: str = 'k1_multimotion_supermimic_entropy'
