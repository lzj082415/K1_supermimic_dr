"""K1 SuperMimic environment that tracks every top-level k1_*.npz clip."""
from pathlib import Path
from booster_assets import BOOSTER_ASSETS_DIR
from ..fight_001.env_cfg import SuperMimicFightEnvCfg


def default_k1_motion_files():
    root = Path(BOOSTER_ASSETS_DIR)/'motions'/'K1'
    library = root/'npz'
    if library.is_dir():
        files = sorted(str(path) for path in library.rglob('*.npz'))
        if files:
            return files
    files = sorted(str(path) for path in root.glob('k1_*.npz'))
    return files or [str(root/'k1_fight_001.npz')]


class SuperMimicMultiMotionEnvCfg(SuperMimicFightEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        files = default_k1_motion_files()
        self.commands.motion.motion_files = files
        self.commands.motion.motion_file = files[0]
