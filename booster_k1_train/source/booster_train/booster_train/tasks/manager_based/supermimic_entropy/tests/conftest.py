"""Load pure Torch modules without starting Isaac Sim or importing booster_train.tasks."""
from pathlib import Path
import sys
import types

package = types.ModuleType('supermimic_entropy_test_impl')
package.__path__ = [str(Path(__file__).resolve().parents[1])]
sys.modules['supermimic_entropy_test_impl'] = package
