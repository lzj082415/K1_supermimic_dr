"""Run pure Torch tests outside Isaac Lab's auto-importing parent package."""
from pathlib import Path
import subprocess
import sys
import tempfile

if __name__ == '__main__':
    tests = Path(__file__).resolve().parent
    with tempfile.TemporaryDirectory(prefix='supermimic_tests_') as temporary:
        root = Path(temporary)
        for name in ('conftest.py', 'test_supermimic.py', 'golden_reference.json'):
            (root/name).symlink_to(tests/name)
        raise SystemExit(subprocess.call([sys.executable, '-m', 'pytest', '-q', '--tb=short', str(root)], cwd=root))
