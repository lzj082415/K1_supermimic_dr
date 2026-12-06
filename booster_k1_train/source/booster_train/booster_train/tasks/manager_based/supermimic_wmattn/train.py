"""Standalone entry for the attention world model.

The aligned trainer is not modified.  Its source is read here and exactly one
import is retargeted -- ``AlignedRunner`` becomes ``WmAttnRunner`` -- then the
result is executed.  Parser, cfg overrides, env construction, checkpoint/resume,
evaluation and ``supervise`` (the SIGINT-safe worker/supervisor split) are
therefore the aligned code verbatim: a WmAttn run differs from an aligned run
only in the world-model module the cfg selects.

Block dimensions come from the task's own cfg (``wm_d_model`` / ``wm_n_heads`` /
``wm_ff_mult``), so the CLI is identical to the aligned one.
"""
import sys
from pathlib import Path

_ALIGNED = Path(__file__).resolve().parents[1] / 'supermimic_aligned' / 'train.py'

_NEEDLE = ('from booster_train.tasks.manager_based.supermimic_aligned.runner '
           'import AlignedRunner')
_SWAP = ('from booster_train.tasks.manager_based.supermimic_wmattn.runner '
         'import WmAttnRunner as AlignedRunner')


def _patched_source():
    source = _ALIGNED.read_text()
    if _NEEDLE not in source:
        raise RuntimeError('aligned train.py no longer binds AlignedRunner the expected way')
    return source.replace(_NEEDLE, _SWAP, 1)


def main():
    # A worker re-invokes ``sys.executable __file__ --_worker``; that child is
    # this module again, so it has to forward the worker flag to the patched
    # source instead of spawning a supervisor of its own.
    if '--_worker' in sys.argv:
        sys.argv.remove('--_worker')
        scope = {'__name__': '__aligned_worker__', '__file__': str(_ALIGNED)}
        exec(compile(_patched_source(), str(_ALIGNED), 'exec'), scope)
        scope['main']()
        return
    scope = {'__name__': '__main__', '__file__': str(_ALIGNED)}
    exec(compile(_patched_source(), str(_ALIGNED), 'exec'), scope)


if __name__ == '__main__':
    main()
