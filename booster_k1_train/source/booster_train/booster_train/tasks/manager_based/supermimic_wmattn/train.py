"""Standalone entry: the DR trainer with the attention world model.

Nothing in the DR or aligned sources is edited on disk.  Their text is read
here, two imports are retargeted, and the result runs:

* ``DrRunner`` -> ``WmAttnRunner`` -- only the world-model module changes;
* the ``torch.compile`` step block in ``Learner.__init__`` (which lives in
  ``<aligned>/learner.py`` and is pulled in via the DR runner) runs only when
  ``cfg.compile_mode`` is set (and not ``none``) *and* ``cfg.wm_compile_self``
  is off.

Parser, cfg overrides, push/DR wiring, env construction, checkpoint/resume,
evaluation, ``supervise`` and every other learner line are the DR code verbatim.

Why the switch: the aligned code wraps the whole fused ``model_step`` /
``imagined_step`` in ``torch.compile``.  One imagined step is hundreds of tiny
ops (world model, integrate, kinematics, reward, termination), so Inductor
spends minutes fusing the graph and builds another one for every distinct row
count (policy batch, probe batch, capped-start subset).  ``wm_compile_self``
keeps that call structure but compiles only ``AttnDynamics.forward``, whose
``(B, 2, d)`` shape is static -- one small graph, reused by every caller.

Switches (env, because the DR parser is untouched):
``WM_COMPILE_SELF=1`` (default on) and ``WM_FAST_STEP=1`` (default on) are the
parts that keep this box usable; set them to ``0`` to recover the aligned
behaviour exactly.  ``COMPILE_MODE=none`` disables compilation entirely.

Two-process contract: the DR entry's ``main`` is a supervisor that re-execs
``sys.executable __file__ --_worker ...`` and, in its child, calls ``main()``.
``main`` here therefore runs the DR text with ``__file__`` bound to *this*
file and ``main`` bound to the worker body, so both hops come back here.

Block dimensions come from ``WmAttnCfg`` (``wm_d_model`` / ``wm_n_heads`` /
``wm_ff_mult`` / ``wm_read``).
"""
import sys
from pathlib import Path

_HERE = Path(__file__).resolve().parent          # .../tasks/manager_based/supermimic_wmattn
_SELF = _HERE / 'train.py'
_DR = _HERE.parent / 'supermimic_dr' / 'train.py'
_LEARNER = _HERE.parent / 'supermimic_aligned' / 'learner.py'

_DR_NEEDLE = 'from booster_train.tasks.manager_based.supermimic_dr.runner import DrRunner'
_DR_SWAP = ('from booster_train.tasks.manager_based.supermimic_wmattn.runner '
            'import WmAttnRunner as DrRunner')

_LEARNER_NEEDLE = ("        if (cfg.compile_mode and cfg.compile_mode != 'none'\n"
                   "                and torch.device(device).type == 'cuda'):\n")
_LEARNER_SWAP = ("        if (cfg.compile_mode and cfg.compile_mode != 'none'\n"
                 "                and not getattr(cfg, 'wm_compile_self', False)\n"
                 "                and torch.device(device).type == 'cuda'):\n")


def _flag(name, default=True):
    import os
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in ('1', 'true', 'yes', 'on')


def _patch(source, needle, swap, where):
    if needle not in source:
        raise RuntimeError(f'{where} no longer contains the expected line: {needle!r}')
    return source.replace(needle, swap, 1)


def _install(compile_self, fast_step):
    """Guard the compile line (memory only) and hand the switches to the cfg.

    Done before the runner is imported so ``Learner`` is built from the patched
    class object; the switches are plain ``WmAttnCfg`` fields, set through the
    registry loader the DR entry already uses.
    """
    import isaaclab_tasks.utils as utils
    import booster_train.tasks.manager_based.supermimic_aligned.learner as learner

    if not getattr(learner, '_wm_attn_patched', False):
        source = _patch(_LEARNER.read_text(), _LEARNER_NEEDLE, _LEARNER_SWAP, 'learner')
        exec(compile(source, str(_LEARNER), 'exec'), learner.__dict__)
        learner._wm_attn_patched = True

    original = utils.load_cfg_from_registry

    def patched(task_name, entry_key):
        cfg = original(task_name, entry_key)
        if entry_key == 'supermimic_cfg_entry_point':
            cfg.wm_compile_self = bool(compile_self)
            cfg.wm_fast_step = bool(fast_step)
        return cfg

    utils.load_cfg_from_registry = patched


def _dr_main():
    """Worker path: the trainer itself (DR ``main`` body, argv minus ``--_worker``)."""
    if '--_worker' not in sys.argv:
        return
    sys.argv.remove('--_worker')  # DR main expects it stripped
    _install(_flag('WM_COMPILE_SELF'), _flag('WM_FAST_STEP'))
    source = _patch(_SELF.read_text(), _DR_NEEDLE, _DR_SWAP, 'DR entry')
    scope = {'__name__': '__main__', '__file__': str(_SELF)}
    exec(compile(source, str(_SELF), 'exec'), scope)


def main():
    """Supervisor (unchanged DR code) -> worker (this file, ``--_worker``)."""
    source = _patch(_DR.read_text(), _DR_NEEDLE, _DR_SWAP, 'DR entry')
    scope = {'__name__': '__main__', '__file__': str(_SELF), 'main': _dr_main}
    exec(compile(source, str(_DR), 'exec'), scope)


if __name__ == '__main__':
    main()
