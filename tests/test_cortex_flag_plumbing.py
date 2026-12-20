"""Cortex flags must survive the command line AND reach the model config.

Moved from tests/test_j5_arm.py (2026-12-13) when the J5 arm was deleted, and
pointed at the live launcher, pace/pm_limbs.sbatch.  The bug class: a
`--cortex.<flag>` that train.py does not declare arrives as a raw string
(bool("false") is True), and one missing from train.py's setattr allowlist never
reaches the model config.  Both fail silently behind a healthy loss curve.
"""
from __future__ import annotations

import os
import re
import sys

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)

LAUNCHER = "pace/pm_limbs.sbatch"


def _read(path):
    with open(os.path.join(REPO, path), encoding="utf-8") as fh:
        return fh.read()


class TestTheFlagSurvivesTheCommandLine:
    """The bug the smoke gate caught on job 13618150_0.

    `e_carry_read` was implemented in cortex_graft.py and unit-tested with a real
    Python `False`, but never DECLARED in train.py's cortex default dict -- so
    jsonargparse had no type for it, `--cortex.e_carry_read false` arrived as the
    string "false", `bool("false")` is True, and J5's treatment limb trained with
    E fully on.  Nothing in the loss curve showed it.  These tests are the two
    halves of the fix, and they are here rather than in test_j4_embeds.py because
    J5 is the arm that pays for it.
    """

    def test_train_py_declares_it_so_jsonargparse_can_type_it(self):
        tp = _read("train.py")
        blk = tp[tp.index("cortex: dict[str, Any] = field("):]
        blk = blk[:blk.index("\n    )")]
        body = "\n".join(l.split("#")[0] for l in blk.splitlines())
        assert re.search(r"\be_carry_read\s*=\s*True\b", body), (
            "e_carry_read must be declared in train.py's cortex default dict: "
            "that declaration IS the type information jsonargparse uses to turn "
            "--cortex.e_carry_read false into a real False.")

    def test_every_cortex_flag_the_launcher_passes_is_declared(self):
        # The systematic version: any undeclared flag has the same hole, and a
        # future launcher adding one should fail here rather than on a GPU.
        tp = _read("train.py")
        blk = tp[tp.index("cortex: dict[str, Any] = field("):]
        blk = blk[:blk.index("\n    )")]
        body = "\n".join(l.split("#")[0] for l in blk.splitlines())
        declared = set(re.findall(r"\b([a-z0-9_]+)\s*=", body))
        sb = _read(LAUNCHER)
        cmd = "\n".join(l for l in sb.splitlines() if not l.lstrip().startswith("#"))
        passed = set(re.findall(r"--cortex\.([a-z0-9_]+)", cmd))
        assert not (passed - declared), (
            f"undeclared cortex flags: {sorted(passed - declared)} -- each one "
            f"reaches the graft as a raw string")

    def test_the_graft_refuses_a_string_instead_of_coercing_it(self):
        import cortex_graft
        assert "isinstance(_ecr, str)" in _read("cortex_graft.py")
        # and the message has to name the trap, not just the type
        src = _read("cortex_graft.py")
        i = src.index("isinstance(_ecr, str)")
        assert "bool('false') is True" in src[i:i + 900]


class TestTheFlagReachesTheModelConfig:
    """The bug that survived the first fix (jobs 13618150_0 AND 13618573_0).

    train.py has TWO independent gates a cortex flag must pass, and
    e_carry_read failed the second one for both smoke runs:

      1. the `cortex` default dict -- what jsonargparse types the CLI value from
      2. the ALLOWLIST at train.py's `for _k in (...): setattr(config, _k, ...)`
         -- the only thing that copies a cortex flag onto the model config

    Passing (1) and failing (2) is silent: `getattr(config, "e_carry_read", True)`
    falls through to its default, so the Z-only limb spliced full-norm E rows
    with a perfectly healthy loss curve.  Only the smoke gate's
    z_e_spliced_norm caught it.
    """

    #: Flags the launcher passes that legitimately do NOT persist onto the
    #: config: training-time behaviour, or re-supplied at eval.  Named
    #: individually so adding a flag here is a decision, not an oversight.
    NEED_NOT_PERSIST = {
        "carry_grad_chunks",   # TBPTT window: training only
        "window_backward",     # backward scheduling: training only
        "freeze_loop",         # which params get gradient: training only
        "memory_lr",           # an optimizer group: training only
        "v2_keep_lr",          # the keep net's optimizer group: training only
        "v2_keep_only",        # which params get gradient: training only
        "diag_interval",       # how often health rows are written
        "cross_chunks",        # the eval sets its own --n_chunks
        "eos_from_tokens",     # re-supplied by the read-out's --set flags
    }

    @staticmethod
    def _allowlist():
        tp = _read("train.py")
        i = tp.index('    if cfg.cortex["use_memory"]:')
        j = tp.index("setattr(config, _k, cfg.cortex[_k])", i)
        blk = "\n".join(l.split("#")[0] for l in tp[i:j].splitlines())
        return set(re.findall(r'"([a-z0-9_]+)"', blk))

    @staticmethod
    def _passed():
        sb = _read(LAUNCHER)
        cmd = "\n".join(l for l in sb.splitlines()
                        if not l.lstrip().startswith("#"))
        return set(re.findall(r"--cortex\.([a-z0-9_]+)", cmd))

    def test_e_carry_read_is_persisted(self):
        assert "e_carry_read" in self._allowlist(), (
            "e_carry_read must be in train.py's setattr allowlist or it never "
            "reaches the model config and the Z-only limb trains with E ON")

    def test_the_flags_the_limbs_differ_in_are_all_persisted(self):
        # These two ARE the limb set.  A flag missing here does not degrade the
        # arm, it merges two limbs into one model under two names.
        allow = self._allowlist()
        for flag in ("e_carry_read", "latent_carry_read"):
            assert flag in allow, f"{flag} does not reach the model config"

    def test_every_passed_flag_either_persists_or_is_named_exempt(self):
        gap = self._passed() - self._allowlist() - self.NEED_NOT_PERSIST
        assert not gap, (
            f"cortex flags the launcher passes that neither persist nor are "
            f"listed as exempt: {sorted(gap)}.  Either add them to train.py's "
            f"allowlist or add them to NEED_NOT_PERSIST with a reason.")

    def test_the_exemptions_are_really_exempt(self):
        # Guard the guard: if a flag is added to the allowlist later, it should
        # drop out of the exemption set rather than sit in both.
        both = self.NEED_NOT_PERSIST & self._allowlist()
        assert not both, f"listed exempt but also persisted: {sorted(both)}"
