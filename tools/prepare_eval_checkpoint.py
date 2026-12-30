"""
Make train.py-saved checkpoint dirs (final_checkpoint / model_only_chkpt_*)
loadable by the evals via from_pretrained(..., trust_remote_code=True).

Why this is needed
------------------
save_model_only() saves with plain `model.save_pretrained()`, which does NOT
copy the grafted modeling file into the save dir: in transformers 4.51 only
the *config* class gets registered for custom-code copying (AutoConfig calls
`register_for_auto_class()`; the AutoModel trust_remote_code path never sets
`_auto_class` on the model class).  So the saved config.json's auto_map points
at `raven_modeling_minimal_cortex.RavenForCausalLM` but the .py file is
missing from the dir -> from_pretrained fails.

Additionally, save_pretrained serializes `tie_word_embeddings` into
config.json whenever it differs from the transformers default, and
RavenConfig.__init__ ALSO passes tie_word_embeddings explicitly to
super().__init__ while forwarding **kwargs -> duplicate-kwarg TypeError on
reload (same issue tests/smoke_end_to_end.py works around for its tiny base).

Fixes applied per checkpoint dir (idempotent, pure file ops, no GPU/network):
  1. copy raven_modeling_minimal_cortex.py (and raven_config_minimal.py if
     missing) from --base
  2. pop "tie_word_embeddings" from config.json
  3. ensure auto_map.AutoModelForCausalLM -> raven_modeling_minimal_cortex...
  4. print the run's cortex flags so you can sanity-check which arm is which

Usage (login node, from the repo root):
    # fix every run's final_checkpoint under the runs root
    python tools/prepare_eval_checkpoint.py --base ckpts/olmo8-cortex \
        --runs_root cortex-retro-ft

    # or specific checkpoint dirs
    python tools/prepare_eval_checkpoint.py --base ckpts/olmo8-cortex \
        --dirs cortex-retro-ft/rung1-k4/final_checkpoint ...
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import shutil

MODELING_FILE = "raven_modeling_minimal_cortex.py"
CONFIG_FILE = "raven_config_minimal.py"
# EVERY cortex flag that changes what the graft BUILDS has to be copied here, or
# the eval rebuilds a DIFFERENT buffer from the same weights and nothing says so.
#
# This list was missing the five P1.0 gate keys from 2026-09-16 until the audit
# later that day.  The consequence was specific and silent: under gate_route
# "ring" NO parameter has a gate_slots dimension, so an A3' checkpoint
# (W=16/K=64) would load its gate weights cleanly into a buffer rebuilt at the
# `gate_slots=0` default -- i.e. K = W = 16, a QUARTER of the read block it
# trained with -- and every eval number would be for a geometry that never
# existed.  The same hazard, one channel down, applies to the latent keys:
# latent_carry=False rebuilds an E-only buffer, the Z gate's weights become
# unexpected keys and are dropped, and the carry runs half-width.
#
# tests/test_eval_checkpoint_flags.py pins this against train.py's own persist
# list so the two cannot drift again.
CORTEX_FLAGS = ("use_memory", "memory_slots", "memory_slots_iter", "memory_heads",
                "prefix_memory", "accum_vecs", "accum_max",
                "summary_init_token", "prefix_pos", "prefix_eos_reset",
                # P1.0 gated geometry
                "gate_slots", "gate_route", "gate_norm", "gate_init",
                "gate_fill",
                # the Z channel
                "latent_carry", "latent_depth_rule", "latent_depth_lo",
                "latent_depth_hi", "latent_renorm",
                # P3.0's read site.  latent_read ADDS PARAMETERS, so an eval
                # that rebuilt the graft without it would drop the read
                # module's weights as unexpected keys and score an arm that
                # reads nothing while reporting the arm that does.
                "latent_s0_read", "latent_read", "latent_read_depth",
                "latent_read_heads", "latent_read_gate_init",
                "latent_read_scramble",
                # J1.  A no-read limb's config does not BUILD without
                # latent_write_only, and latent_encoding changes what Z is.
                "latent_encoding", "latent_tok_pool", "latent_read_znorm",
                "latent_read_znorm_target", "latent_write_only", "e_dropout",
                # J3.  latent_read_gate_lr_mult changes how the STORED gate
                # parameter is read (gate = mult x param): an eval rebuilt at
                # 1.0 would score a 0.01-mult gate at 100x its trained value.
                "latent_carry_read", "latent_read_gate_lr_mult",
                "latent_scratch_forget_bias",
                # J5.  e_carry_read was persisted by train.py but never copied
                # here, so any eval that did not re-pass it on the command line
                # rebuilt the Z-only limb WITH E's rows live and scored it as
                # the treatment.  J5's read-outs happened to pass it
                # explicitly; nothing made them.
                "e_carry_read",
                # J6.  latent_stride is the one that fails most quietly: it
                # decides which rows hold which chunk, so an eval rebuilt
                # without it reads the long-horizon limb's Z on the
                # short-horizon schedule and reports the mismatch as the arm's
                # result.  latent_read_scramble_p is training-only in effect
                # (the mix is gated on self.training) but persists so the
                # checkpoint records the condition it trained under, exactly
                # as e_dropout does.
                "latent_read_scramble_p", "latent_stride",
                # J7.  Fails in the same silent way latent_stride does, from
                # the other side: an eval that rebuilt WITHOUT it would give
                # the frozen arm a trainable projection, load the identity
                # weights into it, and score a model whose read is a rotation
                # the arm never trained.  The AC condition is the arm.
                "latent_embed_frozen",
                # Post-mortem `lownorm`: without it E is spliced at ~84, not
                # token scale -- the limb rebuilt as `both`.
                "e_read_norm_target",
                # Round 4's stored-E rescale: same class as the line above.
                "e_store_norm_target",
                # Post-mortem `carrydrop`: training-only, persisted as e_dropout is.
                "carry_dropout",
                # Phase 1 conditional limbs: carry_age_pos moves every position
                # (an eval without it reads the rows at 0); xbatch is training-only.
                "carry_age_pos", "carry_xbatch_frac", "carry_row_dropout",
                # segment-local writes: without them the eval's slots see the whole chunk
                "write_segments", "write_global", "write_margin",
                # L2 distill: training-only, persisted as carry_dropout is.
                "distill_lambda", "distill_prev_tokens", "distill_teacher_carry",
                "distill_frozen_teacher", "distill_ramp_steps",
                # v2: v2_pairing sets the score heads' shapes (an eval at the
                # default cannot load an `independent` limb); the Z cap is the
                # stored state; warm_* record the training condition.
                "v2_pairing", "v2_age_prior", "z_store_norm_target", "warm_p",
                "warm_max_chunks", "warm_story_rows", "answer_weight",
                "v2_keep_novel", "v2_keep_policy", "v2_keep_novel_mode",
                "v2_keep_novel_alpha", "v2_keep_novel_min_new",
                "h_T_proj", "lora_rank", "lora_alpha",
                "mean_recurrence", "mean_backprop_depth")


def fix_checkpoint(ckpt_dir: str, base_dir: str) -> None:
    cfg_path = os.path.join(ckpt_dir, "config.json")
    if not os.path.isfile(cfg_path):
        print(f"[skip] {ckpt_dir}: no config.json")
        return

    actions = []

    # 1. grafted modeling file (+ config file, usually already copied by the
    #    config-side custom_object_save).
    # Copy when missing AND refresh when different.  "Only if missing" left stale
    # copies in place forever: cortex_graft.py is imported live from the repo
    # root, but this modeling file is a snapshot, so an old dir runs an old
    # forward() against a new graft.  On 2026-08-04 that combination turned out
    # to have been running ckpts/olmo-retrofit-cortex with a pre-prefix-rewrite
    # forward — every config flag correct, no cross-segment memory, healthy loss
    # curve.  A refresh is cheap; a silent mechanism mismatch is not.
    for fname in (MODELING_FILE, CONFIG_FILE):
        src = os.path.join(base_dir, fname)
        dst = os.path.join(ckpt_dir, fname)
        if not os.path.isfile(src):
            raise FileNotFoundError(f"{src} — is --base a graft-prepared dir?")
        if not os.path.isfile(dst):
            shutil.copy(src, dst)
            actions.append(f"copied {fname}")
        elif open(dst, encoding="utf-8").read() != open(src, encoding="utf-8").read():
            shutil.copy(src, dst)
            actions.append(f"REFRESHED stale {fname}")

    # 2 + 3. config.json surgery.
    with open(cfg_path, encoding="utf-8") as f:
        cfg = json.load(f)
    if cfg.pop("tie_word_embeddings", None) is not None:
        actions.append("popped tie_word_embeddings")
    auto_map = cfg.setdefault("auto_map", {})
    want = f"{MODELING_FILE[:-3]}.RavenForCausalLM"
    if auto_map.get("AutoModelForCausalLM") != want:
        auto_map["AutoModelForCausalLM"] = want
        actions.append("fixed auto_map")
    if actions:
        with open(cfg_path, "w", encoding="utf-8") as f:
            json.dump(cfg, f, indent=2)

    # 4. per-run flag summary.
    flags = {k: cfg[k] for k in CORTEX_FLAGS if k in cfg}
    print(f"[ok]  {ckpt_dir}")
    print(f"      {'; '.join(actions) if actions else 'already prepared'}")
    print(f"      flags: {flags}")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", required=True,
                    help="graft-prepared base dir (e.g. ckpts/olmo8-cortex)")
    ap.add_argument("--runs_root", default=None,
                    help="fix <runs_root>/*/final_checkpoint")
    ap.add_argument("--dirs", nargs="+", default=None,
                    help="explicit checkpoint dirs to fix")
    args = ap.parse_args()

    dirs = list(args.dirs or [])
    if args.runs_root:
        dirs += sorted(glob.glob(os.path.join(args.runs_root, "*", "final_checkpoint")))
    if not dirs:
        ap.error("nothing to do — pass --runs_root and/or --dirs")

    for d in dirs:
        fix_checkpoint(d, args.base)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
