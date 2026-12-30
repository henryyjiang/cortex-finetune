"""
cortex_graft — wires cortex_memory into the raven (RavenForCausalLM) model.

Design goals
------------
* Flag-gated, default OFF.  With use_memory=False (the default) the host model
  is byte-for-byte unchanged: RavenForCausalLM.__init__ creates `self.cortex =
  None` and every hook is a guarded no-op.
* No dependency on a modified RavenConfig.  All settings are read from the
  config via getattr with safe defaults, so an unmodified checkpoint config.json
  works.  Enable memory either by editing config.json or by passing flags to
  from_pretrained(..., use_memory=True, memory_slots=4, ...).
* All per-call runtime (the carried buffer, EOS masks, the per-position M_iter
  buffer) lives on the CortexMemory instance and is reset at the start of every
  forward, so core_block_forward / iterate_forward keep their original
  signatures (important: they are also used by generation).

Config flags (getattr defaults)
-------------------------------
  use_memory          : bool = False   master switch
  memory_slots        : int  = 0       K for M_cross (LM2 buffer); 0 disables
  memory_slots_iter   : int  = 0       K for M_iter (per-position); 0 disables
  memory_heads        : int  = 4       attention heads in both buffers
  ccot_direct         : bool = False   K=0 Coconut carry (only when memory_slots==0)
  accum_ccot          : bool = False   AutoCompressor-style accumulating carry
                                       (only when memory_slots==0, replaces
                                       ccot_direct's single overwritten vector)
  accum_vecs          : int  = 4       summary vectors extracted per chunk
  accum_max           : int  = 64      FIFO cap on accumulated vectors (eval).
                                       ACCUM ONLY -- the gated buffer's capacity
                                       is gate_slots.
  gate_slots          : int  = 0       K for prefix_memory=gated: carried columns
                                       held, i.e. the fixed read cost per chunk.
                                       0 means "same as accum_vecs", the
                                       pre-P1.0 shape.  DECOUPLED from accum_vecs
                                       (the write width) since 2026-09-16.
                                       Under gate_route=ring no parameter has a
                                       gate_slots dimension, so unlike
                                       accum_vecs it can be changed after
                                       training and swept at eval.
  gate_route          : str  = "ring"  how accum_vecs writes reach gate_slots
                                       rows.  "ring" = sparse FIFO-indexed write
                                       (default), "mix" = dense learned [K,W]
                                       routing.  See the PrefixGatedBuffer
                                       docstring for why sparse is the default.
  gate_norm           : str  = "tanh"  what the memory half of the gate sees:
                                       "tanh" (LM2 as published), "rms", "none".
  gate_init           : str  = "zero"  "zero" makes step 0 the constant EMA
                                       0.731*state + 0.5*candidate; "default"
                                       restores PyTorch's kaiming gate weights.
  gate_fill           : str  = "grow"  rows a ring has not reached on its first
                                       lap: "grow" emits only written rows (the
                                       buffer IS PrefixAccumBuffer for one lap),
                                       "init" pads from a learned slot_init.
  latent_carry        : bool = False   THE Z CHANNEL.  Carry the recurrence's
                                       TRAJECTORY alongside the token-space
                                       summary, and read it by substituting into
                                       `s0` at the carried columns.  Widens the
                                       carried tensor's last dim to 2D (E at
                                       [...,:D], Z at [...,D:]).  Default off,
                                       and off is byte-identical to B2.
  latent_depth_rule   : str  = "absolute"
                                       how slot j picks the loop depth k_j it
                                       writes.  "absolute" tiles the measured
                                       band and clamps to T-1; "relative" takes
                                       round(f_j * (T-1)).  P0.7
                                       (evals/diag_depth_band.py) DECIDES THIS —
                                       it is a flag precisely so the answer is a
                                       config change and not a code change.
  latent_depth_lo/hi  : int  = 2 / 9   the band, in absolute loop steps.  P0.1,
                                       fp32: d_1 is 23.8x ||s0|| (a different
                                       regime, excluded) and past t~12 the
                                       deltas are 0.1x with cos(d_t,d_t-1)
                                       reaching -0.95, a near-pure two-cycle
                                       oscillation.
                                       THE lo=2 FLOOR IS DELTA-ONLY.  d_1's
                                       23.8x comes from s_0 being noise, so it
                                       is a property of DIFFERENCING, not of
                                       depth 1.  Under 'staggered_state' the
                                       tape holds s_k and ||s_t|| spans just
                                       1.16x over the band, so lo=1 is
                                       admissible; train.py asserts lo >= 2 for
                                       'delta' alone (relaxed 2026-09-30) and
                                       cortex-final runs 1..9.  The DEFAULT
                                       here stays 2 so every arm on record
                                       reproduces from a config that omits the
                                       field; the band is set explicitly by the
                                       launcher.
  latent_renorm       : str  = "none"  "none" substitutes the delta as measured
                                       — P0.1 puts it at 0.90x the noise it
                                       replaces AT T=8, so it is in distribution
                                       as drawn and needs no parameter.  "s0"
                                       rescales each row to the replaced noise's
                                       own RMS, which is what a write depth in
                                       the saturated tail (0.06x at t=32) would
                                       need.
  prefix_pos          : str  = "tail"  ONLY value; asserted, not branched on.
                                       Where the trailing summary slots sit in
                                       POSITION space: "tail" = continue the
                                       chunk's numbering (S+1..S+n_vec), "zero"
                                       = the pre-2026-08-04 layout, everything
                                       non-token at position 0.  See prefix_pack.
  prefix_eos_reset    : bool = False   ONLY value; asserted, not branched on.
                                       Would zero the WHOLE incoming carry on any chunk
                                       containing an EOS.  Was unconditional
                                       before 2026-08-04; see _carried_state.
  gated_accum         : bool = False   gated-accumulation LM2 variant: the K-slot
                                       M_cross becomes a GatedAccumBuffer —
                                       AccumCCoT's extraction write, LM2 gated
                                       merge (requires memory_slots > 0; target
                                       k=16/32).  h_T_proj is skipped for it.
  h_T_proj            : bool = True     R4 mitigation projection before M_cross write
  lora_rank           : int  = 0       LoRA-on-loop rank (0 disables; see LoopLoRA)
  lora_alpha          : float = 32     LoRA scaling numerator (scale = alpha/rank)

Hook points in RavenForCausalLM (see the grafted model files):
  forward()           : cortex.begin(...) before iterate_forward;
                        new_m_cross = cortex.cross_write(h_T) after it;
                        m_cross surfaced in the output.
  core_block_forward(): x = cortex.read_into(x) after the adapter, before the
                        core layers; cortex.iter_write(x, current_step) after
                        the core layers.
  iterate_forward()   : x = cortex.latent_init(x) immediately after
                        initialize_state — the Z READ.  It has to live there
                        and nowhere else: initialize_state runs AFTER
                        prefix_pack, so the carried columns already exist in the
                        packed sequence and are filled with fresh noise that
                        nothing reads.  Substituting into them costs no
                        sequence length and no parameters.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn

from cortex_memory.buffers import (AccumCCoT, DirectCCoT, GatedAccumBuffer,
                                   LSTMBuffer, PrefixAccumBuffer, PrefixGatedBuffer,
                                   PrefixGatedBufferV2)
from cortex_memory.eos import compute_eos_masks, apply_write_reset, apply_valid_write
from cortex_memory.latent_read import (LatentRead, LatentRefresh,
                                       apply_designed_init as apply_latent_read_init)
from cortex_memory.scratchpad import LatentScratchpad
from cortex_memory.write_local import slot_segments, write_mask
from cortex_memory.latent_embed import LatentEmbedRead


def _row_norm(t: torch.Tensor) -> float:
    """Mean per-token L2 ROW norm, fp32.

    ROW norm, not per-element rms.  The two differ by sqrt(D) = 45.25 at
    D=2048 and mixing them is RED 11, which injected 45x the norm its own
    labels claimed and flipped a verdict.  Every scale this file records is a
    row norm and every consumer must read it as one.
    """
    return float(t.detach().float().flatten(0, -2).norm(dim=-1).mean())


def rescale_rows(z: torch.Tensor, target: float) -> torch.Tensor:
    """Rescale every row of z to ROW norm `target` (same unit as _row_norm).

    Unwritten ring rows are EXACTLY zero and must stay exactly zero -- they
    are masked as keys by `written_row_mask`, which tests for exact zero -- so
    the divisor is clamped rather than the row filled: 0 / eps is 0.
    Differentiable; the norm is computed in fp32 and cast back.
    """
    n = z.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
    return (z.float() * (float(target) / n)).to(z.dtype)


def memory_enabled(config) -> bool:
    """Master switch — read once in RavenForCausalLM.__init__."""
    return bool(getattr(config, "use_memory", False))


def resolve_summary_init_token(config) -> int:
    """Which token's embedding seeds the prefix summary slots.

    AutoCompressor uses EOS (auto_compressor.py:49) — a real, in-distribution
    vector the pretrained model already knows how to process.  RavenConfig
    leaves eos_token_id commented out (raven_config_minimal.py:96), so on a
    converted checkpoint it is whatever the source config carried, and on a
    hand-built config it is None.  Resolve explicitly and fail loudly rather
    than silently seeding from token 0 or from noise: a badly seeded summary
    slot degrades the carry without producing any visible symptom in the loss
    curve, which is the failure mode this project keeps paying for.

    Order: cortex.summary_init_token (>= 0) wins, else config.eos_token_id
    (first entry if it is a list, as some configs carry several).
    """
    explicit = int(getattr(config, "summary_init_token", -1) or -1)
    if explicit >= 0:
        tok = explicit
    else:
        eos = getattr(config, "eos_token_id", None)
        if isinstance(eos, (list, tuple)):
            eos = eos[0] if eos else None
        if eos is None:
            raise ValueError(
                "prefix memory needs a token to seed its summary embeddings, but "
                "the config has no eos_token_id.  Pass "
                "--cortex.summary_init_token <id> (AutoCompressor uses EOS)."
            )
        tok = int(eos)
    vocab = int(getattr(config, "vocab_size", 0) or 0)
    if vocab and not (0 <= tok < vocab):
        raise ValueError(
            f"summary init token {tok} is outside the vocabulary (size {vocab})"
        )
    return tok


# ── LoRA-on-loop (experiment-ladder rung 1b) ────────────────────────────────
#
# Low-rank adapters on every nn.Linear inside the recurrent loop (adapter +
# core_block) so the loop can ADAPT to the memory's presence without unfreezing
# the pretrained weights: out = Wx + (alpha/r) * B(Ax), base W frozen, B
# zero-init -> exact no-op at step 0 (step-0 == base model, like the memory
# read).  Config-driven from __init__ so save_pretrained / from_pretrained /
# resume all rebuild the hooks and load A/B automatically.

def _loop_linears(model):
    """Yield (name, module) for every nn.Linear under the loop (adapter +
    core_block).  Falls back to direct attributes for test doubles that lack
    the transformer ModuleDict."""
    tr = getattr(model, "transformer", model)
    for root_name in ("adapter", "core_block"):
        root = getattr(tr, root_name, None)
        if root is None:
            continue
        if isinstance(root, nn.Linear):
            yield root_name, root
        else:
            for n, m in root.named_modules():
                if isinstance(m, nn.Linear):
                    yield f"{root_name}.{n}", m


class LoopLoRA(nn.Module):
    """Holds the A/B parameters and installs additive forward hooks on the
    loop linears.  Param keys replace 'adapter'->'adpt' and 'core_block'->'loop'
    so train.py's set_loop_trainable() (which freezes by those substrings)
    leaves the LoRA parameters trainable; the keys still contain 'cortex' via
    the module name, routing them to the Adam side / memory-LR group."""

    def __init__(self, model, config) -> None:
        super().__init__()
        r     = int(getattr(config, "lora_rank", 0))
        alpha = float(getattr(config, "lora_alpha", 32))
        assert r > 0
        self.rank  = r
        self.scale = alpha / r
        self.A = nn.ParameterDict()
        self.B = nn.ParameterDict()
        self._handles = []
        for name, lin in _loop_linears(model):
            key = (name.replace("core_block", "loop").replace("adapter", "adpt")
                       .replace(".", "_"))
            A = nn.Parameter(torch.empty(r, lin.in_features))
            nn.init.kaiming_uniform_(A, a=math.sqrt(5))   # standard LoRA init
            B = nn.Parameter(torch.zeros(lin.out_features, r))
            self.A[key] = A
            self.B[key] = B
            self._handles.append(lin.register_forward_hook(self._make_hook(key)))

    def _make_hook(self, key: str):
        def hook(_mod, inputs, output):
            x = inputs[0]
            return output + (x @ self.A[key].t() @ self.B[key].t()) * self.scale
        return hook

    def remove(self) -> None:
        for h in self._handles:
            h.remove()
        self._handles = []


def build_loop_lora(model, config) -> Optional[LoopLoRA]:
    """Called from the grafted RavenForCausalLM.__init__ (after the transformer
    is built).  Returns None unless use_memory and lora_rank > 0."""
    if not memory_enabled(config) or int(getattr(config, "lora_rank", 0)) <= 0:
        return None
    return LoopLoRA(model, config)


class CortexMemory(nn.Module):
    """Holds the memory modules + per-call runtime and exposes the four hooks
    (begin / read_into / iter_write / cross_write) used by the grafted model."""

    def __init__(self, config) -> None:
        super().__init__()
        D  = config.n_embd
        K  = int(getattr(config, "memory_slots", 0))
        Ki = int(getattr(config, "memory_slots_iter", 0))
        nh = int(getattr(config, "memory_heads", 4))
        self.memory_slots      = K
        self.memory_slots_iter = Ki

        # LEGACY cross-segment buffers (Track A, B1).  Superseded by the Prefix*
        # pair below, but NOT deleted: every Track-A and B1 checkpoint carries
        # accum_ccot / gated_accum / ccot_direct in its config.json, so refusing
        # to build them makes the entire published results table unloadable and
        # un-re-measurable.  That is exactly what happened between 2026-08-02 and
        # 2026-08-04, when this block raised instead: the write-capacity
        # diagnostic could not even open the checkpoint whose -0.01282 carry
        # delta it was written to explain.
        #
        # The original raise existed to prevent a SILENT no-memory run.  Building
        # the real buffer cannot cause that — the mechanism is genuinely present
        # — so the protection belongs where the risk actually is: train.py's
        # config validation refuses to START a new run on a retired mechanism,
        # while loading an old checkpoint for evaluation works.
        legacy_accum  = bool(getattr(config, "accum_ccot", False))
        legacy_gated  = bool(getattr(config, "gated_accum", False))
        legacy_direct = bool(getattr(config, "ccot_direct", False))
        n_vec_legacy  = int(getattr(config, "accum_vecs", 4))
        max_vec_legacy = int(getattr(config, "accum_max", 64))

        if legacy_gated and K > 0:
            self.m_cross = GatedAccumBuffer(D, K, nh)
        elif K > 0:
            self.m_cross = LSTMBuffer(D, K, nh)
        else:
            self.m_cross = None
        # AccumCCoT and DirectCCoT are the K == 0 mechanisms; accum wins if both
        # are somehow set, matching the pre-retirement selection order.
        self.accum = AccumCCoT(D, n_vec_legacy, nh, max_vec_legacy) \
            if (legacy_accum and K == 0) else None
        self.ccot_direct = DirectCCoT(D) \
            if (legacy_direct and K == 0 and self.accum is None) else None
        if legacy_accum or legacy_gated or legacy_direct:
            which = ("accum_ccot" if legacy_accum else
                     "gated_accum" if legacy_gated else "ccot_direct")
            print(f"[cortex] LEGACY buffer active: {which}. Superseded by "
                  f"--cortex.prefix_memory; supported for loading and evaluating "
                  f"Track-A / B1 checkpoints, not for new training runs.")
        # M_iter: per-position short-term buffer (independent of M_cross).
        self.m_iter = LSTMBuffer(D, Ki, nh) if Ki > 0 else None

        # ── AutoCompressor-faithful prefix memory ───────────────────────────
        # --cortex.prefix_memory accum|gated selects it and DISABLES every
        # path above: there is no read module and no extraction attention, so
        # read_into/cross_write are bypassed entirely.  The carry is spliced
        # into the token stream by the modeling file (prefix_pack) and read
        # back out of the post-ln_f states (prefix_unpack).
        pmode = str(getattr(config, "prefix_memory", "") or "").lower()
        n_vec = int(getattr(config, "accum_vecs", 32))
        # The Z channel.  Read here (not lazily) because it changes a PARAMETER
        # SET -- the gated buffer allocates a second gate for it -- and a flag
        # that changed the parameter set after the optimizer was built would
        # leave the new tensors untrained with no symptom.
        self.latent_carry = bool(getattr(config, "latent_carry", False))
        self.latent_depth_rule = str(
            getattr(config, "latent_depth_rule", "absolute") or "absolute")
        self.latent_depth_lo = int(getattr(config, "latent_depth_lo", 2))
        self.latent_depth_hi = int(getattr(config, "latent_depth_hi", 9))
        self.latent_renorm = str(getattr(config, "latent_renorm", "none") or "none")
        # P3.0 — THE READ SITE.  Two orthogonal flags, each doing one thing, so
        # that "where Z is read" is a single-variable change:
        #
        #   latent_s0_read   the s0 substitution (`latent_init`).  True is what
        #                    every arm on record ran.  MEASURED DEAD as a read
        #                    site (job 13297293 through RED 11's units fix):
        #                    deleting the carried columns outright costs
        #                    +4.1e-5 / -2.5e-5 nats, opposite signs across the
        #                    two arms, i.e. noise.  Kept as the default anyway
        #                    so nothing that exists changes behaviour; a P3.0
        #                    arm turns it OFF and reads in-loop instead.
        #   latent_read      the in-loop read at `read_into`: 'none' (today),
        #                    'refresh' (Option 0, one scalar, re-adds Z into
        #                    the carried columns every iteration) or 'xattn'
        #                    (Option 1, the LatentRead module).
        #
        # Orthogonal on purpose: Option 0's HYPOTHESIS is that s0's columns are
        # washed because the loop overwrites them at iteration 1, so it is a
        # refresh of what s0 put there and wants BOTH on.  Option 1 asks
        # whether an in-loop read can extract anything at all and wants the
        # dead site out of the way.  Either combination is expressible and the
        # banner prints which one ran.
        self.latent_s0_read = bool(getattr(config, "latent_s0_read", True))
        self.latent_read = str(getattr(config, "latent_read", "none") or "none")
        # J7.  AutoCompressor splices its summary vectors with NO map at all
        # (auto_compressor.py has no nn.Linear anywhere: new_softprompt is
        # last_hidden_state, concatenated straight into inputs_embeds), and E
        # follows it exactly -- post-ln_f rows, unprojected.  latent_embed
        # exists only because Z is sampled from a different place in the net,
        # and its stated job is "coordinates and scale".  But it is a free DxD
        # map trained on the LM loss, and D3 puts only 15-27% of Z's norm
        # OUTSIDE E's span, so the cheapest thing it can learn is to rotate Z
        # onto the directions the attention already reads well -- E's.  If it
        # does, a null cannot distinguish "these depths carry nothing" from
        # "the map laundered them into E", which is the interpretive trap this
        # project keeps paying for.  Frozen at its IDENTITY init the module is
        # an exact no-op, so this flag is the AC treatment with the parameter
        # set left identical -- the two conditions differ in requires_grad and
        # nothing else.  The RESCALE is NOT affected and must stay on: a scalar
        # per row preserves direction, and Z entering at ~10 against E's ~136
        # inside one concatenation IS the measured s0 failure.
        self.latent_embed_frozen = bool(
            getattr(config, "latent_embed_frozen", False))
        self.latent_read_depth = str(
            getattr(config, "latent_read_depth", "none") or "none")
        self.latent_read_heads = int(getattr(config, "latent_read_heads", 8))
        self.latent_read_gate_init = float(
            getattr(config, "latent_read_gate_init", 0.1))
        # P3.0 tier 1.5's control arm.  A CONFIG FLAG and not a runtime
        # attribute like `latent_read_null`, because this one runs for a whole
        # TRAINING cell rather than per chunk of an eval: it has to persist
        # into the checkpoint, print in the banner, and be impossible to
        # confuse with the treatment arm after the fact.
        self.latent_read_scramble = bool(
            getattr(config, "latent_read_scramble", False))
        #   latent_read_scramble_p   J6's `mix` limb: the SAME roll, applied to
        #                      a Bernoulli(p) subset of the micro-batch's rows
        #                      instead of all of them.  The distinction is the
        #                      whole arm.  At p=1.0 (`latent_read_scramble`)
        #                      the carried Z is noise on every row, so the
        #                      optimum is to IGNORE it -- J4's donor limb did
        #                      exactly that and landed at carry 0.4367 against
        #                      the real limb's 0.7481.  At 0 < p < 1 the rows
        #                      are mixed, so "lean on the columns as capacity"
        #                      is penalised on the rolled rows while "read the
        #                      contents" pays on the rest: content-reading
        #                      becomes the profitable strategy rather than a
        #                      free one.  TRAINING ONLY -- see _latent_z_rows.
        self.latent_read_scramble_p = float(
            getattr(config, "latent_read_scramble_p", 0.0) or 0.0)
        #   latent_stride      J6's `slow` limb: Z's ring pointer advances once
        #                      per `latent_stride` chunks, writing that
        #                      window's MEAN, so Z spans proportionally more
        #                      history than E at coarser resolution -- the
        #                      short-term / long-term split.  1 = J4's shared
        #                      pointer.  See PrefixGatedBuffer for why the
        #                      stride cannot engage during a `grow` fill.
        self.latent_stride = int(getattr(config, "latent_stride", 1) or 1)
        # Z ATTEMPT 2 (J1) -- findings doc, "Attempt 2", Step 2.  Each is a
        # single-variable switch whose default reproduces every arm on record.
        #
        #   latent_encoding    WHAT Z is.  'delta' = the staggered trajectory
        #                      deltas (attempt 1).  'endpoint' = s_T at the
        #                      summary columns.  'tokens' = s_T at the last
        #                      W * latent_tok_pool REAL token columns, mean-
        #                      pooled to W rows -- the text's working state.
        #                      Step 0 (D1/D2) picks it; a flag so the pick is a
        #                      config change, not a modeling-file change.
        #                      Both state encodings are taken from the LAST
        #                      iteration, which is always inside the gradient
        #                      window, where a delta at depth 2..9 is not.
        #   latent_read_znorm  'rms' rescales every carried Z row to a fixed
        #                      row norm (latent_read_znorm_target) before the
        #                      xattn read, so encodings differ in CONTENT and
        #                      not in injection scale: the endpoint is ~30x the
        #                      deltas' norm and v_proj is linear in it.
        #   latent_write_only  J1's NO-READ limb: Z is written every chunk (same
        #                      write cost, same carry width) and read nowhere.
        #                      Without the flag that combination raises below,
        #                      because as an accident it is the frozen-write arm.
        #   e_dropout          blank the SPLICED E rows of a random share of
        #                      sequences per forward, training only, so Z is
        #                      the only carry on those chunks and an E-off eval
        #                      cell is not out of distribution.  The stored
        #                      buffer is untouched; only the read is blanked.
        #   e_carry_read       THE Z-ONLY ARM (false).  The spliced E rows are
        #                      ZEROS on every sequence, every chunk, in TRAINING
        #                      AND IN EVAL -- so Z is not merely the only carry
        #                      on a sampled 5% of rows (what e_dropout 0.25
        #                      reaches) but the only carry that has ever
        #                      existed.  The exact mirror of
        #                      latent_carry_read=false for Z, and it is NOT
        #                      e_dropout=1.0: that bound stays at [0, 1) because
        #                      a dropout of 1 is a different arm written as a
        #                      rate, and nothing downstream could tell them
        #                      apart.  The buffer still MERGES E normally -- the
        #                      write path keeps training and the ring keeps its
        #                      geometry -- only the read is zeroed, which is
        #                      what makes this comparable to J4's limbs rather
        #                      than a different architecture.  Zeros, not
        #                      omission: see the Z block's own note below.
        #   e_read_norm_target rescale every SPLICED E row to this row norm
        #                      (0 = off: the unscaled splice every arm through
        #                      cortex-final ran).  OLMo-2's SandwichBlock reads
        #                      raw x, so E at ~84 enters V ~18x louder than a
        #                      token (~4.5); the post-mortem `lownorm` limb
        #                      sets it, with latent_read_znorm_target, to token
        #                      scale.  Read only: the merge sees the real carry.
        #   e_store_norm_target rescale every STORED E row to this row norm
        #                      after each merge (0 = off).  The STORE-side twin
        #                      of e_read_norm_target: 2026-10-31's E_CLAMP=82
        #                      drift pinned the read and the stored E still ran
        #                      83 -> 1013 over 202 chunks (crossover 27 -> 29),
        #                      so the runaway is in the write.  This pins what
        #                      the next merge's gates and the next splice see.
        #                      Inference-only by intent; Z is untouched (its read
        #                      is already rescaled by latent_read_znorm).
        #   carry_dropout      OMIT the whole read (no E, no Z columns) on a
        #                      random share of forwards, training only, so the
        #                      no-carry mode (chunk 1, every MC item) trains on
        #                      more than chunk 1's 1/8 of the loss.  Omitted,
        #                      not zeroed: a zero column still takes ~3-5% of
        #                      the softmax (the Z block's note in prefix_pack),
        #                      so zeros are not the condition MC runs in.  The
        #                      post-mortem `carrydrop` limb.  Read only: the
        #                      merge sees the real carry.
        #   carry_row_dropout  OMIT each carried ROW (its E and Z columns) from
        #                      the read w.p. p, training only (2026-12-06, the
        #                      `babi_rowdrop` limb).  The restore probe found R
        #                      ~linear in how many of a chunk's 16 rows are
        #                      present, so the 2-3 rows eviction leaves at d 5-8
        #                      are read at ~1/6 strength; this trains the read
        #                      on few rows.  Omitted like an evicted row, not
        #                      zeroed.  Read only: the merge sees the real carry.
        self.latent_encoding = str(
            getattr(config, "latent_encoding", "delta") or "delta")
        _pool = getattr(config, "latent_tok_pool", 4)
        # No `or 4`: that turned an explicit 0 into 4 and skipped the check.
        self.latent_tok_pool = int(4 if _pool is None else _pool)
        self.latent_read_znorm = str(
            getattr(config, "latent_read_znorm", "none") or "none")
        self.latent_read_znorm_target = float(
            getattr(config, "latent_read_znorm_target", 3.0) or 3.0)
        self.latent_write_only = bool(getattr(config, "latent_write_only", False))
        self.e_dropout = float(getattr(config, "e_dropout", 0.0) or 0.0)
        self.e_read_norm_target = float(
            getattr(config, "e_read_norm_target", 0.0) or 0.0)
        self.e_store_norm_target = float(
            getattr(config, "e_store_norm_target", 0.0) or 0.0)
        self.z_store_norm_target = float(
            getattr(config, "z_store_norm_target", 0.0) or 0.0)
        self.carry_dropout = float(getattr(config, "carry_dropout", 0.0) or 0.0)
        self.carry_row_dropout = float(
            getattr(config, "carry_row_dropout", 0.0) or 0.0)
        self._row_keep: Optional[torch.Tensor] = None   # rows this forward's read kept
        # write_segments (2026-12-11): segment-local write slots,
        # cortex_memory/write_local.py.  0 = every slot sees the whole chunk.
        self.write_segments = int(getattr(config, "write_segments", 0) or 0)
        self.write_global = int(getattr(config, "write_global", 4) or 0)
        self.write_margin = int(getattr(config, "write_margin", 16) or 0)
        self._write_segs: Optional[list] = None
        self._write_mask: Optional[torch.Tensor] = None
        self._write_mask_key, self._write_mask_cache = None, None
        self._write_local_n = 0
        self._rowdrop_rows = 0
        self._rows_carried = 0
        # probe_plan_20261129 Phase 1 conditional limbs, both READ-side:
        #   carry_age_pos      L1+age.  gated_v2 keeps each slot class oldest
        #                      first (row r = pW + j has age rank L - p), so a
        #                      carried row's age is its index: put it at RoPE
        #                      position (buckets - age) and shift the real tokens
        #                      up by `buckets` (= n_slots / n_vec), so an older
        #                      row sits at a larger offset -- the base's own
        #                      recency prior, which position 0 takes away.
        #                      Under v2_keep_novel (2026-12-15) E rows leave the
        #                      classes, so the age is the buffer's record of the
        #                      chunk each row came from (e_row_ages): age a sits
        #                      at buckets - a, tokens up by buckets - 1, so the
        #                      newest write and the Z block keep the offset they
        #                      trained at and only older E rows move away.
        #   carry_xbatch_frac  L1+contrast (Focused Transformer's crossbatch).
        #                      Training only: each carried row is swapped, with
        #                      this probability, for the same row of ANOTHER
        #                      micro-batch row (another document), so the read
        #                      must tell its own rows from a stranger's.  The
        #                      merge still sees the real carry.
        self.carry_age_pos = bool(getattr(config, "carry_age_pos", False))
        self.carry_xbatch_frac = float(
            getattr(config, "carry_xbatch_frac", 0.0) or 0.0)
        self._age_buckets = 0
        self._xbatch_rows = 0
        # No `or True`: that would turn an explicit False into True (the trap
        # latent_tok_pool's `or 4` already sprang once, a few lines up).
        _ecr = getattr(config, "e_carry_read", True)
        # AND NO bool() ON A str, WHICH IS THE TRAP THAT ACTUALLY SPRANG.
        # `bool("false")` is True, so when this flag was missing from train.py's
        # cortex default dict jsonargparse had no type for it and handed the
        # graft the STRING "false" -- and J5's Z-only limb trained with E fully
        # ON, with a healthy loss curve and no symptom anywhere except the smoke
        # gate's z_e_spliced_norm (job 13618150_0, 117 where 0 was required).
        # The flag is declared now, so this branch should be unreachable from the
        # CLI; it RAISES rather than coercing because a flag that silently
        # inverts a limb's entire condition must never be guessable, and the next
        # entry point (a hand-edited config.json, a new launcher) would otherwise
        # reopen the hole in exactly the same shape.
        if isinstance(_ecr, str):
            raise TypeError(
                f"cortex.e_carry_read arrived as the string {_ecr!r}, not a "
                f"bool.  bool('false') is True, so this would run the E-ON "
                f"condition under a Z-only limb's name.  Pass a real boolean: "
                f"declare it in train.py's cortex dict (jsonargparse types it "
                f"from the default) or route it through "
                f"evals/model_utils.parse_config_overrides, which coerces "
                f"'true'/'false' for exactly this reason.")
        self.e_carry_read = bool(True if _ecr is None else _ecr)
        # Z ATTEMPT 2 (J3) -- the in-loop scratchpad, cortex_memory/scratchpad.py.
        #
        #   latent_read='scratch'      a per-position gated latent state,
        #                              written at iter_write every iteration and
        #                              read at read_into on the next, beside the
        #                              carried Z rows in ONE softmax.
        #   latent_encoding='scratch'  what is CARRIED: the scratchpad at the
        #                              last W * latent_tok_pool real tokens,
        #                              pooled to W rows -- 'tokens' with the
        #                              scratchpad in place of s_T.  The two
        #                              flags go together; either alone raises.
        #   latent_carry_read          J3's NO-READ limb (False): the carried
        #                              rows are written every chunk and never
        #                              read, while the within-chunk scratchpad
        #                              read stays -- so the limbs differ in the
        #                              carry and nothing else.
        #   latent_read_gate_lr_mult   the read gate's LR multiplier (see
        #                              LatentRead.gate_lr_mult for why it is a
        #                              reparameterisation).  1.0 = every arm on
        #                              record.
        #   latent_scratch_forget_bias the scratchpad's per-ITERATION forget
        #                              bias at init (fg = 0.731 at 1.0, LM2's).
        # Z ATTEMPT 2 (J4), cortex_memory/latent_embed.py.  latent_read
        #   'embeds'  THE CARRIED Z GETS ITS OWN K COLUMNS IN `input_embeds`,
        #             beside E's, rescaled to E's row norm
        #             (latent_read_znorm/_target) and mapped by one
        #             identity-initialised D x D projection.  No new reader:
        #             the base model's own pretrained attention does the
        #             reading, on every one of the T loop iterations, through
        #             `adapter(cat([x, input_embeds]))` -- the same path E's
        #             columns are read by.  latent_carry_read=false is J4's
        #             NO-READ limb and splices ZEROS at those columns, so every
        #             limb keeps one sequence length (see prefix_pack).
        self.latent_carry_read = bool(getattr(config, "latent_carry_read", True))
        _glm = getattr(config, "latent_read_gate_lr_mult", 1.0)
        self.latent_read_gate_lr_mult = float(1.0 if _glm is None else _glm)
        _sfb = getattr(config, "latent_scratch_forget_bias", 1.0)
        self.latent_scratch_forget_bias = float(1.0 if _sfb is None else _sfb)
        if self.latent_encoding not in ("delta", "endpoint", "tokens", "scratch",
                                       "staggered_state"):
            raise ValueError(
                f"cortex.latent_encoding must be 'delta', 'endpoint', "
                f"'staggered_state', 'tokens' "
                f"or 'scratch'; got {self.latent_encoding!r}.")
        if self.latent_encoding == "scratch" and self.latent_read != "scratch":
            raise ValueError(
                "cortex.latent_encoding='scratch' carries the J3 scratchpad, "
                "which only exists under --cortex.latent_read scratch.")
        if self.latent_read == "scratch":
            if self.latent_encoding != "scratch":
                raise ValueError(
                    "cortex.latent_read='scratch' (J3) carries the scratchpad: "
                    "pass --cortex.latent_encoding scratch.  A scratch read "
                    f"beside a {self.latent_encoding!r} carry is two designs at "
                    "once, and neither J1 nor J3.")
            if self.latent_s0_read:
                raise ValueError(
                    "cortex.latent_read='scratch' reads in-loop only; pass "
                    "--cortex.latent_s0_read false.  The s0 site is measured "
                    "dead, and substituting scratchpad rows into s0 would add "
                    "a second read site to the arm.")
            if self.latent_write_only:
                raise ValueError(
                    "cortex.latent_write_only is J1's no-read limb.  J3's is "
                    "--cortex.latent_carry_read false: the carried rows go "
                    "unread while the within-chunk scratchpad read stays, so "
                    "the limbs differ in the carry alone.")
        if not self.latent_carry_read:
            if self.latent_read not in ("scratch", "embeds"):
                raise ValueError(
                    "cortex.latent_carry_read=false is the no-read limb of J3 "
                    "(scratch) and J4 (embeds) and needs one of those reads.  "
                    "On an xattn arm the carry IS the whole read; that limb is "
                    "--cortex.latent_write_only.")
            if self.latent_read_scramble:
                raise ValueError(
                    "cortex.latent_read_scramble with latent_carry_read=false "
                    "rolls carried rows that nothing reads: a control arm that "
                    "is a duplicate of the no-read limb.")
        if not (self.latent_read_gate_lr_mult > 0
                and math.isfinite(self.latent_read_gate_lr_mult)):
            raise ValueError(
                f"cortex.latent_read_gate_lr_mult must be finite and > 0; got "
                f"{self.latent_read_gate_lr_mult!r}")
        if self.latent_read_gate_lr_mult != 1.0 \
                and self.latent_read not in ("xattn", "scratch"):
            # 'embeds' has NO gate on purpose (its read-strength number is
            # z_embed_ratio, not a scalar), so the multiplier has nothing to
            # reparameterise there either.
            raise ValueError(
                "cortex.latent_read_gate_lr_mult reparameterises LatentRead's "
                "gate; it needs latent_read='xattn' or 'scratch'.  The refresh "
                "has a different parameter and no read has none.")
        if not math.isfinite(self.latent_scratch_forget_bias):
            raise ValueError("cortex.latent_scratch_forget_bias must be finite")
        if self.latent_scratch_forget_bias != 1.0 and self.latent_read != "scratch":
            raise ValueError(
                "cortex.latent_scratch_forget_bias sets the J3 scratchpad's "
                "gate; without latent_read='scratch' there is no scratchpad.")
        if self.latent_encoding != "delta" and not self.latent_carry:
            raise ValueError(
                "cortex.latent_encoding selects what the Z channel writes; "
                "without --cortex.latent_carry true there is no Z channel.")
        if self.latent_tok_pool < 1:
            raise ValueError(f"cortex.latent_tok_pool must be >= 1; got "
                             f"{self.latent_tok_pool}")
        # THE VALUE CHECK COMES FIRST, before anything that reasons about
        # what latent_read IS.  A typo ('embed' for 'embeds') otherwise trips
        # the znorm combination check instead and is reported as a scale
        # problem, which is the wrong thing to go looking for.
        if self.latent_read not in ("none", "refresh", "xattn", "scratch",
                                   "embeds"):
            raise ValueError(
                f"cortex.latent_read must be 'none', 'refresh', 'xattn', "
                f"'scratch' or 'embeds'; got {self.latent_read!r}.  See "
                f"p30_readinto_prereg.md S2, cortex_memory/scratchpad.py and "
                f"cortex_memory/latent_embed.py.")
        if self.latent_read == "embeds":
            # J4.  Each clause below is a design that would silently become a
            # DIFFERENT design, so each raises instead of being tolerated.
            if self.latent_encoding not in ("endpoint", "delta",
                                            "staggered_state"):
                raise ValueError(
                    f"cortex.latent_read='embeds' (J4) is the read for the "
                    f"write D3 vindicated: pass --cortex.latent_encoding "
                    f"endpoint, not {self.latent_encoding!r}.  D3 measured the "
                    "last-tokens writes ('tokens', 'scratch') holding ~1% of "
                    "E's register margin -- reading them through a better "
                    "reader would re-run attempt 2's NO with a new read and "
                    "the same empty channel.  'delta' IS now allowed here "
                    "(J6's option-2 limb); 'tokens' and 'scratch' stay shut.")
            # 'delta' admitted 2026-09-27, J6's `delta` limb.  WHY, given that
            # D3 ranked `endpoint` first: D3 ranked the candidates by how well
            # each DECODES THE REGISTER FILE, and that criterion selects for
            # overlap with E -- decoding the registers well is exactly what E
            # already does at +0.72.  `endpoint` won it by being s_T at the
            # SUMMARY columns, i.e. the pre-coda twin of E, and the redundancy
            # numbers say so: Z_end adds ~1% over E (increment_share -0.003 to
            # +0.019 across six checkpoints) with only 15-27% of its norm
            # outside E's span.  `delta` is the one candidate that samples the
            # loop's INTERMEDIATE computation -- staggered trajectory deltas
            # across depths, which the coda's output cannot contain by
            # construction.  Attempt 1 tried it and failed on SCALE, not on
            # content: deltas are ~0.35 in norm against E's ~136, and the s0
            # site turned on only when Z drowned E.  The rms rescale below is
            # what that arm never had, so this is the first fair test of the
            # write.  Depth staggering is live here and inert under
            # 'endpoint': latent_write() short-circuits to the single-slice
            # _latent_state_write() for every encoding but 'delta', so
            # latent_depth_{rule,lo,hi} are carried in the config and do
            # NOTHING on J4/J5's arms.
            if self.latent_s0_read:
                raise ValueError(
                    "cortex.latent_read='embeds' needs --cortex.latent_s0_read "
                    "false.  The s0 site is measured dead, and with both on the "
                    "SAME carried Z enters twice -- substituted into E's "
                    "carried columns and spliced as its own -- so a positive "
                    "result could not be attributed to either site.")
            if self.latent_read_znorm != "rms":
                raise ValueError(
                    "cortex.latent_read='embeds' needs --cortex.latent_read_"
                    "znorm rms with a target at E's measured row norm.  Z_end "
                    "rows are ~10 and E's carried rows are ~171; spliced as "
                    "carried, Z would enter 17x below the field it competes "
                    "with, which IS the s0 site's measured failure "
                    "(flat to 45x ||s0||, turning on only at 175.8 vs "
                    "||E||=171 -- i.e. when it drowns E rather than being "
                    "read).  Pass the scale explicitly.")
            # latent_read_scramble is DELIBERATELY not restricted here: it is
            # J4's donor limb and it already works, because the roll lives in
            # `_latent_z_rows` (upstream of every read site) and the embeds
            # splice fetches through that function like the others.  The roll
            # needs micro-batch >= 2 or it returns the same row -- enforced by
            # _latent_z_rows and again by pace/j4_joint.sbatch.
        if self.latent_read_znorm not in ("none", "rms"):
            raise ValueError(
                f"cortex.latent_read_znorm must be 'none' or 'rms'; got "
                f"{self.latent_read_znorm!r}.")
        if self.latent_read_znorm == "rms" \
                and self.latent_read not in ("xattn", "scratch", "embeds"):
            raise ValueError(
                "cortex.latent_read_znorm='rms' needs latent_read='xattn' (or "
                "'scratch', which reads through the same module).  With "
                "no read it normalises nothing; with the refresh it would re-add "
                "a row of norm latent_read_znorm_target straight into x, which "
                "is a different arm, not a normalisation.")
        if self.latent_read_znorm_target <= 0:
            raise ValueError("cortex.latent_read_znorm_target must be > 0")
        if self.latent_write_only and (self.latent_read != "none"
                                       or self.latent_s0_read
                                       or not self.latent_carry):
            raise ValueError(
                "cortex.latent_write_only is J1's NO-READ limb: it needs "
                "latent_carry=true, latent_read='none' and latent_s0_read=false. "
                "With any read on, the flag contradicts the arm it labels.  "
                "J3's and J4's no-read limb is a DIFFERENT flag, "
                "--cortex.latent_carry_read false: under those designs the read "
                "module (J3) or the Z columns (J4) must stay in place and see "
                "nothing, or the limb would differ from the real one in its "
                "parameters and geometry as well as in the carry.")
        if not 0.0 <= self.e_dropout < 1.0:
            raise ValueError(f"cortex.e_dropout must be in [0, 1); got "
                             f"{self.e_dropout}")
        if self.e_dropout > 0 and not pmode:
            raise ValueError(
                "cortex.e_dropout blanks the carried E rows of the prefix "
                "splice; without --cortex.prefix_memory there are none.")
        if self.e_read_norm_target < 0:
            raise ValueError(f"cortex.e_read_norm_target must be >= 0 (0 = off); "
                             f"got {self.e_read_norm_target}")
        if self.e_read_norm_target > 0 and not pmode:
            raise ValueError(
                "cortex.e_read_norm_target rescales the carried E rows of the "
                "prefix splice; without --cortex.prefix_memory there are none.")
        if self.e_store_norm_target < 0:
            raise ValueError(f"cortex.e_store_norm_target must be >= 0 (0 = off); "
                             f"got {self.e_store_norm_target}")
        if self.e_store_norm_target > 0 and not pmode:
            raise ValueError(
                "cortex.e_store_norm_target rescales the stored E rows of the "
                "prefix buffer; without --cortex.prefix_memory there are none.")
        if self.z_store_norm_target < 0:
            raise ValueError(f"cortex.z_store_norm_target must be >= 0 (0 = off); "
                             f"got {self.z_store_norm_target}")
        if self.z_store_norm_target > 0 and not (pmode and self.latent_carry):
            raise ValueError(
                "cortex.z_store_norm_target rescales the stored Z rows; it needs "
                "--cortex.prefix_memory and --cortex.latent_carry true.")
        if not 0.0 <= self.carry_dropout < 1.0:
            raise ValueError(f"cortex.carry_dropout must be in [0, 1); got "
                             f"{self.carry_dropout}")
        if self.carry_dropout > 0 and not pmode:
            raise ValueError(
                "cortex.carry_dropout omits the carried columns of the prefix "
                "splice; without --cortex.prefix_memory there are none.")
        if not 0.0 <= self.carry_row_dropout < 1.0:
            raise ValueError(f"cortex.carry_row_dropout must be in [0, 1); got "
                             f"{self.carry_row_dropout}")
        if self.carry_row_dropout > 0 and not pmode:
            raise ValueError(
                "cortex.carry_row_dropout omits carried rows of the prefix "
                "splice; without --cortex.prefix_memory there are none.")
        if self.write_segments:
            if not pmode:
                raise ValueError(
                    "cortex.write_segments restricts the prefix summary slots; "
                    "without --cortex.prefix_memory there are none.")
            self._write_segs = slot_segments(int(getattr(config, "accum_vecs", 32)),
                                             self.write_segments, self.write_global)
        if self.carry_row_dropout > 0 and (self.carry_dropout > 0 or self.e_dropout > 0):
            raise ValueError(
                "cortex.carry_row_dropout with carry_dropout or e_dropout > 0 "
                "stacks two dropouts on one read.  Pick one per limb.")
        if int(getattr(config, "v2_keep_novel", 0) or 0) and pmode != "gated_v2":
            raise ValueError("cortex.v2_keep_novel is a gated_v2 eviction rule; "
                             f"prefix_memory is {pmode!r}")
        if (str(getattr(config, "v2_keep_novel_mode", "novel") or "novel") != "novel"
                and self.carry_age_pos):
            raise ValueError("cortex.v2_keep_novel_mode: a ranked rule keeps different chunks "
                             "per lane, and carry_age_pos reads one age list for all")
        if bool(getattr(config, "v2_keep_policy", False)):
            if pmode != "gated_v2":
                raise ValueError("cortex.v2_keep_policy is gated_v2's learned eviction; "
                                 f"prefix_memory is {pmode!r}")
            if self.carry_age_pos:
                raise ValueError("cortex.v2_keep_policy: E rows leave the age order "
                                 "carry_age_pos reads their positions from")
        if self.carry_age_pos and pmode != "gated_v2":
            raise ValueError(
                "cortex.carry_age_pos reads a row's age off its index, which only "
                "gated_v2 keeps in age order (the gated ring blends and wraps).")
        if not 0.0 <= self.carry_xbatch_frac < 1.0:
            raise ValueError(f"cortex.carry_xbatch_frac must be in [0, 1); got "
                             f"{self.carry_xbatch_frac}")
        if self.carry_xbatch_frac > 0 and not pmode:
            raise ValueError(
                "cortex.carry_xbatch_frac swaps carried rows of the prefix "
                "splice; without --cortex.prefix_memory there are none.")
        if self.carry_dropout > 0 and self.e_dropout > 0:
            raise ValueError(
                "cortex.carry_dropout with cortex.e_dropout > 0 stacks two "
                "dropouts on one read, and a read-out could not say which one "
                "a result belongs to.  Pick one per limb.")
        if not self.e_carry_read and not pmode:
            raise ValueError(
                "cortex.e_carry_read=false zeros the carried E rows of the "
                "prefix splice; without --cortex.prefix_memory there are none. "
                "A Z-only arm still needs the buffer -- Z rides in its carried "
                "columns (see the latent_carry check below).")
        if not self.e_carry_read and self.e_dropout > 0:
            raise ValueError(
                "cortex.e_carry_read=false with cortex.e_dropout > 0 drops rows "
                "from a block that is already zeros.  The diag row would report "
                "an E-dropout rate for an arm that never carried E, and a "
                "read-out would score it as the dropout limb.  Pick one: "
                "e_dropout for the sampled-pressure limbs, e_carry_read=false "
                "for the Z-only arm.")
        if not self.e_carry_read and not self.latent_carry:
            raise ValueError(
                "cortex.e_carry_read=false without --cortex.latent_carry true "
                "zeros E's read and provides no Z, so the prefix buffer is "
                "carried, merged and read by nothing -- the cost of memory with "
                "none of it, which is almost certainly not the arm meant.  For "
                "a no-carry floor use the 2x2's own cells at eval time; they "
                "cost no training.  State the arm.")
        if self.latent_read_scramble and self.latent_read == "none":
            raise ValueError(
                "cortex.latent_read_scramble with latent_read='none' scrambles "
                "a channel nothing reads.  The scramble is the CONTROL for an "
                "in-loop read arm; without the read it changes nothing and the "
                "cell would be labelled a control while being a duplicate of "
                "the baseline.")
        # J6 `mix`.  Every way this flag can silently become another arm.
        if not (0.0 <= self.latent_read_scramble_p <= 1.0
                and math.isfinite(self.latent_read_scramble_p)):
            raise ValueError(
                f"cortex.latent_read_scramble_p must be in [0, 1]; got "
                f"{self.latent_read_scramble_p!r}.")
        if self.latent_read_scramble_p > 0.0:
            if self.latent_read_scramble:
                raise ValueError(
                    "cortex.latent_read_scramble (p=1.0, J4's donor limb) and "
                    "latent_read_scramble_p are the same mechanism at two "
                    "rates and refuse each other.  Pass ONE: the bool for the "
                    "always-rolled control, the float for J6's mixed limb.")
            if self.latent_read == "none":
                raise ValueError(
                    "cortex.latent_read_scramble_p with latent_read='none' "
                    "mixes a channel nothing reads.")
            if not self.latent_carry_read:
                raise ValueError(
                    "cortex.latent_read_scramble_p with latent_carry_read="
                    "false mixes carried rows that nothing reads.")
            if self.latent_read_scramble_p == 1.0:
                raise ValueError(
                    "cortex.latent_read_scramble_p=1.0 IS "
                    "latent_read_scramble, and the point of J6's `mix` limb is "
                    "that it is not: at p=1 the carried Z is noise on every "
                    "row and the optimum is to ignore it (J4's donor limb).  "
                    "Pass the bool if that is the arm meant.")
        if self.latent_read_depth not in ("none", "matched"):
            raise ValueError(
                f"cortex.latent_read_depth must be 'none' or 'matched'; got "
                f"{self.latent_read_depth!r}.")
        if self.latent_read_depth == "matched" and self.latent_read != "xattn":
            raise ValueError(
                "cortex.latent_read_depth='matched' needs latent_read='xattn'. "
                "Matching selects a SUBSET of Z rows per iteration, and the "
                "refresh is a per-column re-add that needs all of them.")
        if self.latent_read != "none" and not self.latent_carry:
            raise ValueError(
                "cortex.latent_read needs --cortex.latent_carry true.  The "
                "in-loop read reads the CARRIED Z rows; without the Z channel "
                "there is nothing carried and the module would train against "
                "an empty buffer.")
        if not self.latent_s0_read and not self.latent_carry:
            raise ValueError(
                "cortex.latent_s0_read=false without latent_carry is a no-op "
                "written as a decision.  Turning the s0 read off is only "
                "meaningful on a Z arm; state the arm.")
        if self.latent_carry and self.latent_read == "none" \
                and not self.latent_s0_read and not self.latent_write_only:
            raise ValueError(
                "latent_carry is on with latent_s0_read=false and "
                "latent_read='none': Z would be written every chunk and read "
                "NOWHERE.  That is the frozen-write arm, and it is almost "
                "certainly not what was meant -- pick a read site, or pass "
                "--cortex.latent_write_only true if this IS J1's no-read limb.")
        if self.latent_depth_rule not in ("absolute", "relative"):
            raise ValueError(
                f"cortex.latent_depth_rule must be 'absolute' or 'relative'; "
                f"got {self.latent_depth_rule!r}.  P0.7 "
                f"(evals/diag_depth_band.py) decides which.")
        if self.latent_renorm not in ("none", "s0"):
            raise ValueError(
                f"cortex.latent_renorm must be 'none' or 's0'; got "
                f"{self.latent_renorm!r}")
        if self.latent_carry and not pmode:
            raise ValueError(
                "cortex.latent_carry needs a prefix buffer (--cortex."
                "prefix_memory accum|gated).  Z is read by substituting into "
                "the CARRIED COLUMNS of s0, and without a prefix buffer there "
                "are no carried columns -- the read would be a no-op and the "
                "arm would train a write nothing consumes.")
        if pmode == "accum":
            self.prefix = PrefixAccumBuffer(
                D, n_vec, int(getattr(config, "accum_max", 128)),
                carries_latent=self.latent_carry)
        elif pmode in ("gated", "gated_v2"):
            # gate_slots 0 => the pre-P1.0 shape (K == W).  Everything else
            # defaults to the P1.0 recommendation; see the PrefixGatedBuffer
            # docstring for why, and train.py for the cross_chunks assert that
            # stops a configuration where the gate never fires.  gated_v2 keeps
            # the gate's parameters (unused) so a 38,146 overlay loads with no
            # unexpected keys; only its score heads start fresh.
            v2 = {} if pmode == "gated" else {
                "pairing": str(getattr(config, "v2_pairing", "paired") or "paired"),
                "age_prior_init": float(getattr(config, "v2_age_prior", 1.0)),
                "keep_novel": int(getattr(config, "v2_keep_novel", 0) or 0),
                "keep_policy": bool(getattr(config, "v2_keep_policy", False)),
                "keep_mode": str(getattr(config, "v2_keep_novel_mode", "novel") or "novel"),
                "keep_alpha": float(getattr(config, "v2_keep_novel_alpha", 0.75) or 0.75),
                "keep_min_new": int(getattr(config, "v2_keep_novel_min_new", 0) or 0)}
            self.prefix = (PrefixGatedBuffer if pmode == "gated"
                           else PrefixGatedBufferV2)(
                D, n_vec, **v2,
                n_slots=int(getattr(config, "gate_slots", 0) or 0) or None,
                route=str(getattr(config, "gate_route", "ring") or "ring"),
                gate_norm=str(getattr(config, "gate_norm", "tanh") or "tanh"),
                gate_init=str(getattr(config, "gate_init", "zero") or "zero"),
                fill=str(getattr(config, "gate_fill", "grow") or "grow"),
                forget_bias_init=float(
                    getattr(config, "gate_forget_bias", 1.0) or 1.0),
                carries_latent=self.latent_carry,
                latent_stride=self.latent_stride)
        elif pmode:
            raise ValueError(f"prefix_memory must be '', 'accum', 'gated' or "
                             f"'gated_v2'; got {pmode!r}")
        else:
            self.prefix = None
        if self.prefix is not None:
            if legacy_accum or legacy_gated or legacy_direct:
                raise ValueError(
                    "cortex.prefix_memory cannot be combined with the legacy "
                    "accum_ccot / gated_accum / ccot_direct flags — they are "
                    "different cross-segment mechanisms and prefix mode would "
                    "silently win.  Clear the legacy flag from config.json.")
            # Prefix mode owns the cross-segment state exclusively.
            self.m_cross = self.accum = self.ccot_direct = None
            # Resolve now, at build time, so a missing or invalid seed token fails
            # before the data loader and the wandb run exist rather than on the
            # first forward of a queued 48h job.
            self.summary_init_token = resolve_summary_init_token(config)
            # prefix_pos / prefix_eos_reset: both keys stay in the 16-flag persist
            # list and must keep LOADING — they are in every memory checkpoint's
            # config.json and the graft is their load path.  The BRANCHES they
            # used to select are gone, retired 2026-09-15 after
            # pace/check_tier3_compat.sh came back CLEAR across 148 surviving
            # config.json files on scratch: nothing carries the old values, and
            # the cancelled 4vop2ym8 run they existed to reproduce was rm -rf'd.
            # So read the key and ASSERT the modern value rather than branch on
            # it.  A config that still carries an old value is a real surprise
            # and should stop the job, not silently select a retired code path.
            self.prefix_pos = str(getattr(config, "prefix_pos", "tail") or "tail").lower()
            if self.prefix_pos != "tail":
                raise ValueError(
                    f"cortex.prefix_pos must be 'tail'; got {self.prefix_pos!r}.  "
                    "The 'zero' layout was retired 2026-09-15: it put the summary "
                    "slots at position 0 at the END of the sequence, so under RoPE "
                    "they queried every real token at a NEGATIVE relative offset.  "
                    "See the prefix_pack docstring for why that is not "
                    "AutoCompressor's pad-position trick.")
            self.prefix_eos_reset = bool(getattr(config, "prefix_eos_reset", False))
            if self.prefix_eos_reset:
                raise ValueError(
                    "cortex.prefix_eos_reset=true was retired 2026-09-15.  It zeroed "
                    "the WHOLE incoming carry on any chunk containing an EOS, which "
                    "switched the read OFF for roughly 60% of B2's training chunks "
                    "while every eval saw a live carry.  See the _carried_state "
                    "docstring.")
        else:
            self.summary_init_token = -1
            self.prefix_pos = "tail"
            self.prefix_eos_reset = False

        # The in-loop Z read (P3.0).  Built here, at graft construction, for
        # the same reason latent_carry is read here and not lazily: it changes
        # the PARAMETER SET, and a flag that added parameters after the
        # optimizer was built would leave them untrained with no symptom.
        if self.latent_read in ("xattn", "scratch"):
            # J3 reads through the SAME module as J1, with one extra key per
            # position (LatentRead._forward_with_own), so the read side of the
            # two designs differs in the scratchpad key and nothing else.
            self.latent_reader = LatentRead(
                D, n_heads=self.latent_read_heads,
                gate_init=self.latent_read_gate_init,
                gate_lr_mult=self.latent_read_gate_lr_mult)
        elif self.latent_read == "refresh":
            self.latent_reader = LatentRefresh(
                D, alpha_init=self.latent_read_gate_init)
        else:
            self.latent_reader = None
        # J4's read (cortex_memory/latent_embed.py).  Built here, beside the
        # others and for the same reason: it adds D^2 parameters, and a flag
        # that added parameters after the optimizer was built would leave them
        # untrained with no symptom.  A SEPARATE attribute from latent_reader:
        # that name is the in-loop read module, `set_read_only_trainable`
        # freezes on its path, and the diag's read_gate/own_share read off it --
        # J4 has no gate and no in-loop read, so reporting it there would print
        # J3's fields for a design that has none of them.
        self.latent_embed = (LatentEmbedRead(D)
                             if self.latent_read == "embeds" else None)
        # J7's AC condition.  The PARAMETER STAYS in the module and in the
        # optimizer group, so the frozen and trainable arms have an identical
        # parameter set, an identical state_dict and an identical optimizer
        # count -- train.py's resume check compares that count, and a
        # disappearing parameter would trip it.  Adam skips a param whose grad
        # is None, so requires_grad_(False) on an identity-initialised proj is
        # an exact algebraic no-op: z_emb == rescale(z_rows), which IS the
        # AutoCompressor splice.
        if self.latent_embed is not None and self.latent_embed_frozen:
            for _p in self.latent_embed.parameters():
                _p.requires_grad_(False)
        # J3's write.  Built here for the same reason: it adds parameters.
        self.latent_scratch = (
            LatentScratchpad(D, forget_bias_init=self.latent_scratch_forget_bias)
            if self.latent_read == "scratch" else None)

        # R4 dual-role mitigation: project h_T before the M_cross write so the
        # buffer path and the coda path see independent representations.
        # Identity-init → no-op at step 0.  LSTMBuffer mode only — the
        # GatedAccumBuffer's extraction wk/wv already decouple the write path
        # from the coda path (same reason AccumCCoT takes raw h_T).
        if isinstance(self.m_cross, LSTMBuffer) and bool(getattr(config, "h_T_proj", True)):
            self.h_T_proj = nn.Linear(D, D, bias=False)
            nn.init.eye_(self.h_T_proj.weight)
            self.h_T_proj.weight._no_weight_decay = True
        else:
            self.h_T_proj = None

        # The 2x2's Z-ablation hook.  A plain attribute rather than a config
        # key: it is set per CHUNK by the eval and must never persist into a
        # checkpoint.  Declared here so `cortex.latent_read_null = ...` is
        # setting something that exists, and so the E-only build carries the
        # same surface (evals/eval_carry_2x2.py duck-types on latent_carry to
        # decide whether a 2x2 is measurable at all, and refuses rather than
        # reporting a 1x2 as one).
        self.latent_read_null = None
        # Counters for the E/Z read asymmetry (see latent_init).  OUTSIDE
        # _reset_runtime on purpose: the useful quantity is the fraction over
        # BATCHES, and _reset_runtime runs once per forward.
        self._z_read_live = False
        self._z_read_n = 0
        self._z_read_live_n = 0
        # J6 `mix`: rows actually rolled / rows offered.  RUN TOTALS, and they
        # belong here beside _z_read_n rather than in _reset_runtime for the
        # same reason that one does -- the quantity that matters is a
        # training-run average, and a per-forward counter would report only
        # the last batch.  The flag has to be PROVEN to have fired: e_carry_read
        # parsed, printed and persisted correctly while doing nothing.
        self._z_mixed_rows = 0
        self._z_mix_rows = 0
        self._reset_runtime()

    @property
    def has_cross_state(self) -> bool:
        return (self.m_cross is not None or self.ccot_direct is not None
                or self.accum is not None or self.prefix is not None)

    def init_summary_from_embedding(self, wte_weight: torch.Tensor) -> None:
        """Seed the summary embeddings from a real token (AutoCompressor uses
        EOS).  Called by the model AFTER the base weights are loaded — at
        __init__ time wte is still random, so doing it there would copy noise.
        The token id was resolved and validated in __init__."""
        if self.prefix is not None:
            self.prefix.init_from_token_embedding(wte_weight, self.summary_init_token)

    # ── prefix-memory hooks (called from the model's forward) ───────────────
    def prefix_pack(self, input_embeds: torch.Tensor,
                    position_ids: torch.Tensor,
                    emb_scale: float = 1.0,
                    write: bool = True,
                    read: bool = True):
        """Splice the carry into the token stream, AutoCompressor-style.

        Layout: [carried E | carried Z (J4 only) | real tokens | summary
        slots].  Under the
        model's causal mask this reproduces auto_compressor.py:85 exactly —
        real tokens see every carried vector, and the summary slots at the end
        see the whole chunk.  The summary slots also see each other causally,
        which is the ONLY thing that stops n_vec identically-initialised slots
        from collapsing into copies of one vector.

        Positions: carried vectors at 0, real tokens at 1..S, and the summary
        slots at S+1..S+n_vec, i.e. continuing the chunk's own numbering.  This
        is the only layout; prefix_pos is asserted to be "tail" at build time.

        The old layout ("zero", retired 2026-09-15) put the summary slots at
        position 0 as well, on
        the theory that this was our RoPE analog of AutoCompressor's pad-position
        trick.  It is not.  That trick lives in
        OPTLearnedPositionalEmbeddingWithPadding, and OPT positions are ADDITIVE,
        so "no position" means adding a zero vector.  AutoCompressor's own RoPE
        model (LlamaAutoCompressorModel) overrides nothing and uses plain
        contiguous positions.  Under RoPE, a slot at position 0 sitting at the
        END of the sequence queries every real token at a NEGATIVE relative
        offset (-1 .. -S) — a regime a causal LM never sees in training, since
        pos_q >= pos_k always holds.  Measured on a pretrained RoPE LM, that
        layout also collapses the slots onto each other: centred slot-slot
        cosine 0.94 and effective rank 2.1 of 32, versus 0.22 / 4.2 with the
        tail layout.  n_vec was buying ~2 independent directions, not 32.

        The CARRIED vectors stay at position 0 under both layouts.  They sit at
        the FRONT, so real tokens already query them at positive offsets (+1..+S)
        — the read side was never in the untrained regime — and keeping the real
        tokens at 1..S is what lets a cached decode step continue the prefill's
        numbering without knowing how many carried columns the prefill had
        (see the read=False note below).  The cost is that the carry has no
        recency order in position space; that is a separate, unmeasured question.

        Every index stays inside the trained window: n_pre + S + n_vec columns
        span positions 0..S+n_vec (1056 at S=1024, n_vec=32), against a 1024
        continued-pretraining window and a ~1.5k usable range.

        emb_scale: the model multiplies wte(ids) by config.init_values
        ["embed_scale"] BEFORE this splice, so a summary slot seeded from
        wte[eos] would otherwise enter the network 1/emb_scale times smaller
        than the very token it was copied from — silently undoing the
        in-distribution initialisation.  Scaling the slots here makes
        `summary_emb == wte[eos]` enter exactly as an EOS token would.  The
        CARRIED vectors are deliberately NOT scaled: they are post-ln_f hidden
        states, not embeddings, and AutoCompressor feeds its summaries straight
        back into inputs_embeds unscaled.  For the converted OLMo checkpoints
        emb_scale is 1.0 anyway (convert_olmo.py:80 pins it), so this only
        matters for other bases and for toy configs.

        write / read exist for KV-CACHED GENERATION and both default to True,
        so the training call site is unchanged (bit-identical) by construction.

          write=False  omit the trailing summary slots.  During decoding the
            buffer is held fixed and the write is discarded anyway, so the
            slots are pure wasted compute — but with a KV cache they are worse
            than wasted.  A cached single-token query runs with is_causal=False
            (raven_modeling_minimal_olmo.py:450) and therefore attends to EVERY
            cached key; slots left in the cache would silently be read by the
            generated tokens, which the uncached causal mask never permits.
          read=False   omit the carried vectors.  Only for INCREMENTAL cached
            steps, where the carry is already resident in the cache from the
            prefill call and re-splicing it would double-count it and corrupt
            the cache's absolute position keys.

        The +1 position shift is applied whenever prefix memory is active, even
        when nothing is spliced, so that a cached decode step continues the
        prefill's 1..S numbering rather than restarting at S.

        Returns (packed_embeds, packed_position_ids, n_prefix, n_summary).
        """
        if self.prefix is None:
            return input_embeds, position_ids, 0, 0

        B, S, _ = input_embeds.shape
        parts, n_pre, n_z, n_sum = [], 0, 0, 0

        if read:
            state = self._carried_state()
            # CARRY-DROPOUT: one draw per forward (both micro-batch rows share
            # it; rows cannot differ in length), on the device RNG as E-dropout
            # draws.  A dropped forward splices nothing, exactly as chunk 1.
            self._carry_dropped = 0
            if (state is not None and state.shape[1] > 0 and self.training
                    and self.carry_dropout > 0
                    and float(torch.rand((), device=input_embeds.device))
                    < self.carry_dropout):
                state, self._carry_dropped = None, 1
            # CROSSBATCH (carry_xbatch_frac, L1+contrast): the READ sees some
            # rows of another micro-batch row; `state` is this function's local,
            # so the merge below (self._carried_state()) keeps the real carry.
            self._xbatch_rows = 0
            if (state is not None and state.shape[1] > 0 and self.training
                    and self.carry_xbatch_frac > 0):
                if state.shape[0] < 2:
                    raise ValueError(
                        "cortex.carry_xbatch_frac needs micro_batch_size >= 2: "
                        "the swapped-in rows come from another micro-batch row")
                swap = torch.rand(state.shape[0], state.shape[1], 1,
                                  device=state.device) < self.carry_xbatch_frac
                state = torch.where(swap, state.roll(1, dims=0), state)
                self._xbatch_rows = int(swap.sum())
            # ROW DROPOUT (carry_row_dropout): the READ omits each carried row
            # w.p. p.  One mask per forward, shared by the micro-batch rows
            # (they cannot differ in length); the Z block below takes the SAME
            # rows (it fetches Z from the real carry, so it is subset there).
            # Omission, not zeros, because that is what eviction does; the
            # ring's grow fill already trains reads of 0..K rows.
            self._row_keep, self._rowdrop_rows = None, 0
            if (state is not None and state.shape[1] > 0 and self.training
                    and self.carry_row_dropout > 0):
                keep = torch.rand(state.shape[1], device=state.device) >= self.carry_row_dropout
                self._row_keep = keep.nonzero().squeeze(1)
                self._rows_carried = int(state.shape[1])
                self._rowdrop_rows = self._rows_carried - int(self._row_keep.numel())
                state = state.index_select(1, self._row_keep)
            if state is not None and state.shape[1] > 0:
                state = state.to(device=input_embeds.device, dtype=input_embeds.dtype)
                # ONLY THE E HALF ENTERS HERE.  Until J4 the Z half was
                # never spliced as a column at all: it was read by substitution
                # into `s0` at these very columns (latent_init), which is what
                # made that read free.  Both objections to splicing it stood on
                # the encoding of the day -- "would double the sequence length"
                # and "trajectory deltas at norm ~0.35 next to hidden states at
                # norm ~171, where attention would simply not see them" -- and
                # J4 answers both rather than ignoring them: it splices K
                # columns, not S (64 of 592, +11%), and it rescales the rows to
                # E's own measured norm first.  What it cannot answer is that
                # the s0 substitution was free and this is not; that is the
                # price, and pace/j4_price_oom.sbatch is where it is paid.  The
                # Z block is appended BELOW, after E-dropout, so the two blocks
                # never interleave.
                e_state, _ = self.prefix.split_channels(state)
                parts.append(e_state)
                n_pre = e_state.shape[1]
                # THE SCALE THE s0 SUBSTITUTION COMPETES WITH.  RED 11: the
                # s0 sweep's response turns on where a substituted row's norm
                # reaches THIS number, because `core_block_forward` runs
                # `adapter(cat([x, input_embeds]))` and the carried E row
                # lives in the `input_embeds` half of the very same columns
                # the Z read substitutes into.  Above it the injection is
                # drowning E, not being read at s0, and the instrument cannot
                # tell those apart without the number.  Diagnostic only --
                # nothing branches on it.
                self._e_carried_norm = float(
                    e_state.detach().float().flatten(0, -2).norm(dim=-1).mean())
                # E-DROPOUT (J1 / Step 3), measured AFTER the norm above so that
                # diagnostic keeps meaning "the E row a read competes with".
                # Per sequence, per forward, training only; the null is ZEROS,
                # the same null the 2x2's E-off cell splices, so an E-off eval
                # is the condition this trained on.  Only the READ is blanked:
                # the buffer merge below still sees the real carry.
                # parts[-1] IS REPLACED, not e_state rebound: the splice list
                # already holds the tensor, and rebinding the local left the
                # model reading full E while _e_dropped reported the drop
                # (caught by test_j1_joint before it ever trained).
                # THE Z-ONLY ARM comes FIRST and the dropout is an `elif`, so
                # the exclusivity the constructor refuses is also structural
                # here: there is no order of flags that zeros E twice or drops
                # rows from zeros.  Not gated on self.training -- that is the
                # whole difference from e_dropout.  parts[-1] is REPLACED rather
                # than e_state rebound, for the reason the dropout note below
                # gives (rebinding left the model reading full E).
                if not self.e_carry_read:
                    parts[-1] = torch.zeros_like(e_state)
                elif self.training and self.e_dropout > 0:
                    keep = (torch.rand(e_state.shape[0], 1, 1,
                                       device=e_state.device)
                            >= self.e_dropout).to(e_state.dtype)
                    parts[-1] = e_state * keep
                    self._e_dropped = int((keep == 0).sum())
                # WHAT WAS ACTUALLY SPLICED, measured rather than asserted --
                # the same instrument that let J4's no-read limb be confirmed by
                # z_embed_ratio == 0 instead of by reading the flag back.  Zero
                # here IS the proof that E is off; beside _e_carried_norm above
                # it also makes a dropout visible as a fraction.  _e_carried_norm
                # stays the PRE-blank norm on purpose: z_embed_ratio divides by
                # it, so measuring it after the blank would make J4's only
                # read-strength number undefined on exactly this arm.
                # e_read_norm_target is applied HERE, after the blank, so the
                # spliced norm below proves it landed and exact-zero rows (the
                # Z-only arm, dropped rows) stay exactly zero.
                if self.e_read_norm_target > 0:
                    parts[-1] = rescale_rows(parts[-1], self.e_read_norm_target)
                self._e_spliced_norm = float(
                    parts[-1].detach().float().flatten(0, -2).norm(dim=-1).mean())
                # ── J4: THE Z HALF, AS ITS OWN COLUMNS ────────────────────
                # Appended AFTER the E block (and after E-dropout, which
                # addresses parts[-1]), so the layout is [E | Z | tokens |
                # summary] and E-dropout can never reach the Z rows -- the
                # E-off cell must blank E and LEAVE Z, which is the whole point
                # of the limb.
                #
                # ZEROS, NOT OMISSION, wherever the read is off, and the reason
                # is geometric rather than aesthetic.  Three conditions land
                # here: the no-read LIMB (latent_carry_read=false, a training
                # condition), the 2x2's z_null='off' CELL (`_latent_z_rows`
                # returns None), and rows the gated ring has not reached yet
                # (exactly zero already).  Omitting the columns in any of them
                # would change the sequence length, the position ids and the
                # activation footprint between limbs and between cells, so a
                # difference in the numbers could no longer be attributed to
                # the carry -- and the chunk-1 veto in eval_carry_2x2 would not
                # catch it, because chunk 1 carries nothing and splices no
                # columns either way.  Zeros keep one geometry everywhere.
                # They are also E's OWN null (evals/eval_carry_2x2.null_e) and
                # E's own treatment of an unwritten ring row, so the two
                # channels are handled identically and the known imperfection
                # -- a zero key still scores a mid-range logit and takes ~3-5%
                # of the softmax mass -- is the one already written down for E,
                # not a new one.
                if self.latent_embed is not None:
                    z_rows = (self._latent_z_rows(e_state)
                              if self.latent_carry_read else None)
                    if z_rows is not None and self._row_keep is not None:
                        z_rows = z_rows.index_select(
                            1, self._row_keep.to(z_rows.device))
                    if z_rows is None:
                        z_rows = torch.zeros_like(e_state)
                    elif z_rows.shape != e_state.shape:
                        raise ValueError(
                            f"carried Z is {tuple(z_rows.shape)} but E is "
                            f"{tuple(e_state.shape)}.  The two channels share "
                            "the ring pointer and are spliced as equal blocks; "
                            "a mismatch means they were merged at different "
                            "widths.")
                    if self.latent_read_znorm == "rms":
                        # SCALE BEFORE ROTATE -- cortex_memory/latent_embed.py.
                        # Exact-zero rows survive it (rescale_rows clamps the
                        # divisor), so the nulls above stay exactly zero.
                        z_rows = rescale_rows(z_rows,
                                              self.latent_read_znorm_target)
                    z_emb = self.latent_embed(z_rows.to(input_embeds.dtype))
                    parts.append(z_emb.to(dtype=input_embeds.dtype))
                    n_z = parts[-1].shape[1]
                    # J4's READ-STRENGTH NUMBER, and the only one it has: with
                    # no gate and no injected delta, the way this read turns
                    # itself off is the projection shrinking, so the diag
                    # carries the spliced rows' norm against E's.  Same role as
                    # J1's read_gate and J3's read_ratio, and read by the same
                    # collapse rule (evals/score_j1.embed_trajectory).
                    self._z_embed_norm = float(
                        parts[-1].detach().float()
                        .flatten(0, -2).norm(dim=-1).mean())
        parts.append(input_embeds)

        if write:
            slots = self.prefix.summary_slots(B, input_embeds.dtype, input_embeds.device)
            if emb_scale != 1.0:
                slots = slots * emb_scale
            parts.append(slots)
            n_sum = slots.shape[1]

        # carry_age_pos: tokens move up by `shift` on EVERY forward with prefix
        # memory (spliced or not, cached or not), so a cached decode step still
        # continues the prefill's numbering; token-token offsets are unchanged.
        shift = 0
        novel = int(getattr(self.prefix, "novel_age_buckets", 0) or 0)
        if self.carry_age_pos:
            shift = novel - 1 if novel else int(self.prefix.n_slots) // int(self.prefix.n_vec)
            self._age_buckets = novel or shift
        pos = position_ids[:, :S] + 1 + shift
        if n_sum and pos.shape[1] > 0:
            # Continue the chunk's numbering, so every summary->token offset is
            # positive.  Unconditional since 2026-09-15 — prefix_pos is asserted
            # to be 'tail' at build time, so there is no other layout to select.  Derived from the LAST real position rather than from S
            # so a cached prefill (whose position_ids do not start at 0) stays
            # consistent.
            sum_pos = pos[:, -1:] + torch.arange(
                1, n_sum + 1, device=pos.device, dtype=pos.dtype).unsqueeze(0)
        else:
            sum_pos = pos.new_zeros(pos.shape[0], n_sum)
        # The Z block sits at position 0 with E's, for E's own reason: it is
        # at the FRONT, so every real token queries it at a POSITIVE offset
        # (+1..+S) and never in the negative-offset regime a causal LM has
        # never trained on.  E's 64 columns already share one position, so
        # sharing it with Z's 64 adds no new untrained geometry -- and the two
        # blocks are told apart by CONTENT, which is what the attention reads
        # them with.  (A distinct position band for Z is a live alternative and
        # an unmeasured one, exactly as the carry's lack of recency order is
        # for E; j4_prereg.md S2 records the choice.)
        carry_pos = pos.new_zeros(pos.shape[0], n_pre + n_z)
        if shift and n_pre and novel:
            ages = self.prefix.e_row_ages()
            if ages is None or len(ages) != n_pre:
                raise ValueError(
                    f"carry_age_pos: {n_pre} carried E rows but the buffer's record "
                    f"holds {None if ages is None else len(ages)}: this carry is not "
                    "the chain's (restore RING_POINTER_ATTRS with it)")
            age = torch.tensor(ages, device=pos.device).clamp(max=novel)
            cp = torch.cat([novel - age, torch.full((n_z,), shift, device=pos.device)])
            carry_pos = cp.to(pos.dtype)[None].expand(pos.shape[0], -1)
        elif shift and n_pre:
            W = int(self.prefix.n_vec)
            if n_pre % W:
                raise ValueError(f"carry_age_pos: {n_pre} carried rows is not a "
                                 f"whole number of {W}-row writes")
            # rank p = r // W, oldest first -> age L - p in 1..L -> position
            # shift - age: the newest write sits next to the tokens
            age = n_pre // W - torch.arange(n_pre, device=pos.device) // W
            cp = (shift - age.clamp(max=shift)).to(pos.dtype)
            carry_pos = torch.cat([cp] * (2 if n_z else 1))[None].expand(
                pos.shape[0], -1)
        pos = torch.cat([carry_pos, pos, sum_pos], dim=1)
        packed = parts[0] if len(parts) == 1 else torch.cat(parts, dim=1)
        # The Z read and the Z write both address the packed layout by column,
        # and iterate_forward does not receive it -- so record it here, in the
        # one function that computes it.
        #
        # `_n_pre` STAYS THE E BLOCK ALONE and `n_prefix` (returned) is the
        # WHOLE prepended width.  They differ only under J4, and the split is
        # deliberate: the substitution sites address E's columns through
        # `_n_pre` (latent_init's `s0[:, :n_pre]`, read_into's `x[:, :n_pre]`),
        # while prefix_unpack and the EOS-mask lift need everything that was
        # prepended.  Returning the total is what keeps the MODELING FILE
        # unchanged -- it round-trips `n_prefix` into prefix_unpack as an opaque
        # count -- and `_n_carry_cols` is that total for in-graft consumers.
        self._n_pre, self._n_zpre, self._n_sum = n_pre, n_z, n_sum
        # Segment-local write slots: the mask the modeling file fetches through
        # write_attn_mask().  Only on forwards that append the summary slots.
        self._write_mask = None
        if self._write_segs is not None and n_sum:
            if n_sum != len(self._write_segs):
                raise ValueError(f"{n_sum} summary slots but write_segments maps "
                                 f"{len(self._write_segs)}")
            key = (n_pre + n_z, S, n_sum, str(packed.device))
            if key != self._write_mask_key:
                self._write_mask_key = key
                self._write_mask_cache = write_mask(n_pre + n_z, S, self._write_segs,
                                                    self.write_margin, packed.device)
            self._write_mask = self._write_mask_cache
        return packed, pos, n_pre + n_z, n_sum

    def write_attn_mask(self) -> Optional[torch.Tensor]:
        """The attention mask the modeling file passes to every block: the
        segment-local write mask on a forward that writes under write_segments,
        else None (plain causal SDPA, unchanged).  Counted, so the limb gate can
        prove a modeling-file snapshot actually applied it."""
        if self._write_mask is not None:
            self._write_local_n += 1
        return self._write_mask

    @property
    def _n_carry_cols(self) -> int:
        """Every column `prefix_pack` PREPENDED: E's, plus J4's Z block.

        One name for the total, because three call sites need it and each of
        them is a silent-wrong-answer site if it uses `_n_pre` instead: the EOS
        mask lift would be 64 short and raise, and `_latent_state_write`'s
        `n_real` would be 64 too long and pool 64 columns of the Z block into
        the 'tokens' write.  Equal to `_n_pre` on every arm before J4.
        """
        return int(self._n_pre) + int(self._n_zpre)

    def prefix_unpack(self, x: torch.Tensor, n_pre: int, n_sum: int):
        """Split the post-ln_f states back apart.

        The summary slots' final hidden states ARE the new carry — no
        extraction module, no tanh/LN bounding (auto_compressor.py:123).

        n_sum == 0 is the write=False (generation) case: there is no new carry,
        but the n_pre carried columns must STILL be stripped or the head would
        emit logits for them.  Harmless for greedy decoding, which only reads
        logits[:, -1] and the carry sits at the front — but it silently breaks
        any loss or full-sequence scoring, so strip unconditionally.
        Returns (real_token_states, new_carry).
        """
        if self.prefix is None:
            return x, None
        end = x.shape[1] - n_sum
        if n_sum == 0:
            return x[:, n_pre:], None
        real, new_vecs = x[:, n_pre:end], x[:, end:]
        # The write is NOT masked in prefix mode.  Zeroing a lane whose open
        # suffix is empty (the chunk ends ON an EOS) used to happen here under
        # prefix_eos_reset, and it was actively harmful: pool_mask never
        # restricts the prefix write anyway — the summary slots are read by the
        # model's own causal attention over the WHOLE chunk — so it discarded a
        # perfectly good summary and appended a row of zeros to an accumulating
        # state, which then got spliced back as zero-valued attention targets.
        # Rare (it needs the chunk's last token to be an EOS) but silent.
        # Branch retired 2026-09-15; `_valid_write` is still computed in begin()
        # and still consumed by the bolt-on buffer path below.
        merged = self.prefix.merge(self._carried_state(), new_vecs,
                                   self.latent_write())
        return real, self._store_e(merged)

    def _store_e(self, state: torch.Tensor) -> torch.Tensor:
        """e/z_store_norm_target: pin the stored rows' norm per channel (0 = off)."""
        if self.e_store_norm_target <= 0 and self.z_store_norm_target <= 0:
            return state
        e, z = self.prefix.split_channels(state)
        if self.e_store_norm_target > 0:
            e = rescale_rows(e, self.e_store_norm_target)
        if z is not None and self.z_store_norm_target > 0:
            z = rescale_rows(z, self.z_store_norm_target)
        return e if z is None else self.prefix.join_channels(e, z)

    def _carried_state(self) -> Optional[torch.Tensor]:
        """The incoming carry, as the prefix splice and the merge should see it.

        Until 2026-08-04 this unconditionally zeroed the carry for any lane whose
        chunk contained an EOS.  That is far too blunt for prefix memory and it
        was switching the read OFF for the majority of B2's training chunks:

          * `write_reset` is `has_eos` for the WHOLE chunk, so one document
            boundary anywhere zeroed the carry for every position — including the
            prefix of tokens that legitimately continue the previous document.
            tools/prepare_packed_dataset.py joins documents with EOS separators,
            so on FineWeb-Edu (~1.1k-token documents, 1024-token chunks) roughly
            60% of chunks lost their carry entirely; at 500-token documents, 87%.
          * the per-position mask that HAS the right semantics
            (`cross_read_mask`: positions <= the first EOS may read) is computed
            in begin() and then discarded here — only read_into consumes it, and
            that is a no-op in prefix mode.  The bolt-on buffers used it, so this
            was a regression introduced by the prefix rewrite, not a carry-over.
          * zeroing does not REMOVE the columns.  A zero key scores 0 against
            every query — a mid-range logit, not -inf — so 64-96 dead columns
            went on absorbing ~3-5% of the softmax mass at every layer.
          * the evals never pass eos_mask, so eval always saw a live carry while
            training mostly did not.

        Default is now OFF, i.e. the carry is read by the whole chunk.  The
        justification is that the backbone already does exactly this: the modeling
        file runs with prepared_attn_mask=None and is_causal=True, so base
        attention is UNMASKED across document boundaries inside a chunk.  Resetting
        the memory at boundaries held it to a stricter standard than the model it
        is grafted into.  AutoCompressor and RMT likewise carry across packed
        boundaries.

        prefix_eos_reset=True used to restore the old behaviour.  That branch was
        RETIRED 2026-09-15 (pace/check_tier3_compat.sh clear across 148 configs);
        the flag still loads and is now asserted false at build time.  The
        principled middle option — a per-position block mask so post-boundary
        tokens cannot attend to the carry columns — needs the flex_attention path
        that the modeling file currently leaves disabled; see the note in
        prefix_pack.

        The WRITE side is likewise unmasked in prefix mode: `pool_mask` and
        `_valid_write` are still computed in begin() and still consumed by the
        bolt-on buffer path, but prefix_unpack applies neither — see the comment
        there.
        """
        return self._cross_buf

    # ── per-call runtime ────────────────────────────────────────────────────
    def _reset_runtime(self) -> None:
        self._cross_buf:       Optional[torch.Tensor] = None  # carried M_cross [B,K,D]/[B,1,D]/[B,N,D]
        self._cross_read_mask: Optional[torch.Tensor] = None  # [B,S,1]
        self._pool_mask:       Optional[torch.Tensor] = None  # [B,S] bool
        self._write_reset:     Optional[torch.Tensor] = None  # [B] bool
        self._valid_write:     Optional[torch.Tensor] = None  # [B] bool
        self._iter_buf:        Optional[torch.Tensor] = None  # [B*S,Ki,D]
        # --- Z channel per-call runtime ---------------------------------
        self._n_pre = self._n_sum = 0     # packed layout, set by prefix_pack
        self._n_zpre = 0                  # J4's Z columns (0 on every other arm)
        self._z_prev:  Optional[torch.Tensor] = None   # [B,n_sum,D], s_{t-1}
        self._z_tape:  list = []          # index t-1 -> d_t at the summary cols
        # J7.  index t-1 -> s_t at the same columns, appended in the SAME branch
        # as the delta so the three lists stay index-aligned: _z_states[k-1] is
        # s_k, _z_tape[k-1] is d_k = s_k - s_{k-1}, and _z_grad[k-1] says
        # whether step k ran inside the gradient window.  A staggered STATE
        # write needs s_k, which differencing threw away -- that discard is the
        # only reason 'endpoint' (one depth) and 'delta' (staggered) were the
        # only two writes expressible, and why depth staggering rode inert in
        # J4/J5's configs.  Cost is nothing: `cur` is a VIEW of x, and autograd
        # already retains every x for the backward, so holding T of them adds
        # list overhead and no activations.
        self._z_states: list = []         # index t-1 -> s_t at the summary cols
        self._z_depths_used: list = []    # the depths latent_write actually drew
        self._z_grad:  list = []          # was step t inside the gradient window
        self._z_s0_scale: Optional[float] = None       # ||s0|| per TOKEN (row L2), fp32
        self._z_s0_rms:   Optional[float] = None       # s0 per-ELEMENT rms, fp32
        self._e_carried_norm: Optional[float] = None   # ||E carried row||, fp32
        self._z_embed_norm: Optional[float] = None    # ||Z spliced row||, J4
        self._z_loop_T:   Optional[int] = None         # T, from latent_init
        self._z_inloop_n: int = 0                      # read_into Z-read count
        self._z_matched_rows: Optional[int] = None     # rows the last matched read took
        self._x_read_norm: Optional[float] = None      # ||x|| at the read site, fp32
        self._z_row_norm: Optional[float] = None       # ||Z row||, fp32
        self._z_read_delta_norm: Optional[float] = None  # ||injected delta||, fp32
        self._z_last_x: Optional[torch.Tensor] = None  # final loop state, NOT detached
        self._e_dropped: int = 0                       # E rows blanked this forward
        self._carry_dropped: int = 0                   # 1 if this forward's read was omitted
        # --- J3 scratchpad per-call runtime ------------------------------
        self._scratch: Optional[torch.Tensor] = None   # [B,S_packed,D] m_t, NOT detached
        self._scratch_row_norm: Optional[float] = None  # ||m row|| at the read, fp32

    def begin(
        self,
        m_cross_in: Optional[torch.Tensor],
        eos_mask: Optional[torch.Tensor],
        seq_len: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> None:
        """Call once at the start of forward(), before iterate_forward."""
        self._reset_runtime()
        self._cross_buf = m_cross_in
        if eos_mask is not None and self.has_cross_state:
            crm, pool, reset, valid = compute_eos_masks(eos_mask, seq_len, device, dtype)
            self._cross_read_mask = crm
            self._pool_mask       = pool
            self._write_reset     = reset
            self._valid_write     = valid

    # ── hooks called inside core_block_forward ──────────────────────────────
    def read_into(self, x: torch.Tensor,
                  current_step: Optional[int] = None) -> torch.Tensor:
        """Additive memory reads, injected after the adapter and before the
        core layers (cortex first-layer injection).  Returns the updated x.

        `current_step` is optional so a checkpoint carrying an OLDER COPY of
        the modeling file (which calls this with one argument) keeps loading
        instead of dying on a TypeError -- the same pattern, and the same
        reason, as `iter_write`.  Unlike iter_write, one mode genuinely needs
        it: `latent_read_depth='matched'` RAISES when it is None rather than
        silently falling back to depth-agnostic, because a silent fallback
        would run the wrong arm behind a healthy loss curve.
        """
        # M_cross / DirectCCoT / AccumCCoT cross-segment read (masked to the
        # continuing doc)
        if self.m_cross is not None and self._cross_buf is not None:
            delta = self.m_cross.read(x, self._cross_buf)
            x = x + (delta * self._cross_read_mask if self._cross_read_mask is not None else delta)
        elif self.accum is not None and self._cross_buf is not None \
                and self._cross_buf.shape[1] > 0:
            delta = self.accum.read(x, self._cross_buf)
            x = x + (delta * self._cross_read_mask if self._cross_read_mask is not None else delta)
        elif self.ccot_direct is not None and self._cross_buf is not None:
            delta = self.ccot_direct.read(self._cross_buf)            # [B,1,D] broadcast
            x = x + (delta * self._cross_read_mask if self._cross_read_mask is not None else delta)

        # M_iter per-position short-term read (zero at the first iteration)
        if self.m_iter is not None:
            B, S, D = x.shape
            if self._iter_buf is None:
                self._iter_buf = x.new_zeros(B * S, self.memory_slots_iter, D)
            x = x + self.m_iter.read(x.reshape(B * S, 1, D), self._iter_buf).reshape(B, S, D)

        # ── the in-loop Z read (P3.0) ──────────────────────────────────────
        # THE SITE IS THE POINT.  This fires on every iteration of BOTH loops,
        # so the read gradient is live by construction -- `num_steps_with_grad`
        # is min(s, Poisson(rate)+1) >= 1 on every training batch -- where the
        # s0 read's gradient is exactly zero the moment the sampler draws one
        # no-grad step (measured: 0.0 at (1,T-1), (2,T-2), (3,T-3)).
        if self.latent_reader is not None:
            x = self._latent_read_into(x, current_step)
        return x

    def _latent_read_into(self, x: torch.Tensor,
                          current_step: Optional[int]) -> torch.Tensor:
        if self.latent_scratch is not None:
            # J3 reads on EVERY chunk, chunk 1 included: its own scratchpad
            # row exists whether or not anything is carried, so the n_pre
            # early-out below would switch the within-chunk read off exactly
            # where the design needs it.
            return self._scratch_read_into(x, current_step)
        n_pre = self._n_pre
        if not n_pre:
            return x
        if current_step is None:
            # A STALE MODELING FILE, AND IT IS NOT A HYPOTHETICAL -- the phrase
            # is prepare_cortex_checkpoint.py's own docstring, which warns that
            # the grafted modeling file inside a checkpoint dir is a COPY and
            # goes stale the moment the graft changes.  Job 13425548 ran
            # against a copy that predates P3.0 (`read_into(x)`, one argument)
            # and nothing said so: depth was 'none', so the run simply did not
            # use the step and the staleness stayed invisible until a
            # matched-depth arm would have hit it.
            #
            # Raised unconditionally rather than warned, because there is no
            # legitimate old caller: the in-loop read is new, so any checkpoint
            # running it must already carry a current modeling file.
            raise RuntimeError(
                "read_into was called WITHOUT current_step, so this "
                "checkpoint's copy of raven_modeling_minimal_cortex.py "
                "predates P3.0.  Re-run tools/prepare_cortex_checkpoint.py "
                "against the base to refresh it.  Not falling through: a "
                "stale copy runs a different model than the source tree and "
                "says nothing about it.")
        z = self._latent_z_rows(x)
        if z is None:
            return x
        if z.shape[1] != n_pre:
            raise ValueError(
                f"carried Z has {z.shape[1]} rows but {n_pre} carried columns "
                "were spliced; E and Z share the ring pointer and must share "
                "the row count.")
        self._z_inloop_n += 1
        # RECORDED ON BOTH PATHS.  The refresh branch used to return before
        # this block, so tiers 0.5's whole axis printed as a dash and the two
        # refresh cells of job 13420851 were scored on gate values alone --
        # the one thing their own launcher header says not to read.  A norm
        # that is recorded on one branch of two is not a measurement.
        self._x_read_norm = _row_norm(x)
        self._z_row_norm = _row_norm(z)

        if isinstance(self.latent_reader, LatentRefresh):
            # ||x|| OVER THE CARRIED COLUMNS ONLY for this module, because
            # those are the only columns it perturbs.  The ratio has to mean
            # "how big is the injection against the field it is injected into"
            # on BOTH modules or the two tiers are on different axes: xattn
            # touches every packed position, the refresh touches n_pre of
            # ~650.  Measured against the whole-sequence mean the refresh would
            # look ~5x quieter than it is.
            self._x_read_norm = _row_norm(x[:, :n_pre])
            out = self.latent_reader(x, z, n_pre)
            self._z_read_delta_norm = _row_norm(out[:, :n_pre] - x[:, :n_pre])
            return out

        if self.latent_read_depth == "matched":
            if current_step is None:
                raise RuntimeError(
                    "latent_read_depth='matched' needs `current_step`, and the "
                    "modeling file called read_into without it.  That copy of "
                    "raven_modeling_minimal_*.py predates P3.0; re-run "
                    "tools/prepare_cortex_checkpoint.py against the base.  "
                    "NOT falling back to depth-agnostic on purpose: the "
                    "fallback would run a different arm than the config names "
                    "and nothing downstream could tell.")
            if self._z_loop_T is None:
                raise RuntimeError(
                    "latent_read_depth='matched' needs the loop length T, and "
                    "the modeling file never passed it to latent_init.  Same "
                    "cause and same fix as the current_step branch above: that "
                    "copy of raven_modeling_minimal_*.py predates P3.0.")
            rows = self.latent_read_rows(
                self._z_loop_T, z.shape[1], int(current_step))
            self._z_matched_rows = len(rows)
            if not rows:
                # No row carries this depth.  Inject exactly zero rather than
                # falling back to all rows: "the band does not cover this
                # iteration" is the arm doing what it says.
                return x
            z = z[:, rows]

        if self.latent_read_znorm == "rms":
            z = rescale_rows(z, self.latent_read_znorm_target)
        delta = self.latent_reader(x, z, read_mask=self._packed_read_mask(x))
        # MEASURE THE SCALE, DO NOT ASSUME IT.  The pre-registration says the
        # scale looks compatible for once -- post-adapter ||x|| ~ 10 against Z
        # rows of ~1-5, where the s0 site had 0.39 against ||E|| = 171 -- and
        # then says to measure it, with the same recording RED 11's fix added
        # for `_e_carried_norm`.  fp32: these are norms of large states and a
        # bf16 pass already invented one plateau in this project (P0.1, 6x
        # overstatement).  Last iteration wins; the probe reads them after the
        # forward.  x and Z were recorded above, before the depth subset, so
        # `_z_row_norm` is the whole carried Z and not the matched slice.
        self._z_read_delta_norm = _row_norm(delta)
        return x + delta

    def _scratch_read_into(self, x: torch.Tensor,
                           current_step: Optional[int]) -> torch.Tensor:
        """J3's read: the carried Z rows AND this position's own scratchpad
        row, in one softmax (LatentRead._forward_with_own).

        Keys, per query position i at iteration t:
          * the carried rows (the ring's Z half), unless there are none (chunk
            1), the ablation null removed them (`latent_read_null='off'`), the
            limb does not read them (`latent_carry_read=false`), or the EOS
            mask says position i is past the previous document;
          * m_{t-1}[i], the scratchpad row iteration t-1 wrote -- None at the
            first iteration, which then reads the carry alone (J1's formula,
            unchanged).
        The donor roll and every null act on the CARRIED rows only, through
        `_latent_z_rows`: the own row is the current document's current chunk
        and is never swapped, so the three limbs differ in the carry alone.
        """
        if current_step is None:
            raise RuntimeError(
                "read_into was called WITHOUT current_step, so this "
                "checkpoint's copy of raven_modeling_minimal_cortex.py "
                "predates P3.0 (and J3).  Re-run tools/prepare_cortex_"
                "checkpoint.py against the base to refresh it.")
        n_pre = self._n_pre
        z = None
        if n_pre and self.latent_carry_read:
            z = self._latent_z_rows(x)
            if z is not None and z.shape[1] != n_pre:
                raise ValueError(
                    f"carried Z has {z.shape[1]} rows but {n_pre} carried "
                    "columns were spliced; E and Z share the ring pointer and "
                    "must share the row count.")
        own = self._scratch
        if z is None and own is None:
            return x
        self._z_inloop_n += 1
        self._x_read_norm = _row_norm(x)
        if z is not None:
            self._z_row_norm = _row_norm(z)
        if own is not None:
            self._scratch_row_norm = _row_norm(own)
        if self.latent_read_znorm == "rms":
            # BOTH key sets at the same row norm, so the softmax between the
            # carry and the own row is decided on content, not on which one
            # happens to be bigger.  Zero rows stay exactly zero (masked).
            if z is not None:
                z = rescale_rows(z, self.latent_read_znorm_target)
            if own is not None:
                own = rescale_rows(own, self.latent_read_znorm_target)
        mask = self._packed_read_mask(x)
        if own is None:
            delta = self.latent_reader(x, z, read_mask=mask)
        else:
            delta = self.latent_reader(x, z, read_mask=mask, own=own)
        self._z_read_delta_norm = _row_norm(delta)
        return x + delta

    def iter_write(self, x: torch.Tensor,
                   current_step: Optional[int] = None) -> None:
        """Write each position's state into its own M_iter slots, and tape the
        recurrence trajectory for the Z channel.  Called after the core layers,
        i.e. at the end of one loop iteration.

        `current_step` is optional so that a checkpoint carrying an OLDER COPY
        of the modeling file (which calls this with one argument) keeps loading
        instead of dying on a TypeError.  It is not used for the tape -- the
        tape is positional and appends in order -- so nothing silently depends
        on a value an old file cannot supply.
        """
        if self.m_iter is not None:
            B, S, D = x.shape
            if self._iter_buf is None:
                self._iter_buf = x.new_zeros(B * S, self.memory_slots_iter, D)
            self._iter_buf = self.m_iter.write(x.reshape(B * S, 1, D),
                                               self._iter_buf)
        if self.latent_scratch is not None:
            # J3's write, every iteration, NOT detached: the read at t+1 is its
            # within-chunk consumer.  Inside the no-grad prefix this runs under
            # torch.no_grad() like the loop itself, so the state entering the
            # gradient window is detached exactly as x is.
            self._scratch = self.latent_scratch(x, self._scratch)
        self._tape_latent(x)

    # ── the Z channel ──────────────────────────────────────────────────────
    #
    # THE WRITE IS THE TRAJECTORY, NOT THE ENDPOINT, and that is settled on two
    # independent grounds.  Information: the endpoint is what E already carries
    # (post-`ln_f`), so writing s_T into Z would carry the same conclusion twice
    # in two coordinate systems.  Scale: measured fp32 on the B2 checkpoint,
    # ||s_T|| is 28.1x the `trunc_normal_` noise Z substitutes for, while the
    # staggered delta at T=8 -- the trained depth -- is 0.90x it.  The endpoint
    # would need a renorm; the deltas are in distribution as drawn.
    #
    # THE TAPE IS EVERY STEP, AND THE DEPTH RULE SELECTS FROM IT AFTERWARDS.
    # The obvious alternative is to capture only the depths the rule asks for,
    # which needs T up front and therefore another modeling-file hook.  Taping
    # all of them costs T x [B, n_sum, D] -- about 1 MB at T=8, n_sum=16,
    # D=2048 -- because ONLY THE SUMMARY COLUMNS ARE TAPED, not the sequence.
    # In exchange, the slot->depth rule becomes a pure post-hoc selection, so
    # P0.7's answer is a config change and never a modeling-file change.

    def _tape_latent(self, x: torch.Tensor) -> None:
        """Record d_t = s_t - s_{t-1} at the summary columns.

        NOT DETACHED, and that is the whole point.  `latent_states` in the
        modeling file is `x.clone().detach()`, and reusing it here would give a
        gradient-free carry sitting behind a healthy loss curve -- bug class 2
        in a new hat.  The slice taken here is live, so the write path is on the
        loss for every step inside the gradient window.

        Which steps ARE inside it is not a detail: iterate_forward runs the
        first `num_steps_no_grad` iterations under torch.no_grad() and those run
        FIRST, so the trainable region is always the LAST `mean_backprop_depth`
        iterations.  At mr8 (where the P1 cells branch) that is the whole loop;
        at mr32 it is steps 25-32, i.e. exactly the saturated ones, and Z
        becomes a FROZEN FEATURE EXTRACTOR -- the model can learn to USE it but
        never to SHAPE it, which is the mirror of the frozen-READ failure that
        cost x0.90 -> x1.33.  `torch.is_grad_enabled()` is recorded per step so
        that is a REPORTED NUMBER (latent_write_grad_frac) and not a discovery.
        """
        if not self.latent_carry or self.prefix is None or not self._n_sum:
            return
        # The whole state, by reference, for the state encodings.  Only the
        # last call's survives, and that tensor goes on to the coda anyway, so
        # this holds nothing the graph was not already holding.
        self._z_last_x = x
        cur = x[:, -self._n_sum:]
        if self._z_prev is not None:
            self._z_tape.append(cur - self._z_prev)
            # J7: the raw state beside its own delta, in ONE branch.  Appending
            # them separately would let the two tapes drift by one on any config
            # where _z_prev is not seeded by latent_init, and latent_write
            # indexes both with the same depth map.
            self._z_states.append(cur)
            self._z_grad.append(bool(torch.is_grad_enabled()))
        self._z_prev = cur

    def latent_init(self, s0: torch.Tensor,
                    num_steps_no_grad: Optional[int] = None,
                    num_steps_with_grad: Optional[int] = None) -> torch.Tensor:
        """THE Z READ.  Substitute the carried trajectory into `s0`'s carried
        columns, replacing the noise `initialize_state` put there.

        Zero new parameters, nothing zero-initialised, sequence length
        unchanged.  This is the property the whole design rests on: the earlier
        latent buffer failed because its read was a MODULE that had to be
        discovered from an exactly-zero injection (x0.90), and unfreezing that
        read is what B2 measured at x1.33.  Here the read is a substitution into
        a field that already exists and is already consumed -- the carried
        columns are queried by real tokens at positive offsets, and
        `core_block_forward`'s `adapter(cat([x, input_embeds]))` is a pretrained
        consumer of exactly this concatenation, on every one of the T
        iterations.

        Also captures s_0 at the summary columns, so the first taped delta is
        d_1 = s_1 - s_0 and is measured against the state the loop ACTUALLY
        started from (post-substitution), not against the noise that was
        discarded.

        THE E/Z READ ASYMMETRY — MEASURED 2026-09-16, and it is not in any
        earlier design note.  `num_steps_no_grad` is taken so this can be
        reported rather than discovered:

            a SINGLE no-grad step cuts Z's read gradient to EXACTLY zero.

        The reason is structural, not a tuning problem.  E re-enters the loop on
        every iteration through `input_embeds` -- `core_block_forward` does
        `adapter(cat([x, input_embeds]))`, and the carried E columns live in
        `input_embeds` -- so E's read is refreshed inside the gradient window no
        matter how long the no-grad prefix is.  Z enters ONCE, at `s0`, and
        `iterate_forward` runs the no-grad iterations FIRST; anything downstream
        of a `torch.no_grad()` block is detached, so with n >= 1 there is no path
        from the carried Z to the loss at all.  Measured on the real loop: E's
        gate gradient is ~4e-2 at every split, Z's is 6.1e-2 at (0, T) and
        EXACTLY 0.0 at (1, T-1), (2, T-2) and (3, T-3).

        What this costs.  `randomized_iteration_sampler` gives n = 0 exactly when
        the sampled p <= mean_backprop_depth, so at mr8 / depth 8 roughly half of
        training batches carry a Z read gradient and half carry none; at mr32 /
        depth 8, essentially none do.  It CANNOT be configured away -- p has a
        Poisson tail, so no finite mean_backprop_depth makes n = 0 always -- and
        raising mean_backprop_depth only raises the fraction, at the cost of
        graph memory.

        This does not make Z inert: the forward uses the carried Z on EVERY
        batch, so the model still benefits from it, and the write still trains
        on the steps inside the window.  What is reduced is how much gradient
        signal shapes the READ side.  `latent_read_grad_frac` is the number;
        put it in the pre-registration, because it changes what a null result
        for Z means.

        `num_steps_with_grad` is taken only so the LOOP LENGTH T is known
        before the loop runs.  `latent_read_depth='matched'` needs it (the tape
        is being built as the loop goes, so `len(self._z_tape)` at iteration i
        is i, not T), and an older modeling file that does not pass it leaves
        T unknown, which the matched path raises on rather than guessing.
        """
        if num_steps_no_grad is not None and num_steps_with_grad is not None:
            self._z_loop_T = int(num_steps_no_grad) + int(num_steps_with_grad)
        if self.prefix is None:
            return s0
        if self.latent_carry and num_steps_no_grad is not None:
            # WHICH SITE IS BEING COUNTED MATTERS.  At s0 the read is live only
            # when the sampler drew a zero-length no-grad prefix (0.546 at mr8,
            # 0.0152 at mr32).  An in-loop read is live on EVERY batch by
            # construction -- `num_steps_with_grad` is min(s, Poisson(rate)+1)
            # >= 1 always, and `read_into` fires on every one of those steps --
            # so the fraction is 1.0 and that is the whole point of P3.0.  If
            # both sites are on, the read as a whole is live whenever either is.
            # J4 ('embeds') belongs with the in-loop reads, not with s0: its
            # columns sit in `input_embeds`, which `core_block_forward` feeds to
            # `adapter(cat([x, input_embeds]))` on EVERY iteration, so the read
            # is refreshed inside the gradient window however long the no-grad
            # prefix is -- the exact structural reason E's read gradient is
            # ~4e-2 at every split while s0's is 0.0 at any split with n >= 1.
            # Reporting it as dead (0.0, which is what this returned before the
            # branch) would put a false number in J4's pre-registration.
            self._z_read_live = (self.latent_reader is not None
                                 or self.latent_embed is not None
                                 or (self.latent_s0_read
                                     and int(num_steps_no_grad) == 0))
            self._z_read_n += 1
            self._z_read_live_n += int(self._z_read_live)
        if self.latent_carry and self._n_sum:
            # s0 at the summary columns -- the tape's starting point.  Taken
            # before any substitution so that d_1 is a real first step.
            self._z_prev = s0[:, -self._n_sum:]
            # TWO SCALES, TWO UNITS, AND THEY DIFFER BY sqrt(D) = 45.25 AT
            # D=2048.  `_z_s0_scale` is a per-token L2 ROW NORM (what a reader
            # means by "the size of s0"); `_z_s0_rms` is the PER-ELEMENT rms,
            # which is what `normal_(0, std)` in `_null_latent` takes.  RED 11
            # was `diag_s0_sensitivity.py` feeding the first into the second,
            # so every row of its sweep injected 45x the norm it claimed and
            # the flat region looked far narrower than it is.  Both are
            # recorded here, suffixed, so the next consumer has to pick.
            f32 = s0.detach().float()
            self._z_s0_scale = float(f32.flatten(0, -2).norm(dim=-1).mean())
            self._z_s0_rms = float(f32.pow(2).mean().sqrt())
        n_pre = self._n_pre
        if not self.latent_carry or not n_pre:
            return s0

        if not self.latent_s0_read:
            # P3.0: the s0 site is measured dead and this arm reads in-loop.
            # Leave s0 exactly as the model drew it.
            return s0

        head = s0[:, :n_pre]
        # Z's null is FRESH NOISE at s0's own scale -- the model's trained
        # default for these columns, in distribution, identical column count.
        # Contrast E's null, which is zeros: a zero key still scores a
        # mid-range logit and absorbs ~3-5% of the softmax mass, so the E axis
        # of the 2x2 is the confounded one and the Z axis is clean.  The
        # asymmetry is stated in eval_carry_2x2.py and must be stated in the
        # writeup too.  Applied inside _latent_z_rows, which both read sites
        # share.
        z = self._latent_z_rows(head)
        if z is None:
            return s0
        if z.shape[1] != n_pre:
            raise ValueError(
                f"carried Z has {z.shape[1]} rows but {n_pre} carried "
                f"columns were spliced.  E and Z share the ring pointer and "
                f"must share the row count; a mismatch means the two "
                f"channels were merged at different widths.")
        # Rows never written carry exactly zero (see
        # PrefixGatedBuffer._slot_init_block).  A zero column in s0 is NOT
        # the trained default -- the model has only ever seen noise there --
        # so fall back to the noise rather than substituting a dead field.
        # (The in-loop site handles the same rows differently and for a good
        # reason: there they are KEYS, and the fix for a key that should not
        # be attended to is to mask it, not to fill it with noise.)
        unwritten = (z.detach().abs().sum(dim=-1, keepdim=True) == 0)
        if bool(unwritten.any()):
            z = torch.where(unwritten, head, z)
        if self.latent_renorm == "s0":
            z = self._renorm_to(z, head)
        return torch.cat([z, s0[:, n_pre:]], dim=1)

    def _latent_z_rows(self, template: torch.Tensor) -> Optional[torch.Tensor]:
        """The carried Z rows [B, K, D], WITH the ablation null applied.

        ONE function for BOTH read sites, deliberately.  `latent_read_null` is
        the contract `evals/eval_carry_2x2.py` and `evals/eval_influence_
        horizon.py` set to turn Z off, and until P3.0 it lived inside
        `latent_init` because s0 was the only site.  A second site whose reads
        bypassed the null would report "Z off" while feeding the model real Z:
        a confident wrong number, in the exact shape of REDs 8/9/10, firing on
        the very first P3.0 arm.  So the null is applied where Z is FETCHED,
        not where it is used.

        `template` supplies device and dtype only.  THE NULL'S SHAPE COMES FROM
        THE REAL Z, always: the ablation replaces the carry's CONTENT, never
        its geometry, and the two read sites hand in templates of different
        widths (s0's carried columns vs the whole packed x).  Taking the shape
        from the template put a [B, S_packed, D] noise block where [B, K, D]
        was wanted -- caught by gate 9, which is the test written for exactly
        this class of mistake.

        Returns None when there is nothing carried yet.
        """
        if self.prefix is None or not self.latent_carry:
            return None
        _, z = self.prefix.split_channels(self._carried_state())
        if z is None:
            return None
        z = z.to(device=template.device, dtype=template.dtype)
        null = getattr(self, "latent_read_null", None)
        if null is not None and (null[0] if isinstance(null, (tuple, list))
                                 else str(null)) == "off":
            # NO READ AT ALL: the same path chunk 1 takes when nothing is
            # carried (both sites return their input unchanged on None).  The
            # tier 1.5 read-out's "no-read" baseline -- zeros would be masked
            # out by written_row_mask at read_into but would reach s0 as a
            # state the model has never seen, so the null is None, not zeros.
            return None
        if null is not None and (null[0] if isinstance(null, (tuple, list))
                                 else str(null)) == "donor":
            # ANOTHER DOCUMENT'S Z -- the content control, and the only null
            # that differs from the real Z in content alone (noise differs in
            # coherence too; p30 S5).  The caller supplies the donor's carried
            # rows for THIS chunk index.  Same shape or it is not a swap.
            dz = null[1] if len(null) > 1 else None
            if dz is None:
                return None
            dz = dz.to(device=template.device, dtype=template.dtype)
            if dz.shape != z.shape:
                raise ValueError(
                    f"donor Z is {tuple(dz.shape)} but this document's carried "
                    f"Z is {tuple(z.shape)}.  A donor must come from the same "
                    "chunk index of a row chunked the same way.")
            return dz
        if null is not None:
            z = self._null_latent(null, z)
        elif self.latent_read_scramble:
            # TIER 1.5's CAPACITY CONTROL, and it belongs on the READ side
            # only.  Rolling the batch gives every sequence another document's
            # carried trajectory: same shape, same scale, same statistics, same
            # number of parameters reading it -- differing ONLY in whether the
            # content corresponds to this document's own previous chunk.  That
            # is the comparison p30 S5 fixes as the treatment-vs-control pair,
            # and it is what separates "the read module buys capacity or
            # register" from "the read module buys CONTENT".
            #
            # Rolled here, in the read fetch, so the WRITE is untouched: the
            # buffer still receives this document's own trajectory and the two
            # arms differ in exactly one thing.
            if z.shape[0] < 2:
                raise ValueError(
                    "latent_read_scramble needs batch >= 2 -- a roll of a "
                    "single row returns that same row, so the control arm "
                    "would silently BE the treatment arm and the two would "
                    "differ by nothing.  Raise per_device_bs or lower "
                    "accumulation.")
            z = torch.roll(z, shifts=1, dims=0)
        elif self.latent_read_scramble_p > 0.0 and self.training:
            # J6 `mix`: the same roll on a Bernoulli(p) SUBSET of the rows.
            #
            # TRAINING ONLY, and the guard is `self.training` rather than a
            # flag the eval has to remember to clear.  Every read-out cell
            # reaches this function with `latent_read_null` set and returns
            # above; the OPERATING cell (E1Z1) sets no null and would fall
            # through to here, so an un-gated mix would silently score the
            # treatment limb on mixed Z and report it as the arm's own number.
            #
            # PER ROW, not per batch: both conditions then appear in every
            # micro-batch, so the gradient that says "own Z pays, donor Z does
            # not" is present in each step rather than alternating between
            # steps.  Rows are drawn from the global RNG, so the draw is
            # reproducible under the run's seed and shared with
            # random_segments' convention.
            if z.shape[0] < 2:
                raise ValueError(
                    "latent_read_scramble_p needs batch >= 2 -- a roll of a "
                    "single row returns that same row, so the mixed limb would "
                    "silently BE the control.  Raise per_device_bs or lower "
                    "accumulation.")
            rolled = torch.roll(z, shifts=1, dims=0)
            take = (torch.rand(z.shape[0], device=z.device)
                    < self.latent_read_scramble_p)
            self._z_mixed_rows += int(take.sum().item())
            self._z_mix_rows += int(take.numel())
            z = torch.where(take.view(-1, *([1] * (z.dim() - 1))), rolled, z)
        return z

    def _packed_read_mask(self, x: torch.Tensor) -> Optional[torch.Tensor]:
        """`_cross_read_mask` lifted onto the PACKED layout -> [B, S_packed, 1].

        `begin()` builds the EOS masks from the REAL sequence length, before
        `prefix_pack` prepends the n_pre carried columns and appends the n_sum
        summary slots, so the stored mask is short by n_pre + n_sum and cannot
        be applied to `read_into`'s x as it stands.  Nothing caught this before
        because every `read_into` branch is dead in prefix mode.

        The two added blocks get the only values consistent with what the mask
        MEANS ("this position is past the first EOS, so it belongs to a new
        document and must not read the previous one's carry"):

        * carried columns -> 1.  They sit BEFORE every real token, so they are
          before the first EOS by construction.  They are also the previous
          document's own carry, which is the thing they would be reading.
        * summary slots -> the mask's LAST token value.  They trail every real
          token, so if the chunk contains an EOS at all they are past it.
        """
        crm = self._cross_read_mask
        if crm is None:
            return None
        n_pre, n_sum = self._n_carry_cols, self._n_sum
        if crm.shape[1] + n_pre + n_sum != x.shape[1]:
            raise ValueError(
                f"EOS read mask is {crm.shape[1]} long and the packed sequence "
                f"is {x.shape[1]} with n_pre={n_pre}, n_sum={n_sum}; these must "
                "add up.  The mask is built in begin() from the real sequence "
                "length and lifted here, so a mismatch means prefix_pack and "
                "begin() disagree about the layout.")
        parts = [crm.new_ones(crm.shape[0], n_pre, 1), crm]
        if n_sum:
            parts.append(crm[:, -1:].expand(-1, n_sum, -1))
        return torch.cat(parts, dim=1)

    def latent_read_rows(self, T_loop: int, K: int,
                         current_step: int) -> Optional[list]:
        """Which carried rows `latent_read_depth='matched'` reads at this step.

        Iteration i consumes s_i and produces s_{i+1}, so the delta it is the
        counterpart of is d_{i+1} -- the depth map's k = current_step + 1.

        Row -> depth comes from the WRITE convention and is not re-derived
        here: `latent_write` gives write-vector j the depth `latent_depth_map`
        assigns it, and under route='ring' chunk c writes vector j to row
        (cW + j) mod K, so row r always holds write-index r mod W
        (`PrefixGatedBuffer.depth_rows`).  Accum appends W rows at a time into
        a block whose length is a multiple of W, so the same congruence holds.
        Returns [] when no row carries this depth -- a real state, not an
        error, and one the caller must inject exactly zero for.
        """
        W = self.prefix.n_vec
        depths = self.latent_depth_map(T_loop, W)
        want = int(current_step) + 1
        return [r for r in range(K) if depths[r % W] == want]

    def _null_latent(self, null, head: torch.Tensor) -> torch.Tensor:
        """Z's ablation null.  `latent_read_null` is the contract
        evals/eval_carry_2x2.py sets: ("noise", std, seed)."""
        kind = null[0] if isinstance(null, (tuple, list)) else str(null)
        if kind not in ("noise", "noise_matched"):
            raise ValueError(
                f"latent_read_null kind must be 'noise', 'noise_matched' or "
                f"'off' (handled in _latent_z_rows); "
                f"got {kind!r}.  Zeros are E's null and the wrong one for Z -- "
                "a zeroed latent field is not a state the model has ever seen, "
                "while noise is its own trained default for these columns.")
        std = float(null[1]) if len(null) > 1 and null[1] is not None else 0.02
        seed = int(null[2]) if len(null) > 2 else 0
        g = torch.Generator(device="cpu").manual_seed(seed)
        n = torch.empty(head.shape, dtype=torch.float32).normal_(
            0.0, std, generator=g)
        # GENERATED ON CPU (so the seed gives the same draw on any device),
        # THEN MOVED ONCE, HERE.  Everything after this line is on `head`'s
        # device and in fp32.  The first version of the matched branch below
        # multiplied the CPU tensor by a CUDA `ref` and every cell of job
        # 13425548 died on "Expected all tensors to be on the same device".
        # The unit suite could not see it: run_tests.sbatch requests NO GPU on
        # purpose, so every tensor in it is already on the CPU.
        n = n.to(device=head.device)
        if kind == "noise_matched":
            # ROW-NORM MATCHED TO THE FIELD IT REPLACES, which a fixed std is
            # NOT.  At D=2048 a per-element std of 0.02 is a row of norm 0.905,
            # against ||Z row|| ~ 4.3 on both P1 arms -- 4.8x apart.  Job
            # 13420851 reported that gap as a "content effect at init" of 0.27
            # nats when it was almost entirely magnitude, which is the same
            # class of error as RED 11: a label claiming something the code
            # does not do.  A content control has to differ from the real thing
            # in CONTENT ONLY.
            #
            # `head` here is the real Z (see _latent_z_rows), so the match is
            # exact and PER ROW rather than on the mean -- the ring's rows are
            # written at different chunk ages and their norms are not equal.
            ref = head.detach().float().norm(dim=-1, keepdim=True)
            n = n * (ref / n.norm(dim=-1, keepdim=True).clamp_min(1e-12))
        return n.to(dtype=head.dtype)

    @staticmethod
    def _renorm_to(z: torch.Tensor, ref: torch.Tensor) -> torch.Tensor:
        """Rescale each Z row to the per-row norm of the field it replaces.

        NOT THE DEFAULT, on a measurement: at T=8 the staggered delta is already
        0.90x the noise, so the substitution is in distribution as drawn and a
        renorm would be a parameter-free transform applied for no reason.  It
        exists because the ratio is strongly depth-dependent (23.8x at t=1, 0.06x
        at t=32), so a write rule that lands in the saturated tail -- or a model
        run far outside the depth it trained at -- would need it.  Decide it with
        evals/diag_depth_band.py, do not leave it to taste.
        """
        zn = z.float().norm(dim=-1, keepdim=True).clamp_min(1e-12)
        rn = ref.detach().float().norm(dim=-1, keepdim=True)
        return (z.float() * (rn / zn)).to(z.dtype)

    def latent_write(self) -> Optional[torch.Tensor]:
        """Harvest the tape into one [B, n_vec, D] write, one depth per slot.

        The n_vec slots are COLUMNS of a single forward, each with its own full
        trajectory, so this is an n_vec x (T-1) grid and exactly one cell per
        row is taken: slot j contributes column j of the delta at depth k_j.  A
        depth that two slots share is therefore TWO INDEPENDENT VIEWS of it --
        different sequence columns, different trajectories -- and not a
        duplicate, which is why sampling an 8-wide band with 16 slots is the
        design and not a waste.

        Staggered, not uniform.  Uniform depth would give semantically identical
        (E_j, Z_j) pairs but sample one depth and turn the depth-slice ablation
        into a BETWEEN-run comparison (several training runs instead of one).
        Staggered buys the depth axis from 16 rows and keeps the ablation
        WITHIN-run; under the ring, write vector j always lands at rows
        congruent to j (mod W), so the convention is stable and addressable.
        """
        if not self.latent_carry or self.prefix is None:
            return None
        if not self._z_tape:
            raise RuntimeError(
                "latent_carry is on but the trajectory tape is EMPTY: "
                "iter_write never fired, so the checkpoint's copy of the "
                "modeling file predates the Z hooks and this run would train a "
                "dual-channel buffer whose Z half is never written.  Re-run "
                "tools/prepare_cortex_checkpoint.py against the base.  (Same "
                "silent class as the prefix_pack failure that ran 9 hours with "
                "no cross-segment memory.)")
        # The tape holds T deltas: d_1 = s_1 - s_0 (s_0 captured by latent_init)
        # through d_T.  The depth map is asked for the LOOP LENGTH and clamps to
        # T-1, so d_T is deliberately never selected -- that is the rule as
        # written down (rule B is specified as k_j = round(f_j * (T-1))), and
        # matching the specification beats reclaiming one delta at the saturated
        # end of the trajectory, which is the end P0.1 says carries least.
        if self.latent_encoding == "staggered_state":
            return self._latent_staggered_write(self._z_states)
        if self.latent_encoding != "delta":
            return self._latent_state_write()
        return self._latent_staggered_write(self._z_tape)

    def _latent_staggered_write(self, tape: list) -> torch.Tensor:
        """One depth per slot, out of `tape`.  Shared by 'delta' and J7's
        'staggered_state' so the two encodings cannot drift apart in the slot ->
        depth convention -- the thing the ring's row map depends on.

        The only difference between them is WHICH tape is passed: differences
        (d_k) or raw states (s_k).  Everything else -- the depth map, the clamp,
        the column-j selection, the row congruence under the ring -- is the same
        code, which is the point.
        """
        T_loop = len(tape)
        W = self.prefix.n_vec
        depths = self.latent_depth_map(T_loop, W)
        drawn, rows = [], []
        for j, k in enumerate(depths):
            k_c = min(max(k, 1), T_loop)
            drawn.append(k_c)
            rows.append(tape[k_c - 1][:, j:j + 1])
        # REPORTED, not assumed.  `latent_depth_{rule,lo,hi}` rode in J4's and
        # J5's configs doing nothing, because `endpoint` short-circuited before
        # any of this ran and no number said so.  This is the number that says
        # so: one distinct depth means the stagger collapsed (a short loop
        # clamped the band to a point) and the limb IS a single-depth write.
        self._z_depths_used = sorted(set(drawn))
        return torch.cat(rows, dim=1)

    def _latent_state_write(self) -> torch.Tensor:
        """The state encodings: [B, W, D] from the FINAL loop state.

        'endpoint'  s_T at the W summary columns -- the pre-coda twin of E, so
                    expect it to be largely redundant with E (Step 0's D2
                    measures exactly that).
        'tokens'    s_T at the last W * latent_tok_pool real-token columns,
                    mean-pooled in consecutive groups to W rows.  Packed layout
                    is [carry | tokens | summary], so the real tokens end at
                    -n_sum.
        'scratch'   J3: the same positions and pooling as 'tokens', taken from
                    the scratchpad m_T instead of s_T.

        Live (not detached): the last iteration is always inside the gradient
        window, so this write is on the loss for every training batch.
        """
        x = self._z_last_x
        if self.latent_encoding == "scratch":
            # J3: the scratchpad the last iteration wrote, at the same
            # positions and pooling as 'tokens' -- one variable changed.
            x = self._scratch
        if x is None:
            raise RuntimeError(
                "latent_encoding is a state encoding but the final loop state "
                "was never recorded: iter_write did not fire.  Same cause as "
                "the empty-tape error above -- a stale modeling file.")
        W, n_sum = self.prefix.n_vec, self._n_sum
        n_pre = self._n_carry_cols          # E's block AND J4's Z block
        if n_sum != W:
            raise RuntimeError(
                f"{n_sum} summary columns but the buffer writes {W}; the packed "
                "layout does not match the buffer.")
        if self.latent_encoding == "endpoint":
            return x[:, -n_sum:]
        B, S_packed, D = x.shape
        L = W * self.latent_tok_pool
        n_real = S_packed - n_pre - n_sum
        if L > n_real:
            raise ValueError(
                f"latent_encoding='tokens' pools the last {L} real tokens "
                f"(W={W} x latent_tok_pool={self.latent_tok_pool}) but this "
                f"chunk has only {n_real}.  Lower latent_tok_pool or lengthen "
                "the chunk.")
        end = S_packed - n_sum
        return x[:, end - L:end].reshape(B, W, self.latent_tok_pool, D).mean(dim=2)

    def latent_depth_map(self, T: int, n_slots: int) -> list:
        """slot -> loop depth.  The two rules P0.7 exists to choose between.

        Mirrors evals/diag_depth_band.slot_depth_map; that file is the probe and
        this is the consumer, and the two are checked against each other in
        tests/test_latent_carry.py rather than trusted to stay in step.
        """
        lo, hi = self.latent_depth_lo, self.latent_depth_hi
        if T < 2:
            return [1] * n_slots
        if self.latent_depth_rule == "absolute":
            hi_c = min(hi, T - 1)
            lo_c = min(lo, hi_c)
            span = hi_c - lo_c + 1
            return [lo_c + (j % span) for j in range(n_slots)]
        f_lo = lo / max(hi, 1)
        return [max(1, min(T - 1, round((f_lo + (1.0 - f_lo)
                                         * j / max(n_slots - 1, 1)) * (T - 1))))
                for j in range(n_slots)]

    @property
    def latent_read_grad_frac(self) -> float:
        """Share of forwards SO FAR whose Z read had any gradient path at all.

        Counted across forwards rather than reset per call, because the quantity
        that matters is a training-run average: on a given batch the read is
        either fully live or fully dead (see latent_init), and it is the mix
        over batches that decides how much signal the read side gets.

        Reads 0.0 before any forward with a known split -- the modeling file has
        to pass `num_steps_no_grad`, so an old snapshot reports 0.0 rather than a
        wrong number.  `latent_read_measured` says which.
        """
        if not self._z_read_n:
            return 0.0
        return self._z_read_live_n / self._z_read_n

    @property
    def latent_read_measured(self) -> bool:
        """False when the modeling file never told us the split, so
        latent_read_grad_frac's 0.0 means 'unknown' and not 'dead'."""
        return self._z_read_n > 0

    @property
    def latent_mix_frac(self) -> float:
        """Share of offered rows whose carried Z was actually rolled (J6 `mix`).

        The MEASURED rate, not the configured one.  `latent_read_scramble_p`
        is a request; this is what the run did.  Reads 0.0 on every other
        limb, which is the same value a limb whose flag never reached the
        model config would report -- so the smoke gate checks this against the
        configured p rather than checking that the flag was passed.
        """
        if not self._z_mix_rows:
            return 0.0
        return self._z_mixed_rows / self._z_mix_rows

    @property
    def latent_write_grad_frac(self) -> float:
        """Share of the taped steps that were inside the gradient window.

        0.0 means Z is a frozen feature extractor for this batch.  That is a
        legitimate configuration -- at mr32 it is unavoidable without raising
        mean_backprop_depth -- but it changes what a null result for Z MEANS,
        so it belongs in the pre-registration and in the training log, not in a
        post-hoc explanation.
        """
        if not self._z_grad:
            return 0.0
        if self.latent_encoding == "staggered_state":
            # J7.  PER SLOT, not per tape entry, and this is a silent-wrong-
            # number site: the last-step shortcut below would report 1.0 -- the
            # last iteration is always trainable -- on a write whose 16 slots
            # draw depths 2..9, which at mr8 land in the no-grad PREFIX on a
            # substantial share of batches (the sampler draws num_steps_no_grad
            # up to 18 against a tape that reaches 26).  Measured on J6's ctrl
            # diag, an absolute 2..9 band over 16 slots is fully trainable on
            # 46/80 records, ENTIRELY frozen on 11/80, and 0.762 of slots on
            # average.  A gate that read 1.0 here would hide that.
            T_loop = len(self._z_grad)
            depths = self.latent_depth_map(T_loop, self.prefix.n_vec)
            live = sum(1 for k in depths
                       if self._z_grad[min(max(k, 1), T_loop) - 1])
            return live / len(depths)
        if self.latent_encoding != "delta":
            # A state encoding is written from the LAST step only, so the share
            # of the whole tape would understate it at any no-grad prefix.
            return 1.0 if self._z_grad[-1] else 0.0
        return sum(1 for g in self._z_grad if g) / len(self._z_grad)

    # ── hook called in forward() after iterate_forward ──────────────────────
    def cross_write(self, h_T: torch.Tensor) -> Optional[torch.Tensor]:
        """Write h_T into M_cross / DirectCCoT / AccumCCoT.  Returns the new
        buffer (to be carried into the next segment) or None when no
        cross-state is active."""
        B, S, D = h_T.shape
        new_m_cross: Optional[torch.Tensor] = None

        if self.accum is not None:
            # Accumulation changes the state's slot dim, so the generic
            # apply_write_reset/apply_valid_write (which assume old and new
            # buffers share a shape) don't apply — equivalent per-lane
            # semantics inline: reset lanes zero their OLD rows (the ended
            # document's vectors carry nothing; rows can't be dropped
            # per-lane without ragged shapes), invalid-write lanes zero the
            # NEWLY appended rows (empty open suffix → nothing to carry).
            state = self._cross_buf
            if state is not None and self._write_reset is not None:
                keep = (~self._write_reset).view(B, 1, 1).to(state.dtype)
                state = state * keep
            new_vecs = self.accum.extract(h_T, self._pool_mask)
            if self._valid_write is not None:
                new_vecs = new_vecs * self._valid_write.view(B, 1, 1).to(new_vecs.dtype)
            return self.accum.append(state, new_vecs)

        if self.m_cross is not None:
            h_T_w = self.h_T_proj(h_T) if self.h_T_proj is not None else h_T
            if self._cross_buf is None:
                write_in = h_T.new_zeros(B, self.memory_slots, D)
            elif self._write_reset is not None:
                write_in = apply_write_reset(self._cross_buf, self._write_reset)
            else:
                write_in = self._cross_buf
            new_m_cross = self.m_cross.write(h_T_w, write_in, self._pool_mask)
        elif self.ccot_direct is not None:
            new_m_cross = self.ccot_direct.write(h_T, self._pool_mask)

        if new_m_cross is not None and self._valid_write is not None:
            new_m_cross = apply_valid_write(new_m_cross, self._valid_write)
        return new_m_cross


def _unwrap_for_reset(model):
    """Reach the real module through DDP / torch.compile wrappers."""
    m = model
    if hasattr(m, "module"):
        m = m.module
    if hasattr(m, "_orig_mod"):
        m = m._orig_mod
    return m


def set_keep_only_trainable(model) -> int:
    """cortex.v2_keep_only: freeze everything but the learned eviction's keep net.
    -> number of trainable parameters (tensors)."""
    n = 0
    for name, p in _unwrap_for_reset(model).named_parameters():
        want = ".keep_net." in name
        p.requires_grad_(want)
        n += int(want)
    if not n:
        raise ValueError("v2_keep_only found no keep_net parameter: the whole model is frozen")
    return n


def set_read_only_trainable(model) -> tuple:
    """P3.0 tier 1.5: freeze EVERYTHING except the in-loop read module.

    Returns (n_trainable, n_frozen).

    NOT `set_loop_trainable(False)`, which is the opposite end of the model:
    that freezes adapter + core_block and leaves memory, coda, embeddings and
    norms TRAINING.  The oracle probe needs the reverse -- only
    `cortex.latent_reader` may move -- so that nothing else can absorb,
    launder or fight the signal.  If the buffer, the gates or the coda were
    free, a win could come from them and the arm would answer a different
    question than the one it was run to answer.

    The name match is on the module path, not a substring of a parameter name:
    `latent_reader` is a submodule of the graft, so every parameter under it
    starts with the same prefix and nothing else does.
    """
    target = _unwrap_for_reset(model)
    cortex = getattr(target, "cortex", None)
    if cortex is None or getattr(cortex, "latent_reader", None) is None:
        raise ValueError(
            "train_read_only needs an in-loop read module: pass "
            "--cortex.latent_read xattn|refresh.  Freezing everything with "
            "nothing left trainable would run a cell whose loss cannot move "
            "and report it as a null.")
    n_train = n_frozen = 0
    for name, p in target.named_parameters():
        want = ".latent_reader." in ("." + name)
        p.requires_grad_(want)
        n_train += int(want)
        n_frozen += int(not want)
    if not n_train:
        raise ValueError(
            "train_read_only matched ZERO parameters under cortex."
            "latent_reader.  The module exists but its parameters are named "
            "something this filter does not see -- fix the filter, do not run "
            "a cell with a frozen model.")
    return n_train, n_frozen


def reset_cortex_graft_init(model, log=None):
    """Undo post_init's clobbering of the cortex graft's initialization, on the
    live model after from_pretrained.

    LIVES HERE, NOT IN train.py (moved 2026-09-16).  Every consumer that builds
    the graft with from_pretrained needs it, not just the trainer:
    tools/smoke_prefix_real.py was running the buffer with post_init's values --
    measured at forget_bias = -2.2e12, i.e. fg identically ZERO, a gate that
    forgets everything on every write -- while asserting that the gate behaved
    like the run's.  It could not import train.py to fix that (train.py needs
    wandb and the smoke runs on a login node), and a second copy of this logic
    would drift.  train.py keeps a thin wrapper that supplies its rank-0 guard.

    `log` is a print-like callable or None (silent); train.py passes print only
    on rank 0.

    RavenForCausalLM.__init__ builds CortexMemory (designed inits so the memory
    read is a no-op and step-0 == the base model) and THEN calls post_init().
    HF's _init_weights treats every cortex tensor as a freshly-'missing' key (the
    "newly initialized: ['cortex.h_T_proj.weight', 'cortex.m_cross.cand_ln1.bias',
    ...]" load warning) and re-initializes it with the raven DEPTH-SCALED scheme.
    The graft modules have no valid layer index, so that scheme hands them an
    effectively-infinite std -> NON-FINITE weights.  That is the confirmed
    forward-nan source, and it hits EVERY cortex op in turn (localizer found
    h_T_proj first, then m_cross.cand_ln1, ...), so restoring hand-picked tensors
    is whack-a-mole.  Instead reset the WHOLE cortex subtree:
      (1) every submodule back to its nn default (Linear->kaiming, LayerNorm->
          weight 1/bias 0) — finite, in place, dtype/device preserved;
      (2) re-apply the few explicit designed inits the graft sets by hand.
    Mirrors cortex_graft.CortexMemory + cortex_memory.buffers; skipped on
    --resume (a resumed ckpt carries trained, not fresh, cortex weights).

    LoRA (cortex_lora) MUST be re-initialized here too — the original "bare
    Parameters _init_weights never touches, B stays 0" analysis was WRONG under
    the meta-device from_pretrained path: the skeleton is built on meta (the
    __init__ kaiming/zeros are no-ops), missing keys are materialized via
    to_empty() = UNINITIALIZED memory, and _init_weights skips ParameterDicts —
    so A/B keep whatever bytes the allocator hands them.  Driver-zeroed fresh
    pages make MOST tensors read as zeros; recycled blocks carry ~1e19 garbage,
    with run-to-run membership.  Root cause of the entire rung1b failure family:
    garbage in an A row -> finite grad_B ~1e19 -> inf fp32 grad-norm every step
    (healthy forward, B~0); garbage in a B -> forward nan from step 1.  Note the
    non-finite sweep below can NOT catch this — the garbage is FINITE."""
    unwrapped = _unwrap_for_reset(model)
    lora = getattr(unwrapped, "cortex_lora", None)
    if lora is not None:
        for A in lora.A.values():
            torch.nn.init.kaiming_uniform_(A, a=math.sqrt(5))
        for B in lora.B.values():
            torch.nn.init.zeros_(B)
        if log is not None:
            log(f"[cortex] re-initialized {len(lora.A)} LoRA A/B pairs "
                  f"(A~kaiming, B=0) — undo to_empty() garbage from the "
                  f"meta-device load path")
    cortex = getattr(unwrapped, "cortex", None)
    if cortex is None:
        return
    # (1) undo the non-finite clobber: nn defaults for every submodule.
    n_reset = 0
    for m in cortex.modules():
        if m is not cortex and callable(getattr(m, "reset_parameters", None)):
            m.reset_parameters(); n_reset += 1
    # (2) re-apply the graft's explicit designed inits (mirror the source).
    def _read_init(w, tag):
        torch.nn.init.zeros_(w)
        return f"{tag}=0"
    fixed = []
    if getattr(cortex, "h_T_proj", None) is not None:
        torch.nn.init.eye_(cortex.h_T_proj.weight); fixed.append("h_T_proj=eye")
    for buf_name in ("m_cross", "m_iter"):          # LSTMBuffer / GatedAccumBuffer
        buf = getattr(cortex, buf_name, None)
        if buf is None:
            continue
        read_tag = _read_init(buf.out_proj.weight, "out_proj")  # memory read
        if hasattr(buf, "slot_emb"):                # LSTMBuffer
            torch.nn.init.normal_(buf.slot_emb, std=0.02)
            emb_tag = "slot_emb~N"
        else:                                       # GatedAccumBuffer (vec_emb queries)
            torch.nn.init.normal_(buf.vec_emb, std=0.02)
            emb_tag = "vec_emb~N"
        torch.nn.init.ones_(buf.forget_bias)                  # LM2 §3.3 forget bias +1
        torch.nn.init.zeros_(buf.input_bias)
        fixed.append(f"{buf_name}.[{read_tag},{emb_tag},forget_bias=1,input_bias=0]")
    ccot = getattr(cortex, "ccot_direct", None)                # DirectCCoT (K=0)
    if ccot is not None:
        torch.nn.init.eye_(ccot.state_proj.weight); fixed.append("ccot.state_proj=eye")
        fixed.append("ccot." + _read_init(ccot.in_proj.weight, "in_proj"))
    acc = getattr(cortex, "accum", None)                       # AccumCCoT
    if acc is not None:
        torch.nn.init.normal_(acc.vec_emb, std=0.02)
        fixed.append("accum.[vec_emb~N," + _read_init(acc.out_proj.weight, "out_proj") + "]")
    pre = getattr(cortex, "prefix", None)          # PrefixAccum / PrefixGated
    if pre is not None:
        # summary_emb here is a FINITE placeholder only — it is re-seeded from
        # wte[eos] on the first forward (see the modeling file).  This function
        # runs on fresh builds ONLY (caller guards on resume_path is None), so
        # clearing summary_seeded is both safe and necessary: the base graft dir
        # carries no cortex tensors, and a bool buffer materialised from meta
        # can come back as garbage -> read True -> seeding silently skipped.
        torch.nn.init.normal_(pre.summary_emb, std=0.02)
        pre.summary_seeded.fill_(False)
        tags = ["summary_emb~N(reseeded from wte on first forward)"]
        if hasattr(pre, "apply_gate_init"):                    # PrefixGatedBuffer
            # Step (1) above called reset_parameters() on gate_proj_in/mem,
            # which puts KAIMING weights back into both projections -- silently
            # discarding gate_init="zero" and leaving millions of untrained
            # parameters making per-channel keep/drop decisions at step 0.  The
            # buffer owns its designed init; re-apply it here.
            pre.apply_gate_init()
            tags += ["forget_bias=1", "input_bias=0",
                     f"gate_init={pre.gate_init}"]
            if getattr(pre, "carries_latent", False):
                # apply_gate_init covers the Z gate too -- step (1) above called
                # reset_parameters() on gate_proj_in_z/mem_z exactly as it does
                # on the E pair, so BOTH need re-zeroing.  Tagged separately
                # because "the gate was re-initialised" and "both gates were
                # re-initialised" are different claims in a run log.
                tags += ["forget_bias_z=1", "input_bias_z=0",
                         f"gate_init_z={pre.gate_init}"]
            if hasattr(pre, "slot_init"):                      # gate_fill=init
                torch.nn.init.normal_(pre.slot_init, std=0.02)
                tags += ["slot_init~N(reseeded from wte on first forward)"]
        elif hasattr(pre, "forget_bias"):                      # legacy gated shape
            torch.nn.init.ones_(pre.forget_bias)               # LM2 3.3 forget bias +1
            torch.nn.init.zeros_(pre.input_bias)
            tags += ["forget_bias=1", "input_bias=0"]
        fixed.append("prefix.[" + ",".join(tags) + "]")
    # The in-loop Z read (P3.0).  Step (1) above put KAIMING into q/k/v/out --
    # the same thing it does to the ring's gate projections -- so the module's
    # designed init has to be re-applied here or the arm runs an init nobody
    # chose.  The module owns it; this only calls the hook.
    reader = getattr(cortex, "latent_reader", None)
    if reader is not None:
        fixed += apply_latent_read_init(reader)
    # J3's scratchpad write: step (1) put kaiming into both gate projections,
    # which would replace the designed constant EMA with millions of untrained
    # per-channel keep/drop decisions -- the ring's gate_init story again.
    scratch = getattr(cortex, "latent_scratch", None)
    if scratch is not None:
        fixed += scratch.apply_designed_init()
    # J4's read projection: step (1) put KAIMING where an IDENTITY belongs,
    # which is not a no-op but a random rotation of Z at the right scale -- a
    # control arm wearing the treatment's name, and invisible in the loss.
    embed = getattr(cortex, "latent_embed", None)
    if embed is not None:
        fixed += embed.apply_designed_init()
        # J7: apply_designed_init resets VALUES, not requires_grad, and this
        # function runs after the graft is built -- but re-assert anyway, so
        # that a frozen arm cannot be silently un-frozen by any future reset
        # path.  An arm that trained its projection while its config said
        # frozen is a control wearing the treatment's name.
        if getattr(cortex, "latent_embed_frozen", False):
            for _p in embed.parameters():
                _p.requires_grad_(False)
            fixed += ["latent_embed.[FROZEN at identity]"]
    # (3) insurance: nothing in cortex should be non-finite now — warn loudly if
    #     some module lacked reset_parameters and slipped through.
    bad = [n for n, p in cortex.named_parameters() if not torch.isfinite(p).all()]
    if log is not None:
        log(f"[cortex] reset {n_reset} cortex submodules to nn defaults + "
              f"re-applied designed inits {fixed} (undo post_init clobber)")
        if bad:
            log(f"[cortex] WARNING: {len(bad)} cortex params STILL non-finite "
                  f"after reset (no reset_parameters?): {bad[:12]}")
