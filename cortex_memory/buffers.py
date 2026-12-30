"""
Cortex memory buffers -- base-model-agnostic, pure torch.

These modules know nothing about the host model: they operate on [B, S, D]
hidden states and [B, K, D] buffers.  They are grafted into RavenForCausalLM
via cortex_graft.py and gated behind config flags (default off).

THE LIVE SURFACE (what a new run may select):

  _PrefixBufferBase  -- shared summary-token machinery
  PrefixAccumBuffer  -- AutoCompressor-faithful append (accumulate_summary)
  PrefixGatedBuffer  -- the same write with an LM2-style gate at constant
                        width, and (P1.0, 2026-09-16) writes-per-chunk
                        decoupled from that width via n_slots/route

Subclasses differ only in `merge` -- and, for the gated buffer at
n_slots == n_vec, in nothing else at all, which is what makes append-vs-gated
a controlled comparison.  Widening n_slots past n_vec adds a routing stage;
that is a second variable, so an A/B on the merge rule must not move both at
once.  `PrefixGatedBuffer.geometry()` reports what a configuration costs.

THE LEGACY SURFACE lives in `legacy.py` -- LSTMBuffer, DirectCCoT, AccumCCoT,
GatedAccumBuffer.  They are re-exported below so existing imports keep working,
but they are load-path only: `train.py` refuses to start a new run on them, and
they cannot be deleted without orphaning every Track-A and B1 checkpoint.  See
legacy.py's docstring before touching them.
"""
from __future__ import annotations

import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Legacy buffers, quarantined to legacy.py on 2026-09-14.  Re-exported so that
# every existing `from cortex_memory.buffers import ...` keeps working -- the
# graft's load path for Track-A / B1 checkpoints depends on these names.
from .keep_policy import KeepNet, contested, novelty
from .legacy import (  # noqa: F401
    LSTMBuffer,
    DirectCCoT,
    AccumCCoT,
    GatedAccumBuffer,
    _extract_summary_vectors,
)


# ---------------------------------------------------------------------------
# AutoCompressor-faithful prefix buffers
# (supersede AccumCCoT / GatedAccumBuffer; those two stay only so the Track-A
#  and B1 arms remain reproducible — new runs should not select them)
# ---------------------------------------------------------------------------
#
# WHY THESE EXIST
# ---------------
# The B1 co-training round measured carry = -0.0128 nats (z = -9.3): carrying
# the buffer made the model WORSE than zeroing it.  Reading
# AutoCompressors-main/auto_compressor.py against our implementation turned up
# four divergences from the published, working design.  Each is fixed here.
#
#   1. THE READ PATH.  AutoCompressor PREPENDS its summary vectors to the next
#      segment's input embeddings (auto_compressor.py:85) — they are consumed
#      by the model's OWN pretrained self-attention at every layer.  There is
#      no read module.  We used a separate cross-attention block with a
#      zero-init out_proj injected inside the recurrent loop, so the entire
#      communication channel had to be discovered from nothing.  These buffers
#      have NO read path: the modeling file prepends `state` to input_embeds
#      and the base model's own attention does the reading.
#
#   2. THE WRITE PATH.  AutoCompressor APPENDS learned summary-token embeddings
#      to the segment and takes their output hidden states
#      (auto_compressor.py:123) — the summary is written by the model's own
#      full-depth forward.  We used a bolt-on extraction cross-attention.  Here
#      `summary_emb` is appended to the input by the modeling file and the
#      resulting post-ln_f hidden states ARE the new vectors.
#
#   3. NO tanh(LayerNorm(.)) BOUNDING.  Our extraction ended in
#      tanh(vec_ln(attended + vec_emb)), pinning the write norm by
#      construction — the 2026-08-02 buffer diag measured write-norm variation
#      across samples at 0.23% of the mean, the flattest of any arm run.
#      AutoCompressor applies no bounding: its summary vectors are raw hidden
#      states living in the same space as token embeddings, which is exactly
#      what feeding them back as input embeddings requires.
#
#   4. INITIALISATION.  AutoCompressor seeds every summary embedding with the
#      EOS token embedding (auto_compressor.py:49) — a real, in-distribution
#      vector the pretrained model already knows how to process.  Ours were
#      normal_(std=0.02) noise.  init_from_token_embedding does it their way;
#      the graft calls it once the base weights are loaded.
#
# WHAT IS DELIBERATELY NOT COPIED
# -------------------------------
# AutoCompressor gives summary/softprompt slots the pad position (no position).
# OPT has learned absolute position embeddings; we have RoPE, so the modeling
# file's analog is position 0 (identity rotation) for prefix and summary slots,
# with real tokens taking 1..S.  That also keeps every position index inside
# the trained 1024 window even though the padded sequence is longer than it.
#
# STATE SHAPE CONTRACT (unchanged from AccumCCoT, on purpose)
# -----------------------------------------------------------
# `state` stays [B, N, D] with write-once rows, so train.py's stop-gradient
# horizon (detach_old_vecs, --cortex.carry_grad_chunks) keeps working
# untouched, and so do apply_write_reset / apply_valid_write in the graft.


class _PrefixBufferBase(nn.Module):
    """Shared summary-token machinery for the two prefix buffers.

    Subclasses differ in `merge` — append (AutoCompressor's
    accumulate_summary) vs the LM2-style gated update at constant memory — and
    the gated one additionally owns the write-to-row routing P1.0 introduced.
    At n_slots == n_vec that routing is the identity and the two arms differ in
    nothing but the merge rule; a gated buffer's FIRST LAP is bit-identical to
    PrefixAccumBuffer at the same (n_vec, n_slots), so the two diverge exactly
    at eviction.
    """

    def __init__(self, hidden_size: int, n_vec: int,
                 carries_latent: bool = False) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.n_vec = n_vec
        # THE DUAL-CHANNEL FLAG.  False (the default) leaves every buffer
        # byte-identical to the E-only design B2 ran.  True widens the carried
        # state's LAST dim to 2D -- E at [..., :D], Z at [..., D:] -- and is
        # duck-typed by evals/eval_carry_2x2.py, which refuses to report a 2x2
        # unless it finds this True.
        #
        # WHY THE LAST DIM AND NOT A SECOND TENSOR.  The carry is threaded
        # through forward(m_cross_in=...) as ONE tensor and sliced on dim 1 by
        # train.py's stop-gradient horizon (detach_old_vecs), by the graft's
        # shape asserts, and by every eval that counts carried rows.  Widening
        # dim -1 leaves all of that correct by construction; a tuple would
        # require editing each one, and the ones that were missed would fail
        # silently rather than loudly.
        self.carries_latent = bool(carries_latent)

        # The analog of AutoCompressor's `embed_summary` (auto_compressor.py:47).
        # Overwritten by init_from_token_embedding once the base weights exist;
        # this normal_ only matters for unit tests that build the buffer
        # standalone.  Embedding-like: no weight decay, no Muon Newton-Schulz.
        self.summary_emb = nn.Parameter(torch.empty(n_vec, hidden_size))
        nn.init.normal_(self.summary_emb, std=0.02)
        self.summary_emb._no_weight_decay = True

        # PERSISTENT so it survives save/load.  The seeding below can only run
        # on the first forward (wte is random at __init__), and a plain Python
        # attribute would be False again after every resume — which would
        # re-seed a TRAINED summary_emb back to wte[eos] at the start of every
        # link in the resume chain, silently resetting the write path while the
        # loss curve stayed healthy.  A registered buffer rides in the state
        # dict, so a restored checkpoint reports itself already seeded.
        self.register_buffer("summary_seeded",
                             torch.zeros((), dtype=torch.bool), persistent=True)

    @torch.no_grad()
    def init_from_token_embedding(self, wte_weight: torch.Tensor,
                                  token_id: int) -> None:
        """Seed every summary embedding with one real token's embedding.

        AutoCompressor uses EOS (auto_compressor.py:49).  All n_vec rows start
        identical and differentiate through training, exactly as theirs do.
        """
        assert wte_weight.shape[1] == self.hidden_size, (
            f"embedding dim {wte_weight.shape[1]} != buffer dim {self.hidden_size}")
        self.summary_emb.data.copy_(
            wte_weight[token_id].to(self.summary_emb.dtype)
            .unsqueeze(0).expand(self.n_vec, -1)
        )
        self.summary_seeded.fill_(True)

    def summary_slots(self, batch_size: int, dtype: torch.dtype,
                      device: torch.device) -> torch.Tensor:
        """[B, n_vec, D] summary-token embeddings to APPEND to this chunk's
        input.  Their post-ln_f hidden states come back through `merge`."""
        return (self.summary_emb.unsqueeze(0)
                .expand(batch_size, -1, -1).to(device=device, dtype=dtype))

    # -- dual-channel plumbing ---------------------------------------------

    def split_channels(self, state: Optional[torch.Tensor]):
        """[B, K, 2D] -> (E, Z).  Returns (state, None) on an E-only buffer.

        Raises rather than guessing when the width does not match the flag: an
        E-only carry reaching a dual-channel buffer (or the reverse) is a
        checkpoint/config mismatch, and the failure mode if it were tolerated is
        a Z channel reading the second half of E as a latent state -- finite,
        plausible, and wrong, behind a healthy loss curve.
        """
        if state is None:
            return None, None
        D, got = self.hidden_size, state.shape[-1]
        if not self.carries_latent:
            if got != D:
                raise ValueError(
                    f"carry is {got}-wide but this buffer is E-only (D={D}). "
                    "A dual-channel checkpoint is being loaded into an E-only "
                    "config -- set --cortex.latent_carry true.")
            return state, None
        if got != 2 * D:
            raise ValueError(
                f"carry is {got}-wide but this buffer carries E+Z (expects "
                f"{2 * D} = 2 x {D}).  An E-only carry reached a dual-channel "
                "buffer -- the arm was branched from an E-only checkpoint "
                "without clearing the carry, or --cortex.latent_carry was "
                "turned on mid-chain.")
        return state[..., :D], state[..., D:]

    def join_channels(self, e: torch.Tensor,
                      z: Optional[torch.Tensor]) -> torch.Tensor:
        if not self.carries_latent:
            return e
        if z is None:
            raise ValueError(
                "a dual-channel buffer was asked to merge without a latent "
                "write.  The tape is empty, which means the loop hook never "
                "fired -- see CortexMemory.iter_write and the modeling file's "
                "core_block_forward.")
        return torch.cat([e, z], dim=-1)

    def merge(self, state: Optional[torch.Tensor],
              new_vecs: torch.Tensor,
              new_latent: Optional[torch.Tensor] = None) -> torch.Tensor:
        raise NotImplementedError


class PrefixAccumBuffer(_PrefixBufferBase):
    """AutoCompressor's accumulating carry, faithfully.

    `merge` concatenates this chunk's summary vectors onto the carried state
    and never overwrites — AutoCompressor's accumulate_summary=true
    (auto_compressor.py:230, the default in their run/train.sh).  The FIFO cap
    only bounds unbounded chunk chains at eval; in training the state is
    expected to stay under it.

    Rows are write-once, so per-chunk slices stay separable and train.py can
    slice-detach vectors older than --cortex.carry_grad_chunks — their
    "stop-gradient after N compression steps" (substep_trainer.py:166).
    """

    def __init__(self, hidden_size: int, n_vec: int = 32,
                 max_vecs: int = 128, carries_latent: bool = False) -> None:
        super().__init__(hidden_size, n_vec, carries_latent)
        assert max_vecs >= n_vec, "max_vecs must hold at least one chunk's write"
        self.max_vecs = max_vecs

    def merge(self, state: Optional[torch.Tensor],
              new_vecs: torch.Tensor,
              new_latent: Optional[torch.Tensor] = None) -> torch.Tensor:
        """state [B, N, D*] (None on chunk 1) + [B, n_vec, D] -> [B, N', D*].

        D* is D, or 2D when `carries_latent`.  E and Z ride the SAME rows: the
        append is write-once either way, so the FIFO, the stop-gradient slice
        and the per-chunk separability are all unchanged -- which is the reason
        A2 (accum + Z) is the cell that keeps the depth-slice ablation as a
        within-run measurement.
        """
        new_vecs = self.join_channels(new_vecs, new_latent)
        out = new_vecs if state is None else torch.cat([state, new_vecs], dim=1)
        if out.shape[1] > self.max_vecs:
            out = out[:, -self.max_vecs:]          # FIFO: drop the oldest
        return out


class PrefixGatedBuffer(_PrefixBufferBase):
    """LM2-style gated carry with writes-per-chunk DECOUPLED from buffer width.

    `merge` is the LM2 gated update (create_gates, LM2 section 3.3) at CONSTANT
    memory instead of an append:

        combined = gate_proj_in(candidate) + gate_proj_mem(norm(state))
        ig, fg   = chunk(combined, 2, -1);  sigmoid(. + bias)
        state'   = fg * state + ig * candidate

    THE P1.0 CHANGE (2026-09-16).  Until now `self.n_slots = n_vec` and merge was
    [B,K,D] + [B,K,D] -> [B,K,D], so writes-per-chunk was LOCKED to buffer width
    and two different quantities wore one name:

        n_vec    summary columns APPENDED per chunk -> compression (chunk_len /
                 n_vec) and per-chunk write cost.  A PARAMETER SHAPE
                 (`summary_emb`), so it can never change after training.
        n_slots  carried columns PREPENDED per chunk -> capacity and the fixed
                 per-chunk read cost.  Under route="ring" NO parameter has an
                 n_slots dimension, so it is a RUNTIME knob, sweepable at eval
                 the way `accum_max` is.

    At n_slots == n_vec with route="ring" this class is bit-identical to the
    pre-P1.0 version, and for its first lap it is bit-identical to
    `PrefixAccumBuffer(D, n_vec, n_slots)`.  `tests/test_gate_geometry.py` pins
    both.

    ROUTING.  How W = n_vec candidate vectors reach K = n_slots state rows.

      "ring"   (default, and the recommended one) SPARSE: chunk c gates rows
               [cW, cW+W) mod K and leaves the other K-W rows untouched -- not
               decayed, not gated, passed through.
      "mix"    DENSE control: candidate = M @ new_vecs for a learned [K, W]
               matrix, so every row is refreshed every chunk.

    WHY SPARSE IS THE DEFAULT.  Three reasons, in the order they actually bind.

      1. THE READ IS ATTENTION, AND SUPERPOSED ROWS ARE NOT SELECTABLE.  A dense
         route makes every row a weighted sum of EVERY chunk seen so far.  These
         rows are consumed as keys and values by the base model's own attention
         (that is the whole point of the AutoCompressor read), and a row that
         superposes thirty chunks cannot be selected against.  This is not
         hypothetical: B2's accum rows already measure centred cosine 0.96 and
         effective rank ~4 of 32, and the documented active-harm mechanism is
         "many near-identical keys take softmax mass by count".  Dense gating
         makes that pathology structural rather than incidental.
      2. TRUNCATED BPTT CANNOT TEACH A DENSE ROUTE TO REMEMBER.  A dense route's
         horizon is entirely `fg^d`, so a long horizon must be LEARNED -- but
         `carry_grad_chunks` bounds credit assignment at 2-3 chunks, so there is
         no gradient path long enough to learn one.  The ring's horizon is
         mechanical (K/W chunks before a row is even touched) and needs no
         gradient at all.  This is the same structural fact behind
         AutoCompressor's own result that stop-gradient after ~2 compression
         steps costs nothing: their retention is mechanical too.
      3. IT KEEPS THE DEPTH-SLICE ABLATION.  Under the ring, write vector j
         always lands at rows congruent to j (mod W), forever -- see
         `depth_rows`.  So if the j-th write carries loop depth k_j, that depth
         stays addressable and the ablation that picks the write depths still
         works.  Dense routing destroys the mapping.  (What gating does kill,
         under either route, is CHUNK separability -- which chunk wrote a row.
         Those are different slices and the two have been conflated.)

    What sparse gives up is content-based allocation: the ring's schedule is
    content-blind.  That is real, but it is unreachable at carry_grad_chunks=2
    for reason 2, so it is not a capability being traded away today.

    "attn" (K learned queries cross-attending the W candidates) is deliberately
    NOT implemented.  It measured worst of every routing on retention, costs 4D^2
    parameters, and it is not what published LM2 does anyway -- LM2's memory is
    [N, N], identity-initialised, updated per LAYER, and added to the attention
    output rather than spliced into the sequence (see lm2/src/memory.py).  Adding
    it here would buy neither the mechanism nor the citation.

    GEOMETRY CONSTRAINT, and nothing else checks it: the gate only starts acting
    on lap 2, so

        cross_chunks >= 2 * (n_slots / n_vec)

    or the ring never completes a lap during training and the gate receives ZERO
    gradient -- you would have trained an accum buffer with dead gate parameters
    attached.  train.py asserts this.

    CHUNK 1, AND THE FIRST LAP.  The candidate is adopted whole (AutoCompressor's
    behaviour when the softprompt is empty: nothing to retain, so a gate could
    only attenuate).  Under "ring" with K > W that leaves rows unreached for the
    first K/W chunks, and `fill` says what happens to them:

      "grow"  (default)  they do not exist yet.  The read block starts at W and
              grows by W per chunk until it reaches K, then is fixed forever.
              For that first lap the buffer is bit-identical to
              `PrefixAccumBuffer(D, W, K)`, so an accum arm and a gated arm
              branched from the same checkpoint diverge at EXACTLY the chunk
              where accum starts dropping its oldest rows and the ring starts
              gating them instead.  That is the cleanest available contrast for
              the horizon claim.
      "init"  they are filled from `slot_init`, a learned [K, D] parameter
              seeded from the same real token as `summary_emb`.  NOT the
              default, and the reason is measured: the carried block holds
              post-`ln_f` states with row norm ~171 on the B2 checkpoint, while
              `wte` rows are ~9.8 and the trained `summary_emb` ~9.06.  An
              EOS-seeded row enters the read block ~19x shorter than the real
              rows beside it -- nearly the dead key AutoCompressor's EOS trick
              exists to avoid, because that trick seeds an INPUT EMBEDDING and
              these rows are not embeddings.  Zeros would be worse: a zero key
              scores a mid-range logit rather than -inf, the documented
              3-5%-of-softmax-mass artifact.  `slot_init` is only allocated when
              fill="init", so the default carries no unused parameter.

    RETENTION MODEL.  Content enters through the input gate and decays once per
    lap through the forget gate:

        F(d) = ig * fg ** floor(d / (K/W))

    At gate_init="zero" that is exact at step 0 (ig = 0.500, fg = 0.731), and it
    reproduces the measured donor-swap curve to ~2%.  At W=16/K=64 it gives 0.50
    retained for 0-3 chunks, 0.27 at 8-11, 0.10 at ~21, 0.05 at ~29 -- against
    accum's 1.0-then-exactly-zero cliff at 8.  `evals/diag_gate_geometry.py`
    measures it; do not requote the model where the measurement exists.

    TRAINING NOTES.  merge overwrites rows in place, so rows are not separable by
    chunk and train.py detaches the whole state every carry_grad_chunks chunks
    (truncated BPTT) rather than slicing.  `gate_proj_mem` only receives gradient
    through a chain of >= 3 chunks -- keep carry_grad_chunks >= 2 or it never
    trains.  Under "ring" an untouched row keeps a live graph edge for up to K/W
    chunks, which the whole-state detach already bounds.
    """

    ROUTES = ("ring", "mix")

    def __init__(self, hidden_size: int, n_vec: int = 32,
                 n_slots: Optional[int] = None, route: str = "ring",
                 gate_norm: str = "tanh", gate_init: str = "zero",
                 fill: str = "grow", route_init_std: float = 0.02,
                 carries_latent: bool = False,
                 forget_bias_init: float = 1.0,
                 latent_stride: int = 1) -> None:
        super().__init__(hidden_size, n_vec, carries_latent)
        self.n_slots = int(n_slots) if n_slots else int(n_vec)
        if self.n_slots < n_vec:
            raise ValueError(
                f"n_slots ({self.n_slots}) < n_vec ({n_vec}): the gated buffer "
                "cannot hold fewer rows than one chunk writes.  Lower "
                "--cortex.accum_vecs instead; the point of decoupling is cheap "
                "writes into a WIDE state, not the reverse.")
        if route not in self.ROUTES:
            raise ValueError(f"route must be one of {self.ROUTES}; got {route!r}")
        if gate_norm not in ("tanh", "rms", "none"):
            raise ValueError(
                f"gate_norm must be 'tanh', 'rms' or 'none'; got {gate_norm!r}")
        if gate_init not in ("zero", "default"):
            raise ValueError(
                f"gate_init must be 'zero' or 'default'; got {gate_init!r}")
        if fill not in ("grow", "init"):
            raise ValueError(f"fill must be 'grow' or 'init'; got {fill!r}")
        if route == "ring" and self.n_slots % n_vec:
            raise ValueError(
                f"route='ring' needs n_slots ({self.n_slots}) to be a multiple "
                f"of n_vec ({n_vec}) -- a partial lap would write a different "
                "row set every time round and break the depth->row map that "
                "`depth_rows` depends on.  Use route='mix' for a ragged ratio.")
        if not math.isfinite(float(forget_bias_init)):
            raise ValueError(
                f"forget_bias_init must be finite; got {forget_bias_init!r}")
        # J6 `slow` -- the SHORT-TERM / LONG-TERM split, on the ring.
        #
        # E and Z are the two halves of ONE [B, K, 2D] tensor, so they share
        # rows and Z cannot be given more of them.  A longer horizon therefore
        # has to come from a SLOWER POINTER over the same K rows: Z advances
        # its write block once every `latent_stride` chunks and writes the MEAN
        # of that window's candidates, so its 64 columns reach back
        # `latent_stride` times as far as E's at proportionally coarser
        # resolution.  Pooling rather than skipping is deliberate -- a skipping
        # Z would never see the odd chunks at all, and a carry answer whose
        # dependency lived in one would be unanswerable BY CONSTRUCTION, which
        # would confound the very thing the limb measures.
        #
        # FORCED, and worth stating: the stride cannot apply during a `grow`
        # fill.  While the buffer is still filling, every chunk must append
        # exactly n_vec rows to keep the tensor rectangular, and Z has no way
        # to append fewer.  So the stride engages only once the ring is full.
        # At the J4 geometry (K=64, W=16, cross_chunks=8) that means chunks
        # 1-4 fill with per-chunk pairs and chunks 5-8 ring: E ends holding
        # chunks 5-8, Z ends holding pooled(5,6), pooled(7,8) and the
        # still-unoverwritten chunks 3-4 -- a 6-chunk span against E's 4.
        # Real and measurable, but not the clean 2x, and the reading has to
        # say so.
        if int(latent_stride) < 1:
            raise ValueError(
                f"latent_stride must be >= 1; got {latent_stride!r}.")
        if int(latent_stride) > 1 and not carries_latent:
            raise ValueError(
                "latent_stride > 1 on an E-only buffer: there is no Z channel "
                "to give a slower pointer to.")
        if int(latent_stride) > 1 and route != "ring":
            raise ValueError(
                f"latent_stride > 1 needs route='ring'; got {route!r}.  The "
                "stride IS a ring-pointer rate, and the other routes do not "
                "have one.")
        self.latent_stride = int(latent_stride)
        self.route = route
        self.forget_bias_init = float(forget_bias_init)
        self.gate_norm = gate_norm
        self.gate_init = gate_init
        self.fill = fill

        self.gate_proj_in  = nn.Linear(hidden_size, hidden_size * 2)
        self.gate_proj_mem = nn.Linear(hidden_size, hidden_size * 2)
        self.forget_bias   = nn.Parameter(torch.ones(1))    # +1.0, LM2 3.3
                                                           # (see forget_bias_init)
        self.input_bias    = nn.Parameter(torch.zeros(1))
        if carries_latent:
            # E AND Z GET SEPARATE GATES, SHARING THE RING POINTER.  This is the
            # one place "two buffers on one pointer" is a genuine objection and
            # the answer is to split the gate, not the pointer:
            #
            #   * SCALE.  E rows are post-`ln_f` hidden states at norm ~171; Z
            #     rows are trajectory deltas at ~0.35 -- a factor of ~500.  One
            #     projection reading the concatenation would be dominated by E
            #     the moment it trained, and Z's keep/drop decision would be
            #     made on evidence about E.
            #   * SEMANTICS.  "This chunk's conclusion is still worth holding"
            #     and "the pathway that produced it is still worth holding" are
            #     different questions with different answers; a shared gate
            #     forces them to agree.
            #
            # The POINTER stays shared, which is what keeps row r holding the
            # same chunk's and same slot's (E, Z) pair -- and that co-location
            # is the whole economic argument for carrying both: the read cost is
            # the COLUMNS, and once 64 columns are paid for, E rides along free.
            self.gate_proj_in_z  = nn.Linear(hidden_size, hidden_size * 2)
            self.gate_proj_mem_z = nn.Linear(hidden_size, hidden_size * 2)
            self.forget_bias_z   = nn.Parameter(torch.ones(1))
            self.input_bias_z    = nn.Parameter(torch.zeros(1))
        self.apply_gate_init()

        if fill == "init":
            self.slot_init = nn.Parameter(torch.empty(self.n_slots, hidden_size))
            nn.init.normal_(self.slot_init, std=0.02)
            self.slot_init._no_weight_decay = True

        if route == "mix":
            # Tile pattern + noise.  The tile part keeps the routing
            # in-distribution at init (each row starts as ONE real candidate,
            # not an average of W of them); the noise is the symmetry breaker.
            # WITHOUT IT THIS IS PROVABLY DEGENERATE: rows r and r+W would
            # receive the same candidate from the same state under a pointwise
            # gate, so their trajectories would be equal forever and the state
            # would be pinned at rank <= W.  route_init_std=0.0 reproduces that
            # on purpose in the tests.
            m = torch.zeros(self.n_slots, n_vec)
            m[torch.arange(self.n_slots), torch.arange(self.n_slots) % n_vec] = 1.0
            m = m + torch.randn_like(m) * route_init_std
            self.route_mix = nn.Parameter(m)

        # Chunk counter for the ring cursor.  NOT a parameter and NOT persistent:
        # it is per-SEQUENCE runtime, and `state is None` (chunk 1) is the reset
        # signal, so it re-synchronises at the start of every forward without the
        # graft having to reach in.  A stale value would only rotate WHICH rows a
        # chunk writes, never how many.
        self._chunk = 0
        # J6 `slow`: Z candidates awaiting their pooled write.  Per-SEQUENCE
        # runtime like `_chunk`, and cleared by the same `state is None`
        # signal, so a sequence never pools another sequence's chunks.
        self._z_pending: list = []
        # Z write blocks completed, the pointer `latent_stride` slows down.
        self._z_chunk = 0

    def apply_gate_init(self) -> None:
        """(Re-)apply the designed gate initialisation.

        MUST be called from train.py's reset_cortex_graft_init: that function
        calls reset_parameters() on every cortex submodule to undo post_init's
        non-finite clobber, which puts kaiming weights back into both gate
        projections and silently discards gate_init="zero".  Bug class 1.
        """
        # THE FORGET BIAS IS THE HORIZON, and at cc=8 it is the WHOLE horizon.
        # Retention is F(d) = ig * fg ** floor(d / (K/W)) with fg =
        # sigmoid(forget_bias), so the init value alone fixes how far back the
        # buffer reaches until training moves it -- and at cross_chunks 8 the
        # gate never SEES content older than 8 chunks, so there is no gradient
        # pressure to raise it and it never does move.  LM2's +1.0 gives
        # fg = 0.731: a 2.2-chunk half-life on the DENSE route and 8.9 on the
        # ring, where retention steps once per lap rather than once per chunk
        # (quote the right one -- the two differ by K/W).  BABILong 16k needs fg >= 0.818
        # (bias >= 1.50) and 32k needs 0.905 (bias >= 2.25), which at +1.0 they
        # get 4% and 0.3% of.  Left at 1.0 by default so every arm on record
        # keeps its behaviour; this is a knob to DECIDE before a long run, not
        # a default to drift.
        nn.init.constant_(self.forget_bias, self.forget_bias_init)
        nn.init.zeros_(self.input_bias)
        if self.carries_latent:
            nn.init.constant_(self.forget_bias_z, self.forget_bias_init)
            nn.init.zeros_(self.input_bias_z)
        if self.gate_init != "zero":
            return
        # Zero the WEIGHTS and biases of both projections, so step 0 is exactly
        # the constant EMA  s' = sigmoid(1)*s + sigmoid(0)*c = 0.731*s + 0.5*c,
        # uniform over rows and channels.
        #
        # This is NOT the zero-init failure the project already paid for.
        # LSTMBuffer zero-init'ed `out_proj`, which made the READ a literal
        # no-op that had to be discovered from nothing.  Here the read is
        # untouched and fully live -- an EMA is a working memory -- and what is
        # switched off at init is only the gate's CONTENT SENSITIVITY, which
        # training then earns rather than unlearns.  The alternative (PyTorch's
        # kaiming default) measures, on the real write tape, as fg already
        # spread p10 0.13 / p90 0.98: millions of untrained parameters making
        # strong per-channel keep/drop decisions about a write they know nothing
        # about, on top of a candidate that is ~98% a constant direction.
        projs = [self.gate_proj_in, self.gate_proj_mem]
        if self.carries_latent:
            projs += [self.gate_proj_in_z, self.gate_proj_mem_z]
        for proj in projs:
            nn.init.zeros_(proj.weight)
            nn.init.zeros_(proj.bias)

    # -- addressing ---------------------------------------------------------

    def depth_rows(self, j: int) -> list[int]:
        """Rows that always receive write-vector j, under route='ring'.

        Chunk c writes vector j to row (cW + j) mod K, and cW mod K cycles
        through multiples of W, so row r holds write-index r mod W for every
        chunk.  If the j-th summary column is written at loop depth k_j, this is
        the row set to ablate to remove depth k_j -- which is why gating does not
        cost the depth-slice ablation.
        """
        if self.route != "ring":
            raise ValueError(
                f"depth_rows is only defined for route='ring'; this buffer is "
                f"{self.route!r}, which mixes every write into every row and has "
                "no depth->row map.")
        if not 0 <= j < self.n_vec:
            raise ValueError(f"write index {j} outside 0..{self.n_vec - 1}")
        return [r for r in range(self.n_slots) if r % self.n_vec == j]

    # -- the update ---------------------------------------------------------

    def route_candidate(self, new_vecs: torch.Tensor) -> torch.Tensor:
        """[B, n_vec, D] -> [B, n_slots, D] dense candidate (route='mix')."""
        return torch.einsum("kw,bwd->bkd",
                            self.route_mix.to(new_vecs.dtype), new_vecs)

    def _mem_side(self, state: torch.Tensor) -> torch.Tensor:
        """What the memory half of the gate sees.

        "tanh" is LM2 as published.  It is a knob because `state` here is a stack
        of post-`ln_f` hidden states whose scale is set by the base model, not a
        normalised memory bank: measured on the B2 checkpoint, 60-75% of entries
        are past |2|, where tanh' < 0.08, so the forget gate is reading
        sign(state) and cannot see HOW MUCH a row holds.  "rms" removes the
        question at no measured cost in retention.  Do not guess which --
        evals/diag_gate_geometry.py reports the saturated fraction.
        """
        if self.gate_norm == "tanh":
            return torch.tanh(state)
        if self.gate_norm == "rms":
            return state * torch.rsqrt(
                state.float().pow(2).mean(-1, keepdim=True).clamp_min(1e-12)
            ).to(state.dtype)
        return state

    def _gate_with(self, state: torch.Tensor, candidate: torch.Tensor,
                   proj_in, proj_mem, f_bias, i_bias):
        combined = proj_in(candidate) + proj_mem(self._mem_side(state))
        ig_logits, fg_logits = combined.chunk(2, dim=-1)
        ig = torch.sigmoid(ig_logits + i_bias)
        fg = torch.sigmoid(fg_logits + f_bias)
        return fg * state + ig * candidate, ig, fg

    def gate(self, state: torch.Tensor, candidate: torch.Tensor):
        """The LM2 update on matched [B, n, D] tensors -- the E channel.

        Returns (state', ig, fg) so diagnostics can read the gates without a
        second forward -- the trained spread of fg across rows and inputs is the
        pre-registered test of whether the gate learned anything or collapsed to
        an EMA with extra parameters (evals/eval_gate_prereg.py).
        """
        return self._gate_with(state, candidate, self.gate_proj_in,
                               self.gate_proj_mem, self.forget_bias,
                               self.input_bias)

    def gate_latent(self, state: torch.Tensor, candidate: torch.Tensor):
        """The same update on the Z channel, with its OWN parameters.

        `gate_norm` is shared and that is deliberate rather than an oversight.
        At the default "tanh" the two channels land in opposite regimes and both
        are fine: E states are large enough that tanh SATURATES (72.7% of entries
        past |2|, where tanh' < 0.08, so the forget gate reads sign(state)),
        while Z deltas are ~0.35 in norm over D=2048, i.e. ~0.008 per entry,
        where tanh is essentially the identity.  So the published LM2 non-
        linearity happens to be a near-linear pass-through for Z and a sign
        function for E, which is the opposite of a problem -- but it does mean
        `gate_norm="rms"` changes the two channels very differently, and an A/B
        on it must be read per channel rather than as one number.
        """
        if not self.carries_latent:
            raise ValueError(
                "gate_latent on an E-only buffer.  carries_latent is False, so "
                "the Z gate's parameters were never allocated.")
        return self._gate_with(state, candidate, self.gate_proj_in_z,
                               self.gate_proj_mem_z, self.forget_bias_z,
                               self.input_bias_z)

    def gate_pair(self, state: torch.Tensor, candidate: torch.Tensor):
        """Gate a [B, n, D*] block, routing each channel to its own gate.

        Returns (merged, ig, fg) where ig/fg are the E channel's, so every
        existing diagnostic keeps reading the same quantity it always did.
        """
        if not self.carries_latent:
            return self.gate(state, candidate)
        e_s, z_s = self.split_channels(state)
        e_c, z_c = self.split_channels(candidate)
        e_out, ig, fg = self.gate(e_s, e_c)
        z_out, _, _ = self.gate_latent(z_s, z_c)
        return torch.cat([e_out, z_out], dim=-1), ig, fg

    def merge(self, state: Optional[torch.Tensor],
              new_vecs: torch.Tensor,
              new_latent: Optional[torch.Tensor] = None) -> torch.Tensor:
        """state [B, K, D*] (None on chunk 1) + [B, W, D] -> [B, K', D*].

        K' is K except during a "grow" first lap, where it is the number of rows
        written so far.  D* is D, or 2D when `carries_latent` -- in which case
        `new_latent` [B, W, D] is the loop-trajectory write and rides the SAME
        ring pointer through its OWN gate, so row r always holds the same
        chunk's and same slot's (E, Z) pair.
        """
        B, W, _ = new_vecs.shape
        K = self.n_slots
        if W != self.n_vec:
            raise ValueError(
                f"merge got {W} new vectors, buffer writes {self.n_vec}.  The "
                "write width is summary_emb's shape -- it cannot change after "
                "training.")
        # Widen the candidate ONCE, here, so every branch below is channel-
        # agnostic and the routing / ring / fill logic has exactly one form.
        cand_full = self.join_channels(new_vecs, new_latent)

        if state is None:                       # chunk 1: adopt whole
            self._chunk = 1
            self._z_pending = []                # new sequence: drop any pool
            self._z_chunk = 0
            if self.route != "ring":
                return self.route_candidate(cand_full)
            if K == W or self.fill == "grow":
                return cand_full
            out = (self._slot_init_block().to(device=cand_full.device,
                                              dtype=cand_full.dtype)
                   .unsqueeze(0).expand(B, -1, -1).clone())
            out[:, :W] = cand_full
            return out

        if self.route == "ring" and self.fill == "grow" and state.shape[1] < K:
            self._chunk += 1                    # still filling: append, as accum does
            return torch.cat([state, cand_full], dim=1)

        if state.shape[1] != K:
            raise ValueError(
                f"carried state has {state.shape[1]} rows, buffer holds {K}.  A "
                "gated buffer's read block is fixed-width once filled; a "
                "mismatch means an accum-shaped carry reached a gated buffer.")

        if self.route != "ring":
            merged, _, _ = self.gate_pair(state, self.route_candidate(cand_full))
            self._chunk += 1
            return merged

        # Sparse ring write: gate ONLY the W rows this chunk touches and leave
        # the other K-W rows exactly as they are.  index_copy is out-of-place, so
        # autograd sees untouched rows as a pass-through rather than as a gate
        # applied with fg == 1.
        idx = ((self._chunk * W) % K
               + torch.arange(W, device=state.device)) % K
        if self.latent_stride > 1:
            out = self._ring_split_pointers(state, cand_full, idx, W, K)
            self._chunk += 1
            return out
        sub, _, _ = self.gate_pair(state.index_select(1, idx), cand_full)
        out = state.index_copy(1, idx, sub)
        self._chunk += 1
        return out

    def _ring_split_pointers(self, state: torch.Tensor,
                             cand_full: torch.Tensor,
                             idx_e: torch.Tensor, W: int,
                             K: int) -> torch.Tensor:
        """J6 `slow`: E on the per-chunk pointer, Z on the strided one.

        E's half is gated and written exactly as it is on the shared path --
        same rows, same gate, same order -- so the `slow` limb differs from
        the control in the Z channel and nothing else.  Z's half is gated only
        on the chunks that close a pooling window, and at its OWN block, which
        advances once per window.  On every other chunk Z's rows pass through
        untouched; index_copy is out-of-place, so autograd sees a pass-through
        rather than a gate applied with fg == 1 (the same reason the shared
        path gates only the W rows it touches).
        """
        e_s, z_s = self.split_channels(state)
        e_c, z_c = self.split_channels(cand_full)
        e_sub, _, _ = self.gate(e_s.index_select(1, idx_e), e_c)
        out_e = e_s.index_copy(1, idx_e, e_sub)

        self._z_pending.append(z_c)
        if len(self._z_pending) >= self.latent_stride:
            # MEAN, not sum: the pooled candidate has to enter the gate at the
            # same scale a single chunk's would, or the `slow` limb would also
            # be a scale change and veto 4's whole point would be lost.
            pooled = torch.stack(self._z_pending, dim=0).mean(dim=0)
            self._z_pending = []
            idx_z = ((self._z_chunk * W)
                     % K + torch.arange(W, device=state.device)) % K
            z_sub, _, _ = self.gate_latent(z_s.index_select(1, idx_z), pooled)
            out_z = z_s.index_copy(1, idx_z, z_sub)
            self._z_chunk += 1
        else:
            out_z = z_s
        return self.join_channels(out_e, out_z)

    def _slot_init_block(self) -> torch.Tensor:
        """`slot_init` widened to the carried width.

        Under fill="init" the pad rows must be 2D wide when Z is carried.  The Z
        half is ZEROS rather than another learned block, and deliberately: an
        unreached row's LATENT field is substituted into `s0`, where the model's
        trained default for those columns is `trunc_normal_` noise -- so the
        honest pad is the one the read path already replaces (the graft falls
        back to fresh noise for rows it has no Z for).  A learned slot_init in
        latent space would be a second untrained parameter block entering `s0`
        at an unmeasured scale, which is the failure `fill="grow"` exists to
        avoid on the E side.
        """
        if not self.carries_latent:
            return self.slot_init
        return torch.cat([self.slot_init,
                          torch.zeros_like(self.slot_init)], dim=-1)

    # -- seeding ------------------------------------------------------------

    @torch.no_grad()
    def init_from_token_embedding(self, wte_weight: torch.Tensor,
                                  token_id: int) -> None:
        """Seed summary_emb, and slot_init when it exists.

        See the `fill` note above for why an embedding-scaled `slot_init` is the
        wrong scale for the carry block, and why "grow" is the default.
        """
        super().init_from_token_embedding(wte_weight, token_id)
        if hasattr(self, "slot_init"):
            self.slot_init.data.copy_(
                wte_weight[token_id].to(self.slot_init.dtype)
                .unsqueeze(0).expand(self.n_slots, -1)
            )

    # -- accounting ---------------------------------------------------------

    def geometry(self, chunk_len: int) -> dict:
        """The numbers P1.0 is trading off, in one place."""
        lap = self.n_slots // self.n_vec if self.route == "ring" else 1
        return {
            "n_vec": self.n_vec,
            "n_slots": self.n_slots,
            "route": self.route,
            "gate_norm": self.gate_norm,
            "gate_init": self.gate_init,
            "fill": self.fill,
            "carries_latent": self.carries_latent,
            "compression": chunk_len / max(self.n_vec, 1),
            "read_cols_per_chunk": self.n_slots,
            "write_cols_per_chunk": self.n_vec,
            "packed_cols": self.n_slots + chunk_len + self.n_vec,
            # Chunks before a ring row is revisited.  Dense routings touch every
            # row every chunk, so their lap is 1.
            "lap_chunks": lap,
            "min_cross_chunks": 2 * lap,
            "params": sum(p.numel() for p in self.parameters()),
        }


class PrefixGatedBufferV2(PrefixGatedBuffer):
    """Hard keep/replace (v2_buffer_handoff.md B1): a stored row is either kept
    bit-identical or replaced by a fresh write.  Never a blend.

    WHERE A NEW ROW CAN GO.  Z's read assigns loop depth by row index
    (`depths[r % W]`, cortex_graft.py latent rows), so write slot j may only
    land in a row r with r = j (mod W).  Selection is therefore per slot CLASS:
    for each j, the L = K/W stored rows of class j and new write j compete, and
    the class keeps L of the L+1.  That is the global "top 64 of 80" with the
    one constraint that keeps the depth map true.

    AGE, STATELESSLY.  Within a class the rows are kept in age order (row p of
    the class is at r = pW + j, oldest first), so age needs no state on the
    buffer (the ring-pointer trap): a stored row's age is its rank, L - p, and
    a new write's is 0.  Under FIFO that is exactly its age in chunks; once
    writes are dropped it counts the class's newer rows, not chunks.

    SCORE.  learned(rms(row), rms(row) * rms(mean of the W new rows)) - beta *
    age, one head per pairing unit.  The learned head is zero at init, so step
    0 replaces the oldest row of every class: FIFO, the ring with fg=0, ig=1,
    up to a block rotation (the ring rotates which block is newest; v2 keeps
    the newest block last, one of the rotations the ring trained on).

      paired       one head on both halves; E and Z rows move together.
      independent  one head per channel, each with its own per-class choice,
                   so E row r and Z row r can come from different chunks.

    GRADIENT.  Straight-through: the forward is the hard choice, exactly;
    the backward sends sigmoid(score_new - score_dropped) through to both
    scores, scaled by (replaced - kept): the exact line between the two hard
    outcomes, shift of the newer rows included.  The surrogate term is
    g - g.detach() = 0 in the forward, so no stored row is perturbed by it.
    (2026-11-09 tried putting it on the contested slot only; measured on the
    real weights it got a decision's sign right 52% of the time against this
    one's 62%, and its limb's loss rose -- local_probes/eviction_estimator_probe.py.)

    KEEP_NOVEL (keep_novel = k > 0, 2026-12-15, stage 2 after Q7a's PASS): E
    stops using the slot classes and keeps rows by read_probe's novel:k rule,
    the one the KEEPRULES read-out passed with zero updates.  The newest chunk
    stays whole; every older chunk's k rows that moved most from the previous
    chunk's same slot (1 - cos) go last; the rest are evicted first, oldest
    chunk first.  E rows sit in chunk order, oldest first, each older chunk
    kept-rows first; the newest chunk in slot order (the next novelty needs
    it).  Z keeps its classes and its own head (pairing must be independent).
    Which rows a chunk holds depends only on how many chunks came, so the
    record is per SEQUENCE (`_e_blocks`, `_e_keep`, reset by `state is None`)
    and travels with a warm carry (recipe_utils.RING_POINTER_ATTRS).

    KEEP_POLICY (2026-12-19, keep_policy.py): no fixed rule.  E's K + W rows
    compete for all K seats on one trained score that starts from each row's
    novelty plus a net that compares the rows; no age penalty on either channel,
    no slot classes for E.  Z keeps its classes (its depth map needs them).
    Side state, per lane: `_e_nov` (each E row's novelty, fixed when written) and
    `_e_prev` (the last write, what the next one is compared with); `_e_age`
    (chunks since written) is a diagnostic the policy never sees.

    KEEP_RANKED (keep_mode != "novel", 2026-12-30, the last round of training-free
    novelty rules, aimed at facts 18+ chunks back).  E's K + W rows compete for
    the K seats under one fixed rule (rule_keys -> ranked_keep): no slot classes,
    no learned score, zero parameters.  It shares keep_policy's side state, no
    other: `_e_nov` (each row's novelty, fixed when written), `_e_age` (chunks
    since written; the rules read it) and `_e_prev` (the last write as written,
    the next novelty's reference), so the newest chunk no longer has to stay
    whole.  Within a chunk rows rank by stored novelty, descending; every rule
    drops a chunk's rows from the bottom of that rank, so a held row's rank among
    its chunk's survivors is its rank at write time.  Ties go to the newer
    chunk.  Rows sit in write order (chunk oldest first, slot order inside); E
    rows share one RoPE position, so the order is not read.  Rows held differ
    per lane, so e_row_ages refuses and carry_age_pos is refused at build.
      ladder  guaranteed seats by age (LADDER_SEATS: 8, 5, 4, 3, 3, 3, 2, 2, 2
              = 32); every other row competes for the rest on raw stored novelty,
              no age term, no per-chunk cap.  Floors: seats of chunks not yet
              written go to the contest, so <= 4 chunks evicts nothing.
      rr      weighted round-robin: the chunk at age a's r-th most novel row
              (r = 0..15) costs (r + 0.5) * a ** keep_alpha; the K cheapest stay.
      global  every row competes on raw stored novelty, at most keep_novel (k)
              seats per OLDER chunk; the newest chunk's rows below the protected
              top keep_min_new compete too, with no cap.  Rows over a chunk's cap
              fill only seats no capped row can (5-16 chunks), so no seat is
              left empty.
    keep_min_new = m > 0 forces the newest chunk's m most novel rows under any
    ranked rule (global's protected rows; rr's newest minimum).
    """

    PAIRINGS = ("paired", "independent")

    def __init__(self, hidden_size: int, n_vec: int = 32,
                 n_slots: Optional[int] = None, pairing: str = "paired",
                 age_prior_init: float = 1.0, keep_novel: int = 0,
                 keep_policy: bool = False, keep_mode: str = "novel",
                 keep_alpha: float = 0.75, keep_min_new: int = 0, **kw) -> None:
        # beta_0: any value > 0 gives FIFO at a zero head; it sets how large
        # the learned score must grow (~beta per chunk of age) to override age
        self.age_prior_init = float(age_prior_init)
        super().__init__(hidden_size, n_vec, n_slots=n_slots, **kw)
        self.keep_novel = int(keep_novel)
        if self.keep_novel and not 0 < self.keep_novel < self.n_vec:
            raise ValueError(f"v2_keep_novel must be in 1..{self.n_vec - 1}; got {keep_novel}")
        if self.keep_novel and self.carries_latent and pairing != "independent":
            raise ValueError("v2_keep_novel changes E's rows only, so E and Z must "
                             "choose apart: v2_pairing=independent")
        self.keep_policy = bool(keep_policy)
        if self.keep_policy and self.keep_novel:
            raise ValueError("v2_keep_policy learns what v2_keep_novel fixes by rule: pick one")
        if self.keep_policy and self.carries_latent and pairing != "independent":
            raise ValueError("v2_keep_policy ranks E's rows only, so E and Z must "
                             "choose apart: v2_pairing=independent")
        if self.keep_policy and self.n_slots <= n_vec:
            raise ValueError("v2_keep_policy needs room for more than one write")
        if keep_mode not in KEEP_MODES:
            raise ValueError(f"v2_keep_novel_mode must be one of {KEEP_MODES}; got {keep_mode!r}")
        self.keep_mode, self.keep_alpha, self.keep_min_new = keep_mode, float(keep_alpha), int(keep_min_new)
        self.keep_ranked = keep_mode != "novel"
        if self.keep_ranked and not self.keep_novel:
            raise ValueError(f"v2_keep_novel_mode={keep_mode} is a novelty rule: set v2_keep_novel "
                             "(the on switch, and global's per-chunk cap)")
        if self.keep_ranked and self.n_slots <= n_vec:
            raise ValueError("v2_keep_novel_mode needs room for more than one write")
        if not self.keep_alpha > 0 or not 0 <= self.keep_min_new <= n_vec:
            raise ValueError(f"v2_keep_novel_alpha must be > 0 and v2_keep_novel_min_new in 0..{n_vec}; "
                             f"got {keep_alpha}, {keep_min_new}")
        self._e_age: Optional[torch.Tensor] = None      # [B, rows], 1 = the newest write
        self._e_nov: Optional[torch.Tensor] = None      # [B, rows]
        self._e_prev: Optional[torch.Tensor] = None     # [B, W, D]
        # (chunk, rows held) per E block, oldest first; the newest block's kept slots [B, k]
        self._e_blocks: tuple = ()
        self._e_keep: Optional[torch.Tensor] = None
        if not self.age_prior_init > 0:
            raise ValueError(f"v2_age_prior must be > 0 (FIFO at init); got {age_prior_init}")
        if pairing not in self.PAIRINGS:
            raise ValueError(f"v2_pairing must be one of {self.PAIRINGS}; got {pairing!r}")
        if self.route != "ring" or self.fill != "grow" or self.latent_stride != 1:
            raise ValueError(
                "gated_v2 needs gate_route=ring, gate_fill=grow and "
                f"latent_stride=1; got {self.route!r}, {self.fill!r}, "
                f"{self.latent_stride}")
        if self.n_slots % self.n_vec:
            raise ValueError(f"gated_v2 needs gate_slots ({self.n_slots}) to be a "
                             f"multiple of accum_vecs ({self.n_vec})")
        self.pairing = pairing
        D = hidden_size
        if self.carries_latent and pairing == "independent":
            self._units = [slice(0, D), slice(D, 2 * D)]
        else:
            self._units = [slice(0, 2 * D if self.carries_latent else D)]
        self.score_heads = nn.ModuleList(
            nn.Linear(2 * (u.stop - u.start), 1) for u in self._units)
        self.age_prior = nn.Parameter(torch.full((len(self._units),),
                                                 self.age_prior_init))
        if self.keep_policy:
            self.keep_net = KeepNet(D)
        self.last_replace_rate: list = []
        self.last_evict_oldest_rate: list = []
        self.last_learned_over_age: list = []
        self.apply_gate_init()

    def apply_gate_init(self) -> None:
        super().apply_gate_init()
        if not hasattr(self, "score_heads"):     # the parent's __init__ call
            return
        for h in self.score_heads:
            nn.init.zeros_(h.weight)
            nn.init.zeros_(h.bias)
        with torch.no_grad():
            self.age_prior.fill_(self.age_prior_init)
        if hasattr(self, "keep_net"):
            self.keep_net.reset_start()

    def _rms_halves(self, x: torch.Tensor) -> torch.Tensor:
        """rms-normalise each D-wide channel of a pairing unit separately, so
        E's ~84-norm rows cannot drown Z's in a paired score."""
        return torch.cat([self._rms(p) for p in x.split(self.hidden_size, -1)], -1)

    @staticmethod
    def _rms(x: torch.Tensor) -> torch.Tensor:
        xf = x.float()
        return xf * torch.rsqrt(xf.pow(2).mean(-1, keepdim=True).clamp_min(1e-12))

    def _select(self, stored: torch.Tensor, new: torch.Tensor, h: int) -> torch.Tensor:
        B, K, C = stored.shape
        W = self.n_vec
        L = K // W
        cand = torch.cat([stored.reshape(B, L, W, C), new.unsqueeze(1)], dim=1)
        feat = self._rms_halves(cand)                       # [B, L+1, W, C]
        ctx = self._rms_halves(new).mean(1, keepdim=True)   # [B, 1, C]
        ctx = self._rms(ctx).unsqueeze(1)                         # [B, 1, 1, C]
        head = self.score_heads[h]
        learned = head(torch.cat([feat, feat * ctx], dim=-1).to(head.weight.dtype))
        age = torch.cat([torch.arange(L, 0, -1, dtype=torch.float32),
                         torch.zeros(1)]).to(stored.device)
        score = learned.squeeze(-1).float()
        if not self.keep_policy:
            score = score - self.age_prior[h].float() * age[None, :, None]
        s_old = score[:, :L]                                       # [B, L, W]
        q = s_old.argmin(dim=1)                                    # [B, W]
        s_q = s_old.gather(1, q.unsqueeze(1)).squeeze(1)
        s_new = score[:, L]
        accept = s_new > s_q
        p = torch.arange(L, device=stored.device).view(1, L, 1)
        idx = (p + (p >= q.unsqueeze(1)).long()).unsqueeze(-1).expand(B, L, W, C)
        replaced = cand.gather(1, idx)       # drop q, shift the newer rows down, append new
        kept = cand[:, :L]
        hard = torch.where(accept[:, None, :, None], replaced, kept)
        g = torch.sigmoid(s_new - s_q)
        st = (g - g.detach())[:, None, :, None].to(hard.dtype)
        self.last_replace_rate.append(accept.detach().float().mean())
        # share of class decisions that are FIFO's (new in, OLDEST out).  The
        # replace rate cannot show a newer row being evicted instead, which
        # needs a learned gap of only ~beta, not the ~L*beta that drops a write
        self.last_evict_oldest_rate.append((accept & (q == 0)).detach().float().mean())
        # > ~1: the learned score varies across a class by more than one
        # chunk's age penalty, i.e. it can override FIFO
        if not self.keep_policy:
            self.last_learned_over_age.append(
                learned.detach().float().squeeze(-1).std(dim=1).mean()
                / self.age_prior.detach().float()[h].abs().clamp_min(1e-6))
        return (hard + st * (replaced - kept)).reshape(B, K, C)

    # ---- keep_policy (class docstring) ------------------------------------

    def e_scores(self, stored: torch.Tensor, new: torch.Tensor,
                 nov: torch.Tensor) -> torch.Tensor:
        """keep_policy: one fp32 score per candidate E row, [B, stored + new]."""
        with torch.autocast(device_type=new.device.type, enabled=False):
            feat = self._rms(torch.cat([stored, new], dim=1))
            return self.keep_net(feat, new.shape[1], nov).float()

    def rank_keys(self) -> list:
        """keep_ranked: the rule's keys over the recorded rows (stored + new)."""
        return rule_keys(self.keep_mode, self._e_age, novelty_rank(self._e_age, self._e_nov),
                         self._e_nov, self.keep_novel, self.keep_alpha, self.keep_min_new)

    def _keep_e(self, stored: torch.Tensor, new: torch.Tensor) -> torch.Tensor:
        W = self.n_vec
        self._record_e(self.n_slots, new)
        cand = torch.cat([stored, new], dim=1)
        if self.keep_ranked:
            B, N, C = cand.shape
            keep = ranked_keep(self.rank_keys(), self.n_slots)
            out = cand.gather(1, keep.unsqueeze(-1).expand(-1, -1, C))
            held = torch.zeros(B, N, dtype=torch.long, device=cand.device).scatter_(1, keep, 1)
            drop = (held * N + torch.arange(N, device=cand.device)).argsort(dim=1)[:, :N - self.n_slots]
        else:
            out, keep, drop = contested(cand, self.e_scores(stored, new, self._e_nov), self.n_slots)
        self.last_replace_rate.append((keep >= self.n_slots).float().sum(1).mean() / W)
        self.last_evict_oldest_rate.append((drop < W).float().mean())     # 1.0 = FIFO
        # is it still keeping what is unique?  (held, dropped)
        self.last_novelty = (self._e_nov.gather(1, keep).mean(), self._e_nov.gather(1, drop).mean())
        self._e_nov, self._e_age = self._e_nov.gather(1, keep), self._e_age.gather(1, keep)
        return out

    @torch.no_grad()
    def _record_e(self, n_stored: int, new: torch.Tensor) -> None:
        """Append the new write's novelty and age to the stored rows' record."""
        B, W = new.shape[:2]
        nov = torch.zeros(B, W, device=new.device)
        age = torch.ones(B, W, dtype=torch.long, device=new.device)
        if n_stored:
            if self._e_nov is None or self._e_nov.shape != (B, n_stored):
                raise RuntimeError(
                    f"v2_keep_policy / v2_keep_novel_mode: the carry has {n_stored} E rows but this chain's record is "
                    f"{None if self._e_nov is None else tuple(self._e_nov.shape)}: a carry from "
                    "another chain reached a merge (restore the buffer's RING_POINTER_ATTRS with it)")
            nov = novelty(new, self._e_prev)
            # chunk 0 had no past: it takes chunk 1's, as the rule does
            nov = torch.cat([nov if n_stored == W else self._e_nov, nov], dim=1)
            age = torch.cat([self._e_age + 1, age], dim=1)
        self._e_nov, self._e_age, self._e_prev = nov, age, new.detach()

    def merge(self, state: Optional[torch.Tensor],
              new_vecs: torch.Tensor,
              new_latent: Optional[torch.Tensor] = None) -> torch.Tensor:
        """Grow exactly as `gated` does; once full, per-class keep/replace."""
        self.last_replace_rate = []         # one entry per unit, full merges only
        self.last_evict_oldest_rate = []
        self.last_learned_over_age = []
        D = self.hidden_size
        if state is None or state.shape[1] < self.n_slots:
            out = super().merge(state, new_vecs, new_latent)
            if self.keep_novel and not self.keep_ranked:
                return self._join_novel(state, new_vecs,
                                        out[..., D:] if self.carries_latent else None)
            if self.keep_policy or self.keep_ranked:
                self._record_e(0 if state is None else state.shape[1], new_vecs)
            return out
        if new_vecs.shape[1] != self.n_vec:
            raise ValueError(f"merge got {new_vecs.shape[1]} new vectors, buffer "
                             f"writes {self.n_vec}")
        if state.shape[1] != self.n_slots:
            raise ValueError(f"carried state has {state.shape[1]} rows, buffer "
                             f"holds {self.n_slots}")
        cand = self.join_channels(new_vecs, new_latent)
        legacy = self.keep_novel and not self.keep_ranked
        out = [self._keep_e(state[..., u], cand[..., u]) if (self.keep_policy or self.keep_ranked) and h == 0
               else self._select(state[..., u], cand[..., u], h)
               for h, u in enumerate(self._units) if not (legacy and h == 0)]
        self._chunk += 1
        if legacy:
            return self._join_novel(state, new_vecs, out[0] if out else None)
        return out[0] if len(out) == 1 else torch.cat(out, dim=-1)

    # ---- keep_novel (class docstring) -------------------------------------

    def _join_novel(self, state, new_vecs, z):
        e = self._novel_e(None if state is None else state[..., :self.hidden_size], new_vecs)
        return e if z is None else torch.cat([e, z], dim=-1)

    def _novel_e(self, e: Optional[torch.Tensor], new: torch.Tensor) -> torch.Tensor:
        B, W, D = new.shape
        if e is None:
            self._e_blocks, self._e_keep = ((0, W),), None
            return new
        R = e.shape[1]
        if sum(n for _, n in self._e_blocks) != R or self._e_blocks[-1][1] != W:
            raise RuntimeError(
                f"v2_keep_novel: the carry has {R} E rows but this chain's record "
                f"is {self._e_blocks}: a carry from another chain reached a merge "
                "(restore the buffer's RING_POINTER_ATTRS with it)")
        prev = e[:, R - W:]
        # read_probe.novelty_scores: 1 - cos to the previous chunk's same slot.
        # prev is that write as STORED (E cap, bf16), so a near-tie (~1e-5) can
        # break the other way from the probe's raw-write rebuild
        nov = novelty(new, prev)                                           # [B, W]
        # read_probe.top_slots: ties to the lower slot, kept slots ascending
        keep_new = nov.sort(dim=1, descending=True, stable=True).indices[
            :, :self.keep_novel].sort(dim=1).values
        # chunk 0 is scored against chunk 1, as novelty_scores does
        keep_prev = keep_new if self._e_keep is None else self._e_keep
        is_keep = torch.zeros(B, W, dtype=torch.bool, device=e.device).scatter_(1, keep_prev, True)
        perm = ((~is_keep).long() * W + torch.arange(W, device=e.device)).argsort(dim=1)
        prev = prev.gather(1, perm.unsqueeze(-1).expand(-1, -1, D))
        out = torch.cat([e[:, :R - W], prev, new.to(e.dtype)], dim=1)
        blocks = self._e_blocks + ((self._e_blocks[-1][0] + 1, W),)
        self._e_keep = keep_new
        if out.shape[1] > self.n_slots:
            idx, blocks = novel_survivors(blocks, self.keep_novel, self.n_slots)
            out = out.index_select(1, torch.tensor(idx, device=out.device))
        self._e_blocks = blocks
        return out

    @property
    def novel_age_buckets(self) -> int:
        """keep_novel: the most chunk ages E can hold (the newest whole chunk +
        k rows of each older one); 0 when off or ranked (ages differ per lane)."""
        if not self.keep_novel or self.keep_ranked:
            return 0
        return 1 + -(-(self.n_slots - self.n_vec) // self.keep_novel)

    def e_row_ages(self) -> Optional[list]:
        """keep_novel: each carried E row's age in chunks (1 = the newest
        write), in row order; None when off or before the first merge."""
        if self.keep_ranked:
            raise RuntimeError("v2_keep_novel_mode: rows held differ per lane; read the buffer's _e_age")
        if not self.keep_novel or not self._e_blocks:
            return None
        n = self._e_blocks[-1][0] + 1
        return [n - c for c, m in self._e_blocks for _ in range(m)]


#: v2_keep_novel_mode (class docstring, KEEP_RANKED); "novel" = the shipping rule (_novel_e)
KEEP_MODES = ("novel", "ladder", "rr", "global")
#: ladder's guaranteed seats by chunk age 1, 2, ... (1 = the newest); 32 in all
LADDER_SEATS = (8, 5, 4, 3, 3, 3, 2, 2, 2)


def novelty_rank(age: torch.Tensor, nov: torch.Tensor) -> torch.Tensor:
    """Each row's rank by novelty among the rows of its chunk (same age), 0 = the
    most novel, ties to the earlier row.  age, nov [B, N] -> [B, N]."""
    N = age.shape[1]
    same = age.unsqueeze(2) == age.unsqueeze(1)                       # [B, i, j]
    ni, nj = nov.unsqueeze(2), nov.unsqueeze(1)
    earlier = torch.ones(N, N, dtype=torch.bool, device=age.device).tril(-1)   # j < i
    return (same & ((nj > ni) | ((nj == ni) & earlier))).sum(2)


def rule_keys(mode: str, age: torch.Tensor, rank: torch.Tensor, nov: torch.Tensor,
              k: int = 3, alpha: float = 0.75, min_new: int = 0) -> list:
    """Each row's keep priority under a rule (class docstring, KEEP_RANKED): fp64
    keys [B, N], most significant first, larger keeps.  Ties go to the newer
    chunk, then the more novel row.  "novel" is novel_survivors' rank when
    `rank` is the row's place in its block (kept rows first): its regression."""
    age, rank = age.double(), rank.double()
    new = age == 1
    tail = [-age, -rank]
    if mode == "novel":
        return [torch.where(new, 2.0, (rank < k).double())] + tail
    forced = (new & (rank < min_new)).double()
    if mode == "ladder":
        table = torch.tensor((0,) + LADDER_SEATS + (0,), dtype=torch.float64, device=age.device)
        seats = table[age.long().clamp(max=len(LADDER_SEATS) + 1)]
        return [forced, (rank < seats).double(), nov.double()] + tail
    if mode == "rr":
        return [forced, -(rank + 0.5) * age.pow(alpha)] + tail
    if mode == "global":
        return [forced, (new | (rank < k)).double(), nov.double()] + tail
    raise ValueError(f"unknown keep rule {mode!r}; expected one of {KEEP_MODES}")


def ranked_keep(keys: list, K: int) -> torch.Tensor:
    """The K rows with the largest keys (lexicographic, first key first; final
    ties to the earlier row), as ascending row ids [B, K]."""
    B, N = keys[0].shape
    order = torch.arange(N, device=keys[0].device).expand(B, N)
    for key in reversed(keys):                      # stable sorts, least significant first
        order = order.gather(1, key.gather(1, order).sort(dim=1, descending=True, stable=True).indices)
    return order[:, :K].sort(dim=1).values


def novel_survivors(blocks: tuple, k: int, K: int):
    """The keep_novel eviction, read_probe.retain_carry's rank (whole=1) on the
    canonical layout: the newest block, then older blocks' kept rows (their
    first k), newest block first, then the rest, newest block first; within a
    block lower rows rank higher.  Lane-independent: it depends only on the
    blocks.  -> (surviving row indices in order, the blocks they leave)."""
    rank, g, last = [], 0, len(blocks) - 1
    for b, (_, n) in enumerate(blocks):
        for i in range(n):
            rank.append(((2 if b == last else int(i < k), b, -i), g))
            g += 1
    idx = sorted(r for _, r in sorted(rank, reverse=True)[:K])
    held, start, out = set(idx), 0, []
    for c, n in blocks:
        m = sum(r in held for r in range(start, start + n))
        if m:
            out.append((c, m))
        start += n
    return idx, tuple(out)
