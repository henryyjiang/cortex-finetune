"""Pure helpers for the training recipe — the parts of train.py worth testing.

`train.py` cannot be imported on a box without CUDA (device-health check at
import), wandb and torchdata, which is why `tests/` historically re-implemented
its logic instead of calling it — and re-implemented logic tests nothing.
Everything here depends only on torch, so `tests/test_recipe_utils.py` exercises
the code the training run actually executes.

Added 2026-09-14 with the fixes from `../recipe_sweep_findings.md`.
"""
from __future__ import annotations

import math
from typing import Optional, Sequence

import torch


def resolve_warmup_steps(scheduler_args: dict, max_training_steps: int) -> int:
    """LR warmup in steps: `warmup_steps` if set, else `warmup` x the horizon.

    Warmup is the one schedule term that should not scale with the horizon: it
    exists to let Adam's second moment mature and to survive the conversion
    transient, and both are counted in steps.  The inherited `warmup=0.0025`
    gives 125 steps at McLeish's 50,000-step horizon and 764 at B2's 305,176 —
    but only 96 at the post-batch-fix 38,147.  OLMo-2 itself warmed up for 4,000.
    """
    explicit = int(scheduler_args.get("warmup_steps", 0) or 0)
    if explicit > 0:
        return min(explicit, max_training_steps)
    return math.ceil(scheduler_args["warmup"] * max_training_steps)


def fast_forward_indices(
    order: Sequence[int], data_start_step: int, micro_batch_size: int
) -> Optional[list]:
    """The unconsumed tail of a resume's sampler order, or None if nothing to skip.

    `data_start_step` counts dataloader ITEMS (micro-batches), not rows: the row
    cursor is `data_start_step * micro_batch_size`.  With micro_batch_size=1 —
    every cortex run to date — the two coincide, which is why B2's logs read
    `Step: 431736` for 431,732 skipped rows.

    Raises when the cursor is past the end of `order`, which is the launch-blocker
    case: a corpus switch on a resume carries the cursor into a pack that may be
    smaller than it.

    Correctness rests on `order` being a pure function of (seed, len(dataset)) and
    therefore identical on every link of the chain.  A dataset whose length
    changed gets a DIFFERENT permutation, which is why such a link must reset the
    position rather than slice into it.
    """
    if data_start_step <= 1:
        return None
    consumed = data_start_step * micro_batch_size
    if consumed >= len(order):
        raise ValueError(
            f"resume cursor is past the end of the dataset: {consumed:,} rows "
            f"already consumed but the pack holds only {len(order):,}"
        )
    return list(order[consumed:])


def reduce_chunk_losses(
    chunk_losses: Sequence[torch.Tensor],
    chunk_tokens: Sequence[int],
    mode: str = "token",
) -> torch.Tensor:
    """Combine per-chunk token-mean losses into one row loss.

    "token"  weights each chunk by its unmasked-label count, so the result equals
             the token mean over the whole row — what the model's own loss does on
             the non-chunked path, and invariant to how the row was split.
    "chunk"  the pre-2026-09-14 plain mean of per-chunk means.  Equal to "token"
             only when every chunk holds the same number of unmasked labels.

    The weights are plain counts, off the autograd graph, so this changes the
    reduction and nothing else.
    """
    stacked = torch.stack(list(chunk_losses))
    if mode == "chunk":
        return stacked.mean()
    if mode != "token":
        raise ValueError(f"chunk_loss_reduction must be 'token' or 'chunk', got {mode!r}")
    if len(chunk_tokens) != len(chunk_losses):
        raise ValueError(
            f"chunk_tokens has {len(chunk_tokens)} entries for "
            f"{len(chunk_losses)} losses"
        )
    w = torch.tensor(list(chunk_tokens), device=stacked.device, dtype=stacked.dtype)
    return (stacked * w).sum() / w.sum()


def chunk_loss_weights(chunk_tokens: Sequence[int], mode: str = "token") -> list:
    """Per-chunk weights w_i, fixed BEFORE any loss exists, such that
    sum_i w_i * loss_i == reduce_chunk_losses(kept losses, kept tokens, mode),
    where "kept" is the chunks with at least one unmasked label.

    Exists for `window_backward` (train.py cortex_fwd_bwd): backpropagating each
    carry window as it closes needs that window's share of the row loss before
    the later chunks have run, and reduce_chunk_losses only knows its
    normaliser at the end.  A fully-masked chunk gets 0.0 -- it is dropped from
    both the numerator and the denominator there, so 0 here is the same
    arithmetic, not an approximation.  All weights are 0.0 when every chunk is
    masked (the caller's no-backward guard).
    """
    if mode not in ("token", "chunk"):
        raise ValueError(f"chunk_loss_reduction must be 'token' or 'chunk', got {mode!r}")
    tokens = [int(n) for n in chunk_tokens]
    if any(n < 0 for n in tokens):
        raise ValueError(f"negative token count in {tokens}")
    kept = [n for n in tokens if n > 0]
    if not kept:
        return [0.0] * len(tokens)
    if mode == "chunk":
        return [1.0 / len(kept) if n > 0 else 0.0 for n in tokens]
    total = float(sum(kept))
    return [n / total for n in tokens]


def worst_case_num_steps(
    mean_recurrence: int, mean_backprop_depth: int
) -> tuple[int, int]:
    """The `(n_no_grad, k_with_grad)` split that costs the most memory.

    `num_steps_sampler` (train.py:1463) draws `p` from a Poisson-of-lognormal and
    returns `k = min(s, p)`, `n = max(p - s, 0)` with `s = mean_backprop_depth`.
    So **k is hard-capped at s** however far the tail of p runs: the worst case
    for retained activations — the only case an OOM gate may measure — is `k = s`
    exactly, and a smoke that samples instead of pinning it measures a random
    draw from the distribution rather than its ceiling.

    `n` is unbounded above but runs under `no_grad`, so it costs wall-clock and
    not retained graph; it is returned at its mean-recurrence value so the
    smoke's seconds-per-step number stays representative.

    `sheduler_n_k_handler` (train.py:1488) clamps `s` down to the current mean
    recurrence whenever the ramp has not yet reached the backprop depth, so the
    same clamp is applied here — otherwise a smoke run early in the ramp would
    claim a deeper graph than the run can ever build.
    """
    if mean_recurrence < 1:
        mean_recurrence = 1
    k = min(int(mean_backprop_depth), int(mean_recurrence))
    n = max(int(mean_recurrence) - k, 0)
    return n, k


def carry_rows(chunk_index: int, accum_vecs: int, accum_max: int) -> int:
    """Rows of carry a write-once accum buffer presents to chunk `chunk_index`.

    Mirrors `AccumPrefixBuffer.__call__` (cortex_memory/buffers.py:185): rows are
    appended one chunk's worth at a time and FIFO-trimmed to `accum_max`.
    `chunk_index` is 0-based, so chunk 0 reads nothing.

    Worth its own helper because the trim is the branch that
    `b2_retrofit.sbatch:409` designed OUT of existence: the arm sets
    `ACCUM_MAX=256 = 8 x 32`, i.e. `accum_max = cross_chunks * accum_vecs`, with
    the comment "moves WITH cross_chunks".  So the FIFO never fired in training
    and fired on every eval example past 4,096 tokens — half of write-count
    drift.  Carrying that convention to cross_chunks 16 means `accum_max 512`
    and 512 carry rows on the last chunk, which is a memory fact before it is a
    mechanism one: the read at chunk 15 attends over chunk + 512 columns.
    """
    if chunk_index <= 0:
        return 0
    return min(chunk_index * int(accum_vecs), int(accum_max))


def gated_carry_rows(chunk_index: int, n_vec: int, n_slots: int,
                     fill: str = "grow") -> int:
    """Rows a gated ring presents to chunk `chunk_index`.  The twin of
    `carry_rows`, and it is a DIFFERENT function, not the same one with a
    different cap.

    An accum buffer appends and then FIFO-trims, so its width is
    `min(i * W, accum_max)` and the trim is a branch the run can be configured
    never to take.  A gated ring under `fill="grow"` grows the same way for
    exactly one lap and is then PINNED at `n_slots` forever, because merge
    overwrites in place — there is no trim to avoid and no configuration in
    which the width keeps climbing.  Under `fill="init"` the block is
    full-width from chunk 1.

    The two happen to agree while `i * W < n_slots`, which is precisely the
    "first lap is bit-identical to accum" property A1 vs A3' is built on; they
    part company at the chunk where accum would start dropping rows.  Reusing
    `carry_rows` with `accum_max=n_slots` would give the right number by
    accident and the wrong reason, and it would be silently wrong the moment
    `fill="init"` is selected.
    """
    if chunk_index <= 0:
        return 0 if fill == "grow" else int(n_slots)
    if fill != "grow":
        return int(n_slots)
    return min(int(chunk_index) * int(n_vec), int(n_slots))


def select_fwd_bwd_path(non_recurrent_model: bool, cross_chunks: int) -> str:
    """Which forward/backward implementation train.py dispatches to.

    Returns "non_rec", "cortex" (the chunk chain) or "tight" (one whole-row
    forward).  Mirrors train.py's dispatch, and exists as a helper ONLY because
    the condition is the difference between a control and a second experiment.

    Until 2026-09-14 the middle branch read `use_memory AND cross_chunks > 1`,
    so `--cortex.use_memory false` silently turned CHUNKING off as well: the
    no-memory control would have trained on whole 4,096-token rows against the
    memory model's 8x512 chunks.  Chunk length is the biggest lever the ceiling
    probes ever found, so such a run differs in two variables and isolates
    neither.  `use_memory` is deliberately NOT a parameter here: the chunk chain
    already handles a memory-less model, and re-admitting the flag is exactly
    the regression this guards.
    """
    if non_recurrent_model:
        return "non_rec"
    return "cortex" if int(cross_chunks) > 1 else "tight"


def control_has_memory(use_memory: bool, has_cortex: bool) -> bool:
    """True when a run declared no-memory but built the memory module anyway.

    The negative twin of train.py's "use_memory set but cortex is None" guard,
    and the more expensive of the two failures: a memory run that secretly has
    no memory wastes GPU-hours, but a CONTROL that secretly has memory corrupts
    every delta measured against it — the memory model's advantage vanishes and
    the result reads as "memory does not work".  Both look like a healthy loss
    curve, which is why this is checked at step 0 rather than discovered at eval.

    The 16 persisted cortex flags are loaded from the checkpoint's config.json,
    not from the command line, so `--cortex.use_memory false` is one override
    against a config that may still select a mechanism.
    """
    return (not use_memory) and has_cortex


#: Buffer attributes that hold the ring's write pointer (buffers.py merge).
RING_POINTER_ATTRS = ("_chunk", "_z_chunk", "_z_pending", "_e_blocks", "_e_keep", "_e_age",
                      "_e_nov", "_e_prev")


def story_order(n_rows: int, span: int, lanes: int, generator) -> list:
    """Row order for a pack whose stories run over `span` consecutive rows
    (prepare_recall_mix --babi_span): whole stories are shuffled, and each of the
    `lanes` rows of a micro-batch walks ONE story top to bottom, so the memory
    WarmCarry hands on is that story's own past.  span 1 = the plain permutation."""
    blocks = torch.randperm(n_rows // span, generator=generator)
    if span == 1:
        return blocks.tolist()
    blocks = blocks[:len(blocks) // lanes * lanes].view(-1, 1, lanes)
    return (blocks * span + torch.arange(span).view(1, span, 1)).reshape(-1).tolist()


class WarmCarry:
    """B3 deep-memory warm-up: carry each lane's detached memory across
    micro-batches (v2_buffer_handoff.md, option 2: no extra compute).

    `start` returns the memory a micro-batch begins from: with probability `p`
    the previous micro-batch's (if it is the same batch size and continuing it
    starts it with at most `max_chunks` chunks of history), else None.  `end` stores the chain's
    final memory, detached.  The ring pointer travels WITH the memory: it is
    state on the buffer, and any forward that starts from None (validation, an
    eval hook) resets it, so `start` restores the snapshot `end` took.  The
    draw uses its own RNG so the run's global RNG stream -- and with it the
    per-update pairing against `pm-both` -- is unchanged.

    `span` > 1 (2026-12-19, with story_order): no draw.  Micro-batch `pos` starts
    empty when it opens a story (pos % span == 0) and warm inside one.  Drawn
    warm starts hand a row ANOTHER story's memory, which teaches a learned
    eviction that old rows are worthless.
    """

    def __init__(self, p: float, max_chunks: int, n_chunks: int, seed: int = 0,
                 span: int = 1):
        import random
        if not 0.0 <= p < 1.0:
            raise ValueError(f"warm_p must be in [0, 1); got {p}")
        self.p, self.max_chunks, self.n_chunks = float(p), int(max_chunks), int(n_chunks)
        self.span = int(span)
        self.rng = random.Random(seed)
        self.mem = self.ptr = None
        self.depth = 0
        self.n_rows = self.n_warm = self.depth_sum = 0

    def start(self, buf, batch_size: int, pos: int = 0) -> Optional[torch.Tensor]:
        can = self.mem is not None and self.mem.shape[0] == batch_size
        if self.span > 1:
            warm = can and pos % self.span != 0
        else:
            warm = can and self.depth <= self.max_chunks and self.rng.random() < self.p
        if warm:
            for k, v in self.ptr.items():
                setattr(buf, k, list(v) if isinstance(v, list) else v)
        else:
            self.depth = 0
        self.n_rows += 1
        self.n_warm += int(warm)
        self.depth_sum += self.depth
        return self.mem if warm else None

    def end(self, buf, m_cross: Optional[torch.Tensor]) -> None:
        if m_cross is None:
            self.mem, self.depth = None, 0
            return
        self.mem = m_cross.detach()
        self.depth += self.n_chunks
        self.ptr = {k: (list(v) if isinstance(v, list) else v)
                    for k, v in buf.__dict__.items() if k in RING_POINTER_ATTRS}

    def stats(self) -> dict:
        n = max(self.n_rows, 1)
        return {"warm_share": self.n_warm / n, "warm_mean_depth": self.depth_sum / n}


# ---------------------------------------------------------------------------
# L2 `distill` (read_fix_plan_20261116 / probe_plan_20261129 Phase 1, second
# wave): a read objective that needs no task data.  The teacher is the SAME
# weights with the previous chunk verbatim in the window; the student is the
# normal carry-only chunk.  loss_g = CE_g + distill_lambda * KL(teacher || student).
# ---------------------------------------------------------------------------

TEACHER_DETAILS = {"return_logits": True, "return_latents": False,
                   "return_head": False, "return_stats": False}


def distill_teacher_logprobs(model, x_prev: torch.Tensor, x_cur: torch.Tensor,
                             m_in: Optional[torch.Tensor], num_steps,
                             eos_id: Optional[int] = None,
                             params: Optional[dict] = None) -> torch.Tensor:
    """Teacher log-probs for x_cur's positions, [B, S_cur, V] fp32, no grad.

    Input [x_prev | x_cur] with m_in, both picked by the caller.  The original
    L2 passed ALL of chunk g-1 with the carry that ENTERED it, believing 1,024
    tokens sat "inside the base's trained window".  WRONG: the retrofit trained
    AT 1,024, real context there costs the base -0.98 nats, and the carry adds
    columns on top -- babi_distill (2026-12-02) broke on exactly that teacher.
    So x_prev is now distill_prev_slice(chunk g-1, k), and m_in may be the
    student's own carry (teacher = student + the verbatim slice).  A teacher
    without any carry would pull the student AWAY from older rows -- the d 5-8
    read Phase 1 found eroding.  `params` = frozen weights {name: tensor}: the
    student's own module runs with them swapped in (torch.func.functional_call),
    so its buffer state is the live one and nothing has to be deep-copied.

    prefix_write=False: no summary slots, so prefix_unpack never merges -- the
    student's buffer state (ring pointer, v2 diagnostics) is untouched.  The
    cortex goes to eval for the call so training-only carry noise (xbatch swap,
    carry/E dropout) never reaches the teacher.  Call it under the training
    autocast, BEFORE the student's forward of chunk g, so the student's is the
    last forward the diagnostics read.  `model` must be unwrapped (no DDP).
    """
    x = torch.cat([x_prev, x_cur], dim=1)
    cortex = getattr(model, "cortex", None)
    was = cortex.training if cortex is not None else False
    if cortex is not None:
        cortex.eval()
    try:
        with torch.no_grad():
            kw = dict(num_steps=num_steps, m_cross_in=m_in, prefix_write=False,
                      eos_mask=(x == eos_id) if eos_id is not None else None,
                      output_details=TEACHER_DETAILS)
            out = (model(x, **kw) if params is None
                   else torch.func.functional_call(model, params, (x,), kw))
    finally:
        if cortex is not None:
            cortex.train(was)
    return out["logits"][:, -x_cur.shape[1]:].float().log_softmax(-1)


def distill_prev_slice(x_prev: torch.Tensor, k: int) -> torch.Tensor:
    """The teacher's verbatim text: the LAST k tokens of chunk g-1 (k >= its
    length = all of it; k = 0 = none, where x[:, -0:] would be all of it)."""
    return x_prev[:, max(x_prev.shape[1] - int(k), 0):]


def answer_extra(logits: torch.Tensor, labels: torch.Tensor, answer_len: list,
                 weight: float) -> torch.Tensor:
    """What to add to a chunk's token-mean CE so that each answer token (a lane's
    last answer_len labels) counts as `weight` ordinary tokens.  One answer sits
    among 16,384 tokens of a 4-row story, so at weight 1 the learned eviction is
    trained by book text alone, which only wants recent rows."""
    nll = sum(torch.nn.functional.cross_entropy(logits[b, -n:].float(), labels[b, -n:], reduction="sum")
              for b, n in enumerate(answer_len) if n)
    return (weight - 1.0) * nll / (labels != -100).sum().clamp_min(1)


def distill_kl(student_logits: torch.Tensor, teacher_logp: torch.Tensor,
               labels: torch.Tensor) -> torch.Tensor:
    """KL(teacher || student), mean over the tokens the CE scores (labels != -100).

    Same reduction as the model's own token-mean CE, so CE_g + lambda * KL_g
    composes with reduce_chunk_losses / chunk_loss_weights unchanged.
    """
    m = labels != -100
    s = student_logits.float().log_softmax(-1)[m]
    return torch.nn.functional.kl_div(s, teacher_logp[m], log_target=True,
                                      reduction="batchmean")
