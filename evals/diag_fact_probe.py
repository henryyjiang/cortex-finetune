"""
Fact probe -- is a BABILong fact WRITTEN into E / Z, does it SURVIVE to the
question, and is it READ?

diag_babilong_dissect.py measures all of this causally on the whole carry
(teleport / donor / fact_in_window).  It cannot say WHICH channel holds the
fact, or whether a null is a write failure or a read failure.  This tool asks
the representation directly, per channel, on qa1 (one supporting fact: the
queried person's last move).

Per item (fact parsing, chunking and the chain are the dissect's own code):

  WRITE      linear probes (6-way, the six rooms) on what the fact chunk WROTE:
             the 16 E rows and the 16 Z rows the buffer's merge was handed.
               text_bag   mean input embedding of the fact chunk's tokens --
                          the CEILING: what a linear readout of the chunk's
                          own words gets.  Same chunk, same other facts, so
                          the dilution confound is shared with the writes.
               e/z_write  mean of the chunk's 16 written rows
               e/z_slot   one probe per summary slot, best slot reported
                          (a fact held by one slot is not averaged away)
               e/z_prev   the chunk BEFORE the fact chunk: negative control
               shuffled_* the same probe on permuted labels: the null,
                          including the optimism of best-L2 / best-slot.
  SURVIVAL   provenance of every row in the final carry (the one the question
             chunk reads): each row is matched to the write it came from by
             cosine.  v2 keeps rows bit-identical (E is rescaled by the store
             cap, so cosine, not equality), so a valid match is cos > 0.999.
             A blending buffer (cortex-final's gated ring) fails that test and
             SURVIVAL is reported as not identifiable rather than guessed.
               n fact rows surviving, per channel, by fact distance
               final_e/z       probe on the mean of the whole final carry
               final_e/z_fact  probe on the surviving fact rows only
  READ       the final carry of a DONOR item -- same cell, same row count,
             whose story places this item's person in a DIFFERENT room --
             spliced in per channel, scored on this item's question window:
               shift = [NLL(gold) - NLL(donor's room)] under the swap
                       minus the same under the item's own carry
             > 0: the answer moved toward what the donor's memory says, i.e.
             the read USES that channel's content.  Splices: E only (own Z),
             Z only (own E), both.  Also own - nocarry on the gold margin.

HOW TO READ (top to bottom; stop at the first that fails)
  text_bag ~ chance            the chunk itself does not linearly hold the
                               room (dilution) -- the probe is uninformative
  e/z_write ~ e/z_prev, both << text_bag
                               WRITE failure for that channel
  write ok, final_*_fact ok but fact rows rarely survive past ~4 chunks
                               RETENTION / eviction
  rows survive and decode, shift ~ 0
                               READ failure: the fact is there, unused
  shift > 0                    the channel's content reaches the answer

READ PROBE (--read_probe, probe_plan_20261129.md Phase 0): read recovery R
  and the conditions that split a READ failure into addressing / interference
  / use -- the locate test, key geometry, oracle attention, sharpening and the
  oracle rows.  evals/read_probe.py documents each; results land under
  "read_probe" in results.json with a provisional reading line.

ORACLE RETENTION (--restore 2 4 8 16, 2026-12-05): the question reads a carry
  whose fact chunk holds exactly K of its W written rows, put back through the
  buffer's own store (read_probe.restore_carry documents the rule).  Runs on
  every item, those with no surviving fact row included.  Is the d 5-8 failure
  survival (rows back = read back) or the read itself, and how many of a
  chunk's rows does the read need?  Results under "restore", reading line
  pre-registered in read_probe.py (RESTORE_KEEP / RESTORE_AGE / QUORUM_*).

CONTENT-ROW RETENTION (--retain 3,4,5 3,5 0-7 3 5, needs --restore; 2026-12-13):
  per SET, the question reads the E carry of a buffer that keeps the newest
  chunk whole and evicts older chunks' rows outside SET first
  (read_probe.retain_carry), and the fact chunk with only SET's rows back (a
  restore group "set:SET").  Zero updates: the write is the checkpoint's own.
  Results under "retain"; the verdicts are tools/stage1_reading.py Q6.

KEEP RULES (--retain 3,4,5 read:3 novel:3 random:3 --pair_sim, 2026-12-14):
  the same retention with the kept slots FOUND per chunk, not given: each
  older chunk keeps its top-K rows by the next chunk's read attention (read),
  by how far the slot moved from the previous chunk (novel), or at random.
  The read rule captures attention during the chain (read_probe.KeepAttn);
  a veto on the first item refuses the run if the capture moved the chain.
  --pair_sim records, per item, the fact chunk's rows against older chunks
  holding an earlier move of the same person or other people's moves.
  Verdicts: tools/stage1_reading.py Q7.

USAGE
  python evals/diag_fact_probe.py --model_name ckpts/olmo-retrofit-cortex \
      --checkpoint cortex-pm/pm-v2capwarm-long/checkpoint_44558 $SETS \
      --dataset_path data/babilong-1k --lengths 2k 4k 8k 16k \
      --out_dir eval_results/pm/limbs/pm-v2capwarm-long/fact_probe
"""
from __future__ import annotations

import argparse
import contextlib
import io
import json
import os
import random
import re
import sys
import time
from pathlib import Path
from typing import Optional

import torch

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)
sys.path.insert(0, os.path.dirname(_HERE))

from model_utils import (  # noqa: E402
    _unwrap, load_checkpoint, parse_config_overrides, seed_example,
    to_num_steps,
)
from eval_babilong import collect_candidates, load_bucket  # noqa: E402
from diag_babilong_dissect import (  # noqa: E402
    Ambiguous, _Tee, boot_ci, chain_seed, facts_upto, parse_lengths,
    prepare_item, refuse, run_chain, score_condition, world_answer,
)
from read_probe import (  # noqa: E402
    ORACLE_ROWS, RETAIN_WHOLE, KeepAttn, ReadProbe, check_layout, chunk_classes,
    neutral_pool, next_read_scores, novelty_scores, oracle_carry, pair_similarity,
    print_pairs, print_restore, print_retain, print_summary, random_scores,
    restore_carry, retain_carry, summarize, summarize_pairs, summarize_restore,
    summarize_retain, top_slots,
)
from row_anatomy import (  # noqa: E402
    WriteAttn, fact_position, group_slots, print_anatomy, summarize_anatomy,
    within_write,
)
from recipe_utils import RING_POINTER_ATTRS  # noqa: E402


def ring_state(buf) -> dict:
    """The buffer's per-chain record: the ring pointer and v2_keep_novel's E
    blocks, which an age read (carry_age_pos) takes each row's age from."""
    return {k: getattr(buf, k) for k in RING_POINTER_ATTRS if hasattr(buf, k)}


def use_ring_state(buf, snap) -> None:
    """Pass 2 scores a carry long after its chain ran: put its chain's record
    back first (scoring forwards never merge, so nothing else moves)."""
    for k, v in (snap or {}).items():
        setattr(buf, k, v)

PROV_COS = 0.999          # a kept row matches its write to fp32 rounding


# ---------------------------------------------------------------------------
# Pure: probes
# ---------------------------------------------------------------------------

def _fit_lr(X: torch.Tensor, y: torch.Tensor, n_cls: int, l2: float,
            iters: int = 200) -> torch.Tensor:
    """Multinomial logistic regression (with bias) by full-batch LBFGS."""
    n, d = X.shape
    Xb = torch.cat([X, torch.ones(n, 1, dtype=X.dtype)], dim=1)
    W = torch.zeros(d + 1, n_cls, dtype=X.dtype, requires_grad=True)
    opt = torch.optim.LBFGS([W], lr=1.0, max_iter=iters,
                            line_search_fn="strong_wolfe")

    def closure():
        opt.zero_grad()
        loss = torch.nn.functional.cross_entropy(Xb @ W, y) \
            + l2 * W[:-1].pow(2).sum()
        loss.backward()
        return loss

    opt.step(closure)
    return W.detach()


def _logp(X: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    Xb = torch.cat([X, torch.ones(X.shape[0], 1, dtype=X.dtype)], dim=1)
    return torch.log_softmax(Xb @ W, dim=-1)


def cv_probe(X: torch.Tensor, y, n_cls: int, folds: int = 5,
             l2_grid=(1e-4, 1e-3, 1e-2, 1e-1), seed: int = 0,
             return_correct: bool = False) -> dict:
    """K-fold CV accuracy of a linear probe on X [n, d], best L2 on the grid.

    Features are standardized on each training fold.  Best-of-grid is
    optimistic; run the same call on permuted labels for the matching null.
    """
    y = torch.as_tensor(y, dtype=torch.long)
    n = int(y.numel())
    if n < folds * 2:
        return {"n": n, "acc": None, "note": "too few items"}
    X = X.detach().double()
    order = torch.randperm(n, generator=torch.Generator().manual_seed(seed))
    fold_of = torch.empty(n, dtype=torch.long)
    fold_of[order] = torch.arange(n) % folds
    per_l2, hit = {}, {}
    for l2 in l2_grid:
        correct, ll = 0, 0.0
        hit[l2] = torch.zeros(n, dtype=torch.bool)
        for k in range(folds):
            tr, te = fold_of != k, fold_of == k
            mu, sd = X[tr].mean(0), X[tr].std(0).clamp_min(1e-8)
            W = _fit_lr((X[tr] - mu) / sd, y[tr], n_cls, l2)
            lp = _logp((X[te] - mu) / sd, W)
            hit[l2][te] = lp.argmax(-1) == y[te]
            correct += int((lp.argmax(-1) == y[te]).sum())
            ll += float(-lp.gather(1, y[te][:, None]).sum())
        per_l2[l2] = {"acc": correct / n, "logloss": ll / n}
    best = max(per_l2, key=lambda k: per_l2[k]["acc"])
    counts = torch.bincount(y, minlength=n_cls).double()
    out = {"n": n, "acc": per_l2[best]["acc"],
           "logloss": per_l2[best]["logloss"], "l2": best,
           "majority": float(counts.max() / n), "per_l2": per_l2}
    if return_correct:
        out["correct"] = hit[best].tolist()
    return out


def slot_probe(X: torch.Tensor, y, n_cls: int, **kw) -> dict:
    """X [n, W, d]: one probe per summary slot (slot j is the same column on
    every item), best slot reported.  A fact held by one slot is not averaged
    away.  Best-of-W adds optimism: compare with the same call on permuted
    labels."""
    per = [cv_probe(X[:, j], y, n_cls, **kw) for j in range(X.shape[1])]
    accs = [p["acc"] for p in per]
    if any(a is None for a in accs):
        return {"n": per[0]["n"], "acc": None, "note": "too few items"}
    j = max(range(len(accs)), key=accs.__getitem__)
    corr = [p.pop("correct") for p in per if "correct" in p]
    out = {**per[j], "best_slot": j, "per_slot_acc": accs}
    if corr:
        out["per_slot_correct"] = corr
    return out


# ---------------------------------------------------------------------------
# Pure: provenance, splices, donors
# ---------------------------------------------------------------------------

def provenance(final_rows: torch.Tensor, writes: list) -> dict:
    """Match each final carry row [R, D] to the write it came from.

    writes[c] is chunk c's [W, D] write for this channel.  Returns per-row
    chunk index, slot, best cosine, and whether every match is exact enough
    to call it provenance (a blended row matches nothing at PROV_COS).
    """
    W = writes[0].shape[0]
    bank = torch.nn.functional.normalize(torch.cat(writes, 0).float(), dim=-1)
    fr = torch.nn.functional.normalize(final_rows.float(), dim=-1)
    cos, idx = (fr @ bank.T).max(dim=1)
    return {"chunk": (idx // W).tolist(), "slot": (idx % W).tolist(),
            "cos": cos.tolist(), "valid": bool((cos > PROV_COS).all())}


def splice(own: torch.Tensor, donor: torch.Tensor, hidden: int,
           which: str) -> torch.Tensor:
    """own/donor [B, R, D*] carries; replace E ('e'), Z ('z') or both."""
    if own.shape != donor.shape:
        raise ValueError(f"donor carry {tuple(donor.shape)} != own "
                         f"{tuple(own.shape)}")
    if which == "both":
        return donor.clone()
    if own.shape[-1] != 2 * hidden:
        raise ValueError("per-channel splice needs a dual-channel carry")
    e = (donor if which == "e" else own)[..., :hidden]
    z = (donor if which == "z" else own)[..., hidden:]
    return torch.cat([e, z], dim=-1)


def donor_answer(task: str, donor: dict, entity: str):
    """Where the donor's priming chunks put `entity` -> (room, distance)."""
    facts = facts_upto(donor, donor["n_prime_chunks"] - 1)
    ans, support = world_answer(task, facts, entity)
    if ans is None or not support:
        return None, None
    last = facts[support[-1]]
    chunk = donor["fact_chunks"][donor["facts"].index(last)][0]
    return ans, donor["n_prime_chunks"] - chunk


def pick_swap_donor(item: dict, pool: list, rng: random.Random):
    """Same carry row count; the donor's story must put this item's person in
    a known room different from this item's gold."""
    ok = []
    for d in pool:
        if d["id"] == item["id"] or d["rows"] != item["rows"]:
            continue
        ans, dist = donor_answer(item["task"], d, item["entity"])
        if ans is None or ans.lower() == item["gold"].lower():
            continue
        ok.append((d, ans, dist))
    if not ok:
        return None
    ok.sort(key=lambda t: t[0]["id"])
    return rng.choice(ok)


def dist_band(d: int) -> str:
    return "1" if d <= 1 else "2-4" if d <= 4 else "5-8" if d <= 8 else "9+"


def cand_nll(ranked) -> dict:
    return {r["text"].lower(): r["nll_sum"] for r in ranked}


def gold_nll(ranked, gold: str) -> float:
    return cand_nll(ranked)[gold.lower()]


# ---------------------------------------------------------------------------
# Read probe (--read_probe): per item, and the first-item vetoes
# ---------------------------------------------------------------------------

@torch.no_grad()
def scoring_forward(model, prompt_ids, m_cross, num_steps, example_id):
    """score_continuation's forward (prefix_write=False: no merge, so the ring
    pointer cannot move) on the prompt alone, for the capture pass."""
    seed_example(example_id)
    device = next(model.parameters()).device
    pos = torch.arange(prompt_ids.shape[1], device=device).unsqueeze(0)
    model(input_ids=prompt_ids.to(device), num_steps=num_steps,
          position_ids=pos, m_cross_in=m_cross, return_m_cross=False,
          prefix_write=False, prefix_read=True)


def read_probe_item(model, tok, probe, it, final, writes, prov, hidden, dual,
                    cands, num_steps, alphas) -> dict:
    """Gold NLLs under fact-in-window, oracle attention, sharpening and the
    oracle rows, plus the capture pass (P1/P4).  `probe` None = a model the
    attention replica cannot shadow: the row conditions still run."""
    src = it["src_chunk"]

    def nll(ids, m):
        return gold_nll(score_condition(model, tok, ids, cands, num_steps, m,
                                        it["id"]), it["gold"])
    out = {"nll": {}, "skips": []}
    if it["fiw_ids"] is not None:
        out["nll"]["fiw"] = nll(it["fiw_ids"], final)
        out["fiw_matched"] = bool(it["fiw"].get("length_matched"))
    chans = ["e", "z"] if dual else ["e"]
    if not all(prov[ch]["valid"] for ch in chans):
        out["skips"].append("provenance_invalid")       # a blending buffer
        return out
    R = int(final.shape[1])
    fact = {"E": [r for r, c in enumerate(prov["e"]["chunk"]) if c == src]}
    if dual:
        fact["Z"] = [R + r for r, c in enumerate(prov["z"]["chunk"]) if c == src]
    out["n_fact_rows"] = {k: len(v) for k, v in fact.items()}
    if not any(fact.values()):
        out["skips"].append("no_fact_row")
        return out
    if probe is not None:
        probe.fact, probe.rec, probe.capture_A = fact, {}, True
        try:
            with probe:
                scoring_forward(model, it["final_ids"], final, num_steps, it["id"])
        finally:
            probe.capture_A = False
        out["locate"] = probe.rec
        probe.force_explicit = True
        try:
            probe.mode = "oracle"
            with probe:
                out["nll"]["oracle_attn"] = nll(it["final_ids"], final)
            probe.mode = "sharpen"
            out["sharpen_cands"] = {}
            for a in alphas:
                probe.alpha = a
                with probe:
                    ranked = score_condition(model, tok, it["final_ids"], cands,
                                             num_steps, final, it["id"])
                out["nll"][f"sharpen_{a:g}"] = gold_nll(ranked, it["gold"])
                # every candidate, so the swap pass can read top-1 and the
                # sharpened donor's pull (P5 control)
                out["sharpen_cands"][f"{a:g}"] = {"own": cand_nll(ranked)}
        finally:
            probe.mode, probe.force_explicit, probe.alpha = None, False, 1.0
    classes = chunk_classes(it["facts"], it["fact_chunks"], src, it["entity"])
    fin = final[0].detach().float().cpu()
    channels, counts = [], {}
    for ch, sl, w in (("e", slice(0, hidden), 0), ("z", slice(hidden, None), 1)):
        if ch not in chans:
            continue
        rows = prov[ch]["chunk"]
        cls = [classes.get(c, "neutral") for c in rows]
        counts[ch] = {k: cls.count(k) for k in
                      ("fact", "conflict", "distract", "neutral")}
        pool = neutral_pool([wr[w] for wr in writes], rows, classes,
                            it["n_prime_chunks"])
        channels.append((sl, cls, pool))
    out["row_classes"] = counts
    for name, keep in ORACLE_ROWS.items():
        m = oracle_carry(fin, channels, keep)
        if m is None:
            out["skips"].append(f"{name}:no_neutral_chunk")
            continue
        out["nll"][name] = nll(it["final_ids"],
                               m[None].to(device=final.device, dtype=final.dtype))
    return out


def run_vetoes(model, tok, probe, cortex, it, final, hidden, dual, cands,
               num_steps) -> dict:
    """On the first probed item, before any number is kept: the replica is
    transparent, the explicit P @ V path matches SDPA, alpha 1 and oracle-onto-
    ALL-rows are no-ops, and the packed E block is the carry's rows in order.
    Returns the measurements; refuses on any failure."""
    def nll(m=final):
        return gold_nll(score_condition(model, tok, it["final_ids"], cands,
                                        num_steps, m, it["id"]), it["gold"])
    R = int(final.shape[1])
    v = {"plain": nll()}
    with probe:
        v["replica"] = nll()
    probe.force_explicit = True
    try:
        with probe:
            v["explicit"] = nll()
        probe.mode, probe.alpha = "sharpen", 1.0
        with probe:
            v["alpha1"] = nll()
        probe.mode = "oracle"
        probe.fact = {"E": list(range(R))}
        if dual:
            probe.fact["Z"] = list(range(R, 2 * R))
        with probe:
            v["oracle_all"] = nll()
    finally:
        probe.mode, probe.force_explicit, probe.fact = None, False, {}
    v["layout"] = check_layout(
        model, cortex, it["final_ids"], final,
        lambda ids, m: scoring_forward(model, ids, m, num_steps, it["id"]),
        hidden, dual)
    lay, fails = v["layout"], []
    if abs(v["replica"] - v["plain"]) > 1e-5:
        fails.append(f"replica moved the gold NLL {v['plain']:.6f} -> {v['replica']:.6f}")
    if abs(v["explicit"] - v["plain"]) > 1e-3:
        fails.append(f"explicit P@V path is {v['explicit'] - v['plain']:+.2e} nats off SDPA")
    for k in ("alpha1", "oracle_all"):
        if abs(v[k] - v["explicit"]) > 1e-4:
            fails.append(f"identity edit {k} moved the NLL by {v[k] - v['explicit']:+.2e}")
    if lay["nE"] != R or (dual and lay["nZ"] != R):
        fails.append(f"packed nE={lay['nE']} nZ={lay['nZ']} for a {R}-row carry")
    if lay["min_cos_e"] < PROV_COS:
        fails.append(f"packed E block is not the carry's rows in order "
                     f"(min cos {lay['min_cos_e']:.4f})")
    if fails:
        refuse("read-probe veto: " + "; ".join(fails))
    print(f"[read_probe vetoes] plain {v['plain']:.6f} replica {v['replica']:.6f} "
          f"explicit {v['explicit']:.6f} alpha1 {v['alpha1']:.6f} oracle_all "
          f"{v['oracle_all']:.6f}; layout {lay}", flush=True)
    return v


def restore_veto(final, prov, writes, src, hidden, dual, store) -> dict:
    """A KEPT fact row, re-put from its write through the store, must come out
    as the row the buffer stored -- else a restored row is not what retention
    would have kept.  Refuses past 1e-4 relative on any row (fp32 rescale
    rounding is ~1e-7)."""
    fin, out = final[0], {}
    for ch, sl, w in (("e", slice(0, hidden), 0), ("z", slice(hidden, None), 1)):
        if ch == "z" and not dual:
            continue
        rows = [r for r, c in enumerate(prov[ch]["chunk"]) if c == src]
        r, s = rows[0], prov[ch]["slot"][rows[0]]
        m = fin.clone()
        m[r, sl] = writes[src][w][s].to(device=m.device, dtype=m.dtype)
        st = store(m[None])[0]
        out[ch] = float(((st - fin).float().norm(dim=-1)
                         / fin.float().norm(dim=-1).clamp_min(1e-12)).max())
        if out[ch] > 1e-4:
            refuse(f"restore veto: a kept {ch.upper()} row re-put through the store "
                   f"is {out[ch]:.2e} (relative) off the stored carry")
    print(f"[restore veto] re-put kept fact row vs stored carry: {out}", flush=True)
    return out


def keep_rules(rules: dict, e_w: list, states: list, hidden: int, W: int,
               keep_attn, seed: int) -> dict:
    """{name: {chunk: kept slots}} per keep rule (read_probe.top_slots).
    read: the next chunk's attention, from keep_attn's capture of this chain,
    attributed through each intermediate carry's provenance; novel: slot
    movement; random: seeded."""
    n, scores, out = len(e_w), {}, {}
    for name, (rule, k) in rules.items():
        if rule not in scores:
            if rule == "novel":
                scores[rule] = novelty_scores(e_w)
            elif rule == "random":
                scores[rule] = random_scores(n, W, seed)
            else:
                provs = []
                for q, st in enumerate(states[:-1]):          # states[q]: forward q + 1 reads it
                    p = provenance(st[0].detach().float().cpu()[:, :hidden], e_w[:q + 1])
                    provs.append(list(zip(p["chunk"], p["slot"],
                                          [c > PROV_COS for c in p["cos"]])))
                scores[rule] = next_read_scores(keep_attn.masses(), provs, n, W)
        out[name] = top_slots(scores[rule], k)
    return out


def restore_item(model, tok, it, final, writes, prov, hidden, dual, cands,
                 num_steps, ks, own_ranked, store, seed, fiw=None,
                 groups=None, retain=None) -> dict:
    """Gold NLL and top-1 with the fact chunk holding exactly K of its W rows,
    per K (read_probe.restore_carry), per slot group, and per retention set
    (read_probe.retain_carry, E only).  An unchanged carry reuses the own
    score.  fiw: the read probe's fact-in-window NLL when it already ran."""
    def ranked_of(ids, m):
        return score_condition(model, tok, ids, cands, num_steps, m, it["id"])
    out = {"fiw": fiw, "k": {}, "skips": []}
    if out["fiw"] is None and it["fiw_ids"] is not None:
        out["fiw"] = gold_nll(ranked_of(it["fiw_ids"], final), it["gold"])
    chans = ["e", "z"] if dual else ["e"]
    if not all(prov[ch]["valid"] for ch in chans):
        out["skips"].append("provenance_invalid")       # a blending buffer
        return out
    src = it["src_chunk"]
    classes = chunk_classes(it["facts"], it["fact_chunks"], src, it["entity"])
    W = int(writes[src][0].shape[0])
    perm = torch.randperm(W, generator=torch.Generator().manual_seed(seed)).tolist()
    fin = final[0].detach().float().cpu()
    channels = []
    for ch, sl, w in (("e", slice(0, hidden), 0), ("z", slice(hidden, None), 1)):
        if ch in chans:
            pool = neutral_pool([wr[w] for wr in writes], prov[ch]["chunk"],
                                classes, it["n_prime_chunks"])
            channels.append((sl, prov[ch]["chunk"], prov[ch]["slot"],
                             writes[src][w], pool))
    for k in ks:
        if k > W:                        # a narrower write (WRITE_W=4): K = W already holds it all
            out["skips"].append(f"restore_{k}:wider_than_write")
            continue
        built = restore_carry(fin, channels, src, perm[:min(k, W)])
        if built is None:
            out["skips"].append(f"restore_{k}:unbuildable")
            continue
        m, info = built
        changed = any(i["restored"] or i["neutral_fill"] for i in info)
        ranked = own_ranked if not changed else ranked_of(
            it["final_ids"], store(m[None].to(device=final.device, dtype=final.dtype)))
        evicted = {}
        for i in info:
            for c in i["evicted_chunks"]:
                kind = classes.get(c, "neutral")
                evicted[kind] = evicted.get(kind, 0) + 1
        out["k"][str(k)] = {"nll": gold_nll(ranked, it["gold"]),
                            "top1": margins(ranked, cands, it["gold"])["top1"],
                            "changed": changed,
                            "restored": [i["restored"] for i in info],
                            "neutral_fill": [i["neutral_fill"] for i in info],
                            "evicted": evicted}
    # row anatomy: only one GROUP of the fact chunk's rows back (row_anatomy.py)
    for name, slots in (groups or {}).items():
        built = restore_carry(fin, channels, src, slots)
        if built is None:
            out["skips"].append(f"group_{name}:unbuildable")
            continue
        m, info = built
        changed = any(i["restored"] or i["neutral_fill"] for i in info)
        ranked = own_ranked if not changed else ranked_of(
            it["final_ids"], store(m[None].to(device=final.device, dtype=final.dtype)))
        out.setdefault("groups", {})[name] = {
            "nll": gold_nll(ranked, it["gold"]),
            "top1": margins(ranked, cands, it["gold"])["top1"],
            "changed": changed, "slots": list(slots)}
    # content-row retention: E only, Z left as the buffer stored it.  slots is
    # one list for every chunk (a SET) or {chunk: slots} (a keep rule)
    e, sl = prov["e"], slice(0, hidden)
    natural = {e["chunk"][r] for r in range(fin.shape[0]) if bool(fin[r, sl].abs().sum() > 0)}
    # the question's own carry holds an earlier move of the same person (Q9/Q10 split)
    out["conflict_own"] = any(classes.get(c) == "conflict" for c in natural)
    old = range(len(writes) - RETAIN_WHOLE)
    for name, slots in (retain or {}).items():
        m, info = retain_carry(fin, sl, e["chunk"], e["slot"], [w[0] for w in writes], slots)
        ranked = own_ranked if not info["changed"] else ranked_of(
            it["final_ids"], store(m[None].to(device=final.device, dtype=final.dtype)))
        held = set(info["row_chunks"])
        keep = (lambda c: slots[c]) if isinstance(slots, dict) else (lambda c: slots)
        picked = [0] * W
        for c in old:
            for s in keep(c):
                picked[s] += 1
        out.setdefault("retain", {})[name] = {
            "nll": gold_nll(ranked, it["gold"]),
            "top1": margins(ranked, cands, it["gold"])["top1"],
            "changed": info["changed"], "fact_rows": info["row_chunks"].count(src),
            "n_chunks": len(held),
            "conflict": any(classes.get(c) == "conflict" for c in held),
            "conflict_natural": any(classes.get(c) == "conflict" for c in natural),
            "fact_slots": list(keep(src)) if src in old else None, "picked": picked}
    return out


# ---------------------------------------------------------------------------
# Model side
# ---------------------------------------------------------------------------

class WriteRecorder:
    """Wraps buf.merge to keep each chunk's (E, Z) write, as handed to the
    buffer -- before keep/replace or the E store cap touch it."""

    def __init__(self, buf):
        self.buf, self.orig, self.writes = buf, buf.merge, []

        def merge(state, new_vecs, new_latent=None):
            self.writes.append((
                new_vecs[0].detach().float().cpu(),
                None if new_latent is None
                else new_latent[0].detach().float().cpu()))
            return self.orig(state, new_vecs, new_latent)
        buf.merge = merge

    def reset(self):
        self.writes = []


def margins(ranked, cands, gold: str, other: Optional[str] = None) -> dict:
    nll = {r["text"].lower(): r["nll_sum"] for r in ranked}
    g = gold.lower()
    out = {"gold_margin": nll[g] - min(v for k, v in nll.items() if k != g),
           "top1": min(nll, key=nll.get) == g}
    if other is not None:
        out["shift"] = nll[g] - nll[other.lower()]
        out["picks_other"] = min(nll, key=nll.get) == other.lower()
    return out


def parse_args(argv=None):
    p = argparse.ArgumentParser("BABILong qa1 fact probe: write / survival / read")
    p.add_argument("--model_name", required=True)
    p.add_argument("--checkpoint", default=None)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--dataset_path", default=None)
    p.add_argument("--dataset_repo", default="RMT-team/babilong-1k-samples")
    p.add_argument("--lengths", nargs="+", default=["2k", "4k", "8k", "16k"])
    p.add_argument("--max_items", type=int, default=200,
                   help="items with the fact OUTSIDE the question window, per "
                        "length (ambiguous / in-window rows do not count)")
    p.add_argument("--T", type=int, default=8)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--num_chunks", type=int, default=8)
    p.add_argument("--max_new_tokens", type=int, default=12)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--boot", type=int, default=2000)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--allow_key_mismatch", action="store_true")
    p.add_argument("--read_probe", action="store_true",
                   help="Phase 0 read probe (evals/read_probe.py): R, locate, "
                        "key geometry, oracle attention, sharpening, oracle rows")
    p.add_argument("--alphas", type=float, nargs="+", default=[1.5, 2.0],
                   help="sharpening factors on the carry logits (P5)")
    p.add_argument("--read_sites", default=None,
                   help="comma list of block labels the locate verdict uses "
                        "(default: every core layer at the last two iterations)")
    p.add_argument("--anatomy", action="store_true",
                   help="row anatomy (evals/row_anatomy.py): within-write "
                        "similarity, per-slot decoding by the fact's segment, "
                        "write attention; with --restore, the group coverage")
    p.add_argument("--restore_groups", type=int, nargs=2, default=None,
                   metavar=("SEGMENTS", "GLOBAL"),
                   help="with --restore: also restore only one group of the fact "
                        "chunk's rows, groups from the local write map "
                        "(cortex_memory/write_local.py), e.g. 4 4")
    p.add_argument("--restore", type=int, nargs="+", default=None, metavar="K",
                   help="oracle retention: score the question with the fact "
                        "chunk holding exactly K of its W written rows per "
                        "channel (K >= W = the full set), e.g. 2 4 8 16")
    p.add_argument("--retain", type=parse_retain, nargs="+", default=None,
                   metavar="SET|RULE:K",
                   help="with --restore: content-row retention per slot SET "
                        "(read_probe.retain_carry), e.g. 3,4,5 3,5 0-7 3 5, or per "
                        f"keep rule RULE:K (each older chunk keeps its top-K rows; "
                        f"RULE one of {KEEP_RULES}), e.g. read:3 novel:3 random:3")
    p.add_argument("--pair_sim", action="store_true",
                   help="per item, the fact chunk's rows vs older chunks holding an "
                        "earlier move of the same person / other people's moves "
                        "(read_probe.pair_similarity)")
    return p.parse_args(argv)


KEEP_RULES = ("read", "novel", "random")


def parse_retain(spec: str):
    """A slot SET ('3,4,5', '0-7') -> its sorted slots; a keep rule 'RULE:K'
    -> (RULE, K)."""
    rule, sep, k = spec.partition(":")
    if not sep:
        return parse_slot_set(spec)
    if rule not in KEEP_RULES or not k.isdigit() or int(k) < 1:
        raise argparse.ArgumentTypeError(
            f"keep rule {spec!r}: want RULE:K, RULE in {KEEP_RULES}, K >= 1")
    return rule, int(k)


def retain_name(spec) -> str:
    return f"{spec[0]}:{spec[1]}" if isinstance(spec, tuple) else ",".join(map(str, spec))


def parse_slot_set(spec: str) -> list:
    """'3,4,5' / '0-7' / '3' -> sorted unique slots."""
    out = set()
    for part in spec.split(","):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    if not out:
        raise argparse.ArgumentTypeError(f"empty slot set {spec!r}")
    return sorted(out)


def main(argv=None) -> int:
    args = parse_args(argv)
    task = "qa1"
    t0 = time.time()
    lengths = parse_lengths(args.lengths)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    num_steps = to_num_steps(args.T)
    overrides = parse_config_overrides(args.set)
    cands_by_len = {}
    for L in lengths:
        c = collect_candidates(load_bucket(task, L, args.dataset_path,
                                           args.dataset_repo))
        if not c:
            refuse(f"{task}/{L}: empty candidate set")
        cands_by_len[L] = c
    rooms = sorted({c.lower() for cs in cands_by_len.values() for c in cs})
    cls = {r: i for i, r in enumerate(rooms)}

    cap = io.StringIO()
    with contextlib.redirect_stdout(_Tee(sys.stdout, cap)):
        model, cfg = load_checkpoint(args.checkpoint, args.model_name, None,
                                     getattr(torch, args.dtype), device,
                                     config_overrides=overrides or None)
    inner = _unwrap(model)
    cortex = getattr(inner, "cortex", None)
    buf = getattr(cortex, "prefix", None) if cortex is not None else None
    if buf is None:
        refuse("no prefix buffer: this probe needs a memory arm")
    if not args.checkpoint:
        refuse("no --checkpoint overlay: the trained cortex would be wiped")
    m = re.search(r"\[load\] overlaid .*?: (\d+) missing / (\d+) unexpected",
                  cap.getvalue())
    if not m:
        refuse("could not confirm the overlay ('[load] overlaid' line missing)")
    if (int(m.group(1)) or int(m.group(2))) and not args.allow_key_mismatch:
        refuse(f"overlay: {m.group(1)} missing / {m.group(2)} unexpected keys "
               f"-- the graft was built without this arm's --set geometry")
    hidden = int(buf.hidden_size)
    dual = bool(getattr(buf, "carries_latent", False))
    wte = inner.get_input_embeddings().weight
    print(f"[arm] {type(buf).__name__} n_vec={buf.n_vec} "
          f"n_slots={getattr(buf, 'n_slots', '?')} dual={dual} hidden={hidden}",
          flush=True)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(args.model_name)
    rec = WriteRecorder(buf)
    # the buffer's store (E cap) for put-back rows; a stub cortex has none
    store = getattr(cortex, "_store_e", None) or (lambda s: s)
    restore_vetoes, W_write = None, None
    probe, vetoes = None, None
    if args.read_probe:
        if hasattr(inner, "transformer"):
            probe = ReadProbe(inner, args.T)
        else:
            print("[read_probe] no transformer to shadow: attention conditions "
                  "(locate, oracle_attn, sharpen) skipped", flush=True)

    n_seg, n_glob = args.restore_groups or (4, 4)
    if args.restore_groups and not args.restore:
        refuse("--restore_groups needs --restore: the groups are oracle restores")
    if args.retain and not args.restore:
        refuse("--retain needs --restore: its R needs the restore's fact-in-window score")
    retain_sets = {retain_name(s): s for s in (args.retain or [])}
    rules = {n: s for n, s in retain_sets.items() if isinstance(s, tuple)}
    keep_attn, keep_veto = None, None
    if any(r == "read" for r, _ in rules.values()):
        if getattr(cortex, "write_segments", 0) or not hasattr(inner, "transformer"):
            refuse("--retain read:K needs the attention replica on a plain causal "
                   "model (a .transformer, no local write mask)")
        keep_attn = KeepAttn(inner, args.T)
    wattn = None
    if args.anatomy:
        if getattr(cortex, "write_segments", 0):
            print("[anatomy] local write arm: its mask fixes the write attention, and "
                  "the attention replica reproduces only plain causal attention -- "
                  "write attention skipped", flush=True)
        elif hasattr(inner, "transformer"):
            wattn = WriteAttn(inner, args.T, n_seg)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    items, skipped = [], {}
    feats = {k: [] for k in ("text_bag", "e_write", "z_write", "e_rows",
                             "z_rows", "final_e", "final_z")}
    prev = {"e_prev": [], "z_prev": [], "y": []}
    fact_rows = {"e": [], "z": [], "y_e": [], "y_z": []}

    # ---- pass 1: chains, writes, provenance, own / nocarry scores ----------
    for L in lengths:
        n_ok = 0
        for row_idx, ex in enumerate(load_bucket(task, L, args.dataset_path,
                                                 args.dataset_repo)):
            if n_ok >= args.max_items:
                break
            try:
                it = prepare_item(tok, task, L, row_idx, ex, args.seq_len,
                                  args.max_new_tokens, args.num_chunks, rooms)
            except Ambiguous as e:
                skipped[e.reason] = skipped.get(e.reason, 0) + 1
                continue
            if it["src_chunk"] is None:
                skipped["fact_in_window"] = skipped.get("fact_in_window", 0) + 1
                continue
            if keep_attn is not None and keep_veto is None:
                # capture must leave the chain as it was: one plain chain first
                torch.manual_seed(chain_seed(args.seed, it["id"]))
                plain = run_chain(model, it["prime_chunks"], num_steps, device, buf=buf)[-1]
            torch.manual_seed(chain_seed(args.seed, it["id"]))
            rec.reset()
            if keep_attn is not None:
                keep_attn.reset()
                with keep_attn:
                    states = run_chain(model, it["prime_chunks"], num_steps, device,
                                       buf=buf)
                if keep_veto is None:
                    keep_veto = float((states[-1] - plain).float().norm()
                                      / plain.float().norm().clamp_min(1e-12))
                    if keep_veto > 1e-4:
                        refuse(f"keep-rule veto: the attention capture moved the "
                               f"chain's final carry by {keep_veto:.2e} (relative)")
                    print(f"[keep veto] captured chain vs plain chain: {keep_veto:.2e}",
                          flush=True)
            else:
                states = run_chain(model, it["prime_chunks"], num_steps, device,
                                   buf=buf)
            if getattr(cortex, "write_segments", 0) and not getattr(cortex, "_write_local_n", 0):
                refuse("write_segments is on but no forward applied the local write "
                       "mask: the modeling file in the model dir predates "
                       "write_attn_mask (copy convert_pretrained_model's over it)")
            if len(rec.writes) != it["n_prime_chunks"]:
                raise RuntimeError(f"{len(rec.writes)} merges recorded for "
                                   f"{it['n_prime_chunks']} priming chunks")
            final = states[-1]
            ring = ring_state(buf) if buf is not None else None
            src, y = it["src_chunk"], cls[it["gold"].lower()]
            e_w = [w[0] for w in rec.writes]
            z_w = [w[1] for w in rec.writes] if dual else None
            W_write = int(e_w[src].shape[0])
            fixed = [s for s in retain_sets.values() if not isinstance(s, tuple)]
            if fixed and max(max(s) for s in fixed) >= W_write:
                refuse(f"--retain {list(retain_sets)} names a slot outside the "
                       f"{W_write}-row write")
            if any(k >= W_write for _, k in rules.values()):
                refuse(f"--retain {list(rules)}: K must be under the {W_write}-row "
                       f"write (K = W keeps every row: plain FIFO)")
            chunk_ids = it["prime_chunks"][src][0]
            fpos = fact_position(it, src, int(chunk_ids.numel()), n_seg)
            feats["text_bag"].append(wte[chunk_ids.to(wte.device)].detach()
                                     .float().mean(0).cpu())
            feats["e_write"].append(e_w[src].mean(0))
            feats["e_rows"].append(e_w[src])
            fin = final[0].detach().float().cpu()
            feats["final_e"].append(fin[:, :hidden].mean(0))
            if dual:
                feats["z_write"].append(z_w[src].mean(0))
                feats["z_rows"].append(z_w[src])
                feats["final_z"].append(fin[:, hidden:].mean(0))
            if src >= 1:
                prev["e_prev"].append(e_w[src - 1].mean(0))
                if dual:
                    prev["z_prev"].append(z_w[src - 1].mean(0))
                prev["y"].append(y)

            prov = {"e": provenance(fin[:, :hidden], e_w)}
            if dual:
                prov["z"] = provenance(fin[:, hidden:], z_w)
            surv = {}
            for ch, pv in prov.items():
                keep = [r for r, c in enumerate(pv["chunk"]) if c == src]
                surv[ch] = {"valid": pv["valid"], "n_fact_rows": len(keep),
                            "min_cos": min(pv["cos"])}
                if pv["valid"] and keep:
                    sl = slice(0, hidden) if ch == "e" else slice(hidden, None)
                    fact_rows[ch].append(fin[keep, sl].mean(0))
                    fact_rows[f"y_{ch}"].append(y)

            own = score_condition(model, tok, it["final_ids"], cands_by_len[L],
                                  num_steps, final, it["id"])
            none = score_condition(model, tok, it["final_ids"], cands_by_len[L],
                                   num_steps, None, it["id"])
            rp = None
            if args.read_probe:
                fact_seen = any(surv[ch]["n_fact_rows"] for ch in surv)
                if probe is not None and vetoes is None and fact_seen and \
                        all(pv["valid"] for pv in prov.values()):
                    vetoes = run_vetoes(model, tok, probe, cortex, it, final,
                                        hidden, dual, cands_by_len[L], num_steps)
                rp = read_probe_item(model, tok, probe, it, final, rec.writes,
                                     prov, hidden, dual, cands_by_len[L],
                                     num_steps, args.alphas)
            rs = None
            if args.restore:
                if restore_vetoes is None and all(
                        pv["valid"] and src in pv["chunk"] for pv in prov.values()):
                    restore_vetoes = restore_veto(final, prov, rec.writes, src,
                                                  hidden, dual, store)
                groups = dict((group_slots(W_write, n_seg, n_glob, fpos["seg"]) or {})
                              if args.restore_groups else {})
                # a keep rule picks per chunk: this item's picks, and the fact
                # chunk's alone as its restore group (none when unscored)
                keep_of = keep_rules(rules, e_w, states, hidden, W_write,
                                     keep_attn, chain_seed(args.seed, it["id"]) + 1)
                retain = {n: keep_of.get(n, s) for n, s in retain_sets.items()}
                groups.update({f"set:{n}": (s[src] if isinstance(s, dict) else s)
                               for n, s in retain.items()
                               if not isinstance(s, dict) or s.get(src)})
                rs = restore_item(model, tok, it, final, rec.writes, prov, hidden,
                                  dual, cands_by_len[L], num_steps, args.restore,
                                  own, store, chain_seed(args.seed, it["id"]),
                                  fiw=((rp or {}).get("nll") or {}).get("fiw"),
                                  groups=groups or None, retain=retain or None)
            pairs = None
            if args.pair_sim:
                places = {}
                for f, span in zip(it["facts"], it["fact_chunks"]):
                    for c in set(span):
                        if f.kind == "move" and c >= 0:
                            places.setdefault(c, set()).add(f.target.lower())
                pairs = pair_similarity(
                    e_w, chunk_classes(it["facts"], it["fact_chunks"], src, it["entity"]),
                    src, places, it["gold"])
                for p in pairs:
                    p["cos"] = [round(v, 4) for v in p["cos"]]
            anat = None
            if args.anatomy:
                anat = {"e": within_write(e_w[src])}
                if dual:
                    anat["z"] = within_write(z_w[src])
                if wattn is not None:
                    # replay the fact chunk on the carry it read (after the
                    # restores, which use rec.writes: this merge appends one)
                    wattn.reset(fpos["tokens"])
                    with torch.no_grad(), wattn:
                        model(input_ids=it["prime_chunks"][src].to(device),
                              num_steps=num_steps, return_m_cross=True,
                              m_cross_in=states[src - 1] if src else None)
                    anat["write_attn"] = wattn.profile()
            items.append({
                "id": it["id"], "task": task, "length": L, "gold": it["gold"],
                "entity": it["entity"], "y": y, "src": src,
                "distance": it["distance"], "n_prime_chunks": it["n_prime_chunks"],
                "facts": it["facts"], "fact_chunks": it["fact_chunks"],
                "src_facts": sum(src in span for span in it["fact_chunks"]),
                "rows": int(final.shape[1]), "survival": surv,
                "own": margins(own, cands_by_len[L], it["gold"]),
                "nocarry": margins(none, cands_by_len[L], it["gold"]),
                "own_nll": gold_nll(own, it["gold"]), "read_probe": rp,
                "fact_seg": fpos["seg"], "fact_frac": fpos["frac"],
                "fact_tokens": fpos["tokens"], "chunk_len": int(chunk_ids.numel()),
                "anatomy": anat, "restore": rs, "pairs": pairs,
                "_final": final.detach().cpu(), "_final_ids": it["final_ids"],
                "_ring": ring})
            n_ok += 1
        print(f"[{L}] {n_ok} items  ({time.time() - t0:.0f}s)", flush=True)

    if len(items) < 2 * args.folds:
        refuse(f"only {len(items)} usable items (skipped: {skipped})")

    # ---- pass 2: donor swaps ----------------------------------------------
    rng = random.Random(args.seed)
    for it in items:
        pool = [d for d in items if d["length"] == it["length"]]
        pick = pick_swap_donor(it, pool, rng)
        if pick is None:
            it["swap"] = None
            continue
        d, ans, ddist = pick
        cands = cands_by_len[it["length"]]
        use_ring_state(buf, it["_ring"])
        own = score_condition(model, tok, it["_final_ids"], cands, num_steps,
                              it["_final"].to(device), it["id"])
        base = margins(own, cands, it["gold"], ans)
        sw = {"donor": d["id"], "donor_room": ans, "donor_dist": ddist,
              "picks_donor_own": base["picks_other"]}
        for which in (("e", "z", "both") if dual else ("both",)):
            m_sw = splice(it["_final"], d["_final"], hidden, which).to(device)
            use_ring_state(buf, (it if which == "z" else d)["_ring"])   # E's chain
            ranked = score_condition(model, tok, it["_final_ids"], cands,
                                     num_steps, m_sw, it["id"])
            r = margins(ranked, cands, it["gold"], ans)
            sw[which] = {"shift": r["shift"] - base["shift"],
                         "picks_donor": r["picks_other"],
                         "nll_gold": gold_nll(ranked, it["gold"])}
        it["swap"] = sw
        # P5 control: the donor carry under the SAME sharpening, so R can
        # subtract whatever x alpha does to any carry (read_probe.sharpen_control)
        sc = (it["read_probe"] or {}).get("sharpen_cands") if probe is not None else None
        for a, rec_a in (sc or {}).items():
            use_ring_state(buf, d["_ring"])
            probe.mode, probe.force_explicit, probe.alpha = "sharpen", True, float(a)
            try:
                with probe:
                    ranked = score_condition(model, tok, it["_final_ids"], cands,
                                             num_steps, d["_final"].to(device), it["id"])
            finally:
                probe.mode, probe.force_explicit, probe.alpha = None, False, 1.0
            rec_a["donor"] = cand_nll(ranked)

    # ---- probes ------------------------------------------------------------
    y_all = [it["y"] for it in items]
    n_cls = len(rooms)
    P = lambda X, y: cv_probe(X, y, n_cls, args.folds, seed=args.seed)  # noqa: E731
    S = lambda X, y: slot_probe(X, y, n_cls, folds=args.folds, seed=args.seed)  # noqa: E731
    Sc = lambda X, y: slot_probe(X, y, n_cls, folds=args.folds, seed=args.seed,  # noqa: E731
                                 return_correct=args.anatomy)
    perm = torch.randperm(len(y_all), generator=torch.Generator()
                          .manual_seed(args.seed + 1))
    y_shuf = [y_all[i] for i in perm]
    probes = {"text_bag": P(torch.stack(feats["text_bag"]), y_all),
              "e_write": P(torch.stack(feats["e_write"]), y_all),
              "shuffled_e_write": P(torch.stack(feats["e_write"]), y_shuf),
              "e_slot": Sc(torch.stack(feats["e_rows"]), y_all),
              "shuffled_e_slot": S(torch.stack(feats["e_rows"]), y_shuf),
              "final_e": P(torch.stack(feats["final_e"]), y_all)}
    if prev["y"]:
        probes["e_prev"] = P(torch.stack(prev["e_prev"]), prev["y"])
    # a blending ring matches only on short, unwrapped chains: that subset is
    # biased, so the surviving-rows probe needs provenance on EVERY item
    prov_ok = {ch: all(it["survival"][ch]["valid"] for it in items)
               for ch in (("e", "z") if dual else ("e",))}
    if fact_rows["y_e"] and prov_ok["e"]:
        probes["final_e_fact"] = P(torch.stack(fact_rows["e"]), fact_rows["y_e"])
    if dual:
        probes["z_write"] = P(torch.stack(feats["z_write"]), y_all)
        probes["z_slot"] = Sc(torch.stack(feats["z_rows"]), y_all)
        probes["shuffled_z_slot"] = S(torch.stack(feats["z_rows"]), y_shuf)
        probes["final_z"] = P(torch.stack(feats["final_z"]), y_all)
        if prev["y"]:
            probes["z_prev"] = P(torch.stack(prev["z_prev"]), prev["y"])
        if fact_rows["y_z"] and prov_ok["z"]:
            probes["final_z_fact"] = P(torch.stack(fact_rows["z"]),
                                       fact_rows["y_z"])

    slot_correct = {ch: probes[f"{ch}_slot"].pop("per_slot_correct")
                    for ch in ("e", "z")
                    if "per_slot_correct" in probes.get(f"{ch}_slot", {})}

    # ---- survival and read aggregates --------------------------------------
    survival = {}
    for ch in (("e", "z") if dual else ("e",)):
        valid = all(it["survival"][ch]["valid"] for it in items)
        by = {}
        for it in items:
            b = by.setdefault(dist_band(it["distance"]), [])
            b.append(it["survival"][ch]["n_fact_rows"])
        survival[ch] = {"provenance_valid": valid,
                        "min_cos": min(it["survival"][ch]["min_cos"] for it in items),
                        "by_distance": {k: {"n": len(v),
                                            "mean_rows": sum(v) / len(v),
                                            "any": sum(x > 0 for x in v) / len(v)}
                                        for k, v in sorted(by.items())}}
    read = {"own_minus_nocarry_margin": boot_ci(
        [it["own"]["gold_margin"] - it["nocarry"]["gold_margin"] for it in items],
        args.boot, args.seed)}
    swapped = [it for it in items if it["swap"]]
    for which in (("e", "z", "both") if dual else ("both",)):
        read[which] = {"all": boot_ci([it["swap"][which]["shift"] for it in swapped],
                                      args.boot, args.seed)}
        for band in ("1", "2-4", "5-8", "9+"):
            v = [it["swap"][which]["shift"] for it in swapped
                 if dist_band(it["swap"]["donor_dist"]) == band]
            if v:
                read[which][f"donor_dist {band}"] = boot_ci(v, args.boot, args.seed)
        read[which]["picks_donor"] = sum(it["swap"][which]["picks_donor"]
                                         for it in swapped) / max(len(swapped), 1)
    read["picks_donor_own"] = sum(it["swap"]["picks_donor_own"]
                                  for it in swapped) / max(len(swapped), 1)
    read["n_swapped"], read["n_no_donor"] = len(swapped), len(items) - len(swapped)

    res = {"checkpoint": args.checkpoint, "task": task, "lengths": lengths,
           "rooms": rooms, "chance": 1 / n_cls, "n_items": len(items),
           "skipped": skipped, "probes": probes, "survival": survival,
           "read": read, "seconds": time.time() - t0}
    if args.read_probe:
        if args.read_sites:
            sites = args.read_sites.split(",")
        elif probe is not None:
            sites = [f"core.{i}@t{t}" for t in (args.T - 2, args.T - 1)
                     for i in range(probe.n_core)]
        else:
            sites = []
        res["read_probe"] = summarize(items, dist_band, args.boot, args.seed,
                                      sites)
        res["read_probe"]["vetoes"] = vetoes
    if args.restore:
        if restore_vetoes is None:
            refuse("restore veto never ran: no item kept a fact row in every channel")
        res["restore"] = summarize_restore(items, dist_band, args.boot, args.seed,
                                           W_write)
        res["restore"]["vetoes"] = restore_vetoes
    if args.retain:
        res["retain"] = summarize_retain(items, dist_band, args.boot, args.seed, W_write)
        res["retain"]["keep_veto"] = keep_veto
    if args.pair_sim:
        res["pairs"] = summarize_pairs(items)
    if args.anatomy:
        res["anatomy"] = summarize_anatomy(items, dist_band, slot_correct, n_seg, n_glob,
                                           W_write, args.boot, args.seed)
    with open(out_dir / "results.json", "w") as f:
        json.dump(res, f, indent=2)
    with open(out_dir / "items.jsonl", "w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps({k: v for k, v in it.items()
                                if not k.startswith("_") and k not in
                                ("facts", "fact_chunks")}) + "\n")

    print(f"\n== fact probe: {len(items)} qa1 items, chance {1 / n_cls:.3f} ==")
    for k, v in probes.items():
        if v.get("acc") is not None:
            print(f"  {k:18s} acc {v['acc']:.3f}  (n={v['n']}, majority "
                  f"{v['majority']:.3f}, l2={v['l2']})")
    for ch, s in survival.items():
        print(f"  survival {ch}: provenance valid={s['provenance_valid']} "
              f"(min cos {s['min_cos']:.4f})")
        for band, b in s["by_distance"].items():
            print(f"     dist {band:>4}: {b['mean_rows']:.1f}/{buf.n_vec} fact rows "
                  f"left, any {b['any']:.2f}  (n={b['n']})")
    ci = lambda t: "n/a" if t[0] is None else (  # noqa: E731
        f"{t[0]:+.3f}" + ("" if t[1] is None else f" [{t[1]:+.3f}, {t[2]:+.3f}]"))
    print(f"  own - nocarry gold margin {ci(read['own_minus_nocarry_margin'])} "
          f"(negative = the carry helps)")
    for which in (("e", "z", "both") if dual else ("both",)):
        print(f"  swap {which:4s} shift {ci(read[which]['all'])}  picks donor "
              f"{read[which]['picks_donor']:.3f} (own carry "
              f"{read['picks_donor_own']:.3f})")
    print(f"  skipped: {skipped}")
    if args.read_probe:
        print_summary(res["read_probe"])
    if args.restore:
        print_restore(res["restore"])
    if args.retain:
        print_retain(res["retain"])
    if args.pair_sim:
        print_pairs(res["pairs"])
    if args.anatomy:
        print_anatomy(res["anatomy"])
    print(f"-> {out_dir}  ({time.time() - t0:.0f}s)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
