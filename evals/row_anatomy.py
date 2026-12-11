"""Row anatomy (2026-12-11): how one chunk's written rows divide its content.

Run by `diag_fact_probe.py --anatomy` on the qa1 fact chunk of every item.
Baseline for the segment-local write limb (cortex_memory/write_local.py), and
the same numbers on that limb once it has trained.  Four views:

  SIMILARITY  rank_stats on the fact chunk's own W rows (E, Z): centred
              cosine ~ duplication, entropy rank out of W - 1.
  WHO DECODES one linear probe per write slot (diag_fact_probe.slot_probe),
              its held-out accuracy split by which segment of the chunk the
              fact sat in.  Local rows should decode facts of their own
              segment only; today's rows should not care.
  ATTENTION   each write slot's attention (heads and blocks averaged) on the
              carry, on each token segment, on the other slots, and on the
              fact's own tokens (lift = share / the fact's share of tokens).
              Skipped on a local arm: there the mask fixes it, and the
              attention replica only reproduces the plain causal path.
  COVERAGE    the oracle restore (read_probe.restore_carry) with only one
              GROUP of the fact chunk's rows back, the groups being the local
              limb's slot map: the fact's own segment, the opposite segment,
              the global slots, own + global.  R per group; own - other paired.
              Today own ~ other is expected; on the local limb own >> other.
"""
from __future__ import annotations

import random
from typing import Optional

import torch

from cortex_memory.health import rank_stats
from cortex_memory.write_local import segment_bounds, slot_segments, token_segment
from read_probe import BANDS, ReadProbe, read_recovery

def attn_cols(n_seg: int) -> list:
    return ["carry"] + [f"seg{q}" for q in range(n_seg)] + ["slots", "fact"]


def fact_position(it: dict, src: int, chunk_len: int, n_seg: int) -> dict:
    """Where the supporting fact sits inside its chunk (token positions are
    the dissect's context indices; chunk k starts at k * window)."""
    sup = [s for s in it["support"] if s["chunk"] == src][-1]
    t0, t1 = (int(t) - src * int(it["window"]) for t in sup["tokens"])
    mid = (t0 + t1) / 2
    return {"seg": token_segment(mid, chunk_len, n_seg),
            "frac": mid / max(chunk_len, 1),
            "tokens": list(range(max(t0, 0), min(t1, chunk_len - 1) + 1))}


def group_slots(W: int, n_seg: int, n_global: int, seg: int) -> Optional[dict]:
    """The local limb's slot groups for a fact in segment `seg`; None when W
    does not split that way (e.g. a 4-row write)."""
    try:
        segs = slot_segments(W, n_seg, n_global)
    except ValueError:
        return None
    own = [j for j, s in enumerate(segs) if s == seg]
    other = [j for j, s in enumerate(segs) if s == (seg + n_seg // 2) % n_seg]
    glob = [j for j, s in enumerate(segs) if s is None]
    out = {"own": own, "other": other}
    if glob:
        out.update({"global": glob, "own_global": own + glob})
    return out


def within_write(rows: torch.Tensor) -> dict:
    r = rank_stats(rows[None])
    return {k: r[k] for k in ("centred_cosine", "eff_rank_entropy_sq", "top1_share")}


class WriteAttn(ReadProbe):
    """Per write slot, the share of its attention on each ATTN_COLS column,
    averaged over heads and over every block of one forward."""

    def __init__(self, inner, T: int, n_seg: int):
        super().__init__(inner, T)
        self.capture_C, self.n_seg = True, int(n_seg)
        self.reset()

    def reset(self, fact_tokens=()):
        self.sum, self.n, self.fact_tokens = None, 0, list(fact_tokens)

    def add_write(self, blk, P, lay, ctx):
        P = P.float().mean(0)                                  # [S, S] over heads
        (s0, s1), (r0, r1) = lay["summary"], lay["real"]
        rows = P[s0:s1]
        cols = [rows[:, :r0].sum(-1)]
        cols += [rows[:, r0 + lo:r0 + hi].sum(-1)
                 for lo, hi in segment_bounds(r1 - r0, self.n_seg, 0)]
        cols.append(rows[:, s0:s1].sum(-1))
        ft = [r0 + t for t in self.fact_tokens if 0 <= t < r1 - r0]
        cols.append(rows[:, ft].sum(-1) if ft else torch.zeros_like(cols[0]))
        v = torch.stack(cols, -1).cpu()
        self.sum = v if self.sum is None else self.sum + v
        self.n += 1

    def profile(self) -> Optional[list]:
        return None if self.sum is None else (self.sum / self.n).tolist()


# ---------------------------------------------------------------------------
# Aggregation
# ---------------------------------------------------------------------------

def _mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def _R(sel, name):
    return ([it["swap"]["both"]["nll_gold"] for it in sel],
            [it["restore"]["groups"][name]["nll"] for it in sel],
            [it["restore"]["fiw"] for it in sel])


def _ratio(d, x, f):
    n = len(d)
    if not n:
        return None
    md, mx, mf = sum(d) / n, sum(x) / n, sum(f) / n
    return None if md - mf <= 0 else (md - mx) / (md - mf)


def paired_group_diff(sel, a: str, b: str, n_boot: int, seed: int):
    """R(a) - R(b) over the same items, resampled jointly: (point, lo, hi, n)."""
    A, B = _R(sel, a), _R(sel, b)
    ra, rb = _ratio(*A), _ratio(*B)
    if ra is None or rb is None:
        return None, None, None, len(sel)
    rng, boots, n = random.Random(seed), [], len(sel)
    for _ in range(n_boot):
        ix = [rng.randrange(n) for _ in range(n)]
        x = _ratio(*([t[i] for i in ix] for t in A))
        y = _ratio(*([t[i] for i in ix] for t in B))
        if x is not None and y is not None:
            boots.append(x - y)
    boots.sort()
    if len(boots) < 20:
        return ra - rb, None, None, n
    return ra - rb, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1], n


def slot_by_segment(correct: list, segs_of_items: list, n_seg: int) -> list:
    """correct[j][i] (slot j right on item i) -> acc[j][q] over items whose
    fact sat in segment q."""
    out = []
    for cj in correct:
        row = []
        for q in range(n_seg):
            v = [c for c, s in zip(cj, segs_of_items) if s == q]
            row.append(sum(v) / len(v) if v else None)
        out.append(row)
    return out


def summarize_anatomy(items, band_of, slot_correct: dict, n_seg: int,
                      n_global: int, W: int, n_boot: int, seed: int) -> dict:
    segs_items = [it["fact_seg"] for it in items]
    res = {"n_items": len(items), "n_seg": n_seg, "n_global": n_global, "W": W,
           "fact_seg_counts": [segs_items.count(q) for q in range(n_seg)]}
    res["within_write"] = {
        ch: {k: _mean([(it["anatomy"].get(ch) or {}).get(k) for it in items])
             for k in ("centred_cosine", "eff_rank_entropy_sq", "top1_share")}
        for ch in ("e", "z") if any(it["anatomy"].get(ch) for it in items)}
    try:
        lsegs = slot_segments(W, n_seg, n_global)
    except ValueError:
        lsegs = None
    res["slot_by_segment"] = {}
    for ch, corr in slot_correct.items():
        tab = slot_by_segment(corr, segs_items, n_seg)
        r = {"acc": tab}
        if lsegs is not None:
            own = [tab[j][s] for j, s in enumerate(lsegs) if s is not None]
            oth = [_mean([tab[j][q] for q in range(n_seg) if q != s])
                   for j, s in enumerate(lsegs) if s is not None]
            r["local_own_minus_other"] = (None if None in own or None in oth
                                          else _mean(own) - _mean(oth))
        res["slot_by_segment"][ch] = r
    prof = [it["anatomy"]["write_attn"] for it in items
            if it["anatomy"].get("write_attn") is not None]
    if prof:
        cols = attn_cols(n_seg)
        mean = [[sum(p[j][c] for p in prof) / len(prof) for c in range(len(cols))]
                for j in range(len(prof[0]))]
        seg_i = [cols.index(f"seg{q}") for q in range(n_seg)]

        def locality(row):
            tok = sum(row[c] for c in seg_i)
            return None if tok <= 0 else max(row[c] for c in seg_i) / tok

        lifts = []
        for it in items:
            p = it["anatomy"].get("write_attn")
            nf = len(it.get("fact_tokens") or [])
            if p is None or not nf:
                continue
            share = nf / it["chunk_len"]
            for row in p:
                tok = sum(row[c] for c in seg_i)
                if tok > 0:
                    lifts.append(row[cols.index("fact")] / tok / share)
        res["write_attn"] = {
            "cols": cols, "n": len(prof), "mean_by_slot": mean,
            "locality_by_slot": [locality(r) for r in mean],
            "locality_per_item": _mean([locality(r) for p in prof for r in p]),
            "uniform_locality": 1.0 / n_seg, "fact_lift": _mean(lifts)}
    base = [it for it in items if it.get("swap") and (it.get("restore") or {}).get("groups")
            and it["restore"].get("fiw") is not None]
    if base:
        names = sorted({g for it in base for g in it["restore"]["groups"]})
        tab = {}
        for g in names:
            tab[g] = {}
            for band in ("all",) + BANDS:
                sel = [it for it in base if g in it["restore"]["groups"]
                       and (band == "all" or band_of(it["distance"]) == band)]
                tab[g][band] = read_recovery(*_R(sel, g), n_boot, seed) if sel else None
        both = [it for it in base if {"own", "other"} <= set(it["restore"]["groups"])]
        full = [it for it in both if str(W) in it["restore"]["k"]]
        res["coverage"] = {
            "R": tab, "own_minus_other": paired_group_diff(both, "own", "other", n_boot, seed),
            "R_full": (read_recovery(
                [it["swap"]["both"]["nll_gold"] for it in full],
                [it["restore"]["k"][str(W)]["nll"] for it in full],
                [it["restore"]["fiw"] for it in full], n_boot, seed) if full else None)}
    return res


def print_anatomy(a: dict) -> None:
    f = lambda v: "n/a" if v is None else f"{v:+.3f}"  # noqa: E731
    print(f"\n== row anatomy: {a['n_items']} items, W={a['W']}, {a['n_seg']} segments "
          f"(+{a['n_global']} global in the local map); fact segment counts "
          f"{a['fact_seg_counts']} ==")
    for ch, s in a["within_write"].items():
        print(f"  within one write, {ch.upper()}: centred cos {f(s['centred_cosine'])}, "
              f"rank {s['eff_rank_entropy_sq']:.2f} of {a['W'] - 1}, top direction "
              f"{s['top1_share']:.2f} of the variance")
    for ch, s in a["slot_by_segment"].items():
        print(f"  {ch.upper()} slot probe accuracy by the fact's segment (rows = slots):")
        for j, row in enumerate(s["acc"]):
            print(f"    slot {j:2d}: " + "  ".join("  n/a" if v is None else f"{v:.2f}"
                                                for v in row))
        if "local_own_minus_other" in s:
            print(f"    local map: own-segment minus other-segment accuracy "
                  f"{f(s['local_own_minus_other'])}")
    w = a.get("write_attn")
    if w:
        print(f"  write attention ({w['n']} items), columns {w['cols']}:")
        for j, row in enumerate(w["mean_by_slot"]):
            print(f"    slot {j:2d}: " + "  ".join(f"{v:.2f}" for v in row)
                  + f"   top segment {w['locality_by_slot'][j]:.2f}")
        print(f"    per item, a slot's top segment holds {w['locality_per_item']:.2f} of "
              f"its token attention (uniform {w['uniform_locality']:.2f}); fact lift "
              f"{f(w['fact_lift'])} (1 = no preference)")
    c = a.get("coverage")
    if c:
        cell = lambda r: "n/a" if not r or r.get("R") is None else f"{r['R']:+.2f} (n={r['n']})"  # noqa: E731
        print("  coverage: R with only one group of the fact chunk's rows back")
        for g, row in c["R"].items():
            print(f"    {g:10s} " + "   ".join(f"{b}: {cell(row[b])}" for b in ("all",) + BANDS))
        print(f"    all rows   all: {cell(c['R_full'])}")
        p, lo, hi, n = c["own_minus_other"]
        print(f"    own - other {f(p)} [{f(lo)}, {f(hi)}] n={n}")
