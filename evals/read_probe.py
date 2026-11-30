"""
Read probe -- Phase 0 of probe_plan_20261129.md (Cortex Refs root).

The v2-long fact probe found the qa1 fact WRITTEN (E 0.40 vs a 0.43 text
ceiling) and SURVIVING (85% of items keep a fact row at distance 5-8), yet a
donor swap moves the answer only ~0.1 nats: a READ failure.  "Read failure"
covers three different things with three different fixes, and this module
measures which one it is, on the fact probe's own items
(`diag_fact_probe.py --read_probe`):

  addressing    the question's queries do not pick the fact rows out
  interference  they do, but the other rows' values swamp the readout
  use           the right content arrives and still is not turned into the
                answer (the capability floor)

Conditions, all on the question chunk with the item's own chain (gold NLL of
the ranked answer, the benchmark's own scoring path and seed):

  P1 locate   capture forward: attention from the LAST prompt token (the one
              that predicts the answer) on the fact rows, over the channel's
              total carry mass, divided by the uniform share n_fact / n_rows.
              lift 1 = no preference; "locates" = lift >= LOCATE_LIFT.
  P4 keys     same forward: cosine between carry KEYS (after q/k RMSNorm;
              carried columns sit at RoPE position 0, where the rotation is
              the identity) -- fact-fact, fact-other, other-other -- and the
              entropy of the renormalised carry attention / ln n.  Clustered
              keys + entropy near 1 = the read returns the mean of the rows
              (the modern-Hopfield metastable regime), which is what a
              content-blind prior shift looks like from inside.
  P3 oracle   every real-token query's carry mass, per channel, moved onto
              that channel's fact rows in proportion to the model's own
              weights on them.  Total carry mass, token mass and every other
              logit unchanged.  R jumps => the values are usable and
              addressing is the limit; R stays low => use.
  P5 sharpen  real-token -> carry logits multiplied by alpha (temperature
              1/alpha).  Test G scaled the read's OUTPUT; this is the
              attention-precision lever the 2026 readout-bottleneck paper
              found worth ~+0.05 d' against +0.60 for removing competitors.
  P2 rows     the question reads a rebuilt carry: every row whose source
              chunk is not in the kept classes is replaced by a row the SAME
              chain wrote from a chunk with no parsed fact (preferring rows
              already evicted), rescaled to the replaced row's norm.  Column
              count and norms stay fixed -- removing columns is a floor, not
              a control (the dissect's warning).
                fact_neutral   keep the fact chunk's rows only
                fact_distract  + rows of chunks holding OTHER people's moves
                fact_conflict  + rows of chunks holding an EARLIER move by
                               the same person (what order has to resolve)
  R           read recovery, read_fix_plan_20261116.md's yardstick:
                R(X) = [NLL(donor) - NLL(X)] / [NLL(donor) - NLL(fact in window)]
              as a ratio of item MEANS (per-item ratios explode when the
              denominator is near 0), bootstrap over items.

INSTRUMENT.  `ReadProbe` is diag_memory_interp.AttnProbe -- the replica of
CausalSelfAttention.forward whose fidelity checks already ran on the real
model -- with the layout read from the graft instead of the old ring's rule,
and with two edit modes on the explicit P @ V path.  Vetoes run on the first
item (`run_vetoes`): the replica is transparent, the explicit path matches
SDPA, the identity edits (oracle onto ALL rows, alpha 1) are no-ops, and the
packed E block really is the carry's rows in order.  Any failure refuses the
run rather than reporting numbers off a misattributed column.
"""
from __future__ import annotations

import math
import statistics
from typing import Callable, Optional

import torch
import torch.nn.functional as F

from diag_memory_interp import AttnProbe

# Pre-registered reading thresholds (probe_plan_20261129.md, "Phase 0 ->
# Phase 1 choice").  Change them only before the first Phase 0 number is read.
LOCATE_LIFT = 2.0        # fact-row attention >= 2x the uniform share
R_LOW = 0.30             # R under this = the read delivers little
R_JUMP = 0.20            # oracle attention must add this much R to count
NEUTRAL_GAP = 0.15       # fact_neutral - fact_distract above this = interference
CONFLICT_DROP = 0.15     # fact_neutral - fact_conflict above this = order

ORACLE_ROWS = {"fact_neutral": {"fact"},
               "fact_distract": {"fact", "distract"},
               "fact_conflict": {"fact", "conflict"}}
BANDS = ("1", "2-4", "5-8", "9+")
_RANK = {"distract": 0, "conflict": 1, "fact": 2}


# ---------------------------------------------------------------------------
# Pure: which chunk holds what, rebuilt carries
# ---------------------------------------------------------------------------

def chunk_classes(facts, fact_chunks, src: int, entity: str) -> dict:
    """chunk -> 'fact' | 'conflict' | 'distract'.  Chunks absent hold no
    parsed fact (neutral).  A chunk holding several kinds takes the strongest
    (fact > conflict > distract); a fact straddling two chunks marks both."""
    out = {src: "fact"}
    for f, (c0, c1) in zip(facts, fact_chunks):
        for c in {c0, c1}:
            if c < 0:
                continue
            if c == src:
                k = "fact"
            elif f.kind == "move" and f.person == entity:
                k = "conflict"      # src holds the LAST move, so this is earlier
            else:
                k = "distract"
            if _RANK[k] > _RANK.get(out.get(c), -1):
                out[c] = k
    return out


def neutral_pool(writes: list, row_chunks: list, classes: dict,
                 n_prime: int) -> Optional[torch.Tensor]:
    """Rows written by chunks with no parsed fact, preferring chunks with no
    row left in the final carry (so a replacement never duplicates a key the
    question already sees).  None if the chain has no neutral chunk."""
    neutral = [c for c in range(n_prime) if c not in classes]
    if not neutral:
        return None
    alive = set(row_chunks)
    use = [c for c in neutral if c not in alive] or neutral
    return torch.cat([writes[c] for c in use], dim=0)


def oracle_carry(final: torch.Tensor, channels: list, keep: set) -> Optional[torch.Tensor]:
    """final [R, D*] (one item).  channels: (slice, row_classes, pool) per
    channel.  Rows whose class is neither kept nor 'neutral' are replaced by
    pool rows (cycled in order) rescaled to the replaced row's norm.  None if
    a replacement is needed and that channel's pool is empty."""
    out = final.clone()
    for sl, cls, pool in channels:
        repl = [r for r, c in enumerate(cls) if c not in keep and c != "neutral"]
        if not repl:
            continue
        if pool is None or pool.shape[0] == 0:
            return None
        for j, r in enumerate(repl):
            p = pool[j % pool.shape[0]].to(torch.float32)
            n = final[r, sl].to(torch.float32).norm()
            out[r, sl] = (p / p.norm().clamp_min(1e-12) * n).to(final.dtype)
    return out


# ---------------------------------------------------------------------------
# Pure: attention edits and statistics
# ---------------------------------------------------------------------------

def redistribute(P: torch.Tensor, real: tuple, block: tuple,
                 fact_cols: list) -> torch.Tensor:
    """P [..., S, S] probabilities.  For query rows in `real`, the mass on the
    columns of `block` = (lo, hi) moves onto `fact_cols` (absolute ids inside
    the block), in proportion to P's own weights there -- uniform if those
    are all ~0.  Every row still sums to 1; token columns are untouched."""
    r0, r1 = real
    lo, hi = block
    idx = torch.tensor([c - lo for c in fact_cols], device=P.device)
    if idx.numel() == 0 or int(idx.min()) < 0 or int(idx.max()) >= hi - lo:
        raise ValueError(f"fact columns {fact_cols} not inside block {block}")
    blk = P[..., r0:r1, lo:hi]
    tot = blk.sum(-1, keepdim=True)
    f = blk.index_select(-1, idx)
    fs = f.sum(-1, keepdim=True)
    w = torch.where(fs > 1e-30, f / fs.clamp_min(1e-30),
                    torch.full_like(f, 1.0 / idx.numel()))
    new = torch.zeros_like(blk)
    new.index_copy_(-1, idx, w * tot)
    P = P.clone()
    P[..., r0:r1, lo:hi] = new
    return P


def scale_carry_scores(s: torch.Tensor, real: tuple, ranges: list,
                       alpha: float) -> torch.Tensor:
    """Multiply real-token -> carried-column logits by alpha.  Carried columns
    precede every real token, so their causal bias is 0 and the scaled entry
    is the whole logit."""
    s = s.clone()
    r0, r1 = real
    for lo, hi in ranges:
        s[..., r0:r1, lo:hi] = s[..., r0:r1, lo:hi] * alpha
    return s


def fact_lift(p: torch.Tensor, block: tuple, fact_cols: list) -> dict:
    """p [H, S]: one query's probabilities per head.  Lift of the fact rows
    over the uniform share, per head and mass-weighted across heads, plus
    the normalised entropy of the renormalised carry distribution."""
    lo, hi = block
    n, nf = hi - lo, len(fact_cols)
    pb = p[:, lo:hi].double()
    carry = pb.sum(-1)
    fact = p[:, fact_cols].double().sum(-1)
    base = nf / n
    lift_h = fact / carry.clamp_min(1e-30) / base
    q = pb / carry.clamp_min(1e-30)[:, None]
    ent = -(q * q.clamp_min(1e-30).log()).sum(-1) / math.log(n) if n > 1 \
        else torch.zeros_like(carry)
    return {"carry_mass": float(carry.mean()),
            "lift_mw": float(fact.sum() / carry.sum().clamp_min(1e-30) / base),
            "lift_head": [float(v) for v in lift_h],
            "entropy": float(ent.mean())}


def key_cos(k: torch.Tensor, block: tuple, fact_cols: list) -> dict:
    """k [Hkv, S, d] -> mean pairwise cosine over kv heads, self-pairs
    excluded: fact-fact, fact-other, other-other.  None where undefined."""
    lo, hi = block
    kk = F.normalize(k[:, lo:hi].double(), dim=-1)
    C = kk @ kk.transpose(-1, -2)                       # [Hkv, n, n]
    n = hi - lo
    is_f = torch.zeros(n, dtype=torch.bool)
    is_f[[c - lo for c in fact_cols]] = True
    eye = torch.eye(n, dtype=torch.bool)

    def mean(mask):
        m = mask & ~eye
        return float(C[:, m].mean()) if bool(m.any()) else None
    return {"ff": mean(is_f[:, None] & is_f[None, :]),
            "fo": mean(is_f[:, None] & ~is_f[None, :]),
            "oo": mean(~is_f[:, None] & ~is_f[None, :]),
            "all": mean(torch.ones(n, n, dtype=torch.bool))}


def read_recovery(donor, x, fiw, n_boot: int = 2000, seed: int = 0,
                  donor_x=None) -> dict:
    """R = [mean(donor) - mean(x)] / [mean(donor) - mean(fiw)] over items,
    bootstrap 95% CI.  None when the denominator is <= 0 (the fact in the
    window does not beat the donor: nothing to recover).  donor_x: the donor
    under x's own edit, replacing donor in the NUMERATOR only, so an edit that
    moves every carry alike cancels (the P5 control)."""
    n = len(x)
    if n == 0 or not (len(donor) == len(fiw) == n) or \
            (donor_x is not None and len(donor_x) != n):
        return {"n": n, "R": None, "ci": (None, None)}
    d, xx, f = (torch.tensor(v, dtype=torch.float64) for v in (donor, x, fiw))
    dx = d if donor_x is None else torch.tensor(donor_x, dtype=torch.float64)
    den = float(d.mean() - f.mean())
    r = None if den <= 0 else float(dx.mean() - xx.mean()) / den
    g = torch.Generator().manual_seed(seed)
    ix = torch.randint(n, (n_boot, n), generator=g)
    dm, xm, fm, dxm = d[ix].mean(1), xx[ix].mean(1), f[ix].mean(1), dx[ix].mean(1)
    ok = (dm - fm) > 0
    boots = ((dxm - xm)[ok] / (dm - fm)[ok]).sort().values
    ci = (float(boots[int(0.025 * len(boots))]),
          float(boots[int(0.975 * len(boots)) - 1])) if len(boots) >= 20 \
        else (None, None)
    return {"n": n, "R": r, "ci": ci, "denominator": den}


def phase0_reading(R: dict, paired: dict, locate_lift: Optional[float]) -> str:
    """The plan's table, top row first.  R: 'all'-band R of own, oracle_attn,
    fact_neutral.  paired[cond] = {R, R_neutral} on the items that HAVE that
    class of row (a fact_conflict carry with no conflict row is fact_neutral).
    Returns the binding limit as one word plus the reason."""
    own, orc, neu = R.get("own"), R.get("oracle_attn"), R.get("fact_neutral")
    if orc is None or neu is None or own is None:
        return "UNDECIDED: a condition is missing (oracle_attn / fact_neutral / own)"
    if orc < R_LOW and neu < R_LOW:
        return (f"USE: oracle attention R {orc:.2f} and fact_neutral R {neu:.2f} "
                f"both < {R_LOW} -- found and isolated, still not used")
    con = paired.get("fact_conflict") or {}
    if con.get("R") is not None and con.get("R_neutral") is not None \
            and con["R_neutral"] - con["R"] > CONFLICT_DROP:
        return (f"ORDER: on items with an earlier move in memory, fact_conflict R "
                f"{con['R']:.2f} vs fact_neutral {con['R_neutral']:.2f} -> L1+age")
    located = locate_lift is not None and locate_lift >= LOCATE_LIFT
    if not located and orc - own >= R_JUMP:
        return (f"ADDRESSING: fact-row lift {locate_lift} (< {LOCATE_LIFT}) and "
                f"oracle attention lifts R {own:.2f} -> {orc:.2f} -> L1+contrast")
    dis = paired.get("fact_distract") or {}
    if located and dis.get("R") is not None and dis.get("R_neutral") is not None \
            and dis["R_neutral"] - dis["R"] > NEUTRAL_GAP:
        return (f"INTERFERENCE: attention finds the rows (lift {locate_lift:.2f}) "
                f"and removing competitors lifts R {dis['R']:.2f} -> "
                f"{dis['R_neutral']:.2f} -> L1+sel")
    return ("UNMATCHED: no row of the table fits -- read the tables, do not "
            "force a limb")


# ---------------------------------------------------------------------------
# Aggregation over the fact probe's items
# ---------------------------------------------------------------------------

def sharpen_control(items, band_of, n_boot: int, seed: int) -> dict:
    """P5 with the donor sharpened too.  Per alpha: R_ctl = [donor_sharp -
    own_sharp] / [donor - fiw] next to R(own) on the same items (equal = the
    gain moves any carry alike, i.e. not the fact), the generic shift
    donor_sharp - donor, top-1 own plain -> sharp, and how often the
    sharpened donor carry flips the answer to the donor's room."""
    out = {}
    alphas = sorted({a for it in items
                     for a in ((it.get("read_probe") or {}).get("sharpen_cands") or {})},
                    key=float)
    for a in alphas:
        sel = [it for it in items if it.get("swap")
               and "donor" in ((it["read_probe"].get("sharpen_cands") or {}).get(a) or {})]
        if not sel:
            continue

        def rows(s):
            c = [it["read_probe"]["sharpen_cands"][a] for it in s]
            g = [it["gold"].lower() for it in s]
            return {"donor": [it["swap"]["both"]["nll_gold"] for it in s],
                    "fiw": [it["read_probe"]["nll"]["fiw"] for it in s],
                    "own": [it["own_nll"] for it in s],
                    "own_s": [ci["own"][gi] for ci, gi in zip(c, g)],
                    "donor_s": [ci["donor"][gi] for ci, gi in zip(c, g)]}
        rec = {"n": len(sel), "bands": {}}
        for band in ("all",) + BANDS:
            s = sel if band == "all" else [it for it in sel if band_of(it["distance"]) == band]
            if not s:
                continue
            v = rows(s)
            rec["bands"][band] = {
                "R_own": read_recovery(v["donor"], v["own"], v["fiw"], n_boot, seed),
                "R_ctl": read_recovery(v["donor"], v["own_s"], v["fiw"], n_boot, seed,
                                       donor_x=v["donor_s"])}
        v = rows(sel)
        top = lambda d: min(d, key=d.get)  # noqa: E731
        rec["generic_shift"] = _mean([s - p for s, p in zip(v["donor_s"], v["donor"])])
        rec["top1_own"] = _mean([float(it["own"]["top1"]) for it in sel])
        rec["top1_sharp"] = _mean([float(top(it["read_probe"]["sharpen_cands"][a]["own"])
                                         == it["gold"].lower()) for it in sel])
        rec["picks_donor"] = _mean([float(it["swap"]["both"]["picks_donor"]) for it in sel])
        rec["picks_donor_sharp"] = _mean([float(
            top(it["read_probe"]["sharpen_cands"][a]["donor"])
            == it["swap"]["donor_room"].lower()) for it in sel])
        ro, rc = rec["bands"]["all"]["R_own"]["R"], rec["bands"]["all"]["R_ctl"]["R"]
        rec["verdict"] = ("n/a" if ro is None or rc is None else
                          "CONTENT: sharpening widens own-vs-donor" if rc - ro >= R_JUMP
                          else "GENERIC: sharpening moves the donor alike")
        out[a] = rec
    return out


def _mean(v):
    v = [x for x in v if x is not None]
    return sum(v) / len(v) if v else None


def summarize_locate(items) -> dict:
    """Per block label and channel: median mass-weighted lift, share of items
    located, mean carry mass / entropy / key cosines, and the head whose
    median lift is highest (a single retrieval head would show here)."""
    acc = {}
    for it in items:
        for lab, rec in (it["read_probe"].get("locate") or {}).items():
            for ch, r in rec.items():
                a = acc.setdefault(lab, {}).setdefault(
                    ch, {"lift": [], "mass": [], "ent": [], "heads": [],
                         "ff": [], "fo": [], "oo": []})
                a["lift"].append(r["lift_mw"])
                a["mass"].append(r["carry_mass"])
                a["ent"].append(r["entropy"])
                a["heads"].append(r["lift_head"])
                for k in ("ff", "fo", "oo"):
                    a[k].append(r["keys"][k])
    out = {}
    for lab, chs in acc.items():
        out[lab] = {}
        for ch, a in chs.items():
            H = len(a["heads"][0])
            med = [statistics.median(h[i] for h in a["heads"]) for i in range(H)]
            best = max(range(H), key=med.__getitem__)
            out[lab][ch] = {
                "n": len(a["lift"]), "median_lift": statistics.median(a["lift"]),
                "frac_located": sum(x >= LOCATE_LIFT for x in a["lift"]) / len(a["lift"]),
                "carry_mass": _mean(a["mass"]), "entropy": _mean(a["ent"]),
                "key_ff": _mean(a["ff"]), "key_fo": _mean(a["fo"]),
                "key_oo": _mean(a["oo"]), "best_head": best,
                "best_head_lift": med[best]}
    return out


def summarize(items, band_of, n_boot: int, seed: int, read_sites: list) -> dict:
    """R per condition and distance band, the paired row contrasts, the
    locate table and the provisional reading.  An item counts when it has a
    donor, a fact-in-window score and at least one surviving fact row, so
    every condition is read on (a subset of) the same population."""
    base = [it for it in items if it.get("read_probe") and it.get("swap")
            and "fiw" in it["read_probe"]["nll"]
            and any((it["read_probe"].get("n_fact_rows") or {}).values())]
    conds = sorted({k for it in base for k in it["read_probe"]["nll"]} - {"fiw"})

    def R_of(sel, cond):
        x = [it["own_nll"] if cond == "own" else it["read_probe"]["nll"][cond]
             for it in sel]
        return read_recovery([it["swap"]["both"]["nll_gold"] for it in sel], x,
                             [it["read_probe"]["nll"]["fiw"] for it in sel],
                             n_boot, seed)
    R = {}
    for cond in ["own"] + conds:
        R[cond] = {}
        for band in ("all",) + BANDS:
            sel = [it for it in base
                   if (band == "all" or band_of(it["distance"]) == band)
                   and (cond == "own" or cond in it["read_probe"]["nll"])]
            R[cond][band] = R_of(sel, cond)
    paired = {}
    for cond, cls in (("fact_distract", "distract"), ("fact_conflict", "conflict")):
        sel = [it for it in base
               if cond in it["read_probe"]["nll"]
               and "fact_neutral" in it["read_probe"]["nll"]
               and any(c.get(cls, 0) for c in it["read_probe"]["row_classes"].values())]
        paired[cond] = {"n": len(sel), "R": R_of(sel, cond)["R"],
                        "R_neutral": R_of(sel, "fact_neutral")["R"]}
    locate = summarize_locate(base)
    site_lift = {ch: _mean([locate[s][ch]["median_lift"] for s in read_sites
                            if s in locate and ch in locate[s]])
                 for ch in ("E", "Z")}
    lifts = [v for v in site_lift.values() if v is not None]
    locate_lift = max(lifts) if lifts else None
    skips = {}
    for it in items:
        for s in (it.get("read_probe") or {}).get("skips", []):
            skips[s] = skips.get(s, 0) + 1
    fiw = [it["read_probe"]["fiw_matched"] for it in base]
    return {"n_items": len(base), "skips": skips,
            "fiw_matched_share": sum(fiw) / len(fiw) if fiw else None,
            "R": R, "paired": paired, "locate": locate,
            "read_sites": read_sites, "site_lift": site_lift,
            "reading": phase0_reading({c: R[c]["all"]["R"] for c in R},
                                      paired, locate_lift),
            "sharpen_control": sharpen_control(base, band_of, n_boot, seed),
            "thresholds": {"LOCATE_LIFT": LOCATE_LIFT, "R_LOW": R_LOW,
                           "R_JUMP": R_JUMP, "NEUTRAL_GAP": NEUTRAL_GAP,
                           "CONFLICT_DROP": CONFLICT_DROP}}


def print_summary(rp: dict) -> None:
    def cell(r):
        if r is None or r.get("R") is None:
            return f"{'n/a':>9} (n={r['n'] if r else 0})"
        lo, hi = r.get("ci", (None, None))
        ci = "" if lo is None else f" [{lo:+.2f},{hi:+.2f}]"
        return f"{r['R']:+.2f}{ci} (n={r['n']})"
    print(f"\n== read probe: {rp['n_items']} items with a donor, the fact in the "
          f"window and a surviving fact row ==")
    if rp["fiw_matched_share"] is not None:
        print(f"  fact-in-window length-matched on {rp['fiw_matched_share']:.2f} of them")
    print(f"  R = [NLL(donor) - NLL(X)] / [NLL(donor) - NLL(fact in window)]")
    for cond, row in rp["R"].items():
        print(f"  {cond:15s} " + "   ".join(f"{b}: {cell(row[b])}"
                                             for b in ("all",) + BANDS))
    for cond, p in rp["paired"].items():
        f = lambda v: "n/a" if v is None else f"{v:+.2f}"  # noqa: E731
        print(f"  paired {cond}: R {f(p['R'])} vs fact_neutral {f(p['R_neutral'])} "
              f"on the {p['n']} items holding that class of row")
    loc = rp["locate"]
    top = sorted(loc, key=lambda lab: -max(v["carry_mass"] for v in loc[lab].values()))
    print("  locate (last prompt token; lift 1 = uniform), top blocks by carry mass:")
    for lab in top[:8]:
        print("    " + f"{lab:14s} " + "  ".join(
            f"{ch}: lift {v['median_lift']:.2f} located {v['frac_located']:.2f} "
            f"mass {v['carry_mass']:.3f} ent {v['entropy']:.2f} keys ff/fo/oo "
            + "/".join("-" if v[k] is None else f"{v[k]:.2f}"
                       for k in ("key_ff", "key_fo", "key_oo"))
            + f" best head {v['best_head']} ({v['best_head_lift']:.2f})"
            for ch, v in sorted(loc[lab].items())))
    for a, s in (rp.get("sharpen_control") or {}).items():
        print(f"  P5 control x{a} (donor sharpened too; R_ctl = [donor_sharp - "
              f"own_sharp] / [donor - fiw]), n={s['n']}:")
        print("    " + "   ".join(f"{b}: R_own {cell(v['R_own'])} R_ctl {cell(v['R_ctl'])}"
                                  for b, v in s["bands"].items()))
        print(f"    generic shift {s['generic_shift']:+.3f} nats; top-1 "
              f"{s['top1_own']:.3f} -> {s['top1_sharp']:.3f}; picks donor "
              f"{s['picks_donor']:.3f} -> {s['picks_donor_sharp']:.3f}; {s['verdict']}")
    print(f"  read-site lift {rp['site_lift']} over {len(rp['read_sites'])} sites")
    print(f"  skips: {rp['skips']}")
    print(f"  READING (provisional, plan thresholds {rp['thresholds']}):")
    print(f"    {rp['reading']}")


# ---------------------------------------------------------------------------
# The instrument
# ---------------------------------------------------------------------------

class ReadProbe(AttnProbe):
    """AttnProbe with the packed layout read from the graft (any buffer, any
    chunk) and two edits on the explicit path.  Attributes, set between
    forwards:
      fact          {"E": [cols], "Z": [cols]} -- absolute packed columns
      mode          None | "oracle" | "sharpen"   (needs force_explicit)
      alpha         the sharpen factor
      capture_A     record P1/P4 at the last real query into `rec`
    """

    def __init__(self, inner, T: int):
        super().__init__(inner, T)
        self.mode, self.alpha, self.fact = None, 1.0, {}
        self.rec: dict = {}
        self.acc = self                     # parent calls self.acc.add_read
        self.ctx = {}
        self._k = None

    def _on_forward_start(self, x):
        c = self.cortex
        nE, nZ, nS = int(c._n_pre), int(c._n_zpre), int(c._n_sum)
        S = int(x.shape[1])
        L = S - nE - nZ - nS
        if L <= 0:
            raise RuntimeError(f"packed layout nE={nE} nZ={nZ} nS={nS} leaves "
                               f"{L} real tokens in a {S}-column forward")
        r0 = nE + nZ
        self.lay = {"nE": nE, "nZ": nZ, "L": L, "nS": nS, "E": (0, nE),
                    "Z": (nE, nE + nZ), "real": (r0, r0 + L),
                    "summary": (r0 + L, S), "total": S}

    def _carry_ranges(self):
        return [self.lay[ch] for ch in ("E", "Z")
                if self.lay[ch][1] > self.lay[ch][0]]

    def _probs(self, q, k, bias):
        self._k = k
        kf = k.float()
        if self.H != self.Hkv:
            kf = kf.repeat_interleave(self.H // self.Hkv, dim=1)
        s = torch.matmul(q.float(), kf.transpose(-1, -2)) / math.sqrt(q.shape[-1])
        s = s + bias
        if self.mode == "sharpen":
            s = scale_carry_scores(s, self.lay["real"], self._carry_ranges(),
                                   self.alpha)
        P = torch.softmax(s, dim=-1)
        if self.mode == "oracle":
            for ch, cols in self.fact.items():
                if cols:
                    P = redistribute(P, self.lay["real"], self.lay[ch], cols)
        return P

    def add_read(self, blk, P, lay, ctx):
        """P [H, S, S] fp32 probabilities of one attention call."""
        qi = lay["real"][1] - 1
        k = self._k[0].float()                      # [Hkv, S, d]
        rec = {}
        for ch, cols in self.fact.items():
            if cols:
                rec[ch] = {**fact_lift(P[:, qi], lay[ch], cols),
                           "keys": key_cos(k, lay[ch], cols)}
        self.rec[self.label(blk)] = rec


def check_layout(model, cortex, prompt_ids, m_cross, forward: Callable,
                 hidden: int, dual: bool) -> dict:
    """Wrap prefix_pack for one forward: the packed E block must be the
    carry's E rows IN ORDER (cosine; e_read_norm_target may rescale), with
    one E (and Z) column per carry row.  Returns the measured numbers."""
    orig, got = cortex.prefix_pack, {}

    def pack(*a, **k):
        out = orig(*a, **k)
        got["packed"], got["nE"], got["nZ"] = (out[0].detach(),
                                               int(cortex._n_pre),
                                               int(cortex._n_zpre))
        return out
    cortex.prefix_pack = pack
    try:
        forward(prompt_ids, m_cross)
    finally:
        del cortex.prefix_pack
    R = int(m_cross.shape[1])
    pk = got["packed"][0].float()
    e = F.normalize(m_cross[0, :, :hidden].float(), dim=-1)
    cos_e = (F.normalize(pk[:R], dim=-1) * e).sum(-1)
    res = {"rows": R, "nE": got["nE"], "nZ": got["nZ"],
           "min_cos_e": float(cos_e.min())}
    if dual and got["nZ"]:
        z = F.normalize(m_cross[0, :, hidden:].float(), dim=-1)
        cz = (F.normalize(pk[R:2 * R], dim=-1) * z).sum(-1)
        res["min_cos_z"] = float(cz.min())    # latent_embed may rotate: informational
    return res
