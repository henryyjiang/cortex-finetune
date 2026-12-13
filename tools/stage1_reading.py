"""Stage 1 of the 2026-12-09 long-term plan: the PRE-REGISTERED reading.

Written and pushed before any of these results existed.  Three questions:

  Q1  rowdrop from babi (pm-babi_rowdrop-fb10 / -fb20) vs its p = 0 twin
      (pm-babi-fb, same branch, cursor, seed): does dropout on an EXISTING read
      let a far fact be read from the few rows that survive?   (plan problem 1a)
  Q2  pm-babi-fb@48558 vs pm-babi@46558, its own start: does 2,000 more updates
      raise the read ceiling, and does the far read erode?   (problems 2, 3)
  Q3  babi's horizon: does Z still matter further back than E?   (problem 5)

Q1/Q2 read the RESTORE=1 read-outs (restore/items.jsonl).  R is the read probe's
ratio of means, [donor - X] / [donor - fact in window] (read_probe.read_recovery);
two models are compared on the SAME qa1 items, bootstrapped jointly.

  Q1  guard   R_16 at d = 1 >= GUARD_KEEP x the twin's, else READ LOST (fb's p50
              lost the whole read: R 0 at every K)
      verdict own R at d 5-8, drop - twin: CI above 0 HELPS, below 0 HURTS,
              else NO CHANGE.  Reported: R_4/R_16 at 9+ (the quorum, clean band)
  Q2  ceiling R_16 over all distances, fb - start: CI above 0 RISES (the plan's
              target is 0.7), below 0 FALLS, else FLAT
      erosion own R at d 5-8, fb - start: CI below 0 ERODES, above 0 IMPROVES,
              else HOLDS
  Stage 2 fix 1a (fewer-row read) if any rowdrop limb passes the guard and
          HELPS; otherwise fix 1b (whole-chunk eviction).

Q3 reads HORIZON=1 (horizon_e/, horizon_z/ results.json, per-row deltas).  Rows
in --pads are dropped (EOS-padded PG-19 rows score 2-7 nats on cortex limbs).
Far share H_c = sum_{d 5-7} I_c(d) / sum_{d 1-7} I_c(d), means over rows, rows
bootstrapped jointly for both channels.  H_Z - H_E: CI above 0 Z OUTLASTS E,
below 0 E OUTLASTS Z, else SAME HORIZON.  A channel whose total I is <= 0 is
UNREAD and gets no verdict.

  python tools/stage1_reading.py \
      --start eval_results/pm/limbs/pm-babi/restore \
      --twin eval_results/pm/limbs/pm-babi-fb/restore \
      --drop eval_results/pm/limbs/pm-babi_rowdrop-fb10/restore \
             eval_results/pm/limbs/pm-babi_rowdrop-fb20/restore \
      --horizon eval_results/pm/limbs/pm-babi \
      --pads ../local_probes/pg19_pad_rows.json

STAGE 2 (2026-12-11, written before any of its results; fix 1b was dropped:
a 4-chunk buffer is useless).  Two limbs from pm-babi@46558 to 48558, each
read against the same twin, pm-babi-fb:

  Q4  WRITE_W=4 (pm-babi-fbw4): each chunk written as 4 rows, so the 64-slot
      buffer holds 16 chunks instead of 4.  RESTORE=1 read-outs.
      guard   its whole fact chunk at d = 1, R_4, >= GUARD_KEEP x the twin's
              R_16, else READ LOST (4 rows could not hold the chunk)
      verdict own R at d 5-8, w4 - twin: HELPS / HURTS / NO CHANGE
      reported: R_4 at d = 1 on both (4 rows written as 4 vs 4 of 16 rows)
  Q5  WRITE_LOCAL (pm-babi-fblocal): 12 of the 16 slots see one quarter of
      the chunk each (3 per quarter), 4 see all of it.  ANATOMY=1 read-outs,
      the twin's being the measurement run first.
      guard   R_16 at d = 1 >= GUARD_KEEP x the twin's, else READ LOST
      coverage  R with only the fact's own quarter's 3 rows back minus R with
              the opposite quarter's 3 rows, paired over items: CI above 0
              LOCAL, below 0 INVERTED, else NOT LOCAL.  The twin's same
              difference is the baseline (its "quarters" are arbitrary slots)
      far     own R at d 5-8, local - twin: HELPS / HURTS / NO CHANGE
      reported: own-quarter R / all-rows R (how much of the chunk 3 rows carry)

  python tools/stage1_reading.py \
      --twin eval_results/pm/limbs/pm-babi-fb/restore \
      --w4 eval_results/pm/limbs/pm-babi-fbw4/restore \
      --twin_anatomy eval_results/pm/limbs/pm-babi-fb/anatomy \
      --local eval_results/pm/limbs/pm-babi-fblocal/anatomy

Q6 (2026-12-13, written before any of its results).  Q4 and Q5 lost the read.
Re-reading the twin's anatomy items showed why: its read runs on slots 3-5
(those 3 rows restored alone give R 0.37 of all 16 rows' 0.43, at every
distance), so a far fact is lost when THOSE rows are evicted.  Q6 asks, on
pm-babi-fb@48558 with zero updates (RETAIN=1 read-out), whether a buffer that
evicts the other rows first would keep far facts.  Per slot SET, on the same
items:

  guard     R_retain at d = 1 >= GUARD_KEEP x R_own at d = 1, else BROKEN (the
            newest chunk is kept whole, so the rebuilt carry itself moved the read)
  far       R_retain - R_own at d 5-8, paired: CI above 0 HELPS, below 0
            HURTS, else NO CHANGE.  9+ the same, reported (a SET reaches
            (64 - 16) / |SET| older chunks, so 9+ is partly out of reach)
  verdict   PASS = guard, far HELPS and R_retain(5-8) >= RETAIN_TARGET;
            HELPS, UNDER TARGET; NO CHANGE; HURTS; BROKEN
  near      R_retain - R_own at d 2-4, reported: what dropping the recent
            chunks' other rows costs
  stale     R_retain - R_own at d 5-8 on the items whose retained carry holds
            an earlier move of the same person the natural carry had lost,
            reported (the read is age-blind: kept old facts can out-vote)
  crowding  the SET restored alone into the fact chunk: share = R_set / R_full.
            share(fact chunk holds >= 2 parsed facts) - share(1 fact), each
            bucket bootstrapped on its own: CI below 0 CROWDED (the few content
            slots hold less of a busier chunk), else NOT CROWDED; n/a under
            CROWD_MIN_N items a bucket
  next      a PASS set -> a buffer limb that keeps that many rows per old
            chunk (its own pre-registration).  CROWDED on the set that passes
            -> that limb must also give the write MORE long-lived slots than
            the 2-3 the read uses today, so content can spread, not just keep
            today's.  No PASS -> keeping content rows does not bring far facts
            back at zero updates; read the stale line before anything else.

  python tools/stage1_reading.py --retain eval_results/pm/limbs/pm-babi-fb/retain
"""
from __future__ import annotations

import argparse
import json
import os
import random

GUARD_KEEP = 0.8
RETAIN_TARGET = 0.30     # Q6: R at d 5-8 (the twin's slots 3-5 restored alone: 0.40)
CROWD_MIN_N = 30         # Q6: items per fact-count bucket for a crowding verdict
FAR, NEAR = range(5, 8), range(1, 8)
N_BOOT, SEED = 2000, 0


def band(d: int) -> str:
    return "1" if d <= 1 else "2-4" if d <= 4 else "5-8" if d <= 8 else "9+"


def load_items(path: str) -> dict:
    """id -> item, kept as read_probe.summarize_restore keeps them."""
    out = {}
    with open(os.path.join(path, "items.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            it = json.loads(line)
            if it.get("swap") and it.get("restore") and it["restore"].get("fiw") is not None:
                out[it["id"]] = it
    return out


def _cols(it, k):
    x = it["own_nll"] if k == "own" else it["restore"]["k"][str(k)]["nll"]
    return it["swap"]["both"]["nll_gold"], x, it["restore"]["fiw"]


def _has(it, k):
    return k == "own" or str(k) in it["restore"]["k"]


def ratio_R(rows) -> float | None:
    """[mean donor - mean x] / [mean donor - mean fiw]; None if nothing to recover."""
    if not rows:
        return None
    n = len(rows)
    d, x, f = (sum(r[i] for r in rows) / n for i in range(3))
    return None if d - f <= 0 else (d - x) / (d - f)


def pick(items: dict, k, b: str) -> list:
    return [i for i, it in items.items() if _has(it, k) and (b == "all" or band(it["distance"]) == b)]


def R(items: dict, k, b: str):
    return ratio_R([_cols(items[i], k) for i in pick(items, k, b)])


def boot_diff(a: list, c: list):
    """R(a) - R(c), rows paired by index, resampled jointly: (point, lo, hi, n)."""
    ra, rb = ratio_R(a), ratio_R(c)
    if ra is None or rb is None:
        return None, None, None, len(a)
    rng, boots = random.Random(SEED), []
    for _ in range(N_BOOT):
        ix = [rng.randrange(len(a)) for _ in a]
        x, y = ratio_R([a[j] for j in ix]), ratio_R([c[j] for j in ix])
        if x is not None and y is not None:
            boots.append(x - y)
    boots.sort()
    if len(boots) < 20:
        return ra - rb, None, None, len(a)
    return ra - rb, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1], len(a)


def paired_diff(A: dict, B: dict, k, b: str, kb=None):
    """R_A(k) - R_B(kb, default k) on the items both hold, resampled jointly."""
    kb = k if kb is None else kb
    ids = sorted(set(pick(A, k, b)) & set(pick(B, kb, b)))
    return boot_diff([_cols(A[i], k) for i in ids], [_cols(B[i], kb) for i in ids])


def _gcols(it, g):
    return it["swap"]["both"]["nll_gold"], it["restore"]["groups"][g]["nll"], it["restore"]["fiw"]


def group_diff(items: dict, a: str, b: str):
    """Within one model: R with group a back - R with group b back."""
    ids = [i for i, it in items.items() if {a, b} <= set(it["restore"].get("groups") or {})]
    return boot_diff([_gcols(items[i], a) for i in ids], [_gcols(items[i], b) for i in ids])


def sign(lo, hi, up: str, down: str, flat: str) -> str:
    if lo is None:
        return "n/a"
    return up if lo > 0 else down if hi < 0 else flat


def q1(drop: dict, twin: dict) -> dict:
    r_d, r_t = R(drop, 16, "1"), R(twin, 16, "1")
    guard = r_d is not None and r_t is not None and r_t > 0 and r_d >= GUARD_KEEP * r_t
    p, lo, hi, n = paired_diff(drop, twin, "own", "5-8")
    q = {name: (lambda a, b: None if a is None or not b else a / b)(R(m, 4, "9+"), R(m, 16, "9+"))
         for name, m in (("drop", drop), ("twin", twin))}
    verdict = "READ LOST" if not guard else sign(lo, hi, "HELPS", "HURTS", "NO CHANGE")
    return {"R16_d1": (r_d, r_t), "guard": guard, "own_5_8_diff": (p, lo, hi, n),
            "quorum_9plus": q, "verdict": verdict}


def q2(fb: dict, start: dict) -> dict:
    c = paired_diff(fb, start, 16, "all")
    e = paired_diff(fb, start, "own", "5-8")
    return {"ceiling": c, "ceiling_verdict": sign(c[1], c[2], "RISES", "FALLS", "FLAT"),
            "R16_all": (R(fb, 16, "all"), R(start, 16, "all")),
            "erosion": e, "erosion_verdict": sign(e[1], e[2], "IMPROVES", "ERODES", "HOLDS")}


def q4(w4: dict, twin: dict) -> dict:
    r_w, r_t = R(w4, 4, "1"), R(twin, 16, "1")
    guard = r_w is not None and r_t is not None and r_t > 0 and r_w >= GUARD_KEEP * r_t
    p, lo, hi, n = paired_diff(w4, twin, "own", "5-8")
    return {"R_full_d1": (r_w, r_t), "guard": guard, "own_5_8_diff": (p, lo, hi, n),
            "R4_d1": (r_w, R(twin, 4, "1")),
            "verdict": "READ LOST" if not guard else sign(lo, hi, "HELPS", "HURTS", "NO CHANGE")}


def q5(local: dict, twin: dict) -> dict:
    r_l, r_t = R(local, 16, "1"), R(twin, 16, "1")
    guard = r_l is not None and r_t is not None and r_t > 0 and r_l >= GUARD_KEEP * r_t
    cov, base = group_diff(local, "own", "other"), group_diff(twin, "own", "other")
    far = paired_diff(local, twin, "own", "5-8")
    ids = [i for i, it in local.items() if "own" in (it["restore"].get("groups") or {})
           and "16" in it["restore"]["k"]]
    r_own = ratio_R([_gcols(local[i], "own") for i in ids])
    r_all = ratio_R([_cols(local[i], 16) for i in ids])
    return {"R16_d1": (r_l, r_t), "guard": guard, "coverage": cov, "coverage_twin": base,
            "coverage_verdict": sign(cov[1], cov[2], "LOCAL", "INVERTED", "NOT LOCAL"),
            "own_share": None if r_own is None or not r_all else r_own / r_all,
            "own_5_8_diff": far,
            "verdict": "READ LOST" if not guard else sign(far[1], far[2], "HELPS", "HURTS", "NO CHANGE")}


def _rcols(it, n):
    return it["swap"]["both"]["nll_gold"], it["restore"]["retain"][n]["nll"], it["restore"]["fiw"]


def retain_diff(items: dict, n: str, b: str, sel=lambda it: True):
    """Within one model: R with SET n's retained carry - R with the own carry."""
    ids = [i for i, it in items.items() if n in (it["restore"].get("retain") or {})
           and band(it["distance"]) == b and sel(it)]
    return boot_diff([_rcols(items[i], n) for i in ids], [_cols(items[i], "own") for i in ids])


def crowding(items: dict, n: str):
    """share(>= 2 facts) - share(1 fact), share = R(SET alone) / R(whole chunk),
    each bucket resampled on its own: (point, lo, hi, (n_busy, n_single))."""
    def rows(pred):
        out = []
        for it in items.values():
            g = (it["restore"].get("groups") or {}).get(f"set:{n}")
            if g is None or not pred(it.get("src_facts", 1)):
                continue
            full = it["restore"]["k"][str(max(int(k) for k in it["restore"]["k"]))]["nll"]
            d, f = it["swap"]["both"]["nll_gold"], it["restore"]["fiw"]
            out.append(((d, g["nll"], f), (d, full, f)))
        return out

    def share(rows):
        a, b = ratio_R([r[0] for r in rows]), ratio_R([r[1] for r in rows])
        return None if a is None or b is None or b <= 0 else a / b
    A, B = rows(lambda k: k >= 2), rows(lambda k: k <= 1)
    sa, sb = share(A), share(B)
    if len(A) < CROWD_MIN_N or len(B) < CROWD_MIN_N or sa is None or sb is None:
        return None, None, None, (len(A), len(B))
    rng, boots = random.Random(SEED), []
    for _ in range(N_BOOT):
        x = share([A[rng.randrange(len(A))] for _ in A])
        y = share([B[rng.randrange(len(B))] for _ in B])
        if x is not None and y is not None:
            boots.append(x - y)
    boots.sort()
    if len(boots) < 20:
        return sa - sb, None, None, (len(A), len(B))
    return sa - sb, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1], (len(A), len(B))


def q6(items: dict) -> dict:
    names = next((list(it["restore"]["retain"]) for it in items.values()
                  if it["restore"].get("retain")), [])
    out = {}
    for n in names:
        has = {i: it for i, it in items.items() if n in (it["restore"].get("retain") or {})}
        r_ret = ratio_R([_rcols(it, n) for it in has.values() if band(it["distance"]) == "1"])
        r_own = R(has, "own", "1")
        guard = r_ret is not None and r_own is not None and r_own > 0 and r_ret >= GUARD_KEEP * r_own
        far, far9 = retain_diff(items, n, "5-8"), retain_diff(items, n, "9+")
        r_far = ratio_R([_rcols(it, n) for it in has.values() if band(it["distance"]) == "5-8"])
        helps = sign(far[1], far[2], "HELPS", "HURTS", "NO CHANGE")
        if not guard:
            verdict = "BROKEN"
        elif helps != "HELPS":
            verdict = helps
        elif r_far is not None and r_far >= RETAIN_TARGET:
            verdict = "PASS"
        else:
            verdict = "HELPS, UNDER TARGET"
        cr = crowding(items, n)
        out[n] = {"R_d1": (r_ret, r_own), "guard": guard, "R_5_8": r_far,
                  "far": far, "far_verdict": helps,
                  "far_9plus": far9, "far_9plus_verdict": sign(far9[1], far9[2], "HELPS", "HURTS", "NO CHANGE"),
                  "near_2_4": retain_diff(items, n, "2-4"),
                  "stale_5_8": retain_diff(items, n, "5-8", lambda it, n=n: (
                      it["restore"]["retain"][n]["conflict"]
                      and not it["restore"]["retain"][n]["conflict_natural"])),
                  "crowding": cr, "crowding_verdict": "n/a" if cr[1] is None else
                  ("CROWDED" if cr[2] < 0 else "NOT CROWDED"),
                  "verdict": verdict}
    return out


def load_horizon(path: str, pads: set) -> dict:
    """depth -> {row: delta} for one channel, pad rows dropped."""
    with open(os.path.join(path, "results.json"), encoding="utf-8") as fh:
        rep = json.load(fh)
    return {int(d): {r: v for r, v in zip(x["rows"], x["deltas"]) if r not in pads}
            for d, x in rep["depths"].items()}


def far_share(I: dict, rows: list):
    tot = sum(sum(I[d][r] for r in rows) for d in NEAR) / len(rows)
    far = sum(sum(I[d][r] for r in rows) for d in FAR) / len(rows)
    return None if tot <= 0 else far / tot


def q3(E: dict, Z: dict) -> dict:
    rows = sorted(set.intersection(*(set(C[d]) for C in (E, Z) for d in NEAR)))
    he, hz = far_share(E, rows), far_share(Z, rows)
    out = {"n_rows": len(rows), "H_E": he, "H_Z": hz,
           "I_E": {d: sum(E[d][r] for r in rows) / len(rows) for d in NEAR},
           "I_Z": {d: sum(Z[d][r] for r in rows) / len(rows) for d in NEAR}}
    if he is None or hz is None:
        out["verdict"] = "UNREAD: " + ", ".join(c for c, h in (("E", he), ("Z", hz)) if h is None)
        return out
    rng, boots = random.Random(SEED), []
    for _ in range(N_BOOT):
        ix = [rows[rng.randrange(len(rows))] for _ in rows]
        a, b = far_share(E, ix), far_share(Z, ix)
        if a is not None and b is not None:
            boots.append(b - a)
    boots.sort()
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]
    out.update(diff=(hz - he, lo, hi),
               verdict=sign(lo, hi, "Z OUTLASTS E", "E OUTLASTS Z", "SAME HORIZON"))
    return out


def _f(v):
    return "n/a" if v is None else f"{v:+.3f}"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start", help="pm-babi@46558 restore dir")
    p.add_argument("--twin", help="pm-babi-fb@48558 restore dir (rowdrop p = 0)")
    p.add_argument("--drop", nargs="*", default=[], help="rowdrop-from-babi restore dirs")
    p.add_argument("--horizon", help="limb dir holding horizon_e/ and horizon_z/")
    p.add_argument("--pads", help="json list of PG-19 rows to drop from the horizon")
    p.add_argument("--w4", help="Q4: pm-babi-fbw4 restore dir")
    p.add_argument("--twin_anatomy", help="Q5: pm-babi-fb anatomy dir (the measurement)")
    p.add_argument("--local", help="Q5: pm-babi-fblocal anatomy dir")
    p.add_argument("--retain", help="Q6: pm-babi-fb retain dir (RETAIN=1 read-out)")
    p.add_argument("--out", help="write the readings here as json")
    a = p.parse_args()
    res, twin = {}, load_items(a.twin) if a.twin else None
    for d in a.drop:
        r = res[f"Q1 {d}"] = q1(load_items(d), twin)
        print(f"Q1 {d}\n  R16 d=1 {_f(r['R16_d1'][0])} vs twin {_f(r['R16_d1'][1])}  guard "
              f"{'ok' if r['guard'] else 'FAIL'}\n  own R 5-8 diff {_f(r['own_5_8_diff'][0])} "
              f"[{_f(r['own_5_8_diff'][1])}, {_f(r['own_5_8_diff'][2])}] n={r['own_5_8_diff'][3]}"
              f"\n  quorum R4/R16 9+ {_f(r['quorum_9plus']['drop'])} vs twin "
              f"{_f(r['quorum_9plus']['twin'])}\n  -> {r['verdict']}")
    if twin and a.start:
        r = res["Q2"] = q2(twin, load_items(a.start))
        print(f"Q2 babi-fb vs babi@46558\n  R16 all {_f(r['R16_all'][0])} vs {_f(r['R16_all'][1])}, "
              f"diff [{_f(r['ceiling'][1])}, {_f(r['ceiling'][2])}] -> CEILING {r['ceiling_verdict']}"
              f"\n  own R 5-8 diff {_f(r['erosion'][0])} [{_f(r['erosion'][1])}, "
              f"{_f(r['erosion'][2])}] -> {r['erosion_verdict']}")
    if a.drop:
        win = [d for d in a.drop if res[f"Q1 {d}"]["verdict"] == "HELPS"]
        res["stage2"] = (f"1a: fewer-row read ({', '.join(win)})" if win
                         else "1b: whole-chunk eviction")
        print(f"STAGE 2 -> {res['stage2']}")
    if a.w4 and twin:
        r = res["Q4"] = q4(load_items(a.w4), twin)
        print(f"Q4 w4 vs babi-fb\n  whole fact chunk d=1: R4 {_f(r['R_full_d1'][0])} vs twin R16 "
              f"{_f(r['R_full_d1'][1])}  guard {'ok' if r['guard'] else 'FAIL'}\n  4 rows d=1: "
              f"w4 {_f(r['R4_d1'][0])} vs 4 of the twin's 16 {_f(r['R4_d1'][1])}\n  own R 5-8 diff "
              f"{_f(r['own_5_8_diff'][0])} [{_f(r['own_5_8_diff'][1])}, {_f(r['own_5_8_diff'][2])}] "
              f"n={r['own_5_8_diff'][3]}\n  -> {r['verdict']}")
    if a.local and a.twin_anatomy:
        r = res["Q5"] = q5(load_items(a.local), load_items(a.twin_anatomy))
        c, b, d = r["coverage"], r["coverage_twin"], r["own_5_8_diff"]
        print(f"Q5 local vs babi-fb\n  R16 d=1 {_f(r['R16_d1'][0])} vs twin {_f(r['R16_d1'][1])}  "
              f"guard {'ok' if r['guard'] else 'FAIL'}\n  own - other quarter {_f(c[0])} "
              f"[{_f(c[1])}, {_f(c[2])}] n={c[3]} (twin {_f(b[0])} [{_f(b[1])}, {_f(b[2])}]) "
              f"-> {r['coverage_verdict']}\n  own quarter / all rows {_f(r['own_share'])}\n"
              f"  own R 5-8 diff {_f(d[0])} [{_f(d[1])}, {_f(d[2])}] n={d[3]}\n  -> {r['verdict']}")
    if a.retain:
        res["Q6"] = q6(load_items(a.retain))
        ci = lambda t: f"{_f(t[0])} [{_f(t[1])}, {_f(t[2])}] n={t[3]}"  # noqa: E731
        for n, r in res["Q6"].items():
            print(f"Q6 retain SET {n}\n  R d=1 {_f(r['R_d1'][0])} vs own {_f(r['R_d1'][1])}  "
                  f"guard {'ok' if r['guard'] else 'FAIL'}\n  R 5-8 {_f(r['R_5_8'])} "
                  f"(target {RETAIN_TARGET}); retain - own 5-8 {ci(r['far'])} -> {r['far_verdict']}"
                  f"\n  9+ {ci(r['far_9plus'])} -> {r['far_9plus_verdict']}"
                  f"\n  near 2-4 {ci(r['near_2_4'])}\n  stale 5-8 {ci(r['stale_5_8'])}"
                  f"\n  crowding share(>=2 facts) - share(1) {ci(r['crowding'])} -> "
                  f"{r['crowding_verdict']}\n  -> {r['verdict']}")
    if a.horizon:
        pads = set(json.load(open(a.pads))) if a.pads else set()
        r = res["Q3"] = q3(load_horizon(os.path.join(a.horizon, "horizon_e"), pads),
                           load_horizon(os.path.join(a.horizon, "horizon_z"), pads))
        print(f"Q3 horizon, {r['n_rows']} rows\n  I_E " +
              " ".join(f"{v:+.4f}" for v in r["I_E"].values()) + "\n  I_Z " +
              " ".join(f"{v:+.4f}" for v in r["I_Z"].values()) +
              f"\n  far share E {_f(r['H_E'])} Z {_f(r['H_Z'])} -> {r['verdict']}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
