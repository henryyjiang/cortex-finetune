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
"""
from __future__ import annotations

import argparse
import json
import os
import random

GUARD_KEEP = 0.8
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


def paired_diff(A: dict, B: dict, k, b: str):
    """R_A - R_B on the items both hold, resampled jointly: (point, lo, hi, n)."""
    ids = sorted(set(pick(A, k, b)) & set(pick(B, k, b)))
    a = [_cols(A[i], k) for i in ids]
    c = [_cols(B[i], k) for i in ids]
    ra, rb = ratio_R(a), ratio_R(c)
    if ra is None or rb is None:
        return None, None, None, len(ids)
    rng, boots = random.Random(SEED), []
    for _ in range(N_BOOT):
        ix = [rng.randrange(len(ids)) for _ in ids]
        x, y = ratio_R([a[j] for j in ix]), ratio_R([c[j] for j in ix])
        if x is not None and y is not None:
            boots.append(x - y)
    boots.sort()
    if len(boots) < 20:
        return ra - rb, None, None, len(ids)
    return ra - rb, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1], len(ids)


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
