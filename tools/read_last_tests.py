"""The three tests run in parallel to close retrain blockers 1, 3 and 4
(2026-12-28, Henry).  Every bar below was written BEFORE any result.

Q13  policy-gradient eviction (blocker 1, the last eviction test).
     pm-babi-pg: evals/pg_keep_policy.py tunes the keep net from the untrained
     start by REINFORCE on real forwards; SELECT=1 chooses a snapshot or a blend
     on fresh stories -> pm-babi-pgsel; FAR=1 on it.  Against the start's own
     FAR items (pm-babi-fb/keep_start), paired by id (Henry 12-25's bar):
       guard    R_pg(d = 1) >= GUARD_KEEP x R_start(d = 1), else BREAKS NEAR
       verdict  R_pg - R_start pooled over d >= 2: lower 95% CI > 0 -> PG WINS
                (the trained eviction ships); else NO GAIN.
       reported bands 2-4 / 5-8 / 9+, conflict vs clean items, and vs novel3
                (pm-babi-fb/novel) if given.
     If SELECT exits 1 (the start beat every snapshot), there is no pgsel
     checkpoint and Q13 is NO GAIN without a FAR run.
     next  PG WINS -> its policy; NO GAIN / BREAKS NEAR -> rule-based eviction
           (Henry 12-28; start vs novel3 chosen on this table), and blocker 1
           is marked off either way.

Q14  bAbI-mix text cost (blocker 3).  Three limbs from pm-babi-fb@48558, 2,000
     updates each, the same 16,000 fresh mix rows in the same order, 100% / 25%
     / 0% of rows a bAbI story (pm_limbs BABI_SHARE).  TEXTCOST=1 read-outs at
     50558: val NLL on the same 400 PG-19 rows (13 padded rows dropped) and 400
     FineWeb-Edu rows, and the FAR items.  Per row: chunk 1 and the mean of
     chunks 2-8, paired, normal 95% CI over rows; X = share - share0.
       instrument  share100 - share0 on PG-19 chunks 2+: lower CI > 0, else COST
                   NOT REPRODUCED (all three start from fb, which already paid
                   babi's cost; 2,000 updates may not show it) and Q14 reads
                   nothing about the share
       verdict     share25 - share0, PG-19 chunks 2+ AND chunk 1: upper CI <=
                   TEXT_BAR (0.01) on both -> WITHIN BAR; lower CI > TEXT_BAR on
                   either -> COST; else NEAR BAR
       recall      share25 vs share100 on FAR: R(d = 1) >= GUARD_KEEP x and
                   pooled d >= 2 diff lower CI > -RECALL_TOL (0.05) -> HOLDS,
                   else LOST
       reported    FineWeb-Edu the same way; share0's recall (does the read
                   fade without stories?)
       next        WITHIN BAR + HOLDS -> 25% goes into the retrain recipe and
                   blocker 3 is marked off; COST + HOLDS -> a lower share or a
                   taper; LOST -> the read needs the share: its cost is memory's.

Q15  out-of-window instrument (blocker 4).  tools/relabel_in_window.py rewrites
     the records with the story-only flag (eval_babilong.py writes it itself
     from 2026-12-28).  Then gate row 1 again, memory arm vs control, rank
     top-1 on qa1+qa2 with the gold NOT in the window, by length, McNemar:
       instrument  every record file carries in_window_rule = story, and on qa1
                   the out-of-window items include rooms the demos name
                   (bathroom, hallway, office, garden), which the old flag could
                   never leave out
       reported    on - off top-1 by length with b/c and p; items that moved
                   out of window.  No verdict: the corrected stratum replaces the
                   old one wherever it was quoted (the paper's numbers too).

Q16  the last round of training-free novelty rules (2026-12-30, Henry locked the
     arms; written BEFORE any result).  Zero updates on pm-babi-fb@48558, the rule
     inside the buffer (buffers.py KEEP_RANKED): ladder, rr (round-robin, alpha
     0.75), global, and tuned (the round-robin grid pick of evals/select_keep_policy.py
     --rules, if it ran).  Each arm has the 800-item FAR set (rule_<arm>/, same ids
     as novel/ and keep_start/) and a 200-item 32k set (rule_<arm>_32k/; baselines
     novel_32k/, keep_start_32k/).  Per arm vs novel3, paired by item id, R by
     read_probe's ratio, 95% bootstrap CI over items:
       PRIMARY  R at distance 18+, the 800 set's and the 32k set's 18+ items pooled:
                lower CI > 0.
       GUARD near  pooled R at distance 1-8 (800 set): point >= -NEAR_PT (-0.02)
                and lower CI > -NEAR_LO (-0.05).
       GUARD text  rules_select/keep_rules.json report_vs_novel3 (the odd 300
                stories, every arm alike): book text upper CI <= +TEXT_TOK (0.005
                nats/token).  No json -> the arm cannot pass.
       reported bands 1 / 2-4 / 5-8 / 9-17 / 18-25 / 26-33 / 34+ (both sets), conflict
                vs clean (restore.conflict_own) at 18+ and past 1, every arm vs the
                start (18+ and past 1), E fact rows held per band (survival.e).
     DECISION: the winner is the passing arm with the best pooled R past distance
     1 over both sets (its difference from novel3 on the same items); if none
     passes, keep novel3 (v2_keep_novel=3, the rule already shipping).

  python tools/read_last_tests.py \\
      --pg eval_results/pm/limbs/pm-babi-pgsel/far --start eval_results/pm/limbs/pm-babi-fb/keep_start \\
      --novel eval_results/pm/limbs/pm-babi-fb/novel \\
      --share100 eval_results/pm/limbs/pm-babi-share100 --share25 eval_results/pm/limbs/pm-babi-share25 \\
      --share0 eval_results/pm/limbs/pm-babi-share0 \\
      --window_on eval_results/pm/limbs/pm-babi --window_off eval_results/pm/limbs/pm-babi_ctrl
  python tools/read_last_tests.py --q16 eval_results/pm/limbs/pm-babi-fb
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_longcontext_pairs import mcnemar_exact  # noqa: E402
from stage1_reading import GUARD_KEEP, R, _cols, _conflict, band, boot_diff, load_items, paired_diff  # noqa: E402

TEXT_BAR, RECALL_TOL = 0.01, 0.05
PG19_PADS = (33, 64, 76, 96, 211, 290, 299, 303, 315, 355, 359, 364, 368)   # EOS-padded val rows
DEMO_ROOMS = ("bathroom", "hallway", "office", "garden")   # rooms the qa1 demos name (eval_babilong.TASK_DEMOS)
BANDS = ("1", "2-4", "5-8", "9+")


def pooled2(A: dict, B: dict, sel=lambda it: True):
    ids = sorted(i for i in set(A) & set(B) if band(A[i]["distance"]) != "1" and sel(A[i]))
    return boot_diff([_cols(A[i], "own") for i in ids], [_cols(B[i], "own") for i in ids])


def q13(pg: dict, start: dict, novel: dict | None = None) -> dict:
    guard = R(pg, "own", "1") >= GUARD_KEEP * R(start, "own", "1")
    p = pooled2(pg, start)
    out = {"R_d1": (R(pg, "own", "1"), R(start, "own", "1")), "guard": guard, "pooled_2plus": p,
           "bands": {b: paired_diff(pg, start, "own", b) for b in BANDS},
           "conflict": pooled2(pg, start, _conflict), "clean": pooled2(pg, start, lambda it: not _conflict(it))}
    if novel:
        out["vs_novel"] = pooled2(pg, novel)
        out["start_vs_novel"] = pooled2(start, novel)
    out["verdict"] = ("BREAKS NEAR" if not guard else
                      "PG WINS" if p[1] is not None and p[1] > 0 else "NO GAIN")
    return out


NEAR_PT, NEAR_LO, TEXT_TOK = 0.02, 0.05, 0.005
Q16_ARMS = ("ladder", "rr", "global", "tuned")
Q16_BANDS = ((1, 1), (2, 4), (5, 8), (9, 17), (18, 25), (26, 33), (34, 10 ** 6))


def _span(lo: int, hi: int):
    return lambda it: lo <= it["distance"] <= hi


def pooled(A: dict, B: dict, sel) -> tuple:
    """R_A - R_B on the items both hold that `sel` keeps (by A's item), paired."""
    ids = sorted(i for i in A.keys() & B.keys() if sel(A[i]))
    return boot_diff([_cols(A[i], "own") for i in ids], [_cols(B[i], "own") for i in ids])


def fact_rows(items: dict, sel) -> float | None:
    v = [it["survival"]["e"]["n_fact_rows"] for it in items.values()
         if sel(it) and (it.get("survival") or {}).get("e")]
    return sum(v) / len(v) if v else None


def _both(res: str, name: str):
    """The 800 set + the 32k set of one arm, ids pooled; None if either is missing."""
    d8, d32 = os.path.join(res, name), os.path.join(res, name + "_32k")
    if not all(os.path.exists(os.path.join(d, "items.jsonl")) for d in (d8, d32)):
        return None, None
    a8 = load_items(d8)
    return a8, {**a8, **load_items(d32)}


def q16(res: str) -> dict:
    """Q16 (module docstring), read from one results dir (pm-babi-fb's)."""
    n8, n3 = _both(res, "novel")
    s8, st = _both(res, "keep_start")
    if n3 is None:
        return {"verdict": "MISSING novel/ or novel_32k/"}
    sj = os.path.join(res, "rules_select", "keep_rules.json")
    sel = json.load(open(sj, encoding="utf-8")) if os.path.exists(sj) else None
    far, near, past1 = _span(18, 10 ** 6), _span(1, 8), _span(2, 10 ** 6)
    out, arms = {"text_json": sel is not None}, {}
    for arm in ("novel3", "start") + Q16_ARMS:
        a8, a = (n8, n3) if arm == "novel3" else (s8, st) if arm == "start" else _both(res, f"rule_{arm}")
        if a is None:
            arms[arm] = {"missing": True}
            continue
        r = {"rows_by_band": {f"{lo}-{hi if hi < 10 ** 6 else ''}": fact_rows(a, _span(lo, hi))
                              for lo, hi in Q16_BANDS}}
        if arm != "novel3":
            r.update({"primary": pooled(a, n3, far), "near": pooled(a8, n8, near), "past1": pooled(a, n3, past1),
                      "bands": {f"{lo}-{hi if hi < 10 ** 6 else ''}": pooled(a, n3, _span(lo, hi))
                                for lo, hi in Q16_BANDS},
                      "conflict_18": pooled(a, n3, lambda it: far(it) and _conflict(it)),
                      "clean_18": pooled(a, n3, lambda it: far(it) and not _conflict(it)),
                      "conflict_past1": pooled(a, n3, lambda it: past1(it) and _conflict(it)),
                      "clean_past1": pooled(a, n3, lambda it: past1(it) and not _conflict(it))})
            if st is not None and arm != "start":
                r["vs_start"] = {"primary": pooled(a, st, far), "past1": pooled(a, st, past1)}
        if arm in Q16_ARMS:
            name = (sel or {}).get("arms", {}).get(arm)
            t = (sel or {}).get("report_vs_novel3", {}).get(name, {}).get("text_per_tok") if name else None
            p, n = r["primary"], r["near"]
            r["text"] = t
            r["pass_primary"] = p[1] is not None and p[1] > 0
            r["pass_near"] = n[0] is not None and n[0] >= -NEAR_PT and n[1] is not None and n[1] > -NEAR_LO
            r["pass_text"] = t is not None and t[2] is not None and t[2] <= TEXT_TOK
            r["passes"] = r["pass_primary"] and r["pass_near"] and r["pass_text"]
        arms[arm] = r
    out["arms"] = arms
    ok = [a for a in Q16_ARMS if arms[a].get("passes")]
    win = max(ok, key=lambda a: arms[a]["past1"][0]) if ok else None
    out["winner"] = win
    out["verdict"] = f"WINNER {win}" if win else "KEEP novel3"
    return out


def val_rows(path: str, pads=()) -> dict:
    """row -> (chunk 1 NLL, mean of chunks 2+) from eval_val_nll's per_sample."""
    d = json.load(open(path, encoding="utf-8"))
    return {r["row"]: (r["per_chunk"][0], sum(r["per_chunk"][1:]) / len(r["per_chunk"][1:]))
            for r in d["per_sample"] if r["row"] not in pads and len(r["per_chunk"]) > 1}


def paired_mean(a: dict, b: dict, k: int):
    """mean of a - b over shared rows, normal 95% CI: (pt, lo, hi, n)."""
    xs = [a[r][k] - b[r][k] for r in sorted(a.keys() & b.keys())]
    n = len(xs)
    if n < 2:
        return None, None, None, n
    m = sum(xs) / n
    h = 1.96 * math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1) / n)
    return m, m - h, m + h, n


def q14(s100: str, s25: str, s0: str) -> dict:
    out = {}
    for key, pads in (("pg19", PG19_PADS), ("fwedu", ())):
        v = {n: val_rows(os.path.join(d, f"val_nll_{key}.json"), pads) for n, d in
             (("100", s100), ("25", s25), ("0", s0)) if os.path.exists(os.path.join(d, f"val_nll_{key}.json"))}
        if len(v) == 3:
            out[key] = {f"{s} - 0 {w}": paired_mean(v[s], v["0"], k)
                        for s in ("100", "25") for k, w in ((0, "chunk1"), (1, "chunks2+"))}
    pg = out.get("pg19")
    if pg is None:
        out["verdict"] = "MISSING PG-19 val NLL"
        return out
    lo100 = pg["100 - 0 chunks2+"][1]
    out["instrument"] = lo100 is not None and lo100 > 0
    c = [pg["25 - 0 chunks2+"], pg["25 - 0 chunk1"]]
    out["text"] = ("COST NOT REPRODUCED" if not out["instrument"] else
                   "WITHIN BAR" if all(x[2] is not None and x[2] <= TEXT_BAR for x in c) else
                   "COST" if any(x[1] is not None and x[1] > TEXT_BAR for x in c) else "NEAR BAR")
    far = {n: load_items(os.path.join(d, "far")) for n, d in (("100", s100), ("25", s25), ("0", s0))
           if os.path.exists(os.path.join(d, "far", "items.jsonl"))}
    if "100" in far and "25" in far:
        g = R(far["25"], "own", "1") >= GUARD_KEEP * R(far["100"], "own", "1")
        p = pooled2(far["25"], far["100"])
        out["recall"] = {"R_d1": (R(far["25"], "own", "1"), R(far["100"], "own", "1")), "guard": g,
                         "pooled_2plus": p,
                         "verdict": "HOLDS" if g and p[1] is not None and p[1] > -RECALL_TOL else "LOST"}
        if "0" in far:
            out["recall"]["share0_vs_100"] = pooled2(far["0"], far["100"])
            out["recall"]["share0_R_d1"] = R(far["0"], "own", "1")
    rv = out.get("recall", {}).get("verdict")
    out["verdict"] = (out["text"] if rv is None else
                      f"{out['text']}, RECALL {rv}")
    return out


def top1_records(path: str) -> dict:
    out = {}
    for line in open(os.path.join(path, "babilong", "records.jsonl"), encoding="utf-8"):
        r = json.loads(line)
        rank = min(range(len(r["candidates"])), key=lambda i: r["cand_nll"][i])
        out[r["id"]] = {"task": r["task"], "bucket": r["bucket"], "in": r["gold_in_final_window"],
                        "old": r.get("gold_in_window_incl_suffix"), "gold": r["gold"].strip().lower(),
                        "rule": r.get("in_window_rule"), "hit": r["candidates"][rank] == r["gold"]}
    return out


def q15(on_dir: str, off_dir: str) -> dict:
    on, off = top1_records(on_dir), top1_records(off_dir)
    relabelled = all(r["rule"] == "story" for r in list(on.values()) + list(off.values()))
    ids = sorted(on.keys() & off.keys())
    q1_out = [i for i in ids if on[i]["task"] == "qa1" and not on[i]["in"]]
    rows = {}
    for b in ("1k", "2k", "4k", "8k", "16k", "32k"):
        sel = [i for i in ids if on[i]["task"] in ("qa1", "qa2") and on[i]["bucket"] == b and not on[i]["in"]]
        if sel:
            bb = sum(on[i]["hit"] and not off[i]["hit"] for i in sel)
            cc = sum(off[i]["hit"] and not on[i]["hit"] for i in sel)
            rows[b] = {"n": len(sel), "on": sum(on[i]["hit"] for i in sel) / len(sel),
                       "off": sum(off[i]["hit"] for i in sel) / len(sel), "b": bb, "c": cc,
                       "p": mcnemar_exact(bb, cc)}
    return {"relabelled": relabelled,
            "demo_rooms_out": sum(on[i]["gold"] in DEMO_ROOMS for i in q1_out),
            "moved_out": sum(bool(on[i]["old"]) and not on[i]["in"] for i in ids),
            "instrument": relabelled and any(on[i]["gold"] in DEMO_ROOMS for i in q1_out), "by_length": rows}


def _ci(t) -> str:
    return "n/a" if t is None or t[0] is None else (
        f"{t[0]:+.4f} [{'-' if t[1] is None else f'{t[1]:+.4f}'}, {'-' if t[2] is None else f'{t[2]:+.4f}'}] n={t[3]}")


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--pg", help="Q13: pm-babi-pgsel far dir")
    p.add_argument("--start", help="Q13: pm-babi-fb keep_start dir")
    p.add_argument("--novel", help="Q13: pm-babi-fb novel dir (reported)")
    p.add_argument("--share100")
    p.add_argument("--share25")
    p.add_argument("--share0")
    p.add_argument("--window_on", help="Q15: memory arm's results dir (holds babilong/)")
    p.add_argument("--window_off", help="Q15: control arm's results dir")
    p.add_argument("--q16", help="Q16: pm-babi-fb's results dir (novel/, rule_*/, *_32k/, rules_select/)")
    p.add_argument("--out", help="write the readings here as json")
    a = p.parse_args(argv)
    res = {}
    if a.pg and a.start:
        r = res["Q13"] = q13(load_items(a.pg), load_items(a.start), load_items(a.novel) if a.novel else None)
        print(f"Q13 PG vs start\n  R d=1 {r['R_d1'][0]:.3f} vs {r['R_d1'][1]:.3f}  guard "
              f"{'ok' if r['guard'] else 'FAIL'}\n  pooled 2+ {_ci(r['pooled_2plus'])}\n  "
              + "  ".join(f"{b} {_ci(t)}" for b, t in r["bands"].items())
              + f"\n  conflict {_ci(r['conflict'])}  clean {_ci(r['clean'])}"
              + (f"\n  vs novel3 {_ci(r['vs_novel'])}; start vs novel3 {_ci(r['start_vs_novel'])}" if a.novel else "")
              + f"\n  -> {r['verdict']}")
    if a.share100 and a.share25 and a.share0:
        r = res["Q14"] = q14(a.share100, a.share25, a.share0)
        print("Q14 bAbI share (share - text-only twin, nats)")
        for key in ("pg19", "fwedu"):
            for k, t in r.get(key, {}).items():
                print(f"  {key:5s} {k:<16s} {_ci(t)}")
        if "recall" in r:
            x = r["recall"]
            print(f"  recall 25 vs 100: R d=1 {x['R_d1'][0]:.3f} vs {x['R_d1'][1]:.3f}, pooled 2+ "
                  f"{_ci(x['pooled_2plus'])} -> {x['verdict']}"
                  + (f"\n  share0 vs 100 pooled 2+ {_ci(x['share0_vs_100'])}" if "share0_vs_100" in x else ""))
        print(f"  -> {r['verdict']}")
    if a.window_on and a.window_off:
        r = res["Q15"] = q15(a.window_on, a.window_off)
        print(f"Q15 out of window (story-only): relabelled {r['relabelled']}, {r['moved_out']} items moved out, "
              f"qa1 demo rooms now out of window {r['demo_rooms_out']} -> instrument "
              f"{'ok' if r['instrument'] else 'NOT FIXED'}")
        for b, x in r["by_length"].items():
            print(f"  qa1+qa2 {b:>4s} n={x['n']:3d}  on {100 * x['on']:5.1f}  off {100 * x['off']:5.1f}  "
                  f"b/c {x['b']}/{x['c']}  p {x['p']:.1e}")
    if a.q16:
        r = res["Q16"] = q16(a.q16)
        print("Q16 novelty rules vs novel3 (R difference, paired by item; 800 + 32k sets)")
        for arm, x in r.get("arms", {}).items():
            if x.get("missing"):
                print(f"  {arm:<7} MISSING (needs rule_{arm}/ and rule_{arm}_32k/)")
                continue
            if "primary" in x:
                print(f"  {arm:<7} 18+ {_ci(x['primary'])}  1-8 {_ci(x['near'])}  past 1 {_ci(x['past1'])}"
                      + (f"  text/tok {_ci(x['text'])}" if x.get("text") else "")
                      + (f"  -> {'PASS' if x['passes'] else 'fail'} (18+ {x['pass_primary']}, near "
                         f"{x['pass_near']}, text {x['pass_text']})" if "passes" in x else ""))
                print("          " + "  ".join(f"{b} {_ci(t)}" for b, t in x["bands"].items()))
                print(f"          18+ conflict {_ci(x['conflict_18'])} clean {_ci(x['clean_18'])}; past 1 "
                      f"conflict {_ci(x['conflict_past1'])} clean {_ci(x['clean_past1'])}")
                if "vs_start" in x:
                    print(f"          vs start: 18+ {_ci(x['vs_start']['primary'])}  past 1 {_ci(x['vs_start']['past1'])}")
            print(f"          E fact rows held: " + "  ".join(
                f"{b} {'-' if v is None else f'{v:.1f}'}" for b, v in x["rows_by_band"].items()))
        print(f"  -> {r['verdict']}")
    if a.out:
        json.dump(res, open(a.out, "w"), indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
