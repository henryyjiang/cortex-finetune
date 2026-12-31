#!/usr/bin/env python
"""Cortex-2 vs Control+Task-2: the final retrain's benchmark read (plan_20261230
Part 1, Tier 1), every number PAIRED on the same rows / items / examples.

  python tools/read_final_battery.py \\
      --cortex  eval_results/pm/limbs/pm-babi-r2 \\
      --control eval_results/pm/limbs/pm-babi_ctrl-4k

Reads what pm_limb_readout writes into each RES dir:
  val_nll_pg19.json            per-row NLL (EOS-padded rows already skipped)
  mc/records.json              per-item MC outcomes, 5 tasks
  gsm8k/records.json           per-item GSM8K (GSM8K_ONLY=1)
  babilong/records.jsonl       qa1-3 1k-32k, gen / rank / PMI scoring, story-only window flag
  longmemeval/records.jsonl
A missing file is reported and skipped, so this runs as the jobs land.

Trade-off tables, not verdicts (feedback_no_hard_bars): each row gives both
arms, the paired difference (cortex - control) and its 95% interval; McNemar p
for 0/1 outcomes.  NLL: positive = cortex WORSE.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from analyze_longcontext_pairs import (ascii_safe, mcnemar_exact,  # noqa: E402
                                       paired_bootstrap_ci, scored_correct)


def _load(p: Path):
    if not p.exists():
        print(f"  (missing: {p})")
        return None
    if p.suffix == ".jsonl":
        return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]
    return json.load(open(p, encoding="utf-8"))


def paired_row(name, a, b, iters, fmt="{:+.4f}"):
    """a, b: matched lists of floats (or 0/1).  One printed row."""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    lo, hi = paired_bootstrap_ci(d, iters=iters)
    ma, mb, md = sum(a) / n, sum(b) / n, sum(d) / n
    extra = ""
    if all(v in (0, 1, True, False) for v in a + b):
        bb = sum(1 for x, y in zip(a, b) if x and not y)
        cc = sum(1 for x, y in zip(a, b) if y and not x)
        extra = f"  McNemar {bb}/{cc} p={mcnemar_exact(bb, cc):.3g}"
    print(f"  {name:<28} n={n:<6} cortex {ma:.4f}  control {mb:.4f}  "
          f"diff {fmt.format(md)} [{fmt.format(lo)}, {fmt.format(hi)}]{extra}")
    return md, lo, hi


def val_nll(c: Path, k: Path, iters):
    print("\n== val NLL, PG-19 (nats/token; + = cortex worse) ==")
    a, b = _load(c / "val_nll_pg19.json"), _load(k / "val_nll_pg19.json")
    if not (a and b):
        return
    for r in (a, b):
        print(f"  {r.get('label')}: padded rows skipped {r['config'].get('padded_rows_skipped', 'NOT RECORDED')}")
    A = {r["row"]: r for r in a["per_sample"]}
    B = {r["row"]: r for r in b["per_sample"]}
    rows = sorted(set(A) & set(B))
    rest = lambda r: sum(r["per_chunk"][1:]) / max(1, len(r["per_chunk"]) - 1)
    paired_row("all chunks", [A[i]["nll"] for i in rows], [B[i]["nll"] for i in rows], iters)
    paired_row("chunk 1 (the tax)", [A[i]["per_chunk"][0] for i in rows],
               [B[i]["per_chunk"][0] for i in rows], iters)
    paired_row("chunks 2+ (memory)", [rest(A[i]) for i in rows], [rest(B[i]) for i in rows], iters)


def mc(c: Path, k: Path, iters):
    print("\n== multiple choice (accuracy) ==")
    a, b = _load(c / "mc" / "records.json"), _load(k / "mc" / "records.json")
    if not (a and b):
        return
    for task in sorted(set(a) & set(b)):
        A = {r["idx"]: bool(r["correct"]) for r in a[task]}
        B = {r["idx"]: bool(r["correct"]) for r in b[task]}
        ids = sorted(set(A) & set(B))
        paired_row(task, [A[i] for i in ids], [B[i] for i in ids], iters)


def gsm8k(c: Path, k: Path, iters):
    print("\n== GSM8K 8-shot (accuracy) ==")
    a, b = _load(c / "gsm8k" / "records.json"), _load(k / "gsm8k" / "records.json")
    if not (a and b):
        return
    A = {r["idx"]: bool(r["correct"]) for r in a if "correct" in r}
    B = {r["idx"]: bool(r["correct"]) for r in b if "correct" in r}
    ids = sorted(set(A) & set(B))
    paired_row("gsm8k", [A[i] for i in ids], [B[i] for i in ids], iters)


def longcontext(c: Path, k: Path, iters, sub: str, modes):
    print(f"\n== {sub} (accuracy by scoring rule; window = story-only flag) ==")
    a, b = _load(c / sub / "records.jsonl"), _load(k / sub / "records.jsonl")
    if not (a and b):
        return
    A, B = {r["id"]: r for r in a}, {r["id"]: r for r in b}
    shared = sorted(set(A) & set(B))
    rules = {r.get("in_window_rule") for r in a + b} - {None}
    if sub == "babilong" and rules != {"story"}:
        print(f"  WARNING: in_window_rule {sorted(rules) or 'unrecorded'}, expected story")
    cells = defaultdict(list)
    for i in shared:
        r = A[i]
        cells[(r.get("task", "?"), ascii_safe(str(r.get("bucket", "?"))))].append(i)
        if r.get("gold_in_final_window") is False:
            cells[(r.get("task", "?"), "OUT of window")].append(i)
    for mode in modes:
        print(f"  -- {mode}")
        for cell in sorted(cells):
            ids = cells[cell]
            pa = [scored_correct(A[i], mode) for i in ids]
            pb = [scored_correct(B[i], mode) for i in ids]
            keep = [j for j in range(len(ids)) if pa[j] is not None and pb[j] is not None]
            if keep:
                paired_row(" ".join(cell), [pa[j] for j in keep], [pb[j] for j in keep], iters)


def main() -> int:
    ap = argparse.ArgumentParser("final retrain: paired benchmark read")
    ap.add_argument("--cortex", required=True, help="Cortex-2's RES dir")
    ap.add_argument("--control", required=True, help="Control+Task-2's RES dir")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    c, k = Path(args.cortex), Path(args.control)
    print(f"cortex  {c}\ncontrol {k}")
    val_nll(c, k, args.bootstrap)
    mc(c, k, args.bootstrap)
    gsm8k(c, k, args.bootstrap)
    longcontext(c, k, args.bootstrap, "babilong", ("gen", "rank", "pmi"))
    longcontext(c, k, args.bootstrap, "longmemeval", ("gen",))
    return 0


if __name__ == "__main__":
    sys.exit(main())
