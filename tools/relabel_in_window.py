"""Relabel BABILong records with the story-only in-window flag (2026-12-28,
retrain blocker 4).  CPU only: tokenizer + dataset, no model.

eval_babilong.py looked for the gold word in the WHOLE final window, demos and
question included, so for qa1 a room a demo names was always "in window" and
the out-of-window stratum held only the two rooms no demo names.  Records keep
no window text, so this rebuilds each item's final window (split_context, the
benchmark's own code) and rewrites, per record:

  gold_in_window_incl_suffix   the old flag (moved, unchanged)
  gold_in_final_window         the gold word in the window's STORY part only
  in_window_rule               "story" (what eval_babilong now writes itself)

Geometry is not stored, so it is SEARCHED: a file is rewritten only under the
one (seq_len, num_chunks) of --geometries that reproduces every record's
n_prime_chunks AND old flag; otherwise it is left untouched and reported.  A
file already relabelled is skipped, so the tool can be run again.

  python tools/relabel_in_window.py --tokenizer ckpts/olmo-retrofit-cortex \\
      --dataset_path data/babilong-1k eval_results/pm  eval_results/...
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "evals"))
from eval_babilong import (IN_WINDOW_RULE, build_suffix, contains_answer,  # noqa: E402
                           load_bucket, split_context, story_in_window)

GEOMETRIES = "512:8,512:0,2048:0,1024:0,512:4,1024:8,2048:8"


def windows(tok, ex, task, seq_len, num_chunks, max_new):
    """-> (n_prime, old whole-window flag, story-only flag) for one item."""
    ctx = ex.get("input", ex.get("context", ex.get("text", "")))
    q, ans = ex.get("question", ""), str(ex.get("target", ex.get("answer", "")))
    sfx = build_suffix(task, q)
    prime, final = split_context(tok, ctx, sfx, seq_len, max_new, num_chunks=num_chunks)
    n_sfx = len(tok(sfx, add_special_tokens=False).input_ids)
    return (len(prime), contains_answer(tok.decode(final[0], skip_special_tokens=True), ans),
            contains_answer(story_in_window(tok, final, n_sfx), ans))


def relabel(recs: list, rows, tok, geometries, max_new) -> tuple:
    """recs [dict] -> (new recs or None, the geometry that reproduced them or why not).
    rows(task, cfg) -> list of dataset rows."""
    for seq_len, num_chunks in geometries:
        out, ok = [], True
        for r in recs:
            task, cfg, i = r["id"].split("/")
            n_prime, old, new = windows(tok, rows(task, cfg)[int(i)], task, seq_len, num_chunks, max_new)
            if n_prime != r["n_prime_chunks"] or old != bool(r["gold_in_final_window"]):
                ok = False
                break
            out.append({**r, "gold_in_window_incl_suffix": old, "gold_in_final_window": new,
                        "in_window_rule": IN_WINDOW_RULE})
        if ok:
            return out, (seq_len, num_chunks)
    return None, "no geometry reproduces n_prime_chunks and the old flag on every record"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("roots", nargs="+", help="records.jsonl files or dirs searched for */babilong*/records.jsonl")
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--dataset_path", default="data/babilong-1k")
    p.add_argument("--dataset_repo", default="RMT-team/babilong-1k-samples")
    p.add_argument("--geometries", default=GEOMETRIES, help="seq_len:num_chunks, tried in order")
    p.add_argument("--max_new_tokens", type=int, default=12)
    p.add_argument("--dry_run", action="store_true")
    a = p.parse_args(argv)
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    geos = [tuple(int(v) for v in g.split(":")) for g in a.geometries.split(",")]
    cache = {}

    def rows(task, cfg):
        if (task, cfg) not in cache:
            cache[task, cfg] = list(load_bucket(task, cfg, a.dataset_path, a.dataset_repo))
        return cache[task, cfg]

    files = []
    for root in map(Path, a.roots):
        files += [root] if root.is_file() else sorted(f for f in root.rglob("records.jsonl")
                                                      if "babilong" in f.parent.name)
    bad = 0
    for f in files:
        recs = [json.loads(line) for line in f.read_text(encoding="utf-8").splitlines() if line.strip()]
        if not recs or all(r.get("in_window_rule") == IN_WINDOW_RULE for r in recs):
            print(f"skip   {f} ({'empty' if not recs else 'already story-only'})")
            continue
        if any(r.get("in_window_rule") == IN_WINDOW_RULE for r in recs):
            print(f"FAIL   {f}: mixes relabelled and old records")
            bad += 1
            continue
        out, why = relabel(recs, rows, tok, geos, a.max_new_tokens)
        if out is None:
            print(f"FAIL   {f}: {why}")
            bad += 1
            continue
        moved = sum(r["gold_in_window_incl_suffix"] and not r["gold_in_final_window"] for r in out)
        print(f"{'would' if a.dry_run else 'wrote'}  {f}: geometry {why[0]}x{why[1]}, "
              f"{len(out)} records, in window {sum(r['gold_in_window_incl_suffix'] for r in out)} -> "
              f"{sum(r['gold_in_final_window'] for r in out)} ({moved} were only in the suffix)")
        if not a.dry_run:
            tmp = f.with_suffix(".jsonl.tmp")
            tmp.write_text("".join(json.dumps(r) + "\n" for r in out), encoding="utf-8")
            os.replace(tmp, f)
    print(f"{len(files)} files, {bad} not relabelled")
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
