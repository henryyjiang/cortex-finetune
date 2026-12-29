"""Decode a built bAbI pack and replay its rows (2026-12-17, before the step-5
and task-mix limbs).

prepare_recall_mix's stats line printed all zeros for the babi and babifar
packs (datasets ran the map in a worker process), so the far / stale shares the
limbs train on were never seen.  This reads them back from the pack itself:
per sampled row, the task (from the eval prompt at the tail), the story facts
chunk by chunk, the replayed answer (must equal the row's), the support fact's
chunk distance, far (every fact >= FAR_D chunks back) and stale (qa1: the
asked person moved elsewhere earlier; natural rows can have one too, so this
is >= the forced share).

  python tools/check_babi_pack.py --data data/pg19fw50_babifar_train_len4096 \\
      --tokenizer ckpts/olmo-retrofit-cortex --expect_far 0.5 --expect_stale 0.75
Exit 1 when a pre-set expectation misses: replay disagrees on > 2% of the rows that end in a question,
far off by > 0.05, stale (qa1) under the forced share - 0.05, or the tasks
seen are not --tasks, or (--expect_frac) the share of rows asking is off by > 0.05.
"""
from __future__ import annotations

import argparse
import collections
import os
import re
import sys

_HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (_HERE, os.path.join(os.path.dirname(_HERE), "evals")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
import babi_tasks as BT  # noqa: E402
import diag_babilong_dissect as D  # noqa: E402
from eval_babilong import build_suffix  # noqa: E402
from prepare_recall_mix import FAR_D, join_rows  # noqa: E402

ALL_TASKS = ("qa1", "qa2") + BT.MIX_TASKS + BT.HELD_OUT
_QA = re.compile(r"\nQuestion: ([^\n]*)\nAnswer: ([^\n]*)\Z")


def row_meta(ids, tok, n_chunks: int = 8) -> dict:
    """-> {task, answer, distance, far, stale, ok}; task None if no eval prompt ends the row."""
    ids = list(ids)
    tail = tok.decode(ids[-400:])
    m = _QA.search(tail)
    if not m:
        return {"task": None, "ok": False}
    q, ans = m.group(1), m.group(2)
    tasks = [t for t in ALL_TASKS if tail.endswith(build_suffix(t, q) + " " + ans)]
    if len(tasks) != 1:
        return {"task": None, "ok": False}
    task = tasks[0]
    out = {"task": task, "answer": ans, "ok": False, "distance": None, "far": None, "stale": None}
    if task in BT.HELD_OUT:
        return out                                  # a held-out task in a training pack
    probe = len(tok(build_suffix(task, q) + " " + ans, add_special_tokens=False).input_ids)
    story, L = ids[:len(ids) - probe], (len(ids) - 1) // n_chunks
    # parse the joined text, not chunk by chunk: a fact can straddle a chunk
    # edge (the splice drifts later facts right past the margin); its chunk is
    # the one it starts in, as babi_row counts distance
    texts = [tok.decode(story[c * L:(c + 1) * L]) for c in range(n_chunks)]
    starts = [sum(len(t) for t in texts[:c]) for c in range(n_chunks)]
    text = "".join(texts)
    facts = D.parse_facts(text) if task in ("qa1", "qa2") else BT.parse(task, text)
    chunk = [max(c for c in range(n_chunks) if starts[c] <= f.start) for f in facts]
    try:
        if task in ("qa1", "qa2"):
            e = D.parse_question(task, q)
            got, sup = D.world_answer(task, facts, e)
        else:
            e = BT.parse_question(task, q)
            got, sup = BT.answer(task, facts, e)
    except D.Ambiguous:
        return out
    if got != ans or not sup:
        return out
    s = max(sup)
    out.update(ok=True, distance=n_chunks - 1 - chunk[s],
               far=max(chunk) <= n_chunks - 1 - FAR_D,
               stale=task == "qa1" and any(f.kind == "move" and f.person == e and f.target != ans
                                           for f in facts[:s]))
    return out


def summarize(metas: list) -> dict:
    n = len(metas)
    ok = [m for m in metas if m["ok"]]
    # replay is judged on stories that end in a question: a padded row leaves its
    # story plain (1 - 0.981^4 = 7.4% at span 4); the task shares bound that share
    asked = [m for m in metas if m["task"] is not None]
    q1 = [m for m in ok if m["task"] == "qa1"]
    tasks = collections.Counter(m["task"] for m in metas)
    return {"n": n, "ok": len(ok) / max(len(asked), 1), "asked": len(asked) / max(n, 1),
            "tasks": {t: c / max(n, 1) for t, c in sorted(tasks.items(), key=lambda kv: str(kv[0]))},
            "far": sum(m["far"] for m in ok) / max(len(ok), 1),
            "stale_qa1": sum(m["stale"] for m in q1) / max(len(q1), 1) if q1 else None,
            "distance": dict(sorted(collections.Counter(m["distance"] for m in ok).items()))}


def verdict(s: dict, expect_far=None, expect_stale=None, tasks=None, tol: float = 0.05,
            expect_frac=None) -> list:
    fails = []
    if expect_frac is not None and abs(s["asked"] - expect_frac) > tol:
        fails.append(f"{s['asked']:.3f} of rows end in a question, expected --frac {expect_frac} +- {tol}")
    if expect_frac == 0:
        return fails                                    # a text-only twin: nothing to replay
    if s["ok"] < 0.98:
        fails.append(f"replay matches the row's answer on {s['ok']:.3f} of rows (< 0.98)")
    if expect_far is not None and abs(s["far"] - expect_far) > tol:
        fails.append(f"far share {s['far']:.3f}, expected {expect_far} +- {tol}")
    if expect_stale is not None and (s["stale_qa1"] is None or s["stale_qa1"] < expect_stale - tol):
        fails.append(f"stale share of qa1 {s['stale_qa1']}, expected >= {expect_stale} - {tol}")
    if tasks is not None:
        seen = {t for t in s["tasks"] if t is not None}
        if seen != set(tasks):
            fails.append(f"tasks {sorted(seen)}, expected {sorted(tasks)}")
        for t in tasks:                                 # among the rows that ask (frac < 1 leaves text rows)
            got = s["tasks"].get(t, 0.0) / max(s["asked"], 1e-9)
            if abs(got - 1 / len(tasks)) > tol:
                fails.append(f"{t} share of asked rows {got:.3f}, expected {1 / len(tasks):.3f} +- {tol}")
    return fails


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data", required=True)
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--rows", type=int, default=2000, help="rows read, evenly spaced over the pack")
    ap.add_argument("--n_chunks", type=int, default=8)
    ap.add_argument("--span", type=int, default=1, help="rows per story (--babi_span)")
    ap.add_argument("--expect_far", type=float)
    ap.add_argument("--expect_stale", type=float, help="the forced stale share of qa1 rows")
    ap.add_argument("--tasks", help="comma list: exactly these tasks, near-uniform")
    ap.add_argument("--expect_frac", type=float, help="the pack's --frac: share of rows that end in a question")
    a = ap.parse_args()
    from datasets import load_from_disk
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.tokenizer)
    ds = load_from_disk(a.data)
    n = len(ds) // a.span                                   # stories
    take = min(a.rows, n)
    idx = [i * n // take for i in range(take)]
    s = summarize([row_meta(join_rows([ds[i * a.span + j]["input_ids"] for j in range(a.span)]),
                            tok, a.n_chunks * a.span) for i in idx])
    print(f"{a.data}: {s['n']} stories of {a.span} row(s) read, replay ok {s['ok']:.3f}")
    print("  tasks   " + "  ".join(f"{t} {v:.3f}" for t, v in s["tasks"].items()))
    print(f"  asked   {s['asked']:.3f}   (rows that end in a question)")
    print(f"  far     {s['far']:.3f}   (every fact >= {FAR_D} chunks back)")
    print(f"  stale   {s['stale_qa1']}   (qa1 rows with an earlier move elsewhere)")
    print("  support distance " + "  ".join(f"d{d} {c}" for d, c in s["distance"].items()))
    fails = verdict(s, a.expect_far, a.expect_stale, a.tasks.split(",") if a.tasks else None,
                    expect_frac=a.expect_frac)
    for f in fails:
        print("  FAIL " + f)
    print("  PACK CHECK " + ("FAILED" if fails else "PASSED"))
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
