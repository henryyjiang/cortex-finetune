"""
Recall-supervised mix (signal fix #2) — splice cross-chunk key-value recall
probes into an already-prepared PG-19 dataset dir, producing a drop-in
replacement dataset for train.py (same columns/shapes, point DATA_PATH at it).

For a --frac fraction of window-filling rows:
  * a FACT sentence ('... the code word for the amber falcon is "harbor" ...')
    is spliced at a random token position inside an early chunk (uniform over
    --fact_chunks), and
  * a PROBE ('Question: What is the code word for the amber falcon?\\nAnswer:
    "harbor"') overwrites the row's final tokens (end of the LAST chunk).

Fact and probe are always in different sub-windows and more than one chunk
apart from the probe's window start, so under the training cross_chunks split
the answer token is predictable ONLY via the carried M_cross buffer.  Unlike
plain PG-19 (where the measured carry payoff is ~0.004 nats/token spread over
everything), the probe's answer token carries a ~ln(vocab_pool) nats loss
delta concentrated exactly on the memory pathway — the dense training signal
the 20260712 analysis called for.

Labels: attention_mask stays 1 over the whole augmented row (train.py derives
labels from the mask), so book text keeps its normal LM loss and the probe is
supervised like any other text.  Rows that don't fill the window are copied
through unmodified.

Run on a LOGIN node (tokenizer load only — no downloads if data is prepared):

    python tools/prepare_recall_mix.py \
        --data data/pg19_olmo_len4096 --tokenizer ckpts/olmo8-cortex \
        --out data/pg19_olmo_recall25_len4096 --frac 0.25

    # matching val set (for eval_carry_ablation on probe-bearing data):
    python tools/prepare_recall_mix.py \
        --data data/pg19_olmo_val_len4096 --tokenizer ckpts/olmo8-cortex \
        --out data/pg19_olmo_val_recall100_len4096 --frac 1.0
"""
from __future__ import annotations

import argparse
import random

# Small closed pools -> the value is a common, cleanly-tokenized word the model
# can only get from the fact (chance ~1/len(VALUES) even with perfect format
# learning).  Keys are adjective+noun pairs: enough combinations that key
# memorization across samples is useless.
ADJECTIVES = [
    "amber", "crimson", "ivory", "cobalt", "scarlet", "golden", "silver",
    "violet", "emerald", "copper", "marble", "shadow", "winter", "summer",
    "ancient", "silent", "hidden", "broken", "gentle", "hollow", "iron",
    "lonely", "narrow", "distant", "quiet", "rusty", "salted", "velvet",
]
NOUNS = [
    "falcon", "lantern", "harbor", "orchard", "compass", "anchor", "meadow",
    "bridge", "castle", "garden", "hammer", "island", "jacket", "kettle",
    "ladder", "mirror", "needle", "organ", "palace", "ribbon", "saddle",
    "temple", "valley", "wagon", "window", "candle", "basket", "engine",
]
VALUES = [
    "harbor", "willow", "ember", "granite", "sparrow", "cedar", "frost",
    "raven", "clover", "maple", "onyx", "pearl", "quartz", "reed", "slate",
    "thorn", "umber", "vine", "wren", "yarrow", "birch", "coral", "dusk",
    "fern", "gull", "heron", "iris", "juniper", "kelp", "lark", "moss",
    "nettle", "oak", "pine", "quill", "rush", "sage", "tide", "usher",
    "wharf", "yew", "zephyr", "brook", "cliff", "drift", "elm", "flint",
]

FACT_TMPL  = '\nRemember this: the code word for {key} is "{value}".\n'
PROBE_TMPL = '\nQuestion: What is the code word for {key}?\nAnswer: "{value}"'


def splice_facts_probe(ids, placements, probe_ids):
    """Pure token-level splice, row length preserved.

    placements: list of (pos, fact_ids) — each fact is inserted at pos
    (positions refer to the ORIGINAL ids; insertion order is high-to-low so
    earlier placements stay put).  A fact at pos ends up occupying
    [pos + sum(len of facts at lower pos), ...) — i.e. it can drift right by
    the total length of facts placed before it; callers must leave margin.
    The probe overwrites the last len(probe_ids) positions; displaced book
    tokens fall off the end."""
    row_len = len(ids)
    total = sum(len(f) for _, f in placements) + len(probe_ids)
    assert max(p for p, _ in placements) + total < row_len, "no room"
    new = list(ids)
    for pos, fact_ids in sorted(placements, key=lambda t: t[0], reverse=True):
        new = new[:pos] + list(fact_ids) + new[pos:]
    return new[: row_len - len(probe_ids)] + list(probe_ids)


# ---------------------------------------------------------------------------
# --format babi: BABILong-format recall (probe_plan_20261129 Phase 1, limb L1)
# ---------------------------------------------------------------------------
# bAbI qa1 / qa2 stories in the eval's own world -- the vocabulary and the
# replay rule are evals/diag_babilong_dissect.py's, tabulated from
# babilong-1k-samples -- spliced as sentences into PG-19 training rows, with
# eval_babilong's own prompt (instruction + demos + "Question: ... Answer:")
# and the answer as the row's last tokens.  So both arms of L1 learn exactly
# the format they are scored on, and a pass is "task-trained memory" (the
# RMT/BABILong protocol).  Stories are GENERATED, not taken from bAbI train:
# no download, and a generated story cannot be a test story.  qa3 is never
# generated: it is the held-out transfer task.

def _babi_vocab():
    import os
    import sys
    ev = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
                      "evals")
    if ev not in sys.path:
        sys.path.insert(0, ev)
    import diag_babilong_dissect as D
    from eval_babilong import build_suffix
    return D, build_suffix


def babi_story(rng: random.Random, task: str, n_facts: int, stale: bool = False):
    """-> (sentences, question, answer, support index).  Re-parsed with the
    dissect's regex and replayed with its rule before it is returned: a story
    the eval would read differently is a bug here, not a training row.
    stale (qa1 only): the asked person also moved EARLIER to another room, so
    the story holds an out-of-date answer the read must rank below the newest."""
    D, _ = _babi_vocab()
    for _ in range(100):
        people = rng.sample(list(D.NAMES), rng.randint(2, len(D.NAMES)))
        at, held_by, dropped_at, sents = {}, {}, {}, []
        for _ in range(n_facts):
            p = rng.choice(people)
            takeable = [o for o in D.OBJECTS if o not in held_by
                        and dropped_at.get(o, at.get(p)) == at.get(p)]
            mine = [o for o, h in held_by.items() if h == p]
            r = rng.random()
            if task == "qa2" and p in at and takeable and r < 0.35:
                o = rng.choice(takeable)
                held_by[o] = p
                dropped_at.pop(o, None)
                there = " there" if rng.random() < 0.5 else ""
                sents.append(f"{p} {rng.choice(D.TAKE_VERBS)} the {o}{there}.")
            elif task == "qa2" and mine and r < 0.5:
                o = rng.choice(mine)
                del held_by[o]
                dropped_at[o] = at[p]
                sents.append(f"{p} {rng.choice(D.DROP_VERBS)} the {o}.")
            else:
                at[p] = rng.choice(D.LOCATIONS)
                sents.append(f"{p} {rng.choice(D.MOVE_VERBS)} the {at[p]}.")
        facts = D.parse_facts(" ".join(sents))
        if len(facts) != len(sents):
            raise AssertionError(f"dissect parsed {len(facts)} of {len(sents)}: {sents}")
        if task == "qa1":
            ents = sorted({f.person for f in facts if f.kind == "move"})
            question_of = lambda e: f"Where is {e}?"  # noqa: E731
        else:
            ents = sorted({f.target for f in facts if f.kind != "move"})
            question_of = lambda e: f"Where is the {e}?"  # noqa: E731
        ok = []
        for e in ents:
            ans, sup = D.world_answer(task, facts, e)
            if ans is None or (stale and task == "qa1" and not any(
                    f.kind == "move" and f.person == e and f.target != ans
                    for f in facts[:max(sup)])):
                continue
            ok.append((e, ans, sup))
        if not ok:
            continue
        e, ans, sup = rng.choice(ok)
        q = question_of(e)
        assert D.parse_question(task, q) == e
        return sents, q, ans, max(sup)
    raise RuntimeError(f"no answerable {task} story in 100 draws at {n_facts} facts")


FAR_D = 5      # --babi_far rows: every fact >= this many chunks before the question


def babi_row(ids, rng: random.Random, tok, n_chunks: int, margin: int,
             min_facts: int, max_facts: int, far: bool = False, stale: bool = False,
             tasks: tuple = ("qa1", "qa2")):
    """One augmented row (length preserved) -> (new_ids, meta).  Facts go at
    random token positions over EVERY chunk, story order = position order,
    clear of chunk edges by `margin`; the eval prompt + answer overwrite the
    row's tail, so the question sits at the end of the last chunk exactly as
    split_context puts it.  meta['distance'] is the support fact's chunk
    distance from the last chunk (0 = the answer is in the window).
    far: the whole story sits in chunks 0..n_chunks-1-FAR_D (drift included),
    so the support fact is >= FAR_D chunks back.  stale: babi_story's.
    tasks: drawn uniformly per row; qa4/qa6/qa9/qa10 come from babi_tasks.py
    (the task-mix pack), the default draws exactly as the old packs did."""
    _, build_suffix = _babi_vocab()
    row_len = len(ids)
    chunk_len = (row_len - 1) // n_chunks
    task = rng.choice(tasks)
    n = rng.randint(min_facts, max_facts)
    if task in ("qa1", "qa2"):
        sents, q, ans, sup = babi_story(rng, task, n, stale=stale)
    else:
        import babi_tasks
        sents, q, ans, sup = babi_tasks.story(rng, task, n)
    probe = tok(build_suffix(task, q) + " " + ans,
                add_special_tokens=False).input_ids
    facts = [tok(" " + s, add_special_tokens=False).input_ids for s in sents]
    total = sum(len(f) for f in facts)
    end = row_len - len(probe) - total - margin        # every fact clears the probe
    if far:   # facts push later text right by at most `total`: keep it all far
        end = min(end, (n_chunks - FAR_D) * chunk_len - total - margin)
    slots = [p for c in range(n_chunks)
             for p in range(c * chunk_len + margin, (c + 1) * chunk_len - margin)
             if p < end]
    if len(slots) < len(facts):
        raise ValueError("row too short for this story + prompt")
    pos = sorted(rng.sample(slots, len(facts)))
    new = splice_facts_probe(ids, list(zip(pos, facts)), probe)
    shift = sum(len(f) for f in facts[:sup])
    sup_chunk = min((pos[sup] + shift) // chunk_len, n_chunks - 1)
    return new, {"task": task, "answer": ans, "n_facts": len(facts),
                 "distance": n_chunks - 1 - sup_chunk, "far": far,
                 "stale": stale and task == "qa1", "probe_len": len(probe),
                 "answer_len": len(tok(" " + ans, add_special_tokens=False).input_ids)}


def join_rows(rows: list) -> list:
    """Consecutive pack rows as one stream.  Each holds L + 1 tokens (the last is
    only a label), so all but the final row give their first L."""
    return [t for r in rows[:-1] for t in r[:-1]] + list(rows[-1])


def cut_rows(ids: list, span: int) -> list:
    """join_rows undone: `span` rows of L + 1, each ending on the next one's
    first token."""
    L = (len(ids) - 1) // span
    return [ids[j * L:(j + 1) * L + 1] for j in range(span)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data",      required=True,
                    help="prepared dataset dir (prepare_pg19_dataset.py output)")
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--out",       required=True)
    ap.add_argument("--frac",      type=float, default=0.25,
                    help="fraction of window-filling rows to augment")
    ap.add_argument("--n_facts",   type=int, default=1,
                    help="facts per augmented row (probe asks about one of them)")
    ap.add_argument("--n_chunks",  type=int, default=4,
                    help="training cross_chunks (chunk geometry of the splice)")
    ap.add_argument("--fact_chunks", default="0,1,2",
                    help="0-based chunk indices eligible to hold a fact "
                         "(never the last chunk — that holds the probe)")
    ap.add_argument("--margin",    type=int, default=64,
                    help="min tokens between a fact and its chunk boundaries "
                         "(also absorbs the rightward drift from other facts "
                         "inserted at lower positions — ~20 tokens per fact)")
    ap.add_argument("--seed",      type=int, default=74)
    ap.add_argument("--num_proc",  type=int, default=1)
    ap.add_argument("--max_rows",  type=int, default=0,
                    help="keep only the first N rows of --data (0 = all).  A "
                         "2,000-update limb at batch 4 reads 8,000 rows, and "
                         "mapping the whole 940k-row mix pack for that costs "
                         "an hour of login node for nothing")
    ap.add_argument("--format",    choices=("recall", "babi"), default="recall",
                    help="recall = code-word facts (the default, unchanged); "
                         "babi = generated bAbI qa1/qa2 stories in the "
                         "BABILong eval's prompt (facts over EVERY chunk; "
                         "--n_facts/--fact_chunks unused)")
    ap.add_argument("--babi_facts", default="4,12",
                    help="min,max story sentences per babi row")
    ap.add_argument("--babi_far", type=float, default=0.0,
                    help="share of babi rows whose whole story sits >= FAR_D "
                         "chunks before the question (0 = the old uniform pack)")
    ap.add_argument("--babi_stale", type=float, default=0.0,
                    help="share of babi qa1 rows whose asked person also moved "
                         "earlier to another room (an out-of-date answer)")
    ap.add_argument("--babi_tasks", default="qa1,qa2",
                    help="tasks drawn per babi row: qa1 qa2 and babi_tasks.MIX_TASKS "
                         "(qa4 qa6 qa9 qa10); the held-out qa3 qa5 qa7 qa8 are refused")
    ap.add_argument("--babi_span", type=int, default=1,
                    help="rows per story: facts anywhere in SPAN consecutive rows, "
                         "the question at the end of the last, so it can reach "
                         "SPAN x --n_chunks chunks back.  Train with "
                         "--cortex.warm_story_rows SPAN")
    ap.add_argument("--start_row", type=int, default=0,
                    help="skip this many rows of --data first (a pack on text "
                         "an earlier pack did not use)")
    args = ap.parse_args()

    from datasets import load_from_disk
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(args.tokenizer)
    ds = load_from_disk(args.data)
    if args.start_row or (args.max_rows and args.max_rows < len(ds)):
        stop = args.start_row + args.max_rows if args.max_rows else len(ds)
        if stop > len(ds):
            raise SystemExit(f"--start_row {args.start_row} + --max_rows "
                             f"{args.max_rows} > {len(ds)} rows")
        ds = ds.select(range(args.start_row, stop))
    row_len = len(ds[0]["input_ids"])          # max_length + 1
    chunk_len = (row_len - 1) // args.n_chunks # matches train.py's torch.chunk
    fact_chunks = [int(c) for c in args.fact_chunks.split(",")]
    assert all(0 <= c < args.n_chunks - 1 for c in fact_chunks), \
        "fact chunks must precede the last (probe) chunk"
    print(f"{args.data}: {len(ds)} rows x {row_len}; chunk_len={chunk_len}, "
          f"frac={args.frac}, n_facts={args.n_facts}, fact_chunks={fact_chunks}")

    has_mask = "attention_mask" in ds.column_names
    stats = {"augmented": 0, "plain": 0, "not_full": 0}

    def augment(row, idx):
        rng = random.Random(args.seed * 1_000_003 + idx)  # per-row, order-stable
        ids = row["input_ids"]
        # A wrapped pack (FineWeb-Edu's half of pg19_fw50) may carry no mask
        # column at all; every one of its rows is full by construction.
        mask = row.get("attention_mask") or [1] * len(ids)
        if mask[-1] != 1:                       # padded row: splice would mix
            stats["not_full"] += 1              # probe with eos-pad garbage
            return row
        if rng.random() >= args.frac:
            stats["plain"] += 1
            return row
        # distinct keys within the row; value sampled per fact
        keys = rng.sample([(a, n) for a in ADJECTIVES for n in NOUNS],
                          args.n_facts)
        facts = []
        for adj, noun in keys:
            key = f"the {adj} {noun}"
            value = rng.choice(VALUES)
            facts.append((key, value))
        # probe asks about one random fact
        q_key, q_value = facts[rng.randrange(len(facts))]
        probe_ids = tok(PROBE_TMPL.format(key=q_key, value=q_value),
                        add_special_tokens=False)["input_ids"]
        placements = []
        for key, value in facts:
            fact_ids = tok(FACT_TMPL.format(key=key, value=value),
                           add_special_tokens=False)["input_ids"]
            ci = rng.choice(fact_chunks)
            lo = ci * chunk_len + args.margin
            hi = (ci + 1) * chunk_len - args.margin - len(fact_ids)
            assert hi > lo, "chunk too small for fact + margins"
            placements.append((rng.randrange(lo, hi), fact_ids))
        new_ids = splice_facts_probe(ids, placements, probe_ids)
        stats["augmented"] += 1
        if has_mask:
            return {"input_ids": new_ids, "attention_mask": [1] * row_len}
        return {"input_ids": new_ids}

    lo_f, hi_f = (int(v) for v in args.babi_facts.split(","))
    babi_tasks = tuple(args.babi_tasks.split(","))
    import babi_tasks as BT
    bad = [t for t in babi_tasks if t not in ("qa1", "qa2") + BT.MIX_TASKS]
    if bad:
        raise SystemExit(f"--babi_tasks {bad}: not generated (held out: {BT.HELD_OUT})")

    def augment_babi(row, idx):
        rng = random.Random(args.seed * 1_000_003 + idx)  # per-row, order-stable
        ids = row["input_ids"]
        mask = row.get("attention_mask") or [1] * len(ids)
        if mask[-1] != 1:
            stats["not_full"] += 1
            return row
        if rng.random() >= args.frac:
            stats["plain"] += 1
            return row
        # draw only when on, so a pack built without them is the old pack
        far = args.babi_far > 0 and rng.random() < args.babi_far
        stale = args.babi_stale > 0 and rng.random() < args.babi_stale
        new_ids, meta = babi_row(ids, rng, tok, args.n_chunks, args.margin,
                                 lo_f, hi_f, far=far, stale=stale, tasks=babi_tasks)
        stats["augmented"] += 1
        d = f"{meta['task']}_d{min(meta['distance'], 7)}"
        stats[d] = stats.get(d, 0) + 1
        for k in ("far", "stale"):
            stats[k] = stats.get(k, 0) + int(meta[k])
        if has_mask:
            return {"input_ids": new_ids, "attention_mask": [1] * row_len}
        return {"input_ids": new_ids}

    def augment_span(batch, idxs):
        rows = batch["input_ids"]
        masks = batch.get("attention_mask") or [[1]] * len(rows)
        rng = random.Random(args.seed * 1_000_003 + idxs[0])
        out = {**{k: list(v) for k, v in batch.items()}, "answer_len": [0] * len(rows)}
        if len(rows) < args.babi_span or any(m[-1] != 1 for m in masks):
            stats["not_full"] += 1
            return out
        if rng.random() >= args.frac:
            stats["plain"] += 1
            return out
        stale = args.babi_stale > 0 and rng.random() < args.babi_stale
        new, meta = babi_row(join_rows(rows), rng, tok, args.n_chunks * args.babi_span,
                             args.margin, lo_f, hi_f, stale=stale, tasks=babi_tasks)
        out["input_ids"] = cut_rows(new, args.babi_span)
        out["answer_len"][-1] = meta["answer_len"]
        stats["augmented"] += 1
        lap = f"{meta['task']}_rows_back_{meta['distance'] // args.n_chunks}"
        stats[lap] = stats.get(lap, 0) + 1
        return out

    if args.babi_span > 1:
        if args.format != "babi" or args.babi_far or args.num_proc > 1:
            raise SystemExit("--babi_span is for --format babi, num_proc 1, without "
                             "--babi_far (its facts already lie anywhere in the span)")
        ds = ds.select(range(len(ds) // args.babi_span * args.babi_span))

    # num_proc=1 by default: the stats dict and rng-by-idx stay exact; the map
    # is tokenizer-bound but cheap (facts/probes are ~20 tokens each).
    # None, not 1: datasets 4.x runs num_proc=1 in a worker process, so the
    # stats dict came back all zeros (babi + babifar packs, 2026-12-17)
    if args.babi_span > 1:
        out = ds.map(augment_span, with_indices=True, batched=True, batch_size=args.babi_span)
    else:
        out = ds.map(augment_babi if args.format == "babi" else augment,
                     with_indices=True, num_proc=args.num_proc if args.num_proc > 1 else None)
    out.save_to_disk(args.out)
    print(f"saved {len(out)} rows -> {args.out}")
    print(f"stats: {stats}")

    # show one augmented row (ASCII-safe for the cp1252 Windows console)
    for i in range(min(len(out), 2000)):
        text = tok.decode(out[i]["input_ids"][-64:])
        if "code word" in text or "Question: Where is" in text:
            print("sample probe tail:",
                  text[-200:].encode("ascii", "replace").decode())
            break
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
