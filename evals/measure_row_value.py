"""
What was each stored E row WORTH?  (2026-12-19, the hindsight half of the
learned eviction; cortex_memory/keep_policy.py is the policy it trains.)

The model is frozen.  Per story:
  1. generated bAbI facts are spliced anywhere into --chunks chunks of book text
     and the question ends one more chunk, so the fact it needs is anywhere from
     0 to --chunks chunks back;
  2. the model reads the chunks with its own buffer, and every E row it ever
     wrote is kept on the side (--chunks x W rows);
  3. the question chunk is scored many times, each time with a different random
     64 of those rows as its memory.  Each round deals ALL rows into hands of 64,
     so every row is in exactly one hand per round;
  4. a row's value = mean loss of the hands WITHOUT it - the hand with it, in
     nats, summed over the answer tokens (ans) and over the chunk's book text
     (text).  No age, slot, novelty or fact label enters it.

Rounds are kept in two halves, so a selection made on one can be scored on the
other.  Four fixed memories are also scored directly, the ceiling check to read
BEFORE fitting anything:
  own     the rows this checkpoint's buffer really held
  newest  the last 64 rows written (pure FIFO)
  novel3  the v2_keep_novel=3 rule
  fact    all rows of the needed fact's chunk + the newest others: the most an
          eviction could hope to hold (it uses the label, so reference only)
fact - own at 5+ chunks back is what better eviction can win here.  The 64 rows of
highest measured value are NOT a ceiling: on 96 stories they beat random by 0.72
nats while holding the needed chunk's rows at chance (3.2 of 16, 2.7 expected),
because rows chosen knowing the answer are mostly rows that happen to push it.

--around_own (option 2b, 2026-12-22): the hands are the memory this buffer
really held (run it with --set v2_keep_policy=true: `own` IS the policy's
memory) with `--swap` rows swapped at a time, every row it did not hold swapped
in once a round against held rows swapped out equally often.  A row's value is
then its worth to THAT memory: a duplicate of a held row is worth ~0 and a
row that conflicts with one is worth less than 0, which random hands average
away.  Its own hand counts once in each half.

Shards land in --out_dir/shard_*.pt; finished ones are skipped, so a job that
hits its wall is simply submitted again.  Then tools/fit_keep_policy.py.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
for _p in (os.path.dirname(HERE), os.path.join(os.path.dirname(HERE), "tools"), HERE):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from cortex_memory.buffers import PrefixGatedBufferV2  # noqa: E402

SETS = ("own", "newest", "novel3", "fact")
BINS = ((0, 4), (5, 8), (9, 16), (17, 10 ** 6))      # chunks back to the needed fact


def deal(R: int, K: int, rounds: int, gen: torch.Generator) -> torch.Tensor:
    """[rounds, R // K, K] row ids: each round deals all R rows into hands of K,
    each hand in write order."""
    if R % K:
        raise ValueError(f"{R} rows do not deal into hands of {K}")
    return torch.stack([torch.randperm(R, generator=gen).view(-1, K).sort(1).values
                        for _ in range(rounds)])


def row_values(hands: torch.Tensor, loss: torch.Tensor, R: int) -> torch.Tensor:
    """hands [P, H, K], loss [P, H] -> [R]: mean loss of the hands without a row
    minus the hand with it, averaged over the P rounds.  Sums to 0 by design."""
    P, H, K = hands.shape
    gain = (loss.sum(1, keepdim=True) - loss) / (H - 1) - loss
    v = torch.zeros(P, R, dtype=loss.dtype)
    v.scatter_(1, hands.reshape(P, -1), gain[..., None].expand(P, H, K).reshape(P, -1))
    return v.mean(0)


def around_hands(held: torch.Tensor, R: int, K: int, swap: int, rounds: int,
                 gen: torch.Generator) -> torch.Tensor:
    """[rounds, (R - K) // swap, K] row ids, each hand in write order: the held
    rows with `swap` of them out and `swap` others in.  Each round every row not
    held goes in exactly once and every held row comes out equally often."""
    if (R - K) % swap or K % swap:
        raise ValueError(f"--swap {swap} must divide both {R - K} and {K}")
    held = held.cpu()
    mask = torch.ones(R, dtype=torch.bool)
    mask[held] = False
    others, H = torch.arange(R)[mask], (R - K) // swap
    out = []
    for _ in range(rounds):
        ins = others[torch.randperm(R - K, generator=gen)].view(H, swap)
        outs = torch.cat([torch.randperm(K, generator=gen)
                          for _ in range(-(-H * swap // K))])[:H * swap].view(H, swap)
        for h in range(H):
            stay = torch.ones(K, dtype=torch.bool)
            stay[outs[h]] = False
            out.append(torch.cat([held[stay], ins[h]]).sort().values)
    return torch.stack(out).view(rounds, H, K)


def marginal_values(hands: torch.Tensor, loss: torch.Tensor, R: int, base=None) -> torch.Tensor:
    """Mean loss of the hands without each row - of the hands with it, [R]; nan
    for a row in every hand or in none.  hands [..., K], loss [...]; `base`
    = (ids [K], loss) adds one hand.  Equals row_values on dealt hands."""
    ids, l = hands.reshape(-1, hands.shape[-1]), loss.reshape(-1).double()
    if base is not None:
        ids, l = torch.cat([ids, base[0].view(1, -1)]), torch.cat([l, base[1].view(1).double()])
    inn = torch.zeros(len(l), R, dtype=torch.bool).scatter_(1, ids, True)
    n_in, s_in = inn.sum(0), (inn * l[:, None]).sum(0)
    n_out, s_out = len(l) - n_in, l.sum() - s_in
    v = s_out / n_out.clamp_min(1) - s_in / n_in.clamp_min(1)
    return torch.where((n_in > 0) & (n_out > 0), v, torch.full_like(v, float("nan"))).to(loss.dtype)


def locate_rows(held: torch.Tensor, rows: torch.Tensor) -> torch.Tensor:
    """held [B, K, D] (maybe rescaled by the E cap), rows [B, R, D] -> [B, K]
    sorted row ids, by cosine."""
    cos = torch.einsum("bkd,brd->bkr", F.normalize(held.float(), dim=-1),
                       F.normalize(rows.float(), dim=-1))
    top = cos.max(-1)
    if float(top.values.detach().min()) < 0.999:
        raise RuntimeError(f"a carried row matches no write (cos {float(top.values.detach().min()):.4f}): "
                           "this buffer blends rows, so row value is undefined")
    return top.indices.sort(1).values


def replay(buf, rows: torch.Tensor) -> torch.Tensor:
    """Run an E-only buffer over recorded rows [B, R, D] -> the ids it holds."""
    state = None
    for new in rows.split(buf.n_vec, dim=1):
        state = buf.merge(state, new)
    return locate_rows(state, rows)


def novel_rows(rows: torch.Tensor, W: int, K: int, keep: int = 3) -> torch.Tensor:
    buf = PrefixGatedBufferV2(rows.shape[-1], n_vec=W, n_slots=K, keep_novel=keep)
    return replay(buf.to(rows.device), rows.float())


def fact_rows(R: int, W: int, K: int, dist: int) -> torch.Tensor:
    """The chunk `dist` back from the question, whole, + the newest other rows."""
    i = torch.arange(R)
    return (i + R * (i // W == R // W - dist)).topk(K).indices.sort().values


def story_rows(ds, i: int, n_tokens: int) -> list:
    """n_tokens of book text from consecutive pack rows, starting at row i."""
    from prepare_recall_mix import join_rows
    L = len(ds[i]["input_ids"]) - 1
    n = -(-(n_tokens - 1) // L)
    out = []
    for j in range(i, i + n):
        r = ds[j]
        if (r.get("attention_mask") or [1])[-1] != 1:
            return []                                    # padded row: no book there
        out.append(list(r["input_ids"]))
    return join_rows(out)[:n_tokens]


def report(shards: list, out: Path) -> dict:
    """The ceiling check, per distance: mean answer NLL under each fixed memory."""
    cat = {k: torch.cat([s[k] for s in shards])
           for k in ("set_ans", "set_text", "mean_ans", "mean_text", "dist")}
    rep = {}
    print(f"\nanswer NLL by distance to the needed fact ({len(cat['dist'])} stories; lower is better)")
    col = "swap hands" if shards[0].get("args", {}).get("around_own") else "random 64"   # mean_ans's hands
    print(f"  {'chunks back':<12}{'n':>6}{col:>11}" + "".join(f"{s:>9}" for s in SETS))
    for lo, hi in BINS:
        m = (cat["dist"] >= lo) & (cat["dist"] <= hi)
        if not bool(m.any()):
            continue
        r = {"n": int(m.sum()), "random": float(cat["mean_ans"][m].mean()),
             **{s: float(cat["set_ans"][m, j].mean()) for j, s in enumerate(SETS)}}
        rep[f"{lo}-{hi if hi < 10 ** 6 else ''}"] = r
        print(f"  {f'{lo}-' + (str(hi) if hi < 10 ** 6 else ''):<12}{r['n']:>6}{r['random']:>11.3f}"
              + "".join(f"{r[s]:>9.3f}" for s in SETS))
    rep["text_nats_per_chunk"] = {"random": float(cat["mean_text"].mean()), **{
        s: float(cat["set_text"][:, j].mean()) for j, s in enumerate(SETS)}}
    print("  book-text nats in the question chunk: "
          + "  ".join(f"{s} {v:.2f}" for s, v in rep["text_nats_per_chunk"].items()))
    (out / "ceiling.json").write_text(json.dumps(rep, indent=2))
    return rep


def parse_args(argv=None):
    p = argparse.ArgumentParser("measured value of every stored E row")
    p.add_argument("--model_name", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--data", required=True, help="a tokenized pack (book text), rows no limb trained on")
    p.add_argument("--start_row", type=int, default=0)
    p.add_argument("--out_dir", required=True)
    p.add_argument("--stories", type=int, default=2400)
    p.add_argument("--shard", type=int, default=48, help="stories per file")
    p.add_argument("--batch", type=int, default=4, help="stories read side by side")
    p.add_argument("--lanes", type=int, default=24, help="memories scored side by side")
    p.add_argument("--chunks", type=int, default=24, help="chunks written before the question chunk")
    p.add_argument("--rounds", type=int, default=4, help="deals per story (even: two halves)")
    p.add_argument("--tasks", default="qa1,qa2")
    p.add_argument("--facts", default="4,12")
    p.add_argument("--stale", type=float, default=0.5)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--margin", type=int, default=64)
    p.add_argument("--T", type=int, default=8)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--seed", type=int, default=79)
    p.add_argument("--around_own", action="store_true",
                   help="option 2b: hands around the memory the buffer held, not random 64")
    p.add_argument("--swap", type=int, default=16, help="--around_own: rows swapped per hand")
    return p.parse_args(argv)


@torch.no_grad()
def main(argv=None) -> int:
    a = parse_args(argv)
    if a.rounds < 2 or a.rounds % 2:
        raise SystemExit("--rounds must be even and >= 2: the two halves check each other")
    from datasets import load_from_disk
    from transformers import AutoTokenizer
    from model_utils import _unwrap, load_checkpoint, parse_config_overrides, to_num_steps
    from prepare_recall_mix import babi_row

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(a.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(a.model_name)
    ds = load_from_disk(a.data)
    num_steps, L = to_num_steps(a.T), a.seq_len
    lo, hi = (int(v) for v in a.facts.split(","))
    n_tok = (a.chunks + 1) * L + 1
    per = -(-(n_tok - 1) // (len(ds[0]["input_ids"]) - 1))        # pack rows per story
    if a.start_row + a.stories * per > len(ds):
        raise SystemExit(f"{a.stories} stories need {a.stories * per} rows from {a.start_row}; "
                         f"{a.data} has {len(ds)}")

    model, _ = load_checkpoint(a.checkpoint, a.model_name, None, getattr(torch, a.dtype), device,
                               config_overrides=parse_config_overrides(a.set) or None)
    cortex = _unwrap(model).cortex
    buf, store, orig = cortex.prefix, cortex._store_e, cortex.prefix.merge
    if a.around_own and not getattr(buf, "keep_policy", False):
        raise SystemExit("--around_own measures around the keep policy's memory: "
                         "--set v2_keep_policy=true (the untrained start if the checkpoint has none)")
    W, K, D, R = buf.n_vec, buf.n_slots, buf.hidden_size, a.chunks * buf.n_vec
    written = []

    def merge(state, new_vecs, new_latent=None):
        written.append(new_vecs.detach().float())
        return orig(state, new_vecs, new_latent)
    buf.merge = merge

    def score(x, y, mems, z, n_ans, n_text):
        """(answer, text) summed nats of one question chunk under each E memory."""
        ans, text = [], []
        for e in mems.split(a.lanes):
            n = e.shape[0]
            carry = e if z is None else torch.cat([e, z.expand(n, -1, -1).float()], -1)
            logits = model(input_ids=x.expand(n, -1), num_steps=num_steps,
                           m_cross_in=store(carry.to(getattr(torch, a.dtype))), return_m_cross=False,
                           prefix_write=False, prefix_read=True).logits
            nll = torch.stack([F.cross_entropy(lg.float(), y[0], reduction="none") for lg in logits])
            ans.append(nll[:, -n_ans:].sum(1))
            text.append(nll[:, :n_text].sum(1))
        return torch.cat(ans).cpu(), torch.cat(text).cpu()

    t0, shards = time.time(), []
    for s0 in range(0, a.stories, a.shard):
        path = out / f"shard_{s0:06d}.pt"
        if path.exists():
            shards.append(torch.load(path, weights_only=False))
            continue
        rec = {k: [] for k in ("rows", "ans", "text", "own", "set_ans", "set_text", "mean_ans",
                              "mean_text", "dist")}
        tasks = []
        ids = list(range(s0, min(s0 + a.shard, a.stories)))
        for g in range(0, len(ids), a.batch):
            toks, metas, kept = [], [], []
            for i in ids[g:g + a.batch]:
                rng = random.Random(a.seed * 1_000_003 + i)
                base = story_rows(ds, a.start_row + i * per, n_tok)
                if not base:
                    continue
                new, meta = babi_row(base, rng, tok, a.chunks + 1, a.margin, lo, hi,
                                     stale=rng.random() < a.stale, tasks=tuple(a.tasks.split(",")))
                toks.append(new), metas.append(meta), kept.append(i)
            if not toks:
                continue
            X = torch.tensor(toks, device=device)
            torch.manual_seed(a.seed + kept[0])
            written.clear()
            m = None
            for c in range(a.chunks):
                m = model(input_ids=X[:, c * L:(c + 1) * L], num_steps=num_steps,
                          m_cross_in=m, return_m_cross=True).m_cross
            rows = torch.cat(written, 1)                                  # [B, R, D] raw writes
            own = locate_rows(m[..., :D], rows)
            novel = novel_rows(rows, W, K)
            for b, meta in enumerate(metas):
                x, y = X[b:b + 1, -L - 1:-1], X[b:b + 1, -L:]
                z = m[b:b + 1, :, D:] if buf.carries_latent else None
                n_ans, n_text = meta["answer_len"], L - meta["probe_len"]
                gen = torch.Generator().manual_seed(a.seed + kept[b])
                hands = (around_hands(own[b], R, K, a.swap, a.rounds, gen) if a.around_own
                         else deal(R, K, a.rounds, gen))
                al, tl = (v.view(a.rounds, -1) for v in score(
                    x, y, rows[b][hands.flatten().to(device)].view(-1, K, D), z, n_ans, n_text))
                fixed = torch.stack([own[b].cpu(), torch.arange(R - K, R), novel[b].cpu(),
                                     fact_rows(R, W, K, meta["distance"])])
                sa, st = score(x, y, rows[b][fixed.flatten().to(device)].view(-1, K, D), z, n_ans, n_text)
                h = a.rounds // 2
                if a.around_own:
                    av, tv = (torch.stack([marginal_values(hands[i], v[i], R, (fixed[0], f[0]))
                                           for i in (slice(0, h), slice(h, None))])
                              for v, f in ((al, sa), (tl, st)))
                else:
                    av = torch.stack([row_values(hands[:h], al[:h], R), row_values(hands[h:], al[h:], R)])
                    tv = torch.stack([row_values(hands[:h], tl[:h], R), row_values(hands[h:], tl[h:], R)])
                for k, v in (("rows", rows[b].half().cpu()), ("ans", av), ("text", tv), ("own", own[b].cpu()),
                             ("set_ans", sa), ("set_text", st), ("mean_ans", al.mean()), ("mean_text", tl.mean()),
                             ("dist", torch.tensor(meta["distance"]))):
                    rec[k].append(v)
                tasks.append(meta["task"])
        if not rec["rows"]:
            continue
        blob = {**{k: torch.stack(v) for k, v in rec.items()}, "tasks": tasks,
                "geometry": {"W": W, "K": K, "D": D, "chunks": a.chunks},
                "checkpoint": a.checkpoint, "args": vars(a)}
        torch.save(blob, str(path) + ".tmp")
        os.replace(str(path) + ".tmp", path)
        shards.append(blob)
        print(f"[{ids[-1] + 1}/{a.stories}] {time.time() - t0:.0f}s", flush=True)
    if not shards:
        raise SystemExit("no story could be built: every pack row in range is padded")
    report(shards, out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
