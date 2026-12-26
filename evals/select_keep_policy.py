"""
Step 4 of the learned eviction (2026-12-26): choose a fitted keep policy by REAL
forwards, not by the fit's own forecast.

tools/fit_keep_policy.py --save_epochs writes every epoch's keep net (epoch 0 =
the untrained start).  Its forecasts never held: option 2 predicted +0.35 nats at
9-16 back and read ~+0.01; 2b and 2c moved most of the memory and lost the far
range.  So every candidate is scored here by the frozen model itself:

  candidates  every epoch, plus blends start + a * (epoch - start) of the
              --blend_top epochs the fit forecast best (a in --blends): a
              smaller step from the start the measurement was made around;
  stories     fresh bAbI stories (book rows from --start_row, past the rows the
              values were measured on), read once with the START policy; its
              writes are recorded and each candidate is replayed over them
              (fit_keep_policy.unroll), exactly as the fit sees them;
  score       the question chunk under each candidate's E memory, Z as the
              chain left it: answer nats + --text_weight x book-text nats.

Stories alternate between a choosing half (all candidates) and a reporting half
(the start, the chosen one, the fit's own forecast pick and two references), so
the reported gain is not the selection's luck.  The chosen keep net is written as
--out_run/checkpoint_<step> for the FAR read-out, unless it is the start: then
nothing is written and the exit code is 1.

Recorded writes are an approximation: a different memory makes the model write
slightly different rows.  The FAR read-out runs the real chain.
"""
from __future__ import annotations

import argparse
import copy
import json
import math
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
import fit_keep_policy as fit  # noqa: E402
from measure_row_value import BINS, locate_rows, novel_rows, story_rows  # noqa: E402


def candidates(blob: dict, blend_top: int, blends: list) -> dict:
    """name -> keep-net state: every epoch, and blends toward the start of the
    `blend_top` epochs with the best forecast."""
    eps = blob["epochs"]
    if not eps or eps[0]["epoch"] != 0:
        raise SystemExit("epochs.pt has no epoch 0 (the start): refit with --save_epochs")
    s0 = eps[0]["state"]
    out = {f"e{e['epoch']}": e["state"] for e in eps}
    top = sorted(eps[1:], key=lambda e: -e["pred"])[:blend_top]
    for e in top:
        for a in blends:
            out[f"e{e['epoch']}@{a:g}"] = {k: s0[k] + a * (v - s0[k]) for k, v in e["state"].items()}
    return out


def objective(r: dict, tw: float) -> float:
    return r["ans"] + tw * r["text"]


def diff_ci(xs: list):
    """mean, 95% normal CI of paired per-story differences."""
    n = len(xs)
    if n < 2:
        return (sum(xs) / n if n else None), None, None, n
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1))
    h = 1.96 * sd / math.sqrt(n)
    return m, m - h, m + h, n


def summarize(rows: list, names: list, ref: str, tw: float) -> dict:
    """rows: per story {"dist", name: {"ans", "text"}}; each name - ref, paired."""
    out = {}
    for nm in names:
        r = {"objective": diff_ci([objective(s[nm], tw) - objective(s[ref], tw) for s in rows]),
             "text": diff_ci([s[nm]["text"] - s[ref]["text"] for s in rows])}
        for lo, hi in BINS:
            sub = [s for s in rows if lo <= s["dist"] <= hi]
            if sub:
                r[f"ans {lo}-{hi if hi < 10 ** 6 else ''}"] = diff_ci([s[nm]["ans"] - s[ref]["ans"] for s in sub])
        out[nm] = r
    return out


def show(title: str, summ: dict, ref: str) -> None:
    print(f"\n{title}: nats against `{ref}` (negative = better), mean [95% CI] n")
    for nm, r in summ.items():
        print(f"  {nm:<14}" + "  ".join(
            f"{k} {v[0]:+.3f}" + (f" [{v[1]:+.3f},{v[2]:+.3f}]" if v[1] is not None else "") + f" n={v[3]}"
            for k, v in r.items()))


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_name", required=True)
    p.add_argument("--checkpoint", required=True, help="the parent the values were measured on")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--epochs", type=Path, required=True, help="fit_keep_policy.py --save_epochs output")
    p.add_argument("--run", type=Path, required=True, help="the parent run (its cortex_diag.jsonl)")
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--out_run", type=Path, required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--start_row", type=int, default=60000,
                   help="first book row; the values were measured on 48,000-57,599")
    p.add_argument("--stories", type=int, default=1200, help="half choose, half report")
    p.add_argument("--blend_top", type=int, default=3)
    p.add_argument("--blends", default="0.25,0.5,0.75")
    p.add_argument("--text_weight", type=float, default=None, help="default: the fit's")
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lanes", type=int, default=24)
    p.add_argument("--chunks", type=int, default=24)
    p.add_argument("--tasks", default="qa1,qa2")
    p.add_argument("--facts", default="4,12")
    p.add_argument("--stale", type=float, default=0.5)
    p.add_argument("--seq_len", type=int, default=512)
    p.add_argument("--margin", type=int, default=64)
    p.add_argument("--T", type=int, default=8)
    p.add_argument("--dtype", default="float32", choices=["float32", "bfloat16"])
    p.add_argument("--seed", type=int, default=97, help="not the measurement's 79: other stories")
    return p.parse_args(argv)


@torch.no_grad()
def main(argv=None) -> int:
    a = parse_args(argv)
    dst = a.out_run / f"checkpoint_{a.step}"
    if (dst / "chkpt.pt").exists():
        raise SystemExit(f"{dst} is already written: pick another --out_run")
    if not (a.run / "cortex_diag.jsonl").exists():
        raise SystemExit(f"{a.run}/cortex_diag.jsonl is missing: the read-outs rebuild the buffer from it")
    blob = torch.load(a.epochs, weights_only=False)
    tw = blob["text_weight"] if a.text_weight is None else a.text_weight
    cands = candidates(blob, a.blend_top, [float(x) for x in a.blends.split(",")])
    forecast = f"e{max(blob['epochs'], key=lambda e: e['pred'])['epoch']}"

    from datasets import load_from_disk
    from transformers import AutoTokenizer
    from model_utils import _unwrap, load_checkpoint, parse_config_overrides, to_num_steps
    from prepare_recall_mix import babi_row

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tok = AutoTokenizer.from_pretrained(a.model_name)
    ds = load_from_disk(a.data)
    num_steps, L = to_num_steps(a.T), a.seq_len
    lo, hi = (int(v) for v in a.facts.split(","))
    n_tok = (a.chunks + 1) * L + 1
    per = -(-(n_tok - 1) // (len(ds[0]["input_ids"]) - 1))
    if a.start_row + a.stories * per > len(ds):
        raise SystemExit(f"{a.stories} stories need {a.stories * per} rows from {a.start_row}; {a.data} has {len(ds)}")
    model, _ = load_checkpoint(a.checkpoint, a.model_name, None, getattr(torch, a.dtype), device,
                               config_overrides=parse_config_overrides(a.set) or None)
    cortex = _unwrap(model).cortex
    buf, store, orig = cortex.prefix, cortex._store_e, cortex.prefix.merge
    if not getattr(buf, "keep_policy", False):
        raise SystemExit("the chain must run the keep policy's start: --set v2_keep_policy=true")
    W, K, D, R = buf.n_vec, buf.n_slots, buf.hidden_size, a.chunks * buf.n_vec
    scorer = copy.deepcopy(buf).float()                 # replays candidates over recorded writes
    written = []

    def merge(state, new_vecs, new_latent=None):
        written.append(new_vecs.detach().float())
        return orig(state, new_vecs, new_latent)
    buf.merge = merge

    def score(x, y, mems, z, n_ans, n_text):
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

    def ids_of(name, rows):
        bad = scorer.load_state_dict({k: v.to(device) for k, v in cands[name].items()}, strict=False).unexpected_keys
        if bad:
            raise SystemExit(f"{a.epochs} holds keys the keep net does not have: {bad[:3]}")
        return fit.unroll(scorer, rows)[0]

    def pass_over(story_ids, names, split):
        out, t0, faithful = [], time.time(), []
        for g in range(0, len(story_ids), a.batch):
            toks, metas = [], []
            for i in story_ids[g:g + a.batch]:
                rng = random.Random(a.seed * 1_000_003 + i)
                base = story_rows(ds, a.start_row + i * per, n_tok)
                if not base:
                    continue
                new, meta = babi_row(base, rng, tok, a.chunks + 1, a.margin, lo, hi,
                                     stale=rng.random() < a.stale, tasks=tuple(a.tasks.split(",")))
                toks.append(new), metas.append(meta)
            if not toks:
                continue
            X = torch.tensor(toks, device=device)
            torch.manual_seed(a.seed + story_ids[g])
            written.clear()
            m = None
            for c in range(a.chunks):
                m = model(input_ids=X[:, c * L:(c + 1) * L], num_steps=num_steps,
                          m_cross_in=m, return_m_cross=True).m_cross
            rows = torch.cat(written, 1)
            own = locate_rows(m[..., :D], rows)
            held = {nm: ids_of(nm, rows) for nm in names}
            held["novel3"], held["newest"] = novel_rows(rows, W, K), torch.arange(R - K, R, device=device).expand(len(toks), -1)
            faithful.append(float((held["e0"].sort(1).values == own).float().mean()))
            for b, meta in enumerate(metas):
                x, y = X[b:b + 1, -L - 1:-1], X[b:b + 1, -L:]
                z = m[b:b + 1, :, D:] if buf.carries_latent else None
                uniq, which = {}, {}
                for nm, ids in held.items():                    # score each distinct memory once
                    key = tuple(ids[b].sort().values.tolist())
                    which[nm] = uniq.setdefault(key, len(uniq))
                mem = torch.stack([rows[b][torch.tensor(k, device=device)] for k in uniq])
                sa, st = score(x, y, mem, z, meta["answer_len"], L - meta["probe_len"])
                out.append({"dist": meta["distance"], "task": meta["task"],
                            **{nm: {"ans": float(sa[j]), "text": float(st[j])} for nm, j in which.items()}})
            print(f"[{split} {len(out)}/{len(story_ids)}] {time.time() - t0:.0f}s", flush=True)
        f = sum(faithful) / len(faithful)
        print(f"{split}: the start replayed over recorded writes holds {f:.3f} of the rows the chain held")
        if f < 0.9:
            raise SystemExit("replaying the start does not reproduce the chain: the selection would not "
                             "describe the policy the read-out runs")
        return out

    ids = list(range(a.stories))
    choose_ids, report_ids = ids[0::2], ids[1::2]
    names = list(cands)
    print(f"{len(names)} candidates (forecast pick {forecast}), text weight {tw}; "
          f"{len(choose_ids)} choosing + {len(report_ids)} reporting stories")
    rows_c = pass_over(choose_ids, names, "choose")
    obj = {nm: sum(objective(s[nm], tw) for s in rows_c) / len(rows_c) for nm in names}
    chosen = min(names, key=lambda nm: obj[nm])
    print("\nchoosing half, mean objective (answer + text_weight x text, nats; lower = better):")
    for nm in sorted(names, key=lambda nm: obj[nm])[:12]:
        print(f"  {nm:<14}{obj[nm]:.4f}  ({obj[nm] - obj['e0']:+.4f} vs start)")
    show_names = list(dict.fromkeys([chosen, forecast]))
    rows_r = pass_over(report_ids, list(dict.fromkeys(["e0", chosen, forecast])), "report")
    summ = summarize(rows_r, show_names + ["novel3", "newest"], "e0", tw)
    show("reporting half", summ, "e0")
    rep = {"chosen": chosen, "forecast": forecast, "text_weight": tw, "candidates": len(names),
           "choose_objective_vs_start": {nm: obj[nm] - obj["e0"] for nm in names},
           "report_vs_start": summ, "stories": {"choose": len(rows_c), "report": len(rows_r)}}
    a.out_run.mkdir(parents=True, exist_ok=True)
    (a.out_run / "keep_select.json").write_text(json.dumps(rep, indent=2))
    if chosen == "e0" or obj[chosen] >= obj["e0"]:
        raise SystemExit("no candidate beat the start by real forwards: nothing written")
    ckpt = torch.load(Path(a.checkpoint) / "chkpt.pt", map_location="cpu", weights_only=False)
    fit.write_policy(ckpt, cands[chosen], "keep_select", rep, a.run, a.out_run, a.step)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
