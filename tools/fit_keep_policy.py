"""
Option 2 of the learned eviction: fit the keep policy (cortex_memory/keep_policy.py)
to the MEASURED row values of evals/measure_row_value.py.  The language model is
not loaded and not changed: only the keep net trains.

Each story is replayed: the policy fills 64 seats, then at every later chunk
chooses 64 of its 64 + 16 rows, from its OWN earlier choices, and is paid the
measured later value of what it holds (keep_policy.retained_value_loss).  It
starts from the rows' novelty; nothing tells it a row's age or slot, or which rows
hold a fact.

Values from measure_row_value.py --around_own (option 2b) are each row's worth
to the memory that policy held, so the fit must start from that same policy:
--run is the checkpoint the values were measured on, and the replay of its
policy has to hold the rows the buffer held (checked).  The epoch is chosen on
half the held-out stories and reported on the other half.

--stay_near (option 2c, 2026-12-25): those values are first-order, true for a
memory within --swap rows of `own`, so the fit may not move further.  Each row
outside `own` costs a price that rises while the fitted memories differ from
`own` by more than --swap rows on average (dual ascent, starting at 0), and only
an epoch within that limit on the choosing half can be picked.  Option 2b moved
tens of rows with no limit and its predicted gains never showed in real forwards.

--save_epochs (step 4, 2026-12-26): every epoch's keep net (epoch 0 = the start)
goes to --out_run/epochs.pt with its predicted value, for
evals/select_keep_policy.py to choose among by real forwards.  Its predicted
values never held (+0.35 forecast at 9-16 back, ~+0.01 read), so it is written
even when no epoch is predicted to beat the start.

Held-out stories compare it with the checkpoint's own buffer, pure FIFO and the
novelty rule, in measured nats better than 64 random rows (0 by design).

Output: --out_run/checkpoint_<step>/chkpt.pt (the input checkpoint without its
optimizer, plus the fitted policy) and --out_run/cortex_diag.jsonl (the parent's,
marked v2_keep_policy so the read-outs rebuild the right buffer).  It can be read
out or branched from (--branch_path), not resumed.

  python tools/fit_keep_policy.py --values cortex-pm/pm-babi-fb/row_value \\
      --run cortex-pm/pm-babi-fb --step 48558 --out_run cortex-pm/pm-babi-fit
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _p in (ROOT, os.path.join(ROOT, "evals")):
    if _p not in sys.path:
        sys.path.insert(0, _p)
from cortex_memory.buffers import PrefixGatedBufferV2  # noqa: E402
from cortex_memory.keep_policy import retained_value_loss, row_novelty, split_top  # noqa: E402
from measure_row_value import BINS, novel_rows  # noqa: E402

PRE = "cortex.prefix."


def unroll(buf, rows: torch.Tensor, value=None):
    """Replay the policy over recorded rows [B, R, D] -> (final row ids [B, K],
    loss averaged over the evicting merges; None without `value`)."""
    W, K = buf.n_vec, buf.n_slots
    B, R, D = rows.shape
    nov = row_novelty(rows, W)
    ids = torch.arange(K, device=rows.device).expand(B, K)
    loss, n = 0.0, 0
    for s in range(K, R, W):
        cand = torch.cat([ids, torch.arange(s, s + W, device=rows.device).expand(B, W)], 1)
        x = rows.gather(1, cand.unsqueeze(-1).expand(-1, -1, D)).float()
        score = buf.e_scores(x[:, :K], x[:, K:], nov.gather(1, cand))
        if value is not None:
            loss, n = loss + retained_value_loss(score, value.gather(1, cand), K), n + 1
        ids = cand.gather(1, split_top(score.detach(), K)[0])
    return ids, (loss / n if n else None)


def load(values: Path) -> dict:
    blobs = [torch.load(p, weights_only=False) for p in sorted(values.glob("shard_*.pt"))]
    if not blobs:
        raise SystemExit(f"no shard_*.pt in {values}: run evals/measure_row_value.py first")
    ck = {b["checkpoint"] for b in blobs}
    if len(ck) != 1:
        raise SystemExit(f"shards measured on different checkpoints: {sorted(ck)}")
    out = {k: torch.cat([b[k] for b in blobs]) for k in ("rows", "ans", "text", "own", "dist")}
    out["geometry"], out["checkpoint"] = blobs[0]["geometry"], ck.pop()
    out["around"] = bool(blobs[0].get("args", {}).get("around_own"))
    out["swap"] = blobs[0].get("args", {}).get("swap")
    for k in ("ans", "text"):                     # a row never swapped in or out: no measured worth
        out[k] = out[k].nan_to_num(0.0)
    return out


def table(name: str, ids: torch.Tensor, d: dict, rep: dict) -> None:
    """Held-out nats of measured value each memory holds, and how many rows of
    the needed fact's chunk (reporting only; the fit never sees either split)."""
    W, N = d["geometry"]["W"], d["geometry"]["chunks"]
    ans, text = d["ans"].mean(1).gather(1, ids).sum(1), d["text"].mean(1).gather(1, ids).sum(1)
    fact = (ids // W == (N - d["dist"]).view(-1, 1)).sum(1).float()     # chunk of the needed fact
    r = {"text": float(text.mean())}
    line = f"  {name:<10}{r['text']:>7.2f}  "
    for lo, hi in BINS:
        m = (d["dist"] >= lo) & (d["dist"] <= hi)
        if bool(m.any()):
            key = f"{lo}-{hi if hi < 10 ** 6 else ''}"
            r[key] = {"n": int(m.sum()), "ans": float(ans[m].mean()), "fact_rows": float(fact[m].mean())}
            line += f"{r[key]['ans']:>9.3f} ({r[key]['fact_rows']:>4.1f})"
    rep[name] = r
    print(line)


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--values", type=Path, required=True)
    p.add_argument("--run", type=Path, required=True, help="the run the values were measured on")
    p.add_argument("--step", type=int, required=True)
    p.add_argument("--out_run", type=Path, required=True)
    p.add_argument("--text_weight", type=float, default=0.03,
                   help="what one nat of book text counts against one nat of answer.  1 = the "
                        "model's own loss, where the few recent chunks' text outweighs every "
                        "fact (48 stories, 2026-12-19: ~15 nats a chunk against ~1)")
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch", type=int, default=32)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--holdout", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save_epochs", action="store_true",
                   help="write every epoch's keep net to --out_run/epochs.pt (step 4)")
    p.add_argument("--stay_near", action="store_true",
                   help="around-own values only: keep the fitted memory within the measurement's "
                        "--swap rows of `own` (option 2c)")
    p.add_argument("--price_lr", type=float, default=1e-4,
                   help="--stay_near: nats of price per row outside `own`, added per batch per row "
                        "over the limit (a row's measured worth is ~0.01-0.05 nats: the price reaches "
                        "that within about an epoch at 10 rows over)")
    a = p.parse_args(argv)
    src, dst = a.run / f"checkpoint_{a.step}" / "chkpt.pt", a.out_run / f"checkpoint_{a.step}"
    if a.out_run.resolve() == a.run.resolve() or (dst / "chkpt.pt").exists():
        raise SystemExit(f"{dst} is the parent or already written: pick another --out_run")
    if not (a.run / "cortex_diag.jsonl").exists():
        raise SystemExit(f"{a.run}/cortex_diag.jsonl is missing: the read-outs rebuild the buffer from it")
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    torch.manual_seed(a.seed)
    d = load(a.values)
    if Path(d["checkpoint"]).resolve() not in (src.resolve(), src.parent.resolve()):
        raise SystemExit(f"values were measured on {d['checkpoint']}, not {src}")
    g = d["geometry"]

    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    own = {k[len(PRE):]: v for k, v in ckpt["model"].items() if k.startswith(PRE)}
    buf = PrefixGatedBufferV2(g["D"], n_vec=g["W"], n_slots=g["K"], carries_latent="score_heads.1.weight" in own,
                              pairing="independent", keep_policy=True)
    missing, _ = buf.load_state_dict(own, strict=False)
    if any(not k.startswith("keep_net.") for k in missing):
        raise SystemExit(f"{src} is not a gated_v2 independent checkpoint: missing {missing}")
    buf = buf.float().to(dev)
    learn = {k: v for k, v in buf.named_parameters() if k.startswith("keep_net.")}

    n = len(d["rows"])
    perm = torch.randperm(n)
    cut = max(1, int(n * a.holdout))
    val, trn = perm[:cut], perm[cut:]
    sel, val = val[:cut // 2], val[cut // 2:]          # epoch chosen on sel, reported on val
    cut = len(val)
    if not len(sel):
        raise SystemExit(f"{n} stories leave no held-out stories to choose the epoch on")
    if len(trn) < a.batch:
        raise SystemExit(f"{n} stories leave {len(trn)} to train on; --batch is {a.batch}")
    value = (d["ans"] + a.text_weight * d["text"]).mean(1)                 # both halves
    held = {k: d[k][val] for k in ("ans", "text", "dist")} | {"geometry": g}
    limit = None
    if a.stay_near:
        if not d["around"] or not d["swap"]:
            raise SystemExit("--stay_near needs around-own values that record their --swap")
        limit = float(d["swap"])
    outside = ~torch.zeros_like(value, dtype=torch.bool).scatter_(1, d["own"], True)   # [n, R] not in `own`
    price = 0.0

    def moved(ids, split):
        """Mean rows of a memory that `own` did not hold."""
        return float(outside[split].gather(1, ids).sum(1).float().mean())

    def choose(split):
        with torch.no_grad():
            return torch.cat([unroll(buf, d["rows"][i].to(dev))[0].cpu() for i in split.split(a.batch)])

    if d["around"]:
        # the values describe the buffer's own memory: the policy fitted to them must start there
        mine = choose(val)
        same = float((mine.unsqueeze(-1) == d["own"][val].unsqueeze(1)).any(-1).float().mean())
        print(f"replayed start holds {same:.3f} of the rows the buffer held (around-own values)")
        if same < 0.9:
            raise SystemExit("the replayed policy is not the one the values were measured around")

    opt = torch.optim.AdamW(learn.values(), lr=a.lr, weight_decay=0.01)
    best, best_state, epochs = None, None, []
    for ep in range(a.epochs + 1):                                         # epoch 0 = before any step
        if ep:
            order = trn[torch.randperm(len(trn))]
            for i in order.split(a.batch)[:len(order) // a.batch]:
                v = value[i] - price * outside[i].float() if limit is not None else value[i]
                ids, loss = unroll(buf, d["rows"][i].to(dev), v.to(dev))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(learn.values(), 1.0)
                opt.step()
                if limit is not None:
                    price = max(0.0, price + a.price_lr * (moved(ids.cpu(), i) - limit))
        ids = choose(sel)
        got, mv = float(value[sel].gather(1, ids).sum(1).mean()), moved(ids, sel)
        print(f"epoch {ep:>3}  value kept on the choosing half {got:+.4f} nats, {mv:5.1f} rows moved"
              + (f" (limit {limit:.0f}, price {price:.4f})" if limit is not None else ""), flush=True)
        if ep == 0:
            start = choose(val)
        if a.save_epochs:
            epochs.append({"epoch": ep, "pred": got, "moved": mv,
                           "state": {k: v.detach().cpu().clone() for k, v in learn.items()}})
        if limit is not None and mv > limit:
            continue
        if best is None or got > best:
            best, best_ep = got, ep
            best_state = {k: v.detach().cpu().clone() for k, v in learn.items()}
    with torch.no_grad():
        for k, v in learn.items():
            v.copy_(best_state[k].to(v.device))
    best_ids = choose(val)
    best = float(value[val].gather(1, best_ids).sum(1).mean())           # on stories it never chose by

    rep = {"epoch": best_ep, "value": best, "around_own": d["around"], "stories": n, "held_out": cut,
           "text_weight": a.text_weight, "moved": moved(best_ids, val), "moved_limit": limit}
    print(f"\nheld-out stories ({cut}), nats better than 64 random rows; in brackets, rows held of the "
          "chunk with the needed fact")
    if d["around"]:
        print("  (around-own values: first-order worth to the memory `own` held; the further a set is "
              "from `own`, the less these sums mean -- the next round's measurement scores it for real)")
    print(f"  {'memory':<10}{'text':>7}  " + "".join(
        f"{f'answer {lo}-' + (str(hi) if hi < 10 ** 6 else ''):>16}" for lo, hi in BINS
        if bool(((held['dist'] >= lo) & (held['dist'] <= hi)).any())))
    R = g["W"] * g["chunks"]
    table("own", d["own"][val], held, rep)
    table("newest", torch.arange(R - g["K"], R).expand(cut, -1), held, rep)
    table("novel3", torch.cat([novel_rows(d["rows"][i].to(dev), g["W"], g["K"]).cpu()
                               for i in val.split(a.batch)]), held, rep)
    table("start", start, held, rep)
    table("fitted", best_ids, held, rep)
    # each story's own best rows by half its rounds, scored on the other half.  Not a
    # ceiling: one story's values are very noisy, and a policy pools all stories
    half = [held["ans"][:, h] + a.text_weight * held["text"][:, h] for h in (0, 1)]
    cross = sum(float((half[1 - h]).gather(1, half[h].topk(g["K"], 1).indices).sum(1).mean()) for h in (0, 1)) / 2
    rep["per_story_hindsight"] = cross
    print(f"  per-story hindsight (chosen on half the rounds, scored on the other; noisy, not a "
          f"ceiling): {cross:+.3f} against fitted {best:+.3f} (epoch {best_ep})")
    if a.save_epochs:
        a.out_run.mkdir(parents=True, exist_ok=True)
        torch.save({"epochs": epochs, "text_weight": a.text_weight, "values": str(a.values),
                    "checkpoint": str(src)}, a.out_run / "epochs.pt")
        (a.out_run / "keep_fit.json").write_text(json.dumps(rep, indent=2))
        print(f"wrote {a.out_run / 'epochs.pt'} ({len(epochs)} epochs)")
    if best_ep == 0:
        raise SystemExit("no epoch beat the starting policy on held-out stories: nothing written"
                         + (" (epochs.pt is written)" if a.save_epochs else ""))
    write_policy(ckpt, best_state, "keep_fit", rep, a.run, a.out_run, a.step)
    return 0


def write_policy(ckpt: dict, state: dict, key: str, rep: dict, run: Path, out_run: Path, step: int) -> None:
    """out_run/checkpoint_<step>/chkpt.pt = the parent with this keep net (no optimizer:
    branch or read out, never resume), the parent's diag marked v2_keep_policy, and
    out_run/<key>.json."""
    dst = out_run / f"checkpoint_{step}"
    ckpt.pop("optimizer", None)
    ckpt["model"].update({PRE + k: v for k, v in state.items()})
    ckpt[key] = rep
    dst.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, dst / "chkpt.pt")
    with open(run / "cortex_diag.jsonl") as fi, open(out_run / "cortex_diag.jsonl", "w") as fo:
        for line in fi:
            if line.strip():
                fo.write(json.dumps({**json.loads(line), "v2_keep_policy": 1}) + "\n")
    (out_run / f"{key}.json").write_text(json.dumps(rep, indent=2))
    print(f"wrote {dst}")


if __name__ == "__main__":
    raise SystemExit(main())
