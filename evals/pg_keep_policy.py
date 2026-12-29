"""
The last eviction test (2026-12-28, Henry): tune the keep policy by POLICY
GRADIENT on real forwards, starting from the untrained start.

Why this and not more of options 1 / 2: every earlier signal was a stand-in.
Option 2 fitted a forecast built from one-row-at-a-time values (it missed real
forwards four times, and step 4 found every fitted epoch worse than the start);
option 1's gradient reached only the question's own 8 chunks.  Here the reward
IS the step-4 objective: answer nats + --text_weight x book-text nats of the
question chunk, scored by the frozen model under the memory a keep set leaves.
On that objective the novelty rule beats the start by 0.11 nats [0.07, 0.15]
(step 4's reporting half), so there is measured room to move toward.

  stories   bAbI stories on book rows from --start_row (48,000: rows the
            selection and FAR never use), read once with the START policy;
            its writes are recorded, as select_keep_policy.py does
  sampling  at every merge the policy keeps K of the K + W rows by Gumbel
            top-K on score / --tau (a Plackett-Luce draw); log-prob of the
            drawn order, summed over merges
  reward    minus the objective of each drawn memory; baseline = the mean of
            the story's other draws (leave one out), normalised per batch
  step      REINFORCE on the keep net only (the model is never touched),
            Adam --lr, grad clip 1.0
  output    --out_run/epochs.pt in fit_keep_policy's --save_epochs format:
            snapshot 0 = the start, one every --save_every updates, `pred` =
            the in-sample real-forward gain of the greedy policy over the
            start in that window.  select_keep_policy.py (SELECT=1) then
            chooses among the snapshots and their blends on fresh stories and
            reports on held-out ones; FAR=1 runs the real chain.

Recorded writes are the start's: the replay is exact for the start and an
approximation for policies far from it (a different memory makes the model
write slightly different rows), which is why the choice and the verdict are
made downstream, not here.  PRE-REGISTERED (Henry 12-25 bar): the selected
policy must beat the untrained start on FAR, pooled past chunk 1, lower 95%
CI > 0, with no loss at distance 1 (tools/stage1_reading.py --pg).
"""
from __future__ import annotations

import argparse
import copy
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
import fit_keep_policy as fit  # noqa: E402
from cortex_memory.keep_policy import row_novelty  # noqa: E402
from measure_row_value import locate_rows, story_rows  # noqa: E402


def pl_logp(z: torch.Tensor, order: torch.Tensor, K: int) -> torch.Tensor:
    """Log-prob of the first K places of `order` under Plackett-Luce with
    logits z [B, N] -> [B]."""
    zs = z.gather(1, order)
    rest = torch.logcumsumexp(zs.flip(1), 1).flip(1)          # rest[i] = logsumexp(zs[i:])
    return (zs - rest)[:, :K].sum(1)


def sample_unroll(buf, rows: torch.Tensor, tau: float, gen: torch.Generator):
    """fit.unroll with a drawn keep set at every merge -> (final row ids [B, K]
    in write order, summed log-prob [B] with grad into the keep net)."""
    W, K = buf.n_vec, buf.n_slots
    B, R, D = rows.shape
    nov = row_novelty(rows, W)
    ids = torch.arange(K, device=rows.device).expand(B, K)
    logp = rows.new_zeros(B, dtype=torch.float32)
    for s in range(K, R, W):
        cand = torch.cat([ids, torch.arange(s, s + W, device=rows.device).expand(B, W)], 1)
        x = rows.gather(1, cand.unsqueeze(-1).expand(-1, -1, D)).float()
        z = buf.e_scores(x[:, :K], x[:, K:], nov.gather(1, cand)) / tau
        u = torch.rand(z.shape, generator=gen, device=z.device).clamp(1e-9, 1 - 1e-9)
        order = (z.detach() - torch.log(-torch.log(u))).argsort(1, descending=True)
        logp = logp + pl_logp(z, order, K)
        ids = cand.gather(1, order[:, :K].sort(1).values)
    return ids, logp


def advantages(obj: torch.Tensor) -> torch.Tensor:
    """obj [B, S] (lower = better) -> leave-one-out advantage, normalised over
    the batch (zero when every draw scored the same)."""
    S = obj.shape[1]
    base = (obj.sum(1, keepdim=True) - obj) / (S - 1)
    adv = -(obj - base)
    sd = adv.std()
    return adv / sd if sd > 1e-8 else torch.zeros_like(adv)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model_name", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--out_run", type=Path, required=True, help="epochs.pt + pg_log.json go here")
    p.add_argument("--data", required=True)
    p.add_argument("--start_row", type=int, default=48000,
                   help="first book row; selection uses 60,000+, FAR uses BABILong")
    p.add_argument("--stories", type=int, default=3000, help="3,000 x 4 rows fill 48,000-59,999")
    p.add_argument("--samples", type=int, default=8, help="draws per story")
    p.add_argument("--tau", type=float, default=0.5, help="sampling temperature on the scores")
    p.add_argument("--lr", type=float, default=1e-4, help="SELECT blends snapshots toward the start, so overshoot is recoverable")
    p.add_argument("--save_every", type=int, default=25, help="updates between snapshots")
    p.add_argument("--text_weight", type=float, default=0.03, help="step 4's objective")
    p.add_argument("--max_minutes", type=float, default=0, help="stop cleanly after this (0 = never)")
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
    p.add_argument("--seed", type=int, default=98, help="not measure's 79 or select's 97")
    return p.parse_args(argv)


def main(argv=None) -> int:
    a = parse_args(argv)
    if (a.out_run / "epochs.pt").exists():
        raise SystemExit(f"{a.out_run}/epochs.pt is already written: pick another --out_run")
    if a.samples < 2:
        raise SystemExit("--samples must be >= 2 (the baseline is the story's other draws)")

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
    if a.start_row + a.stories * per > min(len(ds), 60000):
        raise SystemExit(f"{a.stories} stories need rows {a.start_row}-{a.start_row + a.stories * per}: "
                         "past 60,000 they reach the selection's stories (or past the pack)")
    model, _ = load_checkpoint(a.checkpoint, a.model_name, None, getattr(torch, a.dtype), device,
                               config_overrides=parse_config_overrides(a.set) or None)
    model.requires_grad_(False)
    cortex = _unwrap(model).cortex
    buf, store, orig = cortex.prefix, cortex._store_e, cortex.prefix.merge
    if not getattr(buf, "keep_policy", False):
        raise SystemExit("the chain must run the keep policy's start: --set v2_keep_policy=true")
    K, D = buf.n_slots, buf.hidden_size
    ref = copy.deepcopy(buf).float()                    # the start, frozen: the chain's own policy
    pol = copy.deepcopy(buf).float()                    # what trains
    learn = {k: v for k, v in pol.named_parameters() if k.startswith("keep_net.")}
    for k, v in pol.named_parameters():
        v.requires_grad_(k in learn)
    snap = lambda: {k: v.detach().cpu().clone() for k, v in learn.items()}    # noqa: E731
    opt = torch.optim.Adam(learn.values(), lr=a.lr)
    gen = torch.Generator(device=device).manual_seed(a.seed)
    written = []

    def merge(state, new_vecs, new_latent=None):
        written.append(new_vecs.detach().float())
        return orig(state, new_vecs, new_latent)
    buf.merge = merge

    @torch.no_grad()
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

    epochs = [{"epoch": 0, "update": 0, "pred": 0.0, "moved": 0.0, "state": snap()}]
    log, window, t0, faithful = [], [], time.time(), []
    S, upd = a.samples, 0

    def save():
        a.out_run.mkdir(parents=True, exist_ok=True)
        tmp = a.out_run / "epochs.pt.tmp"
        torch.save({"epochs": epochs, "text_weight": a.text_weight, "checkpoint": str(a.checkpoint),
                    "method": "policy_gradient", "args": {k: str(v) for k, v in vars(a).items()}}, tmp)
        os.replace(tmp, a.out_run / "epochs.pt")
        (a.out_run / "pg_log.json").write_text(json.dumps(
            {"updates": log, "snapshots": [{k: v for k, v in e.items() if k != "state"} for e in epochs],
             "replay_faithful": sum(faithful) / max(len(faithful), 1)}, indent=2))

    for g in range(0, a.stories, a.batch):
        toks, metas = [], []
        for i in range(g, min(g + a.batch, a.stories)):
            rng = random.Random(a.seed * 1_000_003 + i)
            base = story_rows(ds, a.start_row + i * per, n_tok)
            if not base:
                continue
            new, meta = babi_row(base, rng, tok, a.chunks + 1, a.margin, lo, hi,
                                 stale=rng.random() < a.stale, tasks=tuple(a.tasks.split(",")))
            toks.append(new), metas.append(meta)
        if not toks:
            continue
        B = len(toks)
        X = torch.tensor(toks, device=device)
        torch.manual_seed(a.seed + g)
        written.clear()
        with torch.no_grad():
            m = None
            for c in range(a.chunks):
                m = model(input_ids=X[:, c * L:(c + 1) * L], num_steps=num_steps,
                          m_cross_in=m, return_m_cross=True).m_cross
            rows = torch.cat(written, 1)
            start_ids = fit.unroll(ref, rows)[0]
            greedy_ids = fit.unroll(pol, rows)[0]
            faithful.append(float((start_ids.sort(1).values == locate_rows(m[..., :D], rows)).float().mean()))
        ids_s, logp = sample_unroll(pol, rows.repeat_interleave(S, 0), a.tau, gen)
        obj, gain, moved = torch.zeros(B, S), [], []
        for b, meta in enumerate(metas):
            x, y = X[b:b + 1, -L - 1:-1], X[b:b + 1, -L:]
            z = m[b:b + 1, :, D:] if buf.carries_latent else None
            sets = [start_ids[b], greedy_ids[b]] + [ids_s[b * S + j] for j in range(S)]
            uniq, which = {}, []
            for ids in sets:                                    # score each distinct memory once
                which.append(uniq.setdefault(tuple(ids.sort().values.tolist()), len(uniq)))
            mem = torch.stack([rows[b][torch.tensor(k, device=device)] for k in uniq])
            sa, st = score(x, y, mem, z, meta["answer_len"], L - meta["probe_len"])
            o = sa + a.text_weight * st
            vals = o[torch.tensor(which)]
            obj[b] = vals[2:]
            gain.append(float(vals[0] - vals[1]))               # > 0: greedy beats the start
            moved.append(len(set(start_ids[b].tolist()) - set(greedy_ids[b].tolist())))
        adv = advantages(obj).flatten().to(device)
        loss = -(adv * logp).mean()
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(learn.values(), 1.0)
        opt.step()
        upd += 1
        rec = {"update": upd, "greedy_gain": sum(gain) / B, "moved": sum(moved) / B,
               "draw_obj_sd": float(obj.std(1).mean()), "start_w": learn["keep_net.start"].tolist()
               if "keep_net.start" in learn else None}
        log.append(rec), window.append(rec)
        if upd % 10 == 0:
            print(f"[update {upd}, {g + B}/{a.stories} stories, {time.time() - t0:.0f}s] greedy vs start "
                  f"{sum(r['greedy_gain'] for r in window[-10:]) / len(window[-10:]):+.4f} nats, "
                  f"{rec['moved']:.1f} rows moved, draws sd {rec['draw_obj_sd']:.3f}", flush=True)
        stop = a.max_minutes and (time.time() - t0) / 60 > a.max_minutes
        if upd % a.save_every == 0 or stop:
            epochs.append({"epoch": len(epochs), "update": upd,
                           "pred": sum(r["greedy_gain"] for r in window) / len(window),
                           "moved": sum(r["moved"] for r in window) / len(window), "state": snap()})
            window = []
            save()
            print(f"snapshot {len(epochs) - 1} at update {upd}: in-sample gain {epochs[-1]['pred']:+.4f}, "
                  f"{epochs[-1]['moved']:.1f} rows moved", flush=True)
        if stop:
            print(f"stopping at --max_minutes {a.max_minutes}")
            break
    if window:
        epochs.append({"epoch": len(epochs), "update": upd,
                       "pred": sum(r["greedy_gain"] for r in window) / len(window),
                       "moved": sum(r["moved"] for r in window) / len(window), "state": snap()})
    save()
    f = sum(faithful) / max(len(faithful), 1)
    print(f"wrote {a.out_run / 'epochs.pt'} ({len(epochs)} snapshots, {upd} updates); "
          f"the start replayed over recorded writes holds {f:.3f} of the rows the chain held")
    if f < 0.9:
        raise SystemExit("replaying the start does not reproduce the chain: the tuning saw another policy")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
