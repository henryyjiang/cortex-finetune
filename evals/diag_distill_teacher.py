"""Is the L2 teacher BETTER than the student?  The check before any distill re-run.

babi_distill (2026-12-02) broke: training CE +0.33 from update ~100, held-out
PG-19 +0.342 [0.330, 0.355] vs babi.  Its teacher read ALL of chunk g-1 (1,024
tokens + carry), past the retrofit's 1,024-token training window, where real
context costs the base -0.98 nats.  Nobody measured the teacher's own CE.  This
does, at the branch weights the limb starts from (pm-v2capwarm-long@44558), on
the pack the KL trains on, for every teacher the re-run could use:

  carry 'prev' = the carry that ENTERED chunk g-1 (the original L2)
  carry 'cur'  = the student's own carry (teacher = student + the slice)
  k            = the LAST k tokens of chunk g-1, verbatim (recipe_utils.distill_prev_slice)

Per row: CE over chunks 2..N of the student (carry only) and of each teacher;
gap = CE_student - CE_teacher (positive = the teacher knows more).  Also
KL(teacher || student), the quantity the limb trains on.

DECISION (pre-registered 2026-12-04, before any run): among k in {128, 256,
512} x {prev, cur}, take the largest mean gap.  PASS if it is >= MARGIN (0.03
nats) AND its 95% CI is above 0.  Then decision.json names that (k, carry) and
pm_limbs reads it.  Exit 0 = pass, 3 = NOT passed (the decision, not a crash:
the dependent limb never starts), 2 = the instrument failed its sanity check.

SANITY: ('cur', k=0) is the student's own forward minus its summary-slot
write, so its gap is pure noise from the initial latent state (drawn over the
whole sequence, slots included; with std 0 it is exact, tests/test_distill.py).
|mean gap| must stay under SANITY_TOL.  Also printed: ('prev', 512) is the
original teacher, whose KL should sit near the limb's update-1 distill_kl
(1.01; the limb drew T from its Poisson schedule, this uses a fixed T).

  python evals/diag_distill_teacher.py --model_name ckpts/olmo-retrofit-cortex \\
      --checkpoint cortex-pm/pm-v2capwarm-long/checkpoint_44558 $SETS \\
      --data data/pg19fw50_babi_train_len4096 --T 8 --out_dir <dir>
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from datetime import datetime

import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model_utils import load_checkpoint, parse_config_overrides, to_num_steps, _unwrap  # noqa: E402
from recipe_utils import TEACHER_DETAILS, distill_prev_slice, distill_teacher_logprobs  # noqa: E402

KS = (0, 128, 256, 512)
CARRIES = ("prev", "cur")
MARGIN = 0.03
SANITY_TOL = 0.005


def ce_kl(t_logp, s_logp, y):
    """Token-summed CE of teacher and student on labels y (-100 = unscored), and
    the token-summed KL(teacher || student); [1, S, V] log-probs, y [1, S]."""
    m = y[0] != -100
    yy = y[0][m]
    t, s = t_logp[0][m], s_logp[0][m]
    ce_t = -t.gather(-1, yy[:, None]).sum()
    ce_s = -s.gather(-1, yy[:, None]).sum()
    kl = (t.exp() * (t - s)).sum()
    return float(ce_t), float(ce_s), float(kl), int(m.sum())


def ci(xs):
    n = len(xs)
    mu = sum(xs) / n
    sd = math.sqrt(sum((x - mu) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    h = 1.96 * sd / math.sqrt(n)
    return mu, mu - h, mu + h


def decide(summary: dict, margin: float = MARGIN) -> dict:
    """The pre-registered rule over summary[(carry, k)] = {gap, lo, hi, ...}."""
    cands = [(c, k) for c in CARRIES for k in KS if k > 0]
    c, k = max(cands, key=lambda ck: summary[f"{ck[0]}_{ck[1]}"]["gap"])
    best = summary[f"{c}_{k}"]
    return {"pass": bool(best["gap"] >= margin and best["lo"] > 0),
            "distill_teacher_carry": c, "distill_prev_tokens": k,
            "gap": best["gap"], "ci": [best["lo"], best["hi"]], "kl": best["kl"],
            "margin": margin}


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--model_name", required=True)
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--data", required=True, help="the pack the limb trains on")
    p.add_argument("--n_chunks", type=int, default=8)
    p.add_argument("--T", type=int, default=8)
    p.add_argument("--max_examples", type=int, default=200)
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--dtype", default="float32")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE")
    p.add_argument("--out_dir", required=True)
    args = p.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, _ = load_checkpoint(args.checkpoint, args.model_name, None, getattr(torch, args.dtype),
                               device, config_overrides=parse_config_overrides(args.set) or None)
    model.eval()
    if getattr(getattr(_unwrap(model), "cortex", None), "prefix", None) is None:
        print("FAILED: no prefix buffer on this checkpoint")
        return 2
    from transformers import AutoTokenizer
    eos = AutoTokenizer.from_pretrained(args.model_name).eos_token_id   # train.py's eos_from_tokens
    num_steps = to_num_steps(args.T)

    from datasets import load_from_disk
    ds = load_from_disk(args.data)
    n = min(args.max_examples, len(ds))
    rows = sorted({round(i * (len(ds) - 1) / max(n - 1, 1)) for i in range(n)})   # spread over the pack

    cells = [f"{c}_{k}" for c in CARRIES for k in KS]
    per_row = {c: {"ce_t": [], "ce_s": [], "kl": []} for c in cells}
    for ri, r in enumerate(rows):
        ids = torch.tensor(ds[r]["input_ids"], dtype=torch.long)
        am = torch.tensor(ds[r]["attention_mask"], dtype=torch.bool) if "attention_mask" in ds.column_names \
            else torch.ones_like(ids, dtype=torch.bool)
        x = ids[:-1]
        y = torch.where(am[1:], ids[1:], torch.full_like(ids[1:], -100))   # train.py's labels
        xs = [c[None].to(device) for c in torch.chunk(x, args.n_chunks)]
        ys = [c[None].to(device) for c in torch.chunk(y, args.n_chunks)]
        acc = {c: [0.0, 0.0, 0.0, 0] for c in cells}
        m_cross, m_prev = None, None
        for g, (xc, yc) in enumerate(zip(xs, ys)):
            seed = args.seed + 1000 * r + g        # one draw per (row, chunk), every pass
            teach = {}
            if g and int((yc != -100).sum()):
                for c in CARRIES:                  # teachers first, as in train.py
                    for k in KS:
                        torch.manual_seed(seed)
                        teach[f"{c}_{k}"] = distill_teacher_logprobs(
                            model, distill_prev_slice(xs[g - 1], k), xc,
                            m_prev if c == "prev" else m_cross, num_steps, eos)
            torch.manual_seed(seed)
            with torch.no_grad():
                out = model(xc, num_steps=num_steps, m_cross_in=m_cross, return_m_cross=True,
                            eos_mask=(xc == eos), output_details=TEACHER_DETAILS)
            s_logp = out["logits"].float().log_softmax(-1)
            for c, t_logp in teach.items():
                a = ce_kl(t_logp, s_logp, yc)
                acc[c] = [u + v for u, v in zip(acc[c], a)]
            m_prev, m_cross = m_cross, out["m_cross"]
        if acc[cells[0]][3] == 0:
            continue
        for c in cells:
            ce_t, ce_s, kl, ntok = acc[c]
            per_row[c]["ce_t"].append(ce_t / ntok)
            per_row[c]["ce_s"].append(ce_s / ntok)
            per_row[c]["kl"].append(kl / ntok)
        if (ri + 1) % 20 == 0:
            print(f"  {ri + 1}/{len(rows)} rows", flush=True)

    summary = {}
    for c in cells:
        gaps = [s - t for s, t in zip(per_row[c]["ce_s"], per_row[c]["ce_t"])]
        g, lo, hi = ci(gaps)
        summary[c] = {"gap": g, "lo": lo, "hi": hi, "ce_teacher": ci(per_row[c]["ce_t"])[0],
                      "ce_student": ci(per_row[c]["ce_s"])[0], "kl": ci(per_row[c]["kl"])[0],
                      "n": len(gaps)}

    print("\n" + "=" * 78)
    print(f"L2 teacher vs carry-only student, chunks 2..{args.n_chunks}, T {args.T}, "
          f"{summary[cells[0]]['n']} rows of {args.data}")
    print("gap = CE(student) - CE(teacher), + = the teacher knows more; KL = KL(teacher||student)")
    print("=" * 78)
    print(f"  {'carry':5s} {'k':>4s}   {'CE teacher':>10s} {'CE student':>10s}   {'gap':>8s}  95% CI              KL")
    for c in cells:
        s = summary[c]
        car, k = c.split("_")
        print(f"  {car:5s} {k:>4s}   {s['ce_teacher']:10.4f} {s['ce_student']:10.4f}   "
              f"{s['gap']:+8.4f}  [{s['lo']:+.4f}, {s['hi']:+.4f}]  {s['kl']:.4f}")
    print(f"  ('prev', 512) is the original teacher: limb update-1 distill_kl was 1.01")

    sane = abs(summary["cur_0"]["gap"]) < SANITY_TOL
    dec = decide(summary)
    dec.update(sanity_cur0_gap=summary["cur_0"]["gap"], sanity_ok=sane, sanity_tol=SANITY_TOL,
               kl_floor_cur0=summary["cur_0"]["kl"])
    os.makedirs(args.out_dir, exist_ok=True)
    with open(os.path.join(args.out_dir, "results.json"), "w") as f:
        json.dump({"when": datetime.now().isoformat(timespec="seconds"), "args": vars(args),
                   "rows": rows, "summary": summary, "per_row": per_row, "decision": dec}, f, indent=1)
    with open(os.path.join(args.out_dir, "decision.json"), "w") as f:
        json.dump(dec, f, indent=1)
    print(f"\n  KL floor ('cur', 0: the student vs itself, initial-state noise only): {dec['kl_floor_cur0']:.4f}")
    if not sane:
        print(f"  INSTRUMENT FAILED: ('cur', 0) gap {summary['cur_0']['gap']:+.4f} is not noise "
              f"(|gap| >= {SANITY_TOL}).  No decision; nothing downstream should run.")
        return 2
    verdict = "PASS" if dec["pass"] else "NOT PASSED"
    print(f"  DECISION: {verdict}.  Best teacher ('{dec['distill_teacher_carry']}', k "
          f"{dec['distill_prev_tokens']}): gap {dec['gap']:+.4f} [{dec['ci'][0]:+.4f}, {dec['ci'][1]:+.4f}] "
          f"vs margin {MARGIN}")
    if not dec["pass"]:
        print("  Exit 3 is this decision, not a crash: no teacher this base can supply beats the "
              "carry by the margin, so the distill re-run does not start.")
    print(f"  wrote {args.out_dir}/decision.json")
    return 0 if dec["pass"] else 3


if __name__ == "__main__":
    sys.exit(main())
