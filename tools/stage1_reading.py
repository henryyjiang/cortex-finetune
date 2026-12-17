"""Stage 1 of the 2026-12-09 long-term plan: the PRE-REGISTERED reading.

Written and pushed before any of these results existed.  Three questions:

  Q1  rowdrop from babi (pm-babi_rowdrop-fb10 / -fb20) vs its p = 0 twin
      (pm-babi-fb, same branch, cursor, seed): does dropout on an EXISTING read
      let a far fact be read from the few rows that survive?   (plan problem 1a)
  Q2  pm-babi-fb@48558 vs pm-babi@46558, its own start: does 2,000 more updates
      raise the read ceiling, and does the far read erode?   (problems 2, 3)
  Q3  babi's horizon: does Z still matter further back than E?   (problem 5)

Q1/Q2 read the RESTORE=1 read-outs (restore/items.jsonl).  R is the read probe's
ratio of means, [donor - X] / [donor - fact in window] (read_probe.read_recovery);
two models are compared on the SAME qa1 items, bootstrapped jointly.

  Q1  guard   R_16 at d = 1 >= GUARD_KEEP x the twin's, else READ LOST (fb's p50
              lost the whole read: R 0 at every K)
      verdict own R at d 5-8, drop - twin: CI above 0 HELPS, below 0 HURTS,
              else NO CHANGE.  Reported: R_4/R_16 at 9+ (the quorum, clean band)
  Q2  ceiling R_16 over all distances, fb - start: CI above 0 RISES (the plan's
              target is 0.7), below 0 FALLS, else FLAT
      erosion own R at d 5-8, fb - start: CI below 0 ERODES, above 0 IMPROVES,
              else HOLDS
  Stage 2 fix 1a (fewer-row read) if any rowdrop limb passes the guard and
          HELPS; otherwise fix 1b (whole-chunk eviction).

Q3 reads HORIZON=1 (horizon_e/, horizon_z/ results.json, per-row deltas).  Rows
in --pads are dropped (EOS-padded PG-19 rows score 2-7 nats on cortex limbs).
Far share H_c = sum_{d 5-7} I_c(d) / sum_{d 1-7} I_c(d), means over rows, rows
bootstrapped jointly for both channels.  H_Z - H_E: CI above 0 Z OUTLASTS E,
below 0 E OUTLASTS Z, else SAME HORIZON.  A channel whose total I is <= 0 is
UNREAD and gets no verdict.

  python tools/stage1_reading.py \
      --start eval_results/pm/limbs/pm-babi/restore \
      --twin eval_results/pm/limbs/pm-babi-fb/restore \
      --drop eval_results/pm/limbs/pm-babi_rowdrop-fb10/restore \
             eval_results/pm/limbs/pm-babi_rowdrop-fb20/restore \
      --horizon eval_results/pm/limbs/pm-babi \
      --pads ../local_probes/pg19_pad_rows.json

STAGE 2 (2026-12-11, written before any of its results; fix 1b was dropped:
a 4-chunk buffer is useless).  Two limbs from pm-babi@46558 to 48558, each
read against the same twin, pm-babi-fb:

  Q4  WRITE_W=4 (pm-babi-fbw4): each chunk written as 4 rows, so the 64-slot
      buffer holds 16 chunks instead of 4.  RESTORE=1 read-outs.
      guard   its whole fact chunk at d = 1, R_4, >= GUARD_KEEP x the twin's
              R_16, else READ LOST (4 rows could not hold the chunk)
      verdict own R at d 5-8, w4 - twin: HELPS / HURTS / NO CHANGE
      reported: R_4 at d = 1 on both (4 rows written as 4 vs 4 of 16 rows)
  Q5  WRITE_LOCAL (pm-babi-fblocal): 12 of the 16 slots see one quarter of
      the chunk each (3 per quarter), 4 see all of it.  ANATOMY=1 read-outs,
      the twin's being the measurement run first.
      guard   R_16 at d = 1 >= GUARD_KEEP x the twin's, else READ LOST
      coverage  R with only the fact's own quarter's 3 rows back minus R with
              the opposite quarter's 3 rows, paired over items: CI above 0
              LOCAL, below 0 INVERTED, else NOT LOCAL.  The twin's same
              difference is the baseline (its "quarters" are arbitrary slots)
      far     own R at d 5-8, local - twin: HELPS / HURTS / NO CHANGE
      reported: own-quarter R / all-rows R (how much of the chunk 3 rows carry)

  python tools/stage1_reading.py \
      --twin eval_results/pm/limbs/pm-babi-fb/restore \
      --w4 eval_results/pm/limbs/pm-babi-fbw4/restore \
      --twin_anatomy eval_results/pm/limbs/pm-babi-fb/anatomy \
      --local eval_results/pm/limbs/pm-babi-fblocal/anatomy

Q6 (2026-12-13, written before any of its results).  Q4 and Q5 lost the read.
Re-reading the twin's anatomy items showed why: its read runs on slots 3-5
(those 3 rows restored alone give R 0.37 of all 16 rows' 0.43, at every
distance), so a far fact is lost when THOSE rows are evicted.  Q6 asks, on
pm-babi-fb@48558 with zero updates (RETAIN=1 read-out), whether a buffer that
evicts the other rows first would keep far facts.  Per slot SET, on the same
items:

  guard     R_retain at d = 1 >= GUARD_KEEP x R_own at d = 1, else BROKEN (the
            newest chunk is kept whole, so the rebuilt carry itself moved the read)
  far       R_retain - R_own at d 5-8, paired: CI above 0 HELPS, below 0
            HURTS, else NO CHANGE.  9+ the same, reported (a SET reaches
            (64 - 16) / |SET| older chunks, so 9+ is partly out of reach)
  verdict   PASS = guard, far HELPS and R_retain(5-8) >= RETAIN_TARGET;
            HELPS, UNDER TARGET; NO CHANGE; HURTS; BROKEN
  near      R_retain - R_own at d 2-4, reported: what dropping the recent
            chunks' other rows costs
  stale     R_retain - R_own at d 5-8 on the items whose retained carry holds
            an earlier move of the same person the natural carry had lost,
            reported (the read is age-blind: kept old facts can out-vote)
  crowding  the SET restored alone into the fact chunk: share = R_set / R_full.
            share(fact chunk holds >= 2 parsed facts) - share(1 fact), each
            bucket bootstrapped on its own: CI below 0 CROWDED (the few content
            slots hold less of a busier chunk), else NOT CROWDED; n/a under
            CROWD_MIN_N items a bucket
  next      a PASS set -> a buffer limb that keeps that many rows per old
            chunk (its own pre-registration).  CROWDED on the set that passes
            -> that limb must also give the write MORE long-lived slots than
            the 2-3 the read uses today, so content can spread, not just keep
            today's.  No PASS -> keeping content rows does not bring far facts
            back at zero updates; read the stale line before anything else.

  python tools/stage1_reading.py --retain eval_results/pm/limbs/pm-babi-fb/retain

Q7 (2026-12-14, written before any of its results).  Q6 passed with the
content slots GIVEN ({3,4,5} kept from every older chunk: R 5-8 0.151 ->
0.308).  A buffer cannot be told them (another run uses slot 9), so Q7 asks
whether a rule FINDS them, same checkpoint, zero updates (KEEPRULES=1
read-out).  Each older chunk keeps its own top-3 rows by: read (attention its
rows drew from the next chunk's tokens), novel (how far each slot moved from
the previous chunk), random (baseline).  3,4,5 is the reference.  Fixed
before the run: the anatomy data already shows ranking by write attention on
the chunk's tokens picks slots 0/1/4, never 3 and 5 together, so that rule is
not run.

  Q7a, per rule:
  repro     the reference must reproduce Q6: |R_ref(5-8) - 0.308| <= REPRO_TOL,
            else every Q7a verdict is marked NOT COMPARABLE
  guard     R_rule(d = 1) >= GUARD_KEEP x R_own(d = 1), else BROKEN
  verdict   PASS = guard, R_rule - R_random at d 5-8 paired CI above 0, and
            R_rule(5-8) >= REF_SHARE x R_ref(5-8); BEATS RANDOM, UNDER REF;
            NO BETTER THAN RANDOM
  reported  retain - own at 5-8 / 9+ / 2-4; the rule's 3 rows of the fact
            chunk restored alone (group) vs 3,4,5 alone; the share of fact
            chunks whose picks hold both 3 and 5; the slot share of all picks
  next      both read and novel PASS -> the limb takes read only if read -
            novel at 5-8 has its CI above 0 (else novel: no attention capture
            in the buffer).  One PASS -> that rule.  No PASS -> which rows to
            keep has to be LEARNED (a trained keep score), not read off.

  Q7b, stale facts (pair_similarity on the raw E writes, mean over slots
  SIM_SLOTS = 3,4,5, the twin's measured content slots; chunks naming the
  fact's room left out): items with >= 1 older same-person move ('conflict')
  and >= 1 older other-person move ('distract'), at least PAIR_MIN_N of them.
  effect    per item mean sim(conflict) - mean sim(distract), bootstrap CI
  top-1     share of items whose MOST similar older chunk (conflict, distract
            or no-fact) is a conflict chunk, vs chance (n_conflict / n_older)
            and vs recency (the nearest older chunk is a conflict chunk)
  verdict   OVERWRITE VIABLE = effect CI above 0 and top-1 >= max(0.5, 2 x
            chance); SAME PERSON CLOSER, TOO WEAK = effect CI above 0 only;
            NO PERSON SIGNAL otherwise.  top-1 within 0.05 of recency is
            flagged: the similarity may be recency, not person.
  next      VIABLE -> a buffer rule 'a new content row replaces its most
            similar old one' (its own pre-registration).  Otherwise the read
            has to learn which fact is newer (an age signal), trained.

  python tools/stage1_reading.py --keeprules eval_results/pm/limbs/pm-babi-fb/keeprules

Q8 (2026-12-14, written before any of its results; plan problem 4, transfer).
Phase 1 read transfer off qa3 and LongMemEval, and both are floors (qa3 below
chance in every arm, LME ~7% in both), so "no transfer" was never measured.
TRANSFER=1 read-out, run on babi-fb@48558 and on v2capwarm@40146 (no bAbI
training yet): the limb's pack was qa1/qa2 only, so qa3-qa10 are held out.
Every number is the candidate-normalised gold NLL of a record,
  L = -log( p(gold) / sum over the cell's candidates p(c) )   (nats; chance log|C|)
which a carry that shifts every candidate alike cannot move.

  in view   0k, the whole story in one 512 window (records with no priming
            chunk; at least FIT_MIN of them), fb: story effect S = L(no story)
            - L(story), paired.  A held-out task is USABLE when S has its CI
            above 0: the model reads that task when it can see it.
  gain      1k-8k, G = L(no_carry) - L(carry) per item, same weights, same
            final window (8 x 512).  Pooled = the mean of per-task means (each
            task weighs the same), normal CI, items independent within task.
  control   fb's pooled G on qa1 qa2 (trained) must have its CI above 0, else
            INSTRUMENT FAILS: the carry shows no gain here even where it trained.
  verdict   no usable held-out task -> NO USABLE TASK.  fb's pooled G on the
            usable held-out tasks: CI above 0 and G_fb - G_v2 (same items)
            CI above 0 -> TRANSFER (LEARNED); CI above 0 only -> TRANSFER
            (ALREADY THERE: the carry helps them no more than before bAbI);
            CI below 0 -> CARRY HURTS; else NO TRANSFER.  A transfer is marked
            WEAK when the held-out share (mean of G_t / S_t) is under
            WEAK_SHARE x the trained share.  Without the v2 dir the learned
            test is n/a and the verdict says so.
  reported  per task: n fit, S, rank top-1 in view vs chance, G and top-1
            carry - no_carry for fb and v2, G_fb - G_v2, G/S; pooled held-out G
            per length.
  next      LEARNED -> problem 4 was the measurement: report the held-out tasks.
            ALREADY THERE -> the carry reads tasks it never trained on, and bAbI
            training added only to qa1/qa2.  NO TRANSFER / HURTS -> the read
            learned the qa1/qa2 format: a mixed memory-task limb with a held-out
            family (its own pre-registration).  NO USABLE TASK -> tasks this
            model can do in view first (synthetic key-value recall).

  python tools/stage1_reading.py --transfer eval_results/pm/limbs/pm-babi-fb/transfer \\
      --transfer_ref eval_results/pm/limbs/pm-v2capwarm/transfer

Q9 / Q10 (2026-12-15, written before any of their results; plan stage 2).
Q7a passed novel:3 at question time only: the carry was rebuilt once, from
the natural chain's writes.  v2_keep_novel puts the same rule INSIDE the
buffer, so it shapes the carry every chunk reads and so every later write.
Zero updates on pm-babi-fb@48558, NOVEL=1 read-outs.  Items pair by id with
fb's natural-buffer run (keeprules/, the same 800 qa1 items; its own carry:
R d1 0.478, 5-8 0.151).

  Q9  novel/ vs fb's own carry
  instrument  mean E fact rows held at 9+ must exceed fb's by INSTR_ROWS, else
              RULE NOT APPLIED (the --set never reached the buffer)
  guard       R_novel(d = 1) >= GUARD_KEEP x R_fb(d = 1), else BROKEN
  verdict     own R at d 5-8, novel - fb paired: CI above 0 and R_novel(5-8)
              >= REF_SHARE x Q7_NOVEL (0.262, Q7a's novel:3) -> WORKS IN CHAIN;
              CI above 0 only -> HELPS, UNDER PROBE; CI below 0 HURTS; else
              NO CHANGE
  reported    9+ and 2-4 differences; the 5-8 difference split by whether the
              novel carry holds an earlier move of the same person
              (conflict_own), Q6/Q7's post-hoc split, now named in advance:
              retention alone is expected to gain only on the clean items
  Q10 novel_age/ vs novel/ (carry_age_pos: E rows at their chunk age)
  instrument  own NLL must differ from novel's on >= half the items, else AGE
              NOT APPLIED
  guard       R_age(d = 1) >= GUARD_KEEP x R_novel(d = 1), else AGE BREAKS THE
              READ (the stage-2 rule: a change must keep the read at its branch
              point before it trains)
  reported    5-8 / 9+ / 2-4 differences and the conflict / clean split.  No
              gain is expected with zero updates: the read never saw an age.
  next        Q9 WORKS IN CHAIN or HELPS, UNDER PROBE and Q10's guard holds ->
              train three limbs from fb@48558 on data/pg19fw50_babifar_train_len4096,
              same seed and cursor: the natural twin, novel, novel + age (each
              read pre-registered before it lands).  Q9 helps, Q10 breaks ->
              twin + novel only; the age code needs a gentler form first.
              Q9 NO CHANGE / HURTS / BROKEN -> the rule does not survive its
              own feedback: the keep score has to be learned.

  python tools/stage1_reading.py --fb eval_results/pm/limbs/pm-babi-fb/keeprules \\
      --novel eval_results/pm/limbs/pm-babi-fb/novel \\
      --novel_age eval_results/pm/limbs/pm-babi-fb/novel_age

Q11 (2026-12-17, written before any of its results; plan step 5).  Q9 WORKS IN
CHAIN, Q10 USABLE.  Three limbs, 2,000 updates each from pm-babi-fb@48558 on
data/pg19fw50_babifar_train_len4096 (half the stories >= 5 chunks back, 3 in 4
qa1 rows with an earlier move of the asked person), seed 75, the same rows in
the same order: -far (natural buffer, the twin), -farnovel (v2_keep_novel 3),
-farage (+ carry_age_pos).  FAR=1 read-outs at 50558: the 800 qa1 items, by id
with fb's keeprules/ (fb@48558, own carry) and novel/ (zero-update novelty).

  Q11a  twin vs fb@48558: far-weighted training alone
        guard R_twin(d = 1) >= GUARD_KEEP x R_fb(d = 1), else READ LOST;
        own R 5-8 paired -> IMPROVES / ERODES / HOLDS
  Q11b  novel vs twin
        instrument  E fact rows held at 9+ exceed the twin's by INSTR_ROWS,
                    else RULE NOT APPLIED
        guard       R_novel(d = 1) >= GUARD_KEEP x R_twin(d = 1), else BROKEN
        verdict     own R 5-8 novel - twin: CI above 0 and R_novel(5-8) >=
                    RETAIN_TARGET (0.30) -> RETENTION WORKS; CI above 0 only ->
                    HELPS, UNDER TARGET; CI below 0 HURTS; else NO CHANGE
        reported    9+ and 2-4; trained - zero-update novel at 5-8 (did
                    training keep the rule's gain: IMPROVES / ERODES / HOLDS)
  Q11c  age vs novel
        instrument  own NLL differs on >= half the items, else AGE NOT APPLIED
        guard       R_age(d = 1) >= GUARD_KEEP x R_novel(d = 1), else AGE
                    BREAKS THE READ
        verdict     items whose carry holds an earlier move of the same person
                    (conflict_own), d 5-8 and 9+ pooled: age - novel CI above 0
                    -> AGE RESOLVES STALE; below 0 AGE HURTS STALE; else NO AGE
                    EFFECT.  Clean items (same bands) with CI below 0 add
                    ", COSTS CLEAN".
  Q11d  text cost: paired training loss over the last 1,000 updates (49559-
        50558), from the limb logs (train.py's per-update line; the same rows
        per update, so it pairs; 4,096 text tokens per row dominate the one
        answer): novel - twin and age - twin, mean and normal CI over updates.
        CI above TEXT_BAR (+0.01 nats, plan problem 6) -> COST, else WITHIN BAR.
  next  Q11b RETENTION WORKS / HELPS with its guard -> novelty keep goes into
        the gate limb, with age if Q11c AGE RESOLVES STALE; Q11b NO CHANGE /
        HURTS -> the zero-update gain did not survive training: a learned keep
        score.  A COST on the winner is reported as memory's cost (or carry
        dropout, problem 6).

  python tools/stage1_reading.py --fb eval_results/pm/limbs/pm-babi-fb/keeprules \\
      --novel eval_results/pm/limbs/pm-babi-fb/novel \\
      --far_twin eval_results/pm/limbs/pm-babi-far/far \\
      --far_novel eval_results/pm/limbs/pm-babi-farnovel/far \\
      --far_age eval_results/pm/limbs/pm-babi-farage/far \\
      --log_twin logs/Report-<twin>_9.out --log_novel ... --log_age ...

Q12 (2026-12-17, written before any of its results; plan problem 4).  Henry
held out the possession family.  -mix trains like -far (same branch point,
seed, PG-19 rows, far / stale draws: pack seed 77) but its stories are qa1 qa2
qa4 qa6 qa9 qa10 (data/pg19fw50_babimix_train_len4096); qa3 qa5 qa7 qa8 are
never generated.  TRANSFER=1 read-outs on -mix and -far at 50558.  Q8's lesson:
the candidate-normalised G moved on a confidently wrong model without recall,
so the metric is calibration-free: T = top-1(carry) - top-1(no carry) per item;
SPEC = the gold's change in candidate log-share minus the mean non-gold's
(reported).  Pooled = mean of per-task means, items paired by id, normal CI.

  instrument  on qa4 qa6 qa9 qa10, mix - twin pooled: in-view top-1 (0k, the
              rows that fit) OR carry T at 1k-8k with CI above 0 (the twin may
              already be near ceiling in view), else MIX NOT LEARNED (no read)
  verdict     held out qa5 qa8 (named now, not re-derived from in view):
              T mix - twin pooled: CI above 0 -> BROADER HELPS TRANSFER; CI
              below 0 -> BROADER HURTS TRANSFER; else NO TRANSFER GAIN
  reported    per task T (both models) and mix - twin; SPEC; qa8 with the
              answer outside the final window (top-1 with carry); qa1 qa2 T
              mix - twin (the mix sees them on a third of its rows); the new
              tasks' T; held-out T by length
  next        HELPS -> the gate limb trains on the mix; NO GAIN / HURTS ->
              transfer is bounded by retention (Q8: it fades with length), not
              task variety: keep qa1/qa2 and revisit in stage 3 on the step-5
              winner; MIX NOT LEARNED -> a longer mix limb first.

  python tools/stage1_reading.py --mix eval_results/pm/limbs/pm-babi-mix/transfer \\
      --mix_twin eval_results/pm/limbs/pm-babi-far/transfer
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import random

GUARD_KEEP = 0.8
RETAIN_TARGET = 0.30     # Q6: R at d 5-8 (the twin's slots 3-5 restored alone: 0.40)
CROWD_MIN_N = 30         # Q6: items per fact-count bucket for a crowding verdict
REF, Q6_R_REF, REPRO_TOL = "3,4,5", 0.308, 0.02   # Q7a: the reference must reproduce Q6
REF_SHARE = 0.8          # Q7a: a rule must reach this share of the reference's R 5-8
RANDOM = "random:3"
SIM_SLOTS, PAIR_MIN_N = (3, 4, 5), 30             # Q7b
TRAINED, HELD = ("qa1", "qa2"), tuple(f"qa{i}" for i in range(3, 11))   # Q8
LENGTHS, FIT_MIN, WEAK_SHARE = ("1k", "2k", "4k", "8k"), 30, 0.5
FAR, NEAR = range(5, 8), range(1, 8)
Q7_NOVEL, INSTR_ROWS = 0.262, 0.5                 # Q9
TEXT_BAR, TEXT_UPD = 0.01, range(49559, 50559)    # Q11d: last 1,000 updates
MIX_TASKS, MIX_HELD = ("qa4", "qa6", "qa9", "qa10"), ("qa5", "qa8")   # Q12
N_BOOT, SEED = 2000, 0


def band(d: int) -> str:
    return "1" if d <= 1 else "2-4" if d <= 4 else "5-8" if d <= 8 else "9+"


def load_items(path: str) -> dict:
    """id -> item, kept as read_probe.summarize_restore keeps them."""
    out = {}
    with open(os.path.join(path, "items.jsonl"), encoding="utf-8") as fh:
        for line in fh:
            it = json.loads(line)
            if it.get("swap") and it.get("restore") and it["restore"].get("fiw") is not None:
                out[it["id"]] = it
    return out


def _cols(it, k):
    x = it["own_nll"] if k == "own" else it["restore"]["k"][str(k)]["nll"]
    return it["swap"]["both"]["nll_gold"], x, it["restore"]["fiw"]


def _has(it, k):
    return k == "own" or str(k) in it["restore"]["k"]


def ratio_R(rows) -> float | None:
    """[mean donor - mean x] / [mean donor - mean fiw]; None if nothing to recover."""
    if not rows:
        return None
    n = len(rows)
    d, x, f = (sum(r[i] for r in rows) / n for i in range(3))
    return None if d - f <= 0 else (d - x) / (d - f)


def pick(items: dict, k, b: str) -> list:
    return [i for i, it in items.items() if _has(it, k) and (b == "all" or band(it["distance"]) == b)]


def R(items: dict, k, b: str):
    return ratio_R([_cols(items[i], k) for i in pick(items, k, b)])


def boot_diff(a: list, c: list):
    """R(a) - R(c), rows paired by index, resampled jointly: (point, lo, hi, n)."""
    ra, rb = ratio_R(a), ratio_R(c)
    if ra is None or rb is None:
        return None, None, None, len(a)
    rng, boots = random.Random(SEED), []
    for _ in range(N_BOOT):
        ix = [rng.randrange(len(a)) for _ in a]
        x, y = ratio_R([a[j] for j in ix]), ratio_R([c[j] for j in ix])
        if x is not None and y is not None:
            boots.append(x - y)
    boots.sort()
    if len(boots) < 20:
        return ra - rb, None, None, len(a)
    return ra - rb, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1], len(a)


def paired_diff(A: dict, B: dict, k, b: str, kb=None):
    """R_A(k) - R_B(kb, default k) on the items both hold, resampled jointly."""
    kb = k if kb is None else kb
    ids = sorted(set(pick(A, k, b)) & set(pick(B, kb, b)))
    return boot_diff([_cols(A[i], k) for i in ids], [_cols(B[i], kb) for i in ids])


def _gcols(it, g):
    return it["swap"]["both"]["nll_gold"], it["restore"]["groups"][g]["nll"], it["restore"]["fiw"]


def group_diff(items: dict, a: str, b: str):
    """Within one model: R with group a back - R with group b back."""
    ids = [i for i, it in items.items() if {a, b} <= set(it["restore"].get("groups") or {})]
    return boot_diff([_gcols(items[i], a) for i in ids], [_gcols(items[i], b) for i in ids])


def sign(lo, hi, up: str, down: str, flat: str) -> str:
    if lo is None:
        return "n/a"
    return up if lo > 0 else down if hi < 0 else flat


def q1(drop: dict, twin: dict) -> dict:
    r_d, r_t = R(drop, 16, "1"), R(twin, 16, "1")
    guard = r_d is not None and r_t is not None and r_t > 0 and r_d >= GUARD_KEEP * r_t
    p, lo, hi, n = paired_diff(drop, twin, "own", "5-8")
    q = {name: (lambda a, b: None if a is None or not b else a / b)(R(m, 4, "9+"), R(m, 16, "9+"))
         for name, m in (("drop", drop), ("twin", twin))}
    verdict = "READ LOST" if not guard else sign(lo, hi, "HELPS", "HURTS", "NO CHANGE")
    return {"R16_d1": (r_d, r_t), "guard": guard, "own_5_8_diff": (p, lo, hi, n),
            "quorum_9plus": q, "verdict": verdict}


def q2(fb: dict, start: dict) -> dict:
    c = paired_diff(fb, start, 16, "all")
    e = paired_diff(fb, start, "own", "5-8")
    return {"ceiling": c, "ceiling_verdict": sign(c[1], c[2], "RISES", "FALLS", "FLAT"),
            "R16_all": (R(fb, 16, "all"), R(start, 16, "all")),
            "erosion": e, "erosion_verdict": sign(e[1], e[2], "IMPROVES", "ERODES", "HOLDS")}


def q4(w4: dict, twin: dict) -> dict:
    r_w, r_t = R(w4, 4, "1"), R(twin, 16, "1")
    guard = r_w is not None and r_t is not None and r_t > 0 and r_w >= GUARD_KEEP * r_t
    p, lo, hi, n = paired_diff(w4, twin, "own", "5-8")
    return {"R_full_d1": (r_w, r_t), "guard": guard, "own_5_8_diff": (p, lo, hi, n),
            "R4_d1": (r_w, R(twin, 4, "1")),
            "verdict": "READ LOST" if not guard else sign(lo, hi, "HELPS", "HURTS", "NO CHANGE")}


def q5(local: dict, twin: dict) -> dict:
    r_l, r_t = R(local, 16, "1"), R(twin, 16, "1")
    guard = r_l is not None and r_t is not None and r_t > 0 and r_l >= GUARD_KEEP * r_t
    cov, base = group_diff(local, "own", "other"), group_diff(twin, "own", "other")
    far = paired_diff(local, twin, "own", "5-8")
    ids = [i for i, it in local.items() if "own" in (it["restore"].get("groups") or {})
           and "16" in it["restore"]["k"]]
    r_own = ratio_R([_gcols(local[i], "own") for i in ids])
    r_all = ratio_R([_cols(local[i], 16) for i in ids])
    return {"R16_d1": (r_l, r_t), "guard": guard, "coverage": cov, "coverage_twin": base,
            "coverage_verdict": sign(cov[1], cov[2], "LOCAL", "INVERTED", "NOT LOCAL"),
            "own_share": None if r_own is None or not r_all else r_own / r_all,
            "own_5_8_diff": far,
            "verdict": "READ LOST" if not guard else sign(far[1], far[2], "HELPS", "HURTS", "NO CHANGE")}


def _rcols(it, n):
    return it["swap"]["both"]["nll_gold"], it["restore"]["retain"][n]["nll"], it["restore"]["fiw"]


def retain_diff(items: dict, n: str, b: str, sel=lambda it: True):
    """Within one model: R with SET n's retained carry - R with the own carry."""
    ids = [i for i, it in items.items() if n in (it["restore"].get("retain") or {})
           and band(it["distance"]) == b and sel(it)]
    return boot_diff([_rcols(items[i], n) for i in ids], [_cols(items[i], "own") for i in ids])


def crowding(items: dict, n: str):
    """share(>= 2 facts) - share(1 fact), share = R(SET alone) / R(whole chunk),
    each bucket resampled on its own: (point, lo, hi, (n_busy, n_single))."""
    def rows(pred):
        out = []
        for it in items.values():
            g = (it["restore"].get("groups") or {}).get(f"set:{n}")
            if g is None or not pred(it.get("src_facts", 1)):
                continue
            full = it["restore"]["k"][str(max(int(k) for k in it["restore"]["k"]))]["nll"]
            d, f = it["swap"]["both"]["nll_gold"], it["restore"]["fiw"]
            out.append(((d, g["nll"], f), (d, full, f)))
        return out

    def share(rows):
        a, b = ratio_R([r[0] for r in rows]), ratio_R([r[1] for r in rows])
        return None if a is None or b is None or b <= 0 else a / b
    A, B = rows(lambda k: k >= 2), rows(lambda k: k <= 1)
    sa, sb = share(A), share(B)
    if len(A) < CROWD_MIN_N or len(B) < CROWD_MIN_N or sa is None or sb is None:
        return None, None, None, (len(A), len(B))
    rng, boots = random.Random(SEED), []
    for _ in range(N_BOOT):
        x = share([A[rng.randrange(len(A))] for _ in A])
        y = share([B[rng.randrange(len(B))] for _ in B])
        if x is not None and y is not None:
            boots.append(x - y)
    boots.sort()
    if len(boots) < 20:
        return sa - sb, None, None, (len(A), len(B))
    return sa - sb, boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1], (len(A), len(B))


def q6(items: dict) -> dict:
    names = next((list(it["restore"]["retain"]) for it in items.values()
                  if it["restore"].get("retain")), [])
    out = {}
    for n in names:
        has = {i: it for i, it in items.items() if n in (it["restore"].get("retain") or {})}
        r_ret = ratio_R([_rcols(it, n) for it in has.values() if band(it["distance"]) == "1"])
        r_own = R(has, "own", "1")
        guard = r_ret is not None and r_own is not None and r_own > 0 and r_ret >= GUARD_KEEP * r_own
        far, far9 = retain_diff(items, n, "5-8"), retain_diff(items, n, "9+")
        r_far = ratio_R([_rcols(it, n) for it in has.values() if band(it["distance"]) == "5-8"])
        helps = sign(far[1], far[2], "HELPS", "HURTS", "NO CHANGE")
        if not guard:
            verdict = "BROKEN"
        elif helps != "HELPS":
            verdict = helps
        elif r_far is not None and r_far >= RETAIN_TARGET:
            verdict = "PASS"
        else:
            verdict = "HELPS, UNDER TARGET"
        cr = crowding(items, n)
        out[n] = {"R_d1": (r_ret, r_own), "guard": guard, "R_5_8": r_far,
                  "far": far, "far_verdict": helps,
                  "far_9plus": far9, "far_9plus_verdict": sign(far9[1], far9[2], "HELPS", "HURTS", "NO CHANGE"),
                  "near_2_4": retain_diff(items, n, "2-4"),
                  "stale_5_8": retain_diff(items, n, "5-8", lambda it, n=n: (
                      it["restore"]["retain"][n]["conflict"]
                      and not it["restore"]["retain"][n]["conflict_natural"])),
                  "crowding": cr, "crowding_verdict": "n/a" if cr[1] is None else
                  ("CROWDED" if cr[2] < 0 else "NOT CROWDED"),
                  "verdict": verdict}
    return out


def _has_ret(it, n):
    return n == "own" or n in (it["restore"].get("retain") or {})


def R_ret(items: dict, n: str, b: str):
    """R of retain condition n ('own' = the natural carry) in band b."""
    col = (lambda it: _cols(it, "own")) if n == "own" else (lambda it: _rcols(it, n))
    return ratio_R([col(it) for it in items.values()
                    if _has_ret(it, n) and band(it["distance"]) == b])


def ret_diff(items: dict, a: str, b: str, bnd: str):
    """R_retain(a) - R_retain(b) in band bnd, same items, resampled jointly."""
    col = lambda n, it: _cols(it, "own") if n == "own" else _rcols(it, n)  # noqa: E731
    ids = [i for i, it in items.items() if band(it["distance"]) == bnd
           and _has_ret(it, a) and _has_ret(it, b)]
    return boot_diff([col(a, items[i]) for i in ids], [col(b, items[i]) for i in ids])


def q7a(items: dict) -> dict:
    names = next((list(it["restore"]["retain"]) for it in items.values()
                  if it["restore"].get("retain")), [])
    r_ref = R_ret(items, REF, "5-8") if REF in names else None
    repro = r_ref is not None and abs(r_ref - Q6_R_REF) <= REPRO_TOL
    out = {"R_ref_5_8": r_ref, "repro": repro, "rules": {}}
    none4 = (None, None, None, 0)
    for n in [n for n in names if ":" in n]:
        r1, r_own = R_ret(items, n, "1"), R_ret(items, "own", "1")
        guard = r1 is not None and r_own is not None and r_own > 0 and r1 >= GUARD_KEEP * r_own
        r_far = R_ret(items, n, "5-8")
        vs_rand = ret_diff(items, n, RANDOM, "5-8") if n != RANDOM and RANDOM in names else none4
        beats = vs_rand[1] is not None and vs_rand[1] > 0
        close = r_far is not None and r_ref is not None and r_far >= REF_SHARE * r_ref
        v = ("BROKEN" if not guard else "BASELINE" if n == RANDOM else "PASS" if beats and close
             else "BEATS RANDOM, UNDER REF" if beats else "NO BETTER THAN RANDOM")
        fs = [it["restore"]["retain"][n].get("fact_slots") for it in items.values()
              if _has_ret(it, n) and it["restore"]["retain"][n].get("fact_slots") is not None]
        out["rules"][n] = {
            "R_d1": (r1, r_own), "guard": guard, "R_5_8": r_far, "vs_random": vs_rand,
            "vs_own_5_8": ret_diff(items, n, "own", "5-8"),
            "vs_own_9plus": ret_diff(items, n, "own", "9+"),
            "vs_own_2_4": ret_diff(items, n, "own", "2-4"),
            "group_vs_ref": group_diff(items, f"set:{n}", f"set:{REF}"),
            "fact_both_3_5": sum({3, 5} <= set(s) for s in fs) / len(fs) if fs else None,
            "verdict": v if repro else f"{v} (NOT COMPARABLE: reference did not reproduce Q6)"}
    passed = [n for n, r in out["rules"].items() if r["verdict"] == "PASS"]
    rd = [n for n in passed if n.startswith("read:")]
    nv = [n for n in passed if n.startswith("novel:")]
    if rd and nv:
        d = ret_diff(items, rd[0], nv[0], "5-8")
        out["read_vs_novel"] = d
        out["next"] = f"limb keeps rows by {rd[0] if d[1] is not None and d[1] > 0 else nv[0]}"
    elif passed:
        out["next"] = f"limb keeps rows by {passed[0]}"
    else:
        out["next"] = "no rule found the content rows: the keep score has to be LEARNED"
    return out


def _sim(p) -> float:
    return sum(p["cos"][s] for s in SIM_SLOTS) / len(SIM_SLOTS)


def q7b(items: dict) -> dict:
    rows = []
    for it in items.values():
        ps = [p for p in it.get("pairs") or [] if not p["same_room"]]
        con = [p for p in ps if p["class"] == "conflict"]
        dis = [p for p in ps if p["class"] == "distract"]
        if not con or not dis:
            continue
        best = max(ps, key=_sim)
        near = min(ps, key=lambda p: p["gap"])
        rows.append((sum(map(_sim, con)) / len(con) - sum(map(_sim, dis)) / len(dis),
                     float(best["class"] == "conflict"), len(con) / len(ps),
                     float(near["class"] == "conflict")))
    n = len(rows)
    if n < PAIR_MIN_N:
        return {"n": n, "verdict": f"n/a (under {PAIR_MIN_N} items)"}
    mean = lambda v: sum(v) / len(v)  # noqa: E731
    eff, top1, chance, rec = (mean([r[i] for r in rows]) for i in range(4))
    rng, boots = random.Random(SEED), []
    for _ in range(N_BOOT):
        boots.append(mean([rows[rng.randrange(n)][0] for _ in rows]))
    boots.sort()
    lo, hi = boots[int(0.025 * N_BOOT)], boots[int(0.975 * N_BOOT) - 1]
    closer = lo > 0
    v = ("OVERWRITE VIABLE" if closer and top1 >= max(0.5, 2 * chance)
         else "SAME PERSON CLOSER, TOO WEAK" if closer else "NO PERSON SIGNAL")
    return {"n": n, "effect": (eff, lo, hi), "top1": top1, "chance": chance,
            "recency": rec, "recency_flag": top1 <= rec + 0.05, "verdict": v}


def load_records(path: str) -> dict:
    """id -> record, from every eval_babilong records.jsonl under path."""
    out = {}
    for f in sorted(glob.glob(os.path.join(path, "**", "records.jsonl"), recursive=True)):
        with open(f, encoding="utf-8") as fh:
            for line in fh:
                if line.strip():
                    r = json.loads(line)
                    out[r["id"]] = r
    return out


def _gold(r: dict, key: str):
    c, nll = r.get("candidates") or [], r.get(key)
    g = str(r.get("gold", "")).strip().lower()
    ix = [i for i, x in enumerate(c) if str(x).strip().lower() == g]
    return (ix[0], nll) if ix and nll and len(nll) == len(c) else (None, None)


def cand_L(r: dict, key: str = "cand_nll"):
    """-log of the gold's share of the candidates' probability (nats); None if unscorable."""
    i, nll = _gold(r, key)
    if i is None:
        return None
    m = min(nll)
    return nll[i] - m + math.log(sum(math.exp(m - v) for v in nll))


def top1(r: dict, key: str = "cand_nll"):
    i, nll = _gold(r, key)
    return None if i is None else float(nll[i] == min(nll))


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return sum(xs) / len(xs) if xs else None


def mean_ci(groups: dict):
    """Mean of per-group means, normal 95% CI, items independent within a group: (pt, lo, hi, n)."""
    gs = [g for g in groups.values() if len(g) >= 2]
    if not gs:
        return None, None, None, 0
    mus = [sum(g) / len(g) for g in gs]
    var = sum(sum((x - m) ** 2 for x in g) / (len(g) - 1) / len(g) for g, m in zip(gs, mus))
    mu, h = sum(mus) / len(gs), 1.96 * math.sqrt(var) / len(gs)
    return mu, mu - h, mu + h, sum(len(g) for g in gs)


def inview(recs: dict) -> dict:
    """Per task at 0k, the records whose whole story fit the window: story effect S, top-1."""
    out = {}
    for t in TRAINED + HELD:
        rows = [r for r in recs.values() if r.get("task") == t and r.get("bucket") == "0k"]
        fit = [r for r in rows if r.get("n_prime_chunks") == 0]
        s = [b - a for a, b in ((cand_L(r), cand_L(r, "cand_nll_nocontext")) for r in fit)
             if a is not None and b is not None]
        S = mean_ci({t: s})
        out[t] = {"n": len(rows), "n_fit": len(fit), "S": S,
                  "top1": _mean(top1(r) for r in fit),
                  "chance": _mean(1 / len(r["candidates"]) for r in fit if r.get("candidates")),
                  "usable": len(s) >= FIT_MIN and S[1] is not None and S[1] > 0}
    return out


def gains(carry: dict, nocarry: dict) -> dict:
    """task -> {id: (G, top-1 carry - no_carry, bucket)} at 1k-8k, both conditions scorable."""
    out = {}
    for i, r in carry.items():
        o = nocarry.get(i)
        if o is None or r.get("bucket") not in LENGTHS:
            continue
        a, b = cand_L(r), cand_L(o)
        if a is not None and b is not None:
            out.setdefault(r["task"], {})[i] = (b - a, top1(r) - top1(o), r["bucket"], spec(r, o),
                                                r.get("gold_in_final_window"), top1(r))
    return out


def spec(r: dict, o: dict):
    """Gold's change in candidate log-share (carry - no carry) minus the mean non-gold's."""
    i, c = _gold(r, "cand_nll")
    j, n = _gold(o, "cand_nll")
    if i is None or j is None or len(c) < 2:
        return None
    d = [-(x - y) for x, y in zip(c, n)]   # the log-normaliser cancels in the difference
    return d[i] - (sum(d) - d[i]) / (len(d) - 1)


Q8_NEXT = {
    "TRANSFER (LEARNED)": "problem 4 was the measurement (qa3/LME are floors): report the held-out tasks",
    "TRANSFER (ALREADY THERE)": "the carry reads tasks it never trained on; bAbI training added only to qa1/qa2",
    "NO TRANSFER": "the read learned the qa1/qa2 format: a mixed memory-task limb with a held-out family",
    "CARRY HURTS": "the read learned the qa1/qa2 format: a mixed memory-task limb with a held-out family",
    "NO USABLE TASK": "tasks this model can do in view first (synthetic key-value recall)",
    "INSTRUMENT FAILS": "no carry gain at 1k-8k even on qa1/qa2: transfer cannot be read on BABILong here",
}


def q8(fb: dict, ref: dict | None = None) -> dict:
    """fb / ref: {'inview', 'carry', 'nocarry'} -> load_records dicts (ref = v2capwarm)."""
    iv, gf = inview(fb["inview"]), gains(fb["carry"], fb["nocarry"])
    gr = gains(ref["carry"], ref["nocarry"]) if ref else {}
    ivr = inview(ref["inview"]) if ref else {}
    usable = [t for t in HELD if iv[t]["usable"]]

    def G(g, ts, bucket=None):
        return mean_ci({t: [v[0] for v in g.get(t, {}).values() if bucket in (None, v[2])] for t in ts})

    def learned(ts):
        return mean_ci({t: [v[0] - gr[t][i][0] for i, v in gf.get(t, {}).items() if i in gr.get(t, {})]
                        for t in ts})

    tasks = {}
    for t in TRAINED + HELD:
        g, S = G(gf, [t]), iv[t]["S"][0]
        tasks[t] = {**iv[t], "G_fb": g, "top1_fb": _mean(v[1] for v in gf.get(t, {}).values()),
                    "G_v2": G(gr, [t]) if ref else None,
                    "top1_v2": _mean(v[1] for v in gr.get(t, {}).values()) if ref else None,
                    "fb_minus_v2": learned([t]) if ref else None,
                    "inview_v2": ivr.get(t),
                    "share": g[0] / S if g[0] is not None and S and S > 0 else None}
    trained, held = G(gf, TRAINED), G(gf, usable)
    lrn = learned(usable) if ref and usable else (None, None, None, 0)
    share_tr = _mean(tasks[t]["share"] for t in TRAINED)
    share_held = _mean(tasks[t]["share"] for t in usable)
    if trained[1] is None or trained[1] <= 0:
        v = "INSTRUMENT FAILS"
    elif not usable:
        v = "NO USABLE TASK"
    elif held[1] is None:
        v = "n/a (no carry records for the usable tasks)"
    elif held[1] > 0:
        v = ("TRANSFER (no v2 reference: learned n/a)" if lrn[1] is None
             else "TRANSFER (LEARNED)" if lrn[1] > 0 else "TRANSFER (ALREADY THERE)")
        if share_held is not None and share_tr and share_tr > 0 and share_held < WEAK_SHARE * share_tr:
            v += ", WEAK"
    elif held[2] < 0:
        v = "CARRY HURTS"
    else:
        v = "NO TRANSFER"
    return {"tasks": tasks, "usable": usable, "trained": trained, "held": held, "learned": lrn,
            "trained_v2": G(gr, TRAINED) if ref else None,
            "trained_learned": learned(TRAINED) if ref else None,
            "share_trained": share_tr, "share_held": share_held,
            "by_length": {L: G(gf, usable, L) for L in LENGTHS},
            "verdict": v, "next": next((n for k, n in Q8_NEXT.items() if v.startswith(k)), "")}


def own_diff(A: dict, B: dict, b: str, sel=lambda it: True):
    """R_A(own) - R_B(own) in band b, items both hold that sel(A's item) keeps."""
    ids = sorted(i for i in set(pick(A, "own", b)) & set(pick(B, "own", b)) if sel(A[i]))
    return boot_diff([_cols(A[i], "own") for i in ids], [_cols(B[i], "own") for i in ids])


def _conflict(it) -> bool:
    return bool(it["restore"].get("conflict_own"))


def _split(A: dict, B: dict) -> dict:
    return {f"{b} {k}": own_diff(A, B, b, lambda it, f=f: _conflict(it) == f)
            for b in ("5-8", "9+") for k, f in (("conflict", True), ("clean", False))}


def _rows(items: dict, b: str):
    v = [it["survival"]["e"]["n_fact_rows"] for it in items.values()
         if band(it["distance"]) == b and (it.get("survival") or {}).get("e")]
    return sum(v) / len(v) if v else None


def q9(novel: dict, fb: dict) -> dict:
    rn, rf = _rows(novel, "9+"), _rows(fb, "9+")
    applied = rn is not None and rf is not None and rn >= rf + INSTR_ROWS
    r1, f1 = R(novel, "own", "1"), R(fb, "own", "1")
    guard = r1 is not None and f1 is not None and f1 > 0 and r1 >= GUARD_KEEP * f1
    far, r_far = own_diff(novel, fb, "5-8"), R(novel, "own", "5-8")
    helps = sign(far[1], far[2], "HELPS", "HURTS", "NO CHANGE")
    close = r_far is not None and r_far >= REF_SHARE * Q7_NOVEL
    v = ("RULE NOT APPLIED" if not applied else "BROKEN" if not guard
         else helps if helps != "HELPS" else "WORKS IN CHAIN" if close
         else "HELPS, UNDER PROBE")
    return {"rows_9plus": (rn, rf), "R_d1": (r1, f1), "guard": guard, "R_5_8": r_far,
            "far": far, "far_9plus": own_diff(novel, fb, "9+"),
            "near_2_4": own_diff(novel, fb, "2-4"), "split": _split(novel, fb),
            "conflict_share": sum(map(_conflict, novel.values())) / max(len(novel), 1),
            "verdict": v, "ok": v in ("WORKS IN CHAIN", "HELPS, UNDER PROBE")}


def q10(age: dict, novel: dict) -> dict:
    ids = set(age) & set(novel)
    moved = sum(abs(age[i]["own_nll"] - novel[i]["own_nll"]) > 1e-4 for i in ids)
    applied = bool(ids) and moved >= 0.5 * len(ids)
    r1, n1 = R(age, "own", "1"), R(novel, "own", "1")
    guard = r1 is not None and n1 is not None and n1 > 0 and r1 >= GUARD_KEEP * n1
    v = "AGE NOT APPLIED" if not applied else "USABLE" if guard else "AGE BREAKS THE READ"
    return {"moved": (moved, len(ids)), "R_d1": (r1, n1), "guard": guard,
            "far": own_diff(age, novel, "5-8"), "far_9plus": own_diff(age, novel, "9+"),
            "near_2_4": own_diff(age, novel, "2-4"), "split": _split(age, novel),
            "verdict": v}


def q9_next(r9: dict, r10: dict | None) -> str:
    if r9["verdict"] == "RULE NOT APPLIED" or (r10 or {}).get("verdict") == "AGE NOT APPLIED":
        return "instrument: a --set never reached the model; fix it and re-run before reading"
    if not r9["ok"]:
        return "the rule does not survive its own feedback: the keep score has to be learned"
    if r10 is None:
        return "read Q10 (novel_age) before training"
    if r10["verdict"] == "USABLE":
        return ("train from fb@48558 on the babifar pack: twin, novel, novel + age "
                "(pre-register their reading first)")
    return "train twin + novel only; the age code needs a gentler form first"


def _guard(A: dict, B: dict):
    a, b = R(A, "own", "1"), R(B, "own", "1")
    return (a, b), a is not None and b is not None and b > 0 and a >= GUARD_KEEP * b


def q11(twin: dict, fb: dict | None = None, novel: dict | None = None,
        age: dict | None = None, zero_novel: dict | None = None) -> dict:
    """Step 5: the three trained limbs (FAR=1 dirs) against each other and their branch point."""
    out = {}
    if fb:
        d1, g = _guard(twin, fb)
        e = own_diff(twin, fb, "5-8")
        out["a"] = {"R_d1": d1, "guard": g, "far": e, "verdict": "READ LOST" if not g
                    else sign(e[1], e[2], "IMPROVES", "ERODES", "HOLDS")}
    if novel:
        rn, rt = _rows(novel, "9+"), _rows(twin, "9+")
        applied = rn is not None and rt is not None and rn >= rt + INSTR_ROWS
        d1, g = _guard(novel, twin)
        far, r_far = own_diff(novel, twin, "5-8"), R(novel, "own", "5-8")
        helps = sign(far[1], far[2], "HELPS", "HURTS", "NO CHANGE")
        v = ("RULE NOT APPLIED" if not applied else "BROKEN" if not g
             else helps if helps != "HELPS"
             else "RETENTION WORKS" if r_far is not None and r_far >= RETAIN_TARGET
             else "HELPS, UNDER TARGET")
        b = out["b"] = {"rows_9plus": (rn, rt), "R_d1": d1, "guard": g, "R_5_8": r_far, "far": far,
                        "far_9plus": own_diff(novel, twin, "9+"),
                        "near_2_4": own_diff(novel, twin, "2-4"), "verdict": v,
                        "ok": v in ("RETENTION WORKS", "HELPS, UNDER TARGET")}
        if zero_novel:
            z = own_diff(novel, zero_novel, "5-8")
            b.update(vs_zero=z, vs_zero_verdict=sign(z[1], z[2], "IMPROVES", "ERODES", "HOLDS"))
    if age and novel:
        ids = set(age) & set(novel)
        moved = sum(abs(age[i]["own_nll"] - novel[i]["own_nll"]) > 1e-4 for i in ids)
        d1, g = _guard(age, novel)
        far = lambda c: own_diff(age, novel, "all", lambda it: it["distance"] >= 5 and _conflict(it) == c)  # noqa: E731
        st, cl = far(True), far(False)
        v = ("AGE NOT APPLIED" if not ids or moved < 0.5 * len(ids) else "AGE BREAKS THE READ"
             if not g else sign(st[1], st[2], "AGE RESOLVES STALE", "AGE HURTS STALE", "NO AGE EFFECT"))
        if v in ("AGE RESOLVES STALE", "AGE HURTS STALE", "NO AGE EFFECT") and cl[2] is not None and cl[2] < 0:
            v += ", COSTS CLEAN"
        out["c"] = {"moved": (moved, len(ids)), "R_d1": d1, "guard": g, "stale": st, "clean": cl,
                    "far": own_diff(age, novel, "5-8"), "verdict": v}
    return out


def text_cost(log_arm: str, log_twin: str) -> dict:
    """Q11d: paired per-update training loss, arm - twin, over TEXT_UPD (normal CI)."""
    from compare_arms import read_log_series
    a, t = read_log_series(log_arm), read_log_series(log_twin)
    d = [a[u]["loss"] - t[u]["loss"] for u in TEXT_UPD if u in a and u in t]
    pt, lo, hi, n = mean_ci({"all": d})
    v = "n/a" if lo is None else "COST" if lo > TEXT_BAR else "WITHIN BAR"
    return {"diff": (pt, lo, hi, n), "verdict": v}


def q11_next(r: dict) -> str:
    b, c = r.get("b"), r.get("c")
    if b is None:
        return "read -farnovel before deciding"
    if b["verdict"] == "RULE NOT APPLIED" or (c or {}).get("verdict") == "AGE NOT APPLIED":
        return "instrument: the rule never reached the trained buffer; fix and re-read"
    if not b["ok"]:
        return "the zero-update gain did not survive training: a learned keep score"
    age = c is not None and c["verdict"].startswith("AGE RESOLVES STALE")
    return "novelty keep goes into the gate limb" + (", with chunk-age positions" if age else "")


def q12(mix: dict, twin: dict) -> dict:
    """mix / twin: {'inview', 'carry', 'nocarry'} -> load_records dicts (Q12)."""
    gm, gt = gains(mix["carry"], mix["nocarry"]), gains(twin["carry"], twin["nocarry"])

    def paired(ts, j, sel=lambda v: True):
        return mean_ci({t: [v[j] - gt[t][i][j] for i, v in gm.get(t, {}).items()
                            if i in gt.get(t, {}) and sel(v) and None not in (v[j], gt[t][i][j])]
                        for t in ts})

    def iv(recs, t):
        return {i: top1(r) for i, r in recs.items() if r.get("task") == t and r.get("bucket") == "0k"
                and r.get("n_prime_chunks") == 0 and top1(r) is not None}

    ivd = {}
    for t in MIX_TASKS:
        a, b = iv(mix["inview"], t), iv(twin["inview"], t)
        ivd[t] = [a[i] - b[i] for i in a if i in b]
    inst_iv, inst_T = mean_ci(ivd), paired(MIX_TASKS, 1)
    learned = any(x[1] is not None and x[1] > 0 for x in (inst_iv, inst_T))
    held = paired(MIX_HELD, 1)
    v = ("MIX NOT LEARNED" if not learned else
         sign(held[1], held[2], "BROADER HELPS TRANSFER", "BROADER HURTS TRANSFER", "NO TRANSFER GAIN"))
    per = {t: {"T_mix": _mean(v[1] for v in gm.get(t, {}).values()),
               "T_twin": _mean(v[1] for v in gt.get(t, {}).values()),
               "T_diff": paired([t], 1), "SPEC_diff": paired([t], 3)}
           for t in TRAINED + MIX_TASKS + HELD if t in gm or t in gt}
    out_q8 = lambda g: _mean(v[5] for v in g.get("qa8", {}).values() if v[4] is False)  # noqa: E731
    nxt = {"BROADER HELPS TRANSFER": "the gate limb trains on the mix",
           "NO TRANSFER GAIN": "transfer is bounded by retention, not task variety: keep qa1/qa2, "
                               "revisit in stage 3 on the step-5 winner",
           "BROADER HURTS TRANSFER": "transfer is bounded by retention, not task variety: keep "
                                     "qa1/qa2, revisit in stage 3 on the step-5 winner",
           "MIX NOT LEARNED": "a longer mix limb first"}[v]
    return {"instrument": {"inview": inst_iv, "T": inst_T}, "learned": learned, "held": held,
            "held_spec": paired(MIX_HELD, 3), "trained": paired(TRAINED, 1),
            "new": paired(MIX_TASKS, 1), "tasks": per,
            "qa8_out_of_window_top1": (out_q8(gm), out_q8(gt)),
            "by_length": {L: paired(MIX_HELD, 1, lambda x, L=L: x[2] == L) for L in LENGTHS},
            "verdict": v, "next": nxt}


def load_horizon(path: str, pads: set) -> dict:
    """depth -> {row: delta} for one channel, pad rows dropped."""
    with open(os.path.join(path, "results.json"), encoding="utf-8") as fh:
        rep = json.load(fh)
    return {int(d): {r: v for r, v in zip(x["rows"], x["deltas"]) if r not in pads}
            for d, x in rep["depths"].items()}


def far_share(I: dict, rows: list):
    tot = sum(sum(I[d][r] for r in rows) for d in NEAR) / len(rows)
    far = sum(sum(I[d][r] for r in rows) for d in FAR) / len(rows)
    return None if tot <= 0 else far / tot


def q3(E: dict, Z: dict) -> dict:
    rows = sorted(set.intersection(*(set(C[d]) for C in (E, Z) for d in NEAR)))
    he, hz = far_share(E, rows), far_share(Z, rows)
    out = {"n_rows": len(rows), "H_E": he, "H_Z": hz,
           "I_E": {d: sum(E[d][r] for r in rows) / len(rows) for d in NEAR},
           "I_Z": {d: sum(Z[d][r] for r in rows) / len(rows) for d in NEAR}}
    if he is None or hz is None:
        out["verdict"] = "UNREAD: " + ", ".join(c for c, h in (("E", he), ("Z", hz)) if h is None)
        return out
    rng, boots = random.Random(SEED), []
    for _ in range(N_BOOT):
        ix = [rows[rng.randrange(len(rows))] for _ in rows]
        a, b = far_share(E, ix), far_share(Z, ix)
        if a is not None and b is not None:
            boots.append(b - a)
    boots.sort()
    lo, hi = boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]
    out.update(diff=(hz - he, lo, hi),
               verdict=sign(lo, hi, "Z OUTLASTS E", "E OUTLASTS Z", "SAME HORIZON"))
    return out


def _f(v):
    return "n/a" if v is None else f"{v:+.3f}"


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--start", help="pm-babi@46558 restore dir")
    p.add_argument("--twin", help="pm-babi-fb@48558 restore dir (rowdrop p = 0)")
    p.add_argument("--drop", nargs="*", default=[], help="rowdrop-from-babi restore dirs")
    p.add_argument("--horizon", help="limb dir holding horizon_e/ and horizon_z/")
    p.add_argument("--pads", help="json list of PG-19 rows to drop from the horizon")
    p.add_argument("--w4", help="Q4: pm-babi-fbw4 restore dir")
    p.add_argument("--twin_anatomy", help="Q5: pm-babi-fb anatomy dir (the measurement)")
    p.add_argument("--local", help="Q5: pm-babi-fblocal anatomy dir")
    p.add_argument("--retain", help="Q6: pm-babi-fb retain dir (RETAIN=1 read-out)")
    p.add_argument("--keeprules", help="Q7: pm-babi-fb keeprules dir (KEEPRULES=1 read-out)")
    p.add_argument("--transfer", help="Q8: pm-babi-fb transfer dir (TRANSFER=1 read-out)")
    p.add_argument("--transfer_ref", help="Q8: pm-v2capwarm transfer dir (before bAbI)")
    p.add_argument("--fb", help="Q9: pm-babi-fb natural-buffer probe dir (keeprules/)")
    p.add_argument("--novel", help="Q9: pm-babi-fb novel dir (NOVEL=1 read-out)")
    p.add_argument("--novel_age", help="Q10: pm-babi-fb novel_age dir (NOVEL=1 NOVEL_AGE=1)")
    p.add_argument("--far_twin", help="Q11: pm-babi-far far dir (FAR=1 read-out)")
    p.add_argument("--far_novel", help="Q11: pm-babi-farnovel far dir")
    p.add_argument("--far_age", help="Q11: pm-babi-farage far dir")
    p.add_argument("--log_twin", help="Q11d: the -far limb's training log")
    p.add_argument("--log_novel", help="Q11d: the -farnovel limb's training log")
    p.add_argument("--log_age", help="Q11d: the -farage limb's training log")
    p.add_argument("--mix", help="Q12: pm-babi-mix transfer dir (TRANSFER=1 read-out)")
    p.add_argument("--mix_twin", help="Q12: pm-babi-far transfer dir")
    p.add_argument("--out", help="write the readings here as json")
    a = p.parse_args()
    res, twin = {}, load_items(a.twin) if a.twin else None
    for d in a.drop:
        r = res[f"Q1 {d}"] = q1(load_items(d), twin)
        print(f"Q1 {d}\n  R16 d=1 {_f(r['R16_d1'][0])} vs twin {_f(r['R16_d1'][1])}  guard "
              f"{'ok' if r['guard'] else 'FAIL'}\n  own R 5-8 diff {_f(r['own_5_8_diff'][0])} "
              f"[{_f(r['own_5_8_diff'][1])}, {_f(r['own_5_8_diff'][2])}] n={r['own_5_8_diff'][3]}"
              f"\n  quorum R4/R16 9+ {_f(r['quorum_9plus']['drop'])} vs twin "
              f"{_f(r['quorum_9plus']['twin'])}\n  -> {r['verdict']}")
    if twin and a.start:
        r = res["Q2"] = q2(twin, load_items(a.start))
        print(f"Q2 babi-fb vs babi@46558\n  R16 all {_f(r['R16_all'][0])} vs {_f(r['R16_all'][1])}, "
              f"diff [{_f(r['ceiling'][1])}, {_f(r['ceiling'][2])}] -> CEILING {r['ceiling_verdict']}"
              f"\n  own R 5-8 diff {_f(r['erosion'][0])} [{_f(r['erosion'][1])}, "
              f"{_f(r['erosion'][2])}] -> {r['erosion_verdict']}")
    if a.drop:
        win = [d for d in a.drop if res[f"Q1 {d}"]["verdict"] == "HELPS"]
        res["stage2"] = (f"1a: fewer-row read ({', '.join(win)})" if win
                         else "1b: whole-chunk eviction")
        print(f"STAGE 2 -> {res['stage2']}")
    if a.w4 and twin:
        r = res["Q4"] = q4(load_items(a.w4), twin)
        print(f"Q4 w4 vs babi-fb\n  whole fact chunk d=1: R4 {_f(r['R_full_d1'][0])} vs twin R16 "
              f"{_f(r['R_full_d1'][1])}  guard {'ok' if r['guard'] else 'FAIL'}\n  4 rows d=1: "
              f"w4 {_f(r['R4_d1'][0])} vs 4 of the twin's 16 {_f(r['R4_d1'][1])}\n  own R 5-8 diff "
              f"{_f(r['own_5_8_diff'][0])} [{_f(r['own_5_8_diff'][1])}, {_f(r['own_5_8_diff'][2])}] "
              f"n={r['own_5_8_diff'][3]}\n  -> {r['verdict']}")
    if a.local and a.twin_anatomy:
        r = res["Q5"] = q5(load_items(a.local), load_items(a.twin_anatomy))
        c, b, d = r["coverage"], r["coverage_twin"], r["own_5_8_diff"]
        print(f"Q5 local vs babi-fb\n  R16 d=1 {_f(r['R16_d1'][0])} vs twin {_f(r['R16_d1'][1])}  "
              f"guard {'ok' if r['guard'] else 'FAIL'}\n  own - other quarter {_f(c[0])} "
              f"[{_f(c[1])}, {_f(c[2])}] n={c[3]} (twin {_f(b[0])} [{_f(b[1])}, {_f(b[2])}]) "
              f"-> {r['coverage_verdict']}\n  own quarter / all rows {_f(r['own_share'])}\n"
              f"  own R 5-8 diff {_f(d[0])} [{_f(d[1])}, {_f(d[2])}] n={d[3]}\n  -> {r['verdict']}")
    if a.retain:
        res["Q6"] = q6(load_items(a.retain))
        ci = lambda t: f"{_f(t[0])} [{_f(t[1])}, {_f(t[2])}] n={t[3]}"  # noqa: E731
        for n, r in res["Q6"].items():
            print(f"Q6 retain SET {n}\n  R d=1 {_f(r['R_d1'][0])} vs own {_f(r['R_d1'][1])}  "
                  f"guard {'ok' if r['guard'] else 'FAIL'}\n  R 5-8 {_f(r['R_5_8'])} "
                  f"(target {RETAIN_TARGET}); retain - own 5-8 {ci(r['far'])} -> {r['far_verdict']}"
                  f"\n  9+ {ci(r['far_9plus'])} -> {r['far_9plus_verdict']}"
                  f"\n  near 2-4 {ci(r['near_2_4'])}\n  stale 5-8 {ci(r['stale_5_8'])}"
                  f"\n  crowding share(>=2 facts) - share(1) {ci(r['crowding'])} -> "
                  f"{r['crowding_verdict']}\n  -> {r['verdict']}")
    if a.keeprules:
        items = load_items(a.keeprules)
        r = res["Q7a"] = q7a(items)
        ci = lambda t: f"{_f(t[0])} [{_f(t[1])}, {_f(t[2])}] n={t[3]}"  # noqa: E731
        print(f"Q7a keep rules; reference {REF} R 5-8 {_f(r['R_ref_5_8'])} vs Q6 {Q6_R_REF} "
              f"-> {'reproduced' if r['repro'] else 'NOT REPRODUCED'}")
        for n, x in r["rules"].items():
            print(f"  {n}\n    R d=1 {_f(x['R_d1'][0])} vs own {_f(x['R_d1'][1])}  guard "
                  f"{'ok' if x['guard'] else 'FAIL'}\n    R 5-8 {_f(x['R_5_8'])} (ref x "
                  f"{REF_SHARE} = {_f(None if r['R_ref_5_8'] is None else REF_SHARE * r['R_ref_5_8'])})"
                  f"; - random {ci(x['vs_random'])}\n    - own: 5-8 {ci(x['vs_own_5_8'])}, "
                  f"9+ {ci(x['vs_own_9plus'])}, 2-4 {ci(x['vs_own_2_4'])}\n    its 3 fact-chunk "
                  f"rows alone - {REF} alone {ci(x['group_vs_ref'])}; picks hold 3 and 5 on "
                  f"{_f(x['fact_both_3_5'])} of fact chunks\n    -> {x['verdict']}")
        if "read_vs_novel" in r:
            print(f"  read - novel 5-8 {ci(r['read_vs_novel'])}")
        print(f"  NEXT -> {r['next']}")
        b = res["Q7b"] = q7b(items)
        if "effect" in b:
            print(f"Q7b stale facts, {b['n']} items, slots {SIM_SLOTS}\n  sim(same person) - "
                  f"sim(other people) {_f(b['effect'][0])} [{_f(b['effect'][1])}, "
                  f"{_f(b['effect'][2])}]\n  most similar older chunk is the same person's: "
                  f"{b['top1']:.2f} (chance {b['chance']:.2f}, nearest-chunk {b['recency']:.2f}"
                  f"{'; MAY BE RECENCY' if b['recency_flag'] else ''})\n  -> {b['verdict']}")
        else:
            print(f"Q7b stale facts: {b['verdict']}")
    if a.transfer:
        ld = lambda d: {s: load_records(os.path.join(d, s)) for s in ("inview", "carry", "nocarry")}  # noqa: E731
        r = res["Q8"] = q8(ld(a.transfer), ld(a.transfer_ref) if a.transfer_ref else None)
        ci = lambda t: "n/a" if t is None or t[0] is None else f"{_f(t[0])} [{_f(t[1])}, {_f(t[2])}] n={t[3]}"  # noqa: E731
        print(f"Q8 transfer (L = candidate-normalised gold NLL; G = L(no carry) - L(carry), + = carry helps)")
        for t, x in r["tasks"].items():
            role = "trained" if t in TRAINED else "USABLE" if x["usable"] else "not usable"
            print(f"  {t:<5} in view: fit {x['n_fit']}/{x['n']}, S {ci(x['S'])}, top-1 "
                  f"{_f(x['top1'])} vs chance {_f(x['chance'])} -> {role}\n"
                  f"        fb G {ci(x['G_fb'])}, top-1 {_f(x['top1_fb'])}; G/S {_f(x['share'])}")
            if x["G_v2"] is not None:
                print(f"        v2 G {ci(x['G_v2'])}, top-1 {_f(x['top1_v2'])}; fb - v2 {ci(x['fb_minus_v2'])}")
        print(f"  trained qa1 qa2: fb G {ci(r['trained'])}; v2 {ci(r['trained_v2'])}; fb - v2 "
              f"{ci(r['trained_learned'])}\n  held out, usable {' '.join(r['usable']) or '(none)'}: "
              f"fb G {ci(r['held'])}; fb - v2 {ci(r['learned'])}\n  G/S held {_f(r['share_held'])} "
              f"vs trained {_f(r['share_trained'])}\n  held-out G by length: " +
              ", ".join(f"{L} {ci(g)}" for L, g in r["by_length"].items()) +
              f"\n  -> {r['verdict']}\n  NEXT -> {r['next']}")
    if a.novel and a.fb:
        nv = load_items(a.novel)
        r9 = res["Q9"] = q9(nv, load_items(a.fb))
        ci = lambda t: "n/a" if t[0] is None else f"{_f(t[0])} [{_f(t[1])}, {_f(t[2])}] n={t[3]}"  # noqa: E731
        sp = lambda r: "\n".join(f"    {k}: {ci(v)}" for k, v in r["split"].items())  # noqa: E731
        print(f"Q9 novelty keep in the buffer, zero updates (vs fb's own carry)\n"
              f"  E fact rows held at 9+: {_f(r9['rows_9plus'][0])} vs {_f(r9['rows_9plus'][1])}\n"
              f"  R d=1 {_f(r9['R_d1'][0])} vs {_f(r9['R_d1'][1])}  guard "
              f"{'ok' if r9['guard'] else 'FAIL'}\n  R 5-8 {_f(r9['R_5_8'])} (Q7 novel:3 "
              f"{Q7_NOVEL}, x {REF_SHARE} = {REF_SHARE * Q7_NOVEL:.3f}); novel - fb {ci(r9['far'])}"
              f"\n  9+ {ci(r9['far_9plus'])}; 2-4 {ci(r9['near_2_4'])}\n  by stale move in the "
              f"carry ({r9['conflict_share']:.2f} of items):\n{sp(r9)}\n  -> {r9['verdict']}")
        r10 = None
        if a.novel_age:
            r10 = res["Q10"] = q10(load_items(a.novel_age), nv)
            print(f"Q10 chunk-age positions on top, zero updates (vs novel)\n  own NLL moved on "
                  f"{r10['moved'][0]}/{r10['moved'][1]} items\n  R d=1 {_f(r10['R_d1'][0])} vs "
                  f"{_f(r10['R_d1'][1])}  guard {'ok' if r10['guard'] else 'FAIL'}\n  5-8 "
                  f"{ci(r10['far'])}; 9+ {ci(r10['far_9plus'])}; 2-4 {ci(r10['near_2_4'])}\n"
                  f"  by stale move in the carry:\n{sp(r10)}\n  -> {r10['verdict']}")
        res["Q9_next"] = q9_next(r9, r10)
        print(f"  NEXT -> {res['Q9_next']}")
    ci = lambda t: "n/a" if t is None or t[0] is None else f"{_f(t[0])} [{_f(t[1])}, {_f(t[2])}] n={t[3]}"  # noqa: E731
    if a.far_twin:
        ld = lambda d: load_items(d) if d else None  # noqa: E731
        r = res["Q11"] = q11(load_items(a.far_twin), ld(a.fb), ld(a.far_novel), ld(a.far_age), ld(a.novel))
        print("Q11 step 5, trained limbs at 50558 (own carry, R by distance)")
        if "a" in r:
            x = r["a"]
            print(f"  a twin vs fb@48558: R d=1 {_f(x['R_d1'][0])} vs {_f(x['R_d1'][1])}  guard "
                  f"{'ok' if x['guard'] else 'FAIL'}; 5-8 {ci(x['far'])} -> {x['verdict']}")
        if "b" in r:
            x = r["b"]
            print(f"  b novel vs twin: E fact rows 9+ {_f(x['rows_9plus'][0])} vs {_f(x['rows_9plus'][1])}"
                  f"\n    R d=1 {_f(x['R_d1'][0])} vs {_f(x['R_d1'][1])}  guard "
                  f"{'ok' if x['guard'] else 'FAIL'}\n    R 5-8 {_f(x['R_5_8'])} (target {RETAIN_TARGET});"
                  f" novel - twin {ci(x['far'])}\n    9+ {ci(x['far_9plus'])}; 2-4 {ci(x['near_2_4'])}")
            if "vs_zero" in x:
                print(f"    trained - zero-update novel 5-8 {ci(x['vs_zero'])} -> {x['vs_zero_verdict']}")
            print(f"    -> {x['verdict']}")
        if "c" in r:
            x = r["c"]
            print(f"  c age vs novel: own NLL moved on {x['moved'][0]}/{x['moved'][1]}\n    R d=1 "
                  f"{_f(x['R_d1'][0])} vs {_f(x['R_d1'][1])}  guard {'ok' if x['guard'] else 'FAIL'}"
                  f"\n    d >= 5, stale move in the carry {ci(x['stale'])}; clean {ci(x['clean'])}"
                  f"\n    5-8 all {ci(x['far'])}\n    -> {x['verdict']}")
        for name, log in (("novel", a.log_novel), ("age", a.log_age)):
            if log and a.log_twin:
                t = r[f"d {name}"] = text_cost(log, a.log_twin)
                print(f"  d text cost {name} - twin, updates {TEXT_UPD.start}-{TEXT_UPD.stop - 1}: "
                      f"{ci(t['diff'])} (bar +{TEXT_BAR}) -> {t['verdict']}")
        res["Q11_next"] = q11_next(r)
        print(f"  NEXT -> {res['Q11_next']}")
    if a.mix and a.mix_twin:
        ld = lambda d: {s: load_records(os.path.join(d, s)) for s in ("inview", "carry", "nocarry")}  # noqa: E731
        r = res["Q12"] = q12(ld(a.mix), ld(a.mix_twin))
        print(f"Q12 broader task mix vs twin (T = top-1 carry - no carry; held out {' '.join(MIX_HELD)})"
              f"\n  instrument, {' '.join(MIX_TASKS)} mix - twin: in view top-1 "
              f"{ci(r['instrument']['inview'])}; T {ci(r['instrument']['T'])}")
        for t, x in r["tasks"].items():
            print(f"  {t:<5} T mix {_f(x['T_mix'])}, twin {_f(x['T_twin'])}; mix - twin "
                  f"{ci(x['T_diff'])}; SPEC {ci(x['SPEC_diff'])}")
        q = r["qa8_out_of_window_top1"]
        print(f"  held out T mix - twin {ci(r['held'])}; SPEC {ci(r['held_spec'])}\n"
              f"  trained qa1 qa2 {ci(r['trained'])}; new tasks {ci(r['new'])}\n"
              f"  qa8 answer outside the final window, top-1 with carry: mix {_f(q[0])}, twin {_f(q[1])}"
              f"\n  held out by length: " + ", ".join(f"{L} {ci(g)}" for L, g in r["by_length"].items())
              + f"\n  -> {r['verdict']}\n  NEXT -> {r['next']}")
    if a.horizon:
        pads = set(json.load(open(a.pads))) if a.pads else set()
        r = res["Q3"] = q3(load_horizon(os.path.join(a.horizon, "horizon_e"), pads),
                           load_horizon(os.path.join(a.horizon, "horizon_z"), pads))
        print(f"Q3 horizon, {r['n_rows']} rows\n  I_E " +
              " ".join(f"{v:+.4f}" for v in r["I_E"].values()) + "\n  I_Z " +
              " ".join(f"{v:+.4f}" for v in r["I_Z"].values()) +
              f"\n  far share E {_f(r['H_E'])} Z {_f(r['H_Z'])} -> {r['verdict']}")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as fh:
            json.dump(res, fh, indent=2, default=str)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
