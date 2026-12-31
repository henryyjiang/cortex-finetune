#!/bin/bash
#SBATCH --account=gts-aivanova7-lab
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH --gres=gpu:H200:1
#SBATCH --constraint=H200
#SBATCH -t 6:00:00
#SBATCH -q inferno
#SBATCH -J pm_limbs
#SBATCH -o logs/Report-%A_%a.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=henryyjiang42@gmail.com

# ============================================================================
# POST-MORTEM LIMBS -- six short trained branches off the finished 5B pair.
#
#   sbatch --array=0-5 pace/pm_limbs.sbatch
#     [0] both  [1] eonly  [2] zonly  [3] edrop  [4] recall  [5] recall_ctrl
#   sbatch --array=6 pace/pm_limbs.sbatch      [6] lownorm (added 2026-10-29)
#   sbatch --array=7 pace/pm_limbs.sbatch      [7] carrydrop (added 2026-10-30)
#   sbatch --array=8 pace/pm_limbs.sbatch      [8] v2capwarm (added 2026-11-02)
#   sbatch --array=9-10 pace/pm_limbs.sbatch   [9] babi [10] babi_ctrl (added 2026-11-29)
#   sbatch --array=11 pace/pm_limbs.sbatch     [11] babi_age  (L1+age, only if Phase 0 says ORDER)
#   sbatch --array=12 pace/pm_limbs.sbatch     [12] babi_xb   (L1+contrast, only if ADDRESSING)
#   sbatch --array=13 -t 8:00:00 pace/pm_limbs.sbatch   [13] babi_distill (L2, added 2026-12-01)
#   babi_age  = babi + --cortex.carry_age_pos true: carried rows at RoPE position
#               (4 - age rank), tokens up by 4, so older rows sit further away
#               (SAM 2's temporal codes; the read-fix plan's L1+age).
#   babi_xb   = babi + --cortex.carry_xbatch_frac XB_FRAC (0.25): in training,
#               each carried row is swapped w.p. XB_FRAC for another micro-batch
#               row's (another document's) -- Focused Transformer's crossbatch
#               negatives, so the read has to tell its own rows from a stranger's.
#   babi_distill = babi + --cortex.distill_lambda DISTILL_LAMBDA (1.0): the
#               read-fix plan's L2.  loss_g = CE_g + lambda * KL(teacher || student)
#               on chunks 2-8; the teacher is the same weights, no grad, on
#               [chunk g-1 | chunk g] (1,024 tokens) with the carry that entered
#               chunk g-1 and no write (recipe_utils.distill_teacher_logprobs).
#               Indicated by Phase 1 (L1 passes in distribution, fails transfer:
#               qa3 / LongMemEval).  The babi pack is kept so the floor stays
#               lifted and babi is the exact ablation.  ~1.6x babi's 2.4 h
#               (7 no-grad 1,024-token passes per row): -t 8:00:00.  The logged
#               loss is the CE alone, so it still pairs with babi per update.
#               BROKE (2026-12-02): CE +0.33 from update ~100, held-out PG-19
#               +0.342 vs babi.  The 1,024-token teacher is past the retrofit's
#               window (-0.98 nats there), and shared weights let it sink with
#               the student.  RE-RUN (2026-12-04), only after the teacher probe
#               (pm_limb_readout --array=10 TEACHER_PROBE=1) passes:
#     sbatch --array=13 -t 8:00:00 --export=ALL,RUN_SUFFIX=-v2,DISTILL_FROM=eval_results/pm/limbs/pm-v2capwarm-long/teacher_probe/decision.json,DISTILL_FROZEN=true,DISTILL_RAMP=500 pace/pm_limbs.sbatch
#               teacher = the probe's best (last k tokens of g-1, carry prev|cur),
#               a frozen copy of the branch weights, lambda ramped 0 -> 1 over
#               the first 500 updates (past the 96-step LR warm-up).
#   sbatch --array=14 --export=ALL,ROWDROP_P=0.5,RUN_SUFFIX=-p50 pace/pm_limbs.sbatch
#   sbatch --array=14 --export=ALL,ROWDROP_P=0.8,RUN_SUFFIX=-p80 pace/pm_limbs.sbatch
#   babi_rowdrop = babi + --cortex.carry_row_dropout ROWDROP_P (2026-12-06): in
#               training the READ omits each carried row (E and Z columns) w.p.
#               p, as eviction would; the stored carry is untouched.  Indicated
#               by the restore probe on babi@46558 (pm_limb_readout RESTORE=1):
#               RETENTION (rows put back, a 5-8 fact reads like a d=1 one: far
#               0.97) AND QUORUM (R ~linear in the chunk's rows present: 9+
#               R_4/R_16 0.30), so the 2-3 rows that survive at d 5-8 are read at
#               ~1/6 strength.  A two-point sweep: p 0.5 keeps ~8 of a chunk's 16
#               rows, p 0.8 ~3 (the probe's K 2-4).  Read with RESTORE=1: the
#               R-vs-K curve should flatten and own R at 5-8 rise.
#               RESULT 2026-12-09: both NEGATIVE.  Trained from v2-long, the read
#               never formed (swap-E +0.006 vs babi +0.75, R 0 at every K).
#   FROM_BABI=1 (2026-12-09, long-term plan stage 1): branch the TRAINED babi
#               limb (pm-babi@46558) instead of v2-long@44558, so dropout acts
#               on a read that already exists.  Seed 75 + --branch_keep_data_position
#               continue babi's own cursor: the next 2,000 updates read the 8,000
#               pack rows babi never reached (no replay).  Stop 48558, midpoint
#               47558.  Fresh optimizer moments and a fresh 96-step warm-up, the
#               same for all three, so they pair per update with each other (not
#               with babi).  Needs a RUN_SUFFIX.  Three limbs, ~2.4 h each:
#     sbatch --array=9  --export=ALL,FROM_BABI=1,RUN_SUFFIX=-fb pace/pm_limbs.sbatch
#     sbatch --array=14 --export=ALL,FROM_BABI=1,ROWDROP_P=0.1,RUN_SUFFIX=-fb10 pace/pm_limbs.sbatch
#     sbatch --array=14 --export=ALL,FROM_BABI=1,ROWDROP_P=0.2,RUN_SUFFIX=-fb20 pace/pm_limbs.sbatch
#   WRITE_LOCAL=1 / WRITE_W=4 (2026-12-11, stage 2, Henry's design; whole-chunk
#               eviction was dropped: a 4-chunk buffer is useless).  Two writes
#               meant to keep part of a chunk when only some of its rows
#               survive.  babi + FROM_BABI=1 only, so pm-babi-fb is the twin.
#               WRITE_LOCAL: --cortex.write_segments 4 (cortex_memory/write_local.py):
#               12 slots see one quarter of the chunk each (3 per quarter, +- 16
#               tokens), the last 4 see all of it.  Tokens are untouched.  NEEDS
#               the modeling file in $MODEL refreshed from convert_pretrained_model
#               (train.py refuses an old snapshot).  WRITE_W=4: each chunk written
#               as 4 rows (summary_emb sliced to its first 4 into
#               pm-babi/checkpoint_46558_w4), so the 64 slots hold 16 chunks.
#     sbatch --array=9 -t 4:00:00 --export=ALL,FROM_BABI=1,WRITE_LOCAL=1,RUN_SUFFIX=-fblocal pace/pm_limbs.sbatch
#     sbatch --array=9 -t 4:00:00 --export=ALL,FROM_BABI=1,WRITE_W=4,RUN_SUFFIX=-fbw4 pace/pm_limbs.sbatch
#               Read: local with ANATOMY=1, w4 with RESTORE=1 (STOP_BABI=48558),
#               then tools/stage1_reading.py Q5 / Q4 (pre-registered there).
#               pm-babi-fb = babi trained on to 4,000 updates (the p = 0 control
#               and plan problem 3, the read ceiling); -fb10/-fb20 = rowdrop at
#               Henry's 10-20% (plan problem 1a).  Read each with
#               pm_limb_readout RESTORE=1 STOP_BABI=48558, then
#               tools/stage1_reading.py, PRE-REGISTERED there before any result.
#   FROM_FB=1 (2026-12-17, long-term plan step 5 + the task-mix limb): branch
#               pm-babi-fb@48558 (pm-babi@46558 is gone), babi only.  A fresh
#               pack, so no cursor carry-over: seed 75's order of the new pack
#               from row 0, the same rows in the same order for every FROM_FB
#               limb (losses pair per update).  Stop 50558, midpoint 49558.
#               The pack is replayed first (tools/check_babi_pack.py: task
#               shares, far 0.5, stale 0.75) and the limb refuses on a miss.
#     KEEP_NOVEL=k  --cortex.v2_keep_novel k: E keeps each older chunk's k
#                   most-moved rows (Q9 WORKS IN CHAIN at zero updates)
#     AGE_POS=1     + --cortex.carry_age_pos true (ages from the novelty
#                   buffer's record, so it needs KEEP_NOVEL; Q10 USABLE)
#     TASK_MIX=1    data/pg19fw50_babimix_train_len4096: qa1 qa2 qa4 qa6 qa9
#                   qa10, the possession family qa5 qa7 qa8 (and qa3) held out
#                   (Henry 2026-12-17); the natural buffer, read against -far
#     sbatch --array=9 -t 4:00:00 --export=ALL,FROM_FB=1,RUN_SUFFIX=-far pace/pm_limbs.sbatch
#     sbatch --array=9 -t 4:00:00 --export=ALL,FROM_FB=1,KEEP_NOVEL=3,RUN_SUFFIX=-farnovel pace/pm_limbs.sbatch
#     sbatch --array=9 -t 4:00:00 --export=ALL,FROM_FB=1,KEEP_NOVEL=3,AGE_POS=1,RUN_SUFFIX=-farage pace/pm_limbs.sbatch
#     sbatch --array=9 -t 4:00:00 --export=ALL,FROM_FB=1,TASK_MIX=1,RUN_SUFFIX=-mix pace/pm_limbs.sbatch
#               Read: FAR=1 (Q11) on -far/-farnovel/-farage, TRANSFER=1 (Q12)
#               on -far and -mix, all STOP_BABI=50558 (tools/stage1_reading.py).
#   THE LEARNED EVICTION (2026-12-19; Henry: no rules in the model, and a useful
#   old fact must outlive new rows that matter less).  FROM_FB=1 limbs.
#     KEEP_POLICY=1 --cortex.v2_keep_policy true: E's 64 stored + 16 new rows
#                   compete on one learned score (cortex_memory/keep_policy.py).
#                   No age penalty (E or Z), no slot classes, no age input.
#                   It starts from row novelty (what KEEP_NOVEL keeps by rule,
#                   here a trained weight; diag keep_w_novel, e_nov_held/dropped).
#                   Option 1: it trains by backprop through the contested swaps,
#                   with the LANGUAGE MODEL FROZEN (v2_keep_only, 2026-12-20).
#                   The far pack moved questions 5+ chunks back from 12% to 57%,
#                   mostly facts the buffer had evicted, and the model learned to
#                   stop trusting its memory (-far R d=1 0.48 -> 0.24, -farnovel
#                   0.08).  59% of SPAN=4's are 5+ back, so the same would happen.
#     SPAN=4        data/pg19fw50_babispan4_train_len4096: one story over 4 rows,
#                   the memory warm inside it and empty at its start, micro-batch
#                   1, and the gradient through all 8 chunks of a row (the same
#                   8 chunk-graphs held at once as micro 2 x 4 chunks), so the
#                   question pays for evictions of rows up to 31 chunks old.
#                   ANSWER_WEIGHT (default 30): an answer token counts as that many
#                   text tokens; at 1 book text alone trains the
#                   eviction, and it only wants recent rows.
#                   Needs KEEP_POLICY=1.  No twin: the model is fb's own, so read
#                   it against keep_start/ (pm_limb_readout NOVEL=1 KEEP_START=1).
#     FB_RUN=pm-babi-fit   branch option 2's fitted policy (pm_limb_readout ROWVALUE=1)
#                   instead of pm-babi-fb; needs KEEP_POLICY=1.
#     sbatch --array=9 -t 6:00:00 --export=ALL,FROM_FB=1,SPAN=4,KEEP_POLICY=1,RUN_SUFFIX=-spankeep pace/pm_limbs.sbatch
#     sbatch --array=9 -t 6:00:00 --export=ALL,FROM_FB=1,SPAN=4,KEEP_POLICY=1,FB_RUN=pm-babi-fit,RUN_SUFFIX=-spanfit pace/pm_limbs.sbatch
#               Read: FAR=1 on each, STOP_BABI=50558.
#   THE bAbI-MIX TEXT COST (2026-12-28, retrain blocker 3: babi cost PG-19 chunks
#   2+ +0.021 and chunk 1 alike, a uniform mix cost).  FROM_FB=1 limbs.
#     BABI_SHARE=100|25|0  data/pg19fw50_babishare<N>_train_len4096 (pm_prep_packs.sh):
#                   babi's recipe on fresh mix rows 65,000-80,999, seed 79, with
#                   <N>% of rows a bAbI story.  The 25% pack's stories are the
#                   100% pack's on the same rows and its text rows the 0% pack's,
#                   so all three pair row for row.  0 is the text-only twin.  The
#                   natural buffer, as -far.  Read: TEXTCOST=1 (val NLL + FAR) on
#                   each, STOP_BABI=50558; tools/read_last_tests.py Q14.
#     sbatch --array=9 -t 4:00:00 --export=ALL,FROM_FB=1,BABI_SHARE=100,RUN_SUFFIX=-share100 pace/pm_limbs.sbatch
#     sbatch --array=9 -t 4:00:00 --export=ALL,FROM_FB=1,BABI_SHARE=25,RUN_SUFFIX=-share25 pace/pm_limbs.sbatch
#     sbatch --array=9 -t 4:00:00 --export=ALL,FROM_FB=1,BABI_SHARE=0,RUN_SUFFIX=-share0 pace/pm_limbs.sbatch
#   THE FINAL RETRAIN (2026-12-31, plan_20261230 Part 1).  Stage 1 is
#   pace/v2_long.sbatch (R1 Replace-2 = v2capwarm + KEEP_MODE=ladder; R4 =
#   [15] ctltext, the control on the same text).  Stage 2, from those at 44,558:
#     KEEP_MODE=ladder  E evicts by the ranked rule (--cortex.v2_keep_novel 3
#                   --cortex.v2_keep_novel_mode ladder; buffers.py LADDER_SEATS);
#                   v2capwarm and babi, V2_PAIRING=independent.  Z keeps its
#                   learned score.  The gate checks v2_keep_mode in the diag.
#     FROM_REPLACE2=1   babi from pm-v2capwarm-replace2@44558 (REPLACE2_RUN)
#     FROM_CTLTEXT=1    babi_ctrl from pm-ctltext@44558 (CTLTEXT_RUN)
#                   Both: 4,000 updates (stop 48558), the parent's optimizer
#                   moments carried over (--branch_keep_optimizer; the 12-29
#                   restart shock), and two packs in one job: the bAbI pack for
#                   TAPER_SPLIT (3000) updates, then a resume onto TEXT_DATA
#                   (the 0% share pack: plain text) with --reset_dataset_position.
#                   A switch, not a gradual taper: the loader permutes a pack's
#                   rows, so a share schedule can't be ordered inside one pack.
#     sbatch --array=9  -t 8:00:00  --export=ALL,FROM_REPLACE2=1,KEEP_MODE=ladder,RUN_SUFFIX=-r2 pace/pm_limbs.sbatch
#     sbatch --array=10 -t 10:00:00 --export=ALL,FROM_CTLTEXT=1,RUN_SUFFIX=-4k pace/pm_limbs.sbatch
#   Tier 3 (2026-12-31): Cortex-2 with one channel's read off (tab:channels; both =
#   Cortex-2).  Branch off Replace-2 like -r2, so they can run beside it:
#     sbatch --array=9  -t 8:00:00  --export=ALL,FROM_REPLACE2=1,KEEP_MODE=ladder,CHANNEL=eonly,RUN_SUFFIX=-r2-eonly pace/pm_limbs.sbatch
#     sbatch --array=9  -t 8:00:00  --export=ALL,FROM_REPLACE2=1,KEEP_MODE=ladder,CHANNEL=zonly,RUN_SUFFIX=-r2-zonly pace/pm_limbs.sbatch
#   All are read against babi (same branch, pack, seed: losses pair per
#   update) and babi_ctrl.  L1+sel (top-k read) and memory-first are not built: build
#   them only if Phase 0 reads INTERFERENCE / ADDRESSING-with-babi_xb-null.
#
# babi / babi_ctrl (2026-11-29, probe_plan_20261129.md Phase 1, L1): the
# BABILong-format recall limb and its matched control, on
# data/pg19fw50_babi_train_len4096 (bash pace/pm_prep_packs.sh builds it).
#   babi       branches cortex-pm/pm-v2capwarm-long/checkpoint_44558 (the 48 h
#              v2 run, not 38,146) with ITS flags: gated_v2 independent, beta
#              0.25, E cap, warm-up.  2,000 updates, batch 4, LR x0.1 -- the
#              limb recipe.  Stop step 46558.
#   babi_ctrl  c-chunked@38146 on the same pack (stop 40146).  It sees only the
#              question chunk, so it learns the format and answers from the
#              window: the out-of-window floor the gate reads babi against.
#   The two branch points differ by v2-long's 6,412 batch-32 updates; the
#   control never had them.  Disclose it with any result.
#   Fix 1 of the plan: a QA loss only the carry can pay for (facts outside the
#   question chunk), so it is also what lifts the capability floor (fact in
#   window: qa1 top-1 0.23 / 0.20) that keeps every raw BABILong number at
#   chance.  The conditional limbs (L1+age / +contrast / +sel) branch the
#   same way once Phase 0 picks one.
#
# v2capwarm (2026-11-02, v2_buffer_handoff.md Part B): memory turns harmful
# from chunk ~27 on 202-chunk books, and deep E rows decode to one input-
# independent vocabulary.  Three changes at once, read against `both`:
#   --cortex.prefix_memory gated_v2   hard keep/replace: a stored row is kept
#                                     bit-identical or replaced, never blended
#                                     (paired: E and Z move together)
#   --cortex.e_store_norm_target E_CAP  stored E pinned at its trained-depth
#                                     length (82.1-82.8 at chunks 2-8, PG-19
#                                     drift on 38,146), now IN TRAINING
#   --cortex.warm_p WARM_P            each micro-batch continues the previous
#                                     one's detached memory with prob WARM_P
#                                     (up to WARM_MAX chunks of history), so
#                                     training sees chunks 9..64 for free
# At WARM_P 0.75, ~28% of rows still start empty (resets at the cap included;
# start-depth share pi_0 p^k, k = 0..7 laps of 8 chunks) and ~24% start 32+ deep.
# v2 starts as FIFO, which on the local smoke cost ~0.2 nats at chunk 8 vs
# the trained blend: a null after 2,000 updates at x0.1 LR is weak evidence.
#
# v2capwarm-stfix (2026-11-09), the 2,000-update check before v2_long.sbatch:
#   sbatch --array=8 --export=ALL,RUN_SUFFIX=-stfix,V2_AGE_PRIOR=0.25 pace/pm_limbs.sbatch
# pm-v2capwarm read: depth failure gone (never harmful to chunk 202), but
# v2_replace_rate stayed 1.000 and learned/age reached only 0.66, i.e. FIFO.
# Two reasons, both fixed for this run: the straight-through surrogate put
# (replaced - kept) on every slot of the class, mostly the shift of the newer
# rows, which the read barely sees (now: new - dropped on the one slot that
# changes, buffers.py _select); and beta 1.0 holds the new-vs-oldest gap at
# 4 beta, where sigmoid' is 0.018 (beta 0.25: gap 1.0, sigmoid' 0.20; still
# FIFO at init).  Read v2_evict_oldest_rate (1.0 = FIFO), not the replace
# rate, which only drops below 1 once the learned gap reaches ~L x beta.
# RESULT 2026-11-10 (15399193_8): it left FIFO (replace 0.531, evict-oldest
# 0.25, learned/age 2.27, Z rank 6.0 vs 3.5) but the paired training loss
# rose to +0.058 in the last quarter, still accelerating.  v2_long pins FIFO.
# WHY (local_probes/eviction_estimator_probe.py, 38,146 read at FIFO, 288
# steady-state class decisions, true next-chunk effect of each flip in fp32):
# the contested-slot surrogate got the decision's sign right 0.52 [0.46,0.58]
# -- chance -- so 11x more gradient drove the score to coin-flip decisions.
# The original (replaced - kept) got 0.62 [0.57,0.67], Spearman +0.37: the
# read is NOT order-blind within a class, and that line is the exact path
# between the two outcomes.  The surrogate is reverted (buffers.py).
#
# v2capwarm-b025 (2026-11-10), the next check: the original surrogate, now
# with beta 0.25 so its gradient is not choked (pm-v2capwarm's beta 1.0 left
# it at learned/age 0.66 after 2,000 updates, harmless but inert):
#   sbatch --array=8 --export=ALL,RUN_SUFFIX=-b025,V2_AGE_PRIOR=0.25 pace/pm_limbs.sbatch
# Read it on the paired training loss against pm-v2capwarm (tools as for
# stfix) and on v2_evict_oldest_rate, then the read-out against both.
#
# v2capwarm-b025ind, its twin with V2_PAIRING=independent (one score head per
# channel; E row r and Z row r may come from different chunks).  At FIFO the
# two pairings are identical, so this only differs once eviction is learned:
# read it against b025, which it pairs with step for step.
#   sbatch --array=8 --export=ALL,RUN_SUFFIX=-b025ind,V2_AGE_PRIOR=0.25,V2_PAIRING=independent pace/pm_limbs.sbatch
#
# carrydrop (2026-10-30): the battery left the no-carry penalty (+0.080 on
# chunk 1 AND on chunks 2-8 run without carry; the whole MC gap) standing as
# a TRAINING-ALLOCATION effect by elimination: borrowed/fixed carries make it
# worse, lownorm did not move it, no limb moved chunk 1.  Only chunk 1 -- 1/8
# of every row's loss -- ever trains the no-carry mode.  --cortex.carry_dropout
# OMITS the whole read (E and Z columns) on CARRYDROP_P of forwards, so that
# share rises to 1/8 + 7/8 x p (0.56 at p 0.5).  Omitted, not zeroed: edrop's
# zero columns still take softmax mass, which is why it never tested this.
# Read against `both`: chunk-1 NLL and MC should move toward the control if
# allocation is the cause; chunks 2+ show the price.  A null after 2,000
# updates at x0.1 LR is weak evidence (the penalty grew over 26,700 updates).
#
# WHY TRAINED LIMBS AND NOT MORE ABLATIONS (2026-10-28)
# -----------------------------------------------------
# cortex-final trained with e_dropout 0.0 and never saw E switched off, so every
# E-off cell of the 5B 2x2 is out of distribution (score_j5.py:66-73's rule).
# E_main, Z_alone and the interaction -- i.e. the complement-vs-substitute
# question the dual channel exists to answer -- are unanswerable from the two
# trained arms.  J5 answered the same problem by TRAINING one limb per cell.
# This does that again, on the model being presented.
#
#   both        no change.  THE comparison for every other limb: it absorbs the
#               re-warm, the extra 32.8M tokens and the batch-4 noise, so a limb
#               is only ever read against `both`, never against 38,146.
#   eonly       --cortex.latent_carry_read false   (Z's columns are zeros)
#   zonly       --cortex.e_carry_read false        (E's spliced rows are zeros)
#   edrop       --cortex.e_dropout 0.25            (E blanked on 25% of rows)
#               One model in which all four 2x2 cells are in distribution, so
#               E_main / Z_alone / the interaction become readable without a
#               cross-limb comparison.
#   recall      `both` on a recall-supervised mix: a fact 2-7 chunks before a
#               probe at the row's end, so the answer is reachable ONLY through
#               the carry.  The causal test for "is the short memory horizon
#               the OBJECTIVE or the ARCHITECTURE": E's forget gate trained to
#               0.17 and Z's to 0.45 on next-token loss over PG-19/FineWeb,
#               which never pays for retention past ~1 lap.  If the gates move
#               toward retention and BABILong's gold-outside-window subset
#               improves, the ring CAN hold it and the data never asked.
#   recall_ctrl the c-chunked control on the same recall pack.  It cannot see
#               across chunks, so its probe score is the answer-prior floor.
#   lownorm     E AND Z spliced at TOKEN scale: --cortex.e_read_norm_target and
#               latent_read_znorm_target both LOWNORM_TARGET (4.5 = the
#               frequency-weighted ||wte|| row norm on PG-19 tokens, measured
#               2026-10-29) instead of E unscaled at ~84 and Z at 78.9.
#               SandwichBlock reads raw x, so the carry's V is ~18x a token's
#               and the coda puts 57-72% of real-token attention mass on it
#               (local probe, 8 PG-19 test books).  The test of "the chunk-1
#               tax is the weights adapting to a carry 18x too loud": read
#               chunk 1 and MC against `both`.  A continuation, so a null may
#               mean "2,000 updates cannot unlearn it", not "scale is not it".
#
# eonly IS A MEASUREMENT, NOT A SHIP CANDIDATE.  Z stays in cortex-final
# (feedback_z_required); this limb exists to price E alone in distribution.
#
# BRANCH POINT: checkpoint_38146 (Henry, 2026-10-28) -- the model on the slides.
#
# THE LR -- THIS IS THE PART THAT IS EASY TO GET WRONG
# ----------------------------------------------------
# --branch_path restores weights but CONTINUES the parent's LR scheduler and
# step counter (train.py:63-71).  The 5B schedule ended at min_lr_ratio x peak
# = 0.1% of peak, so an inherited schedule trains 2,000 updates at LR ~ 0 and
# returns six copies of 38,146.  So:
#   --ignore_past_scheduler true   a FRESH warmup_stable_decay schedule
#   MAX_STEPS = PARENT + CELL + 1  the horizon the fresh schedule is sized to.
#                                  Decay starts at (1 - cooldown) x MAX_STEPS
#                                  scheduler steps = ~16,000, so the 2,000 run
#                                  here sit in the STABLE phase after a 96-step
#                                  warmup: a constant LR, identical across limbs.
#   + 1                            train.py checks max_steps BEFORE stop_at_step
#                                  and the max_steps exit does NOT save
#                                  (train.py:2540 vs 2549).  With them equal, the
#                                  limb ends with no chkpt.pt and round 2 has
#                                  nothing to load.  One past it, the stop exit
#                                  fires and writes checkpoint_$STOP/chkpt.pt.
#   LR_SCALE 0.1                   x the 5B peaks (lr 5e-5, muon 1e-3, memory
#                                  5e-4).  100x the LR the parent ended at,
#                                  10x under its peak: enough for a one-channel
#                                  limb to adapt in 2,000 updates without
#                                  un-annealing the backbone.  J-arms ran at the
#                                  full peak, but they branched mid-schedule.
# The recurrence ramp is NOT reset (only the LR scheduler is): the restored
# ramp sits past its 0.25 x MAX_STEPS warmup, i.e. at full mean recurrence 8.
#
# BUDGET: 2,000 updates x 4 rows x 4,096 = 32.8M tokens, J-arms' exact budget.
# Measured cortex rate at this geometry 5,077-6,552 tok/s (job 13662406_2), so
# ~1.6-1.8 h of training + ~10 min load/save.  The control is ~25% slower per
# token (it holds 8 chunks to cortex's 4, mbs 1).  6 h wall is 3x margin.
#
# A NULL IS AMBIGUOUS, A POSITIVE IS CONCLUSIVE.  Same caveat as rung1
# EPOCHS=1: 32.8M tokens of adaptation after a finished cosine.  `zonly`
# failing to carry could be "Z cannot" or "Z did not learn to in 2,000 steps".
#
# DATA ORDER.  A branch reads its pack from row 0 under a permutation that is a
# function of (seed, len(dataset)).  At the run's own seed 74 the cortex limbs
# would re-walk EXACTLY the rows the 5B run consumed first after step 11,450.
# SEED 75 draws a fresh permutation of the same pack, identical for every limb,
# so the limbs' training losses still pair step for step
# (paired-update-loss-contrast).
#
# ZNORM_TARGET 78.9 is what the parent trained at from 11,450 on (re-measured
# 2026-10-03, walk 78.9 vs diag 78.4); a branch that does not move the
# lineage reuses it, and the gate below checks ||E|| stayed within 15%.
#
# ROUND 2 reads every limb in ITS OWN cell (j5's rule):
#   both, recall   E1Z1          eonly   E1Z0          zonly   E0Z1
#   edrop          all four cells (that is why it exists)
# ============================================================================

cd $SLURM_SUBMIT_DIR

ARM=cortex                            # final5b_shared reads it; reset per limb
source pace/final_5b_common.sh
OUT_DIR=${OUT_DIR:-cortex-pm}         # its own wandb project and scratch dir
final5b_shared

LIMBS=(both eonly zonly edrop recall recall_ctrl lownorm carrydrop v2capwarm babi babi_ctrl babi_age babi_xb babi_distill babi_rowdrop ctltext)
IDX=${SLURM_ARRAY_TASK_ID:-0}
LIMB=${LIMBS[$IDX]}
if [ -z "$LIMB" ]; then echo "no limb at index $IDX (use --array=0-15)"; exit 0; fi
# babi branches the 48 h v2 run, so it is rebuilt with that run's knobs
# (score-head count = pairing; a mismatch would not load) and its step.
case "$LIMB" in babi|babi_age|babi_xb|babi_distill|babi_rowdrop) IS_BABI=1 ;; *) IS_BABI="" ;; esac
XB_FRAC=${XB_FRAC:-0.25}
ROWDROP_P=${ROWDROP_P:-0.5}
DISTILL_LAMBDA=${DISTILL_LAMBDA:-1.0}
# babi_distill re-run (2026-12-04, header): defaults = the original limb.
# DISTILL_FROM = the teacher probe's decision.json; it sets the teacher's
# slice and carry, and a probe that did not pass refuses the run.
DISTILL_PREV=512; DISTILL_CARRY=prev
DISTILL_FROZEN=${DISTILL_FROZEN:-false}
DISTILL_RAMP=${DISTILL_RAMP:-0}
if [ "$LIMB" = "babi_distill" ] && [ -n "${DISTILL_FROM:-}" ]; then
    DEC=$(python -c 'import json, sys
d = json.load(open(sys.argv[1]))
if not (d.get("pass") and d.get("sanity_ok")):
    sys.exit("teacher probe did not pass")
print(d["distill_prev_tokens"], d["distill_teacher_carry"])' "$DISTILL_FROM") \
        || { echo "REFUSING: DISTILL_FROM=$DISTILL_FROM is missing or not a pass"; exit 1; }
    read -r DISTILL_PREV DISTILL_CARRY <<< "$DEC"
    echo "    teacher from $DISTILL_FROM: last $DISTILL_PREV tokens of chunk g-1, carry $DISTILL_CARRY"
fi
if [ -n "$IS_BABI" ]; then
    PARENT_STEP=${PARENT_STEP:-44558}
    V2_PAIRING=independent; V2_AGE_PRIOR=0.25
fi
# FROM_BABI=1 (header): branch the trained babi limb at 46558, not v2-long.
FROM_BABI=${FROM_BABI:-}
BABI_ROWS_READ=8000                   # babi's cursor: its 2,000 updates x 4 rows
if [ -n "$FROM_BABI" ]; then
    case "$LIMB" in babi|babi_rowdrop) ;; *)
        echo "FROM_BABI=1 is for babi (continued) and babi_rowdrop, not $LIMB"; exit 1 ;; esac
    [ -n "${RUN_SUFFIX:-}" ] || {
        echo "FROM_BABI=1 needs a RUN_SUFFIX: without one it would write into pm-$LIMB"; exit 1; }
    [ "${LIMB_SEED:-75}" = "75" ] || {
        echo "FROM_BABI=1 continues babi's seed-75 permutation; LIMB_SEED=$LIMB_SEED reads other rows"; exit 1; }
    PARENT_STEP=46558
fi
# FROM_FB=1 (header): branch pm-babi-fb@48558 on a fresh pack (step 5, task mix).
FROM_FB=${FROM_FB:-}
KEEP_NOVEL=${KEEP_NOVEL:-0}
AGE_POS=${AGE_POS:-}
TASK_MIX=${TASK_MIX:-}
KEEP_POLICY=${KEEP_POLICY:-0}
SPAN=${SPAN:-1}
BABI_SHARE=${BABI_SHARE:-}
ANSWER_WEIGHT=${ANSWER_WEIGHT:-30}
FB_RUN=${FB_RUN:-pm-babi-fb}
if [ -n "$FROM_FB" ]; then
    [ "$LIMB" = "babi" ] || { echo "FROM_FB=1 is for babi (--array=9), not $LIMB"; exit 1; }
    [ -z "$FROM_BABI" ] || { echo "FROM_FB=1 and FROM_BABI=1: pick one branch point"; exit 1; }
    [ -n "${RUN_SUFFIX:-}" ] || {
        echo "FROM_FB=1 needs a RUN_SUFFIX: without one it would write into pm-babi"; exit 1; }
    [ "${LIMB_SEED:-75}" = "75" ] || {
        echo "FROM_FB=1 limbs pair on seed 75's order of the pack; LIMB_SEED=$LIMB_SEED breaks it"; exit 1; }
    PARENT_STEP=48558
    BABI_DATA=data/pg19fw50_babifar_train_len4096
    PACK_TASKS=qa1,qa2
    if [ -n "$TASK_MIX" ]; then
        BABI_DATA=data/pg19fw50_babimix_train_len4096
        PACK_TASKS=qa1,qa2,qa4,qa6,qa9,qa10
    fi
    if [ "$SPAN" != "1" ]; then
        { [ "$SPAN" = "4" ] && [ -z "$TASK_MIX" ]; } || {
            echo "SPAN=$SPAN TASK_MIX=$TASK_MIX: only the qa1/qa2 SPAN=4 pack is built"; exit 1; }
        BABI_DATA=data/pg19fw50_babispan4_train_len4096
    fi
    if [ -n "$BABI_SHARE" ]; then
        { [ -z "$TASK_MIX" ] && [ "$SPAN" = "1" ]; } || {
            echo "BABI_SHARE=$BABI_SHARE picks its own pack: not with TASK_MIX or SPAN"; exit 1; }
        case "$BABI_SHARE" in 100|25|0) ;; *)
            echo "BABI_SHARE=$BABI_SHARE: only the 100, 25 and 0 packs are built"; exit 1 ;; esac
        BABI_DATA=data/pg19fw50_babishare${BABI_SHARE}_train_len4096
    fi
elif [ "$KEEP_NOVEL" != "0" ] || [ -n "$AGE_POS" ] || [ -n "$TASK_MIX" ] \
        || [ "$KEEP_POLICY" != "0" ] || [ "$SPAN" != "1" ] || [ -n "$BABI_SHARE" ]; then
    echo "KEEP_NOVEL / AGE_POS / TASK_MIX / KEEP_POLICY / SPAN / BABI_SHARE are FROM_FB=1 limbs"; exit 1
fi
if [ "$KEEP_POLICY" != "0" ] && { [ "$KEEP_NOVEL" != "0" ] || [ -n "$AGE_POS" ]; }; then
    echo "KEEP_POLICY=1 is the learned eviction: not with KEEP_NOVEL or AGE_POS"; exit 1
fi
if { [ "$KEEP_POLICY" = "0" ] && [ "$SPAN" != "1" ]; } || { [ "$KEEP_POLICY" != "0" ] && [ "$SPAN" = "1" ]; }; then
    echo "SPAN=4 and KEEP_POLICY=1 go together: the span pack would teach an unfrozen model to"
    echo "ignore its memory, and the policy has nothing to learn from 8-chunk stories"; exit 1
fi
if [ "$FB_RUN" != "pm-babi-fb" ] && [ "$KEEP_POLICY" = "0" ]; then
    echo "FB_RUN=$FB_RUN holds a fitted keep policy: it needs KEEP_POLICY=1"; exit 1
fi
if [ -n "$AGE_POS" ] && [ "$KEEP_NOVEL" = "0" ]; then
    echo "AGE_POS=1 reads ages off the novelty buffer's record: it needs KEEP_NOVEL"; exit 1
fi
# WRITE_LOCAL / WRITE_W (header): one write change per limb, babi from babi only.
WRITE_LOCAL=${WRITE_LOCAL:-}
WRITE_W=${WRITE_W:-16}
if [ -n "$WRITE_LOCAL" ] || [ "$WRITE_W" != "16" ]; then
    { [ -n "$FROM_BABI" ] && [ "$LIMB" = "babi" ]; } || {
        echo "WRITE_LOCAL / WRITE_W are babi limbs with FROM_BABI=1 (twin pm-babi-fb)"; exit 1; }
    [ -n "$WRITE_LOCAL" ] && [ "$WRITE_W" != "16" ] && {
        echo "WRITE_LOCAL and WRITE_W together: one change per limb"; exit 1; }
    case "$WRITE_W" in 4|8|16) ;; *) echo "WRITE_W=$WRITE_W: 4 or 8 (must divide the 64 slots)"; exit 1 ;; esac
fi
# THE FINAL RETRAIN (header, 2026-12-31): KEEP_MODE, FROM_REPLACE2, FROM_CTLTEXT.
KEEP_MODE=${KEEP_MODE:-}
if [ -n "$KEEP_MODE" ]; then
    case "$KEEP_MODE" in ladder|rr|global) ;; *) echo "KEEP_MODE=$KEEP_MODE: ladder, rr or global"; exit 1 ;; esac
    case "$LIMB" in v2capwarm|babi) ;; *) echo "KEEP_MODE is for v2capwarm and babi, not $LIMB"; exit 1 ;; esac
    { [ "$KEEP_NOVEL" = "0" ] && [ "$KEEP_POLICY" = "0" ] && [ -z "$AGE_POS" ]; } || {
        echo "KEEP_MODE is its own E eviction: not with KEEP_NOVEL / KEEP_POLICY / AGE_POS"; exit 1; }
    KEEP_NOVEL=3                      # the rule's on switch (buffers.py); the gate checks it
fi
FROM_REPLACE2=${FROM_REPLACE2:-}
FROM_CTLTEXT=${FROM_CTLTEXT:-}
REPLACE2_RUN=${REPLACE2_RUN:-pm-v2capwarm-replace2}
CTLTEXT_RUN=${CTLTEXT_RUN:-pm-ctltext}
TAPER_SPLIT=${TAPER_SPLIT:-3000}      # bAbI updates before plain text; 4000 = no text phase
TEXT_DATA=${TEXT_DATA:-data/pg19fw50_babishare0_train_len4096}
TASK2=""
if [ -n "$FROM_REPLACE2$FROM_CTLTEXT" ]; then
    [ -n "$FROM_REPLACE2" ] && [ -n "$FROM_CTLTEXT" ] && { echo "FROM_REPLACE2 and FROM_CTLTEXT: one per run"; exit 1; }
    [ -n "$FROM_REPLACE2" ] && [ "$LIMB" != "babi" ] && { echo "FROM_REPLACE2=1 is babi (--array=9), not $LIMB"; exit 1; }
    [ -n "$FROM_CTLTEXT" ] && [ "$LIMB" != "babi_ctrl" ] && { echo "FROM_CTLTEXT=1 is babi_ctrl (--array=10), not $LIMB"; exit 1; }
    [ -z "$FROM_BABI$FROM_FB" ] || { echo "FROM_REPLACE2 / FROM_CTLTEXT: not with FROM_BABI / FROM_FB"; exit 1; }
    [ -n "${RUN_SUFFIX:-}" ] || { echo "FROM_REPLACE2 / FROM_CTLTEXT need a RUN_SUFFIX"; exit 1; }
    PARENT_STEP=44558
    CELL_STEPS=${CELL_STEPS:-4000}
    { [ "$TAPER_SPLIT" -gt 0 ] && [ "$TAPER_SPLIT" -le "$CELL_STEPS" ]; } || {
        echo "TAPER_SPLIT=$TAPER_SPLIT must be in 1..CELL_STEPS ($CELL_STEPS)"; exit 1; }
    TASK2=1
fi
# CHANNEL=eonly|zonly (2026-12-31, Tier 3): Cortex-2 with one memory channel's READ
# off for its 4,000 task updates -- tab:channels on the final recipe (both =
# Cortex-2 itself).  Both channels are still written; only the read is off.
CHANNEL=${CHANNEL:-}
if [ -n "$CHANNEL" ]; then
    case "$CHANNEL" in eonly|zonly) ;; *) echo "CHANNEL=$CHANNEL: eonly or zonly"; exit 1 ;; esac
    [ -n "$FROM_REPLACE2" ] || { echo "CHANNEL is for the final task run (FROM_REPLACE2=1)"; exit 1; }
fi

PARENT_STEP=${PARENT_STEP:-38146}
CELL_STEPS=${CELL_STEPS:-2000}
STOP_AT_STEP=$(( PARENT_STEP + CELL_STEPS ))
LIMB_MAX_STEPS=$(( STOP_AT_STEP + 1 ))     # see "+ 1" in the header
LIMB_BATCH=${LIMB_BATCH:-4}
LR_SCALE=${LR_SCALE:-0.1}
SEED=${LIMB_SEED:-75}
ZNORM_TARGET=${ZNORM_TARGET:-78.9}
LOWNORM_TARGET=${LOWNORM_TARGET:-4.5}
CARRYDROP_P=${CARRYDROP_P:-0.5}
E_CAP=${E_CAP:-82}
WARM_P=${WARM_P:-0.75}
WARM_MAX=${WARM_MAX:-56}
V2_AGE_PRIOR=${V2_AGE_PRIOR:-1.0}
V2_PAIRING=${V2_PAIRING:-paired}      # independent: E and Z keep/replace apart (one score head each)
case "$V2_PAIRING" in paired|independent) ;; *) echo "V2_PAIRING must be paired|independent, got '$V2_PAIRING'"; exit 1 ;; esac
[ -n "$KEEP_MODE" ] && [ "$V2_PAIRING" != "independent" ] && {
    echo "KEEP_MODE changes E's rows only: it needs V2_PAIRING=independent"; exit 1; }
# pace/v2_long.sbatch reuses this file for a wall-limited run: it sets
# LIMB_SAVE_INTERVAL (resumable every 2 x) and, on later links, RESUME_PATH.
LIMB_SAVE_INTERVAL=${LIMB_SAVE_INTERVAL:--1}   # not SAVE_INTERVAL: final5b_shared defaults that to 300
# babi limbs: a resumable checkpoint at exactly +CELL_STEPS/2 for the gate's
# "not eroding" row (R at 1,000 vs 2,000 updates).  train.py saves resumable at
# ABSOLUTE steps divisible by 2 x save_interval, so the interval is half the
# midpoint step (44558+1000 and 38146+1000 are both even).
if [ -n "$IS_BABI" ] || [ "$LIMB" = "babi_ctrl" ]; then
    MID_STEP=$(( PARENT_STEP + CELL_STEPS / 2 ))
    [ $(( MID_STEP % 2 )) -eq 0 ] || { echo "ERROR: midpoint step $MID_STEP is odd: no save_interval lands on it"; exit 1; }
    [ "$LIMB_SAVE_INTERVAL" = "-1" ] && LIMB_SAVE_INTERVAL=$(( MID_STEP / 2 ))
fi
RESUME_PATH=${RESUME_PATH:-}
# lownorm moves Z's target too, so ARM_ARGS below carries ONE znorm flag.
[ "$LIMB" = "lownorm" ] && ZNORM_TARGET=$LOWNORM_TARGET
RECALL_DATA=${RECALL_DATA:-data/pg19fw50_recall_train_len4096}
BABI_DATA=${BABI_DATA:-data/pg19fw50_babi_train_len4096}
DIAG_INTERVAL=${DIAG_INTERVAL:-25}

LR_L=$(python -c "print('%g' % (5e-5 * $LR_SCALE))")
MUON_L=$(python -c "print('%g' % (1e-3 * $LR_SCALE))")
MEM_L=$(python -c "print('%g' % (5e-4 * $LR_SCALE))")

case "$LIMB" in
    recall_ctrl|babi_ctrl|ctltext) PARENT_RUN=c-chunked; MICRO_BS=1 ;;
    *)           PARENT_RUN=cortex-final; MICRO_BS=2 ;;
esac
[ "$SPAN" != "1" ] && MICRO_BS=1
case "$LIMB" in
    recall|recall_ctrl) DATA_PATH=$RECALL_DATA ;;
    babi|babi_ctrl|babi_age|babi_xb|babi_distill|babi_rowdrop) DATA_PATH=$BABI_DATA ;;
    *)                  DATA_PATH=$MIX_DATA ;;
esac
BRANCH_PATH="cortex-5b/$PARENT_RUN/checkpoint_$PARENT_STEP"
[ -n "$IS_BABI" ] && BRANCH_PATH="$OUT_DIR/pm-v2capwarm-long/checkpoint_$PARENT_STEP"
[ -n "$FROM_BABI" ] && BRANCH_PATH="$OUT_DIR/pm-babi/checkpoint_$PARENT_STEP"
[ -n "$FROM_FB" ] && BRANCH_PATH="$OUT_DIR/$FB_RUN/checkpoint_$PARENT_STEP"
[ -n "$FROM_REPLACE2" ] && BRANCH_PATH="$OUT_DIR/$REPLACE2_RUN/checkpoint_$PARENT_STEP"
[ -n "$FROM_CTLTEXT" ] && BRANCH_PATH="$OUT_DIR/$CTLTEXT_RUN/checkpoint_$PARENT_STEP"
RUN_NAME=pm-${LIMB}${RUN_SUFFIX:-}

[ -f "$BRANCH_PATH/chkpt.pt" ] || { echo "ERROR: no chkpt.pt under $BRANCH_PATH"; exit 1; }
# WRITE_W: summary_emb is the one W-shaped weight; keep its first WRITE_W rows
if [ "$WRITE_W" != "16" ] && [ -z "$RESUME_PATH" ]; then
    SLICED="${BRANCH_PATH}_w$WRITE_W"
    [ -f "$SLICED/chkpt.pt" ] || python tools/slice_summary_emb.py --src "$BRANCH_PATH"         --dst "$SLICED" --n_vec "$WRITE_W" || { echo "ERROR: slicing summary_emb failed"; exit 1; }
    BRANCH_PATH=$SLICED
fi
[ -d "$DATA_PATH" ] || { echo "ERROR: no such pack: $DATA_PATH"
    case "$DATA_PATH" in "$RECALL_DATA"|"$BABI_DATA") echo "  build it first: bash pace/pm_prep_packs.sh" ;; esac
    exit 1; }
# Branch from the parent on the first link; a later link resumes this run
# (optimizer, the fresh schedule, data cursor and step all restored).
CHAIN="--branch_path $BRANCH_PATH --ignore_past_scheduler true"
[ -n "$FROM_BABI" ] && CHAIN="$CHAIN --branch_keep_data_position true"
# the final retrain: the parent's moments, no restart shock (same param set)
[ -n "$TASK2" ] && CHAIN="$CHAIN --branch_keep_optimizer true"
if [ -n "$RESUME_PATH" ]; then
    [ -f "$RESUME_PATH/chkpt.pt" ] || { echo "ERROR: no chkpt.pt under RESUME_PATH=$RESUME_PATH"; exit 1; }
    case "$RESUME_PATH" in
        "$OUT_DIR/$RUN_NAME"/checkpoint_*) ;;
        *) echo "ERROR: RESUME_PATH=$RESUME_PATH is not a checkpoint of $OUT_DIR/$RUN_NAME"; exit 1 ;;
    esac
    CHAIN="--resume_path $RESUME_PATH"
fi
if [ -n "${WALL_LIMITED:-}" ] && [ -z "$RESUME_PATH" ] && ls -d "$OUT_DIR/$RUN_NAME"/checkpoint_* >/dev/null 2>&1; then
    echo "ERROR: $OUT_DIR/$RUN_NAME already has checkpoints; a first link would branch"
    echo "  over them.  Resume with RESUME_PATH=..., or start fresh with RUN_SUFFIX=..."; exit 1
fi
if [ -e "$OUT_DIR/$RUN_NAME/checkpoint_$STOP_AT_STEP/chkpt.pt" ]; then
    echo "ERROR: $OUT_DIR/$RUN_NAME already finished.  Pass RUN_SUFFIX=-b to run"
    echo "  a second copy rather than overwrite the first."; exit 1
fi
# The pack must hold CELL_STEPS x LIMB_BATCH rows or the exhaustion guard
# fires at the end of a 2-hour job.  FROM_BABI starts babi's cursor in: its
# 16,000-row pack holds exactly babi's 8,000 + these 8,000 (margin 1.0: the
# stop fires on the last row, before the loader can run dry).
PACK_ARGS=""
[ -n "$FROM_BABI" ] && PACK_ARGS="--resume_rows $BABI_ROWS_READ --margin 1.0"
if [ -n "$TASK2" ]; then
    # two packs, one run: bAbI to SWITCH_STEP, then resume onto plain text
    # (the loader permutes rows, so a share schedule inside one pack can't be ordered)
    SWITCH_STEP=$(( PARENT_STEP + TAPER_SPLIT ))
    python tools/check_pack.py --data "$DATA_PATH" --steps "$TAPER_SPLIT" \
        --batch_size "$LIMB_BATCH" || { echo "REFUSING: bAbI pack too small"; exit 1; }
    if [ "$SWITCH_STEP" -lt "$STOP_AT_STEP" ]; then
        [ -d "$TEXT_DATA" ] || { echo "ERROR: no such pack: $TEXT_DATA"; exit 1; }
        python tools/check_pack.py --data "$TEXT_DATA" --steps $(( CELL_STEPS - TAPER_SPLIT )) \
            --batch_size "$LIMB_BATCH" || { echo "REFUSING: text pack too small"; exit 1; }
    fi
else
python tools/check_pack.py --data "$DATA_PATH" --steps "$CELL_STEPS" \
    --batch_size "$LIMB_BATCH" $PACK_ARGS || { echo "REFUSING: pack too small"; exit 1; }
fi
if [ -n "$FROM_FB" ]; then
    PACK_WANT="--expect_far 0.5 --expect_stale 0.75"
    [ "$SPAN" != "1" ] && PACK_WANT="--span $SPAN --expect_stale 0.75"
    [ -n "$BABI_SHARE" ] && PACK_WANT="--expect_frac $(python -c "print($BABI_SHARE / 100)")"
    python tools/check_babi_pack.py --data "$DATA_PATH" --tokenizer "$MODEL" \
        $PACK_WANT --tasks "$PACK_TASKS" \
        || { echo "REFUSING: $DATA_PATH is not the pack this limb pre-registered"; exit 1; }
fi

if [ "$LIMB" = "recall_ctrl" ] || [ "$LIMB" = "babi_ctrl" ] || [ "$LIMB" = "ctltext" ]; then
    ARM_ARGS="--cortex.use_memory false"
else
    # VERBATIM cortex_final_5b.sbatch's ARM_ARGS (tests/test_pm_limbs.py pins
    # it), then ONE per-limb flag appended last so it wins.
    ARM_ARGS="--cortex.use_memory true"
    ARM_ARGS="$ARM_ARGS --cortex.memory_lr $MEM_L --cortex.memory_slots 0"
    ARM_ARGS="$ARM_ARGS --cortex.prefix_memory gated"
    ARM_ARGS="$ARM_ARGS --cortex.accum_vecs 16"
    ARM_ARGS="$ARM_ARGS --cortex.accum_max $(( 16 * CROSS_CHUNKS ))"
    ARM_ARGS="$ARM_ARGS --cortex.gate_slots 64"
    ARM_ARGS="$ARM_ARGS --cortex.gate_route ring --cortex.gate_norm tanh"
    ARM_ARGS="$ARM_ARGS --cortex.gate_init zero --cortex.gate_fill grow"
    ARM_ARGS="$ARM_ARGS --cortex.latent_carry true"
    ARM_ARGS="$ARM_ARGS --cortex.latent_encoding staggered_state"
    ARM_ARGS="$ARM_ARGS --cortex.latent_embed_frozen true"
    ARM_ARGS="$ARM_ARGS --cortex.latent_depth_rule absolute"
    ARM_ARGS="$ARM_ARGS --cortex.latent_depth_lo 1"
    ARM_ARGS="$ARM_ARGS --cortex.latent_depth_hi 9"
    ARM_ARGS="$ARM_ARGS --cortex.latent_renorm none"
    ARM_ARGS="$ARM_ARGS --cortex.latent_s0_read false"
    ARM_ARGS="$ARM_ARGS --cortex.latent_read embeds"
    ARM_ARGS="$ARM_ARGS --cortex.latent_read_znorm rms"
    ARM_ARGS="$ARM_ARGS --cortex.latent_read_znorm_target $ZNORM_TARGET"
    ARM_ARGS="$ARM_ARGS --cortex.latent_read_scramble false"
    ARM_ARGS="$ARM_ARGS --cortex.carry_grad_chunks 4"
    ARM_ARGS="$ARM_ARGS --cortex.window_backward true"
    ARM_ARGS="$ARM_ARGS --cortex.prefix_eos_reset false --cortex.prefix_pos tail"
    ARM_ARGS="$ARM_ARGS --cortex.freeze_loop false"
    case "$LIMB" in
        eonly) READ="--cortex.e_carry_read true  --cortex.latent_carry_read false --cortex.e_dropout 0.0" ;;
        zonly) READ="--cortex.e_carry_read false --cortex.latent_carry_read true  --cortex.e_dropout 0.0" ;;
        edrop) READ="--cortex.e_carry_read true  --cortex.latent_carry_read true  --cortex.e_dropout 0.25" ;;
        lownorm) READ="--cortex.e_carry_read true --cortex.latent_carry_read true --cortex.e_dropout 0.0 --cortex.e_read_norm_target $LOWNORM_TARGET" ;;
        carrydrop) READ="--cortex.e_carry_read true --cortex.latent_carry_read true --cortex.e_dropout 0.0 --cortex.carry_dropout $CARRYDROP_P" ;;
        v2capwarm|babi|babi_age|babi_xb|babi_distill|babi_rowdrop) READ="--cortex.e_carry_read true --cortex.latent_carry_read true --cortex.e_dropout 0.0 --cortex.prefix_memory gated_v2 --cortex.v2_pairing $V2_PAIRING --cortex.e_store_norm_target $E_CAP --cortex.warm_p $WARM_P --cortex.warm_max_chunks $WARM_MAX --cortex.v2_age_prior $V2_AGE_PRIOR" ;;
        *)     READ="--cortex.e_carry_read true  --cortex.latent_carry_read true  --cortex.e_dropout 0.0" ;;
    esac
    [ -n "$KEEP_MODE" ] && READ="$READ --cortex.v2_keep_novel_mode $KEEP_MODE"
    [ "$CHANNEL" = "eonly" ] && READ=${READ/--cortex.latent_carry_read true/--cortex.latent_carry_read false}
    [ "$CHANNEL" = "zonly" ] && READ=${READ/--cortex.e_carry_read true/--cortex.e_carry_read false}
    [ -n "$KEEP_MODE" ] && [ "$LIMB" = "v2capwarm" ] && READ="$READ --cortex.v2_keep_novel $KEEP_NOVEL"
    case "$LIMB" in
        babi_age) READ="$READ --cortex.carry_age_pos true" ;;
        babi_xb)  READ="$READ --cortex.carry_xbatch_frac $XB_FRAC" ;;
        babi_rowdrop) READ="$READ --cortex.carry_row_dropout $ROWDROP_P" ;;
        babi)
            [ -n "$WRITE_LOCAL" ] && READ="$READ --cortex.write_segments 4 --cortex.write_global 4 --cortex.write_margin 16"
            [ "$WRITE_W" != "16" ] && READ="$READ --cortex.accum_vecs $WRITE_W --cortex.accum_max $(( WRITE_W * CROSS_CHUNKS ))"
            [ "$KEEP_NOVEL" != "0" ] && READ="$READ --cortex.v2_keep_novel $KEEP_NOVEL"
            [ "$KEEP_POLICY" != "0" ] && READ="$READ --cortex.v2_keep_policy true --cortex.v2_keep_lr 5e-4 --cortex.v2_keep_only true"
            [ "$SPAN" != "1" ] && READ="$READ --cortex.warm_story_rows $SPAN --cortex.answer_weight $ANSWER_WEIGHT --cortex.carry_grad_chunks $CROSS_CHUNKS"
            [ -n "$AGE_POS" ] && READ="$READ --cortex.carry_age_pos true" ;;
        babi_distill) READ="$READ --cortex.distill_lambda $DISTILL_LAMBDA --cortex.distill_prev_tokens $DISTILL_PREV --cortex.distill_teacher_carry $DISTILL_CARRY --cortex.distill_frozen_teacher $DISTILL_FROZEN --cortex.distill_ramp_steps $DISTILL_RAMP" ;;
    esac
    ARM_ARGS="$ARM_ARGS $READ"
fi

echo "=== POST-MORTEM LIMB | limb=$LIMB | run=$OUT_DIR/$RUN_NAME ==="
echo "    branch:   $BRANCH_PATH  (step $PARENT_STEP -> stop $STOP_AT_STEP," \
     "schedule horizon $LIMB_MAX_STEPS, FRESH scheduler)"
echo "    data:     $DATA_PATH   (READ THIS LINE -- the only proof the pack arrived)"
echo "    batch:    $LIMB_BATCH rows x micro $MICRO_BS  ->" \
     "$(( CELL_STEPS * LIMB_BATCH * MAX_LENGTH )) tokens"
echo "    lr:       x$LR_SCALE of the 5B peaks -> lr $LR_L muon $MUON_L memory $MEM_L" \
     "(constant after 96 warmup steps)"
echo "    seed:     $SEED   znorm_target: $ZNORM_TARGET"
echo "    limb:     ${READ:-use_memory false}"
echo "    chain:    $CHAIN   saves every $LIMB_SAVE_INTERVAL (-1 = only at the end)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
git rev-parse --short HEAD 2>/dev/null | sed 's/^/    commit:   /'

# WALL_LIMITED (v2_long.sbatch): the timeout save fires 20 min before the
# wall and does NOT stop training, so the wall would kill this script before
# the gate.  Stop python ourselves 8 min before the wall, after that save.
PY_PREFIX=""
if [ -n "${WALL_LIMITED:-}" ]; then
    : "${WALL_SECS:?WALL_LIMITED needs WALL_SECS (the #SBATCH -t in seconds)}"
    PY_PREFIX="timeout --signal=TERM --kill-after=120 $(( WALL_SECS - SECONDS - 480 ))"
    echo "    wall:     python stops in $(( (WALL_SECS - SECONDS - 480) / 60 )) min" \
         "(the timeout save fires at 20 min left)"
fi
# $1 pack, $2 stop step, $3 chain (branch or resume flags)
train_link() {
$PY_PREFIX python train.py \
    --run_name $RUN_NAME \
    --out_path $OUT_DIR \
    --model_name $MODEL \
    --preprocessed_data_path $1 \
    --max_length $MAX_LENGTH \
    --epochs 1 \
    --max_steps $LIMB_MAX_STEPS \
    --stop_at_step $2 \
    --micro_batch_size $MICRO_BS \
    --batch_size $LIMB_BATCH \
    --optim_config.lr $LR_L \
    --scheduler_args.cooldown 0.6 \
    --scheduler_args.warmup_steps 96 \
    --muon.use_muon true \
    --muon.lr $MUON_L \
    --no_amp false \
    --max_grad_norm 1.0 \
    --compile false \
    --save_interval $LIMB_SAVE_INTERVAL \
    --save_n_mins_before_timeout 20 \
    --seed $SEED \
    --mean_recurrence_schedule.turn_on true \
    --mean_recurrence_schedule.warmup $RAMP_WARMUP \
    --mean_recurrence_schedule.max_mean_rec $MAX_MEAN_REC \
    --mean_recurrence_schedule.warmup_type "1-sqrt" \
    --cortex.cross_chunks $CROSS_CHUNKS \
    --cortex.eos_from_tokens true \
    --cortex.diag_interval $DIAG_INTERVAL \
    $ARM_ARGS \
    $3
}
if [ -z "$TASK2" ]; then
    train_link "$DATA_PATH" "$STOP_AT_STEP" "$CHAIN"; RC=$?
else
    # where this link starts: the parent, or a resume inside either phase
    AT=$PARENT_STEP; [ -n "$RESUME_PATH" ] && AT=${RESUME_PATH##*checkpoint_}
    RC=0
    if [ "$AT" -lt "$SWITCH_STEP" ]; then
        echo "    phase 1:  $DATA_PATH to $SWITCH_STEP"
        train_link "$DATA_PATH" "$SWITCH_STEP" "$CHAIN"; RC=$?
        CHAIN="--resume_path $OUT_DIR/$RUN_NAME/checkpoint_$SWITCH_STEP --reset_dataset_position true"
    elif [ "$AT" -eq "$SWITCH_STEP" ]; then
        CHAIN="$CHAIN --reset_dataset_position true"
    fi
    if [ $RC -eq 0 ] && [ "$SWITCH_STEP" -lt "$STOP_AT_STEP" ]; then
        [ -f "$OUT_DIR/$RUN_NAME/checkpoint_$SWITCH_STEP/chkpt.pt" ] || [ "$AT" -gt "$SWITCH_STEP" ] || {
            echo "ERROR: phase 1 left no checkpoint_$SWITCH_STEP"; RC=1; }
        if [ $RC -eq 0 ]; then
            echo "    phase 2:  $TEXT_DATA to $STOP_AT_STEP ($CHAIN)"
            train_link "$TEXT_DATA" "$STOP_AT_STEP" "$CHAIN"; RC=$?
        fi
    fi
fi
# 124 = our own stop above, the planned end of a wall-limited link
[ -n "${WALL_LIMITED:-}" ] && [ $RC -eq 124 ] && RC=0
echo ""
echo "=== limb $LIMB finished rc=$RC ==="
LAST=$(ls -d "$OUT_DIR/$RUN_NAME"/checkpoint_* 2>/dev/null | sed 's/.*checkpoint_//' | sort -n \
       | while read -r n; do [ -f "$OUT_DIR/$RUN_NAME/checkpoint_$n/chkpt.pt" ] && echo "$n"; done | tail -1)
if [ -f "$OUT_DIR/$RUN_NAME/checkpoint_$STOP_AT_STEP/chkpt.pt" ]; then
    echo "    resumable checkpoint: $OUT_DIR/$RUN_NAME/checkpoint_$STOP_AT_STEP"
elif [ -n "${WALL_LIMITED:-}" ] && [ -n "$LAST" ]; then
    # read the NEXT link's 'Resumed from' line: a wall-killed link's last
    # logged update is behind where it really stopped
    echo "    wall-limited: latest resumable checkpoint $OUT_DIR/$RUN_NAME/checkpoint_$LAST"
    # the knobs that shape the model ride along: a resume rebuilds it from flags
    NEXT="RESUME_PATH=$OUT_DIR/$RUN_NAME/checkpoint_$LAST,RUN_SUFFIX=${RUN_SUFFIX:-},CELL_STEPS=$CELL_STEPS"
    if [ "$LIMB" = "ctltext" ]; then NEXT="$NEXT,CONTROL=1"
    else NEXT="$NEXT,V2_AGE_PRIOR=$V2_AGE_PRIOR,V2_PAIRING=$V2_PAIRING${KEEP_MODE:+,KEEP_MODE=$KEEP_MODE}${CHANNEL:+,CHANNEL=$CHANNEL}"; fi
    echo "    next link: sbatch --export=ALL,$NEXT pace/v2_long.sbatch"
    [ $RC -ne 0 ] && echo "    (rc=$RC: the link did not exit clean -- read the epilog before resuming)"
else
    echo "    *** NO chkpt.pt at checkpoint_$STOP_AT_STEP -- round 2 cannot load this limb"; RC=1
fi
case "$LIMB" in recall_ctrl|babi_ctrl|ctltext) exit $RC ;; esac    # no cortex diag to gate

# ===== THE GATE: did this limb run ITS OWN condition? ======================
# Reads the MEASURED diagnostics, never the flags (the e_carry_read lesson).
# Every check is j5_joint.sbatch's, re-keyed for these limbs.
# babi limbs and RESUME_PATH links load a beta that already trained (v2-long ended
# 0.250 -> 0.264; job 16397263_9 failed on it), so there is no init to check.
BETA0=$V2_AGE_PRIOR
{ [ -n "$IS_BABI" ] || [ -n "$RESUME_PATH" ]; } && BETA0=inherited
python - "$OUT_DIR/$RUN_NAME/cortex_diag.jsonl" "$LIMB" "$ZNORM_TARGET" "$CARRYDROP_P"     "$E_CAP" "$WARM_P" "$BETA0" "$V2_PAIRING" "$XB_FRAC" "$DISTILL_LAMBDA" "$DISTILL_PREV" "$DISTILL_CARRY" "$DISTILL_FROZEN" "$ROWDROP_P" "${WRITE_LOCAL:-0}" "$WRITE_W" "$KEEP_NOVEL" "${AGE_POS:-0}" "$KEEP_POLICY" "$SPAN" "$KEEP_MODE" "$CHANNEL" <<'GATE'
import json, sys
path, limb, target, cd_p = sys.argv[1], sys.argv[2], float(sys.argv[3]), float(sys.argv[4])
e_cap, warm_p, beta0, pairing = float(sys.argv[5]), float(sys.argv[6]), sys.argv[7], sys.argv[8]
try:
    rows = [json.loads(l) for l in open(path) if l.strip()]
except FileNotFoundError:
    sys.exit(f"FAIL: no {path}")
if not rows:
    sys.exit("FAIL: cortex_diag.jsonl is empty")
vals = lambda k: [r[k] for r in rows if r.get(k) is not None]
fails, notes = [], []
# the channel checks key on CHANNEL for a task run (babi CHANNEL=eonly|zonly)
chan = (sys.argv[22] if len(sys.argv) > 22 else "") or limb

ecr = {int(v) for v in vals("z_e_carry_read")}
want = int(chan != "zonly")
if ecr != {want}:
    fails.append(f"z_e_carry_read {sorted(ecr)}, expected {{{want}}}")
esn = vals("z_e_spliced_norm")
if not esn:
    fails.append("z_e_spliced_norm absent")
elif chan == "zonly" and max(abs(v) for v in esn) != 0.0:
    fails.append(f"zonly spliced E rows of norm up to {max(esn):.4g}; expected EXACTLY 0")
elif limb == "edrop" and max(esn) <= 0.0:
    fails.append("edrop spliced E norm is 0 on EVERY record: E never reached the splice")
elif chan not in ("zonly", "edrop") and min(esn) <= 0.0:
    # edrop is exempt from the min: at mbs 2 both rows are blanked in ~1/16
    # records, so an exact 0 there is the dropout working (job 14560553_3).
    fails.append(f"{limb} spliced E norm {min(esn):.4g}: E is off on a limb that carries it")
elif limb == "lownorm" and max(abs(v - target) for v in esn) > 0.02 * target:
    fails.append(f"lownorm spliced E norm {min(esn):.3g}..{max(esn):.3g}, expected "
                 f"{target}: e_read_norm_target never reached the graft")
else:
    notes.append(f"z_e_spliced_norm {esn[0]:.2f}..{esn[-1]:.2f}")
er = vals("z_embed_ratio")
if not er:
    fails.append("z_embed_ratio absent")
elif limb == "lownorm":
    # E is CARRIED at ~84 but SPLICED at the target, so the ratio to the
    # carried norm is ~0.05 by design; check Z's spliced norm itself.
    zn = vals("z_embed_norm")
    if not zn or max(abs(v - target) for v in zn) > 0.02 * target:
        fails.append(f"lownorm z_embed_norm {zn[:1]}..{zn[-1:]}, expected {target}")
    else:
        notes.append(f"z_embed_norm {zn[0]:.2f}..{zn[-1]:.2f} (target {target})")
elif chan == "eonly":
    if max(abs(v) for v in er) != 0.0:
        fails.append(f"eonly z_embed_ratio up to {max(er):.4g}; expected EXACTLY 0")
    else:
        notes.append("z_embed_ratio exactly 0 (no Z read)")
else:
    notes.append(f"z_embed_ratio {er[0]:.3f} -> {er[-1]:.3f}")
    if not 0.5 <= er[0] <= 2.0:
        fails.append(f"z_embed_ratio starts at {er[0]:.3f}, outside 0.5..2.0")
if limb == "edrop":
    ed = vals("z_e_dropout")
    if not ed or abs(ed[-1] - 0.25) > 1e-6:
        fails.append(f"z_e_dropout {ed[-1] if ed else None}, expected 0.25 -- the flag never reached the graft")
    else:
        dropped = vals("z_e_dropped")
        # e_dropped is a COUNT of rows blanked in the last forward, so at
        # micro_batch_size 2 the expectation is 0.5, not 0.25.
        m = sum(dropped) / max(len(dropped), 1)
        notes.append(f"z_e_dropout 0.25; rows blanked per forward {m:.3f} "
                     f"(expect ~0.5 at mbs 2) over {len(dropped)} records")
        if dropped and m == 0:
            fails.append("e_dropout configured but no row was ever blanked")
cdv = vals("z_carry_dropout")
if limb == "carrydrop":
    if not cdv or abs(cdv[-1] - cd_p) > 1e-6:
        fails.append(f"z_carry_dropout {cdv[-1] if cdv else None}, expected {cd_p} -- the flag never reached the graft")
    else:
        # carry_dropped is 0/1 for the LAST forward before each record, so its
        # mean estimates p (no tight band: 80 records, and the edrop gate's
        # false fail is the lesson).
        dropped = vals("z_carry_dropped")
        m = sum(dropped) / max(len(dropped), 1)
        notes.append(f"z_carry_dropout {cd_p}; reads omitted {m:.3f} of {len(dropped)} records")
        if not dropped or m == 0:
            fails.append("carry_dropout configured but no read was ever omitted")
elif cdv and max(cdv) != 0.0:
    fails.append(f"z_carry_dropout {max(cdv)} on limb {limb}, which never drops the carry")
rr, ws = vals("v2_replace_rate"), vals("warm_share")
ab, xf, xr = vals("z_carry_age_buckets"), vals("z_carry_xbatch_frac"), vals("z_carry_xbatch_rows")
# FROM_FB step 5: novelty keep (E leaves the slot classes) and ages from its record
keep_k, age_on, kn = int(sys.argv[17]), sys.argv[18] == "1", [v for v in vals("v2_keep_novel") if v]
if keep_k:
    if set(kn) != {keep_k}:
        fails.append(f"v2_keep_novel {sorted(set(kn)) or None}, expected {{{keep_k}}}: "
                     "the flag never reached the buffer")
    else:
        notes.append(f"v2_keep_novel {keep_k}: E keeps by novelty, so v2_replace_rate is Z's alone")
elif kn:
    fails.append(f"v2_keep_novel {max(kn)} on a limb without KEEP_NOVEL")
# KEEP_MODE (the final retrain): the ranked rule, measured from the built buffer
keep_mode, km = sys.argv[21], vals("v2_keep_mode")
if keep_mode:
    want_km = {"ladder": 1, "rr": 2, "global": 3}[keep_mode]       # buffers.KEEP_MODES
    if not km or set(km) != {want_km}:
        fails.append(f"v2_keep_mode {sorted(set(km)) or None}, expected {{{want_km}}} ({keep_mode}): "
                     "the rule never reached the buffer")
    else:
        ea = vals("e_age_max")
        notes.append(f"E eviction {keep_mode}" + (f": oldest E row up to {max(ea):.0f} chunks" if ea else ""))
elif km:
    fails.append(f"v2_keep_mode {max(km)} on a limb without KEEP_MODE")
kp = [v for v in vals("v2_keep_policy") if v]
if sys.argv[19] != "0":
    ea, eo = vals("e_age_mean"), vals("e_share_older_8")
    if len(kp) != len(rows) or not ea:
        fails.append(f"v2_keep_policy on {len(kp)} of {len(rows)} records: the learned "
                     "eviction never reached the buffer")
    elif set(vals("v2_keep_only")) != {1}:
        fails.append("v2_keep_only is not 1 on every record: the language model was training too")
    else:
        notes.append(f"v2_keep_policy on: E row age {ea[0]:.1f} -> {ea[-1]:.1f} chunks (mean), "
                     f"share older than 8 chunks {eo[0]:.2f} -> {eo[-1]:.2f}")
elif kp:
    fails.append("v2_keep_policy logged on a limb without KEEP_POLICY")
if limb == "babi_age" or age_on:
    # novelty buffer: newest chunk + k rows of each older one -> 1 + ceil((64 - W) / k) ages
    want_ab = 1 + -(-(64 - int(sys.argv[16])) // keep_k) if keep_k else None
    if not ab or min(ab) <= 0:
        fails.append(f"z_carry_age_buckets {sorted(set(ab)) or None}: carry_age_pos never reached the graft")
    elif want_ab and set(ab) != {want_ab}:
        fails.append(f"z_carry_age_buckets {sorted(set(ab))}, expected {{{want_ab}}}: the ages are "
                     "not the novelty buffer's record")
    else:
        notes.append(f"carry_age_pos on: {sorted(set(ab))} age buckets")
elif ab and max(ab) != 0:
    fails.append(f"z_carry_age_buckets {max(ab)} on limb {limb}, which keeps position 0")
if limb == "babi_xb":
    want_xf = float(sys.argv[9])
    if not xf or abs(xf[-1] - want_xf) > 1e-6:
        fails.append(f"z_carry_xbatch_frac {xf[-1:] or None}, expected {want_xf}")
    elif not xr or sum(xr) == 0:
        fails.append("carry_xbatch_frac configured but no row was ever swapped")
    else:
        notes.append(f"carry_xbatch_frac {want_xf}: rows swapped per forward {sum(xr) / len(xr):.2f}")
elif xf and max(xf) != 0.0:
    fails.append(f"z_carry_xbatch_frac {max(xf)} on limb {limb}, which never swaps rows")
rp_, rd, rc = vals("z_carry_row_dropout"), vals("z_carry_rowdrop_rows"), vals("z_carry_rows_carried")
if limb == "babi_rowdrop":
    want_rp = float(sys.argv[14])
    if not rp_ or abs(rp_[-1] - want_rp) > 1e-6:
        fails.append(f"z_carry_row_dropout {rp_[-1:] or None}, expected {want_rp}")
    elif not rd or sum(rc) == 0:
        fails.append("carry_row_dropout configured but no read ever dropped a row")
    else:
        # counts of the LAST forward before each record; the pooled share
        # estimates p (rows of all ~80 records, so a loose band)
        share = sum(rd) / sum(rc)
        notes.append(f"carry_row_dropout {want_rp}: rows dropped {share:.3f} of {sum(rc)} carried")
        if abs(share - want_rp) > 0.1:
            fails.append(f"rows dropped {share:.3f}, far from carry_row_dropout {want_rp}")
elif rp_ and max(rp_) != 0.0:
    fails.append(f"z_carry_row_dropout {max(rp_)} on limb {limb}, which never drops rows")
dl, dk = vals("distill_lambda"), vals("distill_kl")
if limb == "babi_distill":
    want_dl = float(sys.argv[10])
    if not dl or abs(dl[-1] - want_dl) > 1e-6:
        fails.append(f"distill_lambda {dl[-1:] or None}, expected {want_dl}")
    elif not dk or not all(0.0 < v < 50.0 for v in dk):
        fails.append(f"distill_kl {dk[:1]}..{dk[-1:]}: the teacher KL never ran or is not finite")
    else:
        notes.append(f"distill_lambda {want_dl}: KL(teacher||student) {dk[0]:.4f} -> {dk[-1]:.4f}")
    # what the loop USED (2026-12-04 re-run knobs); absent = a pre-re-run train.py
    pl, tc, tf, le = (vals("distill_prev_len"), vals("distill_teacher_cur"),
                      vals("distill_teacher_frozen"), vals("distill_lambda_eff"))
    want_t = (int(sys.argv[11]), int(sys.argv[12] == "cur"), int(sys.argv[13] == "true"))
    if (set(pl), set(tc), set(tf)) != ({want_t[0]}, {want_t[1]}, {want_t[2]}):
        fails.append(f"teacher used prev_len {sorted(set(pl))} cur {sorted(set(tc))} frozen "
                     f"{sorted(set(tf))}, expected {want_t}")
    elif not le or abs(le[-1] - want_dl) > 1e-6:
        fails.append(f"distill_lambda_eff ended at {le[-1:] or None}, expected {want_dl}: the ramp never finished")
    else:
        notes.append(f"teacher: last {want_t[0]} tokens, carry {sys.argv[12]}, frozen {sys.argv[13]}, "
                     f"lambda_eff {le[0]:.3f} -> {le[-1]:.3f}")
elif dl or dk:
    fails.append(f"limb {limb} logged distill diagnostics it should not have")
ws_, wl, ww = vals("z_write_segments"), vals("z_write_local_n"), vals("z_write_width")
if sys.argv[15] not in ("", "0"):
    if set(ws_) != {4}:
        fails.append(f"z_write_segments {sorted(set(ws_))}, expected {{4}}")
    if not wl or wl[-1] <= 0:
        fails.append("write_segments set but no forward applied the local write mask: "
                     "the modeling file in the model dir predates write_attn_mask")
    else:
        notes.append(f"local write mask applied on {wl[-1]} forwards")
elif ws_ and max(ws_) > 0:
    fails.append(f"z_write_segments {max(ws_)} on a limb without WRITE_LOCAL")
want_w = int(sys.argv[16])
if limb not in ("recall_ctrl", "babi_ctrl") and {int(v) for v in ww if v} != {want_w}:
    fails.append(f"z_write_width {sorted({int(v) for v in ww if v})}, expected {{{want_w}}}")
if limb in ("v2capwarm", "babi", "babi_age", "babi_xb", "babi_distill", "babi_rowdrop"):
    if not rr:
        fails.append("v2_replace_rate absent: the gated_v2 merge never ran")
    else:
        notes.append(f"v2_replace_rate {rr[0]:.3f} -> {rr[-1]:.3f} (share of writes kept)")
        fr = vals("v2_evict_oldest_rate")
        if fr:
            # 1.0 = every decision was FIFO's (new in, oldest out); the replace
            # rate alone cannot show a newer row being evicted instead
            notes.append(f"v2_evict_oldest_rate {fr[0]:.3f} -> {fr[-1]:.3f}, "
                         f"min {min(fr):.3f} (1.0 = FIFO)")
        # measured from the built buffer (its score-head count), not the flag
        nu, want_u = vals("v2_n_units"), 2 if pairing == "independent" else 1
        if set(nu) != {want_u}:
            fails.append(f"v2_n_units {sorted(set(nu)) or None}, expected {want_u}: "
                         f"V2_PAIRING={pairing} never reached the graft")
        else:
            notes.append(f"v2_pairing {pairing} ({want_u} score head{'s' * (want_u > 1)})")
        for ch in ("e", "z"):
            fc = vals(f"v2_evict_oldest_rate_{ch}")
            if fc:
                notes.append(f"  {ch.upper()}: v2_evict_oldest_rate {fc[0]:.3f} -> {fc[-1]:.3f}, "
                             f"replace {vals(f'v2_replace_rate_{ch}')[-1]:.3f}")
        lo, ap = vals("v2_learned_over_age"), vals("v2_age_prior")
        # beta is learned, but slowly (1.000 -> 0.990 over 2,000 updates)
        if ap and beta0 != "inherited" and abs(ap[0] - float(beta0)) > 0.05 * float(beta0):
            fails.append(f"v2_age_prior starts at {ap[0]:.3f}, expected {beta0}: "
                         "V2_AGE_PRIOR never reached the graft")
        if lo and ap:
            # > ~1: the learned score can override one chunk of age
            notes.append(f"v2_learned_over_age {lo[0]:.3f} -> {lo[-1]:.3f}, "
                         f"beta {ap[0]:.3f} -> {ap[-1]:.3f}")
    if not ws or ws[-1] <= 0:
        fails.append(f"warm_share {ws[-1:] or None}: no row ever started warm")
    else:
        # cumulative share, so the last record is the run's; geometric with resets
        # at the cap, so it sits a little under warm_p
        notes.append(f"warm_share {ws[-1]:.3f} (warm_p {warm_p}), mean start depth "
                     f"{vals('warm_mean_depth')[-1]:.1f} chunks")
        span = int(sys.argv[20])
        if span > 1 and abs(ws[-1] - (1 - 1 / span)) > 0.02:
            fails.append(f"warm_share {ws[-1]:.3f}, expected {1 - 1 / span} inside {span}-row "
                         "stories: warm_story_rows never reached the loop")
        if span == 1 and not 0.5 * warm_p <= ws[-1] <= warm_p + 0.05:
            fails.append(f"warm_share {ws[-1]:.3f} far from warm_p {warm_p}")
    ec = vals("z_e_carried_norm")
    if ec and max(abs(v - e_cap) for v in ec) > 0.02 * e_cap:
        fails.append(f"carried E norm {min(ec):.2f}..{max(ec):.2f}, expected {e_cap}: "
                     "e_store_norm_target never reached the training path")
elif rr or ws:
    fails.append(f"limb {limb} logged v2/warm-up diagnostics it should not have")
en = vals("z_e_carried_norm")
if en:
    m = sum(en) / len(en)
    notes.append(f"z_e_carried_norm mean {m:.2f} vs target {target:.2f}")
    if limb != "lownorm" and not 0.85 * target <= m <= 1.15 * target:
        fails.append(f"||E|| {m:.2f} is >15% from ZNORM_TARGET {target:.2f}")
for k in ("fg_at_bias", "fg_z_at_bias", "e_eff_rank_pr", "z_eff_rank_pr"):
    v = vals(k)
    if v:
        notes.append(f"{k} {v[0]:.3f} -> {v[-1]:.3f}")
print("\n".join("  ok   " + n for n in notes))
if fails:
    print("\n".join("  FAIL " + f for f in fails))
    sys.exit(1)
print(f"  GATE PASSED for limb {limb}")
GATE
GRC=$?
[ $RC -eq 0 ] && RC=$GRC
exit $RC
