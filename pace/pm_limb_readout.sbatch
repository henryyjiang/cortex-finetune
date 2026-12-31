#!/bin/bash
#SBATCH --account=gts-aivanova7-lab
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96GB
#SBATCH --gres=gpu:H200:1
#SBATCH --constraint=H200
#SBATCH -t 8:00:00
#SBATCH -q inferno
#SBATCH -J pm_read
#SBATCH -o logs/Report-%A_%a.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=henryyjiang42@gmail.com

# ============================================================================
# THE FINAL RETRAIN, stage 3 (2026-12-31, plan_20261230 Part 1).  Runs:
#   Cortex-2 = [11] RUN_SUFFIX=-r2 STOP_BABI=48558   (pm-babi-r2, ladder rebuilt
#              from its diag), Control+Task-2 = [12] RUN_SUFFIX=-4k STOP=48558,
#   Replace-2 = [10] RUN_SUFFIX=-replace2 STOP=44558 V2_PAIRING=independent.
# Tier 1, the benchmarks (then tools/read_final_battery.py --cortex
# eval_results/pm/limbs/pm-babi-r2 --control eval_results/pm/limbs/pm-babi_ctrl-4k):
#   sbatch --array=11 -t 12:00:00 --export=ALL,RUN_SUFFIX=-r2,STOP_BABI=48558 pace/pm_limb_readout.sbatch
#   sbatch --array=12 -t 10:00:00 --export=ALL,RUN_SUFFIX=-4k,STOP=48558 pace/pm_limb_readout.sbatch
#   sbatch --array=11 -t 6:00:00 --export=ALL,GSM8K_ONLY=1,RUN_SUFFIX=-r2,STOP_BABI=48558 pace/pm_limb_readout.sbatch
#   sbatch --array=12 -t 6:00:00 --export=ALL,GSM8K_ONLY=1,RUN_SUFFIX=-4k,STOP=48558 pace/pm_limb_readout.sbatch
# Tier 2, the paper's figures, on [11] -r2 48558: FAR, RESTORE, ANATOMY, HORIZON,
# TRANSFER, PROBE_ONLY, CONTENT_ONLY at T 1/4/8/16 (one job each).
# Tier 3 (optional): INTERP=1 and INTERP=1,Z_LOOP=1 on -r2 (book swaps, tab:steer);
# tab:channels = default battery + RECALL_ONLY=1 on -r2-eonly / -r2-zonly
# (pm_limbs CHANNEL=...), plus RECALL_ONLY=1 on -r2 for "both".
# ============================================================================
# ROUND 2 -- read every post-mortem limb IN ITS OWN CELL (score_j5.py's rule).
#
#   sbatch --array=0-7 pace/pm_limb_readout.sbatch
#     [0] both [1] eonly [2] zonly [3] edrop [4] recall [5] recall_ctrl
#     [6] cortex-final@38146 recall probe only (the zero point)
#     [7] c-chunked@38146   recall probe only
#     [8] lownorm           (sbatch --array=8; needs pm_limbs --array=6)
#     [9] carrydrop         (sbatch --array=9; needs pm_limbs --array=7):
#                           val NLL (chunk 1 IS the no-carry mode), recall, MC
#     [10] v2capwarm        (sbatch --array=10 -t 12:00:00; needs pm_limbs --array=8):
#                           rebuilt as gated_v2 (paired) with its E cap, so it is
#                           scored as it trained.  val NLL, recall, MC, plus
#                           depth/ and babilong/ (below), and since 2026-11-09
#                           z_content/ + e_content/.
#         RUN_SUFFIX=-stfix reads pm_limbs' re-run cortex-pm/pm-v2capwarm-stfix
#         into eval_results/pm/limbs/pm-v2capwarm-stfix (any limb, any suffix).
#         CONTENT_ONLY=1 on [10]: ONLY z_content/ + e_content/ (~1.2 h), for
#         the original v2capwarm, whose first read-out ran without them.
#     CONTENT_ONLY=1 on the babi limbs [11]/[13]/[14]/[15] (2026-12-02): gate
#         row 7 (read_fix_plan_20261116.md, the Z row).  (a) is z_content/ at
#         T 8; (c) is the T-sweep: --export=ALL,CONTENT_ONLY=1,T=1 / 4 / 8 / 16,
#         one job each, written to z_content_T<T>/ + e_content_T<T>/ (T 8 keeps
#         the plain names).  ~0.3 / 0.7 / 1.2 / 2.4 h.
#         PRE-REGISTERED 2026-12-02, before any babi_xb / babi_distill result
#         and before any Z content run on a babi limb (full text: Cortex Refs/
#         read_fix_plan_20261116.md, Phase 2 row 7).  Per PG-19 row:
#         Z_c(T) = NLL(E1Z0) - NLL(E1Z1), E_c(T) = NLL(E0Z1) - NLL(E1Z1), donor nulls.
#           (a) mean Z_c(8) >= 0.05 nats, 95% CI above 0.  [v2-long: +0.107]
#           (b) reported, not required: read_probe Z-only swap >= 0.10 nats, CI
#               above 0, and (swap both - swap E) CI above 0.  [babi: +0.023, +0.009]
#           (c) paired Z_c(8) - Z_c(4) CI above 0, AND paired
#               [Z_c(8) - Z_c(4)] - [E_c(8) - E_c(4)] CI above 0.  T 1 = null, T 16
#               reported (plateau or rise both fit).
#         Row 7 = (a) AND (c); a fail re-plans the latent integration before
#         any retrain, whatever rows 1-6 say.
#         REST_ONLY=1 on [10]: ONLY depth/ + babilong/ then mc/ (~3-4.5 h), for
#         a read-out the wall cut off after content.
#     [13] babi_age / [14] babi_xb (pm_limbs --array=11 / 12): the same battery,
#         read against babi and babi_ctrl.  babi_age is REBUILT with
#         carry_age_pos=true (it persists: a rebuild without it reads every row
#         at position 0); babi_xb's swap is training-only, so it reads as babi.
#     [15] babi_distill (pm_limbs --array=13, L2): the same battery; the teacher
#         KL is training-only, so it reads as babi.  GATE_MID=1 STOP_BABI=45558
#         for its midpoint as on babi.
#     [16] babi_rowdrop (pm_limbs --array=14, 2026-12-06): the same battery
#         (row dropout is training-only, so it reads as babi); pass the limb's
#         RUN_SUFFIX (-p50 / -p80).  Its deciding read is RESTORE=1 (the R-vs-K
#         curve, below), so submit that too; GATE_MID=1 for row 6.
#     [11] babi / [12] babi_ctrl (2026-11-29, pm_limbs --array=9-10): the
#         probe_plan_20261129 Phase 2 gate battery -- PG-19 val NLL, MC,
#         BABILong qa1-qa3 1k-32k, LongMemEval, and on babi also depth/ and
#         the read probe (R).  babi reads at 46558 (STOP_BABI); its midpoint
#         45558 for the "not eroding" row: STOP_BABI=45558 GATE_MID=1 (read
#         probe only).  ~10-14 h on babi: -t 16:00:00.
#   TRANSFER=1 on [10] and [11] (2026-12-14): held-out bAbI tasks qa3-qa10,
#         carry vs --no_carry, 1k-8k + 0k in view -> transfer/ (Q8).
#   NOVEL=1 [+ NOVEL_AGE=1] on [11] (2026-12-15): the novelty keep rule in the
#         buffer at zero updates [+ chunk-age positions] -> novel/, novel_age/ (Q9, Q10).
#   COMPARE_ONLY=1 with --array=0: ONLY depth/ + babilong/ on pm-both, the
#         baseline v2capwarm is read against (same steps, same flags).
#   depth/    diag_chunk1_drift drift,gates,restart,recency on 202-chunk books:
#             first harmful chunk, benefit at 2/8/32/64/202, gates or v2
#             replace rate, the restart/swap gaps and recency lift.
#   babilong/ qa1 qa2 at 1k-32k in the 5B pair's geometry (8 x 512, T 8,
#             250/cell, ranked + PMI): the cell cortex-final lost from 16k.
#   mc/   both + lownorm + carrydrop + v2capwarm: the MC suite, so the benchmark gap is read limb
#         against limb (`both` absorbs the re-warm, as everywhere else).
#
# Run AFTER pm_limbs; each limb task refuses if its checkpoint_40146/chkpt.pt is
# absent.  Read every limb against `both`, never against 38,146: `both` carries
# the same re-warm, tokens and batch-4 noise.
#
#   val_nll_{fwedu,pg19}  per-chunk NLL in the limb's own condition: the
#                 headline cross-limb table, chunk 1 included (does any limb
#                 shed the chunk-1 tax?).
#   recall/       probe answer NLL by fact distance (2..7 chunks): carry vs
#                 donor vs none.  The retention curve the `recall` limb was
#                 trained to bend.
#   z_content/    Z donor vs own Z, in the limb's own E condition (X_content;
#                 for zonly, Z_alone-with-donor).
#   e_content/    E donor vs own E (limbs that read E).
#   edrop_2x2/    edrop only: all four cells, z_null off -- the one model where
#                 E_main, Z_alone and the interaction are in distribution.
#   horizon/      both + recall: I(d) d=1..7, both channels -- did the recall
#                 objective extend the horizon?
#
# COST (H200 fp32, ~0.2 s per chunk forward + ~8 min per checkpoint load):
#   both / recall   val_nll ~21m + recall ~23m + z/e content 2x~32m
#                   + horizon ~24m + loads ~50m                  ~= 3.2 h
#   edrop           + the full 2x2 (~43m) instead of the horizon ~= 3.5 h
#   eonly / zonly   ~2.3 h      recall_ctrl ~1 h      tasks 6/7 ~35 min
#   v2capwarm       val_nll ~21m + recall ~23m + MC ~25m + depth ~25m
#                   + z/e content 2x~32m + BABILong ~2-3.5 h + loads ~65m ~= 6-7.5 h
#   both, COMPARE_ONLY=1   depth ~25m + BABILong ~2-3.5 h      ~= 3-4 h
# 8 h wall; submit v2capwarm with -t 12:00:00.
# ============================================================================

cd $SLURM_SUBMIT_DIR
source pace/pm_common.sh
pm_env

LIMBS=(both eonly zonly edrop recall recall_ctrl ref_cortex ref_control lownorm carrydrop v2capwarm babi babi_ctrl babi_age babi_xb babi_distill babi_rowdrop)
IDX=${SLURM_ARRAY_TASK_ID:-0}
LIMB=${LIMBS[$IDX]}
[ -n "$LIMB" ] || { echo "no task at index $IDX (use --array=0-16)"; exit 0; }
LOWNORM_TARGET=${LOWNORM_TARGET:-4.5}
E_CAP=${E_CAP:-82}                    # pm_limbs' default: what v2capwarm trained at
V2_PAIRING=${V2_PAIRING:-paired}      # what the limb trained with (pm_limbs V2_PAIRING)
BABILONG_PATH=${BABILONG_PATH:-data/babilong-1k}
BABILONG_REPO=${BABILONG_REPO:-RMT-team/babilong-1k-samples}
BABILONG_MAX=${BABILONG_MAX:-250}
STOP=${STOP:-40146}
# babi branched the 48 h v2 run (independent pairing) at 44558; babi_ctrl
# branched c-chunked at 38146, so it keeps STOP 40146
case "$LIMB" in babi|babi_age|babi_xb|babi_distill|babi_rowdrop) IS_BABI=1 ;; *) IS_BABI="" ;; esac
[ -n "$IS_BABI" ] && { STOP=${STOP_BABI:-46558}; V2_PAIRING=independent; }
RECALL_VAL=${RECALL_VAL:-data/pg19_val_recall_len4096}
RC_ALL=0
step() { echo ""; echo "--- [$LIMB] $1  ($(date +%H:%M:%S))"; }

case "$LIMB" in
    ref_cortex)  pm_resolve cortex 38146 || exit 1 ;;
    ref_control) pm_resolve control 38146 || exit 1 ;;
    *)
        LIMB_RUN="pm-$LIMB${RUN_SUFFIX:-}"    # not RUN: pm_resolve sets RUN=cortex-final
        CKPT="cortex-pm/$LIMB_RUN/checkpoint_$STOP"
        RES="eval_results/pm/limbs/$LIMB_RUN"
        mkdir -p "$RES"
        [ -f "$CKPT/chkpt.pt" ] || { echo "ERROR: no $CKPT/chkpt.pt -- did pm_limbs[$IDX] finish?"; exit 1; }
        if [ "$LIMB" = "recall_ctrl" ] || [ "$LIMB" = "babi_ctrl" ]; then
            SETS=""
        else
            pm_resolve cortex 38146 >/dev/null || exit 1   # builds the 78.9 SETS
            CKPT="cortex-pm/$LIMB_RUN/checkpoint_$STOP"     # pm_resolve overwrote it
            RES="eval_results/pm/limbs/$LIMB_RUN"
            case "$LIMB" in
                eonly) SETS="$SETS --set latent_carry_read=false" ;;
                zonly) SETS="$SETS --set e_carry_read=false" ;;
                lownorm)
                    # Later --set wins, so these replace pm_resolve's 78.9.
                    SETS="$SETS --set e_read_norm_target=$LOWNORM_TARGET"
                    SETS="$SETS --set latent_read_znorm_target=$LOWNORM_TARGET"
                    python - "cortex-pm/pm-lownorm/cortex_diag.jsonl" "$LOWNORM_TARGET" <<'CHECK' || exit 1
import json, sys
tg = [json.loads(l).get("z_znorm_target") for l in open(sys.argv[1]) if l.strip()]
tg = [t for t in tg if t is not None]
if not tg or abs(tg[-1] - float(sys.argv[2])) > 1e-6:
    sys.exit(f"ERROR: pm-lownorm trained at znorm_target {tg[-1:]}, rebuilding at {sys.argv[2]}")
print(f"    lownorm znorm_target {sys.argv[2]} confirmed against its diag")
CHECK
                    ;;
                v2capwarm|babi|babi_age|babi_xb|babi_distill|babi_rowdrop)
                    [ "$LIMB" = "babi_age" ] && SETS="$SETS --set carry_age_pos=true"
                    # gated_v2 sets the score heads' shape: rebuilt as gated it
                    # would load with 3 unexpected keys and score the old ring.
                    SETS="$SETS --set prefix_memory=gated_v2 --set v2_pairing=$V2_PAIRING"
                    SETS="$SETS --set e_store_norm_target=$E_CAP"
                    python - "cortex-pm/$LIMB_RUN/cortex_diag.jsonl" "$E_CAP" "$V2_PAIRING" <<'CHECK' || exit 1
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
units = {r["v2_n_units"] for r in rows if r.get("v2_n_units") is not None}
want = 2 if sys.argv[3] == "independent" else 1
if units != {want} and not (not units and want == 1):   # diags before 2026-11-10 lack it: paired
    sys.exit(f"ERROR: the limb trained with {sorted(units) or 'unrecorded'} score head(s); "
             f"V2_PAIRING={sys.argv[3]} would rebuild it with {want}")
if not any(r.get("v2_replace_rate") is not None for r in rows):
    sys.exit("ERROR: pm-v2capwarm's diag has no v2_replace_rate: it did not train gated_v2")
en = [r["z_e_carried_norm"] for r in rows if r.get("z_e_carried_norm") is not None]
cap = float(sys.argv[2])
if not en or max(abs(v - cap) for v in en) > 0.02 * cap:
    sys.exit(f"ERROR: pm-v2capwarm carried E at {en[:1]}..{en[-1:]}, rebuilding at cap {cap}")
print(f"    v2capwarm: gated_v2 and E cap {cap} confirmed against its diag")
CHECK
                    # stage 2 (2026-12-11): rebuild the write the limb trained
                    # with (WRITE_W / WRITE_LOCAL), read off its diag.  Diags
                    # before then lack both fields: 16 rows, whole-chunk slots.
                    WSETS=$(python - "cortex-pm/$LIMB_RUN/cortex_diag.jsonl" <<'CHECK'
import json, sys
rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
w = {int(r["z_write_width"]) for r in rows if r.get("z_write_width")}
s = {int(r["z_write_segments"]) for r in rows if r.get("z_write_segments") is not None}
if len(w) > 1 or len(s) > 1:
    sys.exit(f"ERROR: the limb's write changed mid-run: width {sorted(w)}, segments {sorted(s)}")
out = []
if w and w != {16}:
    out.append(f"--set accum_vecs={w.pop()}")
if s and s != {0}:
    out.append(f"--set write_segments={s.pop()} --set write_global=4 --set write_margin=16")
# step 5 (2026-12-17): novelty keep and its ages persist HARD (evicting by slot
# class, or reading every row at position 0, is not the model that trained)
k = {int(r["v2_keep_novel"]) for r in rows if r.get("v2_keep_novel")}
a = {int(r["z_carry_age_buckets"]) for r in rows if r.get("z_carry_age_buckets") is not None}
if len(k) > 1 or len(a) > 1:
    sys.exit(f"ERROR: the limb buffer changed mid-run: keep_novel {sorted(k)}, age buckets {sorted(a)}")
if k:
    out.append(f"--set v2_keep_novel={k.pop()}")
# 2026-12-31 (the final retrain): the ranked rule persists HARD too; without it a
# ladder-trained run reads as novel3.  Index = cortex_memory.buffers.KEEP_MODES.
m = {int(r["v2_keep_mode"]) for r in rows if r.get("v2_keep_mode") is not None}
if len(m) > 1:
    sys.exit(f"ERROR: the limb's E rule changed mid-run: v2_keep_mode {sorted(m)}")
if m:
    out.append(f"--set v2_keep_novel_mode={('novel', 'ladder', 'rr', 'global')[m.pop()]}")
# 2026-12-19: the learned eviction builds its own net, so it persists HARD too
p = {bool(r.get("v2_keep_policy")) for r in rows}
if len(p) > 1:
    sys.exit("ERROR: the limb's eviction changed mid-run: v2_keep_policy is on some records only")
if p == {True}:
    out.append("--set v2_keep_policy=true")
if a and a != {0}:
    out.append("--set carry_age_pos=true")
# 2026-12-31 (Tier 3, CHANNEL=eonly|zonly): a channel whose read was off in training
# stays off (z_carry_read = Z's read, z_e_carry_read = E's)
for key, flag in (("z_carry_read", "latent_carry_read"), ("z_e_carry_read", "e_carry_read")):
    on = {bool(r[key]) for r in rows if r.get(key) is not None}
    if len(on) > 1:
        sys.exit(f"ERROR: the limb's {flag} changed mid-run")
    if on == {False}:
        out.append(f"--set {flag}=false")
print(" ".join(out))
CHECK
) || exit 1
                    [ -n "$WSETS" ] && echo "    write rebuilt from the diag: $WSETS"
                    SETS="$SETS $WSETS"
                    ;;
            esac
        fi ;;
esac
echo "=== pm_read | $LIMB | $CKPT -> $RES ==="
git rev-parse --short HEAD 2>/dev/null | sed 's/^/    commit: /'

# depth/ + babilong/: the Part B read-out (v2_buffer_handoff.md B5), run on
# v2capwarm and, with COMPARE_ONLY=1, on pm-both with the same flags.
depth_babilong() {
    step "depth tests: drift, gates, restart, recency (202-chunk books)"
    python evals/diag_chunk1_drift.py --model_name "$MODEL" --checkpoint "$CKPT" \
        $SETS --data "$PG19_VAL" --T "$T" --parts drift,gates,restart,recency \
        --drift_chunks 202 --drift_streams 6 --depths 8,16,32,64,128 \
        --dtype float32 --out_dir "$RES/depth" || RC_ALL=$?
    step "BABILong qa1 qa2, 1k-32k (8 x 512, T $T)"
    python evals/eval_babilong.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
        --dataset_path "$BABILONG_PATH" --dataset_repo "$BABILONG_REPO" \
        --tasks qa1 qa2 --max_examples "$BABILONG_MAX" --seq_len 512 --num_chunks 8 \
        --T "$T" --score_nll --rank_answers --pmi \
        --out_dir "$RES/babilong" || RC_ALL=$?
}
content_tests() {
# T 8 keeps the plain names (every content dir on record is T 8); a T-sweep
# point (gate row 7c) gets its own dir so the runs cannot overwrite each other.
local TT=""
[ "$T" = "8" ] || TT="_T$T"
case "$LIMB" in
    both|edrop|recall|lownorm|v2capwarm|babi|babi_age|babi_xb|babi_distill|babi_rowdrop)
        step "Z content (E on, T $T)"
        python evals/eval_carry_2x2.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
            --data "$PG19_VAL" --n_chunks 8 --T "$T" --max_examples 400 --dtype float32 \
            --z_null donor --cells E1Z1,E1Z0 --out_dir "$RES/z_content$TT" || RC_ALL=$? ;;
    zonly)
        step "Z content (E off: the limb's own cell)"
        python evals/eval_carry_2x2.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
            --data "$PG19_VAL" --n_chunks 8 --T "$T" --max_examples 400 --dtype float32 \
            --z_null donor --cells E0Z1,E0Z0 --out_dir "$RES/z_content$TT" || RC_ALL=$? ;;
esac
case "$LIMB" in
    both|eonly|edrop|recall|lownorm|v2capwarm|babi|babi_age|babi_xb|babi_distill|babi_rowdrop)
        step "E content (T $T)"
        python evals/eval_carry_2x2.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
            --data "$PG19_VAL" --n_chunks 8 --T "$T" --max_examples 400 --dtype float32 \
            --e_null donor --cells E1Z1,E0Z1 --out_dir "$RES/e_content$TT" || RC_ALL=$? ;;
esac
}
mc_suite() {
    step "MC suite (single forward: the chunk-1 tax on benchmarks)"
    # timeout: 2026-11-11 the b025ind read-out hung 10 h in this step's offline
    # dataset load (shared hf_cache) and the wall took depth/ and babilong/ with it
    timeout 7200 python evals/eval_multiple_choice.py --model_name "$MODEL" \
        --checkpoint "$CKPT" $SETS --tasks hellaswag winogrande arc_easy arc_challenge piqa \
        --T "$T" --out_dir "$RES/mc" || RC_ALL=$?
}
# REST_ONLY=1 on [10]: the steps after content -- depth/ + babilong/ FIRST, then
# MC -- for a read-out cut off after content (b025ind, 2026-11-11)
if [ "${REST_ONLY:-}" = "1" ]; then
    [ "$LIMB" = "v2capwarm" ] || { echo "REST_ONLY=1 is for v2capwarm (--array=10)"; exit 1; }
    depth_babilong
    mc_suite
    echo ""
    echo "=== pm_read $LIMB (REST_ONLY) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $RES ==="
    exit $RC_ALL
fi
# BENCH_ONLY=1 on [10]: the 5B pair's benchmarks NOT in the read-out (GSM8K,
# BABILong qa3, LongMemEval), in the 5B geometry (8 x 512, T $T), built with
# this limb's gated_v2 SETS.  eval_basic/eval_longcontext cannot do this: they
# pass no --set, so they would rebuild the old gated ring.  ~8-14 h: -t 16:00:00.
if [ "${BENCH_ONLY:-}" = "1" ]; then
    [ "$LIMB" = "v2capwarm" ] || { echo "BENCH_ONLY=1 is for v2capwarm (--array=10)"; exit 1; }
    step "GSM8K 8-shot (500, T $T)"
    python evals/eval_gsm8k.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
        --max_examples 500 --n_shot 8 --T "$T" --out_dir "$RES/gsm8k" || RC_ALL=$?
    step "BABILong qa3, 1k-32k (8 x 512, T $T)"
    python evals/eval_babilong.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
        --dataset_path "$BABILONG_PATH" --dataset_repo "$BABILONG_REPO" \
        --tasks qa3 --max_examples "$BABILONG_MAX" --seq_len 512 --num_chunks 8 \
        --T "$T" --score_nll --rank_answers --pmi \
        --out_dir "$RES/babilong_qa3" || RC_ALL=$?
    step "LongMemEval (all, 8 x 512, T $T)"
    python evals/eval_longmemeval.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
        --dataset_path data/LongMemEval --max_examples 0 --seq_len 512 --num_chunks 8 \
        --T "$T" --score_nll --out_dir "$RES/longmemeval" || RC_ALL=$?
    echo ""
    echo "=== pm_read $LIMB (BENCH_ONLY) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $RES ==="
    exit $RC_ALL
fi
# GSM8K_ONLY=1 (2026-12-31, the final retrain): GSM8K alone, on any run, built
# with that run's own SETS (BENCH_ONLY also redoes qa3 + LongMemEval, which the
# babi battery already runs).  [10] Replace-2, [11] Cortex-2, [12] Control+Task-2.
if [ "${GSM8K_ONLY:-}" = "1" ]; then
    step "GSM8K 8-shot (500, T $T)"
    python evals/eval_gsm8k.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
        --max_examples 500 --n_shot 8 --T "$T" --out_dir "$RES/gsm8k" || RC_ALL=$?
    echo "=== pm_read $LIMB (GSM8K_ONLY) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $RES/gsm8k ==="
    exit $RC_ALL
fi
# RECALL_ONLY=1 (2026-12-31, Tier 3): the code-word recall probe alone (tab:channels'
# recall row), on -r2 and the CHANNEL runs -r2-eonly / -r2-zonly.
if [ "${RECALL_ONLY:-}" = "1" ]; then
    step "recall probe (T $T)"
    python evals/score_recall_probe.py --model_name "$MODEL" --checkpoint "$CKPT" \
        $SETS --data "$RECALL_VAL" --T "$T" --max_rows 400 --dtype float32 \
        --out_dir "$RES/recall" || RC_ALL=$?
    echo "=== pm_read $LIMB (RECALL_ONLY) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $RES/recall ==="
    exit $RC_ALL
fi
# INTERP=1 (2026-12-31, Tier 3): pm_probe's memory interp on a read-out run, so it
# gets the run's own rebuilt buffer (pm_probe can't: it would read ladder as novel3).
#   default  parts A-G + the steer demo -> $RES/interp     (steer_lift, blocking map)
#   Z_LOOP=1 parts B,F + --z_loop       -> $RES/interp_zloop (tab:steer's Z rows,
#            Z blocked / readable only in the loop or coda)
if [ "${INTERP:-}" = "1" ]; then
    [ -n "$SETS" ] || { echo "INTERP=1 needs a memory run, not $LIMB"; exit 1; }
    IOUT=interp; IFLAG=""; IPARTS=A,B,C,D,E,F,G
    [ "${Z_LOOP:-0}" = "1" ] && { IOUT=interp_zloop; IFLAG="--z_loop"; IPARTS=B,F; }
    step "memory interp ($IPARTS $IFLAG, T $T)"
    python evals/diag_memory_interp.py --model_name "$MODEL" --checkpoint "$CKPT" \
        $SETS --data "$PG19_VAL" --n_chunks 8 --T "$T" --max_rows 24 \
        --parts "$IPARTS" --steer_demo $IFLAG --dtype float32 --seed 1234 --boot 2000 \
        --out_dir "$RES/$IOUT" || RC_ALL=$?
    echo "=== pm_read $LIMB (INTERP) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $RES/$IOUT ==="
    exit $RC_ALL
fi
# TRANSFER=1 (2026-12-14, long-term plan problem 4): does the carry help on
# bAbI tasks the limb never trained on (its pack is qa1/qa2 only)?  Same
# weights, carry vs --no_carry (the paired control); qa1 qa2 are the positive
# control, qa3-qa10 held out.  inview/ is 0k in ONE 512 window (no chunking,
# no carry: the rows that fit) and says which tasks the model can do at all.
# Run on babi-fb@48558 AND on v2capwarm@40146 (no bAbI training yet).
# qa1-qa5 from babilong-1k (250/cell), qa6-qa10 from BABILong (100 rows/cell is
# all it has).  Verdicts PRE-REGISTERED in tools/stage1_reading.py Q8.
#   sbatch --array=11 -t 8:00:00 --export=ALL,TRANSFER=1,RUN_SUFFIX=-fb,STOP_BABI=48558 pace/pm_limb_readout.sbatch
#   sbatch --array=10 -t 8:00:00 --export=ALL,TRANSFER=1 pace/pm_limb_readout.sbatch
# -> $RES/transfer/{inview,carry,nocarry}.  ~2-4 h each (1k-8k only).
if [ "${TRANSFER:-}" = "1" ]; then
    case "$LIMB" in v2capwarm|babi) ;; *)
        echo "TRANSFER=1 is for v2capwarm (--array=10) or babi (--array=11)"; exit 1 ;;
    esac
    FULL=${BABILONG_FULL:-data/BABILong}
    TR="$RES/transfer"
    LENS="1000 2000 4000 8000"
    MISSING=""
    for t in qa1 qa2 qa3 qa4 qa5 qa6 qa7 qa8 qa9 qa10; do
        [ -f "$FULL/data/$t/0k.json" ] || MISSING="$MISSING $FULL/data/$t/0k.json"
    done
    for L in 1k 2k 4k 8k; do
        for t in qa1 qa2 qa3 qa4 qa5; do
            ls "$BABILONG_PATH/$L/$t-"*.parquet >/dev/null 2>&1 || MISSING="$MISSING $BABILONG_PATH/$L/$t-*.parquet"
        done
        for t in qa6 qa7 qa8 qa9 qa10; do
            [ -f "$FULL/data/$t/$L.json" ] || MISSING="$MISSING $FULL/data/$t/$L.json"
        done
    done
    [ -z "$MISSING" ] || { echo "ERROR: missing BABILong files (run evals/download_datasets.py on a login node):$MISSING"; exit 1; }
    BL="--seq_len 512 --T $T --score_nll --rank_answers --pmi"
    step "in view: qa1-qa10 at 0k, whole story in one 512 window"
    python evals/eval_babilong.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
        --dataset_path "$FULL" --tasks qa1 qa2 qa3 qa4 qa5 qa6 qa7 qa8 qa9 qa10 \
        --length_buckets 0 --max_examples 100 --num_chunks 0 $BL \
        --out_dir "$TR/inview" || RC_ALL=$?
    # carry then no_carry per source, so a run cut off by the wall still pairs
    for SRC in b1k bfull; do
        if [ "$SRC" = b1k ]; then
            DATA="--dataset_path $BABILONG_PATH --dataset_repo $BABILONG_REPO --max_examples $BABILONG_MAX"
            TASKS="qa1 qa2 qa3 qa4 qa5"
        else
            DATA="--dataset_path $FULL --max_examples 100"
            TASKS="qa6 qa7 qa8 qa9 qa10"
        fi
        for COND in carry nocarry; do
            NC=""; [ "$COND" = nocarry ] && NC="--no_carry"
            step "$COND: $TASKS, 1k-8k (8 x 512, T $T)"
            python evals/eval_babilong.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
                $DATA --tasks $TASKS --length_buckets $LENS --num_chunks 8 $BL $NC \
                --out_dir "$TR/$COND/$SRC" || RC_ALL=$?
        done
    done
    echo "=== pm_read $LIMB (TRANSFER) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $TR ==="
    exit $RC_ALL
fi
# PROBE_ONLY=1: evals/diag_fact_probe.py -- is a qa1 fact WRITTEN into E / Z,
# does it SURVIVE to the question, is it READ (per-channel donor swap).  On
# [10] v2capwarm (with RUN_SUFFIX), [11] babi (Cortex-2, 2026-12-31) and [6]
# ref_cortex (cortex-final@38146, the comparison).  Same 8 x 512 geometry as the
# benchmark.  ~2-4 h.
if [ "${PROBE_ONLY:-}" = "1" ]; then
    case "$LIMB" in v2capwarm|babi|ref_cortex) ;; *)
        echo "PROBE_ONLY=1 is for v2capwarm (--array=10), babi (--array=11) or ref_cortex (--array=6)"; exit 1 ;;
    esac
    step "fact probe: write / survival / read, qa1 2k-16k (8 x 512, T $T)"
    python evals/diag_fact_probe.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
        --dataset_path "$BABILONG_PATH" --dataset_repo "$BABILONG_REPO" \
        --lengths 2k 4k 8k 16k --max_items 200 --seq_len 512 --num_chunks 8 \
        --T "$T" --out_dir "$RES/fact_probe" || RC_ALL=$?
    echo ""
    echo "=== pm_read $LIMB (PROBE_ONLY) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $RES ==="
    exit $RC_ALL
fi
# TEACHER_PROBE (the L2 distill teacher probe) was removed 2026-12-30; it is in
# tag pre-cleanup-20261230 (evals/diag_distill_teacher.py).
# [11] babi / [12] babi_ctrl: the Phase 2 gate battery (probe_plan_20261129,
# read_fix_plan_20261116 Phase 2).  Rows 1-2 come from babilong/ (McNemar on the
# out-of-window items, raw top-1, babi vs babi_ctrl), 3 and 6 from read_probe/,
# 4 from babilong_qa3 + longmemeval, 5 from val_nll / mc / depth.
if [ -n "$IS_BABI" ] || [ "$LIMB" = "babi_ctrl" ]; then
    if [ "${GATE_MID:-}" = "1" ]; then
        [ -n "$IS_BABI" ] || { echo "GATE_MID=1 is for the memory limbs (--array=11,13-16)"; exit 1; }
        step "read probe at the midpoint (gate row 6)"
        python evals/diag_fact_probe.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
            --dataset_path "$BABILONG_PATH" --dataset_repo "$BABILONG_REPO" \
            --lengths 2k 4k 8k 16k --max_items 200 --seq_len 512 --num_chunks 8 \
            --T "$T" --read_probe --out_dir "$RES/read_probe_$STOP" || RC_ALL=$?
        echo "=== pm_read $LIMB (GATE_MID) finished rc=$RC_ALL -> $RES ==="
        exit $RC_ALL
    fi
    # RESTORE=1 (2026-12-05): oracle retention, eval-only.  The question reads
    # a carry whose fact chunk holds exactly K of its 16 written rows (put back
    # through the E cap; read_probe.restore_carry), on every item, the ones with
    # no surviving fact row included.  PRE-REGISTERED before any number
    # (read_probe.py RESTORE_KEEP / RESTORE_AGE / QUORUM_*), point estimates:
    #   far = R_16(5-8) / R_16(1):  >= 0.8 RETENTION (horizon limb next),
    #         < 0.5 AGE (the read itself fails far out), else MIXED
    #   quorum = R_4(1) / R_16(1):  < 0.5 the read needs most of a chunk's rows
    #         (per-row dropout limb), else few rows suffice
    #   sbatch --array=11 -t 6:00:00 --export=ALL,RESTORE=1 pace/pm_limb_readout.sbatch
    # -> $RES/restore.  ~2-3 h: the fact probe + fiw + four restore scorings.
    if [ "${RESTORE:-}" = "1" ]; then
        [ -n "$IS_BABI" ] || { echo "RESTORE=1 is for the memory limbs (--array=11,13-16)"; exit 1; }
        step "oracle retention: the fact chunk with K of its rows, qa1 2k-16k (8 x 512, T $T)"
        python evals/diag_fact_probe.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
            --dataset_path "$BABILONG_PATH" --dataset_repo "$BABILONG_REPO" \
            --lengths 2k 4k 8k 16k --max_items 200 --seq_len 512 --num_chunks 8 \
            --T "$T" --restore 2 4 8 16 --out_dir "$RES/restore" || RC_ALL=$?
        echo "=== pm_read $LIMB (RESTORE) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $RES/restore ==="
        exit $RC_ALL
    fi
    # ANATOMY=1 (2026-12-11): how one chunk's written rows divide its content
    # (evals/row_anatomy.py), the baseline for the segment-local write limb
    # (WRITE_LOCAL) and the same read on it.  Within-write rank, per-slot
    # decoding by the fact's quarter, write attention per quarter, and restores
    # of one slot GROUP of the local map (ANATOMY_GROUPS "segments global",
    # default 4 4: own quarter / opposite quarter / global / own + global).
    #   sbatch --array=11 -t 6:00:00 --export=ALL,ANATOMY=1,RUN_SUFFIX=-fb,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    # -> $RES/anatomy.  ~3-4 h: the fact probe + six restore scorings.
    if [ "${ANATOMY:-}" = "1" ]; then
        [ -n "$IS_BABI" ] || { echo "ANATOMY=1 is for the memory limbs (--array=11,13-16)"; exit 1; }
        step "row anatomy: the fact chunk's rows by quarter, qa1 2k-16k (8 x 512, T $T)"
        python evals/diag_fact_probe.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
            --dataset_path "$BABILONG_PATH" --dataset_repo "$BABILONG_REPO" \
            --lengths 2k 4k 8k 16k --max_items 200 --seq_len 512 --num_chunks 8 \
            --T "$T" --anatomy --restore 4 "${ANATOMY_W:-16}" \
            --restore_groups ${ANATOMY_GROUPS:-4 4} --out_dir "$RES/anatomy" || RC_ALL=$?
        echo "=== pm_read $LIMB (ANATOMY) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $RES/anatomy ==="
        exit $RC_ALL
    fi
    # RETAIN=1 (2026-12-13): content-row retention, eval-only, zero updates.
    # Per slot SET (RETAIN_SETS, default the twin's content slots "3,4,5 3,5
    # 0-7 3 5"; another checkpoint's slots come from its own e_slot probe):
    # the question reads the E carry of a buffer that keeps the newest chunk
    # whole and evicts older chunks' rows outside SET first, and the fact chunk
    # with only SET's rows back.  Verdicts PRE-REGISTERED in
    # tools/stage1_reading.py Q6 (guard, far 5-8 HELPS + R >= 0.30, crowding).
    #   sbatch --array=11 -t 8:00:00 --export=ALL,RETAIN=1,RUN_SUFFIX=-fb,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    # -> $RES/retain.  ~4 h: the fact probe + fiw + one full restore + two
    # scorings per SET.
    if [ "${RETAIN:-}" = "1" ]; then
        [ -n "$IS_BABI" ] || { echo "RETAIN=1 is for the memory limbs (--array=11,13-16)"; exit 1; }
        step "content-row retention: older chunks keep slot sets, qa1 2k-16k (8 x 512, T $T)"
        python evals/diag_fact_probe.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
            --dataset_path "$BABILONG_PATH" --dataset_repo "$BABILONG_REPO" \
            --lengths 2k 4k 8k 16k --max_items 200 --seq_len 512 --num_chunks 8 \
            --T "$T" --restore 16 --retain ${RETAIN_SETS:-3,4,5 3,5 0-7 3 5} \
            --out_dir "$RES/retain" || RC_ALL=$?
        echo "=== pm_read $LIMB (RETAIN) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $RES/retain ==="
        exit $RC_ALL
    fi
    # KEEPRULES=1 (2026-12-14): RETAIN with the slots FOUND per chunk, not given.
    # Each older chunk keeps its top-3 rows by the next chunk's read attention
    # (read:3), by how far the slot moved from the previous chunk (novel:3), or
    # at random (random:3); 3,4,5 is the reference (Q6's PASS, must reproduce).
    # --pair_sim: is the fact chunk's write closer to an earlier move of the
    # same person than to other people's moves?  Verdicts PRE-REGISTERED in
    # tools/stage1_reading.py Q7.
    #   sbatch --array=11 -t 8:00:00 --export=ALL,KEEPRULES=1,RUN_SUFFIX=-fb,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    # -> $RES/keeprules.  ~4 h, like RETAIN.
    if [ "${KEEPRULES:-}" = "1" ]; then
        [ -n "$IS_BABI" ] || { echo "KEEPRULES=1 is for the memory limbs (--array=11,13-16)"; exit 1; }
        step "automatic keep rules: older chunks keep their top-3 rows by a score, qa1 2k-16k (8 x 512, T $T)"
        python evals/diag_fact_probe.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
            --dataset_path "$BABILONG_PATH" --dataset_repo "$BABILONG_REPO" \
            --lengths 2k 4k 8k 16k --max_items 200 --seq_len 512 --num_chunks 8 \
            --T "$T" --restore 16 --retain ${KEEP_RULES:-3,4,5 read:3 novel:3 random:3} \
            --pair_sim --out_dir "$RES/keeprules" || RC_ALL=$?
        echo "=== pm_read $LIMB (KEEPRULES) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $RES/keeprules ==="
        exit $RC_ALL
    fi
    # NOVEL=1 (2026-12-15, stage 2 after Q7a's novel:3 PASS): zero updates, the
    # novelty rule INSIDE the buffer (--set v2_keep_novel=NOVEL_K, default 3), so
    # it shapes every chunk's carry, not just the question's.  NOVEL_AGE=1 adds
    # carry_age_pos (E rows at their chunk age, from the buffer's record).
    # Submit both (two jobs, in parallel).  Verdicts PRE-REGISTERED in
    # tools/stage1_reading.py Q9 (novel vs fb's own carry, keeprules/items) and
    # Q10 (age vs novel).
    #   sbatch --array=11 -t 6:00:00 --export=ALL,NOVEL=1,RUN_SUFFIX=-fb,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    #   sbatch --array=11 -t 6:00:00 --export=ALL,NOVEL=1,NOVEL_AGE=1,RUN_SUFFIX=-fb,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    # KEEP_START=1 (2026-12-19) swaps the rule for the learned eviction BEFORE any
    # training (it starts from the same novelty): does it already read what the
    # rule reads?  Compare keep_start with novel and keeprules, item by item.
    #   sbatch --array=11 -t 6:00:00 --export=ALL,NOVEL=1,KEEP_START=1,RUN_SUFFIX=-fb,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    # -> $RES/novel, $RES/novel_age, $RES/keep_start.  ~2-3 h each: the fact probe + fiw + one restore.
    # FAR=1 (2026-12-17, step 5): the same probe on a TRAINED step-5 limb
    # (pm_limbs FROM_FB=1: -far twin, -farnovel, -farage) in its own buffer,
    # rebuilt from its diag (WSETS above), no extra --set -> $RES/far.  Items
    # pair by id with keeprules/ and novel/.  Reading PRE-REGISTERED in
    # tools/stage1_reading.py Q11.
    #   sbatch --array=11 -t 6:00:00 --export=ALL,FAR=1,RUN_SUFFIX=-far,STOP_BABI=50558 pace/pm_limb_readout.sbatch
    #   (and RUN_SUFFIX=-farnovel, -farage)
    # TEXTCOST=1 (2026-12-28, retrain blocker 3): the bAbI-share limbs (pm_limbs
    # FROM_FB=1 BABI_SHARE=100|25|0).  PG-19 and FineWeb-Edu val NLL (the same 400
    # rows on every limb, so they pair) into $RES/val_nll_*.json, then the FAR
    # probe into $RES/far for recall.  Read: tools/read_last_tests.py Q14.
    #   sbatch --array=11 -t 6:00:00 --export=ALL,TEXTCOST=1,RUN_SUFFIX=-share25,STOP_BABI=50558 pace/pm_limb_readout.sbatch
    #   (and RUN_SUFFIX=-share100, -share0)
    if [ "${TEXTCOST:-}" = "1" ]; then
        [ -n "$IS_BABI" ] || { echo "TEXTCOST=1 is for the memory limbs (--array=11)"; exit 1; }
        [ -z "${NOVEL:-}" ] || { echo "TEXTCOST=1 reads the limb in its own buffer: not with NOVEL=1"; exit 1; }
        for PAIR in "fwedu:$FWEDU_VAL" "pg19:$PG19_VAL"; do
            KEY=${PAIR%%:*}; DATA=${PAIR#*:}
            step "val NLL $KEY"
            python evals/eval_val_nll.py --model_name "$MODEL" --checkpoint "$CKPT" \
                --data "$DATA" $SETS --n_chunks 8 --T "$T" --max_examples 400 \
                --boot 2000 --dtype float32 --expect_memory --label "pm-$LIMB${RUN_SUFFIX:-}/$KEY" \
                --out "$RES/val_nll_$KEY.json" || RC_ALL=$?
        done
        FAR=1
    fi
    # RULE= (2026-12-30, the last round of training-free novelty rules, aimed at
    # facts 18+ back; arms locked by Henry 12-30; buffers.py KEEP_RANKED) with
    # NOVEL=1: zero updates on pm-babi-fb@48558, the rule inside the buffer, the
    # 800-item probe above (same ids: pairs with novel/ and keep_start/) into
    # $RES/rule_$RULE, then 200 items at 32k (64 chunks) into $RES/rule_${RULE}_32k.
    #   ladder  guaranteed seats by age 8/5/4/3/3/3/2/2/2, the rest on raw novelty
    #   rr      round-robin, cost (rank + 0.5) * age^0.75
    #   global  newest chunk's top 6 protected, the rest on raw novelty, <= 3 per older chunk
    #   tuned   the grid pick in $RES/rules_select/keep_rules.json (RULES_SELECT=1 first;
    #           refuses if that job skipped the tuned arm)
    # ONLY32K=1 with NOVEL=1 (no RULE): the baselines' 32k set only -> $RES/novel_32k,
    # or with KEEP_START=1 $RES/keep_start_32k.  Read: tools/read_last_tests.py --q16.
    #   sbatch --array=11 -t 6:00:00 --export=ALL,NOVEL=1,RULE=ladder,RUN_SUFFIX=-fb,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    #   sbatch --array=11 -t 4:00:00 --export=ALL,NOVEL=1,ONLY32K=1,RUN_SUFFIX=-fb,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    # RULES_SELECT=1: the text + answers + tuning job (evals/select_keep_policy.py
    # --rules): 600 fresh stories from mix row 81,000, novel3 / start / 3 arms / 15
    # grid settings; the pre-registered pick -> $RES/rules_select/keep_rules.json
    # (exit 1 = the tuned arm is skipped, the json says why).
    #   sbatch --array=11 -t 4:00:00 --export=ALL,RULES_SELECT=1,RUN_SUFFIX=-fb,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    if [ "${RULES_SELECT:-}" = "1" ]; then
        { [ "$LIMB" = "babi" ] && [ "${RUN_SUFFIX:-}" = "-fb" ]; } || {
            echo "RULES_SELECT=1 runs on the parent pm-babi-fb (--array=11, RUN_SUFFIX=-fb)"; exit 1; }
        step "novelty rules + round-robin grid by real forwards (${SEL_STORIES:-600} fresh stories, T $T)"
        RC_ALL=0
        python evals/select_keep_policy.py --rules --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
            --set v2_keep_policy=true --out_run "$RES/rules_select" \
            --data data/pg19_fw50_olmo_len4096 --start_row 81000 --stories "${SEL_STORIES:-600}" --T "$T" || RC_ALL=$?
        echo "=== pm_read $LIMB (RULES_SELECT) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $RES/rules_select ==="
        exit $RC_ALL
    fi
    { [ -n "${RULE:-}" ] || [ -n "${ONLY32K:-}" ]; } && [ "${NOVEL:-}" != "1" ] && {
        echo "RULE= / ONLY32K=1 need NOVEL=1"; exit 1; }
    if [ "${NOVEL:-}" = "1" ] || [ "${FAR:-}" = "1" ]; then
        [ -n "$IS_BABI" ] || { echo "NOVEL=1 / FAR=1 are for the memory limbs (--array=11,13-16)"; exit 1; }
        [ "${NOVEL:-}" = "1" ] && [ "${FAR:-}" = "1" ] && { echo "NOVEL=1 and FAR=1: one read-out per job"; exit 1; }
        NSETS=""
        NOUT="$RES/far"
        if [ "${NOVEL:-}" = "1" ]; then
            # mode reset: a ladder-trained limb's SETS carry its rule (later --set wins)
            NSETS="--set v2_keep_novel=${NOVEL_K:-3} --set v2_keep_novel_mode=novel"
            NOUT="$RES/novel"
            if [ "${NOVEL_AGE:-}" = "1" ]; then
                NSETS="$NSETS --set carry_age_pos=true"
                NOUT="$RES/novel_age"
            fi
            if [ "${KEEP_START:-}" = "1" ]; then
                # the checkpoint has no keep net yet: its 31 missing keys ARE the start
                NSETS="--set v2_keep_novel=0 --set v2_keep_novel_mode=novel --set v2_keep_policy=true --allow_key_mismatch"
                NOUT="$RES/keep_start"
            fi
            if [ -n "${RULE:-}" ]; then
                { [ -z "${KEEP_START:-}${NOVEL_AGE:-}${ONLY32K:-}" ] && [ "${NOVEL_K:-3}" = "3" ]; } || {
                    echo "RULE= is its own eviction: not with KEEP_START / NOVEL_AGE / ONLY32K / NOVEL_K"; exit 1; }
                case "$RULE" in
                    ladder) NSETS="$NSETS --set v2_keep_novel_mode=ladder" ;;
                    rr)     NSETS="$NSETS --set v2_keep_novel_mode=rr --set v2_keep_novel_alpha=0.75" ;;
                    global) NSETS="$NSETS --set v2_keep_novel_mode=global --set v2_keep_novel_min_new=6" ;;
                    tuned)
                        TSETS=$(python - "$RES/rules_select/keep_rules.json" <<'CHECK'
import json, os, sys
if not os.path.exists(sys.argv[1]):
    sys.exit(f"ERROR: {sys.argv[1]} is missing: run RULES_SELECT=1 first")
j = json.load(open(sys.argv[1]))
if j["skip"]:
    sys.exit(f"ERROR: the tuning job skipped the tuned arm: {j['reason']}")
print(" ".join(f"--set {x}" for x in j["set"]))
CHECK
) || exit 1
                        echo "    tuned pick from rules_select: $TSETS"
                        NSETS="$TSETS" ;;
                    *) echo "RULE=$RULE: one of ladder | rr | global | tuned"; exit 1 ;;
                esac
                NOUT="$RES/rule_$RULE"
            fi
            # never write over a finished read-out (novel/, keep_start/ above all)
            for D_ in $([ -z "${ONLY32K:-}" ] && echo "$NOUT") $({ [ -n "${RULE:-}" ] || [ -n "${ONLY32K:-}" ]; } && echo "${NOUT}_32k"); do
                [ -e "$D_/items.jsonl" ] && { echo "ERROR: $D_/items.jsonl is already written"; exit 1; }
            done
        fi
        if [ -n "${RULE:-}" ] || [ -n "${ONLY32K:-}" ]; then
            # the 32k set: fail now, not after the 2 h 800-item probe
            ls "$BABILONG_PATH"/32k/qa1-*.parquet >/dev/null 2>&1 || [ -e "$BABILONG_PATH/data/qa1/32k.json" ] || {
                echo "ERROR: no qa1 32k split under $BABILONG_PATH (looked for 32k/qa1-*.parquet and data/qa1/32k.json):"
                echo "       fetch it (evals/download_datasets.py) or set BABILONG_PATH"; exit 1; }
        fi
        if [ -z "${ONLY32K:-}" ]; then
            step "fact probe in the buffer (${NSETS:-as the limb trained}), qa1 2k-16k (8 x 512, T $T)"
            python evals/diag_fact_probe.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS $NSETS \
                --dataset_path "$BABILONG_PATH" --dataset_repo "$BABILONG_REPO" \
                --lengths 2k 4k 8k 16k --max_items 200 --seq_len 512 --num_chunks 8 \
                --T "$T" --restore 16 --out_dir "$NOUT" || RC_ALL=$?
            echo "=== pm_read $LIMB (${NOUT##*/}) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $NOUT ==="
        fi
        if [ -n "${RULE:-}" ] || [ -n "${ONLY32K:-}" ]; then
            step "fact probe in the buffer (${NSETS}), qa1 32k (64 chunks of 512, T $T)"
            python evals/diag_fact_probe.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS $NSETS \
                --dataset_path "$BABILONG_PATH" --dataset_repo "$BABILONG_REPO" \
                --lengths 32k --max_items 200 --seq_len 512 --num_chunks 8 \
                --T "$T" --restore 16 --out_dir "${NOUT}_32k" || RC_ALL=$?
            echo "=== pm_read $LIMB (${NOUT##*/}_32k) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> ${NOUT}_32k ==="
        fi
        exit $RC_ALL
    fi
    # ROWVALUE=1 (2026-12-19, the learned eviction, option 2): the model stays
    # frozen.  evals/measure_row_value.py scores each story's question under many
    # random 64-row memories, which gives every row ever written a measured value;
    # tools/fit_keep_policy.py then fits the keep policy to those values and
    # writes pm-babi-fit/checkpoint_$STOP.  READ FIRST row_value_ceiling.json:
    # `fact` (the needed chunk whole + the newest rows) against `own` at 5+ chunks
    # back is all that better eviction can win on this model.  Book text: mix
    # rows 48,000 on, which no pack used.  Shards resume: if it hits the
    # wall, submit the same line again.
    #   sbatch --array=11 -t 10:00:00 --export=ALL,ROWVALUE=1,RUN_SUFFIX=-fb,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    #   then read the fitted policy in the model, against keeprules/ and novel/:
    #   sbatch --array=11 -t 6:00:00 --export=ALL,FAR=1,RUN_SUFFIX=-fit,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    # AROUND=1 (2026-12-22, option 2b): the same, but each row is valued around the
    # memory the keep policy really held (measure_row_value.py --around_own), so a
    # duplicate or a conflicting row shows; answer value only (TEXT_WEIGHT 0); the
    # epoch is chosen on stories the report does not use.  Round 1 measures the
    # untrained start on pm-babi-fb; round 2 measures round 1's fit, and its
    # row_value_ceiling_around.json `own` column is that fit scored by real forwards.
    #   sbatch --array=11 -t 12:00:00 --export=ALL,ROWVALUE=1,AROUND=1,RUN_SUFFIX=-fb,FIT_OUT=pm-babi-fit2b1,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    #   sbatch --array=11 -t 12:00:00 --export=ALL,ROWVALUE=1,AROUND=1,RUN_SUFFIX=-fit2b1,FIT_OUT=pm-babi-fit2b2,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    #   then FAR=1 with RUN_SUFFIX=-fit2b2, against keep_start/, novel/ and -fit
    # Option 2c (2026-12-25): 2b lost the near range and book text.  Two fixes, one
    # round, both refit round 1's values (the shards resume, nothing is re-measured):
    # TEXT_WEIGHT=0.03 back (2c-text, the split test), and STAY_NEAR=1, the fit kept
    # within the measurement's 16 swapped rows of the memory it was measured around.
    #   sbatch --array=11 -t 2:00:00 --export=ALL,ROWVALUE=1,AROUND=1,RUN_SUFFIX=-fb,FIT_OUT=pm-babi-fit2ctext,TEXT_WEIGHT=0.03,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    #   sbatch --array=11 -t 2:00:00 --export=ALL,ROWVALUE=1,AROUND=1,RUN_SUFFIX=-fb,FIT_OUT=pm-babi-fit2c,TEXT_WEIGHT=0.03,STAY_NEAR=1,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    #   then FAR=1 with RUN_SUFFIX=-fit2ctext and -fit2c, against keep_start/ and -fit
    # Step 4 (2026-12-26): option 2 refit (random-hand values, text weight 0.03) with
    # every epoch saved (SAVE_EPOCHS=1 -> FIT_OUT/epochs.pt), then SELECT=1 chooses
    # among the epochs and their blends toward the start by REAL forwards on fresh
    # stories (evals/select_keep_policy.py -> SEL_OUT), then FAR=1 on SEL_OUT.
    #   sbatch --array=11 -t 10:00:00 --export=ALL,ROWVALUE=1,RUN_SUFFIX=-fb,FIT_OUT=pm-babi-fit4,SAVE_EPOCHS=1,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    #   sbatch --array=11 -t 6:00:00 --export=ALL,SELECT=1,RUN_SUFFIX=-fb,EPOCHS_RUN=pm-babi-fit4,SEL_OUT=pm-babi-sel4,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    #   sbatch --array=11 -t 6:00:00 --export=ALL,FAR=1,RUN_SUFFIX=-sel4,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    # PG=1 (2026-12-28, the last eviction test; Henry: policy gradient as a final
    # test before marking off far recall).  The model frozen; evals/pg_keep_policy.py
    # tunes the keep net from the untrained start by REINFORCE on real forwards
    # (step 4's objective, answer + 0.03 x text), on stories over mix rows 48,000-
    # 59,999, and writes snapshots to cortex-pm/$PG_OUT/epochs.pt.  Then SELECT=1
    # chooses among them on fresh stories (60,000+), then FAR=1.  PRE-REGISTERED:
    # tools/read_last_tests.py Q13 (pooled 2+ vs keep_start/, lower CI > 0, d=1 guard).
    #   sbatch --array=11 -t 8:00:00 --export=ALL,PG=1,RUN_SUFFIX=-fb,PG_OUT=pm-babi-pg,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    #   sbatch --array=11 -t 6:00:00 --export=ALL,SELECT=1,RUN_SUFFIX=-fb,EPOCHS_RUN=pm-babi-pg,SEL_OUT=pm-babi-pgsel,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    #   sbatch --array=11 -t 6:00:00 --export=ALL,FAR=1,RUN_SUFFIX=-pgsel,STOP_BABI=48558 pace/pm_limb_readout.sbatch
    if [ "${PG:-}" = "1" ]; then
        { [ "$LIMB" = "babi" ] && [ "${RUN_SUFFIX:-}" = "-fb" ]; } || {
            echo "PG=1 runs on the parent pm-babi-fb (--array=11, RUN_SUFFIX=-fb)"; exit 1; }
        [ -n "${PG_OUT:-}" ] || { echo "PG=1 needs PG_OUT="; exit 1; }
        step "policy-gradient keep tuning (${PG_STORIES:-3000} stories, T $T)"
        RC_ALL=0
        python evals/pg_keep_policy.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
            --set v2_keep_policy=true --out_run "cortex-pm/$PG_OUT" \
            --data data/pg19_fw50_olmo_len4096 --stories "${PG_STORIES:-3000}" \
            --lr "${PG_LR:-1e-4}" --max_minutes "${PG_MINUTES:-420}" --T "$T" || RC_ALL=$?
        if [ -e "cortex-pm/$PG_OUT/pg_log.json" ]; then
            mkdir -p "eval_results/pm/limbs/$PG_OUT"
            cp "cortex-pm/$PG_OUT/pg_log.json" "eval_results/pm/limbs/$PG_OUT/pg_log.json"
        fi
        echo "=== pm_read $LIMB (PG) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> cortex-pm/$PG_OUT ==="
        exit $RC_ALL
    fi
    if [ "${SELECT:-}" = "1" ]; then
        { [ "$LIMB" = "babi" ] && [ "${RUN_SUFFIX:-}" = "-fb" ]; } || {
            echo "SELECT=1 runs on the parent pm-babi-fb (--array=11, RUN_SUFFIX=-fb)"; exit 1; }
        [ -n "${EPOCHS_RUN:-}" ] && [ -n "${SEL_OUT:-}" ] || { echo "SELECT=1 needs EPOCHS_RUN= and SEL_OUT="; exit 1; }
        [ -e "cortex-pm/$EPOCHS_RUN/epochs.pt" ] || {
            echo "cortex-pm/$EPOCHS_RUN/epochs.pt is missing: fit with ROWVALUE=1 SAVE_EPOCHS=1 first"; exit 1; }
        step "choose a keep policy by real forwards (${SEL_STORIES:-1200} fresh stories, T $T)"
        RC_ALL=0
        python evals/select_keep_policy.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
            --set v2_keep_policy=true --epochs "cortex-pm/$EPOCHS_RUN/epochs.pt" \
            --run "cortex-pm/$LIMB_RUN" --step "$STOP" --out_run "cortex-pm/$SEL_OUT" \
            --data data/pg19_fw50_olmo_len4096 --stories "${SEL_STORIES:-1200}" --T "$T" || RC_ALL=$?
        if [ -e "cortex-pm/$SEL_OUT/keep_select.json" ]; then
            mkdir -p "eval_results/pm/limbs/$SEL_OUT"
            cp "cortex-pm/$SEL_OUT/keep_select.json" "eval_results/pm/limbs/$SEL_OUT/keep_select.json"
        fi
        echo "=== pm_read $LIMB (SELECT) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> eval_results/pm/limbs/$SEL_OUT ==="
        exit $RC_ALL
    fi
    if [ "${ROWVALUE:-}" = "1" ]; then
        if [ "${AROUND:-}" = "1" ]; then
            [ "$LIMB" = "babi" ] || { echo "AROUND=1 is for the babi limb (--array=11)"; exit 1; }
            [ -n "${FIT_OUT:-}" ] || { echo "AROUND=1 needs FIT_OUT= (the run the fitted policy goes to)"; exit 1; }
            [ "pm-babi${FIT_OUT#pm-babi}" = "$FIT_OUT" ] && [ "$FIT_OUT" != "$LIMB_RUN" ] || {
                echo "FIT_OUT=$FIT_OUT: a new pm-babi-* run, not the measured one"; exit 1; }
            [ -e "cortex-pm/$FIT_OUT/checkpoint_$STOP/chkpt.pt" ] && {
                echo "cortex-pm/$FIT_OUT/checkpoint_$STOP is already written: pick another FIT_OUT"; exit 1; }
            RV="cortex-pm/$LIMB_RUN/row_value_around"
            MARGS="--set v2_keep_policy=true --around_own --rounds 2"
            OUT_RUN="cortex-pm/$FIT_OUT"
            TW=${TEXT_WEIGHT:-0}
            TAG=_around
        else
            { [ "$LIMB" = "babi" ] && [ "${RUN_SUFFIX:-}" = "-fb" ]; } || {
                echo "ROWVALUE=1 measures pm-babi-fb (--array=11, RUN_SUFFIX=-fb)"; exit 1; }
            RV="cortex-pm/$LIMB_RUN/row_value"
            MARGS=""
            OUT_RUN="cortex-pm/${FIT_OUT:-pm-babi-fit}"
            TW=${TEXT_WEIGHT:-0.03}
            TAG=""
        fi
        step "measured row value (${STORIES:-2400} stories of 24 chunks, T $T${TAG:+, around the policy memory})"
        python evals/measure_row_value.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS $MARGS \
            --data data/pg19_fw50_olmo_len4096 --start_row 48000 --stories "${STORIES:-2400}" \
            --T "$T" --out_dir "$RV" || exit 1
        cp "$RV/ceiling.json" "$RES/row_value_ceiling$TAG.json"
        [ -n "${STAY_NEAR:-}" ] && [ "${AROUND:-}" != "1" ] && { echo "STAY_NEAR=1 needs AROUND=1"; exit 1; }
        step "fit the keep policy (text weight $TW${STAY_NEAR:+, within --swap rows of own})"
        # with SAVE_EPOCHS the forecast pick may write nothing; the saved epochs still go on to SELECT
        if ! python tools/fit_keep_policy.py --values "$RV" --run "cortex-pm/$LIMB_RUN" --step "$STOP" \
                --out_run "$OUT_RUN" --text_weight "$TW" ${STAY_NEAR:+--stay_near} ${SAVE_EPOCHS:+--save_epochs}; then
            { [ -n "${SAVE_EPOCHS:-}" ] && [ -e "$OUT_RUN/epochs.pt" ]; } || exit 1
        fi
        mkdir -p "eval_results/pm/limbs/${OUT_RUN#cortex-pm/}"
        cp "$OUT_RUN/keep_fit.json" "eval_results/pm/limbs/${OUT_RUN#cortex-pm/}/keep_fit.json"
        echo "=== pm_read $LIMB (ROWVALUE) finished ($(date +%H:%M:%S)) -> $RES ==="
        exit 0
    fi
    # HORIZON=1 (2026-12-09, long-term plan stage 1, problem 5): how far back
    # E and Z each still matter, never measured on v2 (the Oct v1 battery: Z
    # d 1-2, E d 3-5).  I(d), d 1-7 on PG-19: another document's write swapped
    # in for ONE chunk's E (or Z) only (evals/eval_influence_horizon.py).  Both
    # runs score the same 200 rows with the same s0 seeds, so they pair per row.
    # Reading PRE-REGISTERED in tools/stage1_reading.py (Z's far share vs E's).
    #   sbatch --array=11 -t 5:00:00 --export=ALL,HORIZON=1 pace/pm_limb_readout.sbatch
    # -> $RES/horizon_e, $RES/horizon_z.  ~1 h per channel at 200 rows.
    if [ "${HORIZON:-}" = "1" ]; then
        [ -n "$IS_BABI" ] || { echo "HORIZON=1 is for the memory limbs (--array=11,13-16)"; exit 1; }
        for CH in e z; do
            step "influence horizon, channel $CH: I(d), d 1-7, PG-19 (T $T)"
            python evals/eval_influence_horizon.py --model_name "$MODEL" --checkpoint "$CKPT" \
                $SETS --data "$PG19_VAL" --n_chunks 8 --depths 1 2 3 4 5 6 7 \
                --damage donor --damage_channel "$CH" --T "$T" --max_examples 200 \
                --dtype float32 --out_dir "$RES/horizon_$CH" || RC_ALL=$?
        done
        echo "=== pm_read $LIMB (HORIZON) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $RES/horizon_{e,z} ==="
        exit $RC_ALL
    fi
    # Gate row 7 (the Z row): content tests only, at this T.  Here, not with
    # [10]'s CONTENT_ONLY below: the babi battery exits before reaching it.
    if [ "${CONTENT_ONLY:-}" = "1" ]; then
        [ -n "$IS_BABI" ] || { echo "CONTENT_ONLY=1 needs a memory limb (--array=11,13-16)"; exit 1; }
        content_tests
        echo "=== pm_read $LIMB (CONTENT_ONLY, T $T) finished rc=$RC_ALL -> $RES ==="
        exit $RC_ALL
    fi
    EXPECT=""
    [ -n "$IS_BABI" ] && EXPECT="--expect_memory"
    step "val NLL pg19"
    python evals/eval_val_nll.py --model_name "$MODEL" --checkpoint "$CKPT" \
        --data "$PG19_VAL" $SETS --n_chunks 8 --T "$T" --max_examples 400 \
        --boot 2000 --dtype float32 $EXPECT --label "pm-$LIMB/pg19" \
        --out "$RES/val_nll_pg19.json" || RC_ALL=$?
    mc_suite
    step "BABILong qa1 qa2 qa3, 1k-32k (8 x 512, T $T)"
    python evals/eval_babilong.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
        --dataset_path "$BABILONG_PATH" --dataset_repo "$BABILONG_REPO" \
        --tasks qa1 qa2 qa3 --max_examples "$BABILONG_MAX" --seq_len 512 --num_chunks 8 \
        --T "$T" --score_nll --rank_answers --pmi \
        --out_dir "$RES/babilong" || RC_ALL=$?
    step "LongMemEval (all, 8 x 512, T $T)"
    python evals/eval_longmemeval.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
        --dataset_path data/LongMemEval --max_examples 0 --seq_len 512 --num_chunks 8 \
        --T "$T" --score_nll --out_dir "$RES/longmemeval" || RC_ALL=$?
    if [ -n "$IS_BABI" ]; then
        step "depth tests (202-chunk books)"
        python evals/diag_chunk1_drift.py --model_name "$MODEL" --checkpoint "$CKPT" \
            $SETS --data "$PG19_VAL" --T "$T" --parts drift,gates,restart,recency \
            --drift_chunks 202 --drift_streams 6 --depths 8,16,32,64,128 \
            --dtype float32 --out_dir "$RES/depth" || RC_ALL=$?
        step "read probe (R, gate row 3)"
        python evals/diag_fact_probe.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
            --dataset_path "$BABILONG_PATH" --dataset_repo "$BABILONG_REPO" \
            --lengths 2k 4k 8k 16k --max_items 200 --seq_len 512 --num_chunks 8 \
            --T "$T" --read_probe --out_dir "$RES/read_probe" || RC_ALL=$?
    fi
    echo ""
    echo "=== pm_read $LIMB (gate battery) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $RES ==="
    exit $RC_ALL
fi
# PHASE0=1: probe_plan_20261129.md Phase 0, eval-only.  P0 = the dissect (R's
# fact-in-window floor and teleport rows, qa1 qa2 2k-16k), then the fact probe
# with --read_probe (locate, key geometry, oracle attention, sharpening, the
# oracle rows; evals/read_probe.py).  The READING line at the end of the
# read_probe step is provisional: read it against the plan's table.
#   sbatch --array=10 -t 12:00:00 --export=ALL,RUN_SUFFIX=-long,V2_PAIRING=independent,STOP=44558,PHASE0=1 pace/pm_limb_readout.sbatch
#   sbatch --array=10 -t 12:00:00 --export=ALL,PHASE0=1 pace/pm_limb_readout.sbatch     (FIFO v2capwarm @40146)
#   sbatch --array=6  -t 12:00:00 --export=ALL,PHASE0=1 pace/pm_limb_readout.sbatch     (cortex-final: blending ring,
#        so only R, fact-in-window and sharpening are identifiable; the row/attention conditions skip)
# ~6-9 h: the read probe roughly doubles the fact probe's ~2-4 h.
# P5CTL=1 (2026-11-30): the read probe ALONE, into read_probe_p5ctl/, for the
# sharpened-donor control (read_probe.sharpen_control) that the first Phase 0
# runs lacked; the committed dissect/ and read_probe/ stay as they are.  ~3 h.
if [ "${PHASE0:-}" = "1" ]; then
    case "$LIMB" in v2capwarm|ref_cortex) ;; *)
        echo "PHASE0=1 is for v2capwarm (--array=10) or ref_cortex (--array=6)"; exit 1 ;;
    esac
    RP_DIR="$RES/read_probe"
    if [ "${P5CTL:-}" = "1" ]; then
        RP_DIR="$RES/read_probe_p5ctl"
    else
        step "P0 dissect: qa1 qa2 2k-16k (8 x 512, T $T)"
        python evals/diag_babilong_dissect.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
            --dataset_path "$BABILONG_PATH" --dataset_repo "$BABILONG_REPO" \
            --tasks qa1 qa2 --lengths 2k 4k 8k 16k --max_items 200 --seq_len 512 \
            --num_chunks 8 --T "$T" --out_dir "$RES/dissect" || RC_ALL=$?
    fi
    step "P1-P5 read probe: qa1 2k-16k (8 x 512, T $T)"
    python evals/diag_fact_probe.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
        --dataset_path "$BABILONG_PATH" --dataset_repo "$BABILONG_REPO" \
        --lengths 2k 4k 8k 16k --max_items 200 --seq_len 512 --num_chunks 8 \
        --T "$T" --read_probe --out_dir "$RP_DIR" || RC_ALL=$?
    echo ""
    echo "=== pm_read $LIMB (PHASE0) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $RES ==="
    exit $RC_ALL
fi
# CONTENT_ONLY=1 on [10]: just z_content/ + e_content/ on a limb already read
# (2026-11-09: v2capwarm's Z rank fell 9.9 -> 3.5; is Z still carrying content?)
if [ "${CONTENT_ONLY:-}" = "1" ]; then
    [ "$LIMB" = "v2capwarm" ] || { echo "CONTENT_ONLY=1 is for v2capwarm (--array=10)"; exit 1; }
    content_tests
    echo ""
    echo "=== pm_read $LIMB (CONTENT_ONLY) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $RES ==="
    exit $RC_ALL
fi
if [ "${COMPARE_ONLY:-}" = "1" ]; then
    [ "$LIMB" = "both" ] || { echo "COMPARE_ONLY=1 is for the pm-both baseline (--array=0)"; exit 1; }
    depth_babilong
    echo ""
    echo "=== pm_read both (COMPARE_ONLY) finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $RES ==="
    exit $RC_ALL
fi

if [ "$LIMB" != "ref_cortex" ] && [ "$LIMB" != "ref_control" ]; then
    EXPECT=""
    [ "$LIMB" != "recall_ctrl" ] && EXPECT="--expect_memory"
    for PAIR in "fwedu:$FWEDU_VAL" "pg19:$PG19_VAL"; do
        KEY=${PAIR%%:*}; DATA=${PAIR#*:}
        step "val NLL $KEY"
        python evals/eval_val_nll.py --model_name "$MODEL" --checkpoint "$CKPT" \
            --data "$DATA" $SETS --n_chunks 8 --T "$T" --max_examples 400 \
            --boot 2000 --dtype float32 $EXPECT --label "pm-$LIMB/$KEY" \
            --out "$RES/val_nll_$KEY.json" || RC_ALL=$?
    done
fi

step "recall probe"
python evals/score_recall_probe.py --model_name "$MODEL" --checkpoint "$CKPT" \
    $SETS --data "$RECALL_VAL" --T "$T" --max_rows 400 --dtype float32 \
    --out_dir "$RES/recall" || RC_ALL=$?

content_tests
if [ "$LIMB" = "edrop" ]; then
    step "full 2x2, in distribution"
    python evals/eval_carry_2x2.py --model_name "$MODEL" --checkpoint "$CKPT" $SETS \
        --data "$PG19_VAL" --n_chunks 8 --T "$T" --max_examples 400 --dtype float32 \
        --z_null off --out_dir "$RES/edrop_2x2" || RC_ALL=$?
fi
if [ "$LIMB" = "both" ] || [ "$LIMB" = "recall" ]; then
    step "influence horizon (both channels)"
    python evals/eval_influence_horizon.py --model_name "$MODEL" --checkpoint "$CKPT" \
        $SETS --data "$PG19_VAL" --n_chunks 8 --depths 1 2 3 4 5 6 7 \
        --damage donor --damage_channel both --T "$T" --max_examples 100 \
        --dtype float32 --out_dir "$RES/horizon" || RC_ALL=$?
fi
if [ "$LIMB" = "v2capwarm" ] || [ "$LIMB" = "both" ] || [ "$LIMB" = "lownorm" ] || [ "$LIMB" = "carrydrop" ]; then
    mc_suite
fi
[ "$LIMB" = "v2capwarm" ] && depth_babilong
echo ""
echo "=== pm_read $LIMB finished rc=$RC_ALL ($(date +%H:%M:%S)) -> $RES ==="
exit $RC_ALL
