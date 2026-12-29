#!/bin/bash
#SBATCH --account=gts-aivanova7-lab
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64GB
#SBATCH -t 4:00:00
#SBATCH -q inferno
#SBATCH -J pm_prep
#SBATCH -o logs/Report-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=henryyjiang42@gmail.com
# ============================================================================
# POST-MORTEM PACK PREP -- tokenizer only, CPU.  Run it BEFORE
# `sbatch --array=0-5 pace/pm_limbs.sbatch` (limbs 4/5 refuse without it) and
# before the babi limbs (--array=9-10).
#
#   sbatch pace/pm_prep_packs.sh     (a CPU job; chain the limbs with
#                                     --dependency=afterok:<job> --kill-on-invalid-dep=yes)
#   bash pace/pm_prep_packs.sh       (login node: the babi pack is num_proc 1, slow)
#
# A pack dir is skipped when it exists, and save_to_disk writes in place: if a
# build is killed mid-save, rm -rf that dir before re-running.
#
# TRAIN  data/pg19fw50_recall_train_len4096   first 16,000 rows of the 5B mix
#        pack, EVERY row augmented (frac 1.0) with two facts in chunks 0..5 and
#        a probe about one of them at the end of chunk 7.  Fact-to-probe
#        distance is 2..7 chunks = 0.5..1.75 ring laps, so the probe straddles
#        the one-lap mark the trained gates forget at.  The second fact is a
#        same-format distractor (BABILong's shape: the right fact among wrong
#        ones), so "copy the last code word you saw" does not solve it.
#        16,000 rows = 2x the 8,000 a 2,000-update batch-4 limb reads, so the
#        1.10 check_pack margin holds with room.
#        CAVEAT TO STATE WITH ANY NULL: the probe supervises ~1 answer token in
#        4,096 per row, so the retention gradient is sparse.  8,000 probes is
#        the whole signal.
# VAL    data/pg19_val_recall_len4096        400 held-out PG-19 rows, same
#        recipe, for round 2's probe-accuracy-by-distance read-out on every limb
#        (and on 38,146 itself, which never trained on probes: the zero point).
# ============================================================================
set -e
cd ~/cortex-finetune
module load anaconda3
conda activate cortex-retro
export HF_HUB_OFFLINE=1

TOK=ckpts/olmo-retrofit-cortex
MIX=data/pg19_fw50_olmo_len4096
VAL=data/pg19_olmo_validation_len4096_strided
TRAIN_OUT=data/pg19fw50_recall_train_len4096
VAL_OUT=data/pg19_val_recall_len4096
COMMON="--frac 1.0 --n_facts 2 --n_chunks 8 --fact_chunks 0,1,2,3,4,5"
# DIFFERENT SEEDS, on purpose.  prepare_recall_mix seeds each row's facts from
# (seed, row index) alone, so one seed for both packs makes val row i ask
# EXACTLY train row i's question with the same answer -- a probe the recall
# limb may have seen once in training.  Caught 2026-10-28 on the first build
# (both packs' sample tail: "lonely basket" -> "rush").
TRAIN_SEED=74
VAL_SEED=75

for d in "$MIX" "$VAL" "$TOK"; do
    [ -e "$d" ] || { echo "ERROR: missing $d"; exit 1; }
done

# The limbs' out dir, created HERE and not by the six array tasks: final5b_shared
# makes it on first use, and six tasks starting together can race between its
# `[ ! -L ]` and `[ -e ]` checks -- the loser sees the winner's fresh symlink and
# exits on "exists but is not a symlink".
export SCRATCH=${SCRATCH:-$HOME/scratch}
if [ ! -L cortex-pm ]; then
    [ -e cortex-pm ] && { echo "ERROR: ~/cortex-finetune/cortex-pm exists and is not a symlink"; exit 1; }
    mkdir -p "$SCRATCH/cortex-pm" && ln -s "$SCRATCH/cortex-pm" cortex-pm
fi
echo "limb out dir: cortex-pm -> $(readlink cortex-pm)"

if [ -d "$TRAIN_OUT" ]; then
    echo "exists, skipping: $TRAIN_OUT"
else
    python tools/prepare_recall_mix.py --data "$MIX" --tokenizer "$TOK" \
        --out "$TRAIN_OUT" --max_rows 16000 --num_proc 8 $COMMON --seed $TRAIN_SEED
fi
if [ -d "$VAL_OUT" ]; then
    echo "exists, skipping: $VAL_OUT"
else
    python tools/prepare_recall_mix.py --data "$VAL" --tokenizer "$TOK" \
        --out "$VAL_OUT" --max_rows 400 $COMMON --seed $VAL_SEED
fi

python tools/check_pack.py --data "$TRAIN_OUT" --steps 2000 --batch_size 4
python - "$TRAIN_OUT" "$VAL_OUT" "$TOK" <<'EOF'
import sys
from datasets import load_from_disk
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[3])
for p in sys.argv[1:3]:
    ds = load_from_disk(p)
    n = min(len(ds), 300)
    hit = sum("code word" in tok.decode(ds[i]["input_ids"][-40:]) for i in range(n))
    print(f"{p}: {len(ds)} rows, probe present in {hit}/{n} of the first {n} row tails")
    if hit < 0.9 * n:
        sys.exit(f"ERROR: frac 1.0 should put a probe on nearly every row; "
                 f"{hit}/{n} means the splice skipped rows (padded rows are skipped)")
EOF

# BABI   data/pg19fw50_babi_train_len4096   probe_plan_20261129 Phase 1 (pm_limbs
#        [9] babi / [10] babi_ctrl).  The same first 16,000 mix rows, EVERY row a
#        generated bAbI qa1/qa2 story (4-12 sentences at random positions over
#        all 8 chunks, story order kept) with eval_babilong's own prompt and the
#        answer as the row's last tokens.  qa3 is never generated (held out).
#        frac 1.0 like the recall pack -- read_fix_plan_20261116 says "25%, the
#        same fraction as pm-recall", but pm-recall was built at 1.0 (above);
#        one supervised answer per row is sparse enough.  Seed 76: neither
#        recall pack's.  num_proc 1 so the per-distance stats line is exact.
BABI_OUT=data/pg19fw50_babi_train_len4096
if [ -d "$BABI_OUT" ]; then
    echo "exists, skipping: $BABI_OUT"
else
    python tools/prepare_recall_mix.py --data "$MIX" --tokenizer "$TOK" \
        --out "$BABI_OUT" --max_rows 16000 --format babi --frac "${BABI_FRAC:-1.0}" \
        --n_chunks 8 --seed 76
fi
python tools/check_pack.py --data "$BABI_OUT" --steps 2000 --batch_size 4

# BABIFAR  data/pg19fw50_babifar_train_len4096  (2026-12-15, long-term plan stage 2:
#        the novelty-keep and age limbs and their twin, branched from
#        pm-babi-fb@48558, whose 16,000-row babi pack is used up).  Mix rows
#        16,000-31,999 (text no babi pack used), seed 77, the babi recipe plus:
#        --babi_far 0.5     half the rows put the whole story >= 5 chunks before
#                           the question (support at d 5-7), the band retention
#                           is read on; the other half stay uniform
#        --babi_stale 0.75  three in four qa1 rows: the asked person also moved
#                           earlier to another room, the out-of-date fact an age
#                           read must rank below the newest (Q6/Q7 post-hoc: the
#                           retention gain was 0 on such items)
FAR_OUT=data/pg19fw50_babifar_train_len4096
if [ -d "$FAR_OUT" ]; then
    echo "exists, skipping: $FAR_OUT"
else
    python tools/prepare_recall_mix.py --data "$MIX" --tokenizer "$TOK" \
        --out "$FAR_OUT" --start_row 16000 --max_rows 16000 --format babi --frac 1.0 \
        --n_chunks 8 --babi_far 0.5 --babi_stale 0.75 --seed 77
fi
python tools/check_pack.py --data "$FAR_OUT" --steps 2000 --batch_size 4
python - "$BABI_OUT" "$FAR_OUT" "$TOK" <<'EOF'
import sys
from datasets import load_from_disk
from transformers import AutoTokenizer
tok = AutoTokenizer.from_pretrained(sys.argv[-1])
for p in sys.argv[1:-1]:
    ds = load_from_disk(p)
    n = min(len(ds), 300)
    hit = sum("Question: Where is" in tok.decode(ds[i]["input_ids"][-200:]) for i in range(n))
    print(f"{p}: {len(ds)} rows, bAbI prompt in {hit}/{n} of the first {n} row tails")
    print("sample tail:", tok.decode(ds[0]["input_ids"][-40:]).encode("ascii", "replace").decode())
    if hit < 0.9 * n:
        sys.exit(f"ERROR: frac 1.0 should end nearly every row in the prompt; {hit}/{n}")
EOF

# BABIMIX  data/pg19fw50_babimix_train_len4096  (2026-12-17, the task-mix limb,
#        pm_limbs FROM_FB=1 TASK_MIX=1; read Q12).  The babifar recipe (same mix
#        rows 16,000-31,999, far 0.5, stale 0.75, seed 77) with the stories drawn
#        from qa1 qa2 qa4 qa6 qa9 qa10.  The possession family qa5 qa7 qa8 and qa3
#        are never generated: transfer is read on qa5 + qa8 (Henry, 2026-12-17).
#        The task draw consumes the rng differently from qa1/qa2 only, so the far
#        and stale rows are not babifar's row for row, only in share.  Not in the
#        "Where is" check above: qa4/qa6/qa9/qa10 ask other questions.
MIX_OUT=data/pg19fw50_babimix_train_len4096
if [ -d "$MIX_OUT" ]; then
    echo "exists, skipping: $MIX_OUT"
else
    python tools/prepare_recall_mix.py --data "$MIX" --tokenizer "$TOK" \
        --out "$MIX_OUT" --start_row 16000 --max_rows 16000 --format babi --frac 1.0 \
        --n_chunks 8 --babi_far 0.5 --babi_stale 0.75 --seed 77 \
        --babi_tasks qa1,qa2,qa4,qa6,qa9,qa10
fi
python tools/check_pack.py --data "$MIX_OUT" --steps 2000 --batch_size 4
# replay each story to its answer, and the far / stale / task shares (the limb repeats this)
python tools/check_babi_pack.py --data "$FAR_OUT" --tokenizer "$TOK" \
    --expect_far 0.5 --expect_stale 0.75 --tasks qa1,qa2 || exit 1
python tools/check_babi_pack.py --data "$MIX_OUT" --tokenizer "$TOK" \
    --expect_far 0.5 --expect_stale 0.75 --tasks qa1,qa2,qa4,qa6,qa9,qa10 || exit 1

# BABISPAN  data/pg19fw50_babispan4_train_len4096  (2026-12-19, the learned
#        eviction limbs, pm_limbs FROM_FB=1 SPAN=4).  One story runs over 4
#        consecutive rows (32 chunks): facts anywhere in it, the question at the
#        end of the 4th row, so it reaches 0-31 chunks back.  In every earlier
#        pack a question reached 7 chunks at most, and the memory a row started
#        with came from another story, so keeping an old row never paid.  Mix
#        rows 32,000-47,999 (text no babi pack used), seed 78, qa1/qa2, stale 0.75.
SPAN_OUT=data/pg19fw50_babispan4_train_len4096
if [ -d "$SPAN_OUT" ]; then
    echo "exists, skipping: $SPAN_OUT"
else
    python tools/prepare_recall_mix.py --data "$MIX" --tokenizer "$TOK" \
        --out "$SPAN_OUT" --start_row 32000 --max_rows 16000 --format babi --frac 1.0 \
        --n_chunks 8 --babi_span 4 --babi_stale 0.75 --seed 78
fi
python tools/check_pack.py --data "$SPAN_OUT" --steps 2000 --batch_size 4
python tools/check_babi_pack.py --data "$SPAN_OUT" --tokenizer "$TOK" --span 4 \
    --expect_stale 0.75 --tasks qa1,qa2 || exit 1

# BABISHARE  data/pg19fw50_babishare{100,25,0}_train_len4096  (2026-12-28, the
#        bAbI-mix text-cost test, pm_limbs FROM_FB=1 BABI_SHARE=100|25|0; read
#        tools/read_last_tests.py Q14).  babi's recipe (qa1/qa2, no far or stale
#        draw) on mix rows 65,000-80,999 (past the selector's ~64,800; text no
#        pack and no read-out used), seed 79 for all three.  The row's first draw
#        decides augmented-or-plain, so the 25% pack's stories are the 100% pack's
#        on the same rows, and every plain row is the 0% pack's row token for token.
for SHARE in 100 25 0; do
    SHARE_OUT=data/pg19fw50_babishare${SHARE}_train_len4096
    FRAC=$(python -c "print($SHARE / 100)")
    if [ -d "$SHARE_OUT" ]; then
        echo "exists, skipping: $SHARE_OUT"
    else
        python tools/prepare_recall_mix.py --data "$MIX" --tokenizer "$TOK" \
            --out "$SHARE_OUT" --start_row 65000 --max_rows 16000 --format babi --frac "$FRAC" \
            --n_chunks 8 --seed 79
    fi
    python tools/check_pack.py --data "$SHARE_OUT" --steps 2000 --batch_size 4
    python tools/check_babi_pack.py --data "$SHARE_OUT" --tokenizer "$TOK" \
        --expect_frac "$FRAC" --tasks qa1,qa2 || exit 1
done
echo "packs ready."
