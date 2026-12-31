#!/bin/bash
#SBATCH --account=gts-aivanova7-lab
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=128GB
#SBATCH --gres=gpu:H200:1
#SBATCH --constraint=H200
#SBATCH -t 48:00:00
#SBATCH -q inferno
#SBATCH -J v2_long
#SBATCH -o logs/Report-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=henryyjiang42@gmail.com

# ============================================================================
# v2capwarm, LONG: the pm_limbs [8] limb (gated_v2 paired + E store cap 82 +
# warm-up carry) continued from checkpoint_38146 for one 48 h wall instead of
# 2,000 updates.  Everything but the length is pm_limbs.sbatch's, run as-is:
# same flags, LR x0.1 constant after 96 warmup steps, seed 75, ZNORM 78.9, the
# same post-run gate.  Differences:
#   batch 32       the 5B recipe's 131,072 tokens/update (the limbs ran 4)
#   no stop step   CELL_STEPS 20,000 is past what 48 h can reach (~7-8.5k
#                  updates at ~5-6.5k tok/s), so the WALL ends it: the timeout
#                  save at 20 min left is the final checkpoint, and pm_limbs
#                  stops python 8 min before the wall so the gate still runs.
#   saves          full resumable checkpoint every 600 updates (~4 h), so a
#                  node fault (links have died ~20 h in) costs <= ~4 h.
#                  NO PRUNING: ~13 GB per resumable + ~5.6 GB per model-only
#                  dir every 300 -> plan on ~250-300 GB under cortex-pm/.
#   no anneal      a branch's fresh schedule counts from 0 against the
#                  absolute max_steps, so the decay can never land inside this
#                  run; the final checkpoint is at constant LR, like the limbs.
#
#   first link:  sbatch pace/v2_long.sbatch
#   next link:   sbatch --export=ALL,RESUME_PATH=cortex-pm/pm-v2capwarm-long/checkpoint_<N>,V2_AGE_PRIOR=<same>,V2_PAIRING=<same> pace/v2_long.sbatch
#                (the end of each link prints this line with <N> filled in;
#                read the next link's "Resumed from" line, not the last logged
#                update -- a timeout save is behind where the link stopped)
# Knobs (via --export): LR_SCALE, WARM_P, E_CAP, V2_AGE_PRIOR, RUN_SUFFIX.
# V2_AGE_PRIOR defaults to 100 here: FIFO PINNED.  At a gap of 4 x 100 the
# gate's sigmoid is exactly 1 in fp32, so every decision is FIFO's and the
# score heads and beta get exactly zero gradient (checked on a trained-scale
# random head).  Why (2026-11-10): the 2,000-update pm-v2capwarm-stfix check
# (beta 0.25, contested-slot surrogate) DID leave FIFO -- replace rate
# 1.000 -> 0.531, evict-oldest 1.0 -> 0.25 -- but its training loss, paired
# step for step against pm-v2capwarm, got steadily worse: -0.002 / +0.004 /
# +0.009 / +0.058 nats over the four 500-update quarters, 99% of the last
# 200 updates worse.  The cause was the contested-slot surrogate (sign right
# at chance on the real weights; reverted).  Until pm-v2capwarm-b025 (the
# original surrogate at beta 0.25) is read, this run stays the configuration
# that worked: FIFO replace + E cap + warm-up.  If b025 holds up, launch with
# --export=ALL,V2_AGE_PRIOR=0.25.
# READ 2026-11-11 (b025 15431625_8, b025ind 15431627_8, paired per update vs
# pm-v2capwarm): the loss regression is gone -- median cost in the last 200
# updates +0.0013 (b025) / +0.0006 (b025ind), not accelerating (stfix:
# +0.078) -- and both keep every fresh write (replace 1.000) while choosing
# which old row to evict (evict-oldest 0.34 / 0.56).  vs FIFO: PG-19 chunks
# 2+ -0.0048 / -0.0042, recall at distance 5-7 -0.38 / -0.14 nats, depth
# never harmful to chunk 202 (b025).  b025 hurt BABILong qa2's gold margin
# (+0.17..+0.66 nats, 2k-32k); b025ind's depth/BABILong were cut off by the
# wall (REST_ONLY=1 reruns them).  Pairing is chosen on that read.
# ============================================================================

# THE FINAL RETRAIN (2026-12-31, plan_20261230 Part 1, stage 1): two runs at
# once from @38,146, both stopping at 44,558 (CELL_STEPS 6,412 = the deleted
# Replace's length) on the same seed-75 rows of the mix:
#   R1 Replace-2 (Replace's recipe + ladder E eviction):
#     sbatch --export=ALL,RUN_SUFFIX=-replace2,V2_AGE_PRIOR=0.25,V2_PAIRING=independent,KEEP_MODE=ladder,CELL_STEPS=6412 pace/v2_long.sbatch
#   R4 control text-match (CONTROL=1 = pm_limbs' ctltext: c-chunked, no memory):
#     sbatch --export=ALL,CONTROL=1,CELL_STEPS=6412 pace/v2_long.sbatch
# Each still ends at the wall if slower (the control holds 8 chunks to 4); the
# end of a link prints its next-link line with every knob filled in.

cd $SLURM_SUBMIT_DIR
export SLURM_ARRAY_TASK_ID=8                 # pm_limbs' v2capwarm
export RUN_SUFFIX=${RUN_SUFFIX:--long}
if [ -n "${CONTROL:-}" ]; then
    export SLURM_ARRAY_TASK_ID=15            # pm_limbs' ctltext -> pm-ctltext
    [ "$RUN_SUFFIX" = "-long" ] && export RUN_SUFFIX=""
    [ -z "${KEEP_MODE:-}" ] || { echo "CONTROL=1 has no memory: no KEEP_MODE"; exit 1; }
fi
export LIMB_BATCH=${LIMB_BATCH:-32}
export CELL_STEPS=${CELL_STEPS:-20000}
export LIMB_SAVE_INTERVAL=${LIMB_SAVE_INTERVAL:-300}
export DIAG_INTERVAL=${DIAG_INTERVAL:-50}
export V2_AGE_PRIOR=${V2_AGE_PRIOR:-100}
export WALL_LIMITED=1
export WALL_SECS=$(( 48 * 3600 ))            # keep equal to #SBATCH -t above
exec bash pace/pm_limbs.sbatch
