#!/bin/bash
#SBATCH --account=gts-aivanova7-lab
#SBATCH -N 1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32GB
#SBATCH -t 4:00:00
#SBATCH -q inferno
#SBATCH -J relabel
#SBATCH -o logs/Report-%j.out
#SBATCH --mail-type=END,FAIL
#SBATCH --mail-user=henryyjiang42@gmail.com
# ============================================================================
# RELABEL (2026-12-28, retrain blocker 4) -- CPU only, tokenizer + BABILong.
# tools/relabel_in_window.py rewrites every BABILong records.jsonl with the
# story-only in-window flag (old flag kept as gold_in_window_incl_suffix).  A
# file whose chunking it cannot reproduce exactly is left untouched and listed
# FAIL (the b2 blank-context run is expected to be one); re-running skips the
# files already done.  Then commit + push eval_results; read Q15 of
# tools/read_last_tests.py.
#
#   sbatch pace/relabel_in_window.sbatch
#   sbatch --export=ALL,DRY_RUN=1 pace/relabel_in_window.sbatch   (report only)
# ============================================================================
cd ~/cortex-finetune
module load anaconda3
conda activate cortex-retro
export HF_HUB_OFFLINE=1
echo "    commit: $(git rev-parse --short HEAD)"
DRY=""
[ "${DRY_RUN:-}" = "1" ] && DRY="--dry_run"
python tools/relabel_in_window.py --tokenizer ckpts/olmo-retrofit-cortex \
    --dataset_path "${BABILONG_PATH:-data/babilong-1k}" $DRY \
    eval_results/pm eval_results/longcontext_5b-final eval_results/longcontext_b2-power
RC=$?
echo "=== relabel finished rc=$RC ($(date +%H:%M:%S)) ==="
exit $RC
