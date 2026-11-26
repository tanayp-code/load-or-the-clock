#!/bin/bash
# Replaces the remaining stages of overnight.sh (2026-11-09 20:45; that order would have finished after 08:00):
# 0) wait for the COG-BCI RF run (PID given as $1) to finish
# 1) RF drift-share validation without permutations (share needs only M, M0 and T), same simulated studies as synth_lr
# 2) CL-Drive, 100 permutations, the six main pipelines (modality subsets keep their 30-permutation results)
# 3) RF false alarms / detection with 40 permutations on a small subset
V="${PYTHON:-python3}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
R="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$R/exp/trust" || exit 1; O=../results/trust
while kill -0 "$1" 2>/dev/null; do sleep 30; done
echo "$(date +%H:%M) cog rf finished"
TRUST_NPERM=0 $V synth.py --reps 12 --null_reps 30 --max_per_cell 6 --max_null_per_cell 1 --clf rf --jobs 3 \
  --out $O/synth_rf_share.csv > $O/synth_rf_share.log 2>&1
echo "$(date +%H:%M) rf share validation done ($?)"
$V run_real.py --only cldrive --main_only --perm 100 --jobs 3 --clfs lr,rf --out $O/real_cl_p100.csv > $O/real_cl_p100.log 2>&1
echo "$(date +%H:%M) cl p100 done ($?)"
TRUST_NPERM=40 $V synth.py --reps 12 --null_reps 30 --keep_a 1 --only_c1 --max_per_cell 4 --max_null_per_cell 6 --clf rf \
  --jobs 3 --out $O/synth_rf.csv > $O/synth_rf.log 2>&1
echo "$(date +%H:%M) rf permutation validation done ($?)"
