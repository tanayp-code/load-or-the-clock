#!/bin/bash
# Overnight trust-check runs (2026-11-09 evening), sequential so they do not compete for the 12 cores:
# 1) COG-BCI with rests labelled by the adjacent n-back level (the definition), 100 permutations, LR then RF
# 2) synthetic validation with RF on a subset of the LR grid (same simulated studies), 30 permutations
# 3) CL-Drive with 100 permutations (first run: 30, so p could not go below 1/31 = .032); observed values unchanged
V="${PYTHON:-python3}"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 MKL_NUM_THREADS=2
R="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$R/exp/trust" || exit 1; O=../results/trust
$V run_real.py --only cogbci --perm 100 --jobs 4 --clfs lr --out $O/real_cog_v2_lr.csv > $O/real_cog_v2_lr.log 2>&1
echo "$(date +%H:%M) cog lr done ($?)"
$V run_real.py --only cogbci --perm 100 --jobs 3 --clfs rf --out $O/real_cog_v2_rf.csv > $O/real_cog_v2_rf.log 2>&1
echo "$(date +%H:%M) cog rf done ($?)"
TRUST_NPERM=30 $V synth.py --reps 12 --null_reps 30 --keep_a 0.5,1 --only_c1 --max_per_cell 4 --max_null_per_cell 6 \
  --clf rf --jobs 3 --out $O/synth_rf.csv > $O/synth_rf.log 2>&1
echo "$(date +%H:%M) synth rf done ($?)"
$V run_real.py --only cldrive --perm 100 --jobs 3 --clfs lr,rf --out $O/real_cl_p100.csv > $O/real_cl_p100.log 2>&1
echo "$(date +%H:%M) cl p100 done ($?)"
