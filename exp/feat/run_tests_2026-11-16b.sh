#!/bin/bash
# Follow-up (2026-11-16 night): per-block rest anchoring ("subtract the rest before each block") in the same harness,
# seeds and folds as the fix, for a like-for-like comparison (only M is meaningful for this normalisation).
R="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$R" || exit 1
PY="${PYTHON:-python3}"
L=exp/results/feat/queue_2026-11-16b.log
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
until grep -q "ALL DONE" exp/results/feat/queue_2026-11-16.log; do sleep 20; done
echo "start $(date)" > $L
for s in 0 1 2 3 4 5 6 7 8 9; do
  echo "=== $(date +%H:%M) scen s$s" >> $L
  $PY -I exp/feat/counterbalance.py --data cldrive --arms plain --norm scenario --seed $s --tag _scen_s$s >> $L 2>&1 || echo "FAILED s$s" >> $L
done
echo "ALL DONE $(date +%H:%M)" >> $L
