#!/bin/bash
# Robustness grid of the trust check (2026-11-16): 480 fresh simulated studies, 40 permutations, 7 CPU workers.
R="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$R" || exit 1
V="${PYTHON:-python3}"
TRUST_NPERM=40 OMP_NUM_THREADS=1 nohup $V -I exp/trust/synth2.py --jobs 7 --out exp/results/trust/synth2.csv \
  > exp/results/trust/synth2.log 2>&1 &
echo "synth2 started, pid $!"
