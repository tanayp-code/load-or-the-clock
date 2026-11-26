#!/bin/bash
# Robustness tests of virtual counterbalancing and seed variation of the check (2026-11-16 night).
# Results: exp/results/feat/counterbalance_*_{tag}.csv, counterbalance_synth2.csv, exp/results/trust/seed_check.csv.
R="$(cd "$(dirname "$0")/../.." && pwd)"; cd "$R" || exit 1
PY="${PYTHON:-python3}"
CB="$PY -I exp/feat/counterbalance.py"
L=exp/results/feat/queue_2026-11-16.log
export COG_NPZ=data_built/cogbci29_rest_windows.npz
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1   # one BLAS thread per worker (6 workers x 4 forest threads)
step() { echo "=== $(date +%H:%M) $*" >> $L; "$@" >> $L 2>&1 || echo "FAILED: $*" >> $L; }
echo "start $(date)" > $L
# 1. CL-Drive, 10 seeds (seed 0 reruns the reported run and must match counterbalance_cldrive_true.csv)
for s in 0 1 2 3 4 5 6 7 8 9; do step $CB --data cldrive --seed $s --tag _s$s; done
# 2. Placebo: copies get another driver's drift at the SAME time (clock link kept)
for s in 0 1 2 3 4; do step $CB --data cldrive --arms placebo --seed $s --tag _placebo_s$s; done
# 3. Simulation with known answer: plain / counterbalanced / placebo in the check's stress-test scenarios
step $PY -I exp/feat/counterbalance_synth.py --groups base:1,base:0.5,rot:1,sat:1,accel:1,walk:1,carry:1,heavy:1,small:1 \
     --las 0.5,1 --bs 0.5,1 --nodrift_groups base:1 --reps 4 --arms plain,cb,placebo --seed0 90000000 --out counterbalance_synth2.csv
# 4. The check's observed numbers over 10 seeds
step $PY -I exp/trust/seed_check.py --seeds 0,1,2,3,4,5,6,7,8,9 --jobs 5
# 5. COG-BCI (29 participants): planted time labels and true labels, more seeds, placebo
for s in 1 2; do step $CB --data cogbci --labels planted --seed $s --tag _s$s; done
for s in 0 1 2; do step $CB --data cogbci --labels planted --arms placebo --seed $s --tag _placebo_s$s; done
for s in 1 2; do step $CB --data cogbci --labels true --seed $s --tag _s$s; done
# 6. A third model (gradient boosting) on CL-Drive
for s in 0 1 2 3 4; do step $CB --data cldrive --clfs hgb --seed $s --tag _hgb_s$s; done
# 7. Settings: 1 or 10 copies, unsmoothed rest means, originals kept
for s in 0 1 2; do
  step $CB --data cldrive --arms cb --copies 1 --seed $s --tag _c1_s$s
  step $CB --data cldrive --arms cb --copies 10 --seed $s --tag _c10_s$s
  step $CB --data cldrive --arms cb --smooth raw --seed $s --tag _raw_s$s
  step $CB --data cldrive --arms cb --keep_orig --seed $s --tag _keep_s$s
done
# 8. COG-BCI: training copies may take the session's start/end drift too (where the rests are)
for s in 0 1 2; do step $CB --data cogbci --labels planted --arms cb --cog_full --seed $s --tag _full_s$s; done
step $CB --data cogbci --labels true --arms cb --cog_full --seed 0 --tag _full_s0
echo "ALL DONE $(date +%H:%M)" >> $L
