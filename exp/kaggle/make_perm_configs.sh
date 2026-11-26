#!/bin/bash
# usage: make_perm_configs.sh <norm rest|train> <tag prefix> <n_perm> "<extra rac.py flags>" > configs.txt
# Permutation null for the drift-only test of one transformer configuration (seed 0 per permutation, as in
# exp/local/q_drift_perm.txt), to pair with the observed seed-0 drift-only run of the same configuration and hardware.
norm=$1; pre=$2; n=$3; flags=$4
echo "# drift-only permutation null for $pre ($norm, $flags), $n permutations"
for i in $(seq 1 $n); do echo "--norm $norm --model base --ft '' --drift_only --perm_rest $i --seeds 0 $flags --tag ${pre}_p$i"; done
