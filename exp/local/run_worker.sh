#!/bin/bash
# usage: run_worker.sh <configs.txt> -- runs rac.py configs sequentially on the LOCAL GPU (allowed by the user from 2026-11-09)
V="${PYTHON:-python3}"
R="$(cd "$(dirname "$0")/../.." && pwd)"; out=$R/exp/results/raw/local; mkdir -p $out/res $out/logs
grep -v '^#' "$1" | grep . | while read -r cfg; do
  tag=$(echo "$cfg" | sed -E 's/.*--tag ([^ ]+).*/\1/')
  echo "$(date +%H:%M) start $tag"
  eval OMP_NUM_THREADS=2 $V -I $R/exp/rac/rac.py --data $R/data_built/cldrive_common.npz $cfg --out $out/res > $out/logs/$tag.txt 2>&1
  echo "$(date +%H:%M) done $tag exit $? | $(grep -c 'subj' $out/logs/$tag.txt) folds | $(grep -E 'Error' $out/logs/$tag.txt | tail -1)"
done
