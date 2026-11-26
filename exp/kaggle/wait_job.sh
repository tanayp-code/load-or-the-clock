#!/bin/bash
# usage: wait_job.sh <slug>  -- polls a Kaggle kernel until it finishes, then downloads its output
K="${KAGGLE_BIN:-kaggle}"
slug=$1; dest="$(cd "$(dirname "$0")/../.." && pwd)/exp/results/raw/$slug"
while true; do
  s=$($K kernels status embracetheson/$slug 2>&1 | tail -1)
  case "$s" in *COMPLETE*|*ERROR*|*CANCEL*) break;; esac
  sleep 60
done
echo "$s"; mkdir -p $dest
$K kernels output embracetheson/$slug -p $dest 2>&1 | tr '\r' '\n' | grep -v '%|' | tail -2
ls $dest $dest/res 2>/dev/null | head -40
