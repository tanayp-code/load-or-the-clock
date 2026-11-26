#!/bin/bash
# usage: push_when_free.sh <slug> [timeout_s] -- retries the push until a Kaggle GPU slot is free, then waits for the result
K="${KAGGLE_BIN:-kaggle}"
slug=$1; t=${2:-39600}
while true; do
  out=$($K kernels push -p "$(dirname "$0")/job_$slug" --accelerator NvidiaTeslaT4 -t $t 2>&1 | tr '\r' '\n' | tail -1)
  case "$out" in *successfully*) echo "$(date +%H:%M) pushed $slug"; break;; esac
  sleep 120
done
sleep 30
exec "$(dirname "$0")/wait_job.sh" "$slug"
