#!/bin/bash
# usage: chain_cb.sh <pid to wait for> <queue file> -- start a local GPU worker after a running job ends (2026-11-16)
while kill -0 "$1" 2>/dev/null; do sleep 30; done
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec bash "$(dirname "$0")/run_worker.sh" "$2"
