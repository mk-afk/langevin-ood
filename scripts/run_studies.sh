#!/usr/bin/env bash
# Run the follow-up experiments for one shard:  scripts/run_studies.sh <env> <shard> <n_shards> <cpu>
set -u
ENV=$1; SHARD=$2; N=$3; CPU=$4
run() { taskset -c "$CPU" python3 scripts/run_jobs.py --env "$ENV" --seeds 0 1 2 --eval-seed 2026 --shard "$SHARD/$N" "$@"; }
run --exp monitor --episodes 5  --max-conditions 32
run --exp adapt   --episodes 10 --max-conditions 17
run --exp hparams --episodes 6  --max-conditions 3
run --exp noise   --episodes 10 --max-conditions 9
run --exp shifts  --episodes 6  --max-conditions 12
