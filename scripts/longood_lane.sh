#!/bin/bash
# One worker pinned to one CPU core for the out-of-range long-training check (exploratory, outside the proposal).
#   usage: scripts/longood_lane.sh CORE EVAL_SEED [EVAL_SEED ...]
# Takes (test seed, stopping time, agent) jobs from a shared queue until none are left.  The agents are the ones
# scripts/longrun_lane.sh built under runs_long/T<steps>/; nothing is trained here.  A job that was interrupted
# is picked up again where it stopped (run_jobs.py skips finished rows) once its lock directory is removed.
cd "$(dirname "$0")/.." || exit 1
CORE=$1; shift
R=runs_long; L=$R/locks_ood
mkdir -p $L logs results
for E in "$@"; do for T in 300000 600000 1000000; do for S in 0 1 2; do
  J=$L/e${E}_s${S}_T$T
  [ -f $J.done ] && continue
  mkdir $J 2>/dev/null || continue                        # another worker has this job
  if taskset -c $CORE python3 scripts/run_jobs.py --exp longood$((T/1000)) --env halfcheetah --seeds $S --eval-seed $E \
       --max-conditions 17 --runs-root $R/T$T --out results/halfcheetah_longood$((T/1000)).e$E.seed$S.jsonl \
       >> logs/longood_e${E}_s${S}_T$T.log 2>&1
  then touch $J.done; else touch $J.failed; fi
done; done; done
echo "lane on core $CORE finished $(date +%H:%M:%S)"
