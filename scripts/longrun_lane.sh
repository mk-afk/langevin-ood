#!/bin/bash
# One worker pinned to one CPU core for the long-training check (exploratory, outside the proposal).
#   usage: scripts/longrun_lane.sh CORE SEED [SEED ...]
# 1. trains SAC for 1M steps for each SEED given (same settings as the report's agents, only longer);
# 2. then takes "stop at T" jobs from a shared queue until none are left: for each (seed, T) it builds the
#    agent as if training had stopped at T, fits the dynamics ensemble on the buffer up to T, selects the
#    checkpoint by in-range validation exactly as before, and runs the in-range evaluation.
cd "$(dirname "$0")/.." || exit 1
CORE=$1; shift
R=runs_long
mkdir -p $R/train/halfcheetah $R/locks logs results
for S in "$@"; do
  D=$R/train/halfcheetah/seed$S
  if [ ! -f $D/.trained ]; then
    taskset -c $CORE python3 scripts/train_sac.py --env halfcheetah --seed $S --steps 1000000 --utd 1 --batch 128 \
      --width 256 --dr 0.9 1.1 --eval-every 25000 --out $D > logs/long_train_s$S.log 2>&1 && touch $D/.trained
  fi
done
while true; do
  ran=0; pending=0
  for S in 0 1 2; do for T in 300000 600000 1000000; do
    J=$R/locks/s${S}_T$T
    { [ -f $J.done ] || [ -f $J.failed ]; } && continue
    pending=1
    [ -f $R/train/halfcheetah/seed$S/.trained ] || continue
    mkdir $J 2>/dev/null || continue                      # another worker has this job
    DST=$R/T$T/halfcheetah/seed$S
    if ( taskset -c $CORE python3 scripts/longrun_prepare.py --train $R/train/halfcheetah/seed$S --dst $DST --steps $T &&
         taskset -c $CORE python3 scripts/train_models.py --run $DST &&
         taskset -c $CORE python3 scripts/select_checkpoint.py --run $DST --env halfcheetah &&
         taskset -c $CORE python3 scripts/run_jobs.py --exp longrun$((T/1000)) --env halfcheetah --seeds $S --eval-seed 2026 \
           --runs-root $R/T$T --out results/halfcheetah_longrun$((T/1000)).seed$S.jsonl ) > logs/long_post_s${S}_T$T.log 2>&1
    then touch $J.done; else touch $J.failed; fi
    ran=1
  done; done
  [ $pending = 0 ] && break
  [ $ran = 0 ] && sleep 20
done
echo "lane on core $CORE finished"
