#!/bin/bash
# Three more HalfCheetah agents (seeds 3-5) for the final report, through exactly the pipeline of seeds 0-2:
# SAC training, checkpoint selection on in-range validation, dynamics ensemble, then every experiment behind the
# report's main tables and figures (all with eval seed 2026).  Run one lane per core; jobs come from a shared queue.
#   usage: scripts/more_agents_lane.sh CORE
cd "$(dirname "$0")/.." || exit 1
CORE=$1; SEEDS="3 4 5"; L=runs/locks_more; mkdir -p $L logs
JOBS=()
for S in $SEEDS; do JOBS+=("train_s$S||python3 scripts/train_sac.py --env halfcheetah --seed $S --steps 300000 --num-envs 8 --utd 1 --width 256 --batch 128 --dr 0.9 1.1 --eval-every 25000"); done
for S in $SEEDS; do JOBS+=("prep_s$S|train_s$S|python3 scripts/select_checkpoint.py --run runs/halfcheetah/seed$S --env halfcheetah --last 4 && python3 scripts/train_models.py --run runs/halfcheetah/seed$S"); done
for S in $SEEDS; do
  for E in "main 10 17" "adapt 10 17" "shifts 6 0" "floor 10 17" "critic 10 17" "monitor 5 32" "floor_shifts 6 0"; do
    set -- $E; MC=""; [ "$3" != 0 ] && MC="--max-conditions $3"
    JOBS+=("${1}_s$S|prep_s$S|python3 scripts/run_jobs.py --exp $1 --env halfcheetah --seeds $S --episodes $2 --eval-seed 2026 $MC --out results/halfcheetah_$1.s$S.jsonl")
  done
done
while true; do
  pending=0; ran=0
  for J in "${JOBS[@]}"; do
    IFS='|' read -r NAME DEP CMD <<< "$J"
    { [ -f $L/$NAME.done ] || [ -f $L/$NAME.failed ]; } && continue
    pending=1
    if [ -n "$DEP" ]; then
      [ -f $L/$DEP.failed ] && { touch $L/$NAME.failed; continue; }
      [ -f $L/$DEP.done ] || continue
    fi
    mkdir $L/$NAME.lock 2>/dev/null || continue
    if taskset -c $CORE bash -c "PYTHONPATH=. $CMD" > logs/more_$NAME.log 2>&1; then touch $L/$NAME.done; else touch $L/$NAME.failed; fi
    ran=1; break          # rescan from the top, so jobs run in priority order
  done
  [ $pending = 0 ] && break
  [ $ran = 0 ] && sleep 15
done
echo "lane $CORE finished"
