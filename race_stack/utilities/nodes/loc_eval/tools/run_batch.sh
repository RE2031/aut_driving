#!/bin/bash
# Fixed test set: every seed x every obstacle count, same settings, then one report.
#
# usage: run_batch.sh NAME POSE_SOURCE [DURATION_S]
#   SEEDS="2026 7 42" OBS="0 1 3 5" run_batch.sh baseline pf 90
# results: $OUTROOT/NAME/s<seed>_o<n>/ and $OUTROOT/NAME/report.md
# other options (ORDER, RVIZ, BAG, TSPC_PARAMS) are passed through to run_trial.sh
set -u
NAME=$1; SRC=$2; DUR=${3:-90}
SEEDS=${SEEDS:-"2026 7 42"}; OBS=${OBS:-"0 1 3 5"}; OUTROOT=${OUTROOT:-/tmp/trials}
TOOLS=$(cd "$(dirname "$0")" && pwd)
for seed in $SEEDS; do
  for n in $OBS; do
    echo "[$(date +%T)] $NAME seed $seed obstacles $n"
    bash "$TOOLS/run_trial.sh" "$OUTROOT/$NAME/s${seed}_o${n}" "$SRC" "$DUR" "$n" "$seed" > /dev/null 2>&1
  done
done
python3 "$TOOLS/report.py" "$OUTROOT/$NAME" | tee "$OUTROOT/$NAME/report.md"
