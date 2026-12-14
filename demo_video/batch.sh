#!/bin/bash
# final_demo 본 주행: seed 1, 장애물 1/3/5개, 조건마다 유효 회차 2개(최대 5번 시도).
# 설정은 confirm5.sh와 같다: auto_init(INIT=0), 노이즈 medium, RViz 켬, obstacles_first. 195 s.
S=/home/misys/shared_dir/dev_notes/scripts/final_demo; R=${R:-/home/misys/shared_dir/dev_notes/data/final_demo}
SEED=1
for n in 1 3 5; do
  ok=0
  for try in 1 2 3 4 5; do
    [ $ok -ge 2 ] && break
    t=$R/o${n}/try$try; mkdir -p $t
    CAPTION="obstacles $n   seed $SEED" INIT=0 NOISE=medium RVIZ=1 ORDER=obstacles_first \
      bash $S/run_demo.sh $t pf 195 $n $SEED > /dev/null 2>&1
    v=$(python3 $S/valid.py $t)
    s=$(python3 -c "import json,glob;r=json.load(open(sorted(glob.glob('$t/race_result/race_result_*.json'))[0]));print('laps',r['laps_completed'],'best',r['best_lap'],'sessions',[(x['lap_count'],x['best_lap'],x['ended_by']) for x in r['sessions']],'coll',r['collisions']['total'])" 2>&1)
    echo "$(date +%T) o$n try$try $v | $s" | tee -a $R/batch.log
    case $v in OK*) ok=$((ok+1));; esac
    sleep 5
  done
done
echo DONE | tee -a $R/batch.log
