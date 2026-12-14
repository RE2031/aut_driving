#!/bin/bash
# final_demo.mp4용: run_trial.sh(loc_eval/tools) 복사본. 다른 점은 race manager 리포트 창을 켜고
# (plot:=true, 손 실행과 같은 log_dir race_result), RViz와 리포트 창을 rec.py로 녹화하는 것뿐이다.
# loc_eval(GT)은 무효 회차를 거르는 측정용이고 주행에는 쓰지 않는다.
#
# usage: run_trial.sh OUT_DIR POSE_SOURCE DURATION_S NUM_OBSTACLES SEED
#   e.g. run_trial.sh /tmp/trials/try1 pf 90 3 2026
#
# options (environment variables):
#   ORDER=tspc_first       start TSPC, then race_manager 2 s later (how we run it by hand)
#   ORDER=obstacles_first  start race_manager first, so obstacles exist before the car moves
#   RVIZ=1|0               keep RViz (default 1; it costs ~2 cores, like the evaluation PC will)
#   BAG=0|1                record /scan, GT, /drive, obstacles, TSPC markers to OUT_DIR/bag
#   TSPC_PARAMS=file.yaml  TSPC parameter file (default tspc_params_fast.yaml)
#   MAP=berlin
#   NOISE=off|low|medium|high  noisy odom/IMU for the EKF (loc_eval noise_injector). The stack's
#                          launch files are untouched: its EKF is stopped and a test-only EKF
#                          with the same ekf_sim.yaml reads /noisy/odom and /noisy/imu instead.
#   SPEED=model|odom_gt    speed source of the stack (base_system speed_source, default model = no GT)
#   INIT=1|0               0 = do not publish /initialpose (the PF must find itself: auto_init)
#   EVAL=1|0               0 = no loc_eval / rtf monitor (only race stack + race manager, like a manual run)
#   SUDDEN=0|1             1 = no race manager: sudden_obstacle.py drops one obstacle 5-7 m ahead every
#                          time the car crosses the line (the re-draw worst case), on every lap.
#                          Results in OUT_DIR/sudden.json. SUDDEN_ARGS passes extra options to it.
OUT=$1; SRC=$2; DUR=$3; NOBS=$4; SEED=$5
ORDER=${ORDER:-tspc_first}; RVIZ=${RVIZ:-1}; BAG=${BAG:-0}; EVAL=${EVAL:-1}; NOISE=${NOISE:-}; INIT=${INIT:-1}
SUDDEN=${SUDDEN:-0}; SUDDEN_ARGS=${SUDDEN_ARGS:-}
SPEED=${SPEED:-model}; TSPC_PARAMS=${TSPC_PARAMS:-tspc_params_fast.yaml}; MAP=${MAP:-berlin}
TOOLS=$HOME/forza_ws/race_stack/utilities/nodes/loc_eval/tools
HERE=$(cd "$(dirname "$0")" && pwd)
CAPTION=${CAPTION:-"obstacles $4  seed $5"}
REPO=$HOME/forza_ws
mkdir -p "$OUT"; cd "$OUT"
source /opt/ros/humble/setup.bash
source "$REPO/race_stack/install/setup.bash"
set -u   # after the ROS setup scripts, which use unset variables

# leftovers from an aborted run would double every node
pkill -9 -f "ros-args" 2>/dev/null; pkill -9 -f rviz2 2>/dev/null; pkill -9 -f rtf_mon.py 2>/dev/null
pkill -9 -f sudden_obstacle.py 2>/dev/null
sleep 1

# which code was this? (the comparison is meaningless without it)
cat > meta.json <<META
{"pose_source": "$SRC", "duration_s": $DUR, "num_obstacles": $NOBS, "seed": $SEED,
 "order": "$ORDER", "rviz": $RVIZ, "eval": $EVAL, "noise": "$NOISE", "speed": "$SPEED", "init": $INIT, "sudden": $SUDDEN, "tspc_params": "$TSPC_PARAMS", "map": "$MAP",
 "commit": "$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)",
 "dirty": "$(git -C "$REPO" status --porcelain 2>/dev/null | grep -v '^??' | wc -l)",
 "started": "$(date -Iseconds)"}
META

PIDS=()
ros2 launch stack_master base_system_launch.xml map_name:=$MAP pose_source:=$SRC speed_source:=$SPEED > base.log 2>&1 &
PIDS+=($!)
sleep 15
[ "$RVIZ" = "0" ] && pkill -9 rviz2
if [ -n "$NOISE" ] && [ "$NOISE" != "off" ]; then
  ros2 launch loc_eval noise_injector_launch.xml level:=$NOISE seed:=$SEED > noise.log 2>&1 &
  PIDS+=($!)
  for p in $(pgrep -f "__node:=(ekf_filter_node|speed_estimator)"); do kill -INT "$p"; done
  sleep 1
  if [ "$SPEED" = "model" ]; then
    ros2 run state_estimation speed_estimator --ros-args -r __node:=speed_estimator \
      --params-file "$(ros2 pkg prefix state_estimation)/share/state_estimation/config/speed_estimator.yaml" \
      -p imu_topic:=/noisy/imu > ekf_noisy.log 2>&1 &
  else
  ros2 run robot_localization ekf_node --ros-args -r __node:=ekf_filter_node \
    --params-file "$(ros2 pkg prefix state_estimation)/share/state_estimation/config/ekf_sim.yaml" \
    -p odom0:=/noisy/odom -p imu0:=/noisy/imu -r /odometry/filtered:=/early_fusion/odom > ekf_noisy.log 2>&1 &
  fi
  PIDS+=($!)
  sleep 2
fi
# seed the particle filter at the simulator start pose (= RViz "2D Pose Estimate");
# -w 2 waits until both the bridge and the PF are listening, or the message is lost
[ "$INIT" = "1" ] && ros2 topic pub --once -w 2 /initialpose geometry_msgs/msg/PoseWithCovarianceStamped \
  "{header: {frame_id: map}, pose: {pose: {position: {x: 0.5, y: 1.25}, orientation: {z: -0.3428978, w: 0.9393727}}}}" > /dev/null 2>&1
sleep 3
if [ "$EVAL" = "1" ]; then
  ros2 launch loc_eval loc_eval_launch.xml log_dir:="$OUT" tag:="$(basename "$OUT")" map_name:=$MAP > eval.log 2>&1 &
  PIDS+=($!)
  python3 "$TOOLS/rtf_mon.py" "$OUT/rtf.json" > /dev/null 2>&1 &
  PIDS+=($!)
fi
if [ "$BAG" = "1" ]; then
  ros2 bag record -o "$OUT/bag" /scan /car_state/odom_GT /car_state/odom /drive \
    /sim/obstacles /tspc_obstacles_marker /sim/lap_count /tspc/debug_steer \
    /early_fusion/odom /noisy/odom /noisy/imu /vesc/sensors/imu/raw /pf/viz/inferred_pose > /dev/null 2>&1 &
  PIDS+=($!)
fi
sleep 2

start_rm() {
  if [ "$SUDDEN" = "1" ]; then
    python3 "$TOOLS/sudden_obstacle.py" --map $MAP --seed $SEED --out "$OUT/sudden.json" $SUDDEN_ARGS > rm.log 2>&1 &
    PIDS+=($!)
    return
  fi
  ros2 launch race_manager race_manager_launch.xml map_name:=$MAP seed:=$SEED \
    num_obstacles:=$NOBS plot:=true log_dir:=race_result > rm.log 2>&1 &
  PIDS+=($!)
}
start_tspc() {
  ros2 launch tspc_controller tspc.launch.py params:=$TSPC_PARAMS map_name:=$MAP > tspc.log 2>&1 &
  PIDS+=($!)
}
python3 "$HERE/rec.py" "$OUT/demo.mp4" $((DUR + 5)) "$CAPTION" > rec.log 2>&1 &
REC=$!
if [ "$ORDER" = "obstacles_first" ]; then
  start_rm
  # 2026-12-14: wait for the first placement (candidate generation takes ~10 s here); see run_trial.sh be51021
  for i in $(seq 1 60); do grep -q "lap 0 \[" rm.log 2>/dev/null && break; sleep 0.5; done
  sleep 1; start_tspc
else start_tspc; sleep 2; start_rm; fi

( for i in $(seq 1 $((DUR / 5))); do
    top -b -n1 -w 200 | head -20 | tail -13 >> cpu.log; echo ---- >> cpu.log; sleep 5
  done ) &
sleep "$DUR"
kill -INT $REC 2>/dev/null; wait $REC 2>/dev/null

for ((i=${#PIDS[@]}-1; i>=0; i--)); do kill -INT "${PIDS[i]}" 2>/dev/null; done
sleep 6
pkill -INT -f "ros-args" 2>/dev/null; sleep 2
pkill -9 -f "ros-args" 2>/dev/null; pkill -9 -f rviz2 2>/dev/null; pkill -9 -f rtf_mon.py 2>/dev/null
pkill -9 -f sudden_obstacle.py 2>/dev/null
echo "done: $OUT"
