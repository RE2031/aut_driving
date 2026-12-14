#!/bin/bash
# One test run of the whole stack, fully automatic. Development only (loc_eval reads GT).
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
TOOLS=$(cd "$(dirname "$0")" && pwd)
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
# -w 2 waits until both the bridge and the PF are listening, or the message is lost.
# The pose is read from the installed SIM/sim.yaml (final_setting: sx/sy/stheta), so it
# always matches where the simulator puts the car.
START_POSE=$(python3 - <<'PY'
import math, os, yaml
from ament_index_python.packages import get_package_share_directory
f = os.path.join(get_package_share_directory('stack_master'), 'config', 'SIM', 'sim.yaml')
p = yaml.safe_load(open(f))['bridge']['ros__parameters']
print(p['sx'], p['sy'], math.sin(p['stheta'] / 2), math.cos(p['stheta'] / 2))
PY
)
read SX SY QZ QW <<< "$START_POSE"
[ "$INIT" = "1" ] && ros2 topic pub --once -w 2 /initialpose geometry_msgs/msg/PoseWithCovarianceStamped \
  "{header: {frame_id: map}, pose: {pose: {position: {x: $SX, y: $SY}, orientation: {z: $QZ, w: $QW}}}}" > /dev/null 2>&1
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
    num_obstacles:=$NOBS plot:=false log_dir:="$OUT" > rm.log 2>&1 &
  PIDS+=($!)
}
start_tspc() {
  ros2 launch tspc_controller tspc.launch.py params:=$TSPC_PARAMS map_name:=$MAP > tspc.log 2>&1 &
  PIDS+=($!)
}
if [ "$ORDER" = "obstacles_first" ]; then
  start_rm
  # the spawner generates its candidate pool before placing anything (3 s on the lab PC, ~10 s
  # here); a fixed sleep let the car start first and the obstacles appear a few metres ahead
  for i in $(seq 1 60); do grep -q "lap 0 \[" rm.log 2>/dev/null && break; sleep 0.5; done
  [ "$SUDDEN" = "1" ] || grep -q "lap 0 \[" rm.log || echo "[warn] obstacles not placed after 30 s" >&2
  sleep 1; start_tspc
else start_tspc; sleep 2; start_rm; fi

( for i in $(seq 1 $((DUR / 5))); do
    top -b -n1 -w 200 | head -20 | tail -13 >> cpu.log; echo ---- >> cpu.log; sleep 5
  done ) &
sleep "$DUR"

for ((i=${#PIDS[@]}-1; i>=0; i--)); do kill -INT "${PIDS[i]}" 2>/dev/null; done
sleep 6
pkill -INT -f "ros-args" 2>/dev/null; sleep 2
pkill -9 -f "ros-args" 2>/dev/null; pkill -9 -f rviz2 2>/dev/null; pkill -9 -f rtf_mon.py 2>/dev/null
pkill -9 -f sudden_obstacle.py 2>/dev/null
echo "done: $OUT"
