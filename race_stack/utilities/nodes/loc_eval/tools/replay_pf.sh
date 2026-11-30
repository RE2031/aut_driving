#!/bin/bash
# Localisation-only replay test. Development only (scores against GT).
#
# Plays the raw sensor topics of a recorded drive (/scan, /car_state/odom_GT,
# /vesc/sensors/imu/raw) into map_server + EKF + particle filter + loc_eval, in simulated
# time. No simulator, controller or RViz: every run sees exactly the same drive, so the
# only differences are the noise and the PF settings under test - and the car cannot
# crash because of a localisation error.
#
# usage: replay_pf.sh BAG OUT_DIR [NOISE] [PF_PARAM:=VALUE ...]
#   NOISE   off | low | medium | high  (loc_eval noise_injector between bag and EKF)
#   e.g. replay_pf.sh ~/shared_dir/dev_notes/data/bags/ref_berlin_obs0_gt_8laps /tmp/replay/twist_low low motion_source:=twist
#
# options (environment): NO_INIT=1  do not publish /initialpose (test the PF's auto_init)
#                        START=<s>  start playback this many seconds into the bag
#                        DUR=<s>    play only this long (default: to the end)
#
# The PF is seeded at the first GT pose of the bag (what RViz "2D Pose Estimate" does
# at the start grid). Results: OUT_DIR/loc_eval_*.json (use the 'pf' stream, aligned
# errors - receive-time errors are meaningless in replay), OUT_DIR/pf.log (timing).
BAG=$1; OUT=$2; NOISE=${3:-off}; shift 3 2>/dev/null || shift $#
PF_OVR=("$@")
REPO=$HOME/forza_ws
MAP=${MAP:-berlin}
mkdir -p "$OUT"; cd "$OUT"
source /opt/ros/humble/setup.bash
source "$REPO/race_stack/install/setup.bash"
set -u
pkill -9 -f "ros-args" 2>/dev/null; pkill -9 -f "ros2 bag play" 2>/dev/null; sleep 1

MAP_YAML=$REPO/race_stack/stack_master/maps/$MAP/$MAP.yaml
PF_CFG=$(ros2 pkg prefix particle_filter)/share/particle_filter/config/localize.yaml
EKF_CFG=$(ros2 pkg prefix state_estimation)/share/state_estimation/config/ekf_sim.yaml
SIM=(-p use_sim_time:=true)
OVR=(); for o in "${PF_OVR[@]}"; do OVR+=(-p "$o"); done

cat > meta.json <<META
{"bag": "$BAG", "noise": "$NOISE", "pf_overrides": "${PF_OVR[*]}", "no_init": "${NO_INIT:-0}", "start": "${START:-0}",
 "commit": "$(git -C "$REPO" rev-parse --short HEAD 2>/dev/null)",
 "dirty": "$(git -C "$REPO" status --porcelain 2>/dev/null | grep -v '^??' | wc -l)",
 "started": "$(date -Iseconds)"}
META

PIDS=()
ros2 run nav2_map_server map_server --ros-args -r __node:=map_server \
  -p yaml_filename:="$MAP_YAML" -p topic:=map -p frame_id:=map "${SIM[@]}" > map.log 2>&1 &
PIDS+=($!)
ros2 run nav2_lifecycle_manager lifecycle_manager --ros-args -r __node:=lifecycle_manager_localization \
  -p autostart:=true -p "node_names:=[map_server]" "${SIM[@]}" > lifecycle.log 2>&1 &
PIDS+=($!)

ODOM=/car_state/odom_GT; IMU=/vesc/sensors/imu/raw
if [ "$NOISE" != "off" ]; then
  ros2 run loc_eval noise_injector_node --ros-args -p level:=$NOISE -p seed:=0 > noise.log 2>&1 &
  PIDS+=($!)
  ODOM=/noisy/odom; IMU=/noisy/imu
fi
ros2 run robot_localization ekf_node --ros-args -r __node:=ekf_filter_node --params-file "$EKF_CFG" \
  -p odom0:=$ODOM -p imu0:=$IMU "${SIM[@]}" -r /odometry/filtered:=/early_fusion/odom > ekf.log 2>&1 &
PIDS+=($!)
ros2 run particle_filter particle_filter --ros-args -r __node:=particle_filter --params-file "$PF_CFG" \
  "${OVR[@]}" "${SIM[@]}" > pf.log 2>&1 &
PIDS+=($!)
ros2 run loc_eval loc_eval_node --ros-args -p log_dir:="$OUT" -p tag:="$(basename "$OUT")" \
  -p waypoints_file:="$REPO/race_stack/stack_master/maps/$MAP/global_waypoints.json" "${SIM[@]}" > eval.log 2>&1 &
PIDS+=($!)

# wait until the PF has built its range table and is listening
for i in $(seq 1 60); do grep -q "Finished initializing" pf.log 2>/dev/null && break; sleep 1; done

# seed the PF at the bag's first GT pose
INIT=$(python3 - "$BAG" <<'PY'
import sys, rosbag2_py
from rclpy.serialization import deserialize_message
from nav_msgs.msg import Odometry
rd = rosbag2_py.SequentialReader()
rd.open(rosbag2_py.StorageOptions(uri=sys.argv[1], storage_id='sqlite3'), rosbag2_py.ConverterOptions('', ''))
while rd.has_next():
    t, d, _ = rd.read_next()
    if t == '/car_state/odom_GT':
        p = deserialize_message(d, Odometry).pose.pose
        q = p.orientation
        print(f"{{header: {{frame_id: map}}, pose: {{pose: {{position: {{x: {p.position.x}, y: {p.position.y}}}, "
              f"orientation: {{z: {q.z}, w: {q.w}}}}}}}}}")
        break
PY
)
if [ "${NO_INIT:-0}" != "1" ]; then
  ros2 topic pub --once -w 1 /initialpose geometry_msgs/msg/PoseWithCovarianceStamped "$INIT" > /dev/null 2>&1
fi
sleep 1

TMO=(); [ -n "${DUR:-}" ] && TMO=(timeout --signal=INT "$DUR")   # humble's bag play has no duration option
"${TMO[@]}" ros2 bag play "$BAG" --clock 100 --start-offset "${START:-0}" \
  --topics /scan /car_state/odom_GT /vesc/sensors/imu/raw > play.log 2>&1
sleep 2
pkill -INT -f "ros-args" 2>/dev/null     # the nodes themselves (ros2 run wrappers do not forward)
for i in $(seq 1 10); do pgrep -f "loc_eval_node" > /dev/null || break; sleep 1; done
pkill -9 -f "ros-args" 2>/dev/null
echo "done: $OUT"
