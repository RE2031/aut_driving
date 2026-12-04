# Trajectory-Sampling Predictive Controller

**Author:** Mohamed Elgouhary  
**Project:** TSPC Controller for F1TENTH-style Autonomous Driving

A ROS 2 (Humble) Python controller for F1TENTH-style racing: it follows a precomputed raceline and avoids static obstacles detected with LiDAR.

This version was extended for the ForzaETH race stack (`berlin` map, randomly spawned obstacles). Compared with the upstream controller, steering now comes from a path tracker that follows a planned avoidance path. The sampled candidate trajectories are kept as a collision-safety layer. See [Controller overview](#controller-overview).

## Repository structure

```text
Trajectory-Sampling-Predictive-Controller/
├── tspc_controller/                 # ROS 2 ament_python package
│   ├── tspc_controller/
│   │   ├── __init__.py
│   │   ├── tspc_node.py             # the controller node
│   │   └── utils.py                 # upstream helper (not used by the node)
│   ├── package.xml
│   ├── setup.py
│   ├── setup.cfg
│   └── resource/tspc_controller
├── config/
│   ├── tspc_params.yaml             # default: low speed, stable
│   └── tspc_params_fast.yaml        # experimental high-speed setup
├── launch/
│   └── tspc.launch.py
├── tools/                           # offline evaluation scripts (no ROS graph needed)
│   ├── offline_eval.py
│   └── race_eval.py
├── csv_data/README.md               # kept from upstream; no CSV is needed
├── .gitignore
└── README.md
```

## Dependencies

- ROS 2 Humble with `rclpy`, `nav_msgs`, `sensor_msgs`, `geometry_msgs`, `ackermann_msgs`, `visualization_msgs`, `launch`, `launch_ros`, `ament_index_python`
- Python: `numpy`, `scipy`, `PyYAML`, `Pillow`. All are declared in `package.xml`, so `rosdep` installs them.
- `stack_master` (ForzaETH race stack). The launch file uses it to find the map folder.

## Build

Inside a ForzaETH `race_stack` workspace:

```bash
cd ~/forza_ws/race_stack/src
git clone <this repository>
cd ..
rosdep install --from-paths src --ignore-src -r -y
source /opt/ros/humble/setup.bash
colcon build --packages-select tspc_controller   # build the full workspace once first
source install/setup.bash
```

## Running with the ForzaETH simulator

Terminal 1, simulator and base system:

```bash
ros2 launch stack_master base_system_launch.xml map_name:=berlin pose_source:=gt
```

Terminal 2, TSPC:

```bash
ros2 launch tspc_controller tspc.launch.py                                   # default config
ros2 launch tspc_controller tspc.launch.py params:=tspc_params_fast.yaml     # experimental high-speed config
```

Terminal 3, optional obstacles and lap timing:

```bash
ros2 launch race_manager race_manager_launch.xml map_name:=berlin seed:=2026 num_obstacles:=2 plot:=true
```

Launch arguments of `tspc.launch.py`:

| Argument | Default | Meaning |
| --- | --- | --- |
| `map_name` | `berlin` | Map folder under `stack_master/maps` (must contain `global_waypoints.json`) |
| `trajectory_key` | `global_traj_wpnts_iqp` | Trajectory in `global_waypoints.json` (`global_traj_wpnts_sp` for shortest path) |
| `params` | `tspc_params.yaml` | Parameter file in `tspc_controller/config` |

> **Note:** if `params` names a file that does not exist, `ros2 launch` only prints a warning and starts the node with the built-in defaults (`speed_scale: 1.0`, no tuned settings). Check the first lines of the log.

You can also run the node directly: `ros2 run tspc_controller tspc_node --ros-args --params-file <yaml> -p map_dir:=<map folder>`.

## ROS 2 interface

| Direction | Topic | Type | Notes |
| --- | --- | --- | --- |
| Sub | `/car_state/odom` | `nav_msgs/Odometry` | Simulation (`real_environment: false`) |
| Sub | `/pf/viz/inferred_pose` | `geometry_msgs/PoseStamped` | Real car (`real_environment: true`). Speed is estimated from pose differences |
| Sub | `/scan` | `sensor_msgs/LaserScan` | Obstacle detection uses LiDAR only |
| Pub | `/drive` | `ackermann_msgs/AckermannDriveStamped` | Speed sign is inverted when `real_environment: true` |
| Pub | `/ref_traj_marker` | `visualization_msgs/Marker` | Active path (raceline or avoidance path) |
| Pub | `/waypoints_marker` | `visualization_msgs/Marker` | Raceline waypoints |
| Pub | `/pred_path_marker` | `visualization_msgs/MarkerArray` | Candidate trajectories of the safety layer |
| Pub | `/tspc_obstacles_marker` | `visualization_msgs/Marker` | Obstacle points used by the planner (incl. memory) |

The node reads the raceline and track bounds (`d_left`/`d_right`) from `stack_master/maps/<map_name>/global_waypoints.json`, and the static map (`<map_name>.yaml`, or `<map_name>_orig.yaml` if present) for wall filtering. Obstacle positions are never read from the simulator.

## Controller overview

Each pose message runs this pipeline:

1. **Raceline window.** Find the nearest waypoint and build a local Frenet frame (s, d) around the car.
2. **Obstacle points.** LiDAR points are shifted by the laser mounting offset (`lidar_x_offset`) and transformed with the pose at scan time. They are then projected to (s, d). Points outside the track bounds or near a wall of the static map are discarded. The rest go into a short-term grid memory, which keeps obstacles that are occluded or beside the car.
3. **Avoidance path.** If obstacles are within `obstacle_detect_distance`, a dynamic-programming search over a Frenet grid picks a lateral offset profile d(s). It handles all obstacles in the horizon at once (chicanes, pairs, gaps between obstacles), with hard and soft clearance to obstacles and walls. A consistency term keeps the left/right choice stable. Optional alternatives: a quintic lattice planner (`planner: lattice`), a relaxed retry, and a low-speed recovery mode for very tight layouts.
4. **Steering.** Pure Pursuit with speed-dependent lookahead (default), or curvature feed-forward plus Stanley feedback (`tracker: stanley`). Stanley has understeer and actuation-delay compensation.
5. **Speed.** The raceline speed (`vx_mps * speed_scale`) is limited by lateral acceleration and acceleration/braking passes (`speed_ay_max`), then by the path curvature and the distance-based slow-down near obstacles.
6. **Safety layer.** Constant-steering candidate trajectories (or the planned path itself, `safety_mode: path`) are rolled out and checked against LiDAR points. The tracker command is used unless it collides. If every candidate collides, the car stops.
7. **Publish** the Ackermann command and the RViz markers.

## Configurations

| | `tspc_params.yaml` (default) | `tspc_params_fast.yaml` (experimental) |
| --- | --- | --- |
| Speed | `speed_scale 0.25` (max ~2.6 m/s) | raceline profile capped at 6.5 m/s, lateral accel ≤ 8 m/s² |
| Steering | Pure Pursuit | Stanley + delay compensation (0.04 s); Pure Pursuit while avoiding |
| Avoidance speed | 1.5 m/s | 1.5 m/s, approached with a 4 m/s² slow-down curve |
| Recovery mode | off | on |

Every parameter is documented in Korean comments inside the YAML files. `tspc_params_fast.yaml` overrides values at the bottom of the file.

### Evaluation status (simulation only)

These results come from the offline harness (`tools/`) on `berlin` with the race_manager obstacle spawner, using ground-truth pose:

- **Default config:** 40/40 seeds (4 random obstacles, one lap each) completed without collision. Lap ≈ 30–36 s.
- **Original fast config, no obstacles:** flying lap ≈ 9.0 s. This includes an emulated 40 ms sensor/actuation delay and asynchronous scan/pose.
- **Original fast config, 2 obstacles, 10 laps per seed:** best flying lap ≈ 11.8–11.9 s. 1 of 4 seeds still had a collision, so treat this config as experimental.

### Berlin high-speed avoidance regression

The fast profile completed five laps in three of four seeds (0–3) with two
obstacles per lap, ground-truth pose, 20 ms observation delay, 20 ms command
delay and asynchronous scans. Seed 1 hit a wall early in lap 4, at track
position s ≈ 3.7 m. A repeat recorded entry into AVOID at about 8.9 m/s.

The fast profile selects Pure Pursuit in AVOID and inherits the node's
100 m/s switch limit. An explicit 3.0 m/s limit kept Stanley active at high
speed but reproduced a wall collision in the same lap at s ≈ 2.4 m. The
simulator measured 6.56 m/s just before that collision. The switch limit alone
did not resolve this case.

To reproduce, add these arguments to the `race_eval.py` command below:
`--seeds 1 --laps 5 --tmax 90 --set max_speed:=12.0`. Add
`--set avoid_tracker_max_speed:=3.0` to reproduce the switch-limit trial.

### Berlin approach-speed validation

Both tested alternatives finished all five laps in all four seeds under the
conditions above. The 6.0 m/s speed cap produced a lower best flying lap in
each seed than the 5.0 m/s² lateral-acceleration cap. This established the
6.0 m/s baseline with the original 8.0 m/s² lateral-acceleration cap.

| Seed | Original profile | 5.0 m/s² lateral cap | 6.0 m/s speed cap |
| --- | --- | --- | --- |
| 0 | 5/5, 12.36 s | 5/5, 13.70 s | 5/5, 12.84 s |
| 1 | 3/5, 11.74 s (wall collision) | 5/5, 13.56 s | 5/5, 12.50 s |
| 2 | 5/5, 11.82 s | 5/5, 13.50 s | 5/5, 12.56 s |
| 3 | 5/5, 11.96 s | 5/5, 13.36 s | 5/5, 12.48 s |

Times are best flying laps, including laps completed before a collision.
The measurements use the offline F110Gym harness with ground-truth poses.

### Berlin continuous ROS run

With `pose_source:=gt`, `tspc_params.yaml` and `recovery_enable:=true`, the
scorer recorded 14 consecutive timed laps with zero obstacle or wall hits.
Seed 1 drew two obstacles per lap, and the controller kept publishing directly
to `/drive` across finish-line crossings. The 10th lap took 36.05 s. The first
wall contact came on the next lap, at map position (1.47 m, −16.42 m).

In a separate ROS run with the same seed and obstacle count, the fast profile
with `max_speed:=4.0` and `speed_ay_max:=5.5` finished all ten timed laps with
zero hits. Its best lap was 16.71 s and its median was 18.06 s. An RViz repeat
with the same overrides hit an obstacle after eight clean laps. Raising only
the cap to 5.0 m/s ended with a wall hit after six clean laps. Start the
base system with `pose_source:=gt` and the race manager with `seed:=1` and
`num_obstacles:=2`, then pass these overrides when starting the controller:

```bash
ros2 run tspc_controller tspc_node --ros-args -r __node:=tspc_node \
    --params-file config/tspc_params_fast.yaml -p map_name:=berlin \
    -p map_dir:=/path/to/race_stack/stack_master/maps/berlin \
    -p max_speed:=4.0 -p speed_ay_max:=5.5
```

The offline seed 1 comparison used two obstacles per lap, 20 ms observation
delay, 20 ms command delay and asynchronous scans. Both profiles finished ten
laps. The 6.0 m/s cap finished with a 12.50 s best and 13.18 s median flying
lap. The 7.5 m/s candidate with `speed_ay_max:=5.5`,
`avoid_approach_decel:=3.3` and `avoid_speed:=1.7` took 13.30 s best and
14.30 s median.

### Berlin ten-lap speed-cap comparison

Increasing only the cap from 6.0 to 6.5 m/s improved both the best and median
flying laps on matched ten-lap runs in seeds 0 and 1. The 6.5 m/s cap finished
ten consecutive collision-free laps in each tested seed under the same
offline conditions, so the experimental fast profile now uses it.

| Seed | 6.0 m/s best / median | 6.5 m/s best / median |
| --- | --- | --- |
| 0 | 12.74 / 13.22 s | 12.46 / 12.96 s |
| 1 | 12.50 / 13.18 s | 12.16 / 13.10 s |
| 2 | — | 11.92 / 12.76 s |
| 3 | — | 12.16 / 12.50 s |

Keep the passing speed at 1.5 m/s. Raising it alone to 1.9 m/s produced a wall
collision on lap 7 of seed 1 at s = 16.0 m. Applying a 1.5 m/s² curvature cap
to that higher passing speed completed ten laps in seeds 0 and 1, but its
flying-lap medians (13.12 s and 13.14 s) were slower than the 6.5 m/s cap.

At 7.0 m/s, seed 2 hit a wall on lap 10 at s = 23.29 m while avoiding at
1.01 m/s. Increasing `track_boundary_min_margin` from 0.05 to 0.12 m allowed
all four seeds (0–3) to finish ten laps with a best flying lap of 11.84 s.
The 8.0 m/s cap completed ten laps in seven of eight seeds and delivered a
10.76 s flying lap in seed 5. Seed 7 hit a wall on lap 4 at s = 23.8 m, so
the 8.0 m/s cap remains a comparison candidate.

In the ROS follow-up, a 4.0 m/s cap with `avoid_approach_decel:=2.5` completed
nine clean laps before a wall hit. The latest-scan queue was verified on a
separate ROS domain, and all ten offline lap times in seed 1 matched the
previous controller. The first ROS race with that queue and the 4.0 m/s cap
hit a wall before completing a timed lap.

### Berlin ROS simulator profile

The ROS bridge and race manager recorded ten clean laps in seed 1 with two
obstacles per lap, a 12.51 s best lap and a 13.43 s median. This run fed
simulator ground-truth odometry directly to TSPC. Localization and RViz were
outside this benchmark's ROS domain.

With the simulator bridge and race manager running in the same ROS domain,
load the Berlin overlay after the experimental fast profile:

```bash
ros2 run tspc_controller tspc_node --ros-args -r __node:=tspc_node \
    -r /car_state/odom:=/car_state/odom_GT \
    --params-file config/tspc_params_fast.yaml \
    --params-file config/tspc_params_berlin_ros.yaml \
    -p map_name:=berlin -p map_dir:=/path/to/race_stack/stack_master/maps/berlin
```

The overlay turns off the 40 ms command-based steering prediction and reduces
both the steering filter coefficient and understeer compensation gain. This
addresses the saturated steering reversals seen before the first obstacle in
the prior ROS runs. The 7.0 m/s cap and 0.12 m minimum wall margin were kept
from the earlier candidate. The 1.5 m/s obstacle passing cap is inherited
from the fast profile.

The profile passed three of nine 20-lap ROS trials with no wall or obstacle
hits. Each cell gives the count of clean timed laps before the first collision
or the 20-lap limit.

| Seed | 1 obstacle | 3 obstacles | 5 obstacles configured |
| --- | --- | --- | --- |
| 42 | 20 | 20 | 14 |
| 1501 | 15 | 0 | 0 |
| 2033 | 20 | 0 | 0 |

The three-obstacle pass in seed 42 recorded a 12.44 s best and 14.68 s median.
All six incomplete trials ended with wall contacts. The five-obstacle trial
in seed 42 placed only four obstacles on lap 8.

For wall-collision experiments, `wall_brake_decel` enables a mapped-wall speed
limit based on the predicted vehicle footprint under the final steering
command. It accounts for braking distance and command delay. `avoid_max_speed`
optionally caps the entire AVOID mode, including the return to the raceline.
Set `avoid_release_on_clear:=true` to release this cap once no obstacle remains
ahead, the car is aligned, and recent valid LiDAR returns are available.
Recovery, relaxed paths and infeasible plans retain the lower cap. The
raceline, curvature and footprint speed limits still apply.
An optional `avoid_release_path_clearance` permits the speed check to skip
obstacle points with more than that lateral clearance from the selected path.
The check spans the vehicle length and requires both wall and LiDAR footprint
braking. Obstacle planning and collision checks still use all points.
With the wall limit active, `swept_lidar_brake` also checks LiDAR returns against
the swept vehicle footprint using the scan-time pose. These checks are opt-in.
The offline JSONL records the number of commands reduced by the footprint limit.
It also reports `clear_avoidance_peak_mps` when a command exceeds the configured
AVOID cap during a clear section.

For dense obstacles in the Berlin ROS simulator, use
`config/tspc_params_berlin_cautious.yaml` as the second parameter file in the
command above. With `tspc_params_fast.yaml` as the first file, the cautious
overlay caps straight-line speed at 3.2 m/s and AVOID at 1.65 m/s. The ROS
trial with seed 1501 and five obstacles finished 20 clean laps with a best
flying lap of 27.19 s and a median flying lap of 31.88 s. It used the mapped
wall limit and simulator ground-truth odometry.

In a separate offline F110Gym run, adding `swept_lidar_brake:=true` to the
cautious settings finished 20 clean laps in seed 1501 with three obstacles.
The best flying lap was 24.02 s (median 26.74 s). The earlier 4.4 m/s
offline trial hit an obstacle on lap 3. The LiDAR option remains disabled
in the ROS cautious overlay while its ROS validation is pending.

To try the clear-section acceleration, add
`--params-file config/tspc_params_berlin_clear_release.yaml` after the cautious
overlay. In the same offline seed 1501 run with three obstacles, this setup
finished 20 clean laps and lowered the best flying lap from 24.02 s to
23.62 s and the median from 26.74 s to 26.52 s. The 3.2 m/s cautious top speed
still applies. The faster, 7.0 m/s ROS profile has its own validation above.

With these overlays, `-p max_speed:=4.4` also finished 20 clean laps in the
same offline scenario. The best and median flying laps were 21.72 s and
25.34 s. The maximum clear-section command while still in AVOID was 3.03 m/s,
above the 1.65 m/s cap applied near obstacles. With only the top speed raised
to 5.4 m/s, the vehicle hit an obstacle on lap 3 while travelling at 0.45 m/s.
Raising `avoid_min_clearance` to 0.10 m at 5.4 m/s produced 11 clean laps
before obstacle contact on lap 12. These 5.4 m/s trials remain experimental.

The live 3.2 m/s ROS demo on seed 1501 with three obstacles finished all 20
timed laps with zero hits. Its best lap was 23.95 s and its median was 26.94 s.

In the offline 4.4 m/s comparison, adding `-p avoid_release_path_clearance:=0.28`
finished 20 clean laps with a 20.24 s best and 25.22 s median flying lap.
The clear-section command reached 4.4 m/s while the controller was in AVOID.

### Berlin two-obstacle passing-speed comparison

On the current branch code, the 7.0 m/s profile with a 0.12 m wall margin
reproduces ten clean laps in seed 1 with two obstacles, but at a 12.14 s best
and 12.96 s median flying lap instead of the 11.84 s of the earlier run. The
same run without obstacles takes 8.96 s, and raising `max_speed` from 10 to 12
does not change it: the raceline and curvature limits already cap the car near
9.45 m/s. The two obstacles therefore cost about 3 s per lap, so a 10.00-10.99 s
lap needs that penalty below 2 s.

| Candidate (seed 1, two obstacles, ten laps) | Clean | Best | Median |
| --- | --- | --- | --- |
| 7.0 m/s, wall margin 0.12 m | 10/10 | 12.14 s | 12.96 s |
| 8.0 m/s, wall margin 0.12 m | 10/10 | 12.00 s | 12.62 s |
| 8.0 m/s, `avoid_speed:=2.2`, wall and LiDAR braking | 10/10 | 11.88 s | 12.64 s |

The wall and LiDAR braking values are `wall_brake_decel:=1.8` with
`swept_lidar_brake:=true`. Raising only the passing speed to 3.0 m/s on the
same base kept six laps clean and then hit a wall on lap 7 at s = 16.1 m while
avoiding at 3.05 m/s, so `avoid_speed` stays at 2.2 m/s. These settings are
kept in `config/tspc_params_berlin_pass22.yaml`. None of these candidates has
been verified in the ROS bridge yet.

The clear-section release alone does not change these runs.
`avoidance_speed_cap` returns no limit unless `avoid_max_speed` is above zero,
and `avoidance_obstacles_ahead` additionally requires `wall_brake_decel` and
`swept_lidar_brake` to be active. With the fast profile defaults the release
overlay is inert: enabling it without those values reproduced the 7.0 m/s lap
times exactly, lap for lap. Setting `avoid_max_speed:=1.65` made every lap
slower (13.76 s best) because the cap then applies to the whole AVOID mode.

The DP planner can retain its previous obstacle gap near the car using
`plan_commit_time` and `plan_commit_min`. If the gap can no longer satisfy
the normal clearance constraints, the planner can change sides and the final
speed command is capped at `plan_flip_speed`. `track_edge_curvature_gain`
adds clearance on the inside of turns. These options default to disabled.
The gap constraint comes from `lse` and is tried with normal clearance first
on this branch. Adding `plan_commit_time:=0.5` and
`track_edge_curvature_gain:=0.15` to the 4.8 m/s clear-section setup completed
20 collision-free offline laps in seed 1501 with three obstacles. The best
and median flying laps were 20.36 s and 25.36 s (baseline: 19.94 s and 25.00 s).
The switches remain opt-in. Applying the G6 passing speeds together with
these planner changes in seed 1 with two obstacles hit a wall on lap 2.
A second candidate (`avoid_speed:=2.2`, `avoid_tight_speed:=1.4`,
`speed_ay_max:=5.5`) recorded 11.70 s before hitting a wall on lap 6.

### Known limitations

- With the default config (`recovery_enable: false`), a chicane of two obstacles about 1 m apart that forces opposite sides can leave the car stopped (`STOP`).
- Testing used `pose_source:=gt`. With the particle filter (`pose_source:=pf`), poses arrive about 30 ms late and are stamped at publish time. Wall points can then be smeared into phantom obstacles during fast turns. This mode is not tuned yet.
- Not tested on a physical car. Check `lidar_x_offset` (base_link → laser), vehicle dimensions, speed limits and the drive speed sign before running on hardware.

## Offline evaluation tools

`tools/offline_eval.py` and `tools/race_eval.py` run the node code in closed loop with `f110_gym` and the race_manager obstacle placement, without a ROS graph. `race_eval.py` re-draws obstacles every lap like the race manager and reports flying laps. It can also emulate delay and asynchronous sensors (`--obs-delay`, `--cmd-delay`, `--live`).

```bash
source /opt/ros/humble/setup.bash && source ~/forza_ws/race_stack/install/setup.bash
cd tools
python3 race_eval.py ../tspc_controller/tspc_controller/tspc_node.py ../config/tspc_params_fast.yaml \
    --seeds 0-3 --nobs 2 --laps 10 --obs-delay 2 --cmd-delay 1 --live --tmax 240 --require-completion
python3 offline_eval.py ../tspc_controller/tspc_controller/tspc_node.py ../config/tspc_params.yaml --seeds 0-9
```

The tools locate `race_stack` relative to their checkout. Set `FORZA_RACE_STACK` to use a different workspace. Pass `--results-jsonl <path>` to `race_eval.py` to save one record per seed, including the pose and measured speed immediately before a collision and time spent in each controller mode for each completed lap. Add `--progress` to print those timings as laps finish.

Add `--laps 10 --require-completion` when comparing candidates against a ten-lap
goal. The command returns status 1 if a seed fails to complete all ten laps,
and the JSONL marks each seed with `completed_requested_laps`. Partial lap times
are still available for diagnosis.

## Author

The original TSPC controller was developed by:

**Mohamed Elgouhary**  
PhD Student and Graduate Research Assistant  
Lane Department of Computer Science and Electrical Engineering  
West Virginia University

## License and attribution

The main TSPC controller implementation was developed by **Mohamed Elgouhary**.

`utils.py` includes an MIT License header and credits the original authors listed in that file. Keep that header if you modify or redistribute the file.

Add your preferred license for the full repository after confirming how you want to release the controller code.

## Notes

This repository is intended for research and development in F1TENTH-style autonomous racing. Before using the controller on a physical vehicle, test it carefully in simulation and verify all topic names, vehicle parameters, speed limits, steering limits and safety behavior.
