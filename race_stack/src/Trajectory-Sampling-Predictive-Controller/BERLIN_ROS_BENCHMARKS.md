# Berlin ROS benchmarks

## 2026-12-05

These are ROS 2 Humble simulator runs using Berlin, the 100 Hz
`/car_state/odom_GT` pose topic and the race manager's lap times. The
controller loads `fast`, `berlin_ros`, `berlin_pass22`, and `berlin_tightpass`
in that order, with `speed_ay_max=5.5` and `safety_creep_speed=0.6`.
The maximum speed is 8.0 m/s, the tight-pass speed is 2.0 m/s, and the
spawner's `squeeze_clearance` is 0.15 m. The first collision stops the run.
The spawner numbers its starting layout 0, corresponding to scored lap 1.

| Seed | Change | Completed laps | Laps with five obstacles | Collisions | Best with five | Mean across completed laps |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 1501 | `15b5fb5` baseline | 10 | 10 | 0 | 13.60 s | 14.21 s |
| 1501 | `d2b0757` LiDAR alignment | 10 | 10 | 0 | 13.57 s | 14.14 s |
| 1 | `15b5fb5` baseline | 10 | 9 | 0 | 13.23 s | 14.08 s |
| 1 | `e24b566` LiDAR alignment and deduplication | 10 | 9 | 0 | 12.72 s | 14.03 s |
| 1 | `9773711` with layout top-up | 10 | 10 | 0 | 12.71 s | 14.06 s |
| 42 | `9773711` with layout top-up | 10 | 10 | 0 | 13.11 s | 13.97 s |
| 2033 | `9773711` with layout top-up | 10 | 10 | 0 | 12.88 s | 14.00 s |

- Aligning LiDAR points with the current vehicle pose makes the planned-path
  and sampled-steering checks use the same frame as the trajectories they
  check. The obstacle map already projected points using their scan pose.
- ROS can publish a single stamped scan more than once. Ignoring consecutive
  duplicates prevents a single sample from satisfying multi-scan confirmation
  or extending the freshness of the last distinct scan.
- Both initial seed 1 runs had four obstacles on scored lap 3. The placement
  fix relaxes only the recipe's target spacing along the track if the recipe
  cannot reach the requested count. The physical obstacle gap and minimum
  passable width still apply.
- An exploratory seed 1501 run enabled clearance-based speed release with a
  0.45 m margin and an 8.0 m/s avoidance cap. It completed three five-obstacle
  laps without collisions at 14.84 s, 13.25 s, and 14.42 s. This experiment
  did not change the saved driving profiles.
- In the seed 1 follow-up, allowing a 0.40 m off-raceline filter and applying
  clearance-based release at 0.35 m caused a wall collision 3.87 s after
  timing started. The experiment ended in the first lap. Those parameters
  are excluded from the driving profiles.
