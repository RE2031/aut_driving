# graph_ltpl_ros

TUM [GraphBasedLocalTrajectoryPlanner](https://github.com/TUMFTM/GraphBasedLocalTrajectoryPlanner)(graph_ltpl)을
race_stack(ROS2 Humble)에서 쓰기 위한 래퍼 패키지입니다.

- `graph_ltpl/` : TUM 원본(2021-07, LGPL-3.0)을 그대로 넣고 아래 패치만 적용
  - numpy 1.24+/2.x 호환 (`np.object`, `np.Inf`)
  - `pyzmq` 없이 import 가능하게 (테스트용 dummy 객체 리스트만 zmq 사용)
  - `set_initial_pose`: 시작/재시작 시 "2 레이어 앞 레이스라인 노드"로 무조건 연결하던 것을,
    1~3 레이어 앞의 모든 노드 중 **장애물과 충돌하지 않고 헤딩이 맞는** 가장 싼 노드로 연결하도록 변경
- `graph_ltpl_ros/track.py` : race_stack 레이스라인(Wpnt) → graph_ltpl 입력 csv 변환, Frenet 변환
- `graph_ltpl_ros/planner_core.py` : ROS 없는 플래너 래퍼 (행동 선택, 정적 장애물 데드락 처리, 출력 변환)
- `graph_ltpl_ros/graph_ltpl_node.py` : ROS2 노드
- `scripts/offline_test.py` : ROS 없이 berlin + race_manager 장애물 배치로 폐루프 테스트

## 설계 요약

| | 내용 |
|---|---|
| 기준선 | **레이스라인 자체를 graph_ltpl의 reference line으로 사용** (alpha=0). graph_ltpl의 s/횡방향 좌표가 race_stack Frenet(s, d)과 그대로 일치하고, berlin 헤어핀에서 centerline(곡률 최대 2.9)보다 법선이 덜 꼬임 |
| 입력: 레이스라인 | `/global_waypoints` (WpntArray) 또는 `map_name` 지정 시 `global_waypoints.json` 직접 읽음. **mintime 레이스라인으로 바꾸면 그대로 따라감** (레이스라인 해시별로 그래프 캐시) |
| 입력: 차량 상태 | `/car_state/pose` (x, y, yaw), `/car_state/odom` (twist.linear.x) |
| 입력: 장애물 | `obstacle_source:=perception` → `/perception/obstacles` (s_center, d_center, size → xy, 반지름 max(size/2, 0.21)) / `sim` → `/sim/obstacles` 정답 위치 (0.3 m 큐브, 반지름 0.212) |
| 출력 | `output_mode:=local_waypoints` → `/local_waypoints` (WpntArray, 0.1 m 간격, s/d/x/y/psi/kappa/vx/ax/d_left/d_right 모두 채움) + `/state` (straight→GB_TRACK, left/right→OVERTAKE, follow→GB_TRACK). **state_machine을 대체**하므로 같이 띄우면 안 됨 |
| | `output_mode:=otwpnts` → `/planner/avoidance/otwpnts` (OTWpntArray). **spline_planner를 대체**하고 state_machine(head_to_head)은 그대로 사용 |
| 디버그 | `/graph_ltpl/markers` (궤적 속도색, 장애물 원), `/graph_ltpl/action`, `/graph_ltpl/latency_ms` |

STMPC(forzaeth_mpc)는 전역 스플라인을 추종하고 local waypoint에서 `vx`(목표 속도)와, `OVERTAKE` 상태일 때 횡방향 목표를 읽습니다.
이 노드는 `Wpnt.d_m`에 race_stack Frenet d를 채우므로, STMPC 노드에서 `waypoint_array[:, 3]`에 `d_m`을 넣으면 됩니다.

## 설치 (학교 PC 도커 안에서)

```bash
# 1) 패키지를 race_stack 아래에 복사 (예: planner/local_planners 옆)
cp -r graph_ltpl_ros ~/race_stack/planner/local_planners/

# 2) 파이썬 의존성. ROS의 numpy를 2.x로 올리지 않도록 순서를 지킬 것
sudo apt install -y python3-matplotlib python3-scipy          # tph가 matplotlib을 import 함
pip3 install "python-igraph>=0.10,<0.12" texttable
pip3 install --no-deps trajectory-planning-helpers==0.79 quadprog==0.1.11
python3 -c "import numpy, igraph, trajectory_planning_helpers, quadprog; print(numpy.__version__)"   # numpy 1.2x 이어야 함

# 3) 빌드
cd ~/race_stack && colcon build --packages-select graph_ltpl_ros --symlink-install
source install/setup.bash
```

> quadprog 0.1.12/0.1.13 휠은 일부 환경에서 `undefined symbol: _Z7qpgen2_...`로 import가 깨집니다. 0.1.11 고정.

## 실행

```bash
# 터미널 1: 시뮬 + 상태추정 + 레이스라인 퍼블리셔
ros2 launch stack_master base_system_launch.xml map_name:=berlin pose_source:=gt racecar_version:=SIM

# 터미널 2: 컨트롤러(MAP) + perception + graph_ltpl  (state_machine / spline_planner 없이)
ros2 launch graph_ltpl_ros graph_ltpl_race_launch.xml racecar_version:=SIM map_name:=berlin
#   장애물 정답 위치로 먼저 확인하려면:  obstacle_source:=sim perception:=false

# 터미널 3: 장애물 5개
ros2 launch race_manager race_manager_launch.xml map_name:=berlin seed:=2026 num_obstacles:=5 plot:=true
```

- 첫 실행 때 그래프 생성에 10~60초 걸립니다. 결과는 `~/.ros/graph_ltpl_ros/<레이스라인해시>/stored_graph.pckl`에 캐시되고,
  레이스라인이나 `ltpl_config_offline.ini`가 바뀌면 자동으로 다시 만듭니다.
- 기존 state_machine 흐름을 유지하고 싶으면 head_to_head 런치에서 spline_planner 대신
  `ros2 launch graph_ltpl_ros graph_ltpl_launch.xml output_mode:=otwpnts` 를 띄우세요.
- RViz: `/graph_ltpl/markers` (MarkerArray) 추가.

## ROS 없이 확인 (오프라인 폐루프)

```bash
cd ~/race_stack/planner/local_planners/graph_ltpl_ros
python3 scripts/offline_test.py \
  --map ~/race_stack/stack_master/maps/berlin/global_waypoints.json \
  --race-manager ~/race_stack/utilities/nodes/race_manager \
  --obstacles 5 --laps 4 --seed 1 --plot /tmp/run.png
```
kinematic bicycle + pure pursuit라 미끄러짐이 없어서 랩타임은 낙관적입니다. 충돌/정지 여부와 플래너 동작 확인용입니다.

## 튜닝 포인트

`config/ltpl_config_offline.ini` (바꾸면 그래프 재생성)
- `lon_curve_step` / `lon_straight_step` (1.5 / 2.5 m): **너무 줄이면 안 됩니다.** 레이어 간격 L에서 횡이동 Δd 스플라인의 곡률이
  약 6Δd/L² 이라, 0.6 m로 줄였을 때 berlin S자 헤어핀 구간 그래프가 회전반경 필터에 다 걸려 레이스라인 한 줄만 남았습니다.
- `lat_resolution` 0.10 m, `lat_offset` 0.8 m/m, `veh_turn` 0.70 m (시뮬 최소 회전반경 ≈ 0.33/tan(0.42) ≈ 0.74 m)
- `veh_width` 0.34 m (차폭 0.31 + 여유). 장애물 여유 = `veh_width/2 + obstacle_radius + obstacle_inflation`
- 비용: `w_raceline`, `w_raceline_sat`, `w_curv_avg`, `w_curv_peak` (풀스케일 값에서 F1TENTH 스케일로 줄임)

`config/ltpl_config_online.ini`
- `v_max_offset` 1.5 m/s: 회피 경로가 현재 속도에서 감속 불가하면 해당 행동을 버리는 임계값. TUM 기본 0.1은 F1TENTH에서 회피를 거의 다 버림
- `nmbr_export_points` 70 (0.2 m 간격 → 약 14 m)

`config/graph_ltpl_params.yaml`
- `ax_max`, `ay_max`: graph_ltpl 속도 계획 한계. 랩타임에 가장 직접적. 시뮬 mu≈1.05라 9~10이 상한 근처
- `raceline_speed_cap`: >0 이면 vx ≤ cap × 레이스라인 vx
- `follow_reset_time`: 정적 장애물 뒤에서 follow로 멈춰 있으면 이 시간 후 재초기화 (graph_ltpl은 움직이는 상대차 전제라,
  고정 경로 구간 안에 장애물이 들어오면 left/right를 다시 제안하지 않고 follow에 갇힘)

## 오프라인 테스트 결과 (2026-12-12, berlin, 장애물 5개, seed 1~6, 각 4랩)

- 충돌 0회. 18랩 시도 중 13랩 완주, 5랩은 장애물 앞에서 정지(그 중 3번은 s≈22.5 S자 헤어핀 입구)
- 플라잉랩 8.88 ~ 10.76 s (대부분 8.9 ~ 9.6 s). kinematic 모델이라 실제 시뮬보다 낙관적
- 플래너 1회 계산 평균 20~50 ms, p95 60~150 ms (장애물이 몰린 구간에서 증가). 20 Hz 기준 여유가 크지 않음

## 알려진 한계

- graph_ltpl은 장애물을 원으로 봅니다 (0.3 m 큐브 → 반지름 0.212 m). 45° 회전 큐브에 맞춰져 있어 0° 큐브에는 보수적.
- 레이어 간격이 1.5 m라 1 m 간격 시케인 + 헤어핀처럼 몰린 배치는 경로를 못 찾고 멈출 수 있습니다 (충돌 대신 정지).
- `left/right/follow`는 가장 가까운 장애물 하나 기준입니다. 나머지 장애물은 간선 차단으로만 반영됩니다.
