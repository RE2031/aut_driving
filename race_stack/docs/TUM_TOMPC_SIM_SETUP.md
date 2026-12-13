# TUM 그래프 플래너 + TOMPC 시뮬레이션 세팅

플래너는 TUM graph_ltpl(`graph_ltpl_ros`) 하나, 컨트롤러는 time-optimal MPC(TOMPC, `controller_manager` 모드 `TOMPC`) 하나입니다. 대회 평가 조건(GT 사용 금지, IMU·오도메트리 노이즈, perception 변경 보고, 단일 플래너/컨트롤러, 구간별 하드코딩 금지)에 맞춰 구성했습니다.

> 현재 상태(2026-12-12): 평가 조건을 지키며 끝까지 돌아가지만 **아직 매 랩 안정적이지는 않습니다.** 장애물 없는 구간과 대부분의 회피는 되고, 1랩 무충돌(14.8–17.8 s)은 여러 번 나왔습니다. 늦게 보이는 시케인과 헤어핀 안 장애물에서 충돌하거나 멈추는 경우가 남아 있습니다(5, 6장).
> 랩 타임(4.1장): 장애물이 없으면 오프라인에서 7.675 s(가시거리 상한 포함 8.3 s)까지 내려갑니다. 장애물 5개 라이브에서는 아직 9초대 완주를 못 했습니다(t22–t26).

## 1. 구성

```
LiDAR /scan ─► perception_cpp detect ─► perception tracking ─► /perception/obstacles
              (스캔 위치: PF TF map→laser→pf_laser)                    │
PF  /car_state/pose ─┐                                                 ▼
EKF /car_state/odom ─┼─────────────► graph_ltpl_ros (TUM) ─► /local_waypoints (s, d_m, vx), /state
                     │                                                 │
                     └─────────────► controller_manager (mode TOMPC)  ◄┘
                                        └ tompc_bridge.py
                                            ├ 장애물마다 통과 방향 → corridor 제약 (corridor.py)
                                            ├ TOMPC (forzaeth_mpc, acados) 풀이
                                            ├ 속도 명령 ≤ 플래너 속도 프로파일
                                            └ 정지·풀이 실패 시 출발/복구용 pure pursuit
                                        ──► /drive
```

- **플래너:** `planner/local_planners/TUM/graph_ltpl_ros` (기존 `spline_planner/TUM`에서 옮김). 레이스라인을 기준선으로 쓰므로 플래너의 (s, d)와 race_stack Frenet 좌표가 같습니다. state_machine 대신 `/state`를 발행합니다.
- **컨트롤러:** `controller/controller/tompc_bridge.py` + `MPC/forzaeth_mpc`의 TOMPC. 공간 정식화(독립변수 s), N=40, 예측 12 m, 20 Hz.
- **글로벌 경로:** 기존 global planner의 반복 최소곡률(IQP) 레이스라인 그대로입니다(맵의 `global_waypoints.json`).

### 역할 분담: 플래너가 정하고 TOMPC가 따릅니다

1. **경로:** 플래너 `/local_waypoints`의 `[s_m, d_m]`을 TOMPC 기준 횡오프셋 `n_ref`로 씁니다. 계획 구간 밖은 n=0(레이스라인)입니다.
2. **속도:** TOMPC 속도 명령은 플래너 속도 프로파일(`vx_mps`, 차 위치에서 max(0.3 m, 0.15 s·v) 앞)을 넘지 않습니다. 플래너가 멈추라고 하면(follow 모드, 막힌 경로 끝) TOMPC도 멈춥니다.
3. **통과 방향 (장애물마다):**
   - 플래너 경로가 장애물을 실제로 비켜 가면(|n_path − d_o| ≥ r + 차 반폭) 그 쪽을 씁니다.
   - 그렇지 않으면(정지 경로, 장애물을 보기 전의 경로) 트랙 경계 안에 들어가는 쪽 중 **지금 차 위치에서 횡이동이 가장 적은 쪽**을 고릅니다. 둘 다 안 들어가면 넓은 쪽입니다.
4. **corridor:** `corridor.py`가 노드별 허용 범위 [n_lo, n_hi]를 만들어 TOMPC 비선형 제약 0, 1행의 lh/uh에 실행 중에 씁니다(노드 k의 s = s0 + k·ds). 소프트 제약이라 위반량을 추적합니다. 한쪽도 자리가 없는 노드(blocked)에는 corridor를 걸지 않고 트랙 경계만 둡니다. 이때 정지는 플래너 속도가 맡습니다.
5. **감속:** corridor가 막혔거나 위반량이 0.02 m를 넘으면 2.0 m/s로 제한합니다.

## 2. 실행

```bash
cd ~/forza_ws/race_stack
source /opt/ros/humble/setup.bash && source install/setup.bash
export ACADOS_SOURCE_DIR=$HOME/acados LD_LIBRARY_PATH=$HOME/acados/lib:$LD_LIBRARY_PATH

# 1) 기본 시스템 (gym, PF, EKF)
ros2 launch stack_master base_system_launch.xml map_name:=berlin racecar_version:=SIM

# 2) PF 초기 자세 지정 (운영자가 RViz "2D Pose Estimate"로 하는 것과 같음, 시작 위치는 sim.yaml의 sx, sy, stheta)
ros2 topic pub -t 4 -r 2 /initialpose geometry_msgs/msg/PoseWithCovarianceStamped \
  "{header: {frame_id: map}, pose: {pose: {position: {x: 0.5, y: 1.25}, orientation: {z: -0.34290, w: 0.93937}}}}"

# 3) 평가용 장애물·랩 측정 (차가 움직이기 전에)
ros2 launch race_manager race_manager_launch.xml map_name:=berlin seed:=2026 num_obstacles:=5

# 4) 플래너 + perception + TOMPC
ros2 launch stack_master tum_tompc_launch.xml
```

- **2번을 빼면 안 됩니다.** PF의 전역 초기화는 berlin에서 가끔 엉뚱한 곳에 수렴합니다(예: 실제 (0.5, 1.25)인데 (7.86, −2.48)). 이렇게 되면 장애물 위치와 제어가 모두 틀어집니다. `--once`로 한 번만 보내면 discovery 전에 사라질 수 있어서 4번 보냅니다.
- **3번이 4번보다 먼저입니다.** 스포너는 차 앞 5 m만 비워 두므로, 달리는 중에 장애물이 생기면 바로 부딪힐 수 있습니다.
- TOMPC는 시작할 때 acados 코드를 생성합니다(약 4 s, `~/.ros/tompc_codegen`).

launch 인자:

| 인자 | 기본값 | 설명 |
|---|---|---|
| `tompc_racecar_version` | `NUC5` | `stack_master/config/<이름>/`의 TOMPC 설정 묶음 |
| `tompc_floor` | `dubi` | 타이어 파일 `pacejka/<floor>/default.yaml` |
| `graph_params` | `graph_ltpl_ros/config/graph_ltpl_params.yaml` | TUM 플래너 파라미터 |
| `pf_laser_offset_x` | `0.27` | PF TF `laser`(실제로는 base_link)에서 LiDAR까지 거리 |

### 반복 실행 시 주의

이전 실행의 노드가 남아 있으면 다음 실행이 조용히 망가집니다.

- **증상:** map_server가 configure에서 멈추고 PF가 "Get map service not available"을 반복합니다. 또는 "failed to send response"가 뜨고 컨트롤러가 메시지를 기다리며 멈춥니다.
- **원인:** `ros2 launch`를 강제 종료하면 `lifecycle_manager`, `robot_state_publisher`, `ros2 bag record`가 고아로 남습니다.
- **해결:** 실행 사이에 아래 순서로 정리합니다.
  1. 위 노드들을 종료합니다.
  2. `ros2 daemon stop`을 실행합니다.
  3. `/dev/shm/fastrtps_*`를 지웁니다(ROS 프로세스가 하나도 없을 때만).

## 3. 평가 조건별 대응

### 3.1 GT(ground truth) 사용 점검

| 입력 | 사용하는 소스 | GT 여부 |
|---|---|---|
| 차량 위치 `/car_state/pose` | PF `/pf/viz/inferred_pose` (frenet republisher가 pose_source 인자와 무관하게 PF를 씀) | 아님 |
| 차량 속도 `/car_state/odom` | EKF `/early_fusion/odom` (PF 위치 차분 + IMU) | 아님 |
| 장애물 | LiDAR → perception_cpp detect → tracking `/perception/obstacles` | 아님 (아래 변경 후) |
| `/sim/obstacles` | 주행 중 사용 안 함 (플래너 `obstacle_source:=perception`) | — |
| `/car_state/pose_GT`, `/car_state/odom_GT` | 사용 안 함 | — |
| TF `map→car_state/base_link` 계열 | 사용 안 함. detect는 PF TF `map→laser`에 고정 오프셋 `laser→pf_laser`를 붙여 씀 | 아님 |
| 초기 자세 `/initialpose` | 시작 위치 설정값(sim.yaml)을 한 번 보냄. 운영자가 RViz로 하는 초기화와 같음 | 주행 중 GT 아님 |

**알아 둘 점:**
- **기존 detect는 GT를 거쳤습니다.** gym_bridge는 항상 GT TF(`map→car_state/base_link→car_state/laser`)를 발행하고, 기존 detect는 스캔 frame으로 TF를 찾았습니다. 이것이 유일한 GT 경로였습니다.
- **PF의 TF `laser`는 이름과 달리 base_link 자세입니다.** `particle_filter.py`가 레이저 자세를 0.27 m 뒤로 옮긴 뒤 `map→laser`로 발행합니다. 그대로 쓰면 장애물이 모두 약 0.27 m 뒤에 찍힙니다(실측 ds 평균 −0.27 m). 그래서 `laser→pf_laser`(+0.27 m) 정적 TF를 추가했습니다.

> 오프라인 분석(bag)에는 `/sim/obstacles`를 함께 녹화해 perception 오차를 쟀습니다. 주행 스택은 이 토픽을 구독하지 않습니다.

### 3.2 perception 코드 변경 (보고 대상)

- **`perception_cpp/src/detect.cpp`:** 파라미터 `tf_scan_frame`(기본 `""`)과 헬퍼 `scan_tf_frame_()`를 추가했습니다. 값이 있으면 그 frame으로, 없으면 기존처럼 `scan_->header.frame_id`로 TF를 찾습니다. `lookupTransform` 두 곳 모두 이 헬퍼를 씁니다.
- **`stack_master/config/opponent_tracker_params_cpp.yaml`:** `tf_scan_frame: "pf_laser"`.
- **`stack_master/launch/tum_tompc_launch.xml`:** 정적 TF `laser→pf_laser` (x = 0.27 m).
- 검출 알고리즘 자체는 그대로입니다. 스캔을 맵 좌표로 옮길 때 쓰는 자세만 GT에서 PF 추정값으로 바꿨습니다.
- **수정 후 오차:** 정지 상태에서 ds ≈ 0, 주행 중 d는 약 ±0.1 m 남습니다. 커브에서 PF 지연 때문에 생깁니다.

### 3.3 IMU·오도메트리 노이즈

- 컨트롤러와 플래너 모두 PF 자세와 EKF 속도를 쓰므로 노이즈가 실제로 입력에 들어갑니다. `v_y`와 yaw rate도 EKF odom에서 받습니다.
- TOMPC는 매 주기 현재 추정 상태에서 다시 풉니다. 풀이가 2번 연속 실패하면 출발/복구용 pure pursuit로 넘어갑니다.
- 장애물 위치 오차를 고려해 corridor 여유를 크게 잡았습니다.
  - margin 0.10 m
  - 최소 장애물 반경 0.21 m
  - perception `size`가 부분 관측 때 0.01로 나오는 일이 잦아 최소 반경이 필요합니다.

### 3.4 플래너 1개 + 컨트롤러 1개

- **플래너:** TUM graph_ltpl 하나입니다. 장애물 유무에 따라 다른 플래너로 바꾸는 MUX가 없고, state_machine도 쓰지 않습니다.
- **컨트롤러:** TOMPC 하나입니다. 예외로 **출발/복구용 pure pursuit**가 있습니다. 근거는 다음과 같습니다.
  - TOMPC는 독립변수가 s인 공간 정식화라 시간 변환에 1/ṡ가 들어갑니다. 정지 상태(ṡ≈0)에서는 수치적으로 풀 수 없습니다(QP status 4).
  - 레이스라인에서 크게 벗어난 자세에서도 풀리지 않습니다. 예: gym 시작점은 n=0.87 m, 헤딩 오차 −34°입니다.
  - 그래서 출발할 때, 풀이가 2번 연속 실패할 때, 속도가 v_min(1.0 m/s) 아래일 때만 켜집니다. 풀이가 성공하고 속도가 1.5 m/s 이상이면 바로 꺼집니다. 이때도 플래너 경로의 횡오프셋을 따라가고, 속도는 플래너 속도 상한을 따릅니다.
  - 구간이나 장애물 상황에 따라 고르는 것이 아닙니다. TOMPC가 수학적으로 정의되지 않는 상태에서만 쓰는 fallback입니다.

### 3.5 구간별 하드코딩 없음

- 좌표, waypoint 인덱스, 구간별 속도·마진 표가 없습니다. 모든 파라미터가 트랙 전체에 같은 값으로 적용됩니다.
- 통과 방향은 실행 중 플래너 경로, 트랙 폭, 차의 현재 위치로만 정합니다.
- 헤어핀 재진입 수정도 "트랙이 그만큼 휘는 만큼 헤딩 차이를 허용"하는 일반 규칙입니다(4장).

## 4. 이번에 바꾼 것 (라이브 시험에서 찾은 문제 순서대로)

| # | 증상 (라이브) | 원인 | 수정 |
|---|---|---|---|
| 1 | 장애물이 0.25–0.4 m 뒤·옆에 찍힘, 시케인에서 충돌 | PF TF `laser` = base_link | `laser→pf_laser` 정적 TF, `tf_scan_frame: pf_laser` |
| 2 | 출발 직후 차가 크게 흔들리며 벽 충돌, 장애물 위치 2.6 m 오차 | PF 전역 초기화가 틀린 곳에 수렴 | 시작 시 `/initialpose` (2장) |
| 3 | 헤어핀 장애물에 2 m/s로 돌진 | TUM은 follow(정지)인데 TOMPC가 플래너 속도를 무시 | TOMPC 속도 ≤ 플래너 `vx` (`planner_speed_limit`) |
| 4 | 장애물 0.55 m 앞에서 정지 후 영원히 멈춤 | 늦게 본 시케인에서 TUM이 경로를 잘라 그 끝에서 정지, follow 모드가 아니라 재초기화 안 됨. 후진 금지라 빠져나올 수 없음 | `stop_margin` 1.0 m(정지 경로는 1 m 일찍 멈춤), `reset_any_action` |
| 5 | 통과 중 1–4 cm 차이로 충돌 | perception `size` 0.01 → 반경 0.10 사용, corridor 차 반폭 0.11(실제 0.155) | `min_obstacle_radius` 0.21, `half_width` 0.155, `margin` 0.10 |
| 6 | 좁은 쪽으로 무리하게 비켜 벽 충돌 | corridor가 막힌 노드에서 장애물 행과 벽 행이 서로 당김, `track_safety_margin` 0.35가 지나치게 큼 | blocked 노드는 corridor 생략, `track_safety_margin` 0.25 |
| 7 | 오른쪽에 있던 차가 1.8 m 앞 장애물을 왼쪽으로 피하려다 벽 충돌 | 정지 경로의 쪽을 그대로 쓰거나 넓은 쪽만 봄 | 경로가 실제로 비켜 갈 때만 경로 쪽, 아니면 횡이동 최소 쪽 |
| 8 | 헤어핀에서 멈춘 뒤 재진입 불가 | 진입 노드 헤딩 검사가 트랙 회전을 고려하지 않음 | 헤딩 차이를 트랙 회전량 기준으로 비교 (`OnlineTrajectoryHandler.py` 패치) |

### 4.1 랩 타임 개선과 가시거리 기반 속도 상한 (2026-12-12 추가)

| # | 내용 | 위치 |
|---|---|---|
| 9 | **SIM용 TOMPC 설정 세트**: gym 차량값(m 3.47, lf 0.15875, lr 0.17145, a ±9.51, v_max 20). TOMPC 한계는 a −9.0/+7.0, v_max 11 (NUC5는 ±3, 10). 실차는 계속 NUC5를 씁니다. | `stack_master/config/SIM/` |
| 10 | **속도 명령 선행 보상**: gym은 `a = kp·(v_cmd − v)`로 속도를 따라가므로 `v_cmd = v + a_plan/kp`를 보내 계획한 가속을 그대로 내게 합니다. gym 값은 kp 가속 4.755, 감속 19.02입니다. 실차에서는 0(끔)으로 둡니다. | `speed_lead_kp_up/down` |
| 11 | **가시거리 기반 속도 상한**: 레이저 위치에서 경로 앞쪽 점(0.25 m 간격, 최대 10 m)으로 직선을 그어, 트랙 벽(전역 웨이포인트의 d_left/d_right)에 처음 가리는 지점까지를 가시거리 D로 봅니다. 경로 점이나 그 좌우 0.2 m 점 중 하나라도 보이면 보이는 것으로 칩니다(반경 0.2 m 장애물의 일부가 보이는 조건). 상한은 `v·t + v²/(2a) ≤ D − m`, 기본값 a 7, t 0.4 s(perception 지연 포함), m 0.6 m입니다. GT를 쓰지 않고 지도·PF 자세·플래너 경로만 씁니다. | `controller/controller/visibility.py`, `vis_*` |
| 12 | **상한 도달 시 감속 제한**: degraded·플래너·가시거리 상한이 갑자기 내려가도 `cap_decel`(7 m/s²)보다 세게 제동하지 않습니다. 계단식으로 내리면 gym이 최대 제동을 걸고, 조향 중이면 차가 스핀합니다(t22). | `cap_decel` |
| 13 | **장애물 앞 비상 정지**: corridor가 막혔거나 위반되면, 곧 달릴 경로(MPC가 풀리면 MPC 예측, 실패 중이면 플래너 경로)가 지나가는 가장 가까운 장애물 앞에서 설 수 있는 속도로 제한합니다(최대 9 m/s²). 이 경우에는 12번의 감속 제한을 적용하지 않습니다. | `obstacle_stop`, `stop_*` |

## 5. 시험 결과

### 라이브 (berlin, seed 2026, 장애물 5개/랩, 150 s 주행)

| 실행 | 적용된 수정 | 결과 |
|---|---|---|
| t7 | (수정 전) | 랩 0, 1랩 s=10.5 장애물 충돌 |
| t9 | 1, 2 | **1랩 14.01 s 무충돌**, 2랩 헤어핀 장애물 충돌 |
| t14 | 1–4 | **1랩 15.92 s 무충돌**, 2랩 s=7.6 장애물 충돌 |
| t16 | 1–6 | **1랩 14.82 s 무충돌**, 2랩 s=7.6 장애물 충돌 |
| t17 | 1–6 | **1랩 15.19 s 무충돌**, 2랩 s=7.6 장애물 충돌 (1 cm 차이) |
| t20 | 1–7 | **150 s 동안 충돌 0회**, 1랩 17.81 s, 2랩 헤어핀(s=24.5) 앞에서 정지해 재진입 못 함 |
| t21 | 1–8 | 1랩 시케인(s≈9) 장애물 충돌 |
| t22 | 1–11 (SIM, 리드 보상, 가시거리) | 시케인(s≈8.5)에서 degraded 2 m/s 계단 감속 + 최대 조향으로 스핀, 정지 |
| t23 | + 12 | 시케인 장애물 충돌. 장애물이 1.5 m 앞에서야 검출됨(기하학적 가시거리 2.5 m, perception 약 0.3 s 지연) |
| t24 | + 13, 지연 0.4 s | 7 m/s에서 frenet odom이 0.2 s 끊겼다가 1.7 m 튐 → solver 실패 → PP로 출발선 코너 벽 충돌 |
| t25 | t24 + 가속 리드 끔 | 충돌 0, 시케인 앞 비상 정지 후 교착(낡은 MPC 예측으로 정지 판정) |
| t26 | + 정지 판정 경로 수정 | 시케인 통과(정지 → 재출발), 1랩 s≈36에서 충돌: TOMPC가 자기 라인으로 d=−1.4까지 나간 상태에서 4.9 m 앞 장애물(d=−0.96)을 못 비킴 |

- 같은 seed라도 perception 타이밍 때문에 결과가 실행마다 다릅니다(t20과 t21). 통계 평가에는 여러 seed·여러 번 실행이 필요합니다.
- 1랩 14–18 s에는 시케인 앞 정지 후 재출발 시간이 포함됩니다.

### 오프라인 (참고)

| 항목 | 결과 |
|---|---|
| TOMPC 폐루프, 장애물 없음 (gym과 같은 속도 P 게인, NUC5 설정) | 10.5 s |
| 〃 + 리드 보상 | 8.3 s |
| SIM 설정 | 9.35 s |
| SIM 설정 + 리드 보상 | **7.675 s** (레이스라인 7.67 s) |
| SIM + 리드 보상 + 가시거리 상한 (a 7, t 0.2, m 0.6) | **8.3 s** (solver 실패 0) |
| 〃, a 8 | 8.4–9.0 s, 헤어핀에서 미끄러져 solver 실패 |
| TOMPC 폐루프, 장애물 5개 (장애물 전부 미리 앎) | 약 11.0 s, 충돌 0 |
| TUM 단독 (`scripts/offline_test.py`, seed 2026) | 1랩 10.31 s, 2랩 15.62 s, 3랩 헤어핀 안 S자 시케인에서 멈춤 |
| TOMPC 한 주기 계산 | 6–7 ms |

## 6. 알려진 한계와 다음 단계

- **늦게 보이는 장애물:** berlin의 일부 장애물은 블라인드 코너 뒤에 있어 2–3 m 앞에서야 보입니다. 스포너 로그의 `vis 2.7` 같은 값이 그 거리입니다. 실제 검출은 perception 지연 때문에 그보다 약 1 m 늦습니다(t23: 1.5 m). 가시거리 상한(4.1장 11번)으로 접근 속도를 줄였지만, 지금은 그 상황에서 피하기보다 서는 쪽입니다.
- **오프라인과 라이브의 차이:** 오프라인 폐루프는 MPC 자신의 모델을 플랜트로 써서 낙관적입니다. 라이브는 PF·EKF 지연과 끊김, gym 타이어 모델 차이 때문에 7 m/s 이상에서 solver 실패와 미끄러짐이 늘어납니다(t24).
- **TOMPC 라인과 플래너 경로의 차이:** TOMPC는 장애물이 없으면 트랙 폭 안에서 자기 시간최적 라인을 달립니다. 플래너 경로(레이스라인 근처)에서 멀리 나가 있으면, 늦게 보인 장애물을 비킬 횡이동이 부족합니다(t26). 다음 단계는 플래너 경로 쪽으로 약하게 당기는 비용 항이나, 장애물이 보일 수 있는 구간에서의 횡방향 범위 제한입니다.
- **헤어핀 안 장애물:** TUM 격자(곡선 층 간격 1.5 m, 회전반경 0.7 m)로는 헤어핀 안 S자 회피 경로가 잘 안 나옵니다. 오프라인에서도 같습니다. 곡선 층 간격을 줄이면(`lon_curve_step`) 그래프 크기와 계산 시간이 늘어납니다.
- **gym 속도 루프:** gym은 속도를 P 제어(가속 kp≈4.75, 감속 kp≈19)로 따라가서 명령보다 늦습니다. 선행 보상(4.1장 10번)으로 오프라인에서는 해결했지만, 라이브에서 가속 쪽 리드를 켜면 불안정해서(t24) 지금 시험 기본값은 감속 쪽만 켜는 것입니다(`tompc_speed_lead_kp_up:=0.0`).
- **충돌 시 정지:** race_manager는 충돌하면 차를 멈추므로 한 번의 충돌이 그 실행의 끝입니다.

## 7. 파일 위치

| 파일 | 내용 |
|---|---|
| `stack_master/launch/tum_tompc_launch.xml` | 플래너 + perception + TOMPC, `laser→pf_laser` 정적 TF |
| `planner/local_planners/TUM/graph_ltpl_ros/` | TUM 래퍼 (vendored graph_ltpl 포함) |
| `.../graph_ltpl_ros/planner_core.py` | `stop_short`(stop_margin), `reset_any_action` |
| `.../graph_ltpl/online_graph/src/OnlineTrajectoryHandler.py` | 진입 노드 탐색 패치 (충돌 검사 + 트랙 기준 헤딩) |
| `.../config/graph_ltpl_params.yaml` | 플래너 파라미터 |
| `controller/controller/tompc_bridge.py` | 통과 방향, corridor, 플래너 속도 상한, 리드 보상, 상한 감속 제한, 비상 정지, 출발/복구 PP |
| `controller/controller/visibility.py` | 가시거리 계산(트랙 벽 직선 가림 검사)과 정지 가능 속도 |
| `stack_master/config/SIM/` | gym용 TOMPC 설정 세트 (`tompc_racecar_version:=SIM`) |
| `controller/controller/controller_manager.py` | 모드 `TOMPC`, 디버그 토픽 `tompc/prediction`, `tompc/status`(JSON) |
| `controller/launch/controller_launch.xml` | `tompc_racecar_version`, `tompc_floor`, `tompc_config_dir`, `tompc_speed_lead_kp_*`, `tompc_cap_decel`, `tompc_vis_*` |
| `MPC/forzaeth_mpc/forzaeth_mpc/tompc/corridor.py` | 장애물 → 노드별 횡방향 범위 |
| `MPC/forzaeth_mpc/forzaeth_mpc/tompc/controller.py` | `main_loop(obstacles, path_sn)`, blocked 노드 처리 |
| `stack_master/config/NUC5/time_optimal_mpc_params.yaml` | TOMPC 파라미터 (`track_safety_margin` 0.25) |
| `stack_master/config/NUC5/car_model.yaml`, `trailing_params.yaml`, `pacejka/dubi/default.yaml` | 차량·타이어 모델 |
| `perception_cpp/src/detect.cpp`, `stack_master/config/opponent_tracker_params_cpp.yaml` | `tf_scan_frame` |

### 의존성

- `forzaeth_mpc`: `pip install -e race_stack/MPC/forzaeth_mpc` (acados 필요)
- TUM: `python-igraph` 0.11.9, `texttable`, `quadprog`
- `stack_master/setup.py`: config 하위 폴더(pacejka)가 있어도 빌드되도록 파일만 설치합니다.

### 주요 파라미터

| 위치 | 항목 | 값 |
|---|---|---|
| TOMPC yaml | N / 예측 거리 / 주기 / 지연 보상 | 40 / 12 m / 20 Hz / 0.05 s |
| TOMPC yaml | `v_min` / `s_dot_min` / `track_safety_margin` | 1.0 / 0.3 / 0.25 m |
| `TompcBridgeParams` | `half_width` / `margin` / `lateral_pad` / `l_front`, `l_rear` | 0.155 / 0.10 / 0.05 / 0.30 m |
| `TompcBridgeParams` | `min_obstacle_radius` | 0.21 m |
| `TompcBridgeParams` | `planner_speed_limit` / lookahead | true / max(0.3 m, 0.15 s·v) |
| `TompcBridgeParams` | `degraded_speed` / `violation_tol` | 2.0 m/s / 0.02 m |
| `TompcBridgeParams` | `launch_speed` / `launch_exit_speed` / `recover_after_fails` | 2.0 / 1.5 m/s / 2 |
| `TompcBridgeParams` | `speed_lead_kp_up` / `_down` (launch 기본값, gym) | 4.755 / 19.02 (실차 0) |
| `TompcBridgeParams` | `cap_decel` | 7.0 m/s² (launch), 0 = 끔 |
| `TompcBridgeParams` | `obstacle_stop` / `stop_decel` / `stop_latency` / `stop_gap` | true / 9.0 m/s² / 0.1 s / 0.15 m |
| `TompcBridgeParams` | `vis_enabled` / `vis_decel` / `vis_latency` / `vis_margin` / `vis_max_range` / `vis_lateral` | true(launch) / 7.0 / 0.4 s / 0.6 m / 10 m / 0.2 m |
| graph_ltpl_params | `obstacle_radius` / `obstacle_inflation` / `safety_d` | 0.21 / 0.03 / 0.8 m |
| graph_ltpl_params | `stop_margin` / `stop_decel` / `reset_any_action` | 1.0 m / 5.0 m/s² / true |

`TompcBridgeParams`의 모든 필드는 controller_manager 파라미터 `tompc_<필드명>`으로 바꿀 수 있습니다.

## 8. 요약 슬라이드에 적을 내용

- **GT 토픽·TF 사용: 없음.** pose는 PF, 속도는 EKF, 장애물은 LiDAR 검출입니다. 시작할 때 한 번 시작 위치 설정값으로 PF를 초기화합니다(운영자 초기화).
- **perception 변경:** detect가 스캔 좌표 변환에 GT TF 대신 PF TF를 쓰도록 `tf_scan_frame` 파라미터를 추가했습니다. PF TF가 base_link 기준이라 LiDAR 위치(+0.27 m) 정적 TF를 붙였습니다.
- **플래너 1개(TUM graph_ltpl), 컨트롤러 1개(TOMPC).** 출발/복구용 pure pursuit는 TOMPC가 정지·큰 이탈 상태에서 정의되지 않기 때문에 쓰는 fallback입니다.
- **구간별 하드코딩 없음.** 모든 판단은 플래너 경로, 트랙 폭, 차 위치, 장애물 검출로만 합니다. 가시거리 상한도 구간 값이 아니라 매 주기 지도 벽과 PF 자세로 계산합니다.
