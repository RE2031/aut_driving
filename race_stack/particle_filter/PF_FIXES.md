# 파티클 필터 수정 기록 (2026-11-30 ~ 12-01)

`particle_filter/particle_filter.py`와 `config/localize.yaml`을 고친 내용

- **환경**: ForzaETH race_stack 시뮬레이터, 맵 `berlin`, `pose_source:=pf`
- **하류**: PF 결과는 `frenet_odom_republisher`를 거쳐 `/car_state/odom`이 되고, TSPC가 이것을 주행에 씁니다.

---

## 1. 결과 요약

TSPC 고속 설정, 장애물 없음, 실제 ROS 스택에서 90초 주행한 결과입니다. 오차는 `/car_state/pose_GT`와 비교했고, 제어기가 받는 시각(도착 시각) 기준입니다.

| 항목 | 수정 전 | 수정 후 |
|---|---|---|
| PF 1회 계산 시간 | 19.5 ms (최대 26) | **9.3 ms** (최대 20) |
| PF 출력 주기 | 47.4 Hz | 48.9 Hz |
| PF 지연 (GT 헤딩 대비) | 20 ms | **15 ms** |
| PF 위치 오차 중앙값 / p95 / 최대 | 9.9 / 20.8 / 36.1 cm | **6.7 / 15.2 / 28.8 cm** |
| PF 헤딩 오차 중앙값 / p95 | 1.41° / 3.32° | **0.94° / 2.24°** |
| 출발선 직후 S자 위치 p95 / 헤딩 p95 | 16.1 cm / 3.94° | **12.9 cm / 2.48°** |
| PF 출력 stamp | 발행 시각 (scan 시각과 무관) | **scan 시각** |
| TSPC가 받는 `/car_state/odom` 위치 p95 | 31.0 cm | 23.1 cm |
| 주행 (장애물 없음) | 9랩 8.89~9.13초 | 9랩 8.95~9.23초, 유령 장애물 없음 |

장애물이 있을 때(race_manager seed 2026, 장애물 2개):

| 설정 | 이전 기록 (DEV_NOTES 7.4) | 수정 후 |
|---|---|---|
| TSPC 고속 + PF | 8랩 무충돌 1회 (13.15~18.38초), 다른 회차는 0랩째 충돌 | **8랩 무충돌, 11.73~14.18초** |
| TSPC 기본 + PF | 5랩 무충돌 (31.10~32.83초) | 5랩 무충돌 (30.77~32.70초) |

장애물 조건은 각 1회씩만 측정했습니다.

**정확도가 좋아진 가장 큰 이유는 파티클 수 감소(3000 → 1000)입니다.** 계산이 빨라져 지연이 줄었고, 그만큼 오차도 줄었습니다. 고속에서는 지연이 곧 위치 오차이기 때문입니다(9 m/s × 10 ms = 9 cm).

---

## 2. 찾은 문제와 원인

| # | 문제 | 원인 | 조치 |
|---|---|---|---|
| 1 | 계산이 입력을 겨우 따라감. 1회 19~24 ms인데 odom은 20 ms마다 옴 | 파티클 3000개 × 빔 120개 레이캐스팅을 odom 콜백 안에서 매번 수행 | 파티클 1000개 (3.4) |
| 2 | 출력 stamp가 틀림 | `/pf/viz/inferred_pose`를 발행 시각(`now()`)으로 찍음. 이 자세를 만든 scan의 시각이 아님. TF는 또 odom stamp를 씀 | scan 시각으로 통일 (3.2, 3.3) |
| 3 | scan과 odom의 시각을 맞추지 않음 | odom이 올 때마다 그 시각과 상관없는 최신 scan을 씀. 모션 모델 입력도 "odom 도착 간격"의 변화량 | scan 시각 기준으로 odom 보간 (3.2) |
| 4 | 시각화를 끄면 위치 발행도 멈춤 | 주행에 쓰는 `/pf/viz/inferred_pose`가 `visualize()` 안에서만 발행됨 | 발행 분리 (3.1) |
| 5 | 시각화가 계산 경로에서 매번 돎 | 파티클 샘플링, 가짜 scan 레이캐스팅, PoseArray 발행을 매 업데이트마다 수행 | `viz_rate` 10 Hz (3.1) |
| 6 | 같은 scan으로 두 번 갱신 | 새 scan이 없어도 odom이 오면 이전 scan으로 MCL을 다시 돌려 가중치가 과신됨 | 새 scan이 없으면 MCL 건너뜀 (3.3) |
| 7 | 모션 모델 각도가 ±π에서 2π 튐 | `orientation - last_pose[2]`를 감싸지 않음 | `wrap_angle` (3.2) |
| 8 | 자세 평균이 ±π 근처에서 반대 방향이 될 수 있음 | 헤딩을 산술 평균 | 원형 평균 (3.5) |

측정 방법: 실제 스택을 띄워 `/car_state/pose_GT`, `/pf/viz/inferred_pose`, `/car_state/odom`을 bag으로 기록했습니다. GT 헤딩을 시간축으로 밀었을 때 가장 잘 맞는 값을 지연으로 봤습니다. 1회 계산 시간은 `log_timing`으로 쟀습니다.

---

## 3. 함수별 변경

### 3.1 `publish_pose()` (새로 추가), `visualize()`
- **원래**: `visualize()`가 추정 자세, 파티클, 가짜 scan을 모두 발행했습니다. `viz: 0`이면 추정 자세도 안 나갔고, 켜면 매 업데이트마다 시각화 계산을 했습니다.
- **변경**:
  - 추정 자세 발행을 `publish_pose(pose, stamp)`로 분리했습니다. `update()`에서 매번 호출합니다.
  - `visualize()`는 파티클과 가짜 scan만 맡고, `viz_rate`(기본 10 Hz)로 주기를 제한합니다.
- **이유**: 문제 4, 5. 위치 발행은 시각화 설정과 상관없이 나가야 합니다.

### 3.2 `lidarCB()`, `odomCB()`
- **`lidarCB`**: scan의 header stamp와 수신 시각을 `self.scan_times`에 저장하고, scan 번호(`scan_seq`)를 올립니다.
- **`odomCB`**:
  - 각도 변화량을 `wrap_angle()`로 감쌉니다(문제 7).
  - odom 이력 `self.odom_hist`(최근 200개)를 쌓습니다. 항목은 header 시각, 수신 시각, x, y, 연속 헤딩, vx, vy, wz입니다.
  - 기존 `odometry_data`(도착 간격 변화량)는 `sync_scan_odom: false`일 때를 위해 그대로 둡니다.
- **이유**: 문제 3. scan 시각의 odom 자세를 구하려면 이력이 필요합니다.

### 3.3 `update()`
- **원래**:
  1. odom이 오면 그 시점 최신 scan과 "odom 도착 간격 변화량"으로 MCL을 돌렸습니다.
  2. 발행 시각으로 stamp를 찍었습니다.
- **변경** (`sync_scan_odom: true`):
  1. 새 scan이 없으면 MCL을 건너뜁니다(문제 6).
  2. 이번 scan 시각의 odom 자세를 보간(`odom_at`)합니다. 모션 모델 입력은 "직전 MCL의 scan 시각 → 이번 scan 시각"의 odom 변화량(`relative_pose`)입니다.
  3. MCL 결과를 이 scan 시각의 자세로 보고, **stamp를 scan 시각으로 찍습니다.**
  4. 발행: `publish_pose()`, `publish_tf()`(같은 stamp), 시각화 순서입니다.
- **시계 판정 `choose_clock()`**: 처음 한 번, scan과 odom의 header stamp가 같은 시계인지 봅니다(둘 다 0이 아니고 차이 0.5 s 미만). 같은 시계면 stamp를, 아니면 수신 시각을 씁니다. 이 시뮬에서는 header stamp를 씁니다.
- **예측 경로 `predict_output()`**: `predict_to_latest_odom`/`predict_to_now`를 켜면, MCL 결과를 최신 odom 시각 또는 발행 순간까지 예측해서 냅니다. **기본은 꺼짐**이고, 이유는 5장에 있습니다.
- **`log_timing`**: 2초마다 업데이트 주기와 처리 시간을 로그로 냅니다.

### 3.4 `motion_model()`
- **변경**: `motion_noise_scaled: true`면 잡음 표준편차를 `motion_dispersion_*`(하한) + 이동량 비례항으로 계산합니다.
  - x: `+ motion_noise_x_per_m × 이동거리`
  - y: `+ motion_noise_y_per_m × 이동거리`
  - θ: `+ motion_noise_theta_per_rad × |회전| + motion_noise_theta_per_m × 이동거리`
- **기본은 꺼짐**입니다. 측정해 보니 오차가 약간 늘었습니다(5장). 실제 차처럼 odom이 부정확한 환경을 위한 옵션으로 남겼습니다.

### 3.5 `expected_pose()`
- **변경**: 헤딩을 가중 원형 평균(`atan2(Σw·sinθ, Σw·cosθ)`)으로 계산합니다(문제 8).

### 3.6 `publish_tf()`
- **변경**: `/pf/pose/odom`의 stamp를 `now()` 대신 TF와 같은 stamp로 찍습니다(문제 2).

### 3.7 새 보조 함수
- `odom_at`, `choose_clock`, `predict_output`
- 모듈 함수: `wrap_angle`, `Utils_stamp`(stamp → 초), `relative_pose`(a 좌표계에서 본 b), `compose_pose`(자세에 상대 이동을 더함)

---

## 4. 파라미터 (`config/localize.yaml`)

| 파라미터 | 이전 → 현재 | 이유 / 효과 |
|---|---|---|
| `max_particles` | 3000 → **1000** | 1회 계산 19.5 → 9.3 ms, 지연 20 → 15 ms, 위치 p95 20.8 → 15.2 cm. 1500개는 12 ms로 중간 |
| `sync_scan_odom` | (없음) → **true** | scan 시각 기준 모션 모델과 stamp. 정확도는 거의 같고 stamp가 정확해짐 |
| `predict_to_latest_odom` | (없음) → false | 켜면 TSPC 유령 장애물·정지 (5장) |
| `predict_to_now` | (없음) → false | 위 옵션이 켜졌을 때만 동작 |
| `predict_max_time` | (없음) → 0.1 | `predict_to_now`의 최대 예측 시간 [s] |
| `viz_rate` | (없음) → **10.0** | 파티클·가짜 scan 시각화 주기 [Hz]. 추정 자세는 매번 발행 |
| `motion_noise_scaled` 외 4개 | (없음) → false | 이동량 비례 잡음. 오차가 약간 늘어 꺼 둠 |
| `log_timing` | (없음) → false | 처리 시간 로그 |

`viz`, `motion_dispersion_*`, 센서 모델 값은 바꾸지 않았습니다.

---

## 5. 측정 과정과 버린 것

모든 조건은 같은 환경(머신 재시작 후)에서 TSPC 고속 설정, 장애물 없이 90초씩 쟀습니다.

| 조건 | 1회 계산 | PF 지연 | 위치 중앙값 / p95 | 헤딩 p95 | S자 위치 p95 | 주행 |
|---|---|---|---|---|---|---|
| A: 원래 동작 (동기화·예측 끔, 3000개) | 19.5 ms | 20 ms | 9.9 / 20.8 cm | 3.32° | 16.1 cm | 9랩 8.89~9.13초 |
| C: 동기화만 | 23.6 ms | 25 ms | 10.8 / 22.7 cm | 3.61° | 17.6 cm | 9랩 8.96~9.19초 |
| D: 동기화 + 이동량 비례 잡음 | 23.9 ms | 25 ms | 12.6 / 25.4 cm | 3.96° | 21.6 cm | 9랩 9.06~9.25초 |
| E: 동기화 + 1500개 | 12.0 ms | 15 ms | 6.6 / 16.4 cm | 2.59° | 13.2 cm | 9랩 9.10~9.84초, AVOID 4회 |
| E2: E + TSPC 보상 0.03 s | 13.6 ms | 15 ms | 7.5 / 16.3 cm | 2.75° | 12.7 cm | 9랩 9.12~9.31초 |
| **F: 동기화 + 1000개 + TSPC 0.03 s (채택)** | **9.3 ms** | **15 ms** | **6.7 / 15.2 cm** | **2.24°** | **12.9 cm** | **9랩 8.95~9.23초** |
| B: 동기화 + 예측 (3000개) | 21~37 ms | 0 ms | 5.8 / 39.1 cm | 2.55° | **88.8 cm** | AVOID 28회, 9.9~11.6초 |
| B + TSPC 보상 0 | 36.8 ms | 0 ms | 1.2 / 15.9 cm (차가 거의 멈춤) | 1.55° | 19.3 cm | **AVOID 162회, 멈춤** |

**버린 것: PF 안에서 최신 시각까지 예측해서 내보내기 (`predict_to_latest_odom`, `predict_to_now`)**
- 지연은 0이 되고 오차 중앙값도 줄었습니다.
- 하지만 TSPC가 이미 자체 지연 보상(`pose_latency_time`)과 scan-pose 시각 정합을 하고 있습니다. 그래서 이중 보상이 되고, LiDAR 점 변환이 어긋나 유령 장애물이 생겼습니다(AVOID 28~162회).
- TSPC 보상을 0으로 꺼도 여전히 AVOID에 갇혔습니다. 이전에 TSPC 쪽에서 PF 외삽 필터를 넣었을 때 조향이 진동했던 것(TSPC `docs/DEV_NOTES.md` 6장)과 같은 계열의 문제입니다.
- 결론: PF는 "측정 시각의 정확한 자세 + 정확한 stamp"를 내고, 지연 보상은 하류(TSPC) 한 곳에서만 합니다.

**버린 것: 이동량 비례 모션 잡음 (`motion_noise_scaled`)**
- D 조건에서 위치 p95 22.7 → 25.4 cm, 헤딩 p95 3.61 → 3.96°로 약간 나빠졌습니다.
- 이 시뮬의 odom은 EKF(GT 속도 + IMU)라 매우 정확합니다. 그래서 잡음을 줄이는 쪽 이득이 없습니다. 실제 차에서는 다시 확인해 볼 가치가 있습니다.

**고치지 않은 것: `use_sim_time`**
- 런치 파일이 PF 노드에 `use_sim_time`을 넘기지 않습니다.
- 하지만 이 시뮬레이터(gym_bridge)는 `/clock`을 내보내지 않고 벽시계로 stamp를 찍습니다. PF에 `use_sim_time: true`를 주면 시계가 멈춥니다. 지금처럼 두는 것이 맞습니다.

---

## 6. 같이 바꾼 것 (PF 밖)

PF stamp를 scan 시각으로 바꾸자 하류에서 문제가 하나 드러났습니다. 그래서 TSPC를 같이 고쳤습니다(`race_stack/src/Trajectory-Sampling-Predictive-Controller`).

| 파일 | 변경 | 이유 |
|---|---|---|
| `tspc_node.py` `pose_at()` | 새 파라미터 `scan_pose_extrapolation`(기본 `twist`) | scan이 최신 pose보다 늦을 때, 원래는 직전 PF 자세 두 개의 차분으로 외삽했습니다. PF 자세가 떨려서 LiDAR 점이 흩어지고 유령 장애물이 생겼습니다(AVOID 63회). 지금은 odom 속도와 측정 요레이트로 외삽합니다 |
| `tspc_params_fast.yaml` | `pose_latency_time` 0.04 → 0.03 | PF 지연이 25 → 15 ms로 줄어서. 하네스에서 지연 20~60 ms, 잡음 조건 모두 무충돌(8.78~8.88초) |

`frenet_odom_republisher`는 EKF odom이 올 때마다 가장 최근 PF 자세를 붙여 `/car_state/odom`으로 냅니다. 그래서 PF 지연에 평균 약 10 ms가 더해집니다. 이 노드는 바꾸지 않았습니다.

---

## 7. 확인 방법

- 처리 시간: `localize.yaml`에서 `log_timing: true` → `[timing] update 49 Hz, mean 9 ms` 같은 로그
- 시계 판정: 시작 로그에 `scan/odom sync uses header stamps`가 나와야 합니다.
- 정확도: `/car_state/pose_GT`와 `/pf/viz/inferred_pose`를 bag으로 기록해서 비교합니다.
- 초기 위치: 시작할 때 파티클을 맵 전체에 뿌립니다(전역 초기화). rviz의 "2D Pose Estimate"로 `/initialpose`를 꼭 주세요. 파티클 1000개면 전역 초기화로 수렴하기가 3000개보다 어렵습니다.

## 8. 남은 것

- 실제 차에서는 확인하지 않았습니다. laser → base_link 거리 0.27 m가 코드에 숫자로 박혀 있습니다(`update()`). 실제 차의 TF 값과 맞춰야 합니다.
- 파티클 1000개는 시뮬(정확한 odom, 맵과 똑같은 scan) 기준입니다. 실제 차에서 위치를 잃으면 1500~2000개로 늘려 보세요.
- 장애물 조건 결과는 각 1회 측정입니다.
