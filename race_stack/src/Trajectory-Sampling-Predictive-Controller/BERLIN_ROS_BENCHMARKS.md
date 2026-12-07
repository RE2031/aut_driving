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

## 2026-12-07 실제 RViz2 주행

Berlin 시드 42에서 실제 RViz2 창을 켜고 위 고속 설정으로 주행했다. 완주 랩마다 장애물 배치 로그에서 실제 배치된 시뮬레이터 장애물 5개를 확인했다.

| 변경 | 시드 | 장애물 5개로 무충돌 완주 | 최단 | 평균 |
| --- | ---: | ---: | ---: | ---: |
| `e5d78fb` 안전 속도 상한 | 42 | 10/10 | 13.26초 | 14.23초 |
| `3c51b28` 회피 격자 계산 최적화 | 42 | 10/10 | 13.13초 | 14.22초 |
| `924a691` LiDAR 경로 투영 최적화 | 42 | 10/10 | 13.26초 | 14.28초 |
| `924a691` 최종 설정 재검증 | 1 | 10/10 | 12.82초 | 14.41초 |
| 경로가 0.45 m 이상 비어 있을 때만 회피 감속 해제 | 42 | 10/10 | 12.66초 | 14.06초 |
| 제동 상한 유지와 경로 여유 확인을 함께 적용 | 1 | 10/10 | 12.40초 | 14.10초 |

- 좁은 통로와 저속 복구에서는 감속 명령 보간보다 안전 속도 상한을 우선했다.
- 회피 경로의 허용 기울기를 넘는 격자 전이 계산을 생략해 동일한 경로를 선택하는 계산의 소요 시간을 392 μs에서 310 μs로 줄였다.
- LiDAR 장애물의 최근접 경로점을 찾을 때 3차원 임시 배열 생성을 제거해 점 300개와 경로점 64개 비교를 483.5 μs에서 48.1 μs로 줄였다.
- 회피 통과 속도 2.55 m/s와 곡률 제한을 적용한 시드 42 후보는 첫 랩에서 벽에 충돌했다.
- 3.0 m/s부터 Stanley 조향을 유지한 시드 1 후보는 첫 랩에서 장애물에 충돌했다.
- 최고속도만 8.5 m/s로 높인 시드 42 후보는 첫 랩에서 벽에 충돌했다.
- 경로 곡률과 장애물 접근 속도 상한을 즉시 적용한 8.5 m/s 시험은 시드 42에서 장애물 5개로 10랩 무충돌, 최단 13.23초와 평균 14.37초를 기록했다. 평균 랩타임은 기존 8.0 m/s 설정이 더 빨랐다.
- 같은 8.5 m/s 감속 후보는 시드 1에서도 실제 RViz2에서 장애물 5개로 10랩 무충돌을 기록했다. 최단 12.82초, 평균 14.46초였다.
- 회피 감속 해제만 적용한 시드 1 후보는 출발선 통과 1.34초 후 장애물에 충돌했다. 경로 곡률과 장애물 접근에 따른 제동 상한을 함께 적용해 재시험했다.
- 제동 상한과 경로 여유에 따른 감속 해제를 함께 적용한 설정은 시드 1에서 최단 12.40초였으나 시드 42에서 첫 랩 벽 충돌이 발생했다. 이 감속 해제 설정은 패키지 프로필에서 제외했다.
- 8.5 m/s 제동 우선 설정을 ROS 설치본으로 다시 실행한 시드 1에서는 5랩까지 무충돌이었으나 6랩째 장애물에 충돌했다. 완주 랩 평균도 19.30초로 늘어 채택하지 않았다.

### 2026-12-07 저녁 랩타임 비교

Berlin IQP 레이스라인 길이는 48.78 m이다. 실제 RViz2 시연의 기존 8.0 m/s 설정은 시드 1에서 매 랩 장애물 5개로 10랩을 무충돌 완주했다. 최단 13.23초, 평균 14.16초였다.

- 같은 코드와 시드에서 장애물 없이 ROS 채점으로 3랩을 측정했다. 최단 10.46초, 평균 10.60초였으며 이 비교에는 RViz2를 사용하지 않았다.
- 장애물 미감지 직선의 명령 가속도를 높인 후보는 시드 1에서 출발선 통과 4.10초 뒤 벽에 충돌해 제외했다.
- 확인된 빈 직선에서만 속도 상한을 0.6 m/s 높인 시험은 시드 42에서 장애물 5개로 10랩 무충돌을 기록했다. 최단 13.13초, 평균 13.93초였고 실제 속도 명령은 8.60 m/s까지 올라갔다.
- 장애물이 없는 구간의 곡률 속도 한계를 높인 시험은 시드 42에서 출발선 통과 4.75초 뒤 벽에 충돌해 제외했다.
- 빈 직선 0.6 m/s 보너스는 시드 1에서도 매 랩 장애물 5개로 10랩 무충돌이었다. 최단 12.80초, 평균 14.10초였다.
- ROS 옵션으로 통합한 직선 보너스는 시드 42 실제 RViz2에서 매 랩 장애물 5개로 10랩 무충돌을 재현했다. 최단 13.14초, 평균 13.92초였다.

직선 보너스를 쓰려면 위의 고속 YAML 네 개 뒤에 설치된 `tspc_params_berlin_straight_bonus.yaml`을 마지막 `--params-file`로 추가한다. 장애물, 오래된 스캔, 코너 또는 차량 정렬 오차가 감지되면 기존 속도 계산으로 돌아간다.

### 2026-12-08 팀 시연 확인

- 직선 보너스 옵션은 시드 2033에서 실제 RViz2로 매 랩 장애물 5개를 배치하고 10랩 무충돌을 기록했다. 최단 12.90초와 평균 13.99초였다.
- 12월 8일 시드 42 고속 재시연은 첫 랩에 벽에 충돌했다. 이어서 시드 1의 8.0 m/s 기준 설정으로 실제 RViz2에서 10랩 무충돌을 확인했다. 최단 12.80초와 평균 14.42초였다.
- 구독자가 없는 경로와 장애물 마커 생성을 생략했다. 컨트롤러 회귀 테스트 11개와 시드 1 장애물 5개 ROS 주행 3랩 무충돌을 확인했다.
