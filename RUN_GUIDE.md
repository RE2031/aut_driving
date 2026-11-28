# TSPC 컨트롤러 실행 안내서

`aut_driving` 저장소의 `race_stack`에서 TSPC 컨트롤러를 시뮬레이터로 실행하는 방법을 정리한다.
터미널은 3개를 사용하며, **터미널 1 → 2 → 3 순서로** 실행한다.

## 0. 사전 준비 (처음 한 번만)

### 저장소 받기와 브랜치 선택

```bash
git clone https://github.com/RE2031/aut_driving.git ~/aut_driving
cd ~/aut_driving
git switch dotori
```

### 빌드

메모리가 6GB 정도인 환경에서는 여러 패키지를 동시에 컴파일하면 메모리가 부족해 VSCode가 종료될 수 있다.
따라서 한 번에 하나씩 빌드한다. 전체 빌드에는 약 10분이 걸린다.

```bash
cd ~/aut_driving/race_stack
source /opt/ros/humble/setup.bash
MAKEFLAGS=-j1 colcon build --parallel-workers 1
```

마지막에 `Summary: 42 packages finished`가 나오면 성공이다.

> 코드를 수정한 뒤 TSPC만 다시 빌드할 때는 아래 명령을 사용한다.
>
> ```bash
> colcon build --packages-select tspc_controller
> ```

## 1. 모든 터미널에서 공통으로 할 일

새 터미널을 열 때마다 **반드시** 아래 명령을 먼저 실행한다.
이 과정을 빠뜨리면 `package not found` 오류가 나거나 다른 워크스페이스의 패키지가 실행된다.

```bash
cd ~/aut_driving/race_stack
source /opt/ros/humble/setup.bash
source install/setup.bash
```

## 2. 실행 순서

### 터미널 1: 시뮬레이터와 기본 시스템

가장 먼저 실행한다. RViz 창이 뜨고 차량과 `berlin` 맵이 보이면 다음 단계로 넘어간다.

```bash
ros2 launch stack_master base_system_launch.xml map_name:=berlin pose_source:=gt
```

- `map_name:=berlin`: 사용할 맵
- `pose_source:=gt`: 시뮬레이터의 실제 위치를 사용한다. TSPC는 이 설정으로 시험했다.

### 터미널 2: TSPC 컨트롤러

터미널 1이 완전히 뜬 뒤에 실행한다. 고속 설정 파일(`tspc_params_fast.yaml`)을 사용한다.

```bash
ros2 launch tspc_controller tspc.launch.py params:=tspc_params_fast.yaml
```

> 로그 첫 부분에 파라미터 파일 관련 경고가 없는지 확인한다.
> 파일 이름이 틀리면 경고만 출력하고 기본값으로 실행되기 때문이다.

### 터미널 3: 장애물 생성과 랩 타임 측정 (선택)

장애물을 두고 주행하거나 랩 타임을 측정할 때만 실행한다. 터미널 2까지 실행한 뒤에 실행한다.

```bash
ros2 launch race_manager race_manager_launch.xml map_name:=berlin seed:=2026 num_obstacles:=2 plot:=true
```

- `map_name:=berlin`: 반드시 터미널 1과 같은 맵으로 지정한다. 생략하면 기본값 `hyhall12`가 사용된다.
- `seed`: 장애물 배치를 정하는 값이다. 같은 값이면 같은 배치가 나온다. `-1`이면 매번 무작위로 배치한다.
- `num_obstacles`: 장애물 개수다. 생략하면 4개가 놓인다.
- `plot:=true`: 결과 그래프를 출력한다.

## 3. 요약

| 순서 | 터미널 | 역할 | 명령 |
| --- | --- | --- | --- |
| 1 | 터미널 1 | 시뮬레이터, 기본 시스템 | `ros2 launch stack_master base_system_launch.xml map_name:=berlin pose_source:=gt` |
| 2 | 터미널 2 | TSPC 컨트롤러 (고속 설정) | `ros2 launch tspc_controller tspc.launch.py params:=tspc_params_fast.yaml` |
| 3 | 터미널 3 | 장애물, 랩 타임 (선택) | `ros2 launch race_manager race_manager_launch.xml map_name:=berlin seed:=2026 num_obstacles:=2 plot:=true` |

모든 터미널에서 먼저 `source install/setup.bash`까지 실행한다. 이 과정은 1장에 정리했다.

## 4. 종료

각 터미널에서 `Ctrl + C`를 누른다. 시작한 순서의 반대로 **터미널 3 → 2 → 1** 순서로 종료한다.

## 5. 참고 사항

- `tspc_params_fast.yaml`은 실험용 고속 설정이다. 시뮬레이션에서 장애물 2개를 두고 주행했을 때 일부 경우에 충돌이 발생했다.
  안정적으로 주행하려면 터미널 2에서 `params:=...` 부분을 빼고 기본 설정(`tspc_params.yaml`)으로 실행한다.
- `pose_source:=pf`(파티클 필터)로는 아직 튜닝하지 않았으므로 `gt`로 실행한다.
- 실제 차량에서는 아직 시험하지 않았다.
