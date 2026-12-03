from __future__ import annotations
import rclpy
from rclpy.node import Node
from rcl_interfaces.msg import ParameterDescriptor

from f110_msgs.msg import WpntArray
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from frenet_conversion.frenet_converter import FrenetConverter
import numpy as np
from tf_transformations import euler_from_quaternion
from collections import deque
import math


class FrenetOdomRepublisher(Node):
    def __init__(self):
        super().__init__('frenet_odom_republisher')

        # Everything downstream (controller, perception, planner) reads /car_state/*, so the
        # pose this node republishes decides what the whole car drives on. Point it at the
        # ground truth to take localisation out of the loop when debugging control.
        self.declare_parameter('pose_topic', '/pf/viz/inferred_pose')
        pose_topic = self.get_parameter('pose_topic').value
        # pf 지연 보상: pf 위치(그 위치를 계산한 odom 시각) 이후 EKF가 측정한 이동량을 더해 현재 위치를 낸다.
        # pf는 갱신 한 번에 수십 ms가 걸려 위치가 실제보다 늦다. map->odom 보정과 같은 방식이다.
        self.declare_parameter('latency_compensation', False)
        self.declare_parameter('latency_compensation_max', 0.3)   # 이보다 오래된 pf 위치는 보상하지 않음 [s]
        self.comp = bool(self.get_parameter('latency_compensation').value)
        self.comp_max = float(self.get_parameter('latency_compensation_max').value)
        self.ekf_hist = deque(maxlen=200)   # (stamp, x, y, yaw)
        # heading 보완 필터 (latency_compensation 일 때만, 0 = 끔): EKF 회전량을 적분하고 pf heading 쪽으로
        # 시간상수 tau [s] 로 천천히 당긴다. pf heading 은 갱신마다 수 도씩 흔들려(p95 약 2.3°) 먼 벽 LiDAR 점이
        # 맵 벽 필터를 벗어나 유령 장애물이 된다. EKF 회전량은 짧은 시간에는 매우 정확하다(0.1 s 당 p95 약 0.1°).
        # launch 에서 '0' 처럼 정수로 넘어와도 노드가 죽지 않게 타입을 고정하지 않는다
        dyn = ParameterDescriptor(dynamic_typing=True)
        self.declare_parameter('heading_filter_tau', 0.0, dyn)
        # pf 와 융합값 차이가 이보다 크면(재초기화, /initialpose 등) 필터를 pf 값으로 바로 맞춘다 [rad]
        self.declare_parameter('heading_filter_reset', 0.35, dyn)
        self.yaw_tau = float(self.get_parameter('heading_filter_tau').value)
        self.yaw_reset = float(self.get_parameter('heading_filter_reset').value)
        self.yaw_f = None          # 융합 heading (마지막 EKF 메시지 시각 기준)
        self.yaw_f_ekf = None      # 그때의 EKF yaw (다음 메시지에서 회전량 계산용)
        self.yaw_pf_stamp = None   # 마지막으로 반영한 pf 위치의 stamp
        # EKF 한 단계 이동량을 이 시간 [s] 어치로 제한 (0 = 제한 없음). 시뮬레이터 stamp 는 벽시계라, 처리가
        # 밀려 메시지 간격이 100-200 ms 로 벌어져도 물리는 약 30 ms(최대 약 50 ms)만 진행한다. 그런데 EKF 는
        # 속도 x stamp 간격으로 적분하므로 이동량이 부풀어, 보상한 위치가 한순간 1 m 가까이 앞으로 튄다
        # (그 한 번으로 안전층이 벽을 장애물로 보고 고속에서 급정지 -> 회피 -> 벽 충돌).
        self.declare_parameter('ekf_step_dt_max', 0.0, dyn)
        self.step_dt_max = float(self.get_parameter('ekf_step_dt_max').value)
        self.ekf_raw_prev = None   # 직전 EKF 원래 자세 (stamp, x, y, yaw)
        self.ekf_track = None      # 단계 이동량을 제한해 적분한 궤적의 현재 자세 (x, y, yaw)

        # ----------------- General parameters -----------------
        self.has_global_trajectory = False
        self.latest_pose: PoseStamped | None = None

        # ----------------- Publishers -----------------
        # Frenet 토픽
        self.frenet_odom_pub = self.create_publisher(
            Odometry, '/car_state/frenet/odom', 10)
        self.frenet_pose_pub = self.create_publisher(
            PoseStamped, '/car_state/frenet/pose', 10)

        # 최종 카테시안 상태 토픽
        self.state_odom_pub = self.create_publisher(
            Odometry, '/car_state/odom', 10)
        self.state_pose_pub = self.create_publisher(
            PoseStamped, '/car_state/pose', 10)

        self.get_logger().info(f'pose source: {pose_topic}')

        # ----------------- Subscribers -----------------
        self.create_subscription(
            WpntArray, '/global_waypoints',
            self.global_trajectory_callback, 10)

        # Particle Filter/GT가 퍼블리시하는 Pose
        self.create_subscription(
            PoseStamped, pose_topic,
            self.pose_callback, 10)

        # EKF Odometry (속도용)
        self.create_subscription(
            Odometry, '/early_fusion/odom',
            self.odom_callback, 10)

    # ============ Callbacks ============

    def global_trajectory_callback(self, msg: WpntArray):
        wps = msg.wpnts
        xs = [w.x_m for w in wps]
        ys = [w.y_m for w in wps]
        psis = [w.psi_rad for w in wps]

        self.converter = FrenetConverter(
            np.array(xs), np.array(ys), np.array(psis))
        self.has_global_trajectory = True

    def pose_callback(self, msg: PoseStamped):
        self.latest_pose = msg

    @staticmethod
    def _t(stamp):
        return stamp.sec + stamp.nanosec * 1e-9

    def compensate(self, pose_msg: PoseStamped, odom_msg: Odometry, theta: float) -> PoseStamped:
        """pf 위치를 EKF 메시지 시각까지 EKF 이동량으로 앞당긴다. 보상할 수 없으면 원래 위치를 그대로 쓴다."""
        q = odom_msg.pose.pose.orientation
        t_now = self._t(odom_msg.header.stamp)
        e_now = self.limited_ekf_pose(t_now, odom_msg.pose.pose.position.x, odom_msg.pose.pose.position.y,
                                      euler_from_quaternion([q.x, q.y, q.z, q.w])[2])
        if not self.ekf_hist or t_now > self.ekf_hist[-1][0]:
            self.ekf_hist.append(e_now)
            if self.yaw_f is not None:
                self.yaw_f = self._wrap(self.yaw_f + self._wrap(e_now[3] - self.yaw_f_ekf))
                self.yaw_f_ekf = e_now[3]
        t_pf = self._t(pose_msg.header.stamp)
        dt = t_now - t_pf
        if dt <= 0.0 or dt > self.comp_max or self.ekf_hist[0][0] > t_pf:
            return pose_msg
        # pf 시각의 EKF 자세 (앞뒤 메시지 선형 보간)
        h = self.ekf_hist
        j = next(k for k in range(len(h) - 1, -1, -1) if h[k][0] <= t_pf)
        a = h[j]; b = h[min(j + 1, len(h) - 1)]
        w = 0.0 if b[0] <= a[0] else (t_pf - a[0]) / (b[0] - a[0])
        dyaw_ab = math.atan2(math.sin(b[3] - a[3]), math.cos(b[3] - a[3]))
        ex, ey, eyaw = a[1] + w * (b[1] - a[1]), a[2] + w * (b[2] - a[2]), a[3] + w * dyaw_ab
        # EKF 이동량을 pf 시각의 차체 좌표로 바꿔 pf 자세에 더한다
        c, s_ = math.cos(eyaw), math.sin(eyaw)
        gx, gy = e_now[1] - ex, e_now[2] - ey
        lx, ly = c * gx + s_ * gy, -s_ * gx + c * gy
        dyaw = math.atan2(math.sin(e_now[3] - eyaw), math.cos(e_now[3] - eyaw))
        if self.yaw_tau > 0.0:
            theta = self.filter_heading(theta, t_pf, dyaw, e_now[3])
        c, s_ = math.cos(theta), math.sin(theta)
        out = PoseStamped()
        out.header.frame_id = pose_msg.header.frame_id
        out.header.stamp = odom_msg.header.stamp
        out.pose.position.x = pose_msg.pose.position.x + c * lx - s_ * ly
        out.pose.position.y = pose_msg.pose.position.y + s_ * lx + c * ly
        yaw = theta + dyaw
        out.pose.orientation.z = math.sin(yaw / 2.0)
        out.pose.orientation.w = math.cos(yaw / 2.0)
        return out

    @staticmethod
    def _wrap(a):
        return math.atan2(math.sin(a), math.cos(a))

    def limited_ekf_pose(self, t, x, y, yaw):
        """
        보상에 쓸 EKF 자세 (stamp, x, y, yaw). ekf_step_dt_max > 0 이면 직전 메시지 이후 이동량(차체 좌표)을
        min(1, step_dt_max / stamp 간격) 배로 줄여 적분한 궤적을 돌려준다(회전량은 그대로). 꺼져 있으면 EKF 자세 그대로.
        """
        if self.step_dt_max <= 0.0:
            return (t, x, y, yaw)
        prev = self.ekf_raw_prev
        if prev is None or self.ekf_track is None:
            self.ekf_raw_prev = (t, x, y, yaw)
            self.ekf_track = (x, y, yaw)
            return (t, x, y, yaw)
        if t <= prev[0]:
            return (prev[0],) + self.ekf_track
        scale = min(1.0, self.step_dt_max / (t - prev[0]))
        c, s_ = math.cos(prev[3]), math.sin(prev[3])
        gx, gy = x - prev[1], y - prev[2]
        lx, ly = scale * (c * gx + s_ * gy), scale * (-s_ * gx + c * gy)
        # 회전량은 줄이지 않는다: EKF heading 은 간격이 벌어져도 부풀지 않는다(bag 재생에서 줄이면 heading p95 0.6 -> 6°)
        dyaw = self._wrap(yaw - prev[3])
        tx, ty, tyaw = self.ekf_track
        c, s_ = math.cos(tyaw), math.sin(tyaw)
        self.ekf_track = (tx + c * lx - s_ * ly, ty + s_ * lx + c * ly, self._wrap(tyaw + dyaw))
        self.ekf_raw_prev = (t, x, y, yaw)
        return (t,) + self.ekf_track

    def filter_heading(self, theta_pf: float, t_pf: float, dyaw_since_pf: float, ekf_yaw_now: float) -> float:
        """
        pf 시각의 융합 heading 을 돌려준다 (이후 회전은 호출한 쪽에서 EKF 회전량으로 더한다).
        융합값은 EKF 메시지마다 EKF 회전량으로 적분되고, 새 pf 위치가 올 때마다
        pf 시각 기준 차이의 a = 1 - exp(-dt / tau) 만큼만 pf 쪽으로 보정된다.
        """
        if self.yaw_f is None:
            self.yaw_f = self._wrap(theta_pf + dyaw_since_pf)
            self.yaw_f_ekf = ekf_yaw_now
            self.yaw_pf_stamp = t_pf
            return theta_pf
        at_pf = self._wrap(self.yaw_f - dyaw_since_pf)   # pf 시각의 융합 heading
        if self.yaw_pf_stamp is None or t_pf > self.yaw_pf_stamp:
            err = self._wrap(theta_pf - at_pf)
            if abs(err) > self.yaw_reset:
                a = 1.0
            else:
                dt_pf = t_pf - self.yaw_pf_stamp if self.yaw_pf_stamp is not None else 0.0
                a = 1.0 - math.exp(-max(dt_pf, 1e-3) / self.yaw_tau)
            self.yaw_f = self._wrap(self.yaw_f + a * err)
            at_pf = self._wrap(at_pf + a * err)
            self.yaw_pf_stamp = t_pf
        return at_pf

    def odom_callback(self, odom_msg: Odometry):
        # ---------- pose 준비 ----------
        if self.latest_pose is None or not self.has_global_trajectory:
            return

        # 최신 PF pose에서 위치/자세 추출
        pose_msg = self.latest_pose
        pose = pose_msg.pose.position
        quat = pose_msg.pose.orientation
        theta = euler_from_quaternion([quat.x, quat.y, quat.z, quat.w])[2]

        if self.comp:
            pose_msg = self.compensate(pose_msg, odom_msg, theta)
            pose = pose_msg.pose.position
            quat = pose_msg.pose.orientation
            theta = euler_from_quaternion([quat.x, quat.y, quat.z, quat.w])[2]

        # ---------- velocity 준비 (EKF 속도) ----------
        vel = odom_msg.twist.twist  # linear + angular 모두 포함됨

        # ---------- 최종 카테시안 상태 퍼블리시 ----------
        # /car_state/pose
        carstate_pose = PoseStamped()
        carstate_pose.header = pose_msg.header           # 보통 frame_id="map"
        carstate_pose.pose = pose_msg.pose               # PF Pose 그대로 사용
        self.state_pose_pub.publish(carstate_pose)

        # /car_state/odom  (Pose=PF, Twist=EKF)
        carstate_odom = Odometry()
        carstate_odom.header = pose_msg.header
        carstate_odom.child_frame_id = 'base_link'       
        carstate_odom.pose.pose = pose_msg.pose
        carstate_odom.twist.twist = vel
        self.state_odom_pub.publish(carstate_odom)

        # ---------- Frenet 변환 ----------
        fr_pos = self.converter.get_frenet([pose.x], [pose.y])
        fr_vel = self.converter.get_frenet_velocities(vel.linear.x, vel.linear.y, theta)

        # ---------- Frenet Odometry 메시지 ----------
        fr_odom = Odometry()
        fr_odom.header = pose_msg.header
        # 기존 코드의 child_frame_id 동작 유지 (가까운 인덱스를 문자열로)
        fr_odom.child_frame_id = str(
            self.converter.get_closest_index([pose.x], [pose.y])[0])

        fr_odom.pose.pose.position.x = fr_pos[0, 0]
        fr_odom.pose.pose.position.y = fr_pos[1, 0]
        # 프레네 포즈의 orientation은 소비자에 따라 의미가 모호할 수 있으나 기존 동작 유지
        fr_odom.pose.pose.orientation = quat
        fr_odom.twist.twist.linear.x = fr_vel[0][0]
        fr_odom.twist.twist.linear.y = fr_vel[1][0]

        # ---------- Frenet PoseStamped 메시지 ----------
        fr_pose = PoseStamped()
        fr_pose.header = pose_msg.header
        fr_pose.pose.position.x = fr_pos[0, 0]
        fr_pose.pose.position.y = fr_pos[1, 0]
        # 필요 시 orientation=0으로 명시할 수도 있으나 기존 유지

        # ---------- Publish ----------
        self.frenet_odom_pub.publish(fr_odom)
        self.frenet_pose_pub.publish(fr_pose)


def main(args=None):
    rclpy.init(args=args)
    node = FrenetOdomRepublisher()
    rclpy.spin(node)
    node.destroy_node()