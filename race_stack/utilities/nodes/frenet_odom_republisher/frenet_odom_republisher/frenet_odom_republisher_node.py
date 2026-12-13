from __future__ import annotations
import math
from collections import deque

import rclpy
from rclpy.node import Node

from f110_msgs.msg import WpntArray
from geometry_msgs.msg import Pose, PoseStamped
from std_msgs.msg import Header
from nav_msgs.msg import Odometry
from frenet_conversion.frenet_converter import FrenetConverter
import numpy as np
from tf_transformations import euler_from_quaternion, quaternion_from_euler


class FrenetOdomRepublisher(Node):
    # __init__ 함수는 yoo 담당
    def __init__(self):
        super().__init__('frenet_odom_republisher')

        # Everything downstream (controller, perception, planner) reads /car_state/*, so the
        # pose this node republishes decides what the whole car drives on. Point it at the
        # ground truth to take localisation out of the loop when debugging control.
        self.declare_parameter('pose_topic', '/pf/viz/inferred_pose')
        pose_topic = self.get_parameter('pose_topic').value

        # The particle filter answers 15-50 times a second and each answer describes the
        # car at the odometry stamp it was computed from, tens of ms in the past. At racing
        # speed that is 0.2-0.5 m and several degrees of heading. With propagate_pose the
        # last PF pose is rolled forward by the EKF motion since its stamp, so every
        # /car_state/odom describes the car at the EKF stamp instead (PF corrects drift,
        # EKF fills the gap). Off = old behaviour (latest PF pose re-sent as is).
        self.declare_parameter('propagate_pose', True)
        # Refuse to dead-reckon further than this; fall back to the raw PF pose.
        self.declare_parameter('max_propagation_s', 0.3)
        self.propagate = bool(self.get_parameter('propagate_pose').value)
        self.max_prop = float(self.get_parameter('max_propagation_s').value)
        self.odom_hist = deque(maxlen=200)   # (t, x, y, yaw) of the EKF in its odom frame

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

        self.get_logger().info(
            f'pose source: {pose_topic}, propagate with EKF: {self.propagate}')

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

    # _stamp 함수는 yoo 담당
    @staticmethod
    def _stamp(stamp) -> float:
        return stamp.sec + stamp.nanosec * 1e-9

    # _yaw 함수는 yoo 담당
    @staticmethod
    def _yaw(q) -> float:
        return euler_from_quaternion([q.x, q.y, q.z, q.w])[2]

    # _odom_at 함수는 yoo 담당
    def _odom_at(self, t: float):
        """EKF pose (x, y, yaw) at time t, interpolated from the history. None if not covered."""
        h = self.odom_hist
        if len(h) < 2 or t < h[0][0] or t > h[-1][0]:
            return None
        for i in range(len(h) - 1, 0, -1):
            if h[i - 1][0] <= t:
                a, b = h[i - 1], h[i]
                break
        dt = b[0] - a[0]
        u = 0.0 if dt <= 1e-9 else (t - a[0]) / dt
        dyaw = math.atan2(math.sin(b[3] - a[3]), math.cos(b[3] - a[3]))
        return (a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2]), a[3] + u * dyaw)

    # _propagated_pose 함수는 yoo 담당
    def _propagated_pose(self, pose_msg: PoseStamped, now):
        """PF pose moved by the EKF motion between its stamp and `now` (x, y, yaw)."""
        p = pose_msg.pose.position
        yaw_pf = self._yaw(pose_msg.pose.orientation)
        if not self.propagate:
            return p.x, p.y, yaw_pf, False
        t_pf = self._stamp(pose_msg.header.stamp)
        then = self._odom_at(t_pf)
        if then is None or now[0] - t_pf > self.max_prop:
            self.get_logger().warn(
                f'cannot propagate PF pose (age {now[0] - t_pf:.3f} s); using it as is',
                throttle_duration_sec=2.0)
            return p.x, p.y, yaw_pf, False
        # motion since t_pf, expressed in the car frame at t_pf
        c, s = math.cos(then[2]), math.sin(then[2])
        dx, dy = now[1] - then[0], now[2] - then[1]
        fx, fy = c * dx + s * dy, -s * dx + c * dy
        dyaw = math.atan2(math.sin(now[3] - then[2]), math.cos(now[3] - then[2]))
        cp, sp = math.cos(yaw_pf), math.sin(yaw_pf)
        yaw = yaw_pf + dyaw
        return (p.x + cp * fx - sp * fy, p.y + sp * fx + cp * fy,
                math.atan2(math.sin(yaw), math.cos(yaw)), True)

    # odom_callback 함수는 yoo 담당
    def odom_callback(self, odom_msg: Odometry):
        o = odom_msg.pose.pose
        now = (self._stamp(odom_msg.header.stamp), o.position.x, o.position.y,
               self._yaw(o.orientation))
        if not self.odom_hist or now[0] > self.odom_hist[-1][0]:
            self.odom_hist.append(now)

        # ---------- pose 준비 ----------
        if self.latest_pose is None or not self.has_global_trajectory:
            return

        pose_msg = self.latest_pose
        x, y, theta, propagated = self._propagated_pose(pose_msg, now)
        out_pose = Pose()
        out_pose.position.x = x
        out_pose.position.y = y
        qx, qy, qz, qw = quaternion_from_euler(0.0, 0.0, theta)
        out_pose.orientation.x, out_pose.orientation.y = qx, qy
        out_pose.orientation.z, out_pose.orientation.w = qz, qw
        header = Header()
        header.frame_id = pose_msg.header.frame_id or 'map'
        # propagated: the pose describes the car at the EKF stamp
        header.stamp = odom_msg.header.stamp if propagated else pose_msg.header.stamp
        pose = out_pose.position
        quat = out_pose.orientation

        # ---------- velocity 준비 (EKF 속도) ----------
        vel = odom_msg.twist.twist  # linear + angular 모두 포함됨

        # ---------- 최종 카테시안 상태 퍼블리시 ----------
        # /car_state/pose
        carstate_pose = PoseStamped()
        carstate_pose.header = header                    # frame_id="map"
        carstate_pose.pose = out_pose
        self.state_pose_pub.publish(carstate_pose)

        # /car_state/odom  (Pose=PF, Twist=EKF)
        carstate_odom = Odometry()
        carstate_odom.header = header
        carstate_odom.child_frame_id = 'base_link'
        carstate_odom.pose.pose = out_pose
        carstate_odom.twist.twist = vel
        self.state_odom_pub.publish(carstate_odom)

        # ---------- Frenet 변환 ----------
        fr_pos = self.converter.get_frenet([pose.x], [pose.y])
        fr_vel = self.converter.get_frenet_velocities(vel.linear.x, vel.linear.y, theta)

        # ---------- Frenet Odometry 메시지 ----------
        fr_odom = Odometry()
        fr_odom.header = header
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
        fr_pose.header = header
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