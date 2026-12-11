"""
Speed estimate without /car_state/odom_GT.

The simulator has no wheel-speed topic, and ekf_sim.yaml takes vx from /car_state/odom_GT,
which is ground truth. This node replaces that EKF (launch argument speed_source:=model) and
publishes the same topic, /early_fusion/odom, from what the car itself knows:

  1. our own speed command (/drive) through a first-order speed response of the car,
     dv/dt = k * (command - v), with separate k for speeding up and braking
  2. yaw rate from the IMU
  3. a slow correction from the particle filter: the distance between two PF poses
     correction_window seconds apart must match the distance the model drove

k is identified from recorded drives (command in, speed out), not tuned per track section.
The pose in the output is dead reckoning in the odom frame, starting at (0, 0, 0).
"""
import math
from collections import deque

import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PoseStamped, PoseWithCovarianceStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


def stamp_s(msg):
    return msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9


class SpeedModel:
    """The estimator itself, without ROS (the offline replay tools can use it directly)."""

    def __init__(self, k_accel, k_brake, max_accel, gain, window, max_error,
                 stuck_speed, stuck_time, stuck_gain):
        self.k_accel, self.k_brake, self.max_accel = k_accel, k_brake, max_accel
        self.gain, self.window, self.max_error = gain, window, max_error
        self.stuck_speed, self.stuck_time, self.stuck_gain = stuck_speed, stuck_time, stuck_gain
        self.command = 0.0
        self.x = self.y = self.yaw = 0.0
        self.reset()

    def reset(self):
        """Car standing still (start, or the car was put somewhere else)."""
        self.v = 0.0
        self.t = None
        self.dist = 0.0
        self.turned = 0.0
        self.hist = deque(maxlen=100)    # (t, distance driven, angle turned), about 1 s
        self.pf = deque()                # (t, x, y) over the correction window
        self.still_since = None

    def step(self, t, yaw_rate):
        """Advance to IMU time t. False if the stamp is not newer (the simulator repeats some)."""
        if self.t is None:
            self.t = t
            return False
        if t <= self.t:
            return False
        dt = min(t - self.t, 0.1)
        self.t = t
        e = self.command - self.v
        a = (self.k_accel if e > 0.0 else self.k_brake) * e
        a = max(-self.max_accel, min(self.max_accel, a))
        self.v = max(self.v + a * dt, 0.0)
        mid = self.yaw + 0.5 * yaw_rate * dt
        self.x += self.v * math.cos(mid) * dt
        self.y += self.v * math.sin(mid) * dt
        self.yaw = math.atan2(math.sin(self.yaw + yaw_rate * dt), math.cos(self.yaw + yaw_rate * dt))
        self.dist += self.v * dt
        self.turned += yaw_rate * dt
        self.hist.append((t, self.dist, self.turned))
        return True

    def driven_at(self, t):
        """(distance, angle) at time t, interpolated; None if the history does not cover t."""
        h = self.hist
        if len(h) < 2 or t < h[0][0] or t > h[-1][0] + 0.03:
            return None
        for i in range(len(h) - 1, 0, -1):
            if h[i - 1][0] <= t:
                a, b = h[i - 1], h[i]
                break
        u = min((t - a[0]) / (b[0] - a[0]), 1.0)
        return a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2])

    def correct(self, t, x, y):
        """Pull the speed towards what the PF positions say."""
        if self.pf and t <= self.pf[-1][0]:
            return
        self.pf.append((t, x, y))
        while len(self.pf) > 2 and self.pf[1][0] < t - self.window:
            self.pf.popleft()
        t0, x0, y0 = self.pf[0]
        span = t - t0
        if not 0.5 * self.window <= span <= 2.0 * self.window:
            return
        a, b = self.driven_at(t0), self.driven_at(t)
        if a is None or b is None:
            return
        half = 0.5 * abs(b[1] - a[1])
        chord = math.hypot(x - x0, y - y0)
        arc = chord * half / math.sin(half) if 1e-3 < half < 1.5 else chord
        measured = arc / span
        # The car stands against something although we command speed: the model alone would keep
        # driving. Only "the PF stands still" counts as stuck, not a large error: when the computer
        # is slow the simulator falls behind the wall clock and the PF moves slower than the model.
        if measured > self.stuck_speed:
            self.still_since = None
        elif self.still_since is None and self.v > 2.0 * self.stuck_speed:
            self.still_since = t
        if self.still_since is not None and t - self.still_since > self.stuck_time:
            # towards the measured speed itself; the window error lags and would overshoot
            self.v += self.stuck_gain * (measured - self.v)
            return
        error = (arc - (b[0] - a[0])) / span
        self.v = max(self.v + self.gain * max(-self.max_error, min(self.max_error, error)), 0.0)


class SpeedEstimator(Node):
    def __init__(self):
        super().__init__('speed_estimator')
        dp = self.declare_parameter
        dp('drive_topic', '/drive')
        dp('imu_topic', '/vesc/sensors/imu/raw')
        dp('pose_topic', '/pf/viz/inferred_pose')
        dp('publish_rate', 50.0)
        names = {'k_accel': 4.3, 'k_brake': 14.4, 'max_accel': 9.51, 'correction_gain': 0.05,
                 'correction_window': 0.2, 'correction_max_error': 2.0,
                 'stuck_speed': 0.4, 'stuck_time': 0.3, 'stuck_gain': 0.5}
        for k, v in names.items():
            dp(k, v)

        def gp(k):
            return self.get_parameter(k).value

        self.model = SpeedModel(*[float(gp(k)) for k in names])
        self.period = 1.0 / float(gp('publish_rate'))
        self.next_pub = 0.0
        self.rates = []

        self.pub = self.create_publisher(Odometry, '/early_fusion/odom', 10)
        self.create_subscription(AckermannDriveStamped, gp('drive_topic'), self.drive_cb, 1)
        self.create_subscription(Imu, gp('imu_topic'), self.imu_cb, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, gp('pose_topic'), self.pose_cb, 1)
        # RViz "2D Pose Estimate" puts the simulator car down standing still
        self.create_subscription(PoseWithCovarianceStamped, '/initialpose',
                                 lambda _: self.model.reset(), 1)
        self.get_logger().info(
            f"speed from {gp('drive_topic')} + {gp('imu_topic')} + {gp('pose_topic')} (no odom_GT)")

    def drive_cb(self, msg):
        self.model.command = float(msg.drive.speed)

    def pose_cb(self, msg):
        self.model.correct(stamp_s(msg), msg.pose.position.x, msg.pose.position.y)

    def imu_cb(self, msg):
        t = stamp_s(msg)
        if not self.model.step(t, msg.angular_velocity.z):
            return
        self.rates.append(msg.angular_velocity.z)
        if t < self.next_pub - 0.005:      # IMU stamps are about 10 ms apart
            return
        self.next_pub = max(self.next_pub, t - self.period) + self.period
        m = self.model
        out = Odometry()
        out.header.stamp = msg.header.stamp
        out.header.frame_id = 'odom'
        out.child_frame_id = 'car_state/base_link'
        out.pose.pose.position.x = m.x
        out.pose.pose.position.y = m.y
        out.pose.pose.orientation.z = math.sin(0.5 * m.yaw)
        out.pose.pose.orientation.w = math.cos(0.5 * m.yaw)
        out.twist.twist.linear.x = m.v
        out.twist.twist.angular.z = sum(self.rates) / len(self.rates)
        self.rates.clear()
        self.pub.publish(out)


def main(args=None):
    rclpy.init(args=args)
    node = SpeedEstimator()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
