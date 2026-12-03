"""Rehearse demo-day sensor noise. DEVELOPMENT ONLY.

On evaluation day the odometry and IMU topics get noise of an undisclosed size. The
simulator may not be modified, so this node republishes noisy copies of the two inputs the
EKF uses. The race stack's own launch files are NOT changed for this: the test script
(tools/run_trial.sh, NOISE=<level>) stops the stack's EKF and starts a test-only EKF with
the same ekf_sim.yaml whose two input topics are overridden to the noisy copies:

    /car_state/odom_GT        -> /noisy/odom   (twist only is used by the EKF)
    /vesc/sensors/imu/raw     -> /noisy/imu    (yaw orientation + yaw rate are used)

Noise model, per message (all Gaussian, standard deviations are parameters):
  odom  vx += N(0, vx_std) + vx * N(0, vx_scale_std)   (white + per-run speed scale error)
        vy += N(0, vy_std)
        wz += N(0, wz_std)
  imu   yaw  += N(0, yaw_std)
        wz   += N(0, gyro_std) + bias, bias does a random walk N(0, gyro_bias_walk * sqrt(dt))
The scale error is drawn once per run (a mis-calibrated wheel speed is a constant gain).

`level` picks a preset (low / medium / high); explicit parameters override it.
Seeded (seed >= 0) so a noisy run can be repeated.
"""
import math

import numpy as np
import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Imu

PRESETS = {
    #           vx    vx_scale  vy    wz    yaw   gyro  gyro_bias_walk
    'off':    (0.0,   0.0,     0.0,  0.0,  0.0,  0.0,  0.0),
    'low':    (0.05,  0.01,    0.02, 0.02, 0.01, 0.02, 0.005),
    'medium': (0.10,  0.03,    0.05, 0.05, 0.02, 0.05, 0.01),
    'high':   (0.25,  0.05,    0.10, 0.10, 0.05, 0.10, 0.02),
}
KEYS = ('vx_std', 'vx_scale_std', 'vy_std', 'wz_std', 'yaw_std', 'gyro_std', 'gyro_bias_walk')


class NoiseInjector(Node):
    def __init__(self):
        super().__init__('noise_injector')
        self.declare_parameter('level', 'medium')
        self.declare_parameter('seed', 0)
        level = str(self.get_parameter('level').value)
        if level not in PRESETS:
            raise RuntimeError(f'unknown level {level!r}, use one of {list(PRESETS)}')
        for k, v in zip(KEYS, PRESETS[level]):
            self.declare_parameter(k, -1.0)
            val = float(self.get_parameter(k).value)
            setattr(self, k, v if val < 0.0 else val)
        seed = int(self.get_parameter('seed').value)
        self.rng = np.random.default_rng(seed if seed >= 0 else None)
        self.vx_scale = 1.0 + self.rng.normal(0.0, self.vx_scale_std)
        self.gyro_bias = 0.0
        self.last_imu_t = None

        qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.RELIABLE)
        self.odom_pub = self.create_publisher(Odometry, '/noisy/odom', qos)
        self.imu_pub = self.create_publisher(Imu, '/noisy/imu', qos)
        self.create_subscription(Odometry, '/car_state/odom_GT', self.odom_cb, qos)
        self.create_subscription(Imu, '/vesc/sensors/imu/raw', self.imu_cb, qos)
        self.get_logger().info(
            f'level {level}: ' + ', '.join(f'{k} {getattr(self, k):g}' for k in KEYS)
            + f' | speed scale this run {self.vx_scale:.3f}')

    def odom_cb(self, m):
        n = self.rng.normal
        tw = m.twist.twist
        tw.linear.x = tw.linear.x * self.vx_scale + (n(0.0, self.vx_std) if self.vx_std else 0.0)
        if self.vy_std:
            tw.linear.y += n(0.0, self.vy_std)
        if self.wz_std:
            tw.angular.z += n(0.0, self.wz_std)
        # the pose in this message is ground truth: blank it so nothing can use it by mistake
        m.pose.pose.position.x = m.pose.pose.position.y = 0.0
        m.pose.pose.orientation.x = m.pose.pose.orientation.y = m.pose.pose.orientation.z = 0.0
        m.pose.pose.orientation.w = 1.0
        self.odom_pub.publish(m)

    def imu_cb(self, m):
        t = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        dt = 0.0 if self.last_imu_t is None else max(t - self.last_imu_t, 0.0)
        self.last_imu_t = t
        n = self.rng.normal
        if self.gyro_bias_walk and dt > 0.0:
            self.gyro_bias += n(0.0, self.gyro_bias_walk * math.sqrt(dt))
        m.angular_velocity.z += self.gyro_bias + (n(0.0, self.gyro_std) if self.gyro_std else 0.0)
        if self.yaw_std:
            q = m.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            yaw += n(0.0, self.yaw_std)
            q.x = q.y = 0.0
            q.z, q.w = math.sin(0.5 * yaw), math.cos(0.5 * yaw)
        self.imu_pub.publish(m)


def main(args=None):
    rclpy.init(args=args)
    node = NoiseInjector()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception:  # noqa: BLE001 - Ctrl-C can land mid-wait
        if rclpy.ok():
            raise
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
