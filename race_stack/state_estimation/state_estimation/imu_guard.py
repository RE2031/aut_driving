"""EKF 앞단 IMU 가속도 보호 노드.

f1tenth_gym 브리지는 가속도를 (속도 차 / 벽시계 간격) 으로 계산하고 공분산 0 으로 낸다.
시뮬이 잠깐 멈췄다가 몰아서 진행하면 간격이 거의 0 이 되어 수백 m/s^2 가 한 번 나오고, EKF 는
이를 그대로 적분해 vx 가 4.6 -> 9.2 m/s 로 뛰었다. 브리지는 그 속도로 8 m/s 를 명령했고 차가
실제로 가속해 트랙을 가로질렀다 (b23 seed 5). 실제 차의 IMU 충격 잡음에도 같은 위험이 있으므로,
차가 낼 수 있는 가속도(accel_max)로 잘라서 다시 낸다. 그 밖의 필드는 그대로 둔다.
"""
import math

import rclpy
import rclpy.executors
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Imu


class ImuGuard(Node):
    def __init__(self):
        super().__init__('imu_guard')
        self.declare_parameter('in_topic', '/vesc/sensors/imu/raw')
        self.declare_parameter('out_topic', '/vesc/sensors/imu/guarded')
        self.declare_parameter('accel_max', 12.0)   # [m/s^2] 선형 가속도 x, y 한계 (시뮬 차 한계 ~9.5, 10 s 에 13 번 15 초과·최대 37)
        self.declare_parameter('gyro_max', 15.0)    # [rad/s] 요레이트 한계
        self.accel_max = float(self.get_parameter('accel_max').value)
        self.gyro_max = float(self.get_parameter('gyro_max').value)
        self.n_clipped = 0
        self.pub = self.create_publisher(Imu, self.get_parameter('out_topic').value, 20)
        self.create_subscription(Imu, self.get_parameter('in_topic').value, self.cb, qos_profile_sensor_data)

    def _clip(self, v: float, lim: float) -> float:
        if not math.isfinite(v):
            self.n_clipped += 1
            return 0.0
        if abs(v) > lim:
            self.n_clipped += 1
            return math.copysign(lim, v)
        return v

    def cb(self, msg: Imu):
        a = msg.linear_acceleration
        a.x = self._clip(a.x, self.accel_max)
        a.y = self._clip(a.y, self.accel_max)
        msg.angular_velocity.z = self._clip(msg.angular_velocity.z, self.gyro_max)
        self.pub.publish(msg)
        if self.n_clipped and self.n_clipped % 50 == 1:
            self.get_logger().warn(f'IMU 값 {self.n_clipped} 회 잘라냄 (가속도 한계 {self.accel_max} m/s^2)',
                                   throttle_duration_sec=5.0)


def main(args=None):
    rclpy.init(args=args)
    node = ImuGuard()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
