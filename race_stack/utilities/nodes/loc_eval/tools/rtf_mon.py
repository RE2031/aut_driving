# Real-time factor of the simulator: how far the car really moved per wall second,
# divided by the speed the simulator reports. 1.0 = physics keeps up with the clock.
import math, time, json, sys, rclpy
from rclpy.node import Node
from nav_msgs.msg import Odometry
from ackermann_msgs.msg import AckermannDriveStamped
class M(Node):
    def __init__(s, out):
        super().__init__('rtf_mon'); s.out = out; s.h = []; s.drv = []; s.res = []
        s.create_subscription(Odometry, '/car_state/odom_GT', s.cb, 100)
        s.create_subscription(AckermannDriveStamped, '/drive', lambda m: s.drv.append(time.time()), 100)
        s.create_timer(1.0, s.tick)
    def cb(s, m):
        p = m.pose.pose.position; v = m.twist.twist.linear
        s.h.append((time.time(), p.x, p.y, math.hypot(v.x, v.y)))
    def tick(s):
        h = [r for r in s.h if r[0] > time.time() - 1.0]; s.h = h
        d = [r for r in s.drv if r > time.time() - 1.0]; s.drv = d
        if len(h) < 10: return
        dist = sum(math.hypot(b[1]-a[1], b[2]-a[2]) for a, b in zip(h, h[1:]))
        vmean = sum(r[3] for r in h) / len(h); span = h[-1][0] - h[0][0]
        if vmean > 1.0:
            s.res.append({'t': time.time(), 'rtf': dist / span / vmean, 'v': vmean, 'drive_hz': len(d), 'gt_hz': len(h)})
            json.dump(s.res, open(s.out, 'w'))
rclpy.init(); n = M(sys.argv[1])
try: rclpy.spin(n)
except Exception: pass
