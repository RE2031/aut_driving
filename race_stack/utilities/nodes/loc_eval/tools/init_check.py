"""How good was the PF's AUTO INIT? Compare the pose it found with GT. (development only)

For replay runs made with NO_INIT=1 START=<s> ... auto_init:=true, reads the AUTO INIT line
from pf.log and the GT pose at the playback start from the bag.

usage (in the container):
    source /opt/ros/humble/setup.bash
    python3 init_check.py BAG RUN_DIR [RUN_DIR ...]
"""
import json
import math
import os
import re
import sys

import numpy as np
import rosbag2_py
from nav_msgs.msg import Odometry
from rclpy.serialization import deserialize_message

LIDAR_X = 0.27


def gt_track(bag):
    rd = rosbag2_py.SequentialReader()
    rd.open(rosbag2_py.StorageOptions(uri=bag, storage_id='sqlite3'), rosbag2_py.ConverterOptions('', ''))
    G, t_first = [], None
    while rd.has_next():
        tp, d, t = rd.read_next()
        if t_first is None:
            t_first = t * 1e-9
        if tp == '/car_state/odom_GT':
            m = deserialize_message(d, Odometry)
            p, q = m.pose.pose.position, m.pose.pose.orientation
            G.append((t * 1e-9, p.x, p.y, math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)),
                      m.twist.twist.linear.x))
    return np.array(G), t_first


def main():
    bag, runs = sys.argv[1], sys.argv[2:]
    G, t_first = gt_track(bag)   # columns: receive time, x, y, yaw, v
    good = 0
    for d in runs:
        meta = json.load(open(os.path.join(d, 'meta.json')))
        log = open(os.path.join(d, 'pf.log')).read()
        m = re.search(r'in ([\d.]+) s -> laser pose \(([-\d.]+), ([-\d.]+), (\d+) deg\); best vs 2nd hypothesis likelihood 10\^([-\d.inf]+)', log)
        if not m:
            print(f'{os.path.basename(d)}: no AUTO INIT line'); continue
        secs, lx, ly, lh, ratio = float(m.group(1)), float(m.group(2)), float(m.group(3)), math.radians(float(m.group(4))), m.group(5)
        ms = re.search(r'scan stamp ([\d.]+)', log)
        # GT at the stamp of the scan the PF actually used (bag receive time ~ header stamp)
        t_ref = float(ms.group(1)) if ms else t_first + float(meta.get('start', 0))
        k = int(np.argmin(np.abs(G[:, 0] - t_ref)))
        gx, gy, gh, gv = G[k, 1:]
        tx, ty = gx + LIDAR_X * math.cos(gh), gy + LIDAR_X * math.sin(gh)
        e = math.hypot(lx - tx, ly - ty)
        dh = math.degrees(math.atan2(math.sin(lh - gh), math.cos(lh - gh)))
        ok = e < 0.5 and abs(dh) < 10
        good += ok
        print(f"{os.path.basename(d):8s} t={float(meta.get('start', 0)):4.0f}s v={gv:4.1f} m/s | GT laser ({tx:6.2f},{ty:6.2f},{math.degrees(gh):4.0f}) "
              f"| found ({lx:6.2f},{ly:6.2f},{math.degrees(lh):4.0f}) | error {e:4.2f} m {dh:+4.0f} deg | "
              f"2nd hyp 10^-{ratio} | {secs:.1f} s | {'OK' if ok else 'WRONG'}")
    print(f'{good}/{len(runs)} within 0.5 m and 10 deg')


if __name__ == '__main__':
    main()
