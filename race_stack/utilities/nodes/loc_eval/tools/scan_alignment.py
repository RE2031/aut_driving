"""Offline check: are /scan stamps honest?

Reads a rosbag2 (sqlite3) holding /scan and /car_state/odom_GT, projects every scan into
the map with the GT pose at (scan stamp + offset), and counts points that land more than
0.12 m from any wall of the static map (TSPC's map_wall_margin). The offset with the
fewest stray points is where the scan data really belongs in time.

Development only (uses ground truth). Run inside the container:
    source /opt/ros/humble/setup.bash
    python3 scan_alignment.py /tmp/trials/bag_gt0/bag
"""
import math
import sys

import numpy as np
import rosbag2_py
import yaml
from PIL import Image
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.ndimage import distance_transform_edt

MAP_DIR = '/home/misys/forza_ws/race_stack/stack_master/maps/berlin/'
WALL_MARGIN = 0.12
LIDAR_X = 0.27

info = yaml.safe_load(open(MAP_DIR + 'berlin.yaml'))
img = np.asarray(Image.open(MAP_DIR + info['image']).convert('L')) / 255.0
occ = (1 - img) >= info['occupied_thresh']
wall_dist = distance_transform_edt(~occ) * info['resolution']
res = info['resolution']
ox, oy = info['origin'][:2]


def dist_to_wall(P):
    c = np.clip(np.floor((P[:, 0] - ox) / res).astype(int), 0, wall_dist.shape[1] - 1)
    r = np.clip(wall_dist.shape[0] - 1 - np.floor((P[:, 1] - oy) / res).astype(int),
                0, wall_dist.shape[0] - 1)
    return wall_dist[r, c]


def read(uri):
    rd = rosbag2_py.SequentialReader()
    rd.open(rosbag2_py.StorageOptions(uri=uri, storage_id='sqlite3'),
            rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in rd.get_all_topics_and_types()}
    scans, gt = [], []
    while rd.has_next():
        topic, data, _ = rd.read_next()
        if topic not in ('/scan', '/car_state/odom_GT'):
            continue
        m = deserialize_message(data, get_message(types[topic]))
        st = m.header.stamp.sec + m.header.stamp.nanosec * 1e-9
        if topic == '/scan':
            scans.append((st, np.array(m.ranges), m.angle_min, m.angle_increment))
        elif topic == '/car_state/odom_GT':
            q = m.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            tw = m.twist.twist
            gt.append((st, m.pose.pose.position.x, m.pose.pose.position.y, yaw,
                       math.hypot(tw.linear.x, tw.linear.y), tw.angular.z))
    G = np.array(gt)
    G[:, 3] = np.unwrap(G[:, 3])
    _, idx = np.unique(G[::-1, 0], return_index=True)   # drop duplicate stamps
    return scans, G[::-1][idx]


def stray_fraction(G, scan, offset):
    st, r, a0, da = scan
    a = a0 + np.arange(r.size) * da
    ok = np.isfinite(r) & (r < 8.0) & (r > 0.1)
    r, a = r[ok], a[ok]
    t = st + offset
    x, y, th = (np.interp(t, G[:, 0], G[:, i]) for i in (1, 2, 3))
    lx, ly = r * np.cos(a) + LIDAR_X, r * np.sin(a)
    P = np.stack([x + np.cos(th) * lx - np.sin(th) * ly, y + np.sin(th) * lx + np.cos(th) * ly], 1)
    return float(np.mean(dist_to_wall(P) > WALL_MARGIN))


def main():
    scans, G = read(sys.argv[1])
    moving = [s for s in scans if np.interp(s[0], G[:, 0], G[:, 4]) > 0.5][:500]
    ss = np.array([s[0] for s in scans])
    print(f'{len(scans)} scans, duplicate stamps {np.sum(np.diff(ss) <= 1e-6)}, '
          f'peak yaw rate {np.max(np.abs(G[:, 5])):.2f} rad/s')
    for off in (-0.04, -0.02, -0.01, 0.0, 0.01, 0.02, 0.04):
        f = [stray_fraction(G, s, off) for s in moving]
        print(f'offset {off:+.2f} s: stray points mean {100 * np.mean(f):.2f}%  worst scan {100 * max(f):.1f}%')
    offs = np.arange(-0.03, 0.031, 0.005)
    bad = [(s, stray_fraction(G, s, 0.0)) for s in moving]
    bad = [(s, b) for s, b in bad if b > 0.03]
    print(f'{len(bad)} of {len(moving)} moving scans have >3% stray points at their own stamp')
    for s, b in bad:
        best = offs[int(np.argmin([stray_fraction(G, s, o) for o in offs]))]
        w = np.interp(s[0], G[:, 0], G[:, 5])
        print(f'  stray {100 * b:.1f}%  best offset {best:+.3f} s  yaw rate {w:+.2f} rad/s')


if __name__ == '__main__':
    main()
