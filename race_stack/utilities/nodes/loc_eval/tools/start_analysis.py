"""How does the car leave the start? (development only, uses GT)

For each run dir given, reads its bag (BAG=1) and prints the first seconds after the car
starts moving: true position relative to the raceline, heading error, speed, steering
command and the distance from the car's corners to the nearest map wall. Then one
summary line per run: closest wall approach, peak lateral offset, peak yaw rate, whether
the scorer logged a collision and when.

usage (in the container):
    source /opt/ros/humble/setup.bash
    python3 start_analysis.py /tmp/trials/start/gt_1 /tmp/trials/start/gt_2 [--seconds 4] [--trace]
"""
import glob
import json
import math
import os
import sys

import numpy as np
import rosbag2_py
import yaml
from PIL import Image
from rclpy.serialization import deserialize_message
from rosidl_runtime_py.utilities import get_message
from scipy.ndimage import distance_transform_edt

MAP_DIR = '/home/misys/forza_ws/race_stack/stack_master/maps/berlin/'
CAR_L, CAR_W = 0.58, 0.31     # footprint used by the race manager (car_width 0.31)

info = yaml.safe_load(open(MAP_DIR + 'berlin.yaml'))
img = np.asarray(Image.open(MAP_DIR + info['image']).convert('L')) / 255.0
occ = (1 - img) >= info['occupied_thresh']
WD = distance_transform_edt(~occ) * info['resolution']
RES = info['resolution']
OX, OY = info['origin'][:2]
W = json.load(open(MAP_DIR + 'global_waypoints.json'))['global_traj_wpnts_iqp']['wpnts']
RL = np.array([[p['x_m'], p['y_m']] for p in W])
T = np.roll(RL, -1, axis=0) - RL
TAN = T / np.linalg.norm(T, axis=1)[:, None]
NRM = np.stack([-TAN[:, 1], TAN[:, 0]], axis=1)


def wall_dist(P):
    c = np.clip(np.floor((P[:, 0] - OX) / RES).astype(int), 0, WD.shape[1] - 1)
    r = np.clip(WD.shape[0] - 1 - np.floor((P[:, 1] - OY) / RES).astype(int), 0, WD.shape[0] - 1)
    return WD[r, c]


def read(uri):
    rd = rosbag2_py.SequentialReader()
    rd.open(rosbag2_py.StorageOptions(uri=uri, storage_id='sqlite3'),
            rosbag2_py.ConverterOptions('', ''))
    types = {t.name: t.type for t in rd.get_all_topics_and_types()}
    gt, drv = [], []
    while rd.has_next():
        topic, data, t = rd.read_next()
        if topic not in ('/car_state/odom_GT', '/drive'):
            continue
        m = deserialize_message(data, get_message(types[topic]))
        if topic == '/drive':
            drv.append((t * 1e-9, m.drive.steering_angle, m.drive.speed))
        else:
            q = m.pose.pose.orientation
            yaw = math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))
            tw = m.twist.twist
            gt.append((t * 1e-9, m.pose.pose.position.x, m.pose.pose.position.y, yaw,
                       math.hypot(tw.linear.x, tw.linear.y), tw.angular.z))
    return np.array(gt), np.array(drv)


def corners(x, y, yaw):
    c, s = math.cos(yaw), math.sin(yaw)
    pts = []
    for fx in (0.5 * CAR_L, -0.5 * CAR_L):     # body centred on the pose (approximation)
        for fy in (0.5 * CAR_W, -0.5 * CAR_W):
            pts.append((x + c * fx - s * fy, y + s * fx + c * fy))
    return np.array(pts)


def main():
    secs = float(sys.argv[sys.argv.index('--seconds') + 1]) if '--seconds' in sys.argv else 4.0
    trace = '--trace' in sys.argv
    runs = [a for a in sys.argv[1:] if os.path.isdir(a)]
    for d in runs:
        G, D = read(os.path.join(d, 'bag'))
        if G.size == 0:
            print(f'{d}: no GT in bag'); continue
        mv = np.flatnonzero(G[:, 4] > 0.2)
        if mv.size == 0:
            print(f'{d}: car never moved'); continue
        t0 = G[mv[0], 0]
        sel = (G[:, 0] >= t0 - 0.2) & (G[:, 0] <= t0 + secs)
        g = G[sel]
        rows = []
        for t, x, y, yaw, v, r in g:
            i = int(np.argmin(np.sum((RL - (x, y)) ** 2, axis=1)))
            dlat = float(np.dot((x - RL[i, 0], y - RL[i, 1]), NRM[i]))
            herr = math.degrees(math.atan2(math.sin(yaw - math.atan2(TAN[i, 1], TAN[i, 0])),
                                           math.cos(yaw - math.atan2(TAN[i, 1], TAN[i, 0]))))
            wd = float(np.min(wall_dist(corners(x, y, yaw))))
            k = np.searchsorted(D[:, 0], t) - 1 if D.size else -1
            st, sp = (D[k, 1], D[k, 2]) if k >= 0 else (float('nan'), float('nan'))
            rows.append((t - t0, dlat, herr, v, r, st, sp, wd))
        R = np.array(rows)
        race = None
        f = sorted(glob.glob(os.path.join(d, 'race_result_*.json')))
        if f:
            race = json.load(open(f[-1]))
        ev = (race or {}).get('collision_events') or []
        first = ev[0] if ev else None
        crash = f"COLLISION {first['kind']} at t={first['t']:.1f}s ({first['x']:.2f},{first['y']:.2f})" if first else 'no collision'
        print(f"{os.path.basename(d):10s} closest wall {np.min(R[:, 7]):.2f} m at t={R[np.argmin(R[:, 7]), 0]:.2f}s | "
              f"lateral offset start {R[0, 1]:+.2f} peak {R[np.argmax(np.abs(R[:, 1])), 1]:+.2f} m | "
              f"heading err start {R[0, 2]:+.0f} deg | peak yaw rate {np.max(np.abs(R[:, 4])):.2f} rad/s | "
              f"steer at full lock {100 * np.mean(np.abs(R[:, 5]) > 0.41):.0f}% | {crash}")
        if trace:
            print('    t[s]  d_lat  head  v     steer  v_cmd  wall')
            for row in R[::10]:
                print('    %5.2f %+5.2f %+5.0f %4.1f  %+5.2f  %5.2f  %4.2f' % (row[0], row[1], row[2], row[3], row[5], row[6], row[7]))


if __name__ == '__main__':
    main()
