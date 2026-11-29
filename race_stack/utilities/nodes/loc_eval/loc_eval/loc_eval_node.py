"""Localisation scorer: how far is the pose the stack drives on from the simulator's truth?

DEVELOPMENT ONLY. Ground truth is read here purely to grade the estimate; nothing this
node publishes or computes goes back into the car.

Two errors are measured for every estimate, because they answer different questions:

  effective  estimate vs. ground truth at the moment the message ARRIVES.
             This is what the controller acts on, so it contains the filter's error AND
             every millisecond of latency (at 10 m/s, 20 ms = 0.2 m along the track).
  aligned    estimate vs. ground truth at the message's own STAMP.
             This is the filter's accuracy on its own, provided the stamp is honest.
             If aligned << effective, the problem is latency, not the filter.

Errors are split in the true car frame: lon (along heading) and lat (sideways). lat and
heading are what pushes LiDAR wall points into the track (TSPC wall filter margin is
0.12-0.15 m; 1 deg heading error moves a point 8 m ahead by 0.14 m).

Phantom obstacles: TSPC's obstacle points (/tspc_obstacles_marker) farther than
phantom_radius from every spawned obstacle (/sim/obstacles). Any phantom forces TSPC
into AVOID mode, which is the "slows down on an empty straight" symptom.

Phantoms are only counted while the car moves (a crashed car parked against a wall sees
the wall as an obstacle forever). Points within phantom_radius of the PREVIOUS layout's
obstacles shortly after the race manager re-draws them (every lap) are counted
separately as 'stale': the obstacle really vanished and TSPC's memory still holds it.

Detection: every spawned obstacle is followed along the raceline. When the car passes it,
the pass is scored by how far ahead (along the track) TSPC first had a point on it:
  detected  first seen >= late_distance ahead
  late      first seen, but closer than late_distance
  missed    never seen before the car passed it

All stamps in this stack are wall clock (the bridge publishes no /clock), so receive
time is time.time().
"""
import csv
import json
import math
import os
import time
from collections import deque
from datetime import datetime

import numpy as np
import rclpy
from ackermann_msgs.msg import AckermannDriveStamped
from geometry_msgs.msg import PoseArray, PoseStamped
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Int32
from visualization_msgs.msg import Marker


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def stamp_sec(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


class GtHistory:
    """Ground-truth poses, interpolated (or briefly extrapolated) to any time."""

    MAX_EXTRAP = 0.05

    def __init__(self, maxlen=400):
        self.h = deque(maxlen=maxlen)   # (t, x, y, yaw, v)

    def add(self, t, x, y, yaw, v):
        if self.h and t <= self.h[-1][0]:
            return
        self.h.append((t, x, y, yaw, v))

    def at(self, t):
        h = self.h
        if len(h) < 2 or t < h[0][0]:
            return None
        if t >= h[-1][0]:
            if t - h[-1][0] > self.MAX_EXTRAP:
                return None
            a, b = h[-2], h[-1]
        else:
            lo, hi = 0, len(h) - 1           # binary search: h[lo].t <= t < h[hi].t
            while hi - lo > 1:
                mid = (lo + hi) // 2
                if h[mid][0] <= t:
                    lo = mid
                else:
                    hi = mid
            a, b = h[lo], h[hi]
        dt = b[0] - a[0]
        if dt <= 1e-9:
            return b[1:]
        u = (t - a[0]) / dt
        return (a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2]),
                a[3] + u * wrap(b[3] - a[3]), b[4])


def pose_error(est, gt):
    """(pos, lon, lat, heading_deg) of est relative to gt, in the true car frame."""
    ex, ey, eyaw = est
    gx, gy, gyaw = gt[0], gt[1], gt[2]
    dx, dy = ex - gx, ey - gy
    c, s = math.cos(gyaw), math.sin(gyaw)
    lon = c * dx + s * dy
    lat = -s * dx + c * dy
    return math.hypot(dx, dy), lon, lat, math.degrees(wrap(eyaw - gyaw))


class Stats:
    """Rolling window + whole-run accumulator for one estimate stream."""

    FIELDS = ('pos_eff', 'lat_eff', 'lon_eff', 'head_eff',
              'pos_al', 'lat_al', 'head_al', 'age_ms')

    def __init__(self):
        self.win = {k: [] for k in self.FIELDS}
        self.lap = {k: [] for k in self.FIELDS}
        self.run = {k: [] for k in self.FIELDS}
        self.win_n = 0
        self.max_jump = 0.0
        self.lap_max_jump = 0.0
        self.last_est = None

    def add(self, row):
        for k in self.FIELDS:
            v = row.get(k)
            if v is None:
                continue
            self.win[k].append(v)
            self.lap[k].append(v)
            self.run[k].append(v)

    def note_jump(self, est, gt_moved):
        # How much the estimate moved beyond what the car really moved since last msg.
        if self.last_est is not None and gt_moved is not None:
            moved = math.hypot(est[0] - self.last_est[0], est[1] - self.last_est[1])
            j = abs(moved - gt_moved)
            self.max_jump = max(self.max_jump, j)
            self.lap_max_jump = max(self.lap_max_jump, j)
        self.last_est = est

    @staticmethod
    def summarise(d, n_time=None):
        out = {}
        for k, vals in d.items():
            if not vals:
                continue
            a = np.abs(np.asarray(vals))
            out[k] = {'mean': float(a.mean()), 'p95': float(np.percentile(a, 95)),
                      'max': float(a.max())}
        if d.get('lat_eff'):
            out['lat_eff_bias'] = float(np.mean(d['lat_eff']))
            out['head_eff_bias'] = float(np.mean(d['head_eff']))
        if n_time:
            out['hz'] = n_time
        return out


class LocEval(Node):
    def __init__(self):
        super().__init__('loc_eval')
        self.declare_parameter('gt_topic', '/car_state/odom_GT')
        self.declare_parameter('drive_topic', '/car_state/odom')         # what the stack drives on
        self.declare_parameter('pf_topic', '/pf/viz/inferred_pose')      # raw particle filter
        self.declare_parameter('obstacle_marker_topic', '/tspc_obstacles_marker')
        self.declare_parameter('phantom_radius', 0.45)
        self.declare_parameter('stale_window', 3.0)    # s after a re-draw that old obstacles count as stale
        self.declare_parameter('late_distance', 2.0)   # m ahead; seen later than this = late
        self.declare_parameter('report_period', 2.0)
        self.declare_parameter('min_speed', 0.5)   # ignore samples while parked
        self.declare_parameter('log_dir', 'loc_eval_logs')
        self.declare_parameter('tag', '')
        # raceline, to measure how far the TRUE car is from it (tracking / oscillation)
        self.declare_parameter('waypoints_file', '')
        self.declare_parameter('trajectory_key', 'global_traj_wpnts_iqp')

        self.phantom_radius = float(self.get_parameter('phantom_radius').value)
        self.min_speed = float(self.get_parameter('min_speed').value)
        self.tag = str(self.get_parameter('tag').value)

        self.gt = GtHistory()
        self.streams = {'drive': Stats(), 'pf': Stats()}
        self.last_gt_at_msg = {'drive': None, 'pf': None}
        self.obstacles = np.zeros((0, 2))
        self.prev_obstacles = np.zeros((0, 2))
        self.layout_t = 0.0
        self.stale_window = float(self.get_parameter('stale_window').value)
        self.late_distance = float(self.get_parameter('late_distance').value)
        self.ph = {f'{k}_{f}': 0 for k in ('win', 'lap', 'run')
                   for f in ('msgs', 'bad', 'stale', 'pts')}
        self.passes = []                       # active obstacle passes (see Detection above)
        self.det = {'lap': [], 'run': []}      # finished passes
        self.lap = None
        self.lap_summaries = []
        self.win_t0 = time.time()
        self.run_t0 = self.win_t0

        log_dir = os.path.expanduser(str(self.get_parameter('log_dir').value))
        os.makedirs(log_dir, exist_ok=True)
        name = datetime.now().strftime('%Y%m%d_%H%M%S') + (f'_{self.tag}' if self.tag else '')
        self.csv_path = os.path.join(log_dir, f'loc_eval_{name}.csv')
        self.json_path = os.path.join(log_dir, f'loc_eval_{name}.json')
        self.csv_file = open(self.csv_path, 'w', newline='')
        self.csv = csv.writer(self.csv_file)
        self.csv.writerow(['t', 'stream', 'lap', 'v_gt', 'pos_eff', 'lon_eff', 'lat_eff',
                           'head_eff_deg', 'pos_al', 'lat_al', 'head_al_deg', 'age_ms',
                           'phantom_pts'])
        self.last_phantom_pts = 0
        # where the phantoms are, for diagnosis (car pose from GT, point in map frame)
        self.ph_path = os.path.join(log_dir, f'loc_eval_{name}_phantoms.csv')
        self.ph_file = open(self.ph_path, 'w', newline='')
        self.ph_csv = csv.writer(self.ph_file)
        self.ph_csv.writerow(['t', 'car_x', 'car_y', 'car_yaw', 'px', 'py'])

        # steering / tracking quality (oscillation shows up here, not in pose error)
        self.raceline = None
        wf = str(self.get_parameter('waypoints_file').value)
        if wf and os.path.exists(wf):
            with open(wf) as f:
                w = json.load(f)[self.get_parameter('trajectory_key').value]['wpnts']
            self.raceline = np.array([[p['x_m'], p['y_m']] for p in w])
            t = np.roll(self.raceline, -1, axis=0) - self.raceline
            self.rl_nrm = np.stack([-t[:, 1], t[:, 0]], axis=1) / np.linalg.norm(t, axis=1)[:, None]
            seg = np.linalg.norm(t, axis=1)
            self.rl_s = np.concatenate(([0.0], np.cumsum(seg[:-1])))
            self.rl_len = float(np.sum(seg))
        self.ctl = {'win': [], 'lap': [], 'run': []}   # (t, steer, speed_cmd, d_true)
        self.d_true = float('nan')

        gt_topic = self.get_parameter('gt_topic').value
        self.create_subscription(Odometry, gt_topic, self.gt_cb, 50)
        self.create_subscription(Odometry, self.get_parameter('drive_topic').value,
                                 lambda m: self.est_cb('drive', m.header.stamp, m.pose.pose), 50)
        self.create_subscription(PoseStamped, self.get_parameter('pf_topic').value,
                                 lambda m: self.est_cb('pf', m.header.stamp, m.pose), 50)
        self.create_subscription(Marker, self.get_parameter('obstacle_marker_topic').value,
                                 self.marker_cb, 10)
        latched = rclpy.qos.QoSProfile(
            depth=1, durability=rclpy.qos.DurabilityPolicy.TRANSIENT_LOCAL)
        self.create_subscription(PoseArray, '/sim/obstacles', self.obstacles_cb, latched)
        self.create_subscription(Int32, '/sim/lap_count', self.lap_cb, 10)
        self.create_subscription(AckermannDriveStamped, '/drive', self.drive_cb, 50)
        self.create_timer(float(self.get_parameter('report_period').value), self.report)

        self.get_logger().info(f'scoring against {gt_topic}; log -> {self.csv_path}')

    # ---------------- callbacks ----------------
    def gt_cb(self, m):
        tw = m.twist.twist.linear
        x, y = m.pose.pose.position.x, m.pose.pose.position.y
        self.gt.add(stamp_sec(m.header.stamp), x, y,
                    yaw_of(m.pose.pose.orientation), math.hypot(tw.x, tw.y))
        if self.raceline is not None:
            i = int(np.argmin(np.sum((self.raceline - (x, y)) ** 2, axis=1)))
            self.d_true = float(np.dot((x, y) - self.raceline[i], self.rl_nrm[i]))

    def drive_cb(self, m):
        row = (time.time(), m.drive.steering_angle, m.drive.speed, self.d_true,
               self.gt.h[-1][4] if self.gt.h else 0.0)
        for k in self.ctl:
            self.ctl[k].append(row)

    @staticmethod
    def control_metrics(rows):
        """Oscillation metrics from /drive and the true raceline offset."""
        if len(rows) < 20:
            return None
        a = np.array(rows)
        t, st, v, d = a[:, 0], a[:, 1], a[:, 2], a[:, 3]
        moving = a[:, 4] > 0.5
        dt = np.diff(t)
        hz = 1.0 / np.median(dt) if dt.size else 0.0
        # high-pass steering: what is left after a 0.5 s moving average = wiggle
        n = max(int(round(0.5 * hz)), 3)
        if st.size > 2 * n:
            smooth = np.convolve(st, np.ones(n) / n, mode='same')
            wig = (st - smooth)[moving]
        else:   # too few samples for a 0.5 s window (e.g. a stalled controller)
            wig = np.zeros(0)
        # direction reversals of the steering rate per second (sign changes of d(steer))
        ds = np.diff(st)
        ds = ds[np.abs(ds) > 1e-3]
        rev = np.sum(np.diff(np.sign(ds)) != 0) / max(t[-1] - t[0], 1e-3)
        dm = d[moving & np.isfinite(d)]
        return {'drive_hz': float(hz),
                'gap_ms_p99': float(np.percentile(dt, 99) * 1e3) if dt.size else None,
                'steer_wiggle_rms_deg': float(np.degrees(np.sqrt(np.mean(wig ** 2)))) if wig.size else None,
                'steer_reversals_per_s': float(rev),
                'd_true_rms': float(np.sqrt(np.mean(dm ** 2))) if dm.size else None,
                'd_true_max': float(np.max(np.abs(dm))) if dm.size else None}

    def est_cb(self, name, stamp, pose):
        t_recv = time.time()
        gt_now = self.gt.at(t_recv)
        if gt_now is None:
            gt_now = self.gt.h[-1][1:] if self.gt.h else None
        if gt_now is None:
            return
        est = (pose.position.x, pose.position.y, yaw_of(pose.orientation))
        st = self.streams[name]

        prev = self.last_gt_at_msg[name]
        gt_moved = math.hypot(gt_now[0] - prev[0], gt_now[1] - prev[1]) if prev else None
        self.last_gt_at_msg[name] = gt_now
        st.note_jump(est, gt_moved)
        st.win_n += 1   # rate counts every message, parked or not
        if gt_now[3] < self.min_speed:
            return

        pos_e, lon_e, lat_e, head_e = pose_error(est, gt_now)
        t_st = stamp_sec(stamp)
        row = {'pos_eff': pos_e, 'lat_eff': lat_e, 'lon_eff': lon_e, 'head_eff': head_e}
        gt_st = self.gt.at(t_st) if t_st > 0.0 else None
        if gt_st is not None:
            pos_a, _, lat_a, head_a = pose_error(est, gt_st)
            row.update(pos_al=pos_a, lat_al=lat_a, head_al=head_a)
        if t_st > 0.0:
            row['age_ms'] = (t_recv - t_st) * 1e3
        st.add(row)
        self.csv.writerow([f'{t_recv:.4f}', name, self.lap, f'{gt_now[3]:.2f}',
                           f'{pos_e:.4f}', f'{lon_e:.4f}', f'{lat_e:.4f}', f'{head_e:.3f}',
                           *(f'{row[k]:.4f}' if k in row else '' for k in ('pos_al', 'lat_al', 'head_al')),
                           f"{row['age_ms']:.1f}" if 'age_ms' in row else '',
                           self.last_phantom_pts])

    def s_of(self, x, y):
        """Arc length along the raceline of the point nearest to (x, y)."""
        i = int(np.argmin(np.sum((self.raceline - (x, y)) ** 2, axis=1)))
        return float(self.rl_s[i])

    def ahead(self, s_obj, s_car):
        """Signed along-track distance from car to object, in (-L/2, L/2]."""
        L = self.rl_len
        return (s_obj - s_car + 0.5 * L) % L - 0.5 * L

    def obstacles_cb(self, m):
        o = np.array([[p.position.x, p.position.y] for p in m.poses]).reshape(-1, 2)
        if o.shape == self.obstacles.shape and np.allclose(o, self.obstacles):
            return   # the spawner re-sends the same layout every second
        self.prev_obstacles = self.obstacles
        self.obstacles = o
        self.layout_t = time.time()
        for ps in self.passes:   # layout gone before the car reached these
            if ps['armed'] and not ps['done']:
                ps['result'] = 'unfinished'
        self.passes = []
        if self.raceline is not None:
            self.passes = [{'xy': xy, 's': self.s_of(*xy), 'armed': False, 'done': False,
                            'first_seen': None, 'lap': self.lap} for xy in o]

    def update_passes(self, P):
        if self.raceline is None or not self.passes or not self.gt.h:
            return
        g = self.gt.h[-1]
        s_car = self.s_of(g[1], g[2])
        for ps in self.passes:
            if ps['done']:
                continue
            d = self.ahead(ps['s'], s_car)
            if d > 0.0:
                ps['armed'] = True
            if not ps['armed']:
                continue
            seen = P.shape[0] > 0 and float(np.min(np.linalg.norm(P - ps['xy'], axis=1))) <= self.phantom_radius
            if seen and ps['first_seen'] is None and d > 0.0:
                ps['first_seen'] = d
            if d < -0.5:
                ps['done'] = True
                fs = ps['first_seen']
                res = 'missed' if fs is None else ('late' if fs < self.late_distance else 'detected')
                rec = {'lap': ps['lap'], 'x': float(ps['xy'][0]), 'y': float(ps['xy'][1]),
                       'result': res, 'first_seen_ahead_m': fs}
                for k in self.det:
                    self.det[k].append(rec)
                if res != 'detected':
                    self.get_logger().warn(
                        f"obstacle at ({rec['x']:.2f}, {rec['y']:.2f}) {res}"
                        + (f' (first seen {fs:.2f} m ahead)' if fs is not None else ''))

    @staticmethod
    def detection_summary(recs):
        out = {'passes': len(recs)}
        for r in ('detected', 'late', 'missed'):
            out[r] = sum(1 for x in recs if x['result'] == r)
        fs = [x['first_seen_ahead_m'] for x in recs if x['first_seen_ahead_m'] is not None]
        if fs:
            out['first_seen_min_m'] = float(np.min(fs))
            out['first_seen_p10_m'] = float(np.percentile(fs, 10))
            out['first_seen_median_m'] = float(np.median(fs))
        return out

    def marker_cb(self, m):
        P = np.array([[p.x, p.y] for p in m.points]).reshape(-1, 2)
        self.update_passes(P)
        moving = bool(self.gt.h) and self.gt.h[-1][4] >= self.min_speed
        if not moving:
            return
        n = n_stale = 0
        if P.shape[0]:
            if self.obstacles.shape[0]:
                d = np.min(np.linalg.norm(P[:, None, :] - self.obstacles[None, :, :], axis=2), axis=1)
                bad = d > self.phantom_radius
            else:
                bad = np.ones(P.shape[0], dtype=bool)
            if bad.any() and self.prev_obstacles.shape[0] and \
                    time.time() - self.layout_t < self.stale_window:
                dp = np.min(np.linalg.norm(P[:, None, :] - self.prev_obstacles[None, :, :], axis=2), axis=1)
                stale = bad & (dp <= self.phantom_radius)
                n_stale = int(np.sum(stale))
                bad &= ~stale
            n = int(np.sum(bad))
            g = self.gt.h[-1]
            if n:
                t = f'{time.time():.3f}'
                for px, py in P[bad][::4]:
                    self.ph_csv.writerow([t, f'{g[1]:.3f}', f'{g[2]:.3f}', f'{g[3]:.4f}',
                                          f'{px:.3f}', f'{py:.3f}'])
        self.last_phantom_pts = n
        ph = self.ph
        for k in ('win', 'lap', 'run'):
            ph[f'{k}_msgs'] += 1
            ph[f'{k}_bad'] += int(n > 0)
            ph[f'{k}_stale'] += int(n_stale > 0)
            ph[f'{k}_pts'] = max(ph[f'{k}_pts'], n)

    def lap_cb(self, m):
        if self.lap is not None and m.data > self.lap:
            self.lap_summaries.append(self.close_lap(self.lap))
        self.lap = m.data

    # ---------------- reporting ----------------
    def close_lap(self, lap):
        s = {'lap': lap}
        for name, st in self.streams.items():
            s[name] = Stats.summarise(st.lap)
            s[name]['max_jump'] = st.lap_max_jump
            st.lap = {k: [] for k in Stats.FIELDS}
            st.lap_max_jump = 0.0
        ph = self.ph
        s['phantom_frac'] = ph['lap_bad'] / ph['lap_msgs'] if ph['lap_msgs'] else None
        s['stale_frac'] = ph['lap_stale'] / ph['lap_msgs'] if ph['lap_msgs'] else None
        s['phantom_max_pts'] = ph['lap_pts']
        ph['lap_msgs'] = ph['lap_bad'] = ph['lap_stale'] = ph['lap_pts'] = 0
        s['detection'] = self.detection_summary(self.det['lap'])
        self.det['lap'] = []
        s['control'] = self.control_metrics(self.ctl['lap'])
        self.ctl['lap'] = []
        d = s.get('drive', {})
        if 'pos_eff' in d:
            self.get_logger().info(
                f"[lap {lap}] drive: pos p95 {d['pos_eff']['p95']:.3f} m  "
                f"lat p95 {d['lat_eff']['p95']:.3f} m  head p95 {d['head_eff']['p95']:.2f} deg  "
                f"phantom {100 * (s['phantom_frac'] or 0):.1f}% of cycles")
        return s

    def report(self):
        try:
            self._report()
        except Exception as exc:  # noqa: BLE001 - a metric bug must not kill the scorer
            self.get_logger().error(f'report failed: {exc!r}')

    def _report(self):
        now = time.time()
        span = max(now - self.win_t0, 1e-3)
        self.win_t0 = now
        lines = []
        for name, st in self.streams.items():
            w = st.win
            hz = st.win_n / span
            st.win_n = 0
            if not w['pos_eff']:
                lines.append(f'{name:5s} {hz:5.1f} Hz  (no samples above {self.min_speed} m/s)')
                st.win = {k: [] for k in Stats.FIELDS}
                continue

            def p(k, q):
                return float(np.percentile(np.abs(w[k]), q)) if w[k] else float('nan')
            age = float(np.mean(w['age_ms'])) if w['age_ms'] else float('nan')
            lines.append(
                f"{name:5s} {hz:5.1f} Hz | eff pos {np.mean(np.abs(w['pos_eff'])):.3f}/{p('pos_eff', 95):.3f} m"
                f"  lat {p('lat_eff', 95):.3f}  lon {np.mean(w['lon_eff']):+.3f}"
                f"  head {p('head_eff', 95):.2f}/{p('head_eff', 100):.2f} deg"
                f" | aligned pos {p('pos_al', 50):.3f} head {p('head_al', 95):.2f}"
                f" | age {age:.0f} ms")
            st.win = {k: [] for k in Stats.FIELDS}
        c = self.control_metrics(self.ctl['win'])
        self.ctl['win'] = []
        if c:
            lines.append(
                f"control {c['drive_hz']:.0f} Hz (worst gap {c['gap_ms_p99']:.0f} ms) | steer wiggle "
                f"{c['steer_wiggle_rms_deg'] or 0:.2f} deg rms, {c['steer_reversals_per_s']:.1f} reversals/s"
                f" | true offset from raceline rms {c['d_true_rms'] or 0:.3f} max {c['d_true_max'] or 0:.3f} m")
        ph = self.ph
        frac = ph['win_bad'] / ph['win_msgs'] if ph['win_msgs'] else 0.0
        sfrac = ph['win_stale'] / ph['win_msgs'] if ph['win_msgs'] else 0.0
        lines.append(f'phantom obstacles (moving): {100 * frac:.0f}% of TSPC cycles, max {ph["win_pts"]} pts'
                     f' | stale (previous layout): {100 * sfrac:.0f}%')
        ph['win_msgs'] = ph['win_bad'] = ph['win_pts'] = ph['win_stale'] = 0
        self.csv_file.flush()
        self.ph_file.flush()
        self.get_logger().info('\n  ' + '\n  '.join(lines))

    def finish(self):
        run = {'tag': self.tag, 'duration_s': time.time() - self.run_t0, 'csv': self.csv_path}
        for name, st in self.streams.items():
            run[name] = Stats.summarise(st.run)
            run[name]['max_jump'] = st.max_jump
        ph = self.ph
        run['phantom_frac'] = ph['run_bad'] / ph['run_msgs'] if ph['run_msgs'] else None
        run['stale_frac'] = ph['run_stale'] / ph['run_msgs'] if ph['run_msgs'] else None
        run['phantom_max_pts'] = ph['run_pts']
        run['detection'] = self.detection_summary(self.det['run'])
        run['detection_passes'] = self.det['run']
        run['control'] = self.control_metrics(self.ctl['run'])
        run['laps'] = self.lap_summaries
        with open(self.json_path, 'w') as f:
            json.dump(run, f, indent=2)
        self.csv_file.close()
        self.ph_file.close()
        print(f'[loc_eval] summary -> {self.json_path}', flush=True)


def main(args=None):
    rclpy.init(args=args)
    node = LocEval()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    except Exception as exc:  # noqa: BLE001 - Ctrl-C can land mid-wait; still write the summary
        if rclpy.ok():
            raise
        print(f'[loc_eval] shutdown: {type(exc).__name__}', flush=True)
    finally:
        node.finish()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
