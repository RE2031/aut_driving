#!/usr/bin/env python3
"""Repeatable "obstacle appears right in front of the car" test. Development only (reads GT).

The race manager re-draws the obstacles every time the car crosses the line, and its
candidates start 5 m past the line (exclusion_ahead) -- so a cube can pop up 5 m ahead of a
car doing 8-10 m/s into the braking zone of the hairpin. That happens only now and then in a
normal run. This node makes it happen on every lap so a fix can be measured:

  * runs INSTEAD of the race manager (run_trial.sh SUDDEN=1) and publishes /sim/obstacles itself
    (the simulator's bridge just places what it receives; nothing in the simulator or the race
    manager is changed -- race_manager.placement is only imported, read-only)
  * every time the car crosses the trigger point (default the start line) at >= --min-speed,
    it places ONE obstacle drawn from the race manager's own candidate list, restricted to
    --gap-min .. --gap-max metres past the trigger and to candidates that block the raceline
    (severity >= --min-severity)
  * the obstacle is removed once the car is --clear-after metres past it (or after --hold s)
  * /sim/collision ends the run (the simulator stops the car); the event it happened in is
    marked as a crash

Output: one line per event on stdout and a JSON summary (--out).

usage (in the container, next to a running stack):
    python3 sudden_obstacle.py --out /tmp/trials/x/sudden.json --seed 2026
"""
import argparse
import json
import math
import os
import random
import time

import rclpy
import yaml
from geometry_msgs.msg import Pose, PoseArray
from nav_msgs.msg import Odometry
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile
from std_msgs.msg import String

from race_manager.placement import generate_candidates
from race_manager.track import Track

WS = os.path.expanduser('~/forza_ws/race_stack')
LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL,
                     history=HistoryPolicy.KEEP_LAST)


class SuddenObstacle(Node):
    def __init__(self, a):
        super().__init__('sudden_obstacle')
        self.a = a
        self.track = Track(f'{WS}/stack_master/maps/{a.map}/global_waypoints.json')
        self.L = self.track.length
        p = yaml.safe_load(open(f'{WS}/utilities/nodes/race_manager/config/race_manager_params.yaml'))
        p = p['obstacle_spawner']['ros__parameters']
        self.size = p['obstacle_size']
        cands = generate_candidates(
            self.track, size=p['obstacle_size'], wall_margin=p['wall_margin'], car_width=p['car_width'],
            squeeze_clearance=p['squeeze_clearance'], spacing=p['candidate_spacing'],
            d_step=p['candidate_d_step'], thetas=list(p['candidate_thetas']),
            exclusion_ahead=p['exclusion_ahead'], exclusion_behind=p['exclusion_behind'],
            min_severity=p['min_severity'])
        lo, hi = (a.trigger_s + a.gap_min) % self.L, (a.trigger_s + a.gap_max) % self.L
        self.pool = [c for c in cands if self._in_window(c.s, lo, hi) and c.severity >= a.min_severity]
        if not self.pool:
            raise SystemExit(f'no candidate between s={lo:.1f} and {hi:.1f} with severity >= {a.min_severity}')
        self.rng = random.Random(a.seed)
        self.get_logger().info(f'{len(self.pool)} candidates in s {lo:.1f}..{hi:.1f} m '
                               f'(severity >= {a.min_severity}); trigger at s={a.trigger_s:.1f} m, v >= {a.min_speed} m/s')

        self.pub = self.create_publisher(PoseArray, '/sim/obstacles', LATCHED)
        self.create_subscription(Odometry, '/car_state/odom_GT', self.on_gt, 10)
        self.create_subscription(String, '/sim/collision', self.on_collision, 10)
        self.create_timer(0.2, self.publish)      # the bridge drops obstacles after 3 s of silence
        self.s_prev = None
        self.v = 0.0
        self.active = None                        # (candidate, event index, time placed)
        self.events = []
        self.crash = None
        self.t0 = time.monotonic()

    @staticmethod
    def _in_window(s, lo, hi):
        return lo <= s <= hi if lo <= hi else (s >= lo or s <= hi)

    def ahead(self, s_from, s_to):
        return (s_to - s_from) % self.L

    def publish(self):
        msg = PoseArray()
        msg.header.frame_id = 'map'
        msg.header.stamp = self.get_clock().now().to_msg()
        if self.active is not None:
            c = self.active[0]
            q = Pose()
            q.position.x, q.position.y = float(c.x), float(c.y)
            q.orientation.z, q.orientation.w = math.sin(c.theta / 2), math.cos(c.theta / 2)
            msg.poses.append(q)
        self.pub.publish(msg)

    def on_gt(self, m):
        x, y = m.pose.pose.position.x, m.pose.pose.position.y
        self.v = math.hypot(m.twist.twist.linear.x, m.twist.twist.linear.y)
        s = self.track.nearest_s(x, y)
        now = time.monotonic()
        if self.active is not None:
            c, k, t_on = self.active
            past = self.ahead(c.s, s)
            if (past < 0.5 * self.L and past >= self.a.clear_after) or now - t_on > self.a.hold:
                self.events[k]['cleared_after_s'] = round(now - t_on, 2)
                self.active = None
                self.publish()
        if self.s_prev is not None and self.active is None and self.crash is None:
            moved = self.ahead(self.s_prev, s)
            crossed = moved < 2.0 and self.ahead(self.s_prev, self.a.trigger_s) <= moved
            if crossed and self.v >= self.a.min_speed:
                c = self.rng.choice(self.pool)
                self.active = (c, len(self.events), now)
                self.publish()
                ev = {'t': round(now - self.t0, 2), 'car_s': round(s, 2), 'car_v': round(self.v, 2),
                      'obs_id': c.id, 'obs_s': round(c.s, 2), 'obs_d': round(c.d, 2),
                      'theta_deg': round(math.degrees(c.theta), 1), 'severity': round(c.severity, 2),
                      'gap_m': round(self.ahead(s, c.s), 2), 'side': c.side, 'crash': None}
                self.events.append(ev)
                self.get_logger().info(f"event {len(self.events)}: car s={s:.1f} v={self.v:.1f} -> "
                                       f"obstacle {ev['gap_m']:.1f} m ahead (s={c.s:.1f}, d={c.d:+.2f}, "
                                       f"severity {c.severity:.2f}, pass {c.side})")
        self.s_prev = s

    def on_collision(self, m):
        if m.data == 'none' or self.crash is not None:
            return
        now = time.monotonic()
        last = self.events[-1] if self.events else None
        in_event = self.active is not None or (last is not None and now - self.t0 - last['t'] < self.a.hold)
        self.crash = {'t': round(now - self.t0, 2), 'kind': m.data, 's_prev': self.s_prev,
                      'event': len(self.events) if in_event else None}
        if in_event and last is not None:
            last['crash'] = m.data
            last['crash_after_s'] = round(now - self.t0 - last['t'], 2)
        where = f"{self.s_prev:.1f}" if self.s_prev is not None else "?"
        self.get_logger().warn(f"collision ({m.data}) at s={where}"
                               + (f", {now - self.t0 - last['t']:.2f} s after event {len(self.events)}" if in_event else ''))
        self.write()

    def write(self):
        if not self.a.out:
            return
        done = [e for e in self.events if 'cleared_after_s' in e or e['crash']]
        summary = {'events': self.events, 'crash': self.crash,
                   'events_passed': sum(1 for e in done if not e['crash']),
                   'events_crashed': sum(1 for e in done if e['crash']),
                   'args': vars(self.a)}
        with open(self.a.out, 'w') as f:
            json.dump(summary, f, indent=1)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', default='berlin')
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--trigger-s', type=float, default=0.0, help='raceline s where the obstacle pops up (0 = line)')
    ap.add_argument('--gap-min', type=float, default=5.0, help='candidates from this far past the trigger [m]')
    ap.add_argument('--gap-max', type=float, default=7.0)
    ap.add_argument('--min-severity', type=float, default=0.1, help='only cubes that block the raceline [m]')
    ap.add_argument('--min-speed', type=float, default=5.0, help='only fire when the car is at least this fast')
    ap.add_argument('--clear-after', type=float, default=2.0, help='remove once the car is this far past it [m]')
    ap.add_argument('--hold', type=float, default=8.0, help='remove after this long at most [s]')
    ap.add_argument('--out', default='')
    a = ap.parse_args()
    rclpy.init()
    node = SuddenObstacle(a)
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.write()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
