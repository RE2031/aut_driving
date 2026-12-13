#!/usr/bin/env python3
"""Counts collisions and lap times for one run, and writes the log.

The collision verdict comes from the simulator's own check, so nothing the car
does can influence it. A collision stops the car for good; getting it going again
is the operator's job (/initialpose), and that move voids the lap in progress.
"""

import json
import math
import os
import signal
import time
from datetime import datetime

import rclpy
from nav_msgs.msg import Odometry
from rclpy.node import Node
from std_msgs.msg import Empty, Int32, String

from race_manager.track import Track, crossed_forward

# How far the car must drive from where it was put down before a new session shows as LIVE
RESUME_M = 0.3


def best_lap_time(laps):
    """The fastest lap that counts.

    A lap counts only when it was driven clean and timed over the whole lap.
    A collision costs time, and a lap whose clock started where the car was put
    back on track is shorter than a lap rather than faster, so neither belongs
    in a best time.
    """
    counted = [lap['time'] for lap in laps
               if not lap['total'] and not lap.get('partial')]
    return min(counted, default=None)


class Scorer(Node):
    def __init__(self):
        super().__init__('scorer')

        self.declare_parameter('waypoints_file', '')
        self.declare_parameter('map_name', '')
        self.declare_parameter('log_dir', 'race_result')
        self.declare_parameter('seed', -1)
        self.declare_parameter('odom_topic', '/car_state/odom_GT')
        self.declare_parameter('teleport_m', 1.5)
        # The run ends time_limit_s after the first line crossing; nothing is
        # counted after that, and the session in progress stops there.
        self.declare_parameter('time_limit_s', 180.0)
        # A driving session is a run of consecutive laps with no collision. It
        # ends on a collision, when the car is moved by hand, or once it holds
        # session_max_laps laps; the next clean lap then starts a new one.
        self.declare_parameter('session_max_laps', 10)
        # After a collision, a new session opens only if the car is moved by hand
        # to s < (s of the collision) - session_restart_back_m
        self.declare_parameter('session_restart_back_m', 3.0)

        self.track = Track(self.get_parameter('waypoints_file').value)
        self.line_a, self.line_b, self.heading = self.track.finish_line()

        started = datetime.now()
        log_dir = os.path.abspath(self.get_parameter('log_dir').value)
        os.makedirs(log_dir, exist_ok=True)
        self.log_path = os.path.join(
            log_dir, f'race_result_{started.strftime("%Y%m%d_%H%M%S")}.json')

        self.started_at = started.isoformat(timespec='seconds')
        self.t0 = None
        # Wall-clock (epoch) time of t0, for the report window's live clock: it is
        # another process, so it cannot read our monotonic clock
        self.t0_epoch = None
        self.lap_t0 = None
        self.lap = 0
        self.laps = []
        self.collisions = {'obstacle': 0, 'wall': 0}
        # Hits since the last credited lap, so every hit lands on the lap that earns it
        self.pending = {'obstacle': 0, 'wall': 0}
        # The lap clock started somewhere other than the line, so it is timing
        # less than a lap
        self.partial = False
        self.events = []

        self.pos = None
        self.prev_pos = None
        self.prev_kind = 'none'

        self.teleport_m = self.get_parameter('teleport_m').value
        self.prev_s = None
        self.progress = 0.0
        self.teleports = []

        self.time_limit = float(self.get_parameter('time_limit_s').value)
        self.session_max = int(self.get_parameter('session_max_laps').value)
        self.restart_back = float(self.get_parameter('session_restart_back_m').value)
        self.sessions = []
        # Set when the car is moved by hand: the next session opens (LIVE, no laps
        # yet) once it drives RESUME_M away from where it was put down
        self.resume_from = None
        # s of the last collision while no session may open: only moving the car back
        # to a smaller s (behind the hit) clears it, so skipping past an obstacle by
        # hand cannot start a new session
        self.block_s = None
        # The session laps are being added to; None between sessions
        self.session = None
        # None while the run is on; once set, the reason it ended
        self.finished = None
        self.finished_at = None
        # elapsed() when the scorer was stopped by hand before the run finished
        self.stopped_at = None

        self.lap_pub = self.create_publisher(Int32, '/sim/lap_count', 10)
        # Asks the obstacle spawner for a new layout without counting a lap
        self.reshuffle_pub = self.create_publisher(Empty, '/sim/obstacles/reshuffle', 10)
        # A hit since the obstacles were last placed (and its s), then what moving the
        # car by hand after it does to the next crossing:
        #  - put back before the hit: new layout, even if that crossing is no lap
        #  - put past the hit (past the obstacle): the layout stays, even on a lap
        self.hit_since_place = False
        self.hit_s = None
        self.reshuffle_due = False
        self.keep_layout_due = False
        self.create_subscription(Odometry, self.get_parameter('odom_topic').value,
                                 self.odom_callback, 10)
        self.create_subscription(String, '/sim/collision', self.collision_callback, 10)
        # A timer, so the time limit lands even while a crashed car sits still
        self.create_timer(0.1, self.check_time_limit)

        self.write_log()
        self.get_logger().info(
            f'seed {self.get_parameter("seed").value} -> {self.log_path}')
        self.get_logger().warn(
            'a collision stops the car for good; reset it with /initialpose to keep going')

    # ---------- clock ----------

    def now(self):
        """Wall clock. The bridge publishes no /clock, so sim time would stall."""
        return time.monotonic()

    def elapsed(self):
        return 0.0 if self.t0 is None else self.now() - self.t0

    # ---------- end of run ----------

    # ---------- driving sessions ----------

    def add_to_session(self, record):
        """Put a lap with no collision into the current session, opening one if needed.

        A partial lap (timed from where the car was put back) belongs to no
        session: it neither counts toward a session's laps nor its best time.
        """
        if record['partial']:
            self.get_logger().info(
                f'lap {record["lap"]} is partial (car was moved), so it belongs to no session')
            return
        if self.session is None:
            if self.block_s is not None:
                self.get_logger().info(
                    f'lap {record["lap"]} belongs to no session: the car has not been moved '
                    f'back before s {self.block_s - self.restart_back:.1f} m '
                    f'({self.restart_back:g} m behind the collision at s {self.block_s:.1f} m)')
                return
            self.open_session(f'on lap {record["lap"]}')
        s = self.session
        if s['first_lap'] is None:
            s['first_lap'] = record['lap']
        s['last_lap'] = record['lap']
        s['lap_count'] += 1
        if s['best_lap'] is None or record['time'] < s['best_lap']:
            s['best_lap'] = record['time']
        record['session'] = s['id']
        if s['lap_count'] >= self.session_max:
            self.end_session(f'{self.session_max} laps')

    def open_session(self, why):
        """Start a session with no laps yet; its first recorded lap fills in first_lap."""
        self.session = {
            'id': len(self.sessions) + 1,
            'first_lap': None,
            'last_lap': None,
            'lap_count': 0,
            'best_lap': None,
            'ended_by': None,
        }
        self.sessions.append(self.session)
        self.get_logger().info(f'session {self.session["id"]} started {why}')

    def end_session(self, reason):
        if self.session is None:
            return
        s = self.session
        s['ended_by'] = reason
        self.session = None
        self.get_logger().info(
            f'session {s["id"]} ended ({reason}): {s["lap_count"]} laps, best '
            + (f'{s["best_lap"]:.2f} s' if s['best_lap'] is not None else '-'))

    def obstacles_replaced(self):
        """The spawner puts out a new layout now, so older hits no longer call for one."""
        self.hit_since_place = False
        self.reshuffle_due = False
        self.keep_layout_due = False

    def layout_kept(self):
        """This crossing follows a move past the hit, so the obstacles stay where they are."""
        self.hit_since_place = False
        self.keep_layout_due = False
        self.get_logger().info(
            'car was moved past the obstacle after a collision — obstacle layout kept')

    def restart_lap_window(self):
        """The lap clock restarts here, so hits so far belong to no lap.

        They stay in the run's collision count and events; dropping them from
        `pending` keeps them off the next lap, which was driven after them.
        """
        self.pending = {'obstacle': 0, 'wall': 0}

    def check_time_limit(self):
        if (self.finished is None and self.t0 is not None
                and self.elapsed() >= self.time_limit):
            self.finish(f'time limit {self.time_limit:g} s')

    def finish(self, reason):
        self.finished = reason
        self.finished_at = round(self.elapsed(), 3)
        self.end_session(reason)
        self.get_logger().info(
            f'race finished at {self.finished_at:.2f} s: {reason} — '
            f'lap counting stopped ({self.lap} laps, best '
            + (f'{self.best_lap():.2f} s)' if self.best_lap() is not None else '-)'))
        self.write_log()

    # ---------- callbacks ----------

    def odom_callback(self, msg: Odometry):
        if self.finished is not None:
            return
        p = msg.pose.pose.position
        self.pos = (p.x, p.y)
        if self.prev_pos is None:
            self.prev_pos = self.pos
            return

        # At 100 Hz no car covers teleport_m in one sample, so that jump means someone moved it
        jumped = math.dist(self.prev_pos, self.pos) > self.teleport_m
        if jumped:
            self.on_teleport()
        elif (self.resume_from is not None
              and math.dist(self.resume_from, self.pos) > RESUME_M):
            # Driving again after being moved by hand: show the new session as LIVE now
            self.resume_from = None
            if self.session is None and self.t0 is not None:
                self.open_session('— car is driving again after being moved')
                self.write_log()
        elif crossed_forward(self.prev_pos, self.pos,
                             self.line_a, self.line_b, self.heading):
            self.on_finish_line()

        # Sum the signed arc travelled: raw s comparisons read a nudge across the seam as a lap
        s_now = self.track.nearest_s(*self.pos)
        if not jumped and self.prev_s is not None:
            self.progress += self.track.arc_delta(self.prev_s, s_now)
        self.prev_s = s_now
        self.prev_pos = self.pos

    def on_teleport(self):
        """Moving the car by hand voids the lap in progress, so a jump cannot earn one."""
        self.progress = 0.0
        self.prev_s = None
        if self.t0 is not None:
            self.lap_t0 = self.now()
        self.partial = True
        self.restart_lap_window()
        self.end_session('moved')
        s_now = self.track.nearest_s(*self.pos)
        if self.hit_since_place:
            past_hit = s_now >= self.hit_s
            self.keep_layout_due = past_hit
            self.reshuffle_due = not past_hit
        blocked_at = self.block_s
        if blocked_at is not None and s_now < blocked_at - self.restart_back:
            self.block_s = None
        # A new session opens once the car drives off, unless it was put past the hit
        self.resume_from = self.pos if self.block_s is None else None
        self.teleports.append({
            't': round(self.elapsed(), 3),
            'lap': self.lap,
            'x': round(self.pos[0], 3),
            'y': round(self.pos[1], 3),
            's': round(s_now, 2),
            'new_session': self.block_s is None,
        })
        self.get_logger().warn(
            f'car was moved to ({self.pos[0]:.2f}, {self.pos[1]:.2f}), s {s_now:.1f} m — '
            f'this lap is void, timing restarts at the next crossing')
        if self.block_s is not None:
            self.get_logger().warn(
                f'no new session: s {s_now:.1f} m is not before s '
                f'{self.block_s - self.restart_back:.1f} m ({self.restart_back:g} m behind the '
                f'collision at s {self.block_s:.1f} m) — move the car back further to open one')
        elif blocked_at is not None:
            self.get_logger().info(
                f'moved back behind the collision at s {blocked_at:.1f} m — '
                f'a new session opens when the car drives off')

    def on_finish_line(self):
        if self.finished is not None:
            return
        now = self.now()
        # The timer may not have fired yet; a lap finished past the limit does not count
        if self.t0 is not None and now - self.t0 >= self.time_limit:
            self.finish(f'time limit {self.time_limit:g} s')
            return
        if self.t0 is None:
            self.t0 = now
            self.t0_epoch = time.time()
            self.lap_t0 = now
            self.progress = 0.0
            self.partial = False
            self.restart_lap_window()
            self.get_logger().info('crossed the line — timing started')
            self.lap_pub.publish(Int32(data=0))
            # so the report's clock starts now rather than at the first lap
            self.write_log()
            return

        if self.progress < self.track.length / 2.0:
            # Reached the line without covering half the track, so it is not a lap
            covered = self.progress
            self.lap_t0 = now
            self.progress = 0.0
            self.partial = False
            self.restart_lap_window()
            self.get_logger().warn(
                f'crossing ignored: only {covered:.1f} m of track covered — timing restarts')
            if self.reshuffle_due:
                self.reshuffle_pub.publish(Empty())
                self.obstacles_replaced()
                self.get_logger().info('car was moved after a collision — new obstacle layout')
            elif self.keep_layout_due:
                self.layout_kept()
            return

        self.progress = 0.0
        self.lap += 1
        partial = self.partial
        record = {
            'lap': self.lap,
            'time': round(now - self.lap_t0, 3),
            'obstacle': self.pending['obstacle'],
            'wall': self.pending['wall'],
            'total': sum(self.pending.values()),
            'partial': partial,
            'session': None,
        }
        self.laps.append(record)
        if record['total'] == 0:
            self.add_to_session(record)
        self.pending = {'obstacle': 0, 'wall': 0}
        self.partial = False
        self.lap_t0 = now
        self.get_logger().info(
            f'lap {self.lap}  {record["time"]:.2f} s  '
            f'{record["total"]} hits (obstacle {record["obstacle"]}, wall {record["wall"]})'
            + ('  — timed from where the car was put back, so it is not a best lap'
               if partial else ''))
        if self.keep_layout_due:
            # Not telling the spawner about this lap keeps its layout; the next
            # lap number differs from the last one it saw, so that lap re-places
            self.layout_kept()
        else:
            self.lap_pub.publish(Int32(data=self.lap))
            self.obstacles_replaced()
        self.write_log()

    def collision_callback(self, msg: String):
        if self.finished is not None:
            return
        kind = msg.data
        rising = kind in ('obstacle', 'wall') and self.prev_kind == 'none'
        self.prev_kind = kind
        if not rising or self.pos is None:
            return

        self.collisions[kind] += 1
        self.hit_since_place = True
        self.hit_s = self.track.nearest_s(*self.pos)
        self.pending[kind] += 1
        self.end_session('collision')
        self.block_s = self.track.nearest_s(*self.pos)
        self.resume_from = None
        self.events.append({
            't': round(self.elapsed(), 3),
            'lap': self.lap,
            'kind': kind,
            'x': round(self.pos[0], 3),
            'y': round(self.pos[1], 3),
        })
        self.get_logger().warn(
            f'{kind} collision #{self.collisions[kind]} at '
            f'({self.pos[0]:.2f}, {self.pos[1]:.2f}) on lap {self.lap}')

        self.write_log()

    # ---------- output ----------

    def best_lap(self):
        return best_lap_time(self.laps)

    def write_log(self):
        data = {
            'started_at': self.started_at,
            'map': self.get_parameter('map_name').value,
            'waypoints_file': self.track.file,
            'seed': self.get_parameter('seed').value,
            'laps_completed': self.lap,
            'best_lap': self.best_lap(),
            'laps': self.laps,
            'total_time': round(sum(l['time'] for l in self.laps), 3),
            'collisions': dict(self.collisions, total=sum(self.collisions.values())),
            'collision_events': self.events,
            'teleports': self.teleports,
            'timing_started_epoch': self.t0_epoch,
            'finished': self.finished,
            'finished_at': self.finished_at,
            'stopped_at': self.stopped_at,
            'time_limit_s': self.time_limit,
            'session_max_laps': self.session_max,
            'session_restart_back_m': self.restart_back,
            'sessions': self.sessions,
        }
        tmp = self.log_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
        os.replace(tmp, self.log_path)

    def print_summary(self):
        # print, not the logger: on Ctrl-C the /rosout publisher is already down
        best = self.best_lap()
        hits = self.collisions
        out = [
            '',
            f'--- seed {self.get_parameter("seed").value}'
            f'  ·  {self.get_parameter("map_name").value or "track"}'
            f'  ·  {self.lap} laps ---',
            (f'  finished    {self.finished} (at {self.finished_at:.2f} s)'
             if self.finished else '  finished    - (stopped by hand)'),
            f'  best lap    {best:.2f} s' if best is not None else '  best lap    -',
            f'  collisions  {sum(hits.values())}'
            f'   (obstacle {hits["obstacle"]}, wall {hits["wall"]})',
            '',
            '  lap      time     hits   obstacle   wall',
        ]
        for l in self.laps:
            mark = ' *' if best is not None and math.isclose(
                l['time'], best, abs_tol=0.0005) else '  '
            out.append(f'  {l["lap"]:>3}{mark}{l["time"]:>8.2f} s{l["total"]:>7}'
                       f'{l["obstacle"]:>11}{l["wall"]:>7}'
                       + ('   partial' if l.get('partial') else ''))
        if self.pending['obstacle'] or self.pending['wall']:
            out.append(f'    -      (lap not finished){sum(self.pending.values()):>5}'
                       f'{self.pending["obstacle"]:>11}{self.pending["wall"]:>7}')
        if self.sessions:
            out += ['', '  session   laps      best   ended by']
            for s in self.sessions:
                sbest = f'{s["best_lap"]:.2f} s' if s['best_lap'] is not None else '-'
                out.append(f'  {s["id"]:>7}{s["lap_count"]:>7}{sbest:>10}   '
                           f'{s["ended_by"] or "(running)"}'
                           + (f'   [laps {s["first_lap"]}–{s["last_lap"]}]'
                              if s['first_lap'] is not None else '   [no laps]'))
        left_out = [l for l in self.laps if l['total'] or l.get('partial')]
        if left_out:
            out.append('')
            out.append(f'  best lap is the fastest clean lap driven line to line'
                       f'  ({len(left_out)} of {len(self.laps)} left out)')
        out += [
            '',
            f'  log:    {self.log_path}',
            f'  report: ros2 run race_manager report {self.log_path}',
            '',
        ]
        print('\n'.join(out), flush=True)


def main():
    rclpy.init()
    node = Scorer()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    # Ctrl-C hits the whole process group, so a second one can land mid-summary
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    if node.finished is None and node.t0 is not None:
        # freeze the report's clock where the run was stopped
        node.stopped_at = round(node.elapsed(), 3)
    node.write_log()
    node.print_summary()
    try:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    except Exception:
        pass


if __name__ == '__main__':
    main()
