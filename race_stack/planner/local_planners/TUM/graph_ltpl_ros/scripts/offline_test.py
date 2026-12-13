#!/usr/bin/env python3
"""
ROS-free closed-loop check of graph_ltpl_ros on a race_stack map.

* obstacles: drawn with race_stack's own race_manager placement code (same recipes as the
  obstacle_spawner), re-drawn every lap
* vehicle:   kinematic bicycle + pure pursuit on the published local waypoints
             (a stand-in for MAP / STMPC; lap times are optimistic because nothing slips)
* checks:    collisions with the obstacle squares and the walls, lap times, planner timing

Example (from the package root):
  python3 scripts/offline_test.py --map ~/race_stack/stack_master/maps/berlin/global_waypoints.json \
      --race-manager ~/race_stack/utilities/nodes/race_manager --obstacles 5 --laps 3 --seed 1
"""
import argparse
import math
import os
import random
import sys
import time
import types

import numpy as np

PKG_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PKG_ROOT)

from graph_ltpl_ros.track import Raceline                         # noqa: E402
from graph_ltpl_ros import planner_core                            # noqa: E402
from graph_ltpl_ros.planner_core import LtplPlanner, traj_to_wpnt_arrays  # noqa: E402


# ------------------------------------------------------------------------------------------------
class SimClock:
    """graph_ltpl times its own calculation with time.time(); give it simulation time instead."""

    def __init__(self):
        self.t = 0.0

    def time(self):
        return self.t


def patch_clock(clock):
    import graph_ltpl.online_graph.src.OnlineTrajectoryHandler as oth
    import graph_ltpl.data_objects.ObjectListInterface as oli
    fake = types.SimpleNamespace(time=clock.time, sleep=lambda *_: None)
    oth.time = fake
    oli.time = fake


# ------------------------------------------------------------------------------------------------
def square_dist(px, py, ox, oy, theta, half):
    """distance from point to an axis-aligned (in obstacle frame) square of half side `half`."""
    c, s = math.cos(theta), math.sin(theta)
    dx, dy = px - ox, py - oy
    lx, ly = c * dx + s * dy, -s * dx + c * dy
    qx, qy = max(abs(lx) - half, 0.0), max(abs(ly) - half, 0.0)
    return math.hypot(qx, qy)


def car_obstacle_clearance(x, y, yaw, obs, car_len=0.50, car_w=0.31):
    """approximate the car by 3 discs along its axis"""
    r = car_w / 2.0
    best = 1e9
    for off in (-car_len / 2 + r, 0.0, car_len / 2 - r):
        cx, cy = x + off * math.cos(yaw), y + off * math.sin(yaw)
        for (ox, oy, th, half, *_rest) in obs:
            best = min(best, square_dist(cx, cy, ox, oy, th, half) - r)
    return best


def load_obstacle_drawer(race_manager_dir, json_path, n_obs, seed):
    sys.path.insert(0, race_manager_dir)
    from race_manager.placement import draw, generate_candidates, parse_recipe
    from race_manager.track import Track
    p = dict(obstacle_size=0.30, car_width=0.31, wall_margin=0.15, squeeze_clearance=0.05,
             exclusion_ahead=5.0, exclusion_behind=1.0, min_obstacle_gap=0.50, candidate_spacing=0.5,
             candidate_d_step=0.10, candidate_thetas=[0.0, math.pi / 8, math.pi / 4, 3 * math.pi / 8],
             min_severity=0.0, chicane_span=2.5)
    recipes = ['spread:1.0 chicane:1:0.10 forced:1:0.20', 'spread:1.0 forced:2:0.20',
               'spread:0.5 forced:1:0.30 either:1:0.20', 'chicane:2:0.10']
    recipes = [(r, *parse_recipe(r)) for r in recipes]
    track = Track(json_path)
    cands = generate_candidates(track, size=p['obstacle_size'], wall_margin=p['wall_margin'],
                                car_width=p['car_width'], squeeze_clearance=p['squeeze_clearance'],
                                spacing=p['candidate_spacing'], d_step=p['candidate_d_step'],
                                thetas=p['candidate_thetas'], exclusion_ahead=p['exclusion_ahead'],
                                exclusion_behind=p['exclusion_behind'], min_severity=p['min_severity'])
    rng = random.Random(seed)

    def new_layout():
        name, spread, slots = rng.choice(recipes)
        chosen, _ = draw(cands, n_obs, rng, track, wall_margin=p['wall_margin'], size=p['obstacle_size'],
                         min_obstacle_gap=p['min_obstacle_gap'], slots=slots, chicane_span=p['chicane_span'],
                         car_width=p['car_width'], squeeze_clearance=p['squeeze_clearance'], spread=spread)
        return name, [(c.x, c.y, c.theta, p['obstacle_size'] / 2.0, c.s, c.d, c.side) for c in chosen]
    return new_layout


# ------------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--map', required=True, help='global_waypoints.json')
    ap.add_argument('--raceline-key', default='global_traj_wpnts_iqp')
    ap.add_argument('--race-manager', default='', help='race_stack/utilities/nodes/race_manager (for obstacles)')
    ap.add_argument('--obstacles', type=int, default=5)
    ap.add_argument('--laps', type=int, default=3)
    ap.add_argument('--seed', type=int, default=1)
    ap.add_argument('--config', default=os.path.join(PKG_ROOT, 'config'))
    ap.add_argument('--cache', default='/tmp/graph_ltpl_ros_cache')
    ap.add_argument('--plan-hz', type=float, default=20.0)
    ap.add_argument('--a-max', type=float, default=8.0)
    ap.add_argument('--ay-max', type=float, default=9.0)
    ap.add_argument('--v-max', type=float, default=12.0)
    ap.add_argument('--plot', default='', help='save a png of the driven path')
    ap.add_argument('--skip-layouts', type=int, default=0, help='draw and discard N layouts first (repro)')
    ap.add_argument('--verbose', action='store_true', help='print planner action changes')
    ap.add_argument('--max-lap-time', type=float, default=30.0, help='abort when a lap takes longer (stuck)')
    args = ap.parse_args()

    clock = SimClock()
    rl = Raceline.from_json(args.map, args.raceline_key)
    planner = LtplPlanner(rl, os.path.join(args.config, 'ltpl_config_offline.ini'),
                          os.path.join(args.config, 'ltpl_config_online.ini'), args.cache,
                          params=dict(ax_max=args.a_max, ay_max=args.ay_max, vel_max=args.v_max,
                                      ax_max_machine=args.a_max))
    patch_clock(clock)

    drawer = load_obstacle_drawer(args.race_manager, args.map, args.obstacles, args.seed) \
        if args.race_manager and args.obstacles > 0 else None
    for _ in range(args.skip_layouts if drawer else 0):
        drawer()
    layout_name, obs = drawer() if drawer else ('none', [])

    # vehicle
    wb, max_steer, max_steer_rate = 0.33, 0.42, 6.0
    dt = 0.01
    i0 = 3
    x, y, yaw, v, steer = rl.x[i0], rl.y[i0], rl.psi[i0], 0.0, 0.0
    wp = None
    plan_every = int(round(1.0 / args.plan_hz / dt))
    calc_times, lap_times, path_xy = [], [], []
    collisions, wall_hits = 0, 0
    s_prev, _, hint = rl.to_frenet(x, y)
    lap_start, lap = 0.0, 0
    min_clear = 1e9
    actions = {}
    in_collision = False
    print('lap 1 obstacles [%s]: %s' % (layout_name, ', '.join('(s=%.1f d=%+.2f %s)' % (o[4], o[5], o[6])
                                                                for o in obs)))
    k = 0
    while lap < args.laps:
        if clock.t - lap_start > args.max_lap_time:
            print('  STUCK: lap %d not finished after %.0f s (s=%.2f), aborting' % (lap + 1, args.max_lap_time, s_prev))
            break
        if k % plan_every == 0:
            t0 = time.time()
            traj, act, avail = planner.step(x, y, yaw, v, [(o[0], o[1], o[3] * math.sqrt(2)) for o in obs],
                                            t=clock.t)
            calc_times.append(time.time() - t0)
            if args.verbose and (act != getattr(planner, '_dbg_last', None) or traj is None):
                s_dbg, d_dbg, _ = rl.to_frenet(x, y)
                print('  t=%.2f s=%.2f d=%+.2f v=%.2f action=%s avail=%s' % (clock.t, s_dbg, d_dbg, v, act, avail))
                planner._dbg_last = act
            if traj is not None:
                wp = traj_to_wpnt_arrays(traj, rl, ds=0.1, min_length=8.0)
                actions[act] = actions.get(act, 0) + 1
        # pure pursuit on local waypoints
        if wp is not None and len(wp['x']) > 2:
            dxy = np.hypot(wp['x'] - x, wp['y'] - y)
            i_near = int(np.argmin(dxy))
            ld = 0.35 + 0.15 * v
            j = i_near
            while j < len(wp['x']) - 1 and dxy[j] < ld:
                j += 1
            tx, ty = wp['x'][j], wp['y'][j]
            alpha = math.atan2(ty - y, tx - x) - yaw
            steer_cmd = math.atan2(2 * wb * math.sin(alpha), max(math.hypot(tx - x, ty - y), 0.1))
            i_v = min(i_near + max(int(v * 0.05 / 0.1), 1), len(wp['vx']) - 1)
            v_cmd = float(wp['vx'][i_v])
        else:
            steer_cmd, v_cmd = 0.0, 0.0
        steer_cmd = float(np.clip(steer_cmd, -max_steer, max_steer))
        steer += float(np.clip(steer_cmd - steer, -max_steer_rate * dt, max_steer_rate * dt))
        acc = float(np.clip((v_cmd - v) / 0.05, -args.a_max, args.a_max))
        v = max(v + acc * dt, 0.0)
        x += v * math.cos(yaw) * dt
        y += v * math.sin(yaw) * dt
        yaw += v / wb * math.tan(steer) * dt
        clock.t += dt
        k += 1
        path_xy.append((x, y, v))

        # checks
        s, d, hint = rl.to_frenet(x, y, hint)
        dl, dr = rl.interp(s, rl.d_left), rl.interp(s, rl.d_right)
        if d + 0.155 > dl or -d + 0.155 > dr:
            wall_hits += 1
        if obs:
            c = car_obstacle_clearance(x, y, yaw, obs)
            min_clear = min(min_clear, c)
            if c < 0.0 and not in_collision:
                collisions += 1
                print('  COLLISION at t=%.2f s=%.2f d=%+.2f v=%.2f' % (clock.t, s, d, v))
            in_collision = c < 0.0
        if s_prev > rl.length * 0.8 and s < rl.length * 0.2:
            lap_t = clock.t - lap_start
            lap += 1
            lap_times.append(lap_t)
            print('lap %d: %.2f s (collisions so far %d, wall samples %d)' % (lap, lap_t, collisions, wall_hits))
            lap_start = clock.t
            if drawer and lap < args.laps:
                layout_name, obs = drawer()
                print('lap %d obstacles [%s]: %s' % (lap + 1, layout_name,
                      ', '.join('(s=%.1f d=%+.2f %s)' % (o[4], o[5], o[6]) for o in obs)))
        s_prev = s

    ct = np.array(calc_times) * 1000
    print('\nlaps: %s' % ', '.join('%.2f' % t for t in lap_times))
    print('first lap is a standing start; flying laps: %s' % ', '.join('%.2f' % t for t in lap_times[1:]))
    print('collisions: %d, wall-contact samples: %d, min obstacle clearance: %.3f m'
          % (collisions, wall_hits, min_clear))
    print('planner step: mean %.1f ms, p95 %.1f ms, max %.1f ms' % (ct.mean(), np.percentile(ct, 95), ct.max()))
    print('actions:', actions, '| follow-deadlock resets:', planner.n_resets)

    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt
        P = np.array(path_xy)
        fig, ax = plt.subplots(figsize=(10, 10))
        bl = rl.to_cartesian(rl.s, rl.d_left)
        br = rl.to_cartesian(rl.s, -rl.d_right)
        ax.plot(*bl, 'k-', lw=1)
        ax.plot(*br, 'k-', lw=1)
        ax.plot(rl.x, rl.y, 'g--', lw=0.8, label='raceline')
        sc = ax.scatter(P[:, 0], P[:, 1], c=P[:, 2], s=1, cmap='viridis')
        for o in obs:
            c_, s_ = math.cos(o[2]), math.sin(o[2])
            h = o[3]
            pts = np.array([[h, h], [-h, h], [-h, -h], [h, -h], [h, h]])
            ax.plot(o[0] + c_ * pts[:, 0] - s_ * pts[:, 1], o[1] + s_ * pts[:, 0] + c_ * pts[:, 1], 'r-')
        plt.colorbar(sc, label='v [m/s]')
        ax.set_aspect('equal')
        ax.legend()
        fig.savefig(args.plot, dpi=120)
        print('saved', args.plot, '(obstacles of the last lap only)')


if __name__ == '__main__':
    main()
