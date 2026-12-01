#!/usr/bin/env python3
"""Cycle-by-cycle trace of one fixed-obstacle case (offline, same harness as race_eval.py).
Is the avoidance PATH itself too close to a wall (planner), or does the car leave it (tracker)?

usage: python3 trace_case.py <tspc_node.py> <params.yaml> --cand s039d-02t1 [--from 15 --to 26]
       [--obs-delay 2 --cmd-delay 1 --live] [--set k:=v ...]
"""
import argparse
import math

import numpy as np
import rclpy
import yaml

import offline_eval as h
import race_eval as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('node_py'); ap.add_argument('params')
    ap.add_argument('--cand', default='', help='one fixed candidate id, or empty: --seed/--nobs random layouts')
    ap.add_argument('--seed', type=int, default=0); ap.add_argument('--nobs', type=int, default=1)
    ap.add_argument('--tail', type=float, default=0.0, help='only print the last TAIL seconds (stuck cases)')
    ap.add_argument('--from', dest='s_from', type=float, default=15.0)
    ap.add_argument('--to', dest='s_to', type=float, default=26.0)
    ap.add_argument('--obs-delay', type=int, default=2); ap.add_argument('--cmd-delay', type=int, default=1)
    ap.add_argument('--live', action='store_true'); ap.add_argument('--laps', type=int, default=1)
    ap.add_argument('--set', action='append', default=[])
    ap.add_argument('--png', default='')
    a = ap.parse_args()
    rclpy.init(args=['--ros-args', '-r', '__node:=tspc_node', '--params-file', a.params,
                     '-p', f'map_dir:={h.MAP_DIR}', '-p', 'map_name:=berlin'] + sum((['-p', kv] for kv in a.set), []))
    mod = h.load_node_module(a.node_py)
    track = h.Track(f'{h.MAP_DIR}/global_waypoints.json')
    rm = yaml.safe_load(open(h.RM_PARAMS))
    if a.cand:
        sp = R.Spawner(track, 0, rm, 1)
        sp.fixed = next(c for c in sp.cands if c.id == a.cand)
        c = sp.fixed
        print(f"obstacle {c.id}: s={c.s:.2f} d={c.d:+.2f} theta={math.degrees(c.theta):.0f} side={c.side} severity={c.severity:.2f}")
    else:
        sp = R.Spawner(track, a.seed, rm, a.nobs)
        orig_place = sp.place
        def place():
            recipe, chosen = orig_place()
            print('layout:', recipe, ' '.join(f"{q.id}(s={q.s:.1f},d={q.d:+.2f},{q.side})" for q in chosen))
            return recipe, chosen
        sp.place = place
        c = None

    rows = []
    orig_pose_update = mod.MPCNode.pose_update
    orig_build_window = mod.MPCNode.build_window
    orig_active = mod.MPCNode.build_active_path

    def build_window(self, state):
        self._win = orig_build_window(self, state)
        return self._win

    def build_active_path(self, win, off):
        self._path = orig_active(self, win, off)
        return self._path

    def pose_update(self, msg):
        orig_pose_update(self, msg)
        w, p = self._win, self._path
        s = float(w['s_ego_g'])
        if not (a.s_from <= s <= a.s_to):
            return
        cum, off = p['cum'], p['off']
        o0 = float(off[0]) if off.size else 0.0
        o1 = float(np.interp(1.0, cum, off)) if off.size else 0.0
        wall = float(self.map_wall_distance(np.array([[self.current_x, self.current_y]]))[0]) \
            if self.wall_dist is not None else float('nan')
        k = int(np.argmin(np.abs(w['s'] - 0.0))) if 's' in w else 0
        self._traj.append((self.current_x, self.current_y, self.current_yaw, p['x'].copy(), p['y'].copy()))
        if self.wall_dist is not None and self.mode == 'AVOID':
            # wall distance of the planned path (next 2 m): at the reference point vs at the car's front,
            # where the simulator's collision box sits (centred 0.27 m ahead, front edge 0.435 m ahead)
            m = p['cum'] <= 2.0
            px, py = p['x'][m], p['y'][m]
            if px.size > 2:
                tx, ty = np.gradient(px), np.gradient(py); n = np.hypot(tx, ty) + 1e-9; tx, ty = tx / n, ty / n
                out = []
                for f in (0.0, 0.27, 0.435):
                    out.append(float(np.min(self.map_wall_distance(np.stack([px + f * tx, py + f * ty], 1)))))
                self._fp.append((s,) + tuple(out))
        rows.append((s, float(w['d_ego']), o0, o1, self.mode, self.current_speed,
                     self.drive_pub.last.drive.speed, self.drive_pub.last.drive.steering_angle, self.path_steer,
                     wall, getattr(self, 'recovering', False), self.plan_relaxed,
                     float(self.plan_min_clear) if math.isfinite(self.plan_min_clear) else 9.9))

    mod.MPCNode._traj = []
    mod.MPCNode._fp = []
    mod.MPCNode.pose_update = pose_update
    mod.MPCNode.build_window = build_window
    mod.MPCNode.build_active_path = build_active_path
    r = R.run(mod, sp, a.laps, 40.0, False, a.obs_delay, a.cmd_delay, a.live)
    print("result:", r['result'])
    print("   s     d_car  plan@0 plan@1m  mode    v   v_cmd  steer  path_st  wall_m  rec relax minclr")
    for row in rows[::2]:
        s, d, o0, o1, m, v, vc, st, ps, wl, rec, rel, mc = row
        print(f"{s:6.2f} {d:+.3f} {o0:+.3f} {o1:+.3f}  {m:6s} {v:4.1f} {vc:4.1f} {st:+.3f} {ps:+.3f}  {wl:5.2f}  {int(rec)}   {int(rel)}   {mc:4.2f}")
    if mod.MPCNode._fp:
        print("planned path, min wall distance over the next 2 m [m]:  s   at ref point / at +0.27 m / at +0.435 m")
        for row in mod.MPCNode._fp[::4]:
            print("   %6.2f   %.3f / %.3f / %.3f" % row)
    if a.png and c is not None:
        plot(a.png, mod.MPCNode._traj, c, track)
    rclpy.shutdown()


def plot(png, traj, c, track):
    import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
    from PIL import Image
    meta = yaml.safe_load(open(f'{h.MAP_DIR}/berlin.yaml'))
    img = np.array(Image.open(f"{h.MAP_DIR}/{meta['image']}").convert('L'))
    res, ox, oy = meta['resolution'], meta['origin'][0], meta['origin'][1]
    H = img.shape[0]
    xs = np.array([t[0] for t in traj]); ys = np.array([t[1] for t in traj])
    cx, cy = xs[-1], ys[-1]; R = 1.4
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(img, cmap='gray', origin='upper', extent=[ox, ox + img.shape[1] * res, oy, oy + H * res])
    ax.plot(track.x, track.y, 'r-', lw=1, label='raceline')
    ax.plot(xs, ys, 'b.-', ms=2, lw=0.8, label='car (ref point)')
    for k in range(0, len(traj), 4):            # car body outline 0.58 x 0.2032 around the ref point
        x, y, yaw = traj[k][:3]
        L, W = 0.58, 0.2032
        pts = np.array([[L/2, W/2], [L/2, -W/2], [-L/2, -W/2], [-L/2, W/2], [L/2, W/2]])
        R2 = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
        q = pts @ R2.T + [x, y]
        ax.plot(q[:, 0], q[:, 1], 'c-', lw=0.6)
    for k in range(0, len(traj), 8):
        ax.plot(traj[k][3], traj[k][4], 'g-', lw=0.6, alpha=0.6)
    hs = 0.15
    sq = np.array([[hs, hs], [hs, -hs], [-hs, -hs], [-hs, hs], [hs, hs]])
    Rc = np.array([[np.cos(c.theta), -np.sin(c.theta)], [np.sin(c.theta), np.cos(c.theta)]])
    q = sq @ Rc.T + [c.x, c.y]
    ax.fill(q[:, 0], q[:, 1], color='orange', label='obstacle')
    ax.set_xlim(cx - R, cx + R); ax.set_ylim(cy - R, cy + R); ax.set_aspect('equal'); ax.legend(loc='lower left', fontsize=8)
    ax.set_title(f'{c.id}  (green: planned paths, cyan: car body)')
    fig.savefig(png, dpi=110)


if __name__ == '__main__':
    main()
