#!/usr/bin/env python3
"""Where do obstacle laps lose time? Offline, same harness as race_eval.py (random race-manager
layouts). Every control cycle: dt * (1 - v / v_profile) is the time lost against the no-obstacle
speed profile; it is summed by mode and by the limit that set the speed target (node.speed_why:
race / path / approach / tight / recover / infeasible).

usage: python3 time_loss.py <tspc_node.py> <params.yaml> --nobs 3 --seeds 0-4 [--laps 3]
       [--obs-delay 2 --cmd-delay 1 --live] [--set k:=v ...]
"""
import argparse
import collections

import numpy as np
import rclpy
import yaml

import offline_eval as h
import race_eval as R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('node_py'); ap.add_argument('params')
    ap.add_argument('--nobs', type=int, default=3); ap.add_argument('--seeds', default='0-4')
    ap.add_argument('--laps', type=int, default=3); ap.add_argument('--tmax', type=float, default=90.0)
    ap.add_argument('--obs-delay', type=int, default=2); ap.add_argument('--cmd-delay', type=int, default=1)
    ap.add_argument('--live', action='store_true')
    ap.add_argument('--set', action='append', default=[])
    a = ap.parse_args()
    rclpy.init(args=['--ros-args', '-r', '__node:=tspc_node', '--params-file', a.params,
                     '-p', f'map_dir:={h.MAP_DIR}', '-p', 'map_name:=berlin'] + sum((['-p', kv] for kv in a.set), []))
    mod = h.load_node_module(a.node_py)
    track = h.Track(f'{h.MAP_DIR}/global_waypoints.json')
    rm = yaml.safe_load(open(h.RM_PARAMS))

    lost_why = collections.Counter(); lost_mode = collections.Counter(); time_mode = collections.Counter()
    vmin_avoid = []
    state = {}
    orig = mod.MPCNode.pose_update

    def pose_update(self, msg):
        orig(self, msg)
        t = self.time.monotonic() if hasattr(self, 'time') else None
        now = mod.time.monotonic()
        last = state.get('t')
        state['t'] = now
        if last is None:
            return
        dt = now - last
        i = int(self.prev_idx) if hasattr(self, 'prev_idx') else 0
        vp = float(self.speed_profile[i])
        v = max(float(self.current_speed), 0.0)
        loss = dt * max(1.0 - v / max(vp, 0.1), 0.0)
        why = getattr(self, 'speed_why', '?')
        lost_why[why] += loss; lost_mode[self.mode] += loss; time_mode[self.mode] += dt
        if self.mode == 'AVOID':
            vmin_avoid.append(v)

    mod.MPCNode.pose_update = pose_update
    lo, hi = (int(x) for x in a.seeds.split('-')) if '-' in a.seeds else (int(a.seeds),) * 2
    laps_all = []
    for seed in range(lo, hi + 1):
        state.clear()
        sp = R.Spawner(track, seed, rm, a.nobs)
        r = R.run(mod, sp, a.laps, a.tmax, False, a.obs_delay, a.cmd_delay, a.live)
        laps_all.append((seed, r['result'], r['laps']))
    for seed, res, laps in laps_all:
        print(f"seed={seed} {res} laps={laps}")
    tot = sum(lost_why.values())
    print(f"time lost vs no-obstacle profile: {tot:.2f} s total")
    for k, v in lost_why.most_common():
        print(f"   limit {k:10s} {v:6.2f} s ({100 * v / max(tot, 1e-9):4.1f}%)")
    for k, v in lost_mode.most_common():
        print(f"   mode  {k:10s} {v:6.2f} s lost, {time_mode[k]:6.1f} s spent")
    if vmin_avoid:
        q = np.percentile(vmin_avoid, [10, 50, 90])
        print(f"   speed while in AVOID: p10 {q[0]:.2f}  p50 {q[1]:.2f}  p90 {q[2]:.2f} m/s")
    rclpy.shutdown()


if __name__ == '__main__':
    main()
