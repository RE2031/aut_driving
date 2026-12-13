"""Forward-only kinematic path search for the TOMPC bridge's deadlock escape.

The corridor TOMPC drives in models the car as a box aligned with the raceline, so a gap
that is only open to a car crossing it at an angle (a chicane pair 0.8-1 m apart, which the
obstacle spawner places on purpose) looks closed. This searches the car's real footprint and
turning radius instead: steering in five levels, 0.1 m steps, the box kept ``margin`` clear of
the obstacles (circles) and the track walls (points), expanded best progress along the
raceline first. Ported from the TSPC node's plan_ks search (no LiDAR points here: the walls
come from the raceline's track bounds).
"""
import heapq
import math
import time
from typing import List, Optional, Sequence, Tuple

import numpy as np


class EscapeSearch:
    def __init__(self, wp_x: np.ndarray, wp_y: np.ndarray, wp_s: np.ndarray,
                 wp_dl: np.ndarray, wp_dr: np.ndarray, track_length: float,
                 wheelbase: float = 0.33, max_steer: float = 0.4,
                 l_front: float = 0.29, l_rear: float = 0.29, half_width: float = 0.155,
                 max_expand: int = 6000, wall_xy: np.ndarray = None):
        """``wall_xy``: optional (W, 2) wall points from the map; replaces the walls made
        from ``wp_dl`` / ``wp_dr``, which leave out corners of the real walls (b3 seed 7:
        the search drove into a wall the bounds did not have)."""
        self.L = float(track_length)
        self.wb = wheelbase
        self.levels = np.array([-1.0, -0.5, 0.0, 0.5, 1.0]) * max_steer
        self.box = (-l_rear, l_front, half_width)
        self.max_expand = max_expand
        self.off_cost = 0.6
        self.clear_ref = 0.30  # [m] clearance below which ...
        self.clear_cost = 3.0  # ... each metre short costs this much progress
        self.yaw_cost = 0.6   # per rad of heading error to the raceline: damps the weave
        # dense raceline and wall points, 0.05 m apart
        s = np.arange(0.0, self.L, 0.05)
        x = np.interp(s, wp_s, wp_x, period=self.L)
        y = np.interp(s, wp_s, wp_y, period=self.L)
        h = np.unwrap(np.arctan2(np.gradient(y), np.gradient(x)))
        nx, ny = -np.sin(h), np.cos(h)
        dl = np.interp(s, wp_s, wp_dl, period=self.L)
        dr = np.interp(s, wp_s, wp_dr, period=self.L)
        self.s, self.x, self.y, self.h = s, x, y, h
        self.wall = np.concatenate([np.stack([x + dl * nx, y + dl * ny], 1),
                                    np.stack([x - dr * nx, y - dr * ny], 1)])
        self.wall_s = np.concatenate([s, s])
        if wall_xy is not None and len(wall_xy):
            w = np.asarray(wall_xy, float)
            # s of each wall point: its nearest raceline point
            j = np.empty(len(w), dtype=int)
            for k in range(0, len(w), 2000):
                q = w[k:k + 2000]
                j[k:k + 2000] = np.argmin((q[:, None, 0] - x[None]) ** 2 + (q[:, None, 1] - y[None]) ** 2, axis=1)
            self.wall, self.wall_s = w, s[j]

    def _rel(self, s, s0):
        return (s - s0 + 0.5 * self.L) % self.L - 0.5 * self.L

    def progress(self, x: float, y: float, s0: float, idx_window: np.ndarray) -> float:
        return self._prog_off(x, y, s0, idx_window)[0]

    def _prog_off(self, x: float, y: float, s0: float, idx_window: np.ndarray, yaw: float = None):
        """(raceline progress from s0, distance off the raceline[, heading error to it])."""
        d2 = (self.x[idx_window] - x) ** 2 + (self.y[idx_window] - y) ** 2
        k = int(np.argmin(d2))
        p, o = float(self._rel(self.s[idx_window[k]], s0)), float(math.sqrt(d2[k]))
        if yaw is None:
            return p, o
        return p, o, abs((yaw - self.h[idx_window[k]] + math.pi) % (2 * math.pi) - math.pi)

    def _clearance(self, poses: np.ndarray, pts: np.ndarray, rad: np.ndarray) -> np.ndarray:
        """Per pose: distance from the car box to the nearest point, minus that point's radius."""
        x0, x1, hw = self.box
        dx = pts[None, :, 0] - poses[:, 0:1]
        dy = pts[None, :, 1] - poses[:, 1:2]
        c, sn = np.cos(poses[:, 2:3]), np.sin(poses[:, 2:3])
        lx = c * dx + sn * dy
        ly = -sn * dx + c * dy
        d = np.hypot(np.maximum(np.maximum(x0 - lx, lx - x1), 0.0), np.maximum(np.abs(ly) - hw, 0.0))
        return (d - rad[None, :]).min(axis=1)

    SIDE_WIN = 0.15   # [m] beyond the obstacle radius, along the raceline, where sides hold

    def _wrong_side(self, b, side_chk) -> bool:
        """True if node ``b`` (and the car's front, l_front ahead) is beside a sided obstacle
        on its other side."""
        fx = b[0] + self.box[1] * math.cos(b[2])
        fy = b[1] + self.box[1] * math.sin(b[2])
        for ox, oy, c, sn, win, sd in side_chk:
            for px, py in ((b[0], b[1]), (fx, fy)):
                dx, dy = px - ox, py - oy
                if abs(c * dx + sn * dy) < win and sd * (-sn * dx + c * dy) < 0.0:
                    return True
        return False

    def path_sides_ok(self, path: np.ndarray, obstacles_xyr, sides) -> bool:
        """True if no pose of ``path`` passes a sided obstacle on its other side."""
        chk = []
        for (ox, oy, orr), sd in zip(obstacles_xyr, sides):
            if sd:
                j = int(np.argmin((self.x - ox) ** 2 + (self.y - oy) ** 2))
                chk.append((ox, oy, math.cos(self.h[j]), math.sin(self.h[j]), orr + self.SIDE_WIN, float(sd)))
        return not chk or not any(self._wrong_side(q, chk) for q in path[:, :3])

    def search(self, pose: Sequence[float], s_car: float, steer_now: float, moving: bool,
               obstacles_xyr: List[Tuple[float, float, float]], goal_rel: float,
               margin: float, goal_yaw: float = 0.35, goal_n: float = 0.8,
               deadline: Optional[float] = None,
               sides: Optional[Sequence[int]] = None) -> Optional[np.ndarray]:
        """``(K, 4)`` ``[x, y, yaw, steer]`` from ``pose`` to ``goal_rel`` metres of raceline
        progress, or None.

        ``sides``: optional, one per obstacle: +1 pass it on its left (raceline normal), -1 on
        its right, 0 either. Best first on progress, the search takes the first gap it reaches:
        at a 0.03 m margin that was the 0.3 m slot between a blind-corner obstacle and the inner
        wall, with 1.2 m open on the other side, and the car's nose touched the wall
        (b21 seed 2026)."""
        x0, y0, yaw0 = (float(v) for v in pose[:3])
        # by distance, not by s: a map wall point takes the s of its nearest raceline point, so
        # the wall between two neighbouring stretches of track can carry the other stretch's s
        # and drop out of an s window (b5 seed 42: the search drove through it)
        reach = goal_rel + 4.5
        wm = (self.wall[:, 0] - x0) ** 2 + (self.wall[:, 1] - y0) ** 2 < reach * reach
        pts = [self.wall[wm]]
        rad = [np.zeros(int(wm.sum()))]
        if obstacles_xyr:
            o = np.asarray(obstacles_xyr, dtype=float).reshape(-1, 3)
            pts.append(o[:, :2])
            rad.append(o[:, 2])
        P = np.concatenate(pts)
        R = np.concatenate(rad)
        side_chk = []
        if sides is not None and obstacles_xyr:
            for (ox, oy, orr), sd in zip(o, sides):
                if sd:
                    j = int(np.argmin((self.x - ox) ** 2 + (self.y - oy) ** 2))
                    side_chk.append((ox, oy, math.cos(self.h[j]), math.sin(self.h[j]),
                                     orr + self.SIDE_WIN, float(sd)))
        rel_c = self._rel(self.s, s_car)
        idx_window = np.flatnonzero((rel_c > -1.5) & (rel_c < goal_rel + 4.0))
        rel_w = rel_c[idx_window]
        if len(idx_window) < 3 or len(P) == 0:
            return None
        DS = 0.05
        wb = self.wb
        levels = self.levels
        # the points within 1 m of a node, from a 0.5 m grid instead of all points every
        # expansion: the full scan was most of the time of a 0.3 s search, and the 0.15 s
        # budget while moving ran out before a path that existed was found (b17 seed 7)
        CELL = 0.5
        gx0, gy0 = float(P[:, 0].min()), float(P[:, 1].min())
        ci = np.floor((P[:, 0] - gx0) / CELL).astype(int)
        cj = np.floor((P[:, 1] - gy0) / CELL).astype(int)
        grid = {}
        for k, key in enumerate(zip(ci.tolist(), cj.tolist())):
            grid.setdefault(key, []).append(k)
        grid = {k: np.array(v) for k, v in grid.items()}
        near_cache = {}

        def near_pts(x, y):
            key = (int(math.floor((x - gx0) / CELL)), int(math.floor((y - gy0) / CELL)))
            hit = near_cache.get(key)
            if hit is None:
                ids = [grid[(key[0] + a, key[1] + b)] for a in (-2, -1, 0, 1, 2)
                       for b in (-2, -1, 0, 1, 2) if (key[0] + a, key[1] + b) in grid]
                ids = np.concatenate(ids) if ids else np.zeros(0, dtype=int)
                hit = near_cache[key] = (P[ids], R[ids])
            Pc, Rc = hit
            m = (Pc[:, 0] - x) ** 2 + (Pc[:, 1] - y) ** 2 < 1.0
            return Pc[m], Rc[m]

        def step(x, y, yaw, dl):
            if dl == 0.0:
                return x + DS * math.cos(yaw), y + DS * math.sin(yaw), yaw
            rr = wb / math.tan(dl)
            th = DS / rr
            return (x + rr * (math.sin(yaw + th) - math.sin(yaw)),
                    y - rr * (math.cos(yaw + th) - math.cos(yaw)), yaw + th)

        g0 = float(self._clearance(np.array([[x0, y0, yaw0]]), P, R)[0])
        lvl0 = int(np.argmin(np.abs(levels - steer_now)))
        # (x, y, yaw, level, parent, floor): a car already closer than margin may go on as long
        # as it does not get closer still (it must be able to drive out of where it stands)
        nodes = [(x0, y0, yaw0, lvl0, -1, min(margin, g0))]
        # best first on progress, less off_cost per metre off the raceline: on progress alone
        # the search swung far out (1.9 m) and could not get back to the line in time
        p0, o0 = self._prog_off(x0, y0, s_car, idx_window)
        prog = [p0]
        heap = [(-(p0 - self.off_cost * o0), 0)]
        seen = set()
        n_exp = 0
        found = None
        while heap and n_exp < self.max_expand:
            # a failing search ran up to ~0.5 s a margin and blocked the control loop for
            # 0.8 s at 2.8 m/s into the hairpin wall (b14 seed 7): stop at the deadline
            if deadline is not None and (n_exp & 31) == 0 and time.perf_counter() > deadline:
                break
            _key, ni = heapq.heappop(heap)
            n_exp += 1
            x, y, yaw, lv, _, fl = nodes[ni]
            if prog[ni] >= goal_rel:
                # arrive lined up with the track: handing a car pointed at the wall back to the
                # racing controller put it into the hairpin's inner wall (t55)
                loc = idx_window[np.abs(rel_w - prog[ni]) < 0.7]
                loc = loc if len(loc) else idx_window
                j = loc[int(np.argmin((self.x[loc] - x) ** 2 + (self.y[loc] - y) ** 2))]
                # and near the raceline: handed back 1.9 m off it inside the hairpin, the racing
                # controller failed and pure pursuit aimed through the inner wall (b6 seed 1)
                if (abs((yaw - self.h[j] + math.pi) % (2 * math.pi) - math.pi) <= goal_yaw
                        and math.hypot(x - self.x[j], y - self.y[j]) <= goal_n):
                    found = ni
                    break
            Pn, Rn = near_pts(x, y)
            kids, poses = [], []
            nls = range(len(levels)) if (ni == 0 and not moving) else (lv - 1, lv, lv + 1)
            for nl in nls:
                if nl < 0 or nl >= len(levels):
                    continue
                a = step(x, y, yaw, levels[nl])
                b = step(*a, levels[nl])
                kids.append((b, nl))
                poses.append(a)
                poses.append(b)
            gk = (self._clearance(np.array(poses), Pn, Rn).reshape(-1, 2).min(axis=1)
                  if len(Pn) else np.full(len(kids), math.inf))
            need = margin if fl >= margin else max(fl - 0.003, 0.0)
            loc = idx_window[np.abs(rel_w - prog[ni]) < 0.7]
            loc = loc if len(loc) else idx_window
            for (b, nl), gc in zip(kids, gk):
                if gc < need:
                    continue
                if side_chk and self._wrong_side(b, side_chk):
                    continue
                key = (round(b[0] / 0.04), round(b[1] / 0.04), round(b[2] / 0.07), nl)
                if key in seen:
                    continue
                seen.add(key)
                nodes.append((b[0], b[1], b[2], nl, ni, min(margin, max(float(gc), fl))))
                # progress measured near the parent's: over the whole window a pose swung out
                # of the hairpin matched its exit leg, jumped ahead and the search drove the
                # loop the wrong way round (b13 seed 7)
                pb, ob, yb = self._prog_off(b[0], b[1], s_car, loc, b[2])
                prog.append(pb)
                # and less for a tight squeeze: live the path is tracked to ~0.1 m, so a path
                # 0.12 m off the wall beside an obstacle touched it while the other side was
                # wide open (b12 seed 2026)
                tight = max(self.clear_ref - float(gc), 0.0)
                heapq.heappush(heap, (-(pb - self.off_cost * ob - self.yaw_cost * yb
                                        - self.clear_cost * tight), len(nodes) - 1))
        if found is None:
            return None
        chain = []
        ni = found
        while ni >= 0:
            chain.append(nodes[ni])
            ni = nodes[ni][4]
        chain.reverse()
        out = [(x0, y0, yaw0, float(levels[chain[1][3]]) if len(chain) > 1 else 0.0)]
        for k in range(1, len(chain)):
            x, y, yaw = chain[k - 1][0], chain[k - 1][1], chain[k - 1][2]
            dl = float(levels[chain[k][3]])
            for _ in range(2):
                x, y, yaw = step(x, y, yaw, dl)
                out.append((x, y, yaw, dl))
        return np.array(out)
