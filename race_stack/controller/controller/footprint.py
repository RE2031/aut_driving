"""Lateral room for the car's real collision box, from the map.

The track bound rows of the MPC keep the tracked point (the car's pose) a fixed
distance from the walls. f1tenth_gym however judges a collision on a box around the
LiDAR (0.27 m ahead of the pose), half as long as lf + lr and as wide as the car:
relative to the pose that box spans 0.105 .. 0.435 m forward and +-0.155 m sideways.
Its front corners reach further than the point margin assumes, most of all with the
car yawed to the track in a tight corner, where they clipped the inner wall at speed
(b2 seeds 7 and 42, lap 8).

``FootprintBounds`` tabulates, for every ``s`` along the raceline and a range of
heading errors ``theta``, the interval of ``n`` in which that box keeps ``clearance``
from every occupied map cell (contiguous with the raceline, or with the nearest free
``n``). The MPC intersects its per-node ``n`` bounds with the interval at the heading
it predicted for that node in the previous solve.
"""
from __future__ import annotations

import hashlib
import os
from typing import Optional, Tuple

import numpy as np


def _edt(occupied: np.ndarray) -> np.ndarray:
    from scipy.ndimage import distance_transform_edt
    return distance_transform_edt(~occupied)


class FootprintBounds:
    def __init__(self, wp_x, wp_y, wp_s, track_length: float,
                 occupied: np.ndarray, resolution: float, origin_xy,
                 box=(0.105, 0.435, 0.155), clearance: float = 0.06,
                 theta_max: float = 0.6, theta_step: float = 0.1,
                 ds: float = 0.05, dn: float = 0.02, n_max: float = 3.0,
                 cache_dir: Optional[str] = None):
        """``occupied``: (H, W) bool, row 0 at ``origin_xy`` (OccupancyGrid order)."""
        self.L = float(track_length)
        self.ds = ds
        self.thetas = np.arange(-theta_max, theta_max + 1e-9, theta_step)
        self.theta_step = theta_step
        s_dense = np.arange(0.0, self.L, ds)
        wp_s = np.asarray(wp_s, float)
        x = np.interp(s_dense, wp_s, wp_x, period=self.L)
        y = np.interp(s_dense, wp_s, wp_y, period=self.L)
        h = np.arctan2(np.roll(y, -1) - np.roll(y, 1), np.roll(x, -1) - np.roll(x, 1))
        key = hashlib.sha1(np.ascontiguousarray(occupied).tobytes() + np.array(
            [resolution, *origin_xy, *box, clearance, theta_max, theta_step, ds, dn, n_max,
             *x[::20], *y[::20]]).tobytes()).hexdigest()[:16]
        path = os.path.join(os.path.expanduser(cache_dir), f"footprint_{key}.npz") if cache_dir else None
        if path and os.path.exists(path):
            z = np.load(path)
            self.lo, self.hi = z["lo"], z["hi"]
            return
        self.lo, self.hi = self._build(x, y, h, occupied, resolution, origin_xy, box,
                                       clearance, dn, n_max)
        if path:
            os.makedirs(os.path.dirname(path), exist_ok=True)
            np.savez(path, lo=self.lo, hi=self.hi)

    def _build(self, x, y, h, occupied, res, origin, box, clearance, dn, n_max):
        dist = _edt(np.asarray(occupied, bool)) * res
        H, W = dist.shape
        c0, c1, hw = box
        # box outline, every ~2 cm
        nu = max(2, int(np.ceil((c1 - c0) / 0.02)) + 1)
        nv = max(2, int(np.ceil(2 * hw / 0.02)) + 1)
        u = np.linspace(c0, c1, nu)
        v = np.linspace(-hw, hw, nv)
        pu = np.concatenate([u, u, np.full(nv, c0), np.full(nv, c1)])
        pv = np.concatenate([np.full(nu, -hw), np.full(nu, hw), v, v])
        ns = np.arange(-n_max, n_max + 1e-9, dn)
        i0 = int(np.argmin(np.abs(ns)))
        S, T = len(x), len(self.thetas)
        lo = np.full((S, T), np.nan)
        hi = np.full((S, T), np.nan)
        for i in range(S):
            nx, ny = -np.sin(h[i]), np.cos(h[i])
            bx = x[i] + ns * nx                      # (Nn,)
            by = y[i] + ns * ny
            yaw = h[i] + self.thetas                 # (T,)
            cy, sy = np.cos(yaw), np.sin(yaw)
            wx = bx[None, :, None] + cy[:, None, None] * pu - sy[:, None, None] * pv
            wy = by[None, :, None] + sy[:, None, None] * pu + cy[:, None, None] * pv
            ci = np.floor((wx - origin[0]) / res).astype(int)
            ri = np.floor((wy - origin[1]) / res).astype(int)
            inside = (ci >= 0) & (ci < W) & (ri >= 0) & (ri < H)
            d = np.where(inside, dist[ri.clip(0, H - 1), ci.clip(0, W - 1)], 0.0)
            ok = d.min(axis=2) >= clearance + 0.5 * res   # (T, Nn)
            for t in range(T):
                row = ok[t]
                if not row.any():
                    continue
                if row[i0]:
                    j = i0
                else:   # the raceline itself is too close: take the nearest free n
                    free = np.flatnonzero(row)
                    j = int(free[np.argmin(np.abs(free - i0))])
                a = j
                while a > 0 and row[a - 1]:
                    a -= 1
                b = j
                while b < len(row) - 1 and row[b + 1]:
                    b += 1
                lo[i, t], hi[i, t] = ns[a], ns[b]
        # a heading with no room at all: borrow the nearest heading's interval
        for t in range(T):
            bad = np.isnan(lo[:, t])
            if not bad.any():
                continue
            for dt in range(1, T):
                for tt in (t - dt, t + dt):
                    if 0 <= tt < T:
                        fill = bad & ~np.isnan(lo[:, tt])
                        lo[fill, t], hi[fill, t] = lo[fill, tt], hi[fill, tt]
                        bad &= ~fill
                if not bad.any():
                    break
        lo = np.nan_to_num(lo, nan=-np.inf)
        hi = np.nan_to_num(hi, nan=np.inf)
        return lo, hi

    def bounds(self, s_nodes: np.ndarray, theta_nodes: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """``(lo, hi)`` per node; the tighter of the two tabulated headings around each."""
        i = np.round(np.mod(s_nodes, self.L) / self.ds).astype(int) % len(self.lo)
        th = np.clip(theta_nodes, self.thetas[0], self.thetas[-1])
        f = (th - self.thetas[0]) / self.theta_step
        a = np.floor(f).astype(int).clip(0, len(self.thetas) - 1)
        b = np.minimum(a + 1, len(self.thetas) - 1)
        lo = np.maximum(self.lo[i, a], self.lo[i, b])
        hi = np.minimum(self.hi[i, a], self.hi[i, b])
        return lo, hi


def occupied_from_png(png: str, yaml_path: str):
    """Occupancy (OccupancyGrid row order), resolution and origin from a map_server pair."""
    import yaml
    from PIL import Image
    m = yaml.safe_load(open(yaml_path))
    img = np.asarray(Image.open(png).convert("L"), dtype=float) / 255.0
    occ_p = (1.0 - img) if not m.get("negate", 0) else img
    occupied = occ_p > float(m.get("free_thresh", 0.196))   # unknown counts as wall
    return occupied[::-1], float(m["resolution"]), tuple(m["origin"][:2])


def wall_points(occupied: np.ndarray, resolution: float, origin_xy, wp_x, wp_y,
                max_dist: float = 6.0) -> np.ndarray:
    """(W, 2) centres of the occupied cells that touch a free one, within ``max_dist`` of
    the raceline: the walls as the simulator's LiDAR (and collision check) sees them. 3 m
    left out the right wall before the finish line (d_right ~2.8 m; b5 seed 42)."""
    occ = np.asarray(occupied, bool)
    free = ~occ
    edge = occ & (np.roll(free, 1, 0) | np.roll(free, -1, 0) | np.roll(free, 1, 1) | np.roll(free, -1, 1))
    r, c = np.nonzero(edge)
    pts = np.stack([origin_xy[0] + (c + 0.5) * resolution, origin_xy[1] + (r + 0.5) * resolution], 1)
    from scipy.spatial import cKDTree
    d, _ = cKDTree(np.stack([wp_x, wp_y], 1)).query(pts)
    return pts[d <= max_dist]
