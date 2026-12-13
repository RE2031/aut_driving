"""Visibility-based speed limit.

How far ahead along the path the car can see, from the laser, before a track wall
hides the path; and the speed it can still stop from within that distance.

Line of sight is checked against the track boundaries of the global waypoints
(``d_left`` / ``d_right``), the same walls the map has, so it needs no extra topic and
no ground truth: only the localised pose and the planner's path. Known obstacles also
occlude (``obs_lateral``): an obstacle hidden right behind a seen one is reported late.
"""
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np


@dataclass
class VisibilityParams:
    enabled: bool = False
    laser_offset: float = 0.27   # laser ahead of base_link [m]
    max_range: float = 10.0      # never assume more than this [m]
    step: float = 0.25           # spacing of the line-of-sight samples along the path [m]
    # an obstacle of this radius centred on the path shows if any part of it is in sight:
    # a sample counts as seen if the path point or the point this far to either side is [m]
    lateral: float = 0.2
    decel: float = 8.0           # braking the stop distance assumes [m/s^2]
    latency: float = 0.2         # reaction / actuation delay [s]
    margin: float = 0.5          # stop this far short of the end of the visible path [m]
    wall_window_behind: float = 2.0  # wall segments checked: this far behind the car ...
    wall_window_extra: float = 2.0   # ... to max_range + this ahead [m]
    # Known obstacles hide what is behind them: an obstacle 0.8 - 2.5 m behind another one
    # (the spawner's chicanes) was first detected 4.8 m ahead at 6 m/s (b3 seed 1). A sample
    # counts as hidden if it or the point this far to either side is in an obstacle's shadow
    # (a hidden obstacle that close to the path would hit the car); 0 = obstacles do not occlude.
    obs_lateral: float = 0.3
    obs_pad: float = 0.03       # added to an obstacle's radius for its shadow [m]
    obs_self: float = 0.3       # samples this close to an obstacle's edge are the obstacle's own
    # only this far behind an obstacle's centre (along s) can a hidden one sit: the spawner's
    # chicane pairs are at most 2.5 m apart [m]
    obs_shadow_len: float = 2.7


def stop_speed(dist: float, decel: float, latency: float) -> float:
    """Largest v with v * latency + v^2 / (2 decel) <= dist."""
    dist = max(dist, 0.0)
    at = decel * latency
    return float(-at + np.sqrt(at * at + 2.0 * decel * dist))


class TrackVisibility:
    def __init__(self, global_wpnts: np.ndarray, params: VisibilityParams):
        """``global_wpnts``: (N, 7) ``[x, y, vx, kappa, s, d_left, d_right]``."""
        self.p = params
        w = np.asarray(global_wpnts, dtype=float)
        x, y, s = w[:, 0], w[:, 1], w[:, 4]
        # drop a closing point that repeats the first one
        if len(s) > 2 and np.hypot(x[-1] - x[0], y[-1] - y[0]) < 1e-3:
            w, x, y, s = w[:-1], x[:-1], y[:-1], s[:-1]
        self.length = float(s[-1] + np.hypot(x[0] - x[-1], y[0] - y[-1]))
        self.s, self.x, self.y = s, x, y
        dx = np.roll(x, -1) - np.roll(x, 1)
        dy = np.roll(y, -1) - np.roll(y, 1)
        nrm = np.hypot(dx, dy)
        self.nx, self.ny = -dy / nrm, dx / nrm          # left normal
        left = np.stack([x + self.nx * w[:, 5], y + self.ny * w[:, 5]], axis=1)
        right = np.stack([x - self.nx * w[:, 6], y - self.ny * w[:, 6]], axis=1)
        # segment i joins point i to i + 1 (closed), tagged with the s of point i
        self.wa = np.concatenate([left, right])
        self.wb = np.concatenate([np.roll(left, -1, axis=0), np.roll(right, -1, axis=0)])
        self.ws = np.concatenate([s, s])
        self.last_dist = float("nan")

    def _xy(self, s: np.ndarray, d: np.ndarray) -> np.ndarray:
        s = np.mod(s, self.length)
        sp = np.append(self.s, self.length)
        px = np.interp(s, sp, np.append(self.x, self.x[0]))
        py = np.interp(s, sp, np.append(self.y, self.y[0]))
        nx = np.interp(s, sp, np.append(self.nx, self.nx[0]))
        ny = np.interp(s, sp, np.append(self.ny, self.ny[0]))
        return np.stack([px + nx * d, py + ny * d], axis=1)

    def visible_distance(self, pose: np.ndarray, s_car: float, d_car: float,
                         path_sn: Optional[np.ndarray] = None,
                         obstacles_sdr: Optional[np.ndarray] = None) -> float:
        """Arc length ahead of ``s_car`` along the path that is in line of sight [m].

        ``pose``: ``[x, y, yaw]`` of base_link in the map. ``path_sn``: ``(P, 2)`` planner
        path ``[s, d]``; without it the raceline ahead is used.
        """
        p = self.p
        ahead = np.arange(p.step, p.max_range + 1e-9, p.step)
        if path_sn is not None and len(path_sn) >= 2:
            rel = np.concatenate(([0.0], np.cumsum(np.mod(np.diff(path_sn[:, 0]), self.length))))
            rel0 = np.mod(s_car - path_sn[0, 0] + 0.5 * self.length, self.length) - 0.5 * self.length
            d_s = np.interp(rel0 + ahead, rel, path_sn[:, 1], right=path_sn[-1, 1])
        else:
            d_s = np.zeros_like(ahead)
        targets = self._xy(s_car + ahead, d_s)
        if p.lateral > 0.0:
            # the same sample shifted to either side; a sample counts as seen if any is
            tl = self._xy(s_car + ahead, d_s + p.lateral)
            tr = self._xy(s_car + ahead, d_s - p.lateral)
            targets = np.concatenate([targets, tl, tr])

        o = np.array([pose[0] + p.laser_offset * np.cos(pose[2]),
                      pose[1] + p.laser_offset * np.sin(pose[2])])
        rs = np.mod(self.ws - s_car + 0.5 * self.length, self.length) - 0.5 * self.length
        near = (rs > -p.wall_window_behind) & (rs < p.max_range + p.wall_window_extra)
        a, b = self.wa[near], self.wb[near]
        blocked = _crosses(o, targets, a, b)
        if p.lateral > 0.0:
            blocked = blocked.reshape(3, -1).all(axis=0)
        hit_w = np.flatnonzero(blocked)
        self.last_wall_dist = float(p.max_range if hit_w.size == 0 else (ahead[hit_w[0]] - p.step))
        if obstacles_sdr is not None and len(obstacles_sdr) and p.obs_lateral >= 0.0:
            blocked = blocked | self._obstacle_shadow(o, s_car, ahead, d_s, obstacles_sdr)
        hit = np.flatnonzero(blocked)
        # the first hidden sample ends the visible stretch
        dist = float(p.max_range if hit.size == 0 else (ahead[hit[0]] - p.step))
        self.last_dist = dist
        return dist

    def _obstacle_shadow(self, o, s_car, ahead, d_s, obstacles_sdr) -> np.ndarray:
        """Per sample along ``ahead``: is it, or a point ``obs_lateral`` to either side, behind
        a known obstacle as seen from ``o``."""
        p = self.p
        ob = np.asarray(obstacles_sdr, dtype=float).reshape(-1, 3)
        rel_o = np.mod(ob[:, 0] - s_car + 0.5 * self.length, self.length) - 0.5 * self.length
        keep = (rel_o > 0.0) & (rel_o < p.max_range)
        ob, rel_o_k = ob[keep], rel_o[keep]
        hidden = np.zeros(len(ahead), dtype=bool)
        if not len(ob):
            return hidden
        c = self._xy(ob[:, 0], ob[:, 1])                       # (K, 2)
        rad = ob[:, 2] + p.obs_pad
        offs = (0.0, p.obs_lateral, -p.obs_lateral) if p.obs_lateral > 0.0 else (0.0,)
        for off in offs:
            tg = self._xy(s_car + ahead, d_s + off)            # (T, 2)
            v = tg - o                                         # (T, 2)
            vv = np.maximum((v * v).sum(1), 1e-9)
            w = c - o                                          # (K, 2)
            u = (v @ w.T) / vv[:, None]                        # (T, K) projection of c on o->tg
            cx = o[0] + u * v[:, 0:1] - c[None, :, 0]
            cy = o[1] + u * v[:, 1:2] - c[None, :, 1]
            near = np.hypot(cx, cy) < rad[None, :]
            own = np.hypot(tg[:, None, 0] - c[None, :, 0], tg[:, None, 1] - c[None, :, 1]) \
                < (ob[:, 2] + p.obs_self)[None, :]
            behind = (ahead[:, None] - rel_o_k[None, :] > 0.0) & \
                     (ahead[:, None] - rel_o_k[None, :] < p.obs_shadow_len)
            hidden |= (near & (u > 0.0) & (u < 1.0) & ~own & behind).any(axis=1)
        return hidden

    def speed_limit(self, dist: float) -> float:
        return stop_speed(dist - self.p.margin, self.p.decel, self.p.latency)


def _crosses(o: np.ndarray, t: np.ndarray, a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per target: does the segment o -> t properly cross any wall segment a -> b."""
    if len(a) == 0:
        return np.zeros(len(t), dtype=bool)
    r = (t - o)[:, None, :]                  # (T, 1, 2)
    sv = (b - a)[None, :, :]                 # (1, W, 2)
    qp = (a - o)[None, :, :]                 # (1, W, 2)
    den = r[..., 0] * sv[..., 1] - r[..., 1] * sv[..., 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        tt = (qp[..., 0] * sv[..., 1] - qp[..., 1] * sv[..., 0]) / den
        uu = (qp[..., 0] * r[..., 1] - qp[..., 1] * r[..., 0]) / den
    eps = 1e-6
    hit = (np.abs(den) > 1e-12) & (tt > eps) & (tt < 1.0 - eps) & (uu >= 0.0) & (uu <= 1.0)
    return hit.any(axis=1)
