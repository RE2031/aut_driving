"""
Track utilities shared by the ROS node and the offline test.

* Raceline: race_stack global waypoints (f110_msgs/Wpnt list or global_waypoints.json),
  0.1 m spacing, psi in ENU (atan2), d_left / d_right = distance raceline -> track bound.
* graph_ltpl wants a "traj_ltpl_cl" csv: reference line + normal vectors (pointing RIGHT) +
  widths + alpha (raceline offset along the normal) + raceline s/psi/kappa/vx/ax.

We use the raceline itself as graph_ltpl's reference line (alpha = 0). That way
  * graph_ltpl's lateral coordinate == race_stack Frenet d (with flipped sign),
  * graph_ltpl's s == race_stack Frenet s,
and the normals of the raceline cross much later than those of the centerline in berlin's
hairpins (raceline kappa_max ~1.06 1/m vs centerline ~2.9 1/m).
"""
import json
import numpy as np


# ----------------------------------------------------------------------------------------------
# raceline container
# ----------------------------------------------------------------------------------------------
class Raceline:
    """Closed raceline, last point != first point (open array, wraps implicitly)."""

    def __init__(self, x, y, d_left, d_right, vx, ax, kappa=None):
        x = np.asarray(x, float)
        y = np.asarray(y, float)
        # drop closing duplicate
        if np.hypot(x[-1] - x[0], y[-1] - y[0]) < 1e-3:
            sl = slice(0, -1)
        else:
            sl = slice(0, None)
        self.x = x[sl]
        self.y = y[sl]
        self.d_left = np.asarray(d_left, float)[sl]
        self.d_right = np.asarray(d_right, float)[sl]
        self.vx = np.asarray(vx, float)[sl]
        self.ax = np.asarray(ax, float)[sl]
        self.n = self.x.size

        dx = np.diff(np.append(self.x, self.x[0]))
        dy = np.diff(np.append(self.y, self.y[0]))
        self.seg_len = np.hypot(dx, dy)                       # i -> i+1 (last: n-1 -> 0)
        self.s = np.concatenate(([0.0], np.cumsum(self.seg_len)[:-1]))
        self.length = float(np.sum(self.seg_len))

        # heading (ENU) by central differences on the closed loop
        xp, xm = np.roll(self.x, -1), np.roll(self.x, 1)
        yp, ym = np.roll(self.y, -1), np.roll(self.y, 1)
        self.psi = np.arctan2(yp - ym, xp - xm)
        if kappa is None:
            # numeric curvature (positive = left turn), lightly smoothed
            dpsi = np.angle(np.exp(1j * (np.roll(self.psi, -1) - np.roll(self.psi, 1))))
            ds = np.roll(self.seg_len, 1) + self.seg_len
            k = dpsi / np.maximum(ds, 1e-6)
            w = 7
            self.kappa = np.convolve(np.concatenate((k[-w:], k, k[:w])), np.ones(2 * w + 1) / (2 * w + 1),
                                     mode='same')[w:-w]
        else:
            self.kappa = np.asarray(kappa, float)[sl]

        # unit tangent, left normal
        self.tx, self.ty = np.cos(self.psi), np.sin(self.psi)
        self.nlx, self.nly = -self.ty, self.tx

        self._last_idx = None

    # ------------------------------------------------------------------------------------------
    @classmethod
    def from_wpnts(cls, wpnts):
        """wpnts: iterable of f110_msgs/Wpnt OR dicts with the same field names."""
        def g(w, k):
            return w[k] if isinstance(w, dict) else getattr(w, k)
        cols = {k: [g(w, k) for w in wpnts]
                for k in ('x_m', 'y_m', 'd_left', 'd_right', 'vx_mps', 'ax_mps2', 'kappa_radpm')}
        return cls(cols['x_m'], cols['y_m'], cols['d_left'], cols['d_right'],
                   cols['vx_mps'], cols['ax_mps2'], cols['kappa_radpm'])

    @classmethod
    def from_json(cls, path, key='global_traj_wpnts_iqp'):
        with open(path) as fh:
            d = json.load(fh)
        return cls.from_wpnts(d[key]['wpnts'])

    # ------------------------------------------------------------------------------------------
    # Frenet helpers (d > 0 = left, like race_stack)
    # ------------------------------------------------------------------------------------------
    def _nearest_idx(self, x, y, hint=None, window=60):
        if hint is None:
            d2 = (self.x - x) ** 2 + (self.y - y) ** 2
            return int(np.argmin(d2))
        idx = (hint + np.arange(-window, window + 1)) % self.n
        d2 = (self.x[idx] - x) ** 2 + (self.y[idx] - y) ** 2
        return int(idx[np.argmin(d2)])

    def to_frenet(self, x, y, hint=None):
        """Returns s, d (scalar) and nearest index."""
        i = self._nearest_idx(x, y, hint)
        best = None
        for j in (i - 1, i):  # segment j -> j+1
            j %= self.n
            jn = (j + 1) % self.n
            sx, sy = self.x[jn] - self.x[j], self.y[jn] - self.y[j]
            L2 = sx * sx + sy * sy
            t = np.clip(((x - self.x[j]) * sx + (y - self.y[j]) * sy) / max(L2, 1e-12), 0.0, 1.0)
            px, py = self.x[j] + t * sx, self.y[j] + t * sy
            dist2 = (x - px) ** 2 + (y - py) ** 2
            if best is None or dist2 < best[0]:
                cross = sx * (y - self.y[j]) - sy * (x - self.x[j])
                d = np.sign(cross) * np.sqrt(dist2)
                s = self.s[j] + t * self.seg_len[j]
                best = (dist2, s % self.length, d)
        return best[1], best[2], i

    def to_frenet_array(self, xs, ys):
        s_out = np.empty(len(xs))
        d_out = np.empty(len(xs))
        hint = None
        for k, (x, y) in enumerate(zip(xs, ys)):
            s_out[k], d_out[k], hint = self.to_frenet(x, y, hint)
        return s_out, d_out

    def interp(self, s, arr):
        """Periodic linear interpolation of a per-point array at arc length s."""
        s = np.mod(s, self.length)
        s_ext = np.append(self.s, self.length)
        a_ext = np.append(arr, arr[0])
        return np.interp(s, s_ext, a_ext)

    def to_cartesian(self, s, d):
        s = np.mod(np.asarray(s, float), self.length)
        idx = np.searchsorted(self.s, s, side='right') - 1
        idx = np.clip(idx, 0, self.n - 1)
        t = (s - self.s[idx]) / np.maximum(self.seg_len[idx], 1e-9)
        jn = (idx + 1) % self.n
        bx = self.x[idx] + t * (self.x[jn] - self.x[idx])
        by = self.y[idx] + t * (self.y[jn] - self.y[idx])
        nlx = self.interp(s, self.nlx)
        nly = self.interp(s, self.nly)
        nn = np.maximum(np.hypot(nlx, nly), 1e-9)
        return bx + d * nlx / nn, by + d * nly / nn


# ----------------------------------------------------------------------------------------------
# graph_ltpl input csv
# ----------------------------------------------------------------------------------------------
def write_ltpl_csv(rl: Raceline, path: str, bound_margin: float = 0.0, normal_cross_safety: float = 0.9):
    """
    Write graph_ltpl's traj_ltpl_cl csv with the raceline as reference line (alpha = 0).

    :param bound_margin:        extra margin [m] subtracted from both widths (graph_ltpl already keeps
                                veh_width/2 from the bounds, this is on top of that)
    :param normal_cross_safety: on the inner side of a curve, the normals of the reference line cross at
                                1/|kappa|. The width on that side is clipped to safety/|kappa|.
    """
    # normal pointing to the RIGHT (graph_ltpl convention: bound_right = ref + n * w_right)
    nrx, nry = rl.ty, -rl.tx
    w_left = np.maximum(rl.d_left - bound_margin, 0.05)
    w_right = np.maximum(rl.d_right - bound_margin, 0.05)

    # inner side: kappa > 0 (left turn) -> centre of curvature on the left
    with np.errstate(divide='ignore'):
        r_lim = normal_cross_safety / np.maximum(np.abs(rl.kappa), 1e-6)
    left_turn = rl.kappa > 0
    n_clip_l = int(np.sum(left_turn & (w_left > r_lim)))
    n_clip_r = int(np.sum(~left_turn & (w_right > r_lim)))
    w_left = np.where(left_turn, np.minimum(w_left, r_lim), w_left)
    w_right = np.where(~left_turn, np.minimum(w_right, r_lim), w_right)

    psi_tum = np.mod(rl.psi - np.pi / 2 + np.pi, 2 * np.pi) - np.pi   # north = 0
    s = rl.s
    rows = np.column_stack((rl.x, rl.y, w_right, w_left, nrx, nry, np.zeros(rl.n), s, psi_tum,
                            rl.kappa, rl.vx, rl.ax))
    closing = rows[0].copy()
    closing[7] = rl.length
    rows = np.vstack((rows, closing))

    header = ("x_ref_m; y_ref_m; width_right_m; width_left_m; x_normvec_m; y_normvec_m; alpha_m; "
              "s_racetraj_m; psi_racetraj_rad; kappa_racetraj_radpm; vx_racetraj_mps; ax_racetraj_mps2")
    with open(path, 'w') as fh:
        fh.write("# generated by graph_ltpl_ros from race_stack global waypoints\n")
        fh.write("# reference line == raceline (alpha = 0)\n")
        fh.write("# " + header + "\n")
        for r in rows:
            fh.write("; ".join("%.7f" % v for v in r) + "\n")
    return n_clip_l, n_clip_r
