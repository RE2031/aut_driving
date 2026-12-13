"""
ROS-free wrapper around TUM graph_ltpl (GraphBasedLocalTrajectoryPlanner).

Used by the ROS2 node (graph_ltpl_node.py) and by scripts/offline_test.py, so the same code path
can be checked without ROS.
"""
import os
# graph_ltpl docs: keep openblas from grabbing all cores (must happen before numpy import)
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import logging
import shutil
import time
import numpy as np

import graph_ltpl
from graph_ltpl_ros.track import Raceline, write_ltpl_csv

DEFAULTS = dict(
    # vehicle model for the forward-backward velocity planner
    veh_mass=3.5,            # kg
    veh_dragcoeff=0.0136,    # 0.5 * rho * cw * A  [kg/m]
    veh_dyn_model_exp=1.0,   # 1.0 .. 2.0 (1 = diamond gg, 2 = circle)
    ax_max=8.0,              # m/s^2 longitudinal limit used by graph_ltpl's velocity planner
    ay_max=9.0,              # m/s^2 lateral limit
    ax_max_machine=8.0,      # m/s^2 motor limit (constant over speed)
    vel_max=12.0,            # m/s
    gg_scale=1.0,
    safety_d=0.8,            # m, follow distance to an object ahead (follow mode)
    # obstacles
    obstacle_radius=0.22,    # m, used when the obstacle message has no size (0.30 m square -> 0.21)
    obstacle_inflation=0.03, # m, added to every obstacle radius (veh_width/2 is added by graph_ltpl)
    # behaviour
    prefer_keep_side=True,   # keep the previously chosen overtaking side while it exists
    follow_reset_time=0.8,   # s, if 'follow' is selected while (almost) standing still for this long, the
                             # planner is re-initialised at the current pose. graph_ltpl was made for moving
                             # opponents: behind a STATIC obstacle it can lock itself into 'follow' forever,
                             # because left/right are never offered while the obstacle is in the fixed path part
    follow_reset_speed=0.5,  # m/s
    reset_any_action=True,   # apply the standstill reset to every action, not only 'follow': when the lattice
                             # has no way past late-seen static obstacles graph_ltpl shortens the horizon and
                             # its 'straight' trajectory simply ends in a stop; that locks up the same way
    stop_margin=1.0,         # m, a trajectory that ends standing still is made to stop this much earlier. The
                             # car does not reverse, so it must stop where it can still steer around the obstacle
    stop_decel=5.0,          # m/s^2, deceleration used for that earlier stop
    # track conversion
    bound_margin=0.0,        # m, extra shrink of the track widths (graph_ltpl keeps veh_width/2 already)
)


def _ensure_logger():
    log = logging.getLogger("local_trajectory_logger")
    if not log.handlers:
        h = logging.StreamHandler()
        h.setFormatter(logging.Formatter('[graph_ltpl] %(levelname)s: %(message)s'))
        log.addHandler(h)
        log.setLevel(logging.WARNING)
    return log


class LtplPlanner:
    """
    Thin stateful wrapper.

    step() returns the selected local trajectory as an (N, 7) array with columns
    [s_local, x, y, psi_enu, kappa, vx, ax] (psi already converted to ENU / atan2 convention).
    """

    ACTION_ORDER = ("straight", "left", "right", "follow", "emergency")

    def __init__(self, raceline: Raceline, offline_ini: str, online_ini: str, work_dir: str,
                 params: dict = None, logger=None):
        self.p = dict(DEFAULTS)
        if params:
            self.p.update({k: v for k, v in params.items() if v is not None})
        self.rl = raceline
        self.log = logger or _ensure_logger()
        _ensure_logger()

        os.makedirs(work_dir, exist_ok=True)
        csv_path = os.path.join(work_dir, "traj_ltpl_cl_race_stack.csv")
        n_l, n_r = write_ltpl_csv(raceline, csv_path, bound_margin=self.p['bound_margin'])
        if n_l or n_r:
            self._info("clipped %d left / %d right widths where reference normals would cross" % (n_l, n_r))

        # copy ini files next to the csv so that the stored graph's md5 check sees exactly these files
        off_ini = os.path.join(work_dir, "ltpl_config_offline.ini")
        on_ini = os.path.join(work_dir, "ltpl_config_online.ini")
        shutil.copyfile(offline_ini, off_ini)
        shutil.copyfile(online_ini, on_ini)

        self.path_dict = {
            'globtraj_input_path': csv_path,
            'graph_store_path': os.path.join(work_dir, "stored_graph.pckl"),
            'ltpl_offline_param_path': off_ini,
            'ltpl_online_param_path': on_ini,
        }

        t0 = time.time()
        self.ltpl = graph_ltpl.Graph_LTPL.Graph_LTPL(path_dict=self.path_dict, visual_mode=False,
                                                     log_to_file=False)
        self.ltpl.graph_init(veh_param_dyn_model_exp=self.p['veh_dyn_model_exp'],
                             veh_param_dragcoeff=self.p['veh_dragcoeff'],
                             veh_param_mass=self.p['veh_mass'])
        self._info("graph ready in %.1f s (cached graph: %s)" % (time.time() - t0, self.path_dict['graph_store_path']))

        self.started = False
        self.sel_action = "straight"
        self.traj_set = {"straight": None}
        self.last_calc_time = 0.0
        self._slow_follow_since = None
        self.n_resets = 0
        self.ax_max_machines = np.array([[0.0, self.p['ax_max_machine']],
                                         [max(self.p['vel_max'], 1.0) * 2.0, self.p['ax_max_machine']]])

    def _info(self, msg):
        try:
            self.log.info(msg)
        except Exception:
            print(msg)

    # ------------------------------------------------------------------------------------------
    def try_start(self, x, y, yaw_enu, v=0.0) -> bool:
        heading_tum = yaw_enu - np.pi / 2
        heading_tum = (heading_tum + np.pi) % (2 * np.pi) - np.pi
        out_of_track = self.ltpl.set_startpos(pos_est=np.array([x, y]), heading_est=heading_tum, vel_est=v)
        self.started = not out_of_track
        if self.started:
            self.sel_action = "straight"
            self.traj_set = {"straight": None}
        return self.started

    def _object_list(self, obstacles):
        """obstacles: iterable of (x, y, radius_or_None)."""
        out = []
        for i, (ox, oy, r) in enumerate(obstacles):
            r = self.p['obstacle_radius'] if (r is None or r <= 0) else r
            r += self.p['obstacle_inflation']
            out.append({'id': i, 'type': 'physical', 'X': float(ox), 'Y': float(oy), 'theta': 0.0,
                        'v': 0.0, 'length': 2.0 * r, 'width': 2.0 * r})
        return out

    @staticmethod
    def _avg_speed(traj):
        ds = np.diff(traj[:, 0])
        v = 0.5 * (traj[1:, 5] + traj[:-1, 5])
        t = np.sum(ds / np.maximum(v, 0.1))
        return float(np.sum(ds) / max(t, 1e-6))

    def _choose(self, traj_set):
        keys = [k for k in traj_set.keys() if traj_set[k]]
        if "straight" in keys:
            return "straight"
        sides = [k for k in ("left", "right") if k in keys]
        if sides:
            if self.p['prefer_keep_side'] and self.sel_action in sides:
                return self.sel_action
            return max(sides, key=lambda k: self._avg_speed(traj_set[k][0]))
        for k in ("follow", "emergency"):
            if k in keys:
                return k
        return keys[0] if keys else None

    # ------------------------------------------------------------------------------------------
    def step(self, x, y, yaw_enu, v, obstacles=(), t=None):
        """
        :param t: current time [s] (only used for the follow-deadlock reset; wall clock if None)
        :returns: (traj, action, available_actions) - traj is None if not started / nothing found
        """
        t = time.time() if t is None else t
        stuck_action = self.p['reset_any_action'] or self.sel_action == "follow"
        if self.started and stuck_action and v < self.p['follow_reset_speed']:
            if self._slow_follow_since is None:
                self._slow_follow_since = t
            elif t - self._slow_follow_since > self.p['follow_reset_time']:
                self._slow_follow_since = None
                self.n_resets += 1
                self.started = False
                self._info("standing in follow mode -> re-initialising planner at current pose")
        else:
            self._slow_follow_since = None
        if not self.started:
            if not self.try_start(x, y, yaw_enu, v):
                return None, None, []

        t0 = time.time()
        sel_prev = self.sel_action if self.sel_action in self.traj_set else "straight"
        self.ltpl.calc_paths(prev_action_id=sel_prev, object_list=self._object_list(obstacles))
        traj_set = self.ltpl.calc_vel_profile(pos_est=np.array([x, y]),
                                              vel_est=float(max(v, 0.0)),
                                              vel_max=self.p['vel_max'],
                                              gg_scale=self.p['gg_scale'],
                                              local_gg=(self.p['ax_max'], self.p['ay_max']),
                                              ax_max_machines=self.ax_max_machines,
                                              safety_d=self.p['safety_d'],
                                              incl_emerg_traj=False)[0]
        self.last_calc_time = time.time() - t0
        self.traj_set = traj_set
        sel = self._choose(traj_set)
        if sel is None:
            return None, None, []
        self.sel_action = sel
        traj = np.array(traj_set[sel][0], dtype=float, copy=True)
        traj = stop_short(traj, self.p['stop_margin'], self.p['stop_decel'])
        traj[:, 3] = traj[:, 3] + np.pi / 2            # TUM psi (north = 0) -> ENU
        traj[:, 3] = (traj[:, 3] + np.pi) % (2 * np.pi) - np.pi
        return traj, sel, [k for k in traj_set.keys() if traj_set[k]]


def stop_short(traj, margin, decel):
    """If ``traj`` ends standing still, cap vx so it stops ``margin`` metres before its end.

    Columns: [s_local, x, y, psi, kappa, vx, ax]. Nothing changes for a trajectory that does not end in a
    stop, or for margin <= 0.
    """
    if margin <= 0.0 or len(traj) < 2 or traj[-1, 5] > 0.05:
        return traj
    s = traj[:, 0] - traj[0, 0]
    room = np.maximum(s[-1] - margin - s, 0.0)
    traj[:, 5] = np.minimum(traj[:, 5], np.sqrt(2.0 * decel * room))
    return traj


# ----------------------------------------------------------------------------------------------
# output conversion: TUM trajectory -> race_stack waypoint arrays
# ----------------------------------------------------------------------------------------------
def traj_to_wpnt_arrays(traj, rl: Raceline, ds=0.1, min_length=0.0, speed_scale=1.0,
                        raceline_speed_cap=0.0):
    """
    Resample a TUM local trajectory to equidistant points and express it in race_stack's Frenet
    frame (s along the raceline, d > 0 left).

    :param min_length:          if the planned trajectory is shorter, it is extended with raceline points
    :param raceline_speed_cap:  if > 0, vx = min(vx, cap * raceline_vx(s))
    :returns: dict of 1-D arrays: s, d, x, y, psi, kappa, vx, ax, d_left, d_right
    """
    s_loc = traj[:, 0] - traj[0, 0]
    keep = np.concatenate(([True], np.diff(s_loc) > 1e-6))
    traj, s_loc = traj[keep], s_loc[keep]
    L = s_loc[-1]
    s_new = np.arange(0.0, L + 1e-9, ds) if L > ds else s_loc
    x = np.interp(s_new, s_loc, traj[:, 1])
    y = np.interp(s_new, s_loc, traj[:, 2])
    psi = np.interp(s_new, s_loc, np.unwrap(traj[:, 3]))
    kappa = np.interp(s_new, s_loc, traj[:, 4])
    vx = np.interp(s_new, s_loc, traj[:, 5])
    ax = np.interp(s_new, s_loc, traj[:, 6])

    s_g, d_g = rl.to_frenet_array(x, y)

    if min_length > 0 and len(s_new) and s_new[-1] < min_length:
        n_ext = int(np.ceil((min_length - s_new[-1]) / ds))
        s_ext = s_g[-1] + ds * np.arange(1, n_ext + 1)
        # blend the lateral offset of the last point back to 0 over the extension
        d_ext = d_g[-1] * np.clip(1.0 - np.arange(1, n_ext + 1) / max(n_ext, 1), 0.0, 1.0)
        x_e, y_e = rl.to_cartesian(s_ext, d_ext)
        psi_e = rl.interp(s_ext, np.unwrap(rl.psi))
        psi_e = np.arctan2(np.sin(psi_e), np.cos(psi_e))
        x = np.concatenate((x, x_e))
        y = np.concatenate((y, y_e))
        psi = np.concatenate((psi, psi_e))
        kappa = np.concatenate((kappa, rl.interp(s_ext, rl.kappa)))
        # a trajectory that ends in a stop (follow / blocked) must not be extended with race speed
        vx_e = rl.interp(s_ext, rl.vx) if vx[-1] >= 0.5 else np.zeros(n_ext)
        vx = np.concatenate((vx, vx_e))
        ax = np.concatenate((ax, rl.interp(s_ext, rl.ax)))
        s_g = np.concatenate((s_g, np.mod(s_ext, rl.length)))
        d_g = np.concatenate((d_g, d_ext))

    if raceline_speed_cap > 0:
        vx = np.minimum(vx, raceline_speed_cap * rl.interp(s_g, rl.vx))
    vx = vx * speed_scale

    d_left = rl.interp(s_g, rl.d_left) - d_g
    d_right = rl.interp(s_g, rl.d_right) + d_g
    psi = np.arctan2(np.sin(psi), np.cos(psi))
    return dict(s=s_g, d=d_g, x=x, y=y, psi=psi, kappa=kappa, vx=vx, ax=ax,
                d_left=d_left, d_right=d_right)
