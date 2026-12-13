"""TOMPC for the controller manager: obstacles in, speed and steering out. No rclpy here.

What lives here and not in ``controller_manager.py``:

- building the TOMPC solver from the global raceline (``forzaeth_mpc`` is imported
  only when this mode is used, so MAP/PP/FTG do not need acados installed)
- the side to pass each obstacle on. With ``side_source = "planner"`` it is read off
  the planner's path (``/local_waypoints`` of the TUM graph planner, ``d_m`` per point):
  the obstacle is passed on the side the path passes it. The path also becomes TOMPC's
  lateral reference. ``"wider_gap"`` is a planner-free stand-in for tests: the wider gap,
  remembered per obstacle id, flipped once when the corridor is blocked. An obstacle the
  path does not reach falls back to the stand-in
- what to send when the result cannot be trusted: a blocked corridor or a solution
  that left the corridor caps the speed
- launch and recovery. The spatial model is singular at standstill and its QP is
  infeasible from a pose far off the raceline, so below ``launch_exit_speed`` or after
  ``recover_after_fails`` failed solves in a row a pure pursuit drives towards the
  raceline at ``launch_speed``, aiming inside the obstacle corridor. TOMPC keeps
  solving meanwhile and takes over once it succeeds at speed

Frenet coordinates are those of ``/car_state/frenet/odom``, measured along the global
raceline, which is also TOMPC's reference line, so ``n`` means the same thing in both.
"""

import os
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import time

import numpy as np


@dataclass
class TompcBridgeParams:
    racecar_version: str = "NUC5"
    floor: str = "dubi"
    config_dir: str = ""          # FORZAETH_MPC_CONFIG; empty keeps the environment's
    codegen_dir: str = "~/.ros/tompc_codegen"
    # car geometry for the corridor, see forzaeth_mpc.tompc.corridor.CorridorParams
    half_width: float = 0.155     # half of the 0.31 m car width
    margin: float = 0.10          # clearance on top of radius + half width; covers ~0.08 m perception d error
    lateral_pad: float = 0.05
    mpc_corner_l: float = 0.40        # [m] MPC bound rows on corridor nodes also hold the front corner, l * sin(heading) (0: off; b21 seed 5)
    # f1tenth_gym's collision box sits around the LiDAR, 0.27 m ahead of the pose, and is
    # (lf + lr) = 0.33 m long: 0.105 .. 0.435 m ahead of the pose (footprint.py)
    l_front: float = 0.45
    l_rear: float = 0.05
    # map-based wall room for that box at the predicted heading (controller/footprint.py)
    footprint_enabled: bool = True
    footprint_clearance: float = 0.15  # 0.08 hit the s 12 wall on a 0.3 m PF spike (b8 seed 7)
    s_pad: float = 0.05
    max_lateral_slope: float = 0.5
    side_source: str = "planner"      # planner | wider_gap
    # TOMPC picks its own line only within this far of the planner's path [m] (soft);
    # 0 = anywhere on the track. See forzaeth_mpc TOMPC.path_band.
    path_band: float = 0.0
    # a car outside the band is brought back at most this steeply [m lateral per m];
    # 0.5 (27 deg) swung the car into the wall after it had passed an obstacle on the
    # other side of the planner's path (t34)
    path_band_slope: float = 0.2
    # Age of the state estimate (localisation + filtering + transport) [s]. The pose,
    # speed and heading are predicted this far ahead with the measured velocity and yaw
    # rate before the solve. 0 = use the estimate as it is.
    state_latency: float = 0.0
    # obstacles further behind / ahead of the car than this are ignored [m]
    obstacle_behind: float = 1.0
    obstacle_ahead_extra: float = 2.0  # on top of the horizon length
    # perception often reports a tiny size for a partly seen obstacle; never assume less than this
    # (same value as graph_ltpl_ros obstacle_radius: half diagonal of a 0.30 m box)
    min_obstacle_radius: float = 0.21
    # the tracker's size swings between ~0 and 0.56 m from scan to scan; a 0.30 m box is never
    # more than 0.212 m from its centre. Above this the estimate is noise, and it shut the
    # squeeze past a hairpin obstacle (b3 seed 7: 0.24 m made the car's own pose overlap)
    max_obstacle_radius: float = 0.22
    # speed cap while the corridor is blocked or the solution left it [m/s]
    degraded_speed: float = 2.0
    # ... and then also: stop short of the nearest obstacle the predicted path runs into,
    # braking at up to stop_decel (no cap_decel smoothing: this is the emergency case)
    obstacle_stop: bool = True
    stop_decel: float = 9.0       # [m/s^2]
    stop_latency: float = 0.1     # [s]
    stop_gap: float = 1.2         # stop this far from the obstacle [m]: room to steer round it. 0.8 stopped
                                  # the car 1.2 m centre to centre, where graph_ltpl finds no collision free
                                  # entry node to restart from (t38); it re-plans from ~1.65 m (offline)
                                  # (no reversing; 0.45 m sideways at the 0.78 m turn radius)
    violation_tol: float = 0.02   # [m]
    # the planner's speed profile is an upper bound on the command: the planner decides
    # when to slow down or stop (e.g. its follow mode behind a blocked gap), TOMPC only
    # drives within that. Read at max(min_dist, speed * t) ahead of the car on the path.
    # Speed command lead: the drive takes a speed and closes it with a P loop,
    # a = kp * (v_cmd - v). Commanding v_cmd = v + a_plan / kp makes it deliver the planned
    # acceleration instead of lagging behind it. 0 = off (send the planned speed as is).
    # f1tenth_gym: kp_up = 10 * a_max / v_max, kp_down = 10 * a_max / |v_min| (sim_params.yaml).
    speed_lead_kp_up: float = 0.0
    speed_lead_kp_down: float = 0.0
    # The caps below (degraded, planner, visibility) are reached by braking at most this hard
    # instead of in one step [m/s^2]. A step makes the drive brake at its maximum, mid
    # corner or mid swerve too, and the car spins. Needs speed_lead_kp_down; 0 = off.
    cap_decel: float = 0.0
    cap_lag: float = 0.08             # [s] state-to-wheel delay the braking offset covers: speed_now - cap_decel / kp braked at cap_decel / (1 + kp * lag), ~2-3 m/s^2 for 6 (b21 seed 42, into the hairpin at 6 m/s)
    planner_speed_limit: bool = True
    planner_speed_lookahead_t: float = 0.15   # [s]
    planner_speed_lookahead_min: float = 0.3  # [m]
    planner_brake_decel: float = 6.0          # [m/s^2] braking envelope of the planner's speeds when cap_decel is 0
    # visibility speed limit (controller/visibility.py): the speed the car can stop from
    # within the stretch of path it has line of sight to, past the track walls
    vis_enabled: bool = False
    vis_max_range: float = 10.0   # [m]
    vis_decel: float = 8.0        # [m/s^2]
    vis_latency: float = 0.4      # [s], perception (detect + track confirm) + reaction
    vis_margin: float = 0.5       # [m]
    vis_lateral: float = 0.2      # [m], radius of an obstacle that must be seen in time
    vis_laser_offset: float = 0.27  # [m]
    # never cap below this: a car standing angled in the hairpin sees ~1 m of path, which is
    # inside the margin, so the cap was 0 and it never moved again (t45). At 1 m/s the stop
    # takes ~0.5 m; known obstacles are still held off by the corridor and obstacle_stop.
    vis_min_speed: float = 1.0      # [m/s]
    vis_obs_lateral: float = 0.3    # [m], see VisibilityParams.obs_lateral; < 0 = obstacles do not occlude
    guard_time: float = 0.25          # [s] look-ahead of the stop guard for searched path / pure pursuit (0: off)
    guard_min_dist: float = 0.10      # [m]
    guard_clear: float = 0.01         # [m] sim car box to wall / obstacle edge
    guard_far_dist: float = 0.6       # [m] low-speed modes: turn away (no stop) from a box contact this far ahead (0: off)
    guard_box: Tuple[float, float, float] = (0.105, 0.435, 0.155)   # sim box rel. to the pose
    pass_speed: float = 3.0           # [m/s] alongside an obstacle (0: off)
    pass_decel: float = 5.0           # [m/s^2] the cap ramps up ahead of it at this rate
    pass_ahead: float = 4.0           # [m] obstacle centre ahead of the car
    pass_after: float = 1.0           # [m] past the obstacle edge (the swerve back)
    weave_speed: float = 2.0          # [m/s] for a pair passed on opposite sides (0: off)
    vis_obs_min_speed: float = 2.0  # [m/s] floor of the cap from obstacle shadows (> launch_exit_speed)
    # launch / recovery pure pursuit
    launch_speed: float = 2.0         # [m/s]
    launch_exit_speed: float = 1.5    # TOMPC takes over above this, once it solves [m/s]
    recover_after_fails: int = 2      # failed solves in a row before pure pursuit
    recover_window: int = 4           # ... or recover_window_fails of the last recover_window solves failed
    recover_window_fails: int = 2
    recover_exit_oks: int = 3         # solves in a row before TOMPC takes over again from pure pursuit
    steer_alat_cap: float = 22.0      # [m/s^2] |steer| <= atan(cap * L / v^2) at the measured speed (0: off)
    brake_turn_alat: float = 8.0      # [m/s^2] above this kinematic lateral acceleration of the steer ...
    brake_turn_decel: float = 0.0     # [m/s^2] ... braking eases from cap_decel to this at steer_alat_cap (0: off). Off: limiting the braking for an obstacle that appeared 4-5 m ahead at 6.5 m/s left the car swerving round it faster (b26: 9.5 % of laps crashed vs 4.5 % in b24)
    pp_lookahead_min: float = 0.8     # [m]
    pp_lookahead_gain: float = 0.4    # [s], lookahead = max(min, gain * v)
    pp_band_ahead: float = 1.5        # [m] past the lookahead point the target stays inside every corridor bound (0: the lookahead node's only)
    wheelbase: float = 0.33           # [m]
    # Escape from a planner deadlock. graph_ltpl's lattice is nearly a single path in
    # the berlin hairpin (its turn radius filter prunes the offset edges), so an obstacle
    # there leaves it only follow mode: it stops the car in front of the obstacle for good
    # (t39, t40). When the car has stood still behind an obstacle with the planner asking
    # for ~0 for escape_after seconds, the planner's path and speed are set aside and the
    # corridor's own side choice drives the car past at escape_speed. obstacle_stop still
    # holds the car if that corridor is blocked too.
    escape_enabled: bool = True
    escape_after: float = 0.3         # [s] standing still before the escape
    escape_speed: float = 1.2         # [m/s]
    escape_max_time: float = 8.0      # [s] give up and hand back to the planner
    escape_ahead: float = 3.0         # [m] an obstacle this close ahead is the one to pass
    escape_stop_gap: float = 1.0      # [m] behind a planner stop path, stop with the nose this far from the obstacle (0: off)
    escape_clear: float = 1.5         # [m] the escape ends this far past it (car rear); room to line up again (t55)
    escape_kappa_max: float = 0.5     # [1/m] ... and not in a bend tighter than this (0: off) ...
    escape_bend_window: float = 1.0   # [m] ... over this much track ahead of the end ...
    escape_bend_max: float = 5.0      # [m] ... pushed on at most this far
    escape_align_yaw: float = 0.35    # [rad] ... and not before the car points along the raceline within this (0: off) ...
    escape_align_ext: float = 2.0     # [m] ... pushed on at most this far
    # the planner's side of an obstacle is overridden (when it leaves no gap in the corridor
    # and the other side does) only while the obstacle is at least this far ahead [m]
    override_min_dist: float = 1.5
    flip_reach_ratio: float = 0.3     # lateral m per m ahead a blocked-corridor or link flip may ask of the car (0: no check; b22 seed 1)
    side_link_dist: float = 3.0       # obstacles closer in s than this: same side (0 = off)
    link_weave_flip: bool = True      # a link flip steeper than flip_reach_ratio is still taken when the weave it removes is steeper
    reach_dist: float = 3.5           # [m] check the path's side against the car's offset
    reach_ratio: float = 0.5          # lateral m per m ahead beyond which the other side is taken (0 = off). 0.35 flipped a 4-obstacle row at 2.0 m (ratio 0.35) with the car already turning to the path side (b21 seed 11); b16 seed 42 needed 0.6
    reach_min_dist: float = 2.0       # [m] no switch closer than this
    reach_stay_travel: float = 0.15   # [m] the car's own side needs at most this ...
    reach_cross_min: float = 0.5      # [m] ... and the path's side at least this across: the car's side (0: off)
    reach_stay_dist: float = 7.0      # [m] ... for an obstacle up to this far ahead
    reach_lookahead: float = 0.6      # [m] the car's offset is predicted this far along its heading
    # squeeze: margins for a gap the normal ones close, and the speed to take it at
    squeeze_track_margin: float = 0.25   # [m] car centre to wall (normal: tompc track_safety_margin)
    squeeze_margin: float = 0.02         # [m] (normal: margin)
    squeeze_lateral_pad: float = 0.0     # [m] (normal: lateral_pad)
    squeeze_speed: float = 1.5           # [m/s]
    side_fit_squeeze: bool = True        # a side fits if it fits with the squeeze margins (the spawner's gaps are car + ~0.1 m)
    # escape along a kinematic search path (controller/escape_search.py) when one is found
    ks_enabled: bool = True
    # the path is followed with a few cm of error; 0.02 let the car touch a hairpin wall (b5 seed 7)
    ks_retry: float = 0.3             # [s] between rolling-escape tries that found no path
    ks_time_budget: float = 0.15      # [s] of searching per control step, all margins together (a hard case needs 0.14)
    ks_still_budget: float = 0.8      # [s] the same, from standstill
    ks_side_retry: bool = True        # a tightest-margin path past an obstacle on the other side from the corridor's: search again on the corridor's sides
    ks_side_retry_all: bool = True    # ... at any margin: a weave at 0.08 past a linked pair, both passable on one side, was not followed (b36 seed 1)
    ks_first_margin: float = 0.08     # [m] moving: tried first, for ks_first_time, then ks_margins[-1]
    ks_first_time: float = 0.05       # [s]
    guard_mpc_speed: float = 4.5      # [m/s] below this the guard also corrects the racing steer (0: off)
    guard_mpc_time: float = 0.5       # [s] its look-ahead there: at 0.25 s (0.6 m at 2.5 m/s) it saw the MPC's turn-in to a blind-corner obstacle only once the servo could no longer turn out (b21 seed 7)
    ks_tight_margin: float = 0.05     # [m] a path found below this margin ...
    ks_tight_speed: float = 0.6       # [m/s] ... is driven at most this fast
    ks_margins: Tuple[float, ...] = (0.12, 0.08, 0.05, 0.03)   # [m] car box to obstacle/wall, tried in turn (0.03: b12 seed 7, stopped 1 m behind an obstacle)
    ks_speed: float = 1.0             # [m/s]
    ks_replan: float = 0.5            # [s]
    ks_off_path: float = 0.15         # [m] replan when the car is this far off the path
    ks_lookahead: float = 0.45        # [m] pure pursuit along the path
    ks_match_ahead: float = 1.0       # [m] of path past the last matched point searched for the nearest
    ks_preview: float = 0.20          # [m] the path's steer this far ahead is fed forward
    ks_hold: float = 2.0              # [s] standing still waiting for a searched path
    # Rolling escape: when the planner's path stops short of an obstacle ahead (graph_ltpl
    # has no edge past it, mostly in the berlin hairpin), search a path past it while still
    # rolling at up to ks_rolling_speed instead of stopping first. Only taken if the search
    # finds one; otherwise the car stops as before.
    ks_rolling: bool = True
    ks_rolling_speed: float = 3.0     # [m/s]
    ks_fast_speed: float = 2.0        # [m/s] along a path found with margin >= ks_fast_margin
    ks_bend_ahead: float = 1.0        # [m] of path checked for a tight bend ...
    ks_bend_steer: float = 0.25       # [rad] ... steering more than this -> ks_speed
    ks_slow_ahead: float = 1.5        # [m] of path checked for a close pass ...
    ks_slow_clear: float = 0.45       # [m] ... closer than this (point to obstacle edge) -> ks_speed
    ks_fast_margin: float = 0.12      # [m] (0.08 tracked into the hairpin wall at 2 m/s, b7 seed 7)


@dataclass
class TompcStepInfo:
    status: int = 0
    n_obstacles: int = 0
    blocked: bool = False
    violation: float = 0.0
    degraded: bool = False
    pure_pursuit: bool = False
    horizon_time: float = float("nan")
    sides: Dict[int, int] = field(default_factory=dict)
    planner_speed: float = float("nan")
    planner_limited: bool = False
    obstacle_stop: bool = False
    vis_dist: float = float("nan")
    vis_speed: float = float("nan")
    vis_limited: bool = False
    escape: bool = False
    squeeze: bool = False
    ks: bool = False
    guard: bool = False


class TompcBridge:
    def __init__(self, global_wpnts: np.ndarray, pose_frenet: np.ndarray, rate: float,
                 params: TompcBridgeParams, occupancy=None):
        """
        Args:
            occupancy: optional ``(occupied (H, W) bool, resolution, (origin_x, origin_y))``
                of the map, OccupancyGrid row order, for the footprint wall bounds.
            global_wpnts: (N, 7) ``[x, y, vx, kappa, s, d_left, d_right]`` of the global
                raceline, the layout ``TOMPC`` takes.
            pose_frenet: ``[s, n, heading error]`` of the car, for the warm start.
            rate: controller rate [Hz].
        """
        self.p = params
        if params.config_dir:
            os.environ["FORZAETH_MPC_CONFIG"] = os.path.expanduser(params.config_dir)

        from forzaeth_mpc.config import (load_car_config_ros,
                                         load_pacejka_tire_config_ros,
                                         load_TOMPC_config_ros,
                                         load_trailing_config_ros)
        from forzaeth_mpc.tompc import TOMPC
        from forzaeth_mpc.tompc.corridor import (PASS_LEFT, PASS_RIGHT,
                                                 CorridorParams, build_corridor)
        self._PASS_LEFT, self._PASS_RIGHT = PASS_LEFT, PASS_RIGHT
        self._build_corridor = build_corridor

        rv = params.racecar_version
        # acados generates and compiles the solver relative to the working directory
        cwd = os.getcwd()
        code_dir = os.path.expanduser(params.codegen_dir)
        os.makedirs(code_dir, exist_ok=True)
        os.chdir(code_dir)
        try:
            self.mpc = TOMPC(
                pose_frenet=np.asarray(pose_frenet, dtype=float),
                waypoints_data=np.asarray(global_wpnts, dtype=float),
                racecar_version=rv,
                tompc_config=load_TOMPC_config_ros(rv),
                car_config=load_car_config_ros(rv),
                tire_config=load_pacejka_tire_config_ros(rv, params.floor),
                trailing_config=load_trailing_config_ros(rv),
                controller_frequency=rate,
                using_gokart=False)
        finally:
            os.chdir(cwd)

        self.mpc.corner_l = float(params.mpc_corner_l)
        self.mpc.corridor_params = CorridorParams(
            half_width=params.half_width, margin=params.margin,
            lateral_pad=params.lateral_pad, l_front=params.l_front,
            l_rear=params.l_rear, s_pad=params.s_pad,
            max_lateral_slope=params.max_lateral_slope)
        self.mpc.path_band = params.path_band
        self.mpc.path_band_slope = params.path_band_slope
        self.track_length = float(self.mpc.spline.track_length)
        self.vis = None
        if params.vis_enabled:
            from controller.visibility import TrackVisibility, VisibilityParams
            self.vis = TrackVisibility(global_wpnts, VisibilityParams(
                enabled=True, laser_offset=params.vis_laser_offset,
                max_range=params.vis_max_range, step=0.25, lateral=params.vis_lateral,
                decel=params.vis_decel, latency=params.vis_latency, margin=params.vis_margin,
                obs_lateral=params.vis_obs_lateral))
        self._wp_s = np.asarray(global_wpnts)[:, 4]
        self._wp_dl = np.asarray(global_wpnts)[:, 5]
        self._wp_dr = np.asarray(global_wpnts)[:, 6]
        self._sides: Dict[int, int] = {}
        self.info = TompcStepInfo()
        gw = np.asarray(global_wpnts, dtype=float)
        self._wp_x, self._wp_y = gw[:, 0], gw[:, 1]
        self._wp_h = np.unwrap(np.arctan2(np.gradient(gw[:, 1]), np.gradient(gw[:, 0])))
        self._fails = 0
        self._last_accel = 0.0
        self._wp_k = np.asarray(global_wpnts)[:, 3]   # kappa
        self._pp_active = True  # every run starts from standstill
        self._dt = 1.0 / float(rate)
        self._stuck_t = 0.0
        self._escape_s: Optional[float] = None   # s the car has to pass to end the escape
        self._escape_t = 0.0
        self._override = False
        self._forced: Dict[int, int] = {}
        self._ks_path: Optional[np.ndarray] = None
        self._ks_t = 0.0
        self._ks_none_t = 0.0
        self._ks = None
        if params.ks_enabled:
            from controller.escape_search import EscapeSearch
            wall_xy = None
            if occupancy is not None:
                from controller.footprint import wall_points
                wall_xy = wall_points(*occupancy, gw[:, 0], gw[:, 1])
            self._ks = EscapeSearch(gw[:, 0], gw[:, 1], gw[:, 4], gw[:, 5], gw[:, 6], self.track_length,
                                    wheelbase=params.wheelbase,
                                    max_steer=float(self.mpc.tompc_config.delta_max),
                                    l_front=params.l_front, l_rear=params.l_rear,
                                    half_width=params.half_width, wall_xy=wall_xy)
        self.footprint = None
        if params.footprint_enabled and occupancy is not None:
            from controller.footprint import FootprintBounds
            occ, res, origin = occupancy
            self.footprint = FootprintBounds(gw[:, 0], gw[:, 1], gw[:, 4], self.track_length,
                                             occ, res, origin,
                                             clearance=params.footprint_clearance,
                                             cache_dir=params.codegen_dir)
            self.mpc.footprint_bounds = self.footprint.bounds
        self._guard_map = None
        if occupancy is not None and params.guard_time > 0.0:
            from controller.footprint import _edt
            occ, res, origin = occupancy
            self._guard_map = (_edt(occ) * res, float(res), float(origin[0]), float(origin[1]))
            u = np.linspace(params.guard_box[0], params.guard_box[1], 8)
            w = np.linspace(-params.guard_box[2], params.guard_box[2], 5)
            self._guard_u = np.r_[u, u, np.full(5, u[0]), np.full(5, u[-1])]
            self._guard_v = np.r_[np.full(8, -w[-1]), np.full(8, w[-1]), w, w]
        self._pp_target: Optional[Tuple[float, float]] = None

    # ---- obstacles --------------------------------------------------------- #
    def _rel(self, s: float, s_car: float) -> float:
        L = self.track_length
        return (s - s_car + 0.5 * L) % L - 0.5 * L

    def select_obstacles(self, obstacles: List[Tuple[int, float, float, float]],
                         s_car: float) -> List[Tuple[int, float, float, float]]:
        """Keeps the obstacles in the window the horizon can see.

        ``obstacles``: ``(id, s, d, radius)`` per obstacle.
        """
        ahead = self.mpc.tompc_config.s_horizon + self.p.obstacle_ahead_extra
        out = []
        for oid, s, d, r in obstacles:
            rel = self._rel(s, s_car)
            if -self.p.obstacle_behind <= rel <= ahead:
                out.append((int(oid), float(s), float(d), min(max(float(r), self.p.min_obstacle_radius),
                                                                    self.p.max_obstacle_radius)))
        return out

    def _new_side(self, s: float, d: float, r: float, d_car: Optional[float]) -> int:
        """Side for an obstacle the planner's path says nothing about.

        Of the sides that fit between the obstacle and the track bound (track safety margin
        kept), the one that needs the least lateral travel from the car's current offset; if
        neither fits, the wider gap. A late-seen obstacle is then passed on the side the car
        is already on instead of by a swerve across it.
        """
        if d_car is None:
            return self._wider_side(s, d, r)
        s_mod = s % self.track_length
        m, mg = self._fit_margins()
        dl = float(np.interp(s_mod, self._wp_s, self._wp_dl)) - m
        dr = float(np.interp(s_mod, self._wp_s, self._wp_dr)) - m
        clear = r + self.p.half_width + mg
        n_left, n_right = d + clear, d - clear       # n >= n_left / n <= n_right
        cost = {}
        if n_left <= dl:
            cost[self._PASS_LEFT] = max(0.0, n_left - d_car)
        if n_right >= -dr:
            cost[self._PASS_RIGHT] = max(0.0, d_car - n_right)
        if not cost:
            return self._wider_side(s, d, r)
        return min(cost, key=cost.get)

    def _wider_side(self, s: float, d: float, r: float) -> int:
        s_mod = s % self.track_length
        dl = np.interp(s_mod, self._wp_s, self._wp_dl)
        dr = np.interp(s_mod, self._wp_s, self._wp_dr)
        room_left = dl - (d + r)
        room_right = (d - r) + dr
        return self._PASS_LEFT if room_left >= room_right else self._PASS_RIGHT

    def _as_array(self, obs, sides) -> np.ndarray:
        if not obs:
            return np.zeros((0, 4))
        return np.array([[s, d, r, sides[oid]] for oid, s, d, r in obs], dtype=float)

    def _blocked(self, arr: np.ndarray, s_car: float) -> np.ndarray:
        """Per-obstacle: does the corridor with these sides have a blocked node near it?"""
        s_nodes = self.mpc.horizon_s(s_car)
        d_left, d_right = self.mpc.track_bounds_at(s_nodes)
        margin = self.mpc.tompc_config.track_safety_margin
        c = self._build_corridor(s_nodes, arr, self.mpc.corridor_params, self.track_length,
                                 d_left=d_left - margin, d_right=d_right - margin)
        hit = np.zeros(len(arr), dtype=bool)
        if not c.any_blocked:
            return hit
        cp = self.mpc.corridor_params
        for j, (s_o, _, r_o, _) in enumerate(arr):
            rel = (s_nodes - s_o + 0.5 * self.track_length) % self.track_length \
                - 0.5 * self.track_length
            near = (rel >= -(r_o + cp.l_front + cp.s_pad) - 1.0) & (rel <= r_o + cp.l_rear + cp.s_pad)
            hit[j] = bool(np.any(c.blocked & near))
        return hit

    def _path_side(self, path_sn: Optional[np.ndarray], s_o: float, d_o: float,
                   r_o: float = 0.0) -> Optional[int]:
        """The side the planner's path passes ``(s_o, d_o)`` on, or None if it does not reach it
        or does not clear it (a path that ends in a stop in front of the obstacle, or one planned
        before the obstacle was seen, says nothing about the side)."""
        if path_sn is None or len(path_sn) < 2:
            return None
        L = self.track_length
        rel_path = np.concatenate(([0.0], np.cumsum(np.mod(np.diff(path_sn[:, 0]), L))))
        rel_o = (s_o - path_sn[0, 0]) % L
        if rel_o > rel_path[-1]:
            return None
        n_path = float(np.interp(rel_o, rel_path, path_sn[:, 1]))
        if abs(n_path - d_o) < r_o + self.p.half_width:
            return None
        return self._PASS_LEFT if n_path >= d_o else self._PASS_RIGHT

    def _fit_margins(self) -> Tuple[float, float]:
        """(car centre to wall, car side to obstacle) a side has to leave to fit. With the
        normal ones the 0.57 m gap of a chicane (car 0.31 m) did not fit, the path's side then
        needed 1.2 m across in 1.7 m, and the car hit the obstacle (b32 seed 42); the squeeze
        takes a gap like that slowly."""
        if self.p.side_fit_squeeze:
            return self.p.squeeze_track_margin, self.p.squeeze_margin
        return self.mpc.tompc_config.track_safety_margin, self.p.margin

    def _side_fits(self, s: float, d: float, r: float, side: int) -> bool:
        s_mod = s % self.track_length
        m, mg = self._fit_margins()
        clear = r + self.p.half_width + mg
        if side == self._PASS_LEFT:
            return d + clear <= float(np.interp(s_mod, self._wp_s, self._wp_dl)) - m
        return d - clear >= -(float(np.interp(s_mod, self._wp_s, self._wp_dr)) - m)

    def _side_travel(self, d: float, r: float, side: int, d_car: float) -> float:
        clear = r + self.p.half_width + self.p.margin
        if side == self._PASS_LEFT:
            return max(0.0, d + clear - d_car)
        return max(0.0, d_car - (d - clear))

    def _reach_sides(self, obs, s_car: float, d_car: float, from_path) -> None:
        """The planner plans from its own last trajectory, not from where the car is: out of a
        hairpin at d -0.6 its path passed the obstacle 2.5 m ahead on the left, at d +0.9; the
        car swung 1.3 m across and hit the wall (b16 seed 42). An obstacle closer than
        ``reach_dist`` whose path side needs more than ``reach_ratio`` lateral metres per metre
        ahead takes the other side when that fits with clearly less travel."""
        if self.p.reach_ratio <= 0.0:
            return
        for oid, s, d, r in obs:
            if oid in self._forced or oid not in self._sides:
                continue
            rel = self._rel(s, s_car)
            # the stay rule (no swerve, the car keeps the side it is on) down to 1 m and for any
            # obstacle, its side from the path or kept from when it was first seen: the second
            # obstacle of a chicane, its side chosen from where the car was then, was passed on
            # the left from d -0.7, 1.7 m ahead, by pure pursuit into its face (b32 seed 42)
            if rel > self.track_length / 2 or rel < 1.0 or rel > max(self.p.reach_dist, self.p.reach_stay_dist):
                continue
            stay_only = oid not in from_path or rel < self.p.reach_min_dist
            side = self._sides[oid]
            # where the car is heading, not only where it is: turning towards the path's side
            # it needs less than its offset says
            d_pred = d_car + self.p.reach_lookahead * np.sin(getattr(self, "_heading_err", 0.0))
            need = self._side_travel(d, r, side, d_pred)
            other = -side
            if (self.p.reach_cross_min > 0.0 and need >= self.p.reach_cross_min
                    and self._side_fits(s, d, r, other)
                    and self._side_travel(d, r, other, d_pred) <= self.p.reach_stay_travel):
                # already on a side that fits: not across the obstacle's line to the path's.
                # Seen 5.2 m ahead out of the hairpin with the car at d -0.5, right of it, the
                # path passed it on the left; the MPC swung 0.9 m across at 3.3 m/s, over-rotated
                # and hit the left wall (b31 seed 99, the same at seed 5)
                self._sides[oid] = other
                self._forced[oid] = other
                self._override = True
                continue
            if stay_only or rel > self.p.reach_dist or need <= self.p.reach_ratio * rel:
                continue
            if (self._side_fits(s, d, r, other)
                    and self._side_travel(d, r, other, d_pred) < need - 0.3):
                self._sides[oid] = other
                self._forced[oid] = other
                self._override = True

    def _weave(self, d_a: float, r_a: float, side_a: int, d_b: float, r_b: float, side_b: int) -> bool:
        """True when no lateral offset clears both obstacles on these sides (the car has to
        move across between them)."""
        ca = r_a + self.p.half_width + self.p.margin
        cb = r_b + self.p.half_width + self.p.margin
        lo = max(d_a + ca if side_a == self._PASS_LEFT else -np.inf,
                 d_b + cb if side_b == self._PASS_LEFT else -np.inf)
        hi = min(d_a - ca if side_a == self._PASS_RIGHT else np.inf,
                 d_b - cb if side_b == self._PASS_RIGHT else np.inf)
        return lo > hi

    def _flip_beats_weave(self, rel_a: float, d_a: float, r_a: float, side_a: int,
                          rel_b: float, d_b: float, r_b: float, side_b: int,
                          d_car: Optional[float]) -> bool:
        """True when moving over to ``side_b`` before the first obstacle asks less lateral
        metres per metre than the weave between the two. A pair 1.5 m apart in the hairpin,
        the second's left 0.52 m from the wall: the first's flip to the right (0.33 m/m) was
        refused at flip_reach_ratio 0.3, and the weave it left (~0.45 m/m between them) the
        car could not follow; it stopped 0.65 m short of the second, no way on (b36 seed 1)"""
        if not self.p.link_weave_flip or d_car is None or rel_a <= 0.0:
            return False
        ca = r_a + self.p.half_width + self.p.margin
        cb = r_b + self.p.half_width + self.p.margin
        lo = max(d_a + ca if side_a == self._PASS_LEFT else -np.inf,
                 d_b + cb if side_b == self._PASS_LEFT else -np.inf)
        hi = min(d_a - ca if side_a == self._PASS_RIGHT else np.inf,
                 d_b - cb if side_b == self._PASS_RIGHT else np.inf)
        if not (np.isfinite(lo) and np.isfinite(hi)) or lo <= hi:
            return False
        weave = (lo - hi) / max(rel_b - rel_a - r_a - r_b, 0.1)
        d_pred = d_car + self.p.reach_lookahead * np.sin(getattr(self, "_heading_err", 0.0))
        flip = self._side_travel(d_a, r_a, side_b, d_pred) / rel_a
        return flip < weave

    def _reachable(self, o, side: int, s_car: float, d_car: Optional[float]) -> bool:
        """False when passing obstacle ``o`` = ``(oid, s, d, r)`` on ``side`` needs more than
        ``flip_reach_ratio`` lateral metres per metre ahead from where the car is heading."""
        if d_car is None or self.p.flip_reach_ratio <= 0.0:
            return True
        rel = self._rel(o[1], s_car)
        if rel > self.track_length / 2:
            return True
        d_pred = d_car + self.p.reach_lookahead * np.sin(getattr(self, "_heading_err", 0.0))
        return self._side_travel(o[2], o[3], side, d_pred) <= self.p.flip_reach_ratio * max(rel, 0.0)

    def _link_sides(self, obs, s_car: float, d_car: Optional[float] = None) -> None:
        """Obstacles closer than ``side_link_dist`` in s are passed on the same side.

        Without reversing the car needs ~1.2-1.8 m to swing from one side of an obstacle to
        the other; the planner's lattice flips sides between obstacles 2.5 m apart (b15 seeds
        42, 99) and the car hits the second. The next obstacle takes the side of the one
        before it when that side fits next to it; else, if the car is still far enough from
        the first, the first takes the second's side.
        """
        if self.p.side_link_dist <= 0.0 or len(obs) < 2:
            return
        ahead = sorted((self._rel(s, s_car), oid, s, d, r) for oid, s, d, r in obs)
        ahead = [a for a in ahead if a[0] > -0.3]
        for (rel_a, oid_a, s_a, d_a, r_a), (rel_b, oid_b, s_b, d_b, r_b) in zip(ahead, ahead[1:]):
            if rel_b - rel_a > self.p.side_link_dist:
                continue
            side_a, side_b = self._sides[oid_a], self._sides[oid_b]
            if side_a == side_b or not self._weave(d_a, r_a, side_a, d_b, r_b, side_b):
                # a gate (a pair side by side, passed between): one lateral band clears both,
                # no swing between them. Linked, the car was sent round both and stalled
                # (b19 seed 1)
                continue
            if self._side_fits(s_b, d_b, r_b, side_a):
                self._sides[oid_b] = side_a
                self._forced[oid_b] = side_a
                self._override = True
            elif (rel_a > self.p.override_min_dist and self._side_fits(s_a, d_a, r_a, side_b)
                  and (self._reachable((oid_a, s_a, d_a, r_a), side_b, s_car, d_car)
                       or self._flip_beats_weave(rel_a, d_a, r_a, side_a, rel_b, d_b, r_b,
                                                 side_b, d_car))):
                self._sides[oid_a] = side_b
                self._forced[oid_a] = side_b
                self._override = True

    def choose_sides(self, obs, s_car: float, path_sn: Optional[np.ndarray] = None,
                     d_car: Optional[float] = None) -> np.ndarray:
        """Stand-in for the graph planner's decision. Returns the corridor obstacle array.

        Planner mode: every obstacle the path reaches takes the path's side, every cycle.
        Otherwise (stand-in, or an obstacle beyond the path): a new obstacle gets the
        wider gap, a known one keeps its side unless the corridor is blocked next to it,
        in which case the other side is tried once and kept if it unblocks.
        """
        self._override = False
        seen = set()
        from_path = set()
        for oid, s, d, r in obs:
            seen.add(oid)
            side = self._path_side(path_sn, s, d, r) if self.p.side_source == "planner" else None
            if oid in self._forced:
                # overridden once: kept until it is passed, the planner's path notwithstanding
                # (re-deciding every cycle flipped the side each cycle and steered the car
                # into the obstacle's face, t48)
                self._sides[oid] = self._forced[oid]
                self._override = True
            elif side is not None:
                self._sides[oid] = side
                from_path.add(oid)
            elif oid not in self._sides:
                self._sides[oid] = self._new_side(s, d, r, d_car)
        # forget obstacles that left the window, so a re-detection is decided afresh
        for oid in list(self._sides):
            if oid not in seen:
                del self._sides[oid]
        for oid in list(self._forced):
            if oid not in seen:
                del self._forced[oid]

        if d_car is not None:
            self._reach_sides(obs, s_car, d_car, from_path)
        self._link_sides(obs, s_car, d_car)
        arr = self._as_array(obs, self._sides)
        if len(arr) == 0:
            return arr
        hit = self._blocked(arr, s_car)
        for j in np.flatnonzero(hit):
            oid = obs[j][0]
            if oid in self._forced:
                continue
            # too close to swerve to the other side without reversing: keep the side
            if oid in from_path and self._rel(obs[j][1], s_car) < self.p.override_min_dist:
                continue
            # nor to a side the car cannot reach in time: flipped 2.8 m ahead from the planner's
            # squeeze on the right to a gate on the left, the car (d -0.4, 3.6 m/s) swung across
            # into the narrow left wall (b22 seed 1). Kept, the squeeze (or the stop) follows.
            if not self._reachable(obs[j], -self._sides[oid], s_car, d_car):
                continue
            trial = dict(self._sides)
            trial[oid] = -trial[oid]
            trial_arr = self._as_array(obs, trial)
            if not self._blocked(trial_arr, s_car)[j]:
                self._sides = trial
                arr = trial_arr
                # the planner's side leaves no gap at the corridor's margins (graph_ltpl keeps
                # 0.25 m to the walls, the corridor 0.33 m, and its hairpin paths project badly
                # onto the raceline): drive the side that fits, not the planner's path (t45-t47)
                if oid in from_path:
                    self._override = True
                    self._forced[oid] = trial[oid]
        return arr

    # ---- one cycle --------------------------------------------------------- #
    def step(self, state: str, position_in_map: np.ndarray,
             waypoint_array_in_map: np.ndarray, speed_now: float,
             position_in_map_frenet: np.ndarray, v_y: float, yaw_rate: float,
             obstacles: List[Tuple[int, float, float, float]],
             path_sn: Optional[np.ndarray] = None,
             path_v: Optional[np.ndarray] = None) -> Tuple[float, float, float]:
        """Returns ``(speed, steering_angle, acceleration)``; details in ``self.info``.

        ``path_sn``: ``(P, 2)`` ``[s, d]`` of the planner's local path, in path order.
        ``path_v``: ``(P,)`` the planner's speed along that path [m/s].
        """
        if self.p.state_latency > 0.0:
            position_in_map, position_in_map_frenet, speed_now = self._predict_state(
                position_in_map, position_in_map_frenet, speed_now, v_y, yaw_rate,
                self.p.state_latency)
        s_car = float(position_in_map_frenet[0])
        if path_sn is not None:
            path_sn = np.asarray(path_sn, dtype=float).reshape(-1, 2)
        use_path = self.p.side_source == "planner" and path_sn is not None and len(path_sn) >= 2
        obs = self.select_obstacles(obstacles, s_car)
        escaping = self._update_escape(obs, s_car, speed_now,
                                       float(np.asarray(position_in_map, dtype=float).reshape(-1)[2]))
        if (not escaping and self._ks is not None and self.p.ks_rolling and use_path
                and path_v is not None and len(path_v) and float(np.min(path_v)) < 0.3
                and speed_now <= self.p.ks_rolling_speed):
            escaping = self._try_rolling_escape(position_in_map, obs, s_car, speed_now)
        if escaping:
            use_path = False
        self._override = False
        arr_obs = obs
        self._set_margins(False)
        deriv0 = self.mpc.spline.get_derivative(s_car % self.track_length)
        self._heading_err = float((position_in_map[0, 2] - np.arctan2(deriv0[1], deriv0[0])
                                   + np.pi) % (2 * np.pi) - np.pi)
        arr = self.choose_sides(obs, s_car, path_sn if use_path else None,
                                d_car=float(position_in_map_frenet[1]))
        squeeze = False
        if len(arr) and self._blocked(arr, s_car).any():
            # the obstacle spawner keeps only car_width + 2 * 0.05 m between an obstacle's
            # edge and (wall - 0.15 m); the normal margins need ~0.13 m more, so every gap it
            # squeezes looks closed (t51). Take it with the bare margins, slowly.
            self._set_margins(True)
            if self._blocked(arr, s_car).any():
                self._set_margins(False)
            else:
                squeeze = True
        override = self._override
        mpc_path = path_sn if (use_path and not override) else None

        # heading error to the raceline, for the car-centre offset main_loop applies
        deriv = self.mpc.spline.get_derivative(s_car % self.track_length)
        alpha = float(position_in_map[0, 2] - np.arctan2(deriv[1], deriv[0]))
        alpha = (alpha + np.pi) % (2 * np.pi) - np.pi

        # Static obstacles are this mode's job and the corridor handles them; moving
        # opponents are not handled yet. The state machine's state is therefore not
        # passed on: OVERTAKE would read a lateral offset out of a waypoint column this
        # manager fills with something else, and TRAILING needs an opponent.
        speed, accel, _jerk, steer, _states, status = self.mpc.main_loop(
            "GB_TRACK", position_in_map, waypoint_array_in_map, speed_now, None,
            np.asarray(position_in_map_frenet[:3], dtype=float), alpha,
            np.array([v_y, yaw_rate, 0.0, 0.0]), self.track_length, 0.0, False,
            obstacles=arr if len(arr) else None,
            path_sn=mpc_path)

        ok = status in (0, 2)
        self._fails = 0 if ok else self._fails + 1
        self._oks = getattr(self, "_oks", 0) + 1 if ok else 0
        # every other solve failed into the hairpin with an obstacle at its apex (4 2 4 2 ...:
        # the one after a failure starts from the reset warm start and stops at max iterations),
        # never two in a row, so pure pursuit never took over and the car braked from 6.6 m/s on
        # those plans and spun (b27 seed 42, b24 seed 42, b26 seeds 2026 and 5, the same spot).
        # A run of failures counts over a window, and TOMPC hands back only after a few clean
        # solves (or it took over again on the next one)
        hist = getattr(self, "_fail_hist", [])
        hist = (hist + [not ok])[-max(self.p.recover_window, 1):]
        self._fail_hist = hist
        if self._pp_active:
            if (ok and speed_now >= self.p.launch_exit_speed and not escaping
                    and (self._oks >= self.p.recover_exit_oks or not getattr(self, "_pp_fail", False))):
                self._pp_active = False
        elif self._fails >= self.p.recover_after_fails or sum(hist) >= self.p.recover_window_fails:
            self._pp_active = True
            self._pp_fail = True
        elif speed_now < self.mpc.tompc_config.v_min or escaping:
            self._pp_active = True
            self._pp_fail = False
        if not self._pp_active:
            speed = self._lead(speed, accel, speed_now)
            # (a failed solve's steer is the last good plan's at this time: TOMPC controller)
        ks_drive = None
        if escaping:
            ks_drive = self._ks_drive(position_in_map, s_car, speed_now, obs)
        else:
            self._ks_path = None
        hold = False
        if escaping and self._ks is not None and ks_drive is None:
            # no feasible forward path (yet): brake and wait for one (the obstacle estimate
            # settles) rather than let pure pursuit aim at a gap the car cannot turn into
            # (b3 seed 2026), or swerve back across an obstacle mid-escape at 2 m/s (b6 seed 7);
            # give up after ks_hold
            self._ks_none_t += self._dt
            hold = self._ks_none_t < self.p.ks_hold
        else:
            self._ks_none_t = 0.0
        if ks_drive is not None:
            speed, steer = ks_drive
        elif hold:
            speed, steer = 0.0, float(getattr(self, "_last_steer", 0.0))
        elif self._pp_active:
            speed, steer = self._pure_pursuit(position_in_map, s_car, speed_now, mpc_path,
                                              escape_obs=arr if (escaping or override) else None)
            # a failed solve at speed hands over to pure pursuit's low launch speed: brake
            # down to it at cap_decel, not in one step (with full steering the car slides)
            speed = max(speed, self._cap(speed_now, speed, speed_now))

        info = TompcStepInfo(status=int(status), n_obstacles=len(arr), pure_pursuit=self._pp_active,
                             blocked=bool(self.mpc.corridor is not None and self.mpc.corridor.any_blocked),
                             violation=float(self.mpc.corridor_violation),
                             horizon_time=float(self.mpc.horizon_time),
                             sides=dict(self._sides))
        if info.blocked or info.violation > self.p.violation_tol:
            info.degraded = True
            speed = self._cap(speed, self.p.degraded_speed, speed_now)
            # the path the car is about to drive: the MPC's prediction while it solves, the
            # planner's path while pure pursuit drives (a failed solve leaves a stale one)
            drive_sn = None
            if ks_drive is not None:
                pass   # the searched path is checked against the obstacles already
            elif ok and not self._pp_active:
                drive_sn = self.predicted_sn()
            elif self._pp_active and self._pp_target is not None:
                # where pure pursuit actually heads: the line to its target, carried on
                # (the planner's path is not what the car drives once the target is clipped)
                s_t, n_t = self._pp_target
                d_car = float(position_in_map_frenet[1])
                rel_t = max(self._rel(s_t, s_car), 0.3)
                ks = np.linspace(0.0, 3.0, 13)
                drive_sn = np.column_stack(((s_car + ks * rel_t) % self.track_length,
                                            d_car + ks * (n_t - d_car)))
            elif use_path:
                drive_sn = path_sn
            v_stop = (self._obstacle_stop(arr_obs, s_car, drive_sn)
                      if self.p.obstacle_stop and drive_sn is not None else None)
            if v_stop is not None and v_stop < speed:
                speed = v_stop
                info.obstacle_stop = True
        v_plan = self._planner_speed(path_sn, path_v, s_car, speed_now) if use_path else None
        if not escaping:
            self._last_v_plan = v_plan
        info.squeeze = squeeze
        info.ks = ks_drive is not None
        if squeeze and speed > self.p.squeeze_speed:
            speed = self._cap(speed, self.p.squeeze_speed, speed_now)
        if escaping:
            info.escape = True
            if ks_drive is None and speed > self.p.escape_speed:
                speed = self._cap(speed, self.p.escape_speed, speed_now)
        if v_plan is not None and speed > v_plan:
            speed = self._cap(speed, v_plan, speed_now)
            info.planner_limited = True
        info.planner_speed = float("nan") if v_plan is None else float(v_plan)
        if (self.p.escape_stop_gap > 0.0 and use_path and not escaping and obs
                and path_v is not None and len(path_v) and float(np.min(path_v)) < 0.3):
            # the planner stops in front of an obstacle (no way past it sees): stop with room
            # to get round it, not where its profile ends. Its stop 0.5 m short of the nose
            # left the car no forward path out of the hairpin, and the search that had one at
            # 1.7 m ran out of its moving budget live (b22, b23 seed 7)
            for _oid, s_o, _d_o, r_o in obs:
                rel = self._rel(s_o, s_car)
                if 0.0 < rel <= self.p.escape_ahead + 1.0:
                    gap = rel - r_o - self.p.l_front - self.p.escape_stop_gap
                    v_es = float(np.sqrt(2.0 * max(self.p.cap_decel, 1.0) * max(gap, 0.0)))
                    if speed > v_es:
                        speed = self._cap(speed, v_es, speed_now)
                        info.obstacle_stop = True
        if self.p.pass_speed > 0.0 and obs:
            # swerving round an obstacle and back at 3.5-4 m/s overshot to d +1.46 and the
            # return slalom hit the wall (b8 seed 1); at 2 m/s the same pass was clean (b5):
            # cap the speed from pass_ahead before the obstacle to pass_after past it
            v_pass = np.inf
            rels = []
            for oid, s_o, d_o, r_o in obs:
                rel = self._rel(s_o, s_car)
                if rel > self.track_length / 2:
                    rel -= self.track_length
                rels.append((rel, r_o, self._sides.get(oid, 0), d_o))
            for rel, r_o, side, d_o in rels:
                if -(r_o + self.p.pass_after) <= rel <= self.p.pass_ahead:
                    # a weave (the next or the last obstacle within side_link_dist passed on the
                    # other side): slower still. Alongside the first of a pair 1.5 m apart at 4 m/s
                    # the car turned for the second too early and hit the first (b17 seed 5)
                    v_t = self.p.pass_speed
                    if self.p.weave_speed > 0.0 and any(
                            0.0 < abs(rel_a - rel) <= self.p.side_link_dist and side_a * side < 0
                            and self._weave(d_a, r_a, side_a, d_o, r_o, side)
                            for rel_a, r_a, side_a, d_a in rels):
                        v_t = min(v_t, self.p.weave_speed)
                    gap = max(rel - r_o - self.p.l_front, 0.0)
                    # between obstacles linked to one side (side_link_dist): one pass, no
                    # speed-up in the gap; at 4 m/s from one to the next the car cut 0.2 m
                    # inside the path into the third of three (b16 seed 99)
                    if any(rel - self.p.side_link_dist <= rel_a < rel
                           and rel_a >= -(r_a + self.p.pass_after) - 1.0
                           and rel_a <= r_a + self.p.l_front
                           for rel_a, r_a, _s, _d in rels):
                        gap = 0.0
                    v_pass = min(v_pass, float(np.sqrt(v_t ** 2
                                                       + 2.0 * self.p.pass_decel * gap)))
            if speed > v_pass:
                speed = self._cap(speed, v_pass, speed_now)
        if self.vis is not None:
            info.vis_dist = self.vis.visible_distance(
                np.asarray(position_in_map, dtype=float).reshape(-1)[:3], s_car,
                float(position_in_map_frenet[1]), path_sn if use_path else None,
                np.array([[s_o, d_o, r_o] for _i, s_o, d_o, r_o in obs]) if obs else None)
            # walls: down to vis_min_speed. Obstacle shadows: not below vis_obs_min_speed, so
            # the MPC keeps driving past a hairpin obstacle (at 1 m/s pure pursuit took over
            # and grazed it, b4 seed 7)
            v_wall = max(self.vis.speed_limit(self.vis.last_wall_dist), self.p.vis_min_speed)
            v_obs = max(self.vis.speed_limit(info.vis_dist), self.p.vis_obs_min_speed)
            info.vis_speed = min(v_wall, v_obs)
            if speed > info.vis_speed:
                speed = self._cap(speed, info.vis_speed, speed_now)
                info.vis_limited = True
        info.guard = False
        if self._guard_map is not None and speed > 0.0 and (ks_drive is not None or self._pp_active):
            # last line for the low-speed modes (searched path, pure pursuit): the sim's car box
            # driven guard_time ahead on the current steer would touch a wall or an obstacle,
            # so stop and let the search start again from standstill (b9 seed 7: following a
            # searched path at 1 m/s the steer flipped and drove into the hairpin wall).
            # When another steer keeps the box clear, take the one nearest the command: kept on
            # the colliding steer, pure pursuit drove into a hairpin obstacle (b16 seed 7)
            safe = self._guard_steer(position_in_map, max(speed, speed_now), steer, obs)
            if safe is None:
                speed = 0.0
                info.guard = True
            elif safe != steer:
                steer = safe
                info.guard = True
            if safe is not None and self.p.guard_far_dist > 0.0:
                # and turn away early: stopped by the 0.25 m look-ahead with the nose 0.06 m from
                # the hairpin wall, no steer led out forwards and the car stood there for good
                # (b29 seed 99, following a searched path at 1 m/s)
                far = self.p.guard_far_dist
                need = min(self.p.guard_clear,
                           self._guard_clear(position_in_map, 0.0, steer, obs, dist=0.0) - 0.003)
                if self._guard_clear(position_in_map, speed_now, steer, obs, dist=far) < need:
                    dmax = float(self.mpc.tompc_config.delta_max)
                    for st in sorted((0.0, 0.5 * dmax, -0.5 * dmax, dmax, -dmax),
                                     key=lambda q: abs(q - steer)):
                        if self._guard_clear(position_in_map, speed_now, st, obs, dist=far) >= need:
                            steer = float(st)
                            info.guard = True
                            break
        elif (self._guard_map is not None and speed > 0.0
              and 0.0 < speed_now < self.p.guard_mpc_speed):
            # racing at low speed too, steer only (no stop): pre-positioning for an obstacle in
            # the hairpin the MPC turned the front corner into the entry wall 0.48 m off the
            # line at 3.4 m/s (b20 seed 2026)
            safe = self._guard_steer(position_in_map, max(speed, speed_now), steer, obs,
                                     t_ahead=self.p.guard_mpc_time)
            if safe is not None and safe != steer:
                steer = safe
                info.guard = True
        if self.p.steer_alat_cap > 0.0 and speed_now > 1.0:
            # the MPC's unconverged solves (status 2) asked for full lock at 5 m/s, 35 m/s^2 of
            # kinematic lateral acceleration, to swing 0.8 m round a centre-line obstacle seen
            # 6 m ahead: the car spun into the wall (b25 seed 2026; b24 seed 1 the same corner).
            # Clean laps stay under ~17 (p99)
            lim = float(np.arctan(self.p.steer_alat_cap * self.p.wheelbase / (speed_now * speed_now)))
            if abs(steer) > lim:
                steer = float(np.sign(steer) * lim)
            # and no hard braking in a hard turn: the gym car's load transfer takes ~40 % off the
            # rear axle at 9 m/s^2, and braking for an obstacle that appeared 4.5 m ahead at
            # 6.5 m/s (respawned at the lap line) while swerving round it spun the car (b25
            # seeds 7, 11, 99)
            if (self.p.brake_turn_decel > 0.0 and self.p.cap_decel > 0.0
                    and self.p.speed_lead_kp_down > 0.0):
                alat = speed_now * speed_now * float(np.tan(abs(steer))) / self.p.wheelbase
                if alat > self.p.brake_turn_alat:
                    f = min(1.0, (alat - self.p.brake_turn_alat)
                            / max(self.p.steer_alat_cap - self.p.brake_turn_alat, 1e-3))
                    a_ok = (1.0 - f) * self.p.cap_decel + f * self.p.brake_turn_decel
                    speed = max(speed, speed_now - a_ok * (1.0 / self.p.speed_lead_kp_down + self.p.cap_lag))
        self.info = info
        self._last_steer = float(steer)
        self._last_accel = float(accel) if np.isfinite(accel) else 0.0
        return float(speed), float(steer), float(accel)

    def _guard_steer(self, position_in_map, v: float, steer: float, obs,
                     t_ahead: Optional[float] = None) -> Optional[float]:
        """The commanded steer if it keeps the box clear, else the clear one (straight,
        +-half, +-full lock) nearest to it, else None. Stopping whenever the commanded steer
        alone collided stopped a searched path that was about to turn harder round the
        obstacle, 0.7 m behind it with no way out (b11 seed 42)."""
        # already closer than guard_clear (the obstacle estimate overlaps the car's box after a
        # stop beside it): fine as long as it gets no closer, as in the search. Held to
        # guard_clear the guard stopped a searched path out of there every cycle, for good
        # (b18 seed 11)
        need = min(self.p.guard_clear, self._guard_clear(position_in_map, 0.0, steer, obs, dist=0.0) - 0.003)
        dmax = float(self.mpc.tompc_config.delta_max)
        cands = (0.0, 0.5 * dmax, -0.5 * dmax, dmax, -dmax)
        if t_ahead is not None:
            # racing: the walls over guard_time as before (the track bends away from a constant
            # steer over a longer stretch: false alarms in the blind corner), the obstacles over
            # t_ahead; and the clearest steer, not the nearest: the nearest clear one was full
            # lock towards the far side of the obstacle the MPC was passing on the near side
            far = max(v * t_ahead, self.p.guard_min_dist)
            def clr(st, o=obs):
                return min(self._guard_clear(position_in_map, v, st, None),
                           self._guard_clear(position_in_map, v, st, o, dist=far, walls=False))
            if clr(steer) >= need:
                return steer
            # turn only towards the side the corridor passes the threatening obstacle on: the
            # clearest steer over 1.2 m was full lock round its far side, against the MPC
            worst = min(obs or (), default=None,
                        key=lambda o: self._guard_clear(position_in_map, v, steer, [o],
                                                        dist=far, walls=False))
            side = self._sides.get(worst[0], 0) if worst is not None else 0
            pool = [c for c in cands if (c - steer) * side > 0] if side else list(cands)
            for st in sorted(pool, key=lambda q: abs(q - steer)):
                if clr(st) >= need:
                    return float(st)
            # all blocked: the clearest, and of equals the nearest to the MPC's, not straight on
            # (b23 seed 42: straight into the outer wall with the MPC at full lock away from it)
            return float(max(pool, key=lambda q: (round(clr(q), 3), -abs(q - steer)))) if pool else None
        if self._guard_clear(position_in_map, v, steer, obs) >= need:
            return steer
        for st in sorted(cands, key=lambda q: abs(q - steer)):
            if self._guard_clear(position_in_map, v, st, obs) >= need:
                return float(st)
        return None

    def _guard_clear(self, position_in_map, v: float, steer: float, obs,
                     dist: Optional[float] = None, walls: bool = True) -> float:
        """Least clearance of the sim's car box to the map walls and the obstacles while
        driving ``guard_time`` ahead (at least guard_min_dist) on ``steer``; ``dist=0``: where
        the car stands."""
        edt, res, ox0, oy0 = self._guard_map
        x, y, yaw = (float(q) for q in np.asarray(position_in_map, dtype=float).reshape(-1)[:3])
        if dist is None:
            dist = max(v * self.p.guard_time, self.p.guard_min_dist)
        n = max(int(np.ceil(dist / 0.05)), 1)
        k = np.tan(steer) / self.p.wheelbase
        ds = dist / n
        poses = []
        for _ in range(n + 1):
            poses.append((x, y, yaw))
            x += ds * np.cos(yaw + 0.5 * ds * k)
            y += ds * np.sin(yaw + 0.5 * ds * k)
            yaw += ds * k
        P = np.array(poses)
        c, s_ = np.cos(P[:, 2:3]), np.sin(P[:, 2:3])
        bx = P[:, 0:1] + c * self._guard_u - s_ * self._guard_v
        by = P[:, 1:2] + s_ * self._guard_u + c * self._guard_v
        i = np.clip(np.floor((by - oy0) / res).astype(int), 0, edt.shape[0] - 1)
        j = np.clip(np.floor((bx - ox0) / res).astype(int), 0, edt.shape[1] - 1)
        clear = float(edt[i, j].min()) if walls else np.inf
        for _oid, s_o, d_o, r_o in (obs or ()):
            qx, qy = self._sd_to_xy(s_o, d_o)
            clear = min(clear, float(np.hypot(bx - qx, by - qy).min()) - r_o)
        return clear

    def _sd_to_xy(self, s: float, d: float) -> Tuple[float, float]:
        L = self.track_length
        h = float(np.interp(s % L, self._wp_s, self._wp_h, period=L))
        return (float(np.interp(s % L, self._wp_s, self._wp_x, period=L)) - np.sin(h) * d,
                float(np.interp(s % L, self._wp_s, self._wp_y, period=L)) + np.cos(h) * d)

    def _ks_window_dist(self, path: np.ndarray, pose: np.ndarray) -> np.ndarray:
        """Distances from the car to the path points in a window ahead of the last matched
        one (``_ks_i0``). Over the whole path the nearest point can jump to the hairpin's exit
        leg; the target then lay behind the car and the steer flipped to full opposite lock,
        out of the hairpin (b9, b13 seed 7)."""
        if path is not getattr(self, "_ks_i0_path", None):
            self._ks_i0_path, self._ks_i0 = path, 0
        j1 = min(self._ks_i0 + int(self.p.ks_match_ahead / 0.05) + 1, len(path))
        w = path[self._ks_i0:j1]
        return np.hypot(w[:, 0] - pose[0], w[:, 1] - pose[1])

    def _ks_drive(self, position_in_map, s_car: float, speed_now: float, obs):
        """``(speed, steer)`` along a kinematic search path to the end of the escape, or None."""
        if self._ks is None or self._escape_s is None:
            return None
        pose = np.asarray(position_in_map, dtype=float).reshape(-1)[:3]
        path = self._ks_path
        self._ks_t += self._dt
        prev = None
        if path is not None:
            dist = self._ks_window_dist(path, pose)
            if dist.min() > self.p.ks_off_path:
                path = None
            elif self._ks_t >= self.p.ks_replan:
                prev, path = path, None
        if path is None:
            goal = self._rel(self._escape_s, s_car)
            if goal <= 0.0:
                return None
            o = [(*self._sd_to_xy(s_o, d_o), r_o) for _oid, s_o, d_o, r_o in obs]
            sides = [int(self._sides.get(oid, 0)) for oid, _s, _d, _r in obs]
            if not any(sides):
                sides = None
            # standing still a long step costs nothing: the hairpin chicane's weave from a stop
            # takes ~0.23 s to find and failed on the 0.15 s budget every try (b16 seed 2026)
            budget = self.p.ks_time_budget if speed_now > 0.3 else self.p.ks_still_budget
            t_now = time.perf_counter()
            deadline = t_now + budget
            if speed_now > 0.3:
                # moving: a failing search at a wide margin used up the whole budget, so the
                # hairpin obstacle seen 2.3 m ahead never got the path that existed at 0.03 m
                # and the car stopped too close to get round it (b17 seed 7). The wide margin
                # gets ks_first_time; the rest goes to the narrowest (the clearance cost still
                # keeps its path wide where there is room)
                plan = [(self.p.ks_first_margin, min(t_now + self.p.ks_first_time, deadline)),
                        (self.p.ks_margins[-1], deadline)]
            else:
                plan = [(m, deadline) for m in self.p.ks_margins]
            for m, dl in plan:
                path = self._ks.search(pose, s_car, float(getattr(self, "_last_steer", 0.0)),
                                       speed_now > 0.3, o, goal, m, deadline=dl)
                if path is not None:
                    self._ks_margin = m
                    break
            # a narrowest-margin path round an obstacle on the other side from the corridor's:
            # best first on progress, that search took the 0.3 m slot at the inner wall with
            # 1.2 m open on the corridor's side (b21 seed 2026). Search again on the corridor's
            # sides in what is left of the budget, and keep the first path if that fails. (Run
            # first instead, a side with no way past used up the budget, and the car stopped
            # in the hairpin with a way round on the other side, b22 seed 7.)
            if (path is not None and sides is not None and self.p.ks_side_retry
                    and (self._ks_margin < self.p.ks_tight_margin or self.p.ks_side_retry_all)
                    and not self._ks.path_sides_ok(path, o, sides)):
                alt = self._ks.search(pose, s_car, float(getattr(self, "_last_steer", 0.0)),
                                      speed_now > 0.3, o, goal, self._ks_margin,
                                      deadline=deadline, sides=sides)
                if alt is not None:
                    path = alt
                elif prev is not None and self._ks.path_sides_ok(prev, o, sides):
                    # a periodic replan found only the weave the corridor's sides rule out, and
                    # the path being tracked still keeps those sides: stay on it (b36 seed 1, a
                    # path right of a linked pair replaced 0.5 s later by one weaving between)
                    path = prev
            if path is None and prev is not None:
                # a periodic replan from a pose already near the wall can fail where the
                # current path (still being tracked) is fine: keep it, slowly (b7 seed 7)
                path, self._ks_margin = prev, 0.0
            self._ks_path = path
            self._ks_t = 0.0
            if path is None:
                return None
        dist = self._ks_window_dist(path, pose)
        i0 = self._ks_i0 + int(np.argmin(dist))
        self._ks_i0 = i0
        seg = np.hypot(np.diff(path[i0:, 0]), np.diff(path[i0:, 1]))
        cum = np.concatenate(([0.0], np.cumsum(seg)))
        it = i0 + int(np.searchsorted(cum, self.p.ks_lookahead))
        it = min(it, len(path) - 1)
        tx, ty = path[it, 0], path[it, 1]
        eta = np.arctan2(ty - pose[1], tx - pose[0]) - pose[2]
        dd = max(np.hypot(tx - pose[0], ty - pose[1]), 1e-3)
        steer = float(np.arctan2(2.0 * self.p.wheelbase * np.sin(eta), dd))
        # the path's own steering ks_preview ahead, so the servo is turning before the bend
        # (0.1 m: live the commands trailed the path by ~0.15 m and the car drifted 0.1 m
        # off it into the wall, b12 seed 2026)
        ip = min(i0 + max(int(round(self.p.ks_preview / 0.05)), 1), len(path) - 1)
        steer = 0.5 * steer + 0.5 * float(path[ip, 3])
        steer = float(np.clip(steer, self.mpc.tompc_config.delta_min, self.mpc.tompc_config.delta_max))
        v = (self.p.ks_fast_speed if getattr(self, "_ks_margin", 0.0) >= self.p.ks_fast_margin
             else self.p.ks_speed)
        if getattr(self, "_ks_margin", 0.0) < self.p.ks_tight_margin:
            # a path found only at the narrowest margin: slower still. At 1 m/s the tracking
            # error took the car into the wall beside a blind-corner obstacle (b19 seed 2026)
            v = min(v, self.p.ks_tight_speed)
        if v > self.p.ks_speed:
            # and in tight turns: round the hairpin at 2 m/s on a full-lock path the servo
            # lag put the car 0.24 m off it; the replan from there was a 360 deg loop that
            # ended stopped at the outer wall (b13 seed 7)
            bend = path[i0:i0 + int(self.p.ks_bend_ahead / 0.05) + 1, 3]
            if len(bend) and float(np.max(np.abs(bend))) > self.p.ks_bend_steer:
                v = self.p.ks_speed
        if v > self.p.ks_speed and obs:
            # slow where the next stretch of path passes close to an obstacle: at 2 m/s the
            # tracking error (~0.2 m) eats the search margin (b7 seed 1)
            ahead = path[i0:i0 + int(self.p.ks_slow_ahead / 0.05) + 1, :2]
            for _oid, s_o, d_o, r_o in obs:
                ox, oy = self._sd_to_xy(s_o, d_o)
                if np.hypot(ahead[:, 0] - ox, ahead[:, 1] - oy).min() - r_o < self.p.ks_slow_clear:
                    v = self.p.ks_speed
                    break
        return v, steer

    def _try_rolling_escape(self, position_in_map, obs, s_car: float, speed_now: float) -> bool:
        """Starts an escape past the obstacles ahead if a searched path exists from here."""
        # after a failed try, wait ks_retry: retried every step a failing search holds the
        # control loop most of the time while the racing controller is still driving
        now = time.perf_counter()
        if now - getattr(self, "_ks_roll_fail", -1e9) < self.p.ks_retry:
            return False
        ahead = [(s_o, r_o) for _oid, s_o, _d, r_o in obs
                 if 0.0 < self._rel(s_o, s_car) <= self.p.escape_ahead]
        if not ahead:
            return False
        far = max(ahead, key=lambda a: self._rel(a[0], s_car))
        self._escape_s = self._escape_end(far)
        self._escape_t = 0.0
        self._escape_ext = 0.0
        self._ks_path = None
        if self._ks_drive(position_in_map, s_car, speed_now, obs) is None:
            self._escape_s = None
            self._ks_roll_fail = time.perf_counter()
            return False
        self._ks_t = 0.0   # the path just found is reused by this cycle's _ks_drive
        return True

    def _set_margins(self, squeeze: bool) -> None:
        cp = self.mpc.corridor_params
        if not hasattr(self, "_normal_margins"):
            self._normal_margins = (self.mpc.tompc_config.track_safety_margin, cp.margin, cp.lateral_pad)
        tm, m, lp = ((self.p.squeeze_track_margin, self.p.squeeze_margin, self.p.squeeze_lateral_pad)
                     if squeeze else self._normal_margins)
        self.mpc.tompc_config.track_safety_margin = tm
        cp.margin = m
        cp.lateral_pad = lp

    def _escape_end(self, a) -> float:
        """Where an escape past obstacle ``a`` = ``(s, r)`` ends: escape_clear past it, and
        then on out of any tight bend. Ended inside the hairpin (kappa 1.05), the car was handed
        back pointed at its outside at 1 m/s and full lock could not bring it round (b17 seed 1);
        the searched path checks the turn radius, so it drives the bend."""
        s = a[0] + a[1] + self.p.l_rear + self.p.escape_clear
        if self.p.escape_kappa_max > 0.0:
            k = np.abs(self._wp_k)
            for _ in range(int(self.p.escape_bend_max / 0.1)):
                win = (np.arange(0.0, self.p.escape_bend_window + 1e-9, 0.1) + s) % self.track_length
                if float(np.max(np.interp(win, self._wp_s, k, period=self.track_length))) < self.p.escape_kappa_max:
                    break
                s += 0.1
        return s % self.track_length

    def _update_escape(self, obs, s_car: float, speed_now: float,
                       yaw: Optional[float] = None) -> bool:
        """Advances the deadlock escape state; True while the escape drives."""
        if not self.p.escape_enabled:
            return False
        ahead = [(s_o, r_o) for _oid, s_o, _d, r_o in obs
                 if 0.0 < self._rel(s_o, s_car) <= self.p.escape_ahead]

        end_of = self._escape_end

        if self._escape_s is not None:
            self._escape_t += self._dt
            # an obstacle that comes into view during the escape (the second one of a
            # hairpin chicane) is passed in the same escape (t46: handing back between
            # the two left the car to an infeasible planner path)
            for a in ahead:
                if self._rel(end_of(a), self._escape_s) > 0.0:
                    self._escape_s = end_of(a)
            if (self._rel(self._escape_s, s_car) <= 0.0 and self._escape_t <= self.p.escape_max_time
                    and yaw is not None and self.p.escape_align_yaw > 0.0
                    and getattr(self, "_escape_ext", 0.0) < self.p.escape_align_ext):
                # not handed back pointed at the wall: the search's goal is lined up, but at
                # 1 m/s the car trailed its path out of the hairpin and was handed to the MPC
                # 26 deg off towards the outer wall 0.2 m away, at 2 m/s (b23 seed 42). Go on
                # a little and search again from here
                L = self.track_length
                h = float(np.interp(s_car % L, self._wp_s, self._wp_h, period=L))
                if abs((yaw - h + np.pi) % (2.0 * np.pi) - np.pi) > self.p.escape_align_yaw:
                    # a goal 1 m on, not 0.3: searched again for 0.3 m at a time the paths ran
                    # along the outer wall out of the hairpin at 0.6 m/s and into it (b28 seed 42)
                    self._escape_s = (s_car + 1.0) % L
                    self._escape_ext = getattr(self, "_escape_ext", 0.0) + 1.0
                    self._ks_path = None
                    return True
            if self._rel(self._escape_s, s_car) <= 0.0 or self._escape_t > self.p.escape_max_time:
                self._escape_s = None
                self._stuck_t = 0.0
                return False
            return True
        v_plan = getattr(self, "_last_v_plan", None)
        planner_stop = v_plan is not None and v_plan < 0.3
        # standing still with the planner stopped, or with the planner's sides leaving
        # no gap in the corridor (its path runs into the wall or the obstacle)
        # or with pure pursuit about to launch the car: from standstill next to an obstacle its
        # target can be one the car cannot turn into (b3 seed 2026: the hairpin's inside, full
        # steering, the car slid outwards into the obstacle). The search checks the turn radius.
        if speed_now < 0.3 and ahead and (planner_stop or self.info.degraded or self._pp_active):
            self._stuck_t += self._dt
        else:
            self._stuck_t = 0.0
        if self._stuck_t < self.p.escape_after:
            return False
        far = max(ahead, key=lambda a: self._rel(a[0], s_car))
        self._escape_s = end_of(far)
        self._escape_t = 0.0
        self._escape_ext = 0.0
        return True

    def _obstacle_stop(self, obs, s_car: float, sn: np.ndarray) -> Optional[float]:
        """Speed to stop short of the nearest obstacle the path ``sn`` (``[s, n]``) hits, or None."""
        from controller.visibility import stop_speed
        if sn is None or len(sn) < 2:
            return None
        rel_pred = np.array([self._rel(float(x), s_car) for x in sn[:, 0]])
        best = None
        for _oid, s_o, d_o, r_o in obs:
            rel = self._rel(s_o, s_car)
            # one the car is already alongside is not stopped short of; braking there only
            # parks the car beside it (its estimate creeps towards the car when seen side on,
            # t49). The corridor steers clear of it instead.
            if rel <= r_o + self.p.l_front:
                continue
            n_at = float(np.interp(rel, rel_pred, sn[:, 1]))
            if abs(n_at - d_o) >= r_o + self.p.half_width:
                continue
            gap = rel - r_o - self.p.l_front - self.p.stop_gap
            v = stop_speed(gap, self.p.stop_decel, self.p.stop_latency)
            best = v if best is None else min(best, v)
        return best

    def _predict_state(self, pose, frenet, v_x, v_y, yaw_rate, dt):
        """Pose, Frenet state and speed ``dt`` seconds on, at constant body velocity and
        yaw rate (and the last commanded acceleration)."""
        pose = np.array(pose, dtype=float).reshape(1, -1)
        frenet = np.array(frenet, dtype=float).reshape(-1)
        x, y, yaw = pose[0, 0], pose[0, 1], pose[0, 2]
        yaw_m = yaw + 0.5 * yaw_rate * dt            # midpoint heading over the step
        dx = (v_x * np.cos(yaw_m) - v_y * np.sin(yaw_m)) * dt
        dy = (v_x * np.sin(yaw_m) + v_y * np.cos(yaw_m)) * dt
        pose[0, 0], pose[0, 1], pose[0, 2] = x + dx, y + dy, yaw + yaw_rate * dt
        # onto the raceline frame at the old s: along / across the tangent
        deriv = self.mpc.spline.get_derivative(frenet[0] % self.track_length)
        t = np.asarray(deriv[:2], dtype=float)
        t = t / max(np.linalg.norm(t), 1e-9)
        kappa = float(np.interp(frenet[0] % self.track_length, self._wp_s, self._wp_k)) \
            if hasattr(self, "_wp_k") else 0.0
        ds = (dx * t[0] + dy * t[1]) / max(1.0 - frenet[1] * kappa, 0.2)
        dn = -dx * t[1] + dy * t[0]
        frenet[0] = (frenet[0] + ds) % self.track_length
        frenet[1] = frenet[1] + dn
        v_new = max(v_x + self._last_accel * dt, 0.0)
        if len(frenet) > 2:
            frenet[2] = v_new
        return pose, frenet, v_new

    def _cap(self, speed: float, cap: float, speed_now: float) -> float:
        """``min(speed, cap)``, reached braking at no more than ``cap_decel``."""
        if cap >= speed:
            return speed
        if self.p.cap_decel > 0.0 and self.p.speed_lead_kp_down > 0.0:
            cap = max(cap, speed_now - self.p.cap_decel * (1.0 / self.p.speed_lead_kp_down + self.p.cap_lag))
        return float(min(speed, cap))

    def _lead(self, speed: float, accel: float, speed_now: float) -> float:
        kp = self.p.speed_lead_kp_up if accel >= 0.0 else self.p.speed_lead_kp_down
        if kp <= 0.0 or not np.isfinite(accel):
            return speed
        return float(max(speed_now + accel / kp, 0.0))

    def _rel_path(self, path_sn: np.ndarray) -> np.ndarray:
        """Distance along the raceline from the path's first point, per path point."""
        return np.concatenate(([0.0], np.cumsum(np.mod(np.diff(path_sn[:, 0]), self.track_length))))

    def _planner_speed(self, path_sn, path_v, s_car: float, speed_now: float) -> Optional[float]:
        if not self.p.planner_speed_limit or path_v is None or path_sn is None:
            return None
        path_v = np.asarray(path_v, dtype=float).reshape(-1)
        if len(path_v) != len(path_sn) or len(path_v) < 2:
            return None
        rel = self._rel_path(path_sn)
        rel_car = (s_car - path_sn[0, 0]) % self.track_length
        if rel_car > self.track_length - 1.0:   # just behind the path's start: the planner
            rel_car = 0.0                         # plans from a fresher pose than the car state
        if rel_car > rel[-1]:
            return None
        ahead = max(self.p.planner_speed_lookahead_min, self.p.planner_speed_lookahead_t * max(speed_now, 0.0))
        v = float(np.interp(min(rel_car + ahead, rel[-1]), rel, path_v))
        # and what the cap can still brake down to at cap_decel: the planner's stop profile
        # (ax up to 8 m/s^2) read 0.15 s ahead left the car at 5.3 m/s where the plan said
        # 3.8, into the hairpin (b13 seed 2026)
        a_brk = self.p.cap_decel if self.p.cap_decel > 0.0 else self.p.planner_brake_decel
        m = rel > rel_car + ahead
        if a_brk > 0.0 and m.any():
            gap = rel[m] - (rel_car + ahead)
            v = min(v, float(np.min(np.sqrt(np.maximum(path_v[m], 0.0) ** 2 + 2.0 * a_brk * gap))))
        return v

    def _escape_target(self, arr: np.ndarray, s_car: float, ld: float):
        """Pure pursuit target ``(s, n)`` beside the nearest obstacle not yet passed, on its
        corridor side, or None. Aiming at the raceline instead swings a car that stands
        close behind an obstacle across its front."""
        best = None
        for s_o, d_o, r_o, side in arr:
            rel = self._rel(s_o, s_car)
            if rel < -(r_o + self.p.l_rear):
                continue
            if best is None or rel < best[0]:
                best = (rel, s_o, d_o, r_o, side)
        if best is None:
            return None
        rel, s_o, d_o, r_o, side = best
        if rel < 0.0:
            return None   # beside it already: back to the raceline, inside the corridor
        m = self.mpc.tompc_config.track_safety_margin
        # where the car's front has to be beside it already, not its centre: aiming at the
        # obstacle itself swerved too gently for the second obstacle of a hairpin chicane (t50)
        s_t = (s_car + max(rel - (r_o + self.p.l_front), ld)) % self.track_length
        cp = self.mpc.corridor_params
        pad = self.p.half_width + cp.margin + cp.lateral_pad + 0.03

        def beside(s_x, d_x, r_x):
            n_x = d_x + np.sign(side) * (r_x + pad)
            # inside the track at the target AND at the obstacle (the hairpin narrows right after)
            for s_chk in (s_x % self.track_length, s_t):
                dl = float(np.interp(s_chk, self._wp_s, self._wp_dl)) - m
                dr = float(np.interp(s_chk, self._wp_s, self._wp_dr)) - m
                n_x = float(np.clip(n_x, -dr, dl))
            return n_x

        n_t = beside(s_o, d_o, r_o)
        if self.p.pp_band_ahead > 0.0:
            # and beside the next ones passed on the same side within pp_band_ahead: aimed beside
            # the first of a chicane pair only (d -0.21), pure pursuit pulled the car from d -0.8
            # into the line of the second 1 m on (passed on the right too, needing -0.6), and it
            # stopped between the two for good (b36 seed 5)
            for s_x, d_x, r_x, side_x in arr:
                rel_x = self._rel(s_x, s_car)
                if side_x == side and rel < rel_x <= rel + self.p.pp_band_ahead:
                    n_x = beside(s_x, d_x, r_x)
                    n_t = max(n_t, n_x) if side > 0 else min(n_t, n_x)
        return s_t, n_t

    def _pure_pursuit(self, position_in_map: np.ndarray, s_car: float, speed_now: float,
                      path_sn: Optional[np.ndarray] = None, escape_obs: Optional[np.ndarray] = None):
        """Low-speed pure pursuit towards the planner's path (the raceline without one),
        kept inside this cycle's corridor."""
        L = self.track_length
        ld = max(self.p.pp_lookahead_min, self.p.pp_lookahead_gain * speed_now)
        s_t = (s_car + ld) % L
        n_t = 0.0
        tgt = self._escape_target(escape_obs, s_car, ld) if escape_obs is not None and len(escape_obs) else None
        if tgt is not None:
            s_t, n_t = tgt
            path_sn = None
        if path_sn is not None and len(path_sn) >= 2:
            rel = self._rel_path(path_sn)
            rel_t = (s_t - path_sn[0, 0]) % L
            rel_t = 0.0 if rel_t > L - 1.0 else rel_t
            if rel_t <= rel[-1]:
                n_t = float(np.interp(rel_t, rel, path_sn[:, 1]))
        c = self.mpc.corridor
        if tgt is None and c is not None and c.any_active:
            k = int(np.clip(round(ld / self.mpc.ds), 0, len(c.bounds) - 1))
            lo, hi = c.bounds[k]
            if self.p.pp_band_ahead > 0.0:
                # and inside the bounds of the next pp_band_ahead too: aimed at the raceline
                # clipped to the first obstacle's bound only, pure pursuit pulled the car from
                # d -0.8 to -0.36 right behind the second (passed on the right, bound -0.5) and
                # it stopped between the two for good (b36 seed 5)
                k2 = int(np.clip(round((ld + self.p.pp_band_ahead) / self.mpc.ds), k, len(c.bounds) - 1))
                lo_w, hi_w = float(np.max(c.bounds[k:k2 + 1, 0])), float(np.min(c.bounds[k:k2 + 1, 1]))
                if lo_w <= hi_w:
                    lo, hi = lo_w, hi_w
            n_t = float(np.clip(n_t, lo, hi)) if lo <= hi else n_t
        # always inside the track (a blocked corridor leaves the planner's point unclipped,
        # and that point can be beyond the wall margin: t46)
        m = self.mpc.tompc_config.track_safety_margin
        dl = float(np.interp(s_t, self._wp_s, self._wp_dl)) - m
        dr = float(np.interp(s_t, self._wp_s, self._wp_dr)) - m
        if -dr <= dl:
            n_t = float(np.clip(n_t, -dr, dl))
        self._pp_target = (s_t, n_t)
        h = float(np.interp(s_t, self._wp_s, self._wp_h, period=L))
        tx = float(np.interp(s_t, self._wp_s, self._wp_x, period=L)) - np.sin(h) * n_t
        ty = float(np.interp(s_t, self._wp_s, self._wp_y, period=L)) + np.cos(h) * n_t
        x, y, yaw = position_in_map[0, 0], position_in_map[0, 1], position_in_map[0, 2]
        dx, dy = tx - x, ty - y
        eta = np.arctan2(dy, dx) - yaw
        dist = max(np.hypot(dx, dy), 1e-3)
        steer = float(np.arctan2(2.0 * self.p.wheelbase * np.sin(eta), dist))
        steer = float(np.clip(steer, self.mpc.tompc_config.delta_min, self.mpc.tompc_config.delta_max))
        return self.p.launch_speed, steer

    def predicted_sn(self) -> np.ndarray:
        """``(N+1, 2)`` predicted ``[s, n]`` of the last solve, for visualisation."""
        return np.asarray(self.mpc.mpc_sd)
