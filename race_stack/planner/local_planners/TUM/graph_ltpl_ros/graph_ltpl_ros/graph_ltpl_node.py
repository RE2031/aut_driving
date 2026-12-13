#!/usr/bin/env python3
"""
graph_ltpl_node - ROS2 Humble wrapper for TUM's GraphBasedLocalTrajectoryPlanner in race_stack.

Inputs
  /global_waypoints        f110_msgs/WpntArray   raceline (or read `waypoints_json` directly)
  /car_state/pose          geometry_msgs/PoseStamped
  /car_state/odom          nav_msgs/Odometry      (twist.linear.x = speed)
  /perception/obstacles    f110_msgs/ObstacleArray  (obstacle_source = perception)
  /sim/obstacles           geometry_msgs/PoseArray  (obstacle_source = sim, ground truth, latched)

Outputs (output_mode)
  local_waypoints : /local_waypoints (WpntArray) + /state (String)  -> replaces state_machine
  otwpnts         : /planner/avoidance/otwpnts (OTWpntArray)        -> replaces spline_planner,
                    state_machine (head_to_head) stays in charge
  both            : all of the above (debugging only - do not run state_machine at the same time)
  plus /graph_ltpl/markers, /graph_ltpl/action, /graph_ltpl/latency_ms
"""
import hashlib
import math
import os
import time

import numpy as np
import rclpy
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile

from ament_index_python.packages import get_package_share_directory
from builtin_interfaces.msg import Time as TimeMsg
from f110_msgs.msg import ObstacleArray, OTWpntArray, Wpnt, WpntArray
from geometry_msgs.msg import Point, PoseArray, PoseStamped
from nav_msgs.msg import Odometry
from std_msgs.msg import Float32, String
from visualization_msgs.msg import Marker, MarkerArray

from graph_ltpl_ros.planner_core import LtplPlanner, traj_to_wpnt_arrays
from graph_ltpl_ros.track import Raceline

LATCHED = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL, history=HistoryPolicy.KEEP_LAST)


def yaw_from_quat(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


class GraphLtplNode(Node):

    def __init__(self):
        super().__init__('graph_ltpl_planner')
        share = get_package_share_directory('graph_ltpl_ros')

        P = self.declare_parameter
        # --- io ---
        P('waypoints_json', '')                 # if set, raceline is read from this file instead of the topic
        P('raceline_key', 'global_traj_wpnts_iqp')
        P('raceline_topic', '/global_waypoints')
        P('pose_topic', '/car_state/pose')
        P('odom_topic', '/car_state/odom')
        P('obstacle_source', 'perception')      # perception | sim | none
        P('perception_topic', '/perception/obstacles')
        P('sim_obstacle_topic', '/sim/obstacles')
        P('sim_obstacle_size', 0.30)            # side of the sim cubes [m]
        P('output_mode', 'local_waypoints')     # local_waypoints | otwpnts | both
        P('local_waypoints_topic', '/local_waypoints')
        P('state_topic', '/state')
        P('otwpnts_topic', '/planner/avoidance/otwpnts')
        # --- planner files ---
        P('offline_config', os.path.join(share, 'config', 'ltpl_config_offline.ini'))
        P('online_config', os.path.join(share, 'config', 'ltpl_config_online.ini'))
        P('cache_dir', os.path.expanduser('~/.ros/graph_ltpl_ros'))
        # --- planner ---
        P('plan_rate_hz', 20.0)
        P('veh_mass', 3.5)
        P('veh_dragcoeff', 0.0136)
        P('ax_max', 8.0)
        P('ay_max', 9.0)
        P('ax_max_machine', 8.0)
        P('vel_max', 12.0)
        P('gg_scale', 1.0)
        P('safety_d', 0.8)
        P('obstacle_radius', 0.21)              # min. obstacle radius [m]
        P('obstacle_inflation', 0.03)
        P('obstacle_horizon_m', 12.0)           # only obstacles this far ahead (along s) are passed on
        P('obstacle_behind_m', 0.5)
        P('follow_reset_time', 0.8)
        P('reset_any_action', True)
        P('stop_margin', 1.0)
        P('stop_decel', 5.0)
        P('bound_margin', 0.0)
        # --- output ---
        P('wpnt_spacing', 0.1)                  # race_stack convention
        P('min_output_length', 8.0)             # extend with raceline if shorter
        P('speed_scale', 1.0)
        P('raceline_speed_cap', 0.0)            # >0: vx <= cap * raceline vx
        P('state_straight', 'GB_TRACK')
        P('state_overtake', 'OVERTAKE')
        P('state_follow', 'GB_TRACK')           # TRAILING makes MAP/STMPC use their own gap controller
        P('publish_markers', True)

        g = lambda n: self.get_parameter(n).value  # noqa: E731
        self.g = g

        # --- raceline ---
        self.raceline = None
        if g('waypoints_json'):
            self.raceline = Raceline.from_json(g('waypoints_json'), g('raceline_key'))
            self.get_logger().info('raceline from %s [%s]: %d pts, %.2f m'
                                   % (g('waypoints_json'), g('raceline_key'), self.raceline.n, self.raceline.length))
        else:
            self._rl_msg = None
            sub = self.create_subscription(WpntArray, g('raceline_topic'), self._rl_cb, 10)
            while rclpy.ok() and self._rl_msg is None:
                self.get_logger().info('waiting for %s ...' % g('raceline_topic'), throttle_duration_sec=2.0)
                rclpy.spin_once(self, timeout_sec=0.5)
            self.destroy_subscription(sub)
            self.raceline = Raceline.from_wpnts(self._rl_msg.wpnts)
            self.get_logger().info('raceline from %s: %d pts, %.2f m'
                                   % (g('raceline_topic'), self.raceline.n, self.raceline.length))

        # --- planner (graph is cached per raceline + config) ---
        h = hashlib.md5(np.round(np.column_stack((self.raceline.x, self.raceline.y, self.raceline.d_left,
                                                  self.raceline.d_right, self.raceline.vx)), 4).tobytes())
        work_dir = os.path.join(g('cache_dir'), h.hexdigest()[:12])
        self.get_logger().info('building / loading graph in %s (first build can take ~10-60 s)' % work_dir)
        t0 = time.time()
        self.planner = LtplPlanner(
            self.raceline, g('offline_config'), g('online_config'), work_dir,
            params=dict(veh_mass=g('veh_mass'), veh_dragcoeff=g('veh_dragcoeff'), ax_max=g('ax_max'),
                        ay_max=g('ay_max'), ax_max_machine=g('ax_max_machine'), vel_max=g('vel_max'),
                        gg_scale=g('gg_scale'), safety_d=g('safety_d'), obstacle_radius=g('obstacle_radius'),
                        obstacle_inflation=g('obstacle_inflation'), follow_reset_time=g('follow_reset_time'),
                        reset_any_action=g('reset_any_action'), stop_margin=g('stop_margin'),
                        stop_decel=g('stop_decel'), bound_margin=g('bound_margin')),
            logger=self.get_logger())
        self.get_logger().info('graph ready (%.1f s)' % (time.time() - t0))

        # --- state ---
        self.pose = None          # x, y, yaw
        self.speed = 0.0
        self.obstacles_xy = []    # list of (x, y, r)
        self.last_switch_time = self.get_clock().now().to_msg()
        self.last_side = None

        # --- subscriptions ---
        self.create_subscription(PoseStamped, g('pose_topic'), self._pose_cb, 10)
        self.create_subscription(Odometry, g('odom_topic'), self._odom_cb, 10)
        src = g('obstacle_source')
        if src == 'perception':
            self.create_subscription(ObstacleArray, g('perception_topic'), self._perc_cb, 10)
        elif src == 'sim':
            self.create_subscription(PoseArray, g('sim_obstacle_topic'), self._sim_obs_cb, LATCHED)
        elif src != 'none':
            raise ValueError('obstacle_source must be perception | sim | none')

        # --- publishers ---
        mode = g('output_mode')
        if mode not in ('local_waypoints', 'otwpnts', 'both'):
            raise ValueError('output_mode must be local_waypoints | otwpnts | both')
        self.pub_loc = self.pub_state = self.pub_ot = None
        if mode in ('local_waypoints', 'both'):
            self.pub_loc = self.create_publisher(WpntArray, g('local_waypoints_topic'), 10)
            self.pub_state = self.create_publisher(String, g('state_topic'), 10)
        if mode in ('otwpnts', 'both'):
            self.pub_ot = self.create_publisher(OTWpntArray, g('otwpnts_topic'), 10)
        self.pub_mrk = self.create_publisher(MarkerArray, '/graph_ltpl/markers', 10)
        self.pub_action = self.create_publisher(String, '/graph_ltpl/action', 10)
        self.pub_lat = self.create_publisher(Float32, '/graph_ltpl/latency_ms', 10)

        self.create_timer(1.0 / g('plan_rate_hz'), self._loop)
        self.get_logger().info('graph_ltpl_planner running: output=%s obstacles=%s' % (mode, src))

    # ------------------------------------------------------------------------------------------
    def _rl_cb(self, msg):
        if len(msg.wpnts) > 10:
            self._rl_msg = msg

    def _pose_cb(self, msg):
        p = msg.pose
        self.pose = (p.position.x, p.position.y, yaw_from_quat(p.orientation))

    def _odom_cb(self, msg):
        self.speed = float(msg.twist.twist.linear.x)

    def _perc_cb(self, msg):
        out = []
        rmin = self.g('obstacle_radius')
        for o in msg.obstacles:
            x, y = self.raceline.to_cartesian(o.s_center, o.d_center)
            out.append((float(x), float(y), max(0.5 * float(o.size), rmin)))
        self.obstacles_xy = out

    def _sim_obs_cb(self, msg):
        r = 0.5 * self.g('sim_obstacle_size') * math.sqrt(2.0)
        self.obstacles_xy = [(p.position.x, p.position.y, r) for p in msg.poses]

    # ------------------------------------------------------------------------------------------
    def _relevant_obstacles(self, s_ego):
        L = self.raceline.length
        out = []
        for (x, y, r) in self.obstacles_xy:
            s_o, _, _ = self.raceline.to_frenet(x, y)
            ds = (s_o - s_ego) % L
            if ds < self.g('obstacle_horizon_m') or ds > L - self.g('obstacle_behind_m'):
                out.append((x, y, r))
        return out

    def _loop(self):
        if self.pose is None:
            self.get_logger().info('waiting for %s ...' % self.g('pose_topic'), throttle_duration_sec=2.0)
            return
        x, y, yaw = self.pose
        v = self.speed
        s_ego, _, _ = self.raceline.to_frenet(x, y)
        obs = self._relevant_obstacles(s_ego)

        t0 = time.time()
        try:
            traj, action, avail = self.planner.step(x, y, yaw, v, obs)  # wall clock (works w/o /clock)
        except Exception as e:  # keep the node alive, the last trajectory stays with the controller
            self.get_logger().error('graph_ltpl step failed: %r' % (e,), throttle_duration_sec=1.0)
            return
        lat_ms = (time.time() - t0) * 1000.0
        self.pub_lat.publish(Float32(data=float(lat_ms)))
        if traj is None:
            self.get_logger().warn('no trajectory (vehicle off track / heading mismatch?)', throttle_duration_sec=1.0)
            return
        self.pub_action.publish(String(data=action))

        wp = traj_to_wpnt_arrays(traj, self.raceline, ds=self.g('wpnt_spacing'),
                                 min_length=self.g('min_output_length'), speed_scale=self.g('speed_scale'),
                                 raceline_speed_cap=self.g('raceline_speed_cap'))
        wpnts = self._to_wpnts(wp)
        stamp = self.get_clock().now().to_msg()

        if self.pub_loc is not None:
            msg = WpntArray()
            msg.header.stamp = stamp
            msg.header.frame_id = 'map'
            msg.wpnts = wpnts
            self.pub_loc.publish(msg)
            state = {'straight': self.g('state_straight'), 'left': self.g('state_overtake'),
                     'right': self.g('state_overtake')}.get(action, self.g('state_follow'))
            self.pub_state.publish(String(data=state))

        if self.pub_ot is not None:
            side = action if action in ('left', 'right') else None
            ot = OTWpntArray()
            ot.header.stamp = stamp
            ot.header.frame_id = 'map'
            if side is not None:
                if side != self.last_side:
                    self.last_switch_time = stamp
                ot.side_switch = side != self.last_side
                ot.last_switch_time = self.last_switch_time
                ot.ot_side = side
                ot.ot_line = side
                ot.wpnts = wpnts
            self.last_side = side
            self.pub_ot.publish(ot)   # empty wpnts == no avoidance needed

        if self.g('publish_markers'):
            self._publish_markers(wp, obs, stamp)

    def _to_wpnts(self, wp):
        out = []
        for i in range(len(wp['x'])):
            w = Wpnt()
            w.id = i
            w.s_m = float(wp['s'][i])
            w.d_m = float(wp['d'][i])
            w.x_m = float(wp['x'][i])
            w.y_m = float(wp['y'][i])
            w.d_right = float(wp['d_right'][i])
            w.d_left = float(wp['d_left'][i])
            w.psi_rad = float(wp['psi'][i])
            w.kappa_radpm = float(wp['kappa'][i])
            w.vx_mps = float(wp['vx'][i])
            w.ax_mps2 = float(wp['ax'][i])
            out.append(w)
        return out

    def _publish_markers(self, wp, obs, stamp):
        arr = MarkerArray()
        line = Marker()
        line.header.frame_id = 'map'
        line.header.stamp = stamp
        line.ns = 'graph_ltpl_traj'
        line.id = 0
        line.type = Marker.LINE_STRIP
        line.scale.x = 0.06
        line.pose.orientation.w = 1.0
        vmax = max(float(np.max(wp['vx'])), 1e-3)
        from std_msgs.msg import ColorRGBA
        for i in range(0, len(wp['x']), 2):
            line.points.append(Point(x=float(wp['x'][i]), y=float(wp['y'][i]), z=0.05))
            a = float(wp['vx'][i]) / vmax
            line.colors.append(ColorRGBA(r=1.0 - a, g=a, b=0.2, a=1.0))
        arr.markers.append(line)
        clear = Marker()
        clear.ns = 'graph_ltpl_obs'
        clear.action = Marker.DELETEALL
        arr.markers.append(clear)
        for k, (ox, oy, r) in enumerate(obs):
            m = Marker()
            m.header.frame_id = 'map'
            m.header.stamp = stamp
            m.ns = 'graph_ltpl_obs'
            m.id = k + 1
            m.type = Marker.CYLINDER
            m.pose.position.x = float(ox)
            m.pose.position.y = float(oy)
            m.pose.orientation.w = 1.0
            m.scale.x = m.scale.y = 2.0 * (r + self.g('obstacle_inflation'))
            m.scale.z = 0.1
            m.color.r, m.color.g, m.color.b, m.color.a = 1.0, 0.3, 0.0, 0.5
            arr.markers.append(m)
        self.pub_mrk.publish(arr)


def main(args=None):
    rclpy.init(args=args)
    node = GraphLtplNode()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
