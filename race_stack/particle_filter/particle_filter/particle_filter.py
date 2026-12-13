# MIT License

# Copyright (c) 2020 Hongrui Zheng, Corey Walsh

# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the 'Software'), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:

# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.

# THE SOFTWARE IS PROVIDED 'AS IS', WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

# ros2 python
import rclpy
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy

# libraries
import numpy as np
import range_libc
import time
from threading import Lock
from collections import deque
from particle_filter import utils as Utils

# TF
# import tf.transformations
# import tf
from tf2_ros import TransformBroadcaster
import tf_transformations

# messages
from std_msgs.msg import String, Header, Float32MultiArray
from sensor_msgs.msg import LaserScan, Joy
from visualization_msgs.msg import Marker
from geometry_msgs.msg import Point, Pose, PoseStamped, PoseArray, Quaternion, PolygonStamped, Polygon, Point32, PoseWithCovarianceStamped, PointStamped, TransformStamped
from nav_msgs.msg import Odometry
from nav_msgs.srv import GetMap

'''
These flags indicate several variants of the sensor model. Only one of them is used at a time.
'''
VAR_NO_EVAL_SENSOR_MODEL = 0
VAR_CALC_RANGE_MANY_EVAL_SENSOR = 1
VAR_REPEAT_ANGLES_EVAL_SENSOR = 2
VAR_REPEAT_ANGLES_EVAL_SENSOR_ONE_SHOT = 3
VAR_RADIAL_CDDT_OPTIMIZATIONS = 4


class ParticleFiler(Node):
    '''
    This class implements Monte Carlo Localization based on odometry and a laser scanner.
    '''

    # __init__ 함수는 yoo 담당
    def __init__(self):
        super().__init__('particle_filter')

        # declare parameters
        self.declare_parameter('angle_step')
        self.declare_parameter('max_particles')
        self.declare_parameter('max_viz_particles')
        self.declare_parameter('squash_factor')
        self.declare_parameter('max_range')
        self.declare_parameter('theta_discretization')
        self.declare_parameter('range_method')
        self.declare_parameter('rangelib_variant')
        self.declare_parameter('fine_timing')
        self.declare_parameter('publish_odom')
        self.declare_parameter('viz')
        self.declare_parameter('z_short')
        self.declare_parameter('z_max')
        self.declare_parameter('z_rand')
        self.declare_parameter('z_hit')
        self.declare_parameter('sigma_hit')
        self.declare_parameter('motion_dispersion_x')
        self.declare_parameter('motion_dispersion_y')
        self.declare_parameter('motion_dispersion_theta')
        # Motion-proportional noise: std = base + k * |motion this step|. Odometry error
        # grows with distance driven and angle turned, not with how often the filter runs,
        # so this keeps the spread meaningful at any update rate and absorbs extra
        # odom/IMU noise (unknown until demo day) without inflating it when parked.
        self.declare_parameter('motion_dispersion_x_per_m', 0.0)
        self.declare_parameter('motion_dispersion_y_per_m', 0.0)
        self.declare_parameter('motion_dispersion_theta_per_rad', 0.0)
        self.declare_parameter('motion_dispersion_theta_per_m', 0.0)
        self.declare_parameter('scan_topic')
        # true: one MCL step per scan, with odometry interpolated to the scan stamp.
        # false: original behaviour, one step per odometry message using whatever scan
        #        arrived last (scan and motion can then be tens of ms apart).
        self.declare_parameter('update_on_scan', True)
        self.declare_parameter('sensor_qos', True)
        # motion between scans from odometry 'pose' differences (original) or 'twist' (velocity)
        self.declare_parameter('motion_source', 'pose')
        # global localisation from the first scan when no /initialpose has been given
        self.declare_parameter('auto_init', False)
        self.declare_parameter('auto_init_stride_px', 3)        # candidate grid spacing [map px]
        self.declare_parameter('auto_init_headings', 72)        # candidate headings over 360 deg
        self.declare_parameter('auto_init_hypotheses', 3)       # distinct poses particles start around
        # log rate / compute time / input age every N seconds (0 = off)
        self.declare_parameter('timing_log_period', 2.0)
        self.declare_parameter('odometry_topic')

        # parameters
        self.ANGLE_STEP           = self.get_parameter('angle_step').value
        self.MAX_PARTICLES        = self.get_parameter('max_particles').value
        self.MAX_VIZ_PARTICLES    = self.get_parameter('max_viz_particles').value
        self.INV_SQUASH_FACTOR    = 1.0 / self.get_parameter('squash_factor').value
        self.MAX_RANGE_METERS     = self.get_parameter('max_range').value
        self.THETA_DISCRETIZATION = self.get_parameter('theta_discretization').value
        self.WHICH_RM             = self.get_parameter('range_method').value
        self.RANGELIB_VAR         = self.get_parameter('rangelib_variant').value
        self.SHOW_FINE_TIMING     = self.get_parameter('fine_timing').value
        self.PUBLISH_ODOM         = self.get_parameter('publish_odom').value
        self.DO_VIZ               = self.get_parameter('viz').value
        self.UPDATE_ON_SCAN       = bool(self.get_parameter('update_on_scan').value)
        self.SENSOR_QOS           = bool(self.get_parameter('sensor_qos').value)
        self.MOTION_SOURCE        = str(self.get_parameter('motion_source').value).lower()
        self.AUTO_INIT            = bool(self.get_parameter('auto_init').value)
        self.AUTO_STRIDE          = max(int(self.get_parameter('auto_init_stride_px').value), 1)
        self.AUTO_HEADINGS        = max(int(self.get_parameter('auto_init_headings').value), 8)
        self.AUTO_HYP             = max(int(self.get_parameter('auto_init_hypotheses').value), 1)
        self.pose_initialized = False   # set by /initialpose or by auto_init
        # scans stamped up to this time [s] were taken before the last /initialpose: skip them
        self.reset_until = -1.0
        self.TIMING_PERIOD        = float(self.get_parameter('timing_log_period').value)
        self.tm = {'n': 0, 'mcl': 0.0, 'total': 0.0, 'age': 0.0, 'age_max': 0.0, 't0': time.time()}

        # sensor model constants
        self.Z_SHORT   = self.get_parameter('z_short').value
        self.Z_MAX     = self.get_parameter('z_max').value
        self.Z_RAND    = self.get_parameter('z_rand').value
        self.Z_HIT     = self.get_parameter('z_hit').value
        self.SIGMA_HIT = self.get_parameter('sigma_hit').value

        # motion model constants
        self.MOTION_DISPERSION_X     = self.get_parameter('motion_dispersion_x').value
        self.MOTION_DISPERSION_Y     = self.get_parameter('motion_dispersion_y').value
        self.MOTION_DISPERSION_THETA = self.get_parameter('motion_dispersion_theta').value
        self.MOTION_K_X = self.get_parameter('motion_dispersion_x_per_m').value
        self.MOTION_K_Y = self.get_parameter('motion_dispersion_y_per_m').value
        self.MOTION_K_TH_ROT = self.get_parameter('motion_dispersion_theta_per_rad').value
        self.MOTION_K_TH_TRANS = self.get_parameter('motion_dispersion_theta_per_m').value
        
        # various data containers used in the MCL algorithm
        self.MAX_RANGE_PX = None
        self.odometry_data = np.array([0.0, 0.0, 0.0])
        self.laser = None
        self.iters = 0
        self.map_info = None
        self.map_initialized = False
        self.lidar_initialized = False
        self.odom_initialized = False
        self.last_pose = None
        self.laser_angles = None
        self.downsampled_angles = None
        self.range_method = None
        self.last_time = None
        self.last_stamp = None
        self.first_sensor_update = True
        self.state_lock = Lock()
        self.odom_hist = deque(maxlen=100)   # (t, x, y, theta) of the odometry input
        self.scan_odom_pose = None           # odometry pose at the last scan used
        self.last_scan_t = None              # stamp of the last scan used [s]

        # cache this to avoid memory allocation in motion model
        self.local_deltas = np.zeros((self.MAX_PARTICLES, 3))

        # cache this for the sensor model computation
        self.queries = None
        self.ranges = None
        self.tiled_angles = None
        self.sensor_model_table = None

        # particle poses and weights
        self.inferred_pose = None
        self.particle_indices = np.arange(self.MAX_PARTICLES)
        self.particles = np.zeros((self.MAX_PARTICLES, 3))
        self.weights = np.ones(self.MAX_PARTICLES) / float(self.MAX_PARTICLES)

        # initialize the state
        self.smoothing = Utils.CircularArray(10)
        self.timer = Utils.Timer(10)
        # map service client
        self.map_client = self.create_client(GetMap, '/map_server/map')
        self.get_omap()
        self.precompute_sensor_model()
        self.initialize_global()

        # keep track of speed from input odom
        self.current_speed = 0.0

        # Pub Subs
        # these topics are for visualization
        self.pose_pub = self.create_publisher(PoseStamped, '/pf/viz/inferred_pose', 1)
        self.particle_pub = self.create_publisher(PoseArray, '/pf/viz/particles', 1)
        self.pub_fake_scan = self.create_publisher(LaserScan, '/pf/viz/fake_scan', 1)
        self.rect_pub = self.create_publisher(PolygonStamped, '/pf/viz/poly1', 1)

        if self.PUBLISH_ODOM:
            self.odom_pub = self.create_publisher(Odometry, '/pf/pose/odom', 1)

        # these topics are for coordinate space things
        self.pub_tf = TransformBroadcaster(self)

        # these topics are to receive data from the racecar
        # Sensor-data QoS (best effort, newest sample) for scan and odometry: the filter only
        # wants the newest of each. With reliable QoS a subscriber can be held ~10 samples
        # behind for a whole run (measured in TSPC: poses 200 ms late in 5 of 12 launches).
        if self.SENSOR_QOS:
            scan_qos = QoSProfile(depth=1, reliability=ReliabilityPolicy.BEST_EFFORT)
            odom_qos = QoSProfile(depth=5, reliability=ReliabilityPolicy.BEST_EFFORT)
        else:
            scan_qos, odom_qos = 1, 1
        self.laser_sub = self.create_subscription(
            LaserScan,
            self.get_parameter('scan_topic').value,
            self.lidarCB,
            scan_qos)
        self.odom_sub = self.create_subscription(
            Odometry,
            self.get_parameter('odometry_topic').value,
            self.odomCB,
            odom_qos)
        self.pose_sub = self.create_subscription(
            PoseWithCovarianceStamped,
            '/initialpose',
            self.clicked_pose,
            1)
        self.click_sub = self.create_subscription(
            PointStamped,
            '/clicked_point',
            self.clicked_pose,
            1)
        self.joy_sub = self.create_subscription(
            Joy,
            '/joy',
            self.reset_pose,
            1)

        self.get_logger().info('Finished initializing, waiting on messages...')

    def get_omap(self):
        '''
        Fetch the occupancy grid map from the map_server instance, and initialize the correct
        RangeLibc method. Also stores a matrix which indicates the permissible region of the map
        '''

        while not self.map_client.wait_for_service(timeout_sec=1.0):
            self.get_logger().info('Get map service not available, waiting...')
        req = GetMap.Request()
        future = self.map_client.call_async(req)
        rclpy.spin_until_future_complete(self, future)
        map_msg = future.result().map
        self.map_info = map_msg.info

        oMap = range_libc.PyOMap(map_msg)
        self.MAX_RANGE_PX = int(self.MAX_RANGE_METERS / self.map_info.resolution)

        # initialize range method
        self.get_logger().info('Initializing range method: ' + self.WHICH_RM)
        if self.WHICH_RM == 'bl':
            self.range_method = range_libc.PyBresenhamsLine(oMap, self.MAX_RANGE_PX)
        elif 'cddt' in self.WHICH_RM:
            self.range_method = range_libc.PyCDDTCast(oMap, self.MAX_RANGE_PX, self.THETA_DISCRETIZATION)
            if self.WHICH_RM == 'pcddt':
                self.get_logger().info('Pruning...')
                self.range_method.prune()
        elif self.WHICH_RM == 'rm':
            self.range_method = range_libc.PyRayMarching(oMap, self.MAX_RANGE_PX)
        elif self.WHICH_RM == 'rmgpu':
            self.range_method = range_libc.PyRayMarchingGPU(oMap, self.MAX_RANGE_PX)
        elif self.WHICH_RM == 'glt':
            self.range_method = range_libc.PyGiantLUTCast(oMap, self.MAX_RANGE_PX, self.THETA_DISCRETIZATION)
        self.get_logger().info('Done loading map')

         # 0: permissible, -1: unmapped, 100: blocked
        array_255 = np.array(map_msg.data).reshape((map_msg.info.height, map_msg.info.width))

        # 0: not permissible, 1: permissible
        self.permissible_region = np.zeros_like(array_255, dtype=bool)
        self.permissible_region[array_255==0] = 1
        self.map_initialized = True

    # publish_tf 함수는 yoo 담당
    def publish_tf(self, pose, stamp=None):
        ''' Publish a tf for the car. This tells ROS where the car is with respect to the map. '''
        if stamp == None:
            stamp = self.get_clock().now().to_msg()

        t = TransformStamped()
        # header
        t.header.stamp = stamp
        t.header.frame_id = 'map'
        t.child_frame_id = 'laser'
        # translation
        t.transform.translation.x = pose[0]
        t.transform.translation.y = pose[1]
        t.transform.translation.z = 0.0
        q = tf_transformations.quaternion_from_euler(0., 0., pose[2])
        # rotation
        t.transform.rotation.x = q[0]
        t.transform.rotation.y = q[1]
        t.transform.rotation.z = q[2]
        t.transform.rotation.w = q[3]
        self.pub_tf.sendTransform(t)
        # also publish odometry to facilitate getting the localization pose
        if self.PUBLISH_ODOM:
            odom = Odometry()
            odom.header.stamp = stamp
            odom.header.frame_id = 'map'
            odom.pose.pose.position.x = pose[0]
            odom.pose.pose.position.y = pose[1]
            odom.pose.pose.orientation = Utils.angle_to_quaternion(pose[2])
            cov_mat = np.cov(self.particles, rowvar=False, ddof=0, aweights=self.weights).flatten()
            odom.pose.covariance[:cov_mat.shape[0]] = cov_mat
            odom.twist.twist.linear.x = self.current_speed
            self.odom_pub.publish(odom)
        
        return

    # visualize 함수는 yoo 담당
    def visualize(self):
        '''
        Publish various visualization messages.
        '''
        if not self.DO_VIZ:
            return

        if self.pose_pub.get_subscription_count() > 0 and isinstance(self.inferred_pose, np.ndarray):
            # Publish the inferred pose for visualization
            ps = PoseStamped()
            # Stamp with the odometry time the estimate actually describes, not the time
            # MCL finished. The republisher uses this stamp to roll the pose forward with
            # EKF odometry, and TSPC uses it to line scans up with poses.
            ps.header.stamp = self.last_stamp if self.last_stamp is not None \
                else self.get_clock().now().to_msg()
            ps.header.frame_id = 'map'
            ps.pose.position.x = self.inferred_pose[0]
            ps.pose.position.y = self.inferred_pose[1]
            ps.pose.orientation = Utils.angle_to_quaternion(self.inferred_pose[2])
            self.pose_pub.publish(ps)

        if self.particle_pub.get_subscription_count() > 0:
            # publish a downsampled version of the particle distribution to avoid a lot of latency
            if self.MAX_PARTICLES > self.MAX_VIZ_PARTICLES:
                # randomly downsample particles
                proposal_indices = np.random.choice(self.particle_indices, self.MAX_VIZ_PARTICLES, p=self.weights)
                # proposal_indices = np.random.choice(self.particle_indices, self.MAX_VIZ_PARTICLES)
                self.publish_particles(self.particles[proposal_indices,:])
            else:
                self.publish_particles(self.particles)

        if self.pub_fake_scan.get_subscription_count() > 0 and isinstance(self.ranges, np.ndarray):
            # generate the scan from the point of view of the inferred position for visualization
            self.viz_queries[:,0] = self.inferred_pose[0]
            self.viz_queries[:,1] = self.inferred_pose[1]
            self.viz_queries[:,2] = self.downsampled_angles + self.inferred_pose[2]
            self.range_method.calc_range_many(self.viz_queries, self.viz_ranges)
            self.publish_scan(self.downsampled_angles, self.viz_ranges)

    def publish_particles(self, particles):
        # publish the given particles as a PoseArray object
        pa = PoseArray()
        pa.header.stamp = self.get_clock().now().to_msg()
        pa.header.frame_id = 'map'
        pa.poses = Utils.particles_to_poses(particles)
        self.particle_pub.publish(pa)

    def publish_scan(self, angles, ranges):
        # publish the given angels and ranges as a laser scan message
        ls = LaserScan()
        ls.header.stamp = self.last_stamp
        ls.header.frame_id = 'laser'
        # code fix: numpy float -> python float
        ls.angle_min = float(np.min(angles))
        ls.angle_max = float(np.max(angles))
        ls.angle_increment = float(np.abs(angles[0] - angles[1]))
        ls.range_min = 0.
        ls.range_max = float(np.max(ranges))
        ls.ranges = ranges.tolist()
        self.pub_fake_scan.publish(ls)

    # lidarCB 함수는 yoo 담당
    def lidarCB(self, msg):
        '''
        Stores the scan and, with update_on_scan, runs one MCL step for it.
        '''
        if not isinstance(self.laser_angles, np.ndarray):
            self.get_logger().info('...Received first LiDAR message')
            self.laser_angles = np.linspace(msg.angle_min, msg.angle_max, len(msg.ranges))
            self.downsampled_angles = np.copy(self.laser_angles[0::self.ANGLE_STEP]).astype(np.float32)
            self.viz_queries = np.zeros((self.downsampled_angles.shape[0],3), dtype=np.float32)
            self.viz_ranges = np.zeros(self.downsampled_angles.shape[0], dtype=np.float32)
            self.get_logger().info(str(self.downsampled_angles.shape[0]))

        r = np.asarray(msg.ranges[::self.ANGLE_STEP], dtype=np.float32)
        # Inf/NaN 처리: Inf는 최대거리로, NaN은 최대거리(또는 0)로 통일
        r[~np.isfinite(r)] = self.MAX_RANGE_METERS
        self.downsampled_ranges = r
        self.lidar_initialized = True

        if self.AUTO_INIT and not self.pose_initialized and self.map_initialized:
            self.global_scan_init(msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9)

        if self.UPDATE_ON_SCAN:
            # The scan is the measurement, so the motion fed to MCL must end exactly at the
            # scan's stamp. Odometry is interpolated to that instant; the estimate is then
            # stamped with it.
            t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
            pose = self.odom_pose_at(t)
            if pose is None:
                return
            if t <= self.reset_until:
                # taken before the /initialpose (at the old place): scoring the new particles
                # with it keeps the ones that happen to fit the old view, and a standing car
                # never leaves that wrong pose. Only move the motion reference along.
                self.scan_odom_pose = pose
                self.last_scan_t = t
                return
            if self.scan_odom_pose is not None:
                if self.MOTION_SOURCE == 'twist':
                    self.odometry_data = self.twist_motion(self.last_scan_t, t)
                else:
                    self.odometry_data = self.local_motion(self.scan_odom_pose, pose)
                self.last_stamp = msg.header.stamp
                self.odom_initialized = True
            self.scan_odom_pose = pose
            self.last_scan_t = t
            self.update()

    # twist_motion 함수는 yoo 담당
    def twist_motion(self, t0, t1):
        '''
        Motion between two scan times from the odometry VELOCITY (vx, vy, yaw rate),
        integrated over [t0, t1] in the car frame at t0. Under noisy odometry/IMU the EKF's
        integrated pose can jump (measured: 2.4 m in one message) while its velocity stays
        sane; pose differences pass every jump straight into all particles at once.
        '''
        dt = t1 - t0
        if dt <= 0.0 or not self.odom_hist:
            return np.zeros(3)
        h = [r for r in self.odom_hist if t0 < r[0] <= t1]
        if not h:   # no odometry message inside the interval: use the newest one
            h = [self.odom_hist[-1]]
        vx = float(np.mean([r[4] for r in h]))
        vy = float(np.mean([r[5] for r in h]))
        wz = float(np.mean([r[6] for r in h]))
        dth = wz * dt
        c, s_ = np.cos(0.5 * dth), np.sin(0.5 * dth)     # midpoint heading
        return np.array([(c * vx - s_ * vy) * dt, (s_ * vx + c * vy) * dt, dth])

    # local_motion 함수는 yoo 담당
    @staticmethod
    def local_motion(a, b):
        '''Motion from pose a to pose b, in the frame of a: [dx, dy, dtheta].'''
        c, s = np.cos(a[2]), np.sin(a[2])
        dx, dy = b[0] - a[0], b[1] - a[1]
        dth = np.arctan2(np.sin(b[2] - a[2]), np.cos(b[2] - a[2]))
        return np.array([c * dx + s * dy, -s * dx + c * dy, dth])

    # odom_pose_at 함수는 yoo 담당
    def odom_pose_at(self, t):
        '''Odometry pose at time t, interpolated; extrapolated up to 50 ms past the last one.'''
        h = self.odom_hist
        if len(h) < 2 or t < h[0][0]:
            return None
        if t >= h[-1][0]:
            if t - h[-1][0] > 0.05:
                return None
            a, b = h[-2], h[-1]
        else:
            for i in range(len(h) - 1, 0, -1):
                if h[i - 1][0] <= t:
                    a, b = h[i - 1], h[i]
                    break
        dt = b[0] - a[0]
        u = 0.0 if dt <= 1e-9 else (t - a[0]) / dt
        dth = np.arctan2(np.sin(b[3] - a[3]), np.cos(b[3] - a[3]))
        return np.array([a[1] + u * (b[1] - a[1]), a[2] + u * (b[2] - a[2]), a[3] + u * dth])

    # odomCB 함수는 yoo 담당
    def odomCB(self, msg):
        '''
        Store deltas between consecutive odometry messages in the coordinate space of the car.

        Odometry data is accumulated via dead reckoning, so it is very inaccurate on its own.
        '''
        position = np.array([
            msg.pose.pose.position.x,
            msg.pose.pose.position.y])

        orientation = Utils.quaternion_to_angle(msg.pose.pose.orientation)
        pose = np.array([position[0], position[1], orientation])
        self.current_speed = msg.twist.twist.linear.x

        t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        tw = msg.twist.twist
        if not self.odom_hist or t > self.odom_hist[-1][0]:
            self.odom_hist.append((t, pose[0], pose[1], pose[2],
                                   tw.linear.x, tw.linear.y, tw.angular.z))
        if self.UPDATE_ON_SCAN:
            if self.last_pose is None:
                self.get_logger().info('...Received first Odometry message')
            self.last_pose = pose
            return

        if isinstance(self.last_pose, np.ndarray):
            self.odometry_data = self.local_motion(self.last_pose, pose)
            self.last_pose = pose
            self.last_stamp = msg.header.stamp
            self.odom_initialized = True
        else:
            self.get_logger().info('...Received first Odometry message')
            self.last_pose = pose

        # this topic is slower than lidar, so update every time we receive a message
        self.update()

    def reset_pose(self, msg):
        '''
        Receive joy messages from joy node and initialize the particle distribution with last inferred_pose.
        '''
        reset_button_idx = 9   # options button
        if msg.buttons[reset_button_idx] == 1 and isinstance(self.inferred_pose, np.ndarray):
            self.get_logger().info('RESET POSE')
            self.get_logger().info(str([self.inferred_pose[0], self.inferred_pose[1]]))
            self.state_lock.acquire()
            self.weights = np.ones(self.MAX_PARTICLES) / float(self.MAX_PARTICLES)
            self.particles[:,0] = self.inferred_pose[0] + np.random.normal(loc=0.0,scale=0.5,size=self.MAX_PARTICLES)
            self.particles[:,1] = self.inferred_pose[1] + np.random.normal(loc=0.0,scale=0.5,size=self.MAX_PARTICLES)
            self.particles[:,2] = self.inferred_pose[2] + np.random.normal(loc=0.0,scale=0.4,size=self.MAX_PARTICLES)
            self.state_lock.release()
    
    def clicked_pose(self, msg):
        '''
        Receive pose messages from RViz and initialize the particle distribution in response.
        '''
        if isinstance(msg, PointStamped):
            self.initialize_global()
        elif isinstance(msg, PoseWithCovarianceStamped):
            self.initialize_particles_pose(msg.pose.pose)

    # initialize_particles_pose 함수는 yoo 담당
    def initialize_particles_pose(self, pose):
        '''
        Initialize particles in the general region of the provided pose.
        '''
        self.get_logger().info('SETTING POSE')
        self.pose_initialized = True
        # the simulator car jumps on the same message; 0.1 s covers scans already in flight
        self.reset_until = self.get_clock().now().nanoseconds * 1e-9 + 0.1
        self.get_logger().info(str([pose.position.x, pose.position.y]))
        self.state_lock.acquire()
        self.weights = np.ones(self.MAX_PARTICLES) / float(self.MAX_PARTICLES)
        self.particles[:,0] = pose.position.x + np.random.normal(loc=0.0,scale=0.5,size=self.MAX_PARTICLES)
        self.particles[:,1] = pose.position.y + np.random.normal(loc=0.0,scale=0.5,size=self.MAX_PARTICLES)
        self.particles[:,2] = Utils.quaternion_to_angle(pose.orientation) + np.random.normal(loc=0.0,scale=0.4,size=self.MAX_PARTICLES)
        self.state_lock.release()

    # score_poses 함수는 yoo 담당
    def score_poses(self, poses, obs, batch=20000):
        '''Sensor-model likelihood of the current scan from each (laser) pose, in batches.'''
        n_rays = self.downsampled_angles.shape[0]
        out = np.zeros(poses.shape[0])
        for a in range(0, poses.shape[0], batch):
            q = np.ascontiguousarray(poses[a:a + batch], dtype=np.float32)
            rng = np.zeros(q.shape[0] * n_rays, dtype=np.float32)
            w = np.zeros(q.shape[0], dtype=np.float64)
            self.range_method.calc_range_repeat_angles(q, self.downsampled_angles, rng)
            self.range_method.eval_sensor_model(obs, rng, w, n_rays, q.shape[0])
            out[a:a + batch] = w
        return out

    # global_scan_init 함수는 yoo 담당
    def global_scan_init(self, scan_t=0.0):
        '''
        Global localisation from one scan: score candidate poses over the whole free space
        of the map (every auto_init_stride_px pixel x auto_init_headings headings) with the
        filter's own sensor model, refine the best distinct ones locally, and start the
        particles around the best auto_init_hypotheses of them, weighted by likelihood.
        Uses no prior knowledge of where the car is - nothing map- or start-specific.
        A /initialpose (RViz "2D Pose Estimate") still overrides it at any time.
        '''
        t0 = time.time()
        obs = np.copy(self.downsampled_ranges).astype(np.float32)
        rows, cols = np.where(self.permissible_region == 1)
        k = (rows % self.AUTO_STRIDE == 0) & (cols % self.AUTO_STRIDE == 0)
        rows, cols = rows[k], cols[k]
        n_h = self.AUTO_HEADINGS
        cand = np.zeros((rows.size * n_h, 3))
        cand[:, 0] = np.repeat(cols, n_h)      # same pixel convention as initialize_global
        cand[:, 1] = np.repeat(rows, n_h)
        cand[:, 2] = np.tile(np.arange(n_h) * (2.0 * np.pi / n_h), rows.size)
        Utils.map_to_world(cand, self.map_info)
        score = self.score_poses(cand, obs)

        # distinct hypotheses: best candidates more than 1 m or 30 deg apart
        order = np.argsort(score)[::-1]
        hyps = []
        for i in order[:2000]:
            c = cand[i]
            if all(np.hypot(c[0] - h[0], c[1] - h[1]) > 1.0 or
                   abs(np.arctan2(np.sin(c[2] - h[2]), np.cos(c[2] - h[2]))) > np.radians(30)
                   for h, _ in hyps):
                hyps.append((c.copy(), score[i]))
            if len(hyps) >= self.AUTO_HYP:
                break

        # local refinement around each: +-1.5 grid steps in x/y, +-1 heading step
        res = self.map_info.resolution
        step = self.AUTO_STRIDE * res
        dx = np.linspace(-1.5 * step, 1.5 * step, 7)
        dth = np.linspace(-2.0 * np.pi / n_h, 2.0 * np.pi / n_h, 9)
        # second, fine pass: +-0.12 m in 2 cm, +-3 deg in 0.5 deg (the coarse grid alone left
        # the start pose 0.14 m off, and a tight particle cloud then stayed on the wrong spot)
        fx = np.linspace(-0.12, 0.12, 13)
        fth = np.radians(np.linspace(-3.0, 3.0, 13))
        refined = []
        for c, _ in hyps:
            for gxs, gths in ((dx, dth), (fx, fth)):
                gx, gy, gt = np.meshgrid(gxs, gxs, gths, indexing='ij')
                loc = np.stack([c[0] + gx.ravel(), c[1] + gy.ravel(), c[2] + gt.ravel()], axis=1)
                sc = self.score_poses(loc, obs)
                j = int(np.argmax(sc))
                c = loc[j]
            refined.append((c, sc[j]))
        refined.sort(key=lambda h: -h[1])

        w = np.array([h[1] for h in refined]) ** self.INV_SQUASH_FACTOR
        w = w / w.sum() if w.sum() > 0 else np.full(len(refined), 1.0 / len(refined))
        counts = np.random.multinomial(self.MAX_PARTICLES, w)
        parts = []
        for (pose, _), n in zip(refined, counts):
            if n == 0:
                continue
            pp = np.zeros((n, 3))
            # wide enough that the first sensor updates (car still parked) can settle on the
            # true optimum, narrow enough to stay on this hypothesis
            pp[:, 0] = pose[0] + np.random.normal(0.0, 0.10, n)
            pp[:, 1] = pose[1] + np.random.normal(0.0, 0.10, n)
            pp[:, 2] = pose[2] + np.random.normal(0.0, 0.05, n)
            parts.append(pp)
        self.state_lock.acquire()
        self.particles = np.concatenate(parts)[:self.MAX_PARTICLES]
        self.particles[:, 2] = np.mod(self.particles[:, 2] + np.pi, 2.0 * np.pi) - np.pi
        self.weights = np.ones(self.MAX_PARTICLES) / float(self.MAX_PARTICLES)
        self.state_lock.release()
        self.pose_initialized = True

        best = refined[0][0]
        ratio = (np.log10(refined[0][1]) - np.log10(refined[1][1])) if len(refined) > 1 and refined[1][1] > 0 else float('inf')
        self.get_logger().info(
            f'AUTO INIT: {cand.shape[0]} candidates in {time.time() - t0:.1f} s -> laser pose '
            f'({best[0]:.2f}, {best[1]:.2f}, {np.degrees(best[2]):.0f} deg); '
            f'best vs 2nd hypothesis likelihood 10^{ratio:.1f}; particle split {list(counts)}; '
            f'scan stamp {scan_t:.3f}')

    def initialize_global(self):
        '''
        Spread the particle distribution over the permissible region of the state space.
        '''
        self.get_logger().info('GLOBAL INITIALIZATION')
        # randomize over grid coordinate space
        self.state_lock.acquire()
        permissible_x, permissible_y = np.where(self.permissible_region == 1)
        indices = np.random.randint(0, len(permissible_x), size=self.MAX_PARTICLES)

        permissible_states = np.zeros((self.MAX_PARTICLES,3))
        permissible_states[:,0] = permissible_y[indices]
        permissible_states[:,1] = permissible_x[indices]
        permissible_states[:,2] = np.random.random(self.MAX_PARTICLES) * np.pi * 2.0

        Utils.map_to_world(permissible_states, self.map_info)
        self.particles = permissible_states
        self.weights[:] = 1.0 / self.MAX_PARTICLES
        self.state_lock.release()

    def precompute_sensor_model(self):
        '''
        Generate and store a table which represents the sensor model. For each discrete computed
        range value, this provides the probability of measuring any (discrete) range.

        This table is indexed by the sensor model at runtime by discretizing the measurements
        and computed ranges from RangeLibc.
        '''
        self.get_logger().info('Precomputing sensor model')
        # sensor model constants
        z_short = self.Z_SHORT
        z_max   = self.Z_MAX
        z_rand  = self.Z_RAND
        z_hit   = self.Z_HIT
        sigma_hit = self.SIGMA_HIT
        
        table_width = int(self.MAX_RANGE_PX) + 1
        self.sensor_model_table = np.zeros((table_width,table_width))

        t = time.time()
        # d is the computed range from RangeLibc
        for d in range(table_width):
            norm = 0.0
            sum_unkown = 0.0
            # r is the observed range from the lidar unit
            for r in range(table_width):
                prob = 0.0
                z = float(r-d)
                # reflects from the intended object
                prob += z_hit * np.exp(-(z*z)/(2.0*sigma_hit*sigma_hit)) / (sigma_hit * np.sqrt(2.0*np.pi))

                # observed range is less than the predicted range - short reading
                if r < d:
                    prob += 2.0 * z_short * (d - r) / float(d)

                # erroneous max range measurement
                if int(r) == int(self.MAX_RANGE_PX):
                    prob += z_max

                # random measurement
                if r < int(self.MAX_RANGE_PX):
                    prob += z_rand * 1.0/float(self.MAX_RANGE_PX)

                norm += prob
                self.sensor_model_table[int(r),int(d)] = prob

            # normalize
            self.sensor_model_table[:,int(d)] /= norm

        # upload the sensor model to RangeLib for ultra fast resolution
        if self.RANGELIB_VAR > 0:
            self.range_method.set_sensor_model(self.sensor_model_table)

    # motion_model 함수는 yoo 담당
    def motion_model(self, proposal_dist, action):
        '''
        The motion model applies the odometry to the particle distribution. Since there the odometry
        data is inaccurate, the motion model mixes in gaussian noise to spread out the distribution.

        Vectorized motion model. Computing the motion model over all particles is thousands of times
        faster than doing it for each particle individually due to vectorization and reduction in
        function call overhead
        
        TODO this could be better, but it works for now
            - fixed random noise is not very realistic
            - ackermann model provides bad estimates at high speed
        '''
        # rotate the action into the coordinate space of each particle
        # t1 = time.time()
        cosines = np.cos(proposal_dist[:,2])
        sines = np.sin(proposal_dist[:,2])

        self.local_deltas[:,0] = cosines*action[0] - sines*action[1]
        self.local_deltas[:,1] = sines*action[0] + cosines*action[1]
        self.local_deltas[:,2] = action[2]

        proposal_dist[:,:] += self.local_deltas

        dist = float(np.hypot(action[0], action[1]))
        rot = float(abs(action[2]))
        sx = self.MOTION_DISPERSION_X + self.MOTION_K_X * dist
        sy = self.MOTION_DISPERSION_Y + self.MOTION_K_Y * dist
        sth = (self.MOTION_DISPERSION_THETA + self.MOTION_K_TH_ROT * rot
               + self.MOTION_K_TH_TRANS * dist)
        # noise in each particle's own frame (forward / sideways), as odometry errs
        nx = np.random.normal(0.0, sx, size=self.MAX_PARTICLES)
        ny = np.random.normal(0.0, sy, size=self.MAX_PARTICLES)
        proposal_dist[:,0] += cosines * nx - sines * ny
        proposal_dist[:,1] += sines * nx + cosines * ny
        proposal_dist[:,2] += np.random.normal(0.0, sth, size=self.MAX_PARTICLES)
        # keep headings in [-pi, pi) so they can be averaged and compared
        proposal_dist[:,2] = np.mod(proposal_dist[:,2] + np.pi, 2.0 * np.pi) - np.pi

    def sensor_model(self, proposal_dist, obs, weights):
        '''
        This function computes a probablistic weight for each particle in the proposal distribution.
        These weights represent how probable each proposed (x,y,theta) pose is given the measured
        ranges from the lidar scanner.

        There are 4 different variants using various features of RangeLibc for demonstration purposes.
        - VAR_REPEAT_ANGLES_EVAL_SENSOR is the most stable, and is very fast.
        - VAR_NO_EVAL_SENSOR_MODEL directly indexes the precomputed sensor model. This is slow
                                   but it demonstrates what self.range_method.eval_sensor_model does
        - VAR_RADIAL_CDDT_OPTIMIZATIONS is only compatible with CDDT or PCDDT, it implments the radial
                                        optimizations to CDDT which simultaneously performs ray casting
                                        in two directions, reducing the amount of work by roughly a third
        '''
        
        num_rays = self.downsampled_angles.shape[0]
        # only allocate buffers once to avoid slowness
        if self.first_sensor_update:
            if self.RANGELIB_VAR <= 1:
                self.queries = np.zeros((num_rays*self.MAX_PARTICLES,3), dtype=np.float32)
            else:
                self.queries = np.zeros((self.MAX_PARTICLES,3), dtype=np.float32)

            self.ranges = np.zeros(num_rays*self.MAX_PARTICLES, dtype=np.float32)
            self.tiled_angles = np.tile(self.downsampled_angles, self.MAX_PARTICLES)
            self.first_sensor_update = False

        if self.RANGELIB_VAR == VAR_RADIAL_CDDT_OPTIMIZATIONS:
            if 'cddt' in self.WHICH_RM:
                self.queries[:,:] = proposal_dist[:,:]
                self.range_method.calc_range_many_radial_optimized(num_rays, self.downsampled_angles[0], self.downsampled_angles[-1], self.queries, self.ranges)

                # evaluate the sensor model
                self.range_method.eval_sensor_model(obs, self.ranges, self.weights, num_rays, self.MAX_PARTICLES)
                # apply the squash factor
                self.weights = np.power(self.weights, self.INV_SQUASH_FACTOR)
            else:
                self.get_logger().info('Cannot use radial optimizations with non-CDDT based methods, use rangelib_variant 2')
        elif self.RANGELIB_VAR == VAR_REPEAT_ANGLES_EVAL_SENSOR_ONE_SHOT:
            self.queries[:,:] = proposal_dist[:,:]
            self.range_method.calc_range_repeat_angles_eval_sensor_model(self.queries, self.downsampled_angles, obs, self.weights)
            np.power(self.weights, self.INV_SQUASH_FACTOR, self.weights)
        elif self.RANGELIB_VAR == VAR_REPEAT_ANGLES_EVAL_SENSOR:
            if self.SHOW_FINE_TIMING:
                t_start = time.time()
            # this version demonstrates what this would look like with coordinate space conversion pushed to rangelib
            self.queries[:,:] = proposal_dist[:,:]
            if self.SHOW_FINE_TIMING:
                t_init = time.time()
            self.range_method.calc_range_repeat_angles(self.queries, self.downsampled_angles, self.ranges)
            if self.SHOW_FINE_TIMING:
                t_range = time.time()
            # evaluate the sensor model on the GPU
            self.range_method.eval_sensor_model(obs, self.ranges, self.weights, num_rays, self.MAX_PARTICLES)
            if self.SHOW_FINE_TIMING:
                t_eval = time.time()
            np.power(self.weights, self.INV_SQUASH_FACTOR, self.weights)
            if self.SHOW_FINE_TIMING:
                t_squash = time.time()
                t_total = (t_squash - t_start) / 100.0

            if self.SHOW_FINE_TIMING and self.iters % 10 == 0:
                self.get_logger().info(str(['sensor_model: init: ', np.round((t_init-t_start)/t_total, 2), 'range:', np.round((t_range-t_init)/t_total, 2), \
                      'eval:', np.round((t_eval-t_range)/t_total, 2), 'squash:', np.round((t_squash-t_eval)/t_total, 2)]))
        elif self.RANGELIB_VAR == VAR_CALC_RANGE_MANY_EVAL_SENSOR:
            # this version demonstrates what this would look like with coordinate space conversion pushed to rangelib
            # this part is inefficient since it requires a lot of effort to construct this redundant array
            self.queries[:,0] = np.repeat(proposal_dist[:,0], num_rays)
            self.queries[:,1] = np.repeat(proposal_dist[:,1], num_rays)
            self.queries[:,2] = np.repeat(proposal_dist[:,2], num_rays)
            self.queries[:,2] += self.tiled_angles

            self.range_method.calc_range_many(self.queries, self.ranges)

            # evaluate the sensor model on the GPU
            self.range_method.eval_sensor_model(obs, self.ranges, self.weights, num_rays, self.MAX_PARTICLES)
            np.power(self.weights, self.INV_SQUASH_FACTOR, self.weights)
        elif self.RANGELIB_VAR == VAR_NO_EVAL_SENSOR_MODEL:
            # this version directly uses the sensor model in Python, at a significant computational cost
            self.queries[:,0] = np.repeat(proposal_dist[:,0], num_rays)
            self.queries[:,1] = np.repeat(proposal_dist[:,1], num_rays)
            self.queries[:,2] = np.repeat(proposal_dist[:,2], num_rays)
            self.queries[:,2] += self.tiled_angles

            # compute the ranges for all the particles in a single functon call
            self.range_method.calc_range_many(self.queries, self.ranges)

            # resolve the sensor model by discretizing and indexing into the precomputed table
            obs /= float(self.map_info.resolution)
            ranges = self.ranges / float(self.map_info.resolution)
            obs[obs > self.MAX_RANGE_PX] = self.MAX_RANGE_PX
            ranges[ranges > self.MAX_RANGE_PX] = self.MAX_RANGE_PX

            intobs = np.rint(obs).astype(np.uint16)
            intrng = np.rint(ranges).astype(np.uint16)

            # compute the weight for each particle
            for i in range(self.MAX_PARTICLES):
                weight = np.product(self.sensor_model_table[intobs,intrng[i*num_rays:(i+1)*num_rays]])
                weight = np.power(weight, self.INV_SQUASH_FACTOR)
                weights[i] = weight
        else:
            self.get_logger().info('PLEASE SET rangelib_variant PARAM to 0-4')

    def MCL(self, a, o):
        '''
        Performs one step of Monte Carlo Localization.
            1. resample particle distribution to form the proposal distribution
            2. apply the motion model
            3. apply the sensor model
            4. normalize particle weights

        This is in the critical path of code execution, so it is optimized for speed.
        '''
        if self.SHOW_FINE_TIMING:
            t = time.time()
        # draw the proposal distribution from the old particles
        proposal_indices = np.random.choice(self.particle_indices, self.MAX_PARTICLES, p=self.weights)
        proposal_distribution = self.particles[proposal_indices,:]
        if self.SHOW_FINE_TIMING:
            t_propose = time.time()

        # compute the motion model to update the proposal distribution
        self.motion_model(proposal_distribution, a)
        if self.SHOW_FINE_TIMING:
            t_motion = time.time()

        # compute the sensor model
        self.sensor_model(proposal_distribution, o, self.weights)
        if self.SHOW_FINE_TIMING:
            t_sensor = time.time()

        # normalize importance weights
        self.weights /= np.sum(self.weights)
        if self.SHOW_FINE_TIMING:
            t_norm = time.time()
        
        # -------------------- normalize weights (robust) --------------------
        # (a) 비정상 값 치환
        #   - NaN/Inf -> 0 으로 (일단 버리되 아래서 바닥값 더해줌)
        np.nan_to_num(self.weights, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        # (b) 음수 방지 (수치오차로 음수 튀는 경우)
        np.maximum(self.weights, 0.0, out=self.weights)

        # (c) 전부 0 이면 균등 분포로 리셋
        wsum = float(np.sum(self.weights))
        if not np.isfinite(wsum) or wsum <= 0.0:
            self.get_logger().warn('Weight sum invalid (nan/inf/zero). Resetting to uniform.')
            self.weights.fill(1.0 / self.MAX_PARTICLES)
        else:
        # (d) 작은 바닥값을 더해 디바이드바이제로/언더플로우 완화
        #     epsilon은 파티클 수에 따라 작게 설정
            eps = 1e-12
            self.weights += eps
            self.weights /= np.sum(self.weights)
        # ----------------------------------------------------------------------

        if self.SHOW_FINE_TIMING:
            t_norm = time.time()
            t_total = (t_norm - t) / 100.0
        if self.SHOW_FINE_TIMING and self.iters % 10 == 0:
            self.get_logger().info(str([
                'MCL: propose:', np.round((t_propose - t) / t_total, 2),
                'motion:', np.round((t_motion - t_propose) / t_total, 2),
                'sensor:', np.round((t_sensor - t_motion) / t_total, 2),
                'norm:',   np.round((t_norm - t_sensor) / t_total, 2)
            ]))

        # save the particles
        self.particles = proposal_distribution
    
    # expected_pose 함수는 yoo 담당
    def expected_pose(self):
        '''Weighted mean pose. Heading uses the circular mean: an arithmetic mean of
        particles at +179 and -179 deg would point the car backwards (0 deg).'''
        w = self.weights
        x = np.dot(self.particles[:, 0], w)
        y = np.dot(self.particles[:, 1], w)
        th = np.arctan2(np.dot(np.sin(self.particles[:, 2]), w),
                        np.dot(np.cos(self.particles[:, 2]), w))
        return np.array([x, y, th])

    # update 함수는 yoo 담당
    def update(self):
        '''
        Apply the MCL function to update particle filter state. 

        Ensures the state is correctly initialized, and acquires the state lock before proceeding.
        '''
        if self.lidar_initialized and self.odom_initialized and self.map_initialized:
            if self.state_lock.locked():
                self.get_logger().info('Concurrency error avoided')
            else:
                self.state_lock.acquire()
                self.timer.tick()
                self.iters += 1

                t1 = time.time()
                st = self.last_stamp
                age = (t1 - (st.sec + st.nanosec * 1e-9)) * 1e3 if st is not None else 0.0
                observation = np.copy(self.downsampled_ranges).astype(np.float32)
                action = np.copy(self.odometry_data)
                self.odometry_data = np.zeros(3)

                # run the MCL update algorithm
                self.MCL(action, observation)

                # compute the expected value of the robot pose
                self.inferred_pose = self.expected_pose()
                # laser to base_link
                self.inferred_pose[0] = self.inferred_pose[0] - 0.27 * np.cos(self.inferred_pose[2])
                self.inferred_pose[1] = self.inferred_pose[1] - 0.27 * np.sin(self.inferred_pose[2])
                self.state_lock.release()
                t2 = time.time()

                # publish transformation frame based on inferred pose
                self.publish_tf(self.inferred_pose, self.last_stamp)

                # this is for tracking particle filter speed
                ips = 1.0 / (t2 - t1)
                self.smoothing.append(ips)
                if self.iters % 10 == 0:
                    # self.get_logger().info(str(['iters per sec:', int(self.timer.fps()), ' possible:', int(self.smoothing.mean())]))
                    pass

                self.visualize()
                self.note_timing(t1, t2, time.time(), age)

    # note_timing 함수는 yoo 담당
    def note_timing(self, t1, t2, t3, age_ms):
        '''Diagnostics: updates/s, MCL and total time per update, age of the input at start.'''
        if self.TIMING_PERIOD <= 0.0:
            return
        tm = self.tm
        tm['n'] += 1
        tm['mcl'] += t2 - t1
        tm['total'] += t3 - t1
        tm['age'] += age_ms
        tm['age_max'] = max(tm['age_max'], age_ms)
        span = t3 - tm['t0']
        if span >= self.TIMING_PERIOD:
            n = tm['n']
            self.get_logger().info(
                f"timing: {n / span:.1f} updates/s | MCL {1e3 * tm['mcl'] / n:.1f} ms, "
                f"total {1e3 * tm['total'] / n:.1f} ms per update | input age at start "
                f"{tm['age'] / n:.0f} ms (max {tm['age_max']:.0f})")
            self.tm = {'n': 0, 'mcl': 0.0, 'total': 0.0, 'age': 0.0, 'age_max': 0.0, 't0': t3}

# import argparse
# import sys
# parser = argparse.ArgumentParser(description='Particle filter.')
# parser.add_argument('--config', help='Path to yaml file containing config parameters. Helpful for calling node directly with Python for profiling.')

# def load_params_from_yaml(fp):
#     from yaml import load
#     with open(fp, 'r') as infile:
#         yaml_data = load(infile)
#         for param in yaml_data:
#             print 'param:', param, ':', yaml_data[param]
#             rospy.set_param('~'+param, yaml_data[param])

# # this function can be used to generate flame graphs easily
# def make_flamegraph(filterx=None):
#     import flamegraph, os
#     perf_log_path = os.path.join(os.path.dirname(__file__), '../tmp/perf.log')
#     flamegraph.start_profile_thread(fd=open(perf_log_path, 'w'),
#                                     filter=filterx,
#                                     interval=0.001)

def main(args=None):
    rclpy.init(args=args)
    pf = ParticleFiler()
    rclpy.spin(pf)

if __name__ == '__main__':
    main()

# if __name__=='__main__':
#     rospy.init_node('particle_filter')

#     args,_ = parser.parse_known_args()
#     if args.config:
#         load_params_from_yaml(args.config)

#     # make_flamegraph(r'update')

#     pf = ParticleFiler()
#     rospy.spin()