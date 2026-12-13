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

# libraries
import numpy as np
import range_libc
import time
import math
import collections
from threading import Lock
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
        self.declare_parameter('scan_topic')
        self.declare_parameter('odometry_topic')
        # (2026-11-30 추가) 시각 동기화 / 지연 보상 / 시각화 주기 / 이동량 비례 모션 잡음
        self.declare_parameter('sync_scan_odom', True)
        # (2026-12-10) PF 추정 자세의 변화로 속도를 계산해 /pf/pose/odom twist 에 싣는다 (EKF 속도 입력용, GT 대체)
        self.declare_parameter('twist_from_pose', False)
        self.declare_parameter('twist_window', 0.1)
        self.declare_parameter('twist_min_vx', -1.0)
        self.declare_parameter('twist_max_accel', 15.0)
        self.declare_parameter('predict_to_latest_odom', True)
        self.declare_parameter('predict_to_now', True)
        self.declare_parameter('predict_max_time', 0.1)
        self.declare_parameter('viz_rate', 10.0)
        self.declare_parameter('motion_noise_scaled', False)
        self.declare_parameter('motion_noise_x_per_m', 0.1)
        self.declare_parameter('motion_noise_y_per_m', 0.05)
        self.declare_parameter('motion_noise_theta_per_rad', 0.2)
        self.declare_parameter('motion_noise_theta_per_m', 0.05)
        self.declare_parameter('log_timing', False)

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

        # scan 시각에 맞춘 odom 으로 MCL 을 돌리고, 결과를 최신 odom 시각까지 예측해서 발행
        self.SYNC_SCAN_ODOM = bool(self.get_parameter('sync_scan_odom').value)
        self.TWIST_FROM_POSE = bool(self.get_parameter('twist_from_pose').value)
        self.TWIST_WINDOW = float(self.get_parameter('twist_window').value)
        self.TWIST_MIN_VX = float(self.get_parameter('twist_min_vx').value)
        self.TWIST_MAX_ACCEL = float(self.get_parameter('twist_max_accel').value)
        self.pf_twist_t = None
        self.pose_hist = collections.deque()      # (시각, x, y, 연속 theta): PF 추정 자세 이력
        self.pf_twist = (0.0, 0.0, 0.0)           # 차체 기준 (vx, vy, yaw rate)
        self.twist_hold_until = 0.0               # 자세 초기화 직후 수렴하는 동안은 속도 0 으로 둔다 (time.time 기준)
        self.PREDICT_TO_LATEST = bool(self.get_parameter('predict_to_latest_odom').value)
        # 최신 odom 시각에서 발행 순간(now)까지 EKF 속도/요레이트로 더 예측하고 stamp 를 now 로 찍는다
        self.PREDICT_TO_NOW = bool(self.get_parameter('predict_to_now').value)
        self.PREDICT_MAX_T = float(self.get_parameter('predict_max_time').value)
        viz_rate = float(self.get_parameter('viz_rate').value)
        self.VIZ_PERIOD = 1.0 / viz_rate if viz_rate > 0.0 else 0.0
        self.last_viz_time = 0.0
        # 모션 잡음을 이동량에 비례시킴: sigma = motion_dispersion_* (하한) + 비례항
        self.MOTION_NOISE_SCALED = bool(self.get_parameter('motion_noise_scaled').value)
        self.NOISE_X_PER_M = float(self.get_parameter('motion_noise_x_per_m').value)
        self.NOISE_Y_PER_M = float(self.get_parameter('motion_noise_y_per_m').value)
        self.NOISE_TH_PER_RAD = float(self.get_parameter('motion_noise_theta_per_rad').value)
        self.NOISE_TH_PER_M = float(self.get_parameter('motion_noise_theta_per_m').value)
        self.LOG_TIMING = bool(self.get_parameter('log_timing').value)
        self._timing = {'n': 0, 'sum': 0.0, 'max': 0.0, 't0': time.time()}

        # odom 이력 (시각, x, y, theta) 과 scan 시각
        self.odom_hist = collections.deque(maxlen=200)
        self.scan_stamp = None          # 최신 scan 의 시각 [s]
        self.scan_stamp_msg = None
        self.mcl_odom_pose = None       # 직전 MCL 이 끝난 시점(scan 시각)의 odom 자세
        self.use_header_stamps = None   # None: 아직 판정 전
        self.latest_odom_stamp_msg = None
        self.scan_seq = 0
        self.mcl_scan_seq = -1          # 직전 MCL 에 쓴 scan 번호 (같은 scan 으로 두 번 갱신하지 않음)
        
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
        self.laser_sub = self.create_subscription(
            LaserScan,
            self.get_parameter('scan_topic').value,
            self.lidarCB,
            1)
        self.odom_sub = self.create_subscription(
            Odometry,
            self.get_parameter('odometry_topic').value,
            self.odomCB,
            1)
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
            if self.TWIST_FROM_POSE:
                odom.child_frame_id = 'car_state/base_link'
                odom.twist.twist.linear.x = self.pf_twist[0]
                odom.twist.twist.linear.y = self.pf_twist[1]
                odom.twist.twist.angular.z = self.pf_twist[2]
                tc = [0.0] * 36
                tc[0] = tc[7] = 0.2       # vx, vy 분산 [m^2/s^2]. EKF 가 IMU ax 도 쓰므로 잡음을 덜 넘기게 (가속도 없이 0.05 는 220 ms 지연)
                tc[35] = 0.1
                for i in (14, 21, 28):
                    tc[i] = 1e3
                odom.twist.covariance = tc
            else:
                odom.twist.twist.linear.x = self.current_speed
            self.odom_pub.publish(odom)
        
        return

    def update_pf_twist(self, pose, stamp):
        '''PF 추정 자세를 twist_window [s] 구간으로 차분해 차체 기준 속도를 구한다.
        한 scan 간격(약 25 ms)으로 차분하면 자세 잡음(~1 cm)이 0.4 m/s 속도 잡음이 되어 구간을 넓게 잡는다.'''
        t = Utils_stamp(stamp)
        th = float(pose[2])
        if time.time() < self.twist_hold_until:
            self.pose_hist.clear()
            self.pf_twist = (0.0, 0.0, 0.0)
            self.pf_twist_t = None
            return
        if self.pose_hist:
            if t <= self.pose_hist[-1][0]:
                return
            th = self.pose_hist[-1][3] + wrap_angle(th - self.pose_hist[-1][3])
        self.pose_hist.append((t, float(pose[0]), float(pose[1]), th))
        while len(self.pose_hist) > 2 and t - self.pose_hist[1][0] >= self.TWIST_WINDOW:
            self.pose_hist.popleft()
        t0, x0, y0, th0 = self.pose_hist[0]
        dt = t - t0
        if dt < 0.5 * self.TWIST_WINDOW or dt > 1.0:
            return
        vx_w, vy_w = (float(pose[0]) - x0) / dt, (float(pose[1]) - y0) / dt
        thm = 0.5 * (th + th0)      # 구간 가운데 헤딩으로 차체 좌표계로 돌린다
        c, s = math.cos(thm), math.sin(thm)
        vx, vy, wz = c * vx_w + s * vy_w, -s * vx_w + c * vy_w, (th - th0) / dt
        if abs(vx) > 12.0 or vx < self.TWIST_MIN_VX or abs(vy) > 3.0 or abs(wz) > 10.0:
            # 차가 낼 수 없는 속도 = PF 자세가 점프한 것. 이력을 버리고 직전 속도를 유지한다
            # (후진하지 않으므로 -1 m/s 아래도 점프: 출발 직후 -11 m/s 가 통과해 EKF -> PF 로
            #  되먹임되어 PF 가 5 m 뒤로 발산했다, b18 seed 7)
            self.pose_hist.clear()
            self.pose_hist.append((t, float(pose[0]), float(pose[1]), th))
            return
        # 가속도 한계: 한 번에 바뀌는 속도를 TWIST_MAX_ACCEL * (갱신 간격) 으로 자른다
        if self.TWIST_MAX_ACCEL > 0.0 and self.pf_twist_t is not None:
            dv = self.TWIST_MAX_ACCEL * max(t - self.pf_twist_t, 1e-3)
            pvx, pvy, _pw = self.pf_twist
            vx = min(max(vx, pvx - dv), pvx + dv)
            vy = min(max(vy, pvy - dv), pvy + dv)
        self.pf_twist_t = t
        self.pf_twist = (vx, vy, wz)

    def publish_pose(self, pose, stamp):
        '''
        추정 자세를 /pf/viz/inferred_pose 로 발행한다.
        (원래는 visualize() 안에 있어서 viz=0 이면 주행에 쓰는 자세까지 끊겼다)
        '''
        ps = PoseStamped()
        ps.header.stamp = stamp
        ps.header.frame_id = 'map'
        ps.pose.position.x = float(pose[0])
        ps.pose.position.y = float(pose[1])
        ps.pose.orientation = Utils.angle_to_quaternion(pose[2])
        self.pose_pub.publish(ps)

    def visualize(self):
        '''
        Publish various visualization messages (파티클, 가짜 scan). viz_rate 로 주기를 제한한다.
        '''
        if not self.DO_VIZ:
            return
        now = time.time()
        if self.VIZ_PERIOD > 0.0 and now - self.last_viz_time < self.VIZ_PERIOD:
            return
        self.last_viz_time = now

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

    def lidarCB(self, msg):
        '''
        Initializes reused buffers, and stores the relevant laser scanner data for later use.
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
        # scan 시각: header stamp 와 수신 시각을 둘 다 저장 (어느 쪽을 쓸지는 update 에서 판정)
        self.scan_stamp_msg = msg.header.stamp
        self.scan_times = (Utils_stamp(msg.header.stamp), time.time())
        self.scan_seq += 1
        self.lidar_initialized = True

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

        if isinstance(self.last_pose, np.ndarray):
            # changes in x,y,theta in local coordinate system of the car
            rot = Utils.rotation_matrix(-self.last_pose[2])
            delta = np.array([position - self.last_pose[0:2]]).transpose()
            local_delta = (rot*delta).transpose()
            
            # 각도 차이를 [-pi, pi] 로 감싼다 (원래는 +-pi 경계에서 2pi 가 튀었다)
            self.odometry_data = np.array([local_delta[0,0], local_delta[0,1], wrap_angle(orientation - self.last_pose[2])])
            self.last_pose = pose
            self.last_stamp = msg.header.stamp
            self.odom_initialized = True
        else:
            self.get_logger().info('...Received first Odometry message')
            self.last_pose = pose

        # odom 이력: (header 시각, 수신 시각, x, y, 연속 theta)
        th = orientation
        if self.odom_hist:
            th = self.odom_hist[-1][4] + wrap_angle(orientation - self.odom_hist[-1][4])
        tw = msg.twist.twist
        self.odom_hist.append((Utils_stamp(msg.header.stamp), time.time(), position[0], position[1], th,
                               tw.linear.x, tw.linear.y, tw.angular.z))
        self.latest_odom_stamp_msg = msg.header.stamp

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

    def initialize_particles_pose(self, pose):
        '''
        Initialize particles in the general region of the provided pose.
        '''
        self.get_logger().info('SETTING POSE')
        self.get_logger().info(str([pose.position.x, pose.position.y]))
        self.state_lock.acquire()
        self.weights = np.ones(self.MAX_PARTICLES) / float(self.MAX_PARTICLES)
        self.particles[:,0] = pose.position.x + np.random.normal(loc=0.0,scale=0.5,size=self.MAX_PARTICLES)
        self.particles[:,1] = pose.position.y + np.random.normal(loc=0.0,scale=0.5,size=self.MAX_PARTICLES)
        self.particles[:,2] = Utils.quaternion_to_angle(pose.orientation) + np.random.normal(loc=0.0,scale=0.4,size=self.MAX_PARTICLES)
        # 자세를 새로 잡으면 이력을 버리고 1 s 동안 속도 0 (점프가 속도로 계산되어 EKF -> PF 로 되먹임되면 발산한다)
        self.pose_hist.clear()
        self.pf_twist = (0.0, 0.0, 0.0)
        self.pf_twist_t = None
        self.twist_hold_until = time.time() + 1.0
        self.state_lock.release()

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
        sx, sy, sth = self.MOTION_DISPERSION_X, self.MOTION_DISPERSION_Y, self.MOTION_DISPERSION_THETA
        if self.MOTION_NOISE_SCALED:
            # 이번 업데이트 동안 움직인 만큼 잡음을 키운다 (원래는 정지/고속 모두 같은 잡음)
            dist = math.hypot(action[0], action[1])
            sx += self.NOISE_X_PER_M * dist
            sy += self.NOISE_Y_PER_M * dist
            sth += self.NOISE_TH_PER_RAD * abs(action[2]) + self.NOISE_TH_PER_M * dist
        proposal_dist[:,0] += np.random.normal(loc=0.0,scale=sx,size=self.MAX_PARTICLES)
        proposal_dist[:,1] += np.random.normal(loc=0.0,scale=sy,size=self.MAX_PARTICLES)
        proposal_dist[:,2] += np.random.normal(loc=0.0,scale=sth,size=self.MAX_PARTICLES)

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
    
    def expected_pose(self):
        # returns the expected value of the pose given the particle distribution
        # 각도는 원형 평균 (산술 평균은 +-pi 를 걸친 분포에서 반대 방향이 된다)
        pose = np.dot(self.particles.transpose(), self.weights)
        pose[2] = math.atan2(np.dot(np.sin(self.particles[:,2]), self.weights),
                             np.dot(np.cos(self.particles[:,2]), self.weights))
        return pose

    def odom_at(self, t, use_header):
        '''odom 이력에서 시각 t 의 자세 (x, y, theta) 를 선형 보간한다. 범위 밖이면 끝값.'''
        k = 0 if use_header else 1
        H = self.odom_hist
        if t >= H[-1][k]:
            return np.array(H[-1][2:5])
        if t <= H[0][k]:
            return np.array(H[0][2:5])
        for i in range(len(H) - 1, 0, -1):
            if H[i - 1][k] <= t:
                a, b = H[i - 1], H[i]
                span = b[k] - a[k]
                w = (t - a[k]) / span if span > 1e-9 else 1.0
                return np.array([a[j] + w * (b[j] - a[j]) for j in (2, 3, 4)])
        return np.array(H[-1][2:5])

    def predict_output(self, pose_at_scan_odom, odom_scan):
        '''
        MCL 결과(scan 시각)를 발행용 자세로 만든다.
        1) scan 시각 ~ 최신 odom 시각: odom 변화량을 더한다 (predict_to_latest_odom)
        2) 최신 odom 시각 ~ 지금: 최신 odom 의 속도/요레이트로 등속 예측 (predict_to_now)
        stamp 는 (2)를 했으면 지금, 아니면 최신 odom 시각.
        '''
        H = self.odom_hist[-1]
        latest = np.array(H[2:5])
        out = compose_pose(pose_at_scan_odom, relative_pose(odom_scan, latest))
        if self.PREDICT_TO_NOW:
            now_msg = self.get_clock().now()
            t_now = now_msg.nanoseconds * 1e-9
            t_latest = H[0] if self.use_header_stamps else H[1]
            dt = min(max(t_now - t_latest, 0.0), self.PREDICT_MAX_T)
            vx, vy, wz = H[5], H[6], H[7]
            # odom twist 는 차체(base_link) 좌표계
            d = np.array([vx * dt - 0.5 * vy * wz * dt * dt, vy * dt + 0.5 * vx * wz * dt * dt, wz * dt])
            out = compose_pose(out, d)
            return out, now_msg.to_msg()
        stamp = self.latest_odom_stamp_msg if self.use_header_stamps else self.get_clock().now().to_msg()
        return out, stamp

    def choose_clock(self):
        '''scan 과 odom 의 header stamp 가 같은 시계면 stamp 를, 아니면 수신 시각을 쓴다.'''
        if self.use_header_stamps is None:
            ts, to = self.scan_times[0], self.odom_hist[-1][0]
            self.use_header_stamps = ts > 0.0 and to > 0.0 and abs(ts - to) < 0.5
            self.get_logger().info('scan/odom sync uses ' + ('header stamps' if self.use_header_stamps else
                                   f'receive times (stamps differ: scan {ts:.3f}, odom {to:.3f})'))
        return self.use_header_stamps

    def update(self):
        '''
        Apply the MCL function to update particle filter state. 

        Ensures the state is correctly initialized, and acquires the state lock before proceeding.

        (2026-11-30 수정)
        - sync_scan_odom: 모션 모델 입력을 "직전 scan 시각 ~ 이번 scan 시각"의 odom 변화량으로 계산한다.
          원래는 odom 도착 간격의 변화량을 쓰고 scan 은 그 시각과 상관없는 최신 것을 썼다.
        - predict_to_latest_odom: MCL 결과(scan 시각의 자세)에 "scan 시각 ~ 최신 odom 시각"의
          odom 변화량을 더해 발행하고, stamp 는 최신 odom 시각으로 찍는다 (지연 보상).
        - 추정 자세는 시각화와 별도로 항상 발행한다.
        '''
        if not (self.lidar_initialized and self.odom_initialized and self.map_initialized):
            return
        if self.state_lock.locked():
            self.get_logger().info('Concurrency error avoided')
            return
        self.state_lock.acquire()
        self.timer.tick()
        self.iters += 1
        t1 = time.time()

        observation = np.copy(self.downsampled_ranges).astype(np.float32)
        sync = self.SYNC_SCAN_ODOM and len(self.odom_hist) >= 2
        if sync and self.scan_seq == self.mcl_scan_seq and isinstance(self.inferred_pose, np.ndarray):
            # 새 scan 이 없으면 MCL 은 건너뛰고, 직전 결과를 최신 odom 까지 예측해서 발행만 한다
            self.state_lock.release()
            if self.PREDICT_TO_LATEST:
                out_pose, stamp = self.predict_output(self.inferred_pose, self.mcl_odom_pose)
                self.publish_pose(out_pose, stamp)
                self.publish_tf(out_pose, stamp)
            return
        self.mcl_scan_seq = self.scan_seq
        if sync:
            use_header = self.choose_clock()
            t_scan = self.scan_times[0] if use_header else self.scan_times[1]
            odom_scan = self.odom_at(t_scan, use_header)
            if self.mcl_odom_pose is None:
                action = np.zeros(3)
            else:
                action = relative_pose(self.mcl_odom_pose, odom_scan)
            self.mcl_odom_pose = odom_scan
            self.odometry_data = np.zeros(3)
        else:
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

        out_pose = self.inferred_pose
        if sync and self.PREDICT_TO_LATEST:
            out_pose, stamp = self.predict_output(self.inferred_pose, odom_scan)
        elif sync and use_header:
            stamp = self.scan_stamp_msg
        else:
            stamp = self.get_clock().now().to_msg()

        if self.TWIST_FROM_POSE:
            self.update_pf_twist(out_pose, stamp)
        self.publish_pose(out_pose, stamp)
        # publish transformation frame based on inferred pose
        self.publish_tf(out_pose, stamp)
        t2 = time.time()

        # this is for tracking particle filter speed
        self.smoothing.append(1.0 / max(t2 - t1, 1e-6))
        if self.LOG_TIMING:
            st = self._timing
            st['n'] += 1
            st['sum'] += t2 - t1
            st['max'] = max(st['max'], t2 - t1)
            if t2 - st['t0'] >= 2.0:
                self.get_logger().info(f"[timing] update {st['n'] / (t2 - st['t0']):.1f} Hz, "
                                       f"mean {st['sum'] / st['n'] * 1e3:.1f} ms, max {st['max'] * 1e3:.1f} ms")
                self._timing = {'n': 0, 'sum': 0.0, 'max': 0.0, 't0': t2}

        self.visualize()


def wrap_angle(a):
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def Utils_stamp(stamp):
    return stamp.sec + stamp.nanosec * 1e-9


def relative_pose(a, b):
    '''a 좌표계에서 본 b 의 자세 (dx, dy, dtheta).'''
    c, s = math.cos(a[2]), math.sin(a[2])
    dx, dy = b[0] - a[0], b[1] - a[1]
    return np.array([c * dx + s * dy, -s * dx + c * dy, wrap_angle(b[2] - a[2])])


def compose_pose(p, d):
    '''자세 p 에서 상대 이동 d 를 더한 자세.'''
    c, s = math.cos(p[2]), math.sin(p[2])
    return np.array([p[0] + c * d[0] - s * d[1], p[1] + s * d[0] + c * d[1], wrap_angle(p[2] + d[2])])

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