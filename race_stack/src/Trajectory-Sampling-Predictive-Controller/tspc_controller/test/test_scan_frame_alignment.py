import math
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from tspc_controller.tspc_node import MPCNode


class ScanFrameAlignmentTest(unittest.TestCase):
    def test_delayed_scan_agrees_with_current_path_and_fan(self):
        stamp = SimpleNamespace(sec=1, nanosec=0)
        node = SimpleNamespace(
            lidar_local=np.array([[1.2, 0.0]]),
            last_scan=SimpleNamespace(header=SimpleNamespace(stamp=stamp)),
            scan_pose_sync=True,
            pose_at=lambda _: (0.0, 0.0, math.pi / 2),
            current_x=0.0,
            current_y=0.8,
            current_yaw=math.pi / 2,
            current_speed=1.0,
            safety_check_t=0.2,
            collision_radius=0.15,
            path_steer=0.0,
            prev_steer=0.0,
        )
        distance = np.array([0.0, 0.4, 0.6])
        straight = np.zeros(3)
        path = {"x": straight, "y": 0.8 + distance, "cum": distance}

        aligned = MPCNode.lidar_in_current_pose(node)
        np.testing.assert_allclose(aligned, [[0.4, 0.0]], atol=1e-12)
        self.assertFalse(MPCNode.path_collides(node, path, node.lidar_local))
        self.assertTrue(MPCNode.path_collides(node, path, aligned))

        raw_collision, _ = MPCNode.check_collision_and_cost(
            node, distance, straight, 0.0, path, node.lidar_local,
        )
        aligned_collision, _ = MPCNode.check_collision_and_cost(
            node, distance, straight, 0.0, path, aligned,
        )
        self.assertFalse(raw_collision)
        self.assertTrue(aligned_collision)

    def test_rotated_scan_and_disabled_sync(self):
        stamp = SimpleNamespace(sec=3, nanosec=0)
        node = SimpleNamespace(
            lidar_local=np.array([[1.0, 0.0]]),
            last_scan=SimpleNamespace(header=SimpleNamespace(stamp=stamp)),
            scan_pose_sync=True,
            pose_at=lambda _: (2.0, 3.0, math.pi / 2),
            current_x=2.0,
            current_y=3.0,
            current_yaw=0.0,
        )
        np.testing.assert_allclose(
            MPCNode.lidar_in_current_pose(node), [[0.0, 1.0]], atol=1e-12,
        )
        node.scan_pose_sync = False
        self.assertIs(MPCNode.lidar_in_current_pose(node), node.lidar_local)


class ScanGenerationTest(unittest.TestCase):
    def test_republished_scan_does_not_confirm_or_refresh(self):
        node = SimpleNamespace(last_scan_stamp_ns=0, scan_generation=0)
        stamp = SimpleNamespace(sec=1, nanosec=0)
        scan = SimpleNamespace(header=SimpleNamespace(stamp=stamp))
        with patch("tspc_controller.tspc_node.time.monotonic", side_effect=[10.0, 12.0]):
            MPCNode.lidar_callback(node, scan)
            MPCNode.lidar_callback(node, scan)
            self.assertEqual(node.scan_generation, 1)
            self.assertEqual(node.last_scan_received_at, 10.0)

            stamp.nanosec = 10
            MPCNode.lidar_callback(node, scan)
            self.assertEqual(node.scan_generation, 2)
            self.assertEqual(node.last_scan_received_at, 12.0)

    def test_unstamped_samples_are_independent(self):
        node = SimpleNamespace(last_scan_stamp_ns=0, scan_generation=0)
        scan = SimpleNamespace(header=SimpleNamespace(stamp=SimpleNamespace(sec=0, nanosec=0)))
        MPCNode.lidar_callback(node, scan)
        MPCNode.lidar_callback(node, scan)
        self.assertEqual(node.scan_generation, 2)
