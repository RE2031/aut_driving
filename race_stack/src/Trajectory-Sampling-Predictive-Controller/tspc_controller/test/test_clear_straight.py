from types import SimpleNamespace
from unittest.mock import patch
import unittest

import numpy as np
from tspc_controller.tspc_node import AVOID, FOLLOW, MPCNode

class ClearStraightTest(unittest.TestCase):
    def test_speed_bonus_requires_visibility_and_honors_the_upcoming_curve(self):
        car = SimpleNamespace(
            mode=FOLLOW, recovering=False, plan_infeasible=False, plan_flipped=False,
            settings=SimpleNamespace(max_speed=8.0), ay_max=5.5, dec_max=7.0,
            last_scan_received_at=1.0, clear_straight_speed_bonus=0.6,
            path_heading_curvature=lambda path: (None, path["curve"]),
        )
        win = {"v_race": 8.0, "psi_err": 0.0, "d_ego": 0.0,
               "s": np.array([0.0, 2.0]), "kappa": np.zeros(2)}
        path = {"curve": np.zeros(2), "v_prof": np.array([8.0, 8.0]), "cum": np.array([0.0, 2.0])}
        empty = {"s": np.array([])}
        wall_side = np.array([[3.0, 1.0]])
        with patch("tspc_controller.tspc_node.time.monotonic", return_value=1.02):
            target = MPCNode.clear_straight_target
            self.assertAlmostEqual(target(car, win, path, empty, wall_side, 8.0), 8.6)
            self.assertEqual(target(car, win, path, empty, np.array([[3.0, 0.2]]), 8.0), 8.0)
            self.assertEqual(target(car, win, path, {"s": np.array([4.0])}, wall_side, 8.0), 8.0)
            path["curve"][1] = 0.7
            self.assertEqual(target(car, win, path, empty, wall_side, 8.0), 8.0)
            car.mode = AVOID
            self.assertEqual(target(car, win, path, empty, wall_side, 2.2), 2.2)
