import math
from types import SimpleNamespace
import unittest

from tspc_controller.tspc_node import AVOID, MPCNode


class SpeedSafetyCapTest(unittest.TestCase):
    def setUp(self):
        self.node = SimpleNamespace(
            mode=AVOID, prev_speed_cmd=6.0, current_speed=5.5, cmd_accel=12.0, cmd_decel=12.0,
        )

    def test_tight_passage_speed_takes_priority_over_deceleration_smoothing(self):
        self.assertEqual(MPCNode.rate_limited_speed(self.node, 2.0, 2.0, 0.01), 2.0)

    def test_recovery_speed_takes_priority_over_deceleration_smoothing(self):
        self.assertEqual(MPCNode.rate_limited_speed(self.node, 0.65, 0.65, 0.01), 0.65)

    def test_ordinary_speed_changes_still_use_the_ramp(self):
        self.assertAlmostEqual(MPCNode.rate_limited_speed(self.node, 4.0, math.inf, 0.01), 5.88)
        self.assertAlmostEqual(MPCNode.rate_limited_speed(self.node, 8.0, math.inf, 0.01), 6.12)
