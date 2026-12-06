import unittest

import numpy as np

from tspc_controller.tspc_node import solve_lateral_grid


def dense_reference(offsets, node_cost, cost, ds, max_step, weight):
    delta = offsets[None, :] - offsets[:, None]
    transitions = np.where(np.abs(delta) <= max_step, weight * (delta / ds) ** 2, np.inf)
    back = []
    for row in node_cost[2:]:
        total = cost[:, None] + transitions
        back.append(total.argmin(axis=0))
        cost = total[back[-1], np.arange(len(offsets))] + row
    last = int(cost.argmin())
    if not np.isfinite(cost[last]):
        return None
    route = [last]
    for previous in reversed(back):
        route.append(previous[route[-1]])
    return offsets[[0, *reversed(route)]]


class LateralGridTest(unittest.TestCase):
    def test_matches_dense_grid_with_blocked_cells_and_equal_costs(self):
        rng = np.random.default_rng(42)
        offsets = np.arange(-1.6, 1.6 + 1e-9, 0.04)
        for maximum in (0.0, 0.09, 0.12 + 1e-9, 0.19, 5.0):
            for weight in (0.0, 2.0):
                for _ in range(4):
                    station_cost = rng.integers(0, 4, size=(41, offsets.size)).astype(float)
                    station_cost[rng.random(station_cost.shape) < 0.4] = np.inf
                    first = station_cost[1]
                    expected = dense_reference(offsets, station_cost, first, 0.2, maximum, weight)
                    actual = solve_lateral_grid(offsets, station_cost, first, 0.2, maximum, weight)
                    if expected is None:
                        self.assertIsNone(actual)
                    else:
                        np.testing.assert_array_equal(actual, expected)

    def test_returns_none_when_a_station_blocks_the_track(self):
        offsets = np.array([-0.04, 0.0, 0.04])
        station_cost = np.zeros((5, offsets.size))
        station_cost[2] = np.inf
        self.assertIsNone(solve_lateral_grid(offsets, station_cost, station_cost[1], 0.2, 0.12, 2.0))
