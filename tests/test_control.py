import math
import unittest

import numpy as np

from control import Path, Vehicle, clip_steering
from run_matrix import SteeringDelay
from simulate import DT, STEER_LIMIT, WHEELBASE


class ControlTest(unittest.TestCase):
    def test_projection_uses_segment_interior_and_clamps_to_endpoint(self):
        path = Path([(0, 0), (3, 0), (3, 4)])
        point, progress, tangent = path.project((4, 2))
        np.testing.assert_allclose(point, (3, 2))
        self.assertEqual(progress, 5)
        self.assertAlmostEqual(tangent, math.pi / 2)
        np.testing.assert_allclose(path.at(5), point)
        np.testing.assert_allclose(path.project((-4, 0))[0], (0, 0))

    def test_vehicle_step_advances_position_and_wraps_heading(self):
        car = Vehicle(2, 3, math.pi - 0.01)
        speed, step, angle = 4, 0.1, 0.35
        updated = car.step(angle, speed, WHEELBASE, step)
        self.assertAlmostEqual(updated.x, car.x + step * speed * math.cos(car.yaw))
        self.assertAlmostEqual(updated.y, car.y + step * speed * math.sin(car.yaw))
        self.assertAlmostEqual(updated.yaw, car.yaw + step * speed * math.tan(angle) / WHEELBASE - 2 * math.pi)

    def test_steering_clipping_and_delay(self):
        self.assertEqual(clip_steering(2, STEER_LIMIT), STEER_LIMIT)
        self.assertEqual(clip_steering(-2, STEER_LIMIT), -STEER_LIMIT)
        self.assertEqual(clip_steering(0.1, STEER_LIMIT), 0.1)
        self.assertEqual(SteeringDelay(0).step(-2), -STEER_LIMIT)
        delayed = SteeringDelay(2 * DT)
        self.assertEqual([delayed.step(value) for value in (2, -2, 0.1, 0)],
                         [0, 0, STEER_LIMIT, -STEER_LIMIT])


if __name__ == '__main__':
    unittest.main()
