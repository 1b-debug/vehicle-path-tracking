import unittest

import numpy as np

from speed_plan import advance_speed, plan_speed, sine_curvature


class SpeedPlanTest(unittest.TestCase):
    def test_curvature_and_spatial_limits(self):
        arc = np.arange(15, dtype=float)
        curvature = np.r_[np.zeros(6), [0.20, 0.30, 0.20], np.zeros(6)]
        speed, cap = plan_speed(arc, curvature, 9, 2.5, 1.5, 2.0, 4)
        self.assertAlmostEqual(speed[0], 4)
        self.assertTrue(np.all(speed <= cap + 1e-12))
        self.assertTrue(np.all(speed**2 * curvature <= 2.5 + 1e-12))
        self.assertLessEqual(np.diff(speed**2).max(), 3 + 1e-12)
        self.assertGreaterEqual(np.diff(speed**2).min(), -4 - 1e-12)
        self.assertLess(speed[5], cap[5])  # Brake before entering the bend.
        self.assertGreater(speed[-1], speed[7])

    def test_infeasible_initial_speed_is_rejected(self):
        with self.assertRaisesRegex(ValueError, 'Initial speed'):
            plan_speed([0, 1, 2], [0, 0.5, 0.5], 9, 2.5, 1.5, 2.0, 7)

    def test_vehicle_speed_command_uses_asymmetric_rates(self):
        self.assertAlmostEqual(advance_speed(5, 8, 1.8, 3.0, 0.05), 5.09)
        self.assertAlmostEqual(advance_speed(5, 2, 1.8, 3.0, 0.05), 4.85)
        self.assertEqual(advance_speed(5, 5.02, 1.8, 3.0, 0.05), 5.02)

    def test_sinusoid_curvature_at_extremes(self):
        np.testing.assert_allclose(sine_curvature(np.array([0, np.pi / 0.4]), 3.6, 0.2), [0, -0.144])


if __name__ == '__main__':
    unittest.main()
