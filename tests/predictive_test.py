from math import radians
from unittest.mock import patch

import numpy as np
import pytest
from scipy.linalg import solve_discrete_are
from scipy.optimize import minimize

from control import Path, Vehicle
from predictive import Q, R, command, dynamics, gain, qp, solve

LINE = Path([[0, 0], [100, 0]])
CAR = Vehicle(1, 0, 0)


@pytest.mark.parametrize("dt", [0.02, 0.05, 0.1])
def test_dare(dt):
    a, b = dynamics(7.5, 2.7, dt)
    p = solve_discrete_are(a, b, Q, [[R]])
    expected = np.linalg.solve([[R]] + b.T @ p @ b, b.T @ p @ a)
    np.testing.assert_allclose(gain(a, b), expected, atol=1e-9, rtol=1e-9)
    assert max(abs(np.linalg.eigvals(a - b @ gain(a, b)))) < 1


@pytest.mark.parametrize("offset", [0.01, 10, -10])
def test_condensed_cost(offset):
    a, b = dynamics(6, 2.5, 0.1)
    x = np.array([offset, 0.1])
    feed = np.array([0.1, 0.2, 0.3])

    def cost(u):
        state = x.copy()
        total = 0
        for du in u - feed:
            state = a @ state + b[:, 0] * du
            total += state @ Q @ state + R * du**2
        return total

    h, g = qp(a, b, x, feed)
    ref = minimize(
        cost, np.zeros(3), bounds=[(-0.3, 0.3)] * 3, method="SLSQP", tol=1e-10
    )
    value, status = solve(h, g, 0.3, 0.5)
    assert ref.success and status == "solved"
    assert abs(ref.x[0] - value) < 1e-5
    assert (
        abs(cost(feed) - cost(np.zeros(3)) - (feed @ h @ feed + 2 * g @ feed)) < 1e-10
    )


@pytest.mark.parametrize("method", ["pp", "stanley", "lqr", "mpc"])
def test_delay(method):
    args = (LINE, 6, 2.7, 0.05, radians(27))
    assert abs(command(method, CAR, *args).steer) < 1e-10
    future = CAR.step(0.2, 6, 2.7, 0.05)
    assert command(
        method, CAR, *args, pending=(0.2,), compensate=True
    ).steer == pytest.approx(command(method, future, *args).steer)


def test_rejection():
    args = ("mpc", Vehicle(0, 10, 0), LINE, 6, 2.7, 0.05, 0.1)
    assert command(*args, timeout=0).status == "fallback:timeout"
    with patch("predictive.solve", return_value=(None, "primal infeasible")):
        result = command(*args)
        assert (
            result.status == "fallback:primal infeasible"
            and result.saturated
            and result.steer == -0.1
        )
    with pytest.raises(ValueError):
        command(*args, pending=(0.3,))
    with pytest.raises(ValueError):
        command(*args, timeout=np.nan)
    assert command("lqr", CAR, LINE, 0, 2.7, 0.05, 0.1).status == "fallback:low-speed"
