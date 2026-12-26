"""Independent checks of kinematics, derivatives and the two-input polytope."""

from dataclasses import replace
from math import atan, cos, pi, sin, tan

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.optimize import minimize

from tracking.models import (
    Model,
    constraints,
    jacobian,
    project,
    step,
    wheel_speeds,
    wrap,
)

CAR = Model("car", 2.7, 10, 0.5, 3, 0.6, 0, 0)
DIFF = Model("diff", 0.6, 1.8, 2.0, 1.0, 3.0, 1.9, 1.2)


@pytest.mark.parametrize("m", [CAR, DIFF])
def test_straight_and_quarter_circle(m):
    start = np.array([1, -3, pi / 2])
    assert_allclose(step(m, start, [1, 0], 2), [1, -1, pi / 2], atol=1e-14)
    radius = 6
    turn = atan(m.length / radius) if m.kind == "car" else 1 / radius
    for sign in (-1, 1):
        action = [1, sign * turn]
        end = step(m, start, action, radius * pi / 2)
        assert_allclose(end[:2], [1 - radius * sign, -3 + radius], atol=1e-13)
        assert abs(wrap(end[2] - (1 + sign) * pi / 2)) < 1e-13
        lap = step(m, start, action, radius * 2 * pi)
        assert_allclose(lap, start, atol=1e-13)
        short = step(m, start, action, 0.4)
        assert_allclose(step(m, short, action, 0.2), step(m, start, action, 0.6))


def test_stationary_and_unclipped_dynamics():
    assert_allclose(step(CAR, [1, 2, 0], [0, 0.4], 1), [1, 2, 0])
    assert_allclose(step(DIFF, [1, 2, 0], [0, 1], pi), [1, 2, -pi])
    assert_allclose(wheel_speeds(DIFF, [0, 1]), [-0.3, 0.3])
    assert_allclose(step(DIFF, [0, 0, 0], [2, 0], 1), [2, 0, 0])
    assert_allclose(wrap(np.array([-3 * pi, pi, 4 * pi])), [-pi, -pi, 0])


@pytest.mark.parametrize("m", [CAR, DIFF])
def test_against_runge_kutta(m):
    rng = np.random.default_rng(810)
    for _ in range(12):
        start = rng.uniform([-2, -2, -pi], [2, 2, pi])
        v, u = rng.uniform([0, -m.umax], [m.vmax, m.umax])
        dt = rng.uniform(0.05, 1.0)
        if m.kind == "car":
            omega = v * tan(u) / m.length
        else:
            left, right = wheel_speeds(m, [v, u])
            omega = (right - left) / m.length

        def derivative(state):
            return np.array([v * cos(state[2]), v * sin(state[2]), omega])

        h = dt / 160
        q = start.copy()
        for _ in range(160):
            k1 = derivative(q)
            k2 = derivative(q + 0.5 * h * k1)
            k3 = derivative(q + 0.5 * h * k2)
            k4 = derivative(q + h * k3)
            q += (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)
        q[2] = wrap(q[2])
        assert_allclose(step(m, start, [v, u], dt), q, rtol=0, atol=2e-10)


@pytest.mark.parametrize("m", [CAR, DIFF])
@pytest.mark.parametrize("action", [(0, 0), (0, 0.4), (1, 1e-10), (1, -0.3)])
def test_jacobian_in_local_heading_chart(m, action):
    q = np.array([1.5, 3, pi, *action])
    dt = 0.25
    a, b = jacobian(m, q[:3], q[3:], dt)

    def evaluate(z):
        return step(m, z[:3], z[3:], dt)

    eps = 1e-6
    for column, h in zip(np.column_stack((a, b)).T, eps * np.eye(5), strict=True):
        delta = evaluate(q + h) - evaluate(q - h)
        delta[2] = wrap(delta[2])
        assert_allclose(column, delta / (2 * eps), rtol=0, atol=2e-9)


def test_wheel_limits_can_bind_before_body_limits():
    m = DIFF
    drive = project(m, [0, 0], [1, 3], 0.1)
    assert_allclose(wheel_speeds(m, drive)[1], 0.12, atol=1e-12)
    fast = project(m, [1.8, 0], [1.8, 2], 4)
    assert_allclose(wheel_speeds(m, fast)[1], m.wheel_max, atol=1e-12)
    assert fast[0] < m.vmax and fast[1] < m.umax
    assert_allclose(project(CAR, [1, 0], [-1, 2], 0.1), [0.7, 0.06])


@pytest.mark.parametrize("m", [CAR, DIFF])
def test_feasible_and_nearest_against_slsqp(m):
    rng = np.random.default_rng(897)
    previous = np.zeros(2)
    size = 8 if m.kind == "car" else 16
    for _ in range(32):
        dt = rng.uniform(0.02, 1.2)
        goal = rng.uniform([-1, -3], [m.vmax + 1, 3])
        c, d = constraints(m, previous, dt)
        assert c.shape == (size, 2) and d.shape == (size,)
        q = project(m, previous, goal, dt)
        assert (c @ q <= d + 1e-11).all()
        assert 0 <= q[0] <= m.vmax and abs(q[1]) <= m.umax
        assert (abs(q - previous) <= dt * np.array([m.dv, m.du]) + 1e-11).all()
        if m.kind == "diff":
            wheels = wheel_speeds(m, q)
            delta = wheels - wheel_speeds(m, previous)
            assert max(abs(wheels)) <= m.wheel_max + 1e-11
            assert max(abs(delta)) <= dt * m.wheel_rate + 1e-11
        opt = minimize(
            lambda x: 0.5 * np.sum((x - goal) ** 2),
            previous,
            jac=lambda x: x - goal,
            constraints={
                "type": "ineq",
                "fun": lambda x: d - c @ x,
                "jac": lambda x: -c,
            },
            method="SLSQP",
            options={"ftol": 1e-11},
        )
        assert opt.success, opt.message
        assert_allclose(q, opt.x, atol=1e-8, rtol=0)
        assert_allclose(project(m, previous, q, dt), q, atol=1e-11)
        previous = q


@pytest.mark.parametrize(
    "kwargs",
    [
        {"kind": "truck"},
        {"length": 0},
        {"vmax": -1},
        {"umax": pi / 2},
        {"dv": np.inf},
        {"du": np.nan},
    ],
)
def test_bad_model(kwargs):
    with pytest.raises(ValueError):
        replace(CAR, **kwargs)


def test_reject_invalid_and_infeasible():
    with pytest.raises(ValueError):
        replace(DIFF, wheel_rate=0)
    with pytest.raises(ValueError):
        wheel_speeds(CAR, [0, 0])
    with pytest.raises(ValueError):
        step(CAR, [0, 0, 0], [1, pi / 2], 0.1)
    with pytest.raises(ValueError):
        jacobian(DIFF, [0, np.nan, 0], [1, 0], 1)
    with pytest.raises(ValueError):
        constraints(DIFF, [0, 0], 0)
    with pytest.raises(ValueError):
        project(DIFF, [0, 0], [1], 0.1)
    with pytest.raises(ValueError):
        project(CAR, [20, 0], [0, 0], 0.1)
    with pytest.raises(ValueError):
        project(DIFF, [1.8, 2], [0, 0], 0.01)
