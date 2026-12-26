from dataclasses import replace
import numpy as np
import pytest
from scipy.optimize import minimize

from tracking.models import Model, step, constraints
from tracking.policy import (
    Settings,
    Policy,
    domain,
    optimize,
    quadratic,
    METHODS,
    state_cost,
    weights,
    difference,
    advance,
)

CAR = Model("car", 2.7, 10, 0.47, 3, 0.7, 0, 0)
DIFF = Model("diff", 0.48, 1.6, 2, 1, 3, 1.7, 1.25)


def example(m, n=6, delay=0):
    cfg = Settings(m, 0.1, n)
    feed = np.tile([m.vmax * 0.65, 0.12], (n + delay, 1))
    path = [np.array([0.0, 0.0, 3.12])]
    for u in feed:
        path.append(step(m, path[-1], u, cfg.dt))
    return cfg, np.array(path), feed


@pytest.mark.parametrize("m", [CAR, DIFF])
@pytest.mark.parametrize("method", METHODS)
def test_queue_and_limits(m, method):
    cfg, path, feed = example(m, delay=2)
    previous = feed[0] * [1, 0]
    pending = [previous, previous + [0, 0.035]]
    command = Policy(cfg, method).decide(
        path[0], previous, pending, path, feed, deadline=2.0
    )
    assert command.status == "ok"
    c, d = constraints(m, pending[-1], 0.1)
    assert max(c @ command.action - d) < 1e-10
    assert command.elapsed >= command.solve >= 0


@pytest.mark.parametrize("m", [CAR, DIFF])
def test_qp_matches_independent_solver_and_gradient(m):
    cfg, path, feed = example(m, n=5)
    x = path[0] + [0.2, -0.35, 0.12]
    bias = np.array([0.01, 0.005, 0.03])
    h, g = quadratic(cfg, x, path, feed, feed, bias)
    prev = feed[0] * [1, 0]
    bounds = domain(cfg, prev, feed)
    sol, _ = optimize(h, g, bounds, 2.0)

    def limits(z):
        last = prev
        slack = []
        for u in z.reshape(-1, 2):
            c, d = constraints(m, last, cfg.dt)
            slack.extend(d - c @ u)
            last = u
        return np.array(slack)

    alt = minimize(
        lambda z: 0.5 * z @ h @ z + g @ z,
        np.tile(prev, len(feed)),
        method="SLSQP",
        jac=lambda z: h @ z + g,
        constraints={"type": "ineq", "fun": limits},
        options={"ftol": 1e-12},
    )
    assert alt.success and min(limits(sol)) >= -1e-5
    np.testing.assert_allclose(sol.ravel(), alt.x, atol=2e-5, rtol=0)
    q, r = weights(cfg)

    def cost(z):
        state = x
        value = 0.0
        for i, a in enumerate(z.reshape(-1, 2)):
            state = advance(m, state, a, cfg.dt, bias)
            error = difference(state, path[i + 1])
            w = state_cost(q, path[i + 1, 2]) * (4 if i == len(feed) - 1 else 1)
            value += 0.5 * (error @ w @ error + r @ (a - feed[i]) ** 2)
        return value

    z = feed.ravel()
    numeric = [(cost(z + e) - cost(z - e)) / 2e-6 for e in np.eye(len(z)) * 1e-6]
    np.testing.assert_allclose(h @ z + g, numeric, atol=2e-7, rtol=0)


def test_queued_inputs_are_distinct_from_applied_and_angle_is_wrapped():
    cfg, path, feed = example(DIFF, delay=2)
    controller = Policy(cfg, "raw_obs")
    a = feed[0]
    pending = [a + [0, 0.13], a + [0, 0.18]]
    controller.decide(path[0], a, pending, path, feed)
    bias = np.array([0.01, 0.02, 0.18])
    state = advance(DIFF, path[0], a, 0.1, bias)
    result = controller.decide(state, a, pending, path, feed)
    np.testing.assert_allclose(result.innovation, bias, atol=1e-12)
    with pytest.raises(ValueError):
        controller.decide(state, a, [[1.0, 4.0], a], path, feed)


def test_slew_infeasibility_and_deadline():
    cfg, path, feed = example(DIFF)
    previous = np.zeros(2)
    command = Policy(replace(cfg, fixed_speed=True), "mpc").decide(
        path[0], previous, [], path, feed, 2.0
    )
    assert "infeasible" in command.status
    np.testing.assert_equal(command.action, previous)
    command = Policy(cfg, "nmpc").decide(path[0], previous, [], path, feed, 0)
    assert command.status == "fallback:timeout" and command.solve >= 0
    np.testing.assert_equal(command.action, previous)


@pytest.mark.parametrize("method", METHODS)
def test_fixed_speed_is_preserved(method):
    cfg, path, feed = example(DIFF)
    feed[:, 0] = 1.55
    command = Policy(replace(cfg, fixed_speed=True), method).decide(
        path[0] + [0.0, 0.2, 0.4], feed[0], [], path, feed, 2.0
    )
    assert command.status == "ok"
    assert command.action[0] == 1.55
