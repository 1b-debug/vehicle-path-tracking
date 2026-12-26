import numpy as np
import pytest
from tracking.policy import (
    Policy,
    ADAPTIVE,
    equivalent,
    quadratic,
    advance,
    difference,
    weights,
    state_cost,
)
from tracking.trial import development, plant, track, FIELDS, summary


@pytest.mark.parametrize("kind", ["car", "diff"])
def test_scale_chain_and_prediction(kind):
    p = development(kind, "geometry", 301, horizon=5)
    cfg = p.cfg
    model = cfg.model
    state = p.initial
    bias = np.array([0.0, 0.09, 0.0])
    gamma = 1 / 1.15
    for a in p.feed[:12]:
        expected = plant(cfg, state, a, 1.15, bias)
        np.testing.assert_allclose(
            advance(model, state, a, cfg.dt, bias, gamma), expected, atol=1e-12
        )
        mapped, s = equivalent(model, a, gamma)
        u = equivalent(model, a + [0, 1e-6], gamma)[0][1]
        assert abs((u - mapped[1]) * 1e6 - s) < 1e-6
        state = expected
    path = p.path[:6]
    feed = p.feed[:5]
    q, r = weights(cfg)
    h, g = quadratic(cfg, p.initial, path, feed, feed, bias, gamma)

    def objective(z):
        state = p.initial
        value = 0.0
        for i, u in enumerate(z.reshape(-1, 2)):
            state = plant(cfg, state, u, 1.15, bias)
            error = difference(state, path[i + 1])
            value += (
                error @ state_cost(q, path[i + 1, 2]) @ error * (4 if i == 4 else 1)
                + r @ (u - feed[i]) ** 2
            ) / 2
        return value

    z = feed.ravel()
    finite = [
        (objective(z + e) - objective(z - e)) / 2e-6 for e in np.eye(len(z)) * 1e-6
    ]
    np.testing.assert_allclose(h @ z + g, finite, rtol=0, atol=5e-7)


@pytest.mark.parametrize("kind", ["car", "diff"])
@pytest.mark.parametrize("method", ADAPTIVE)
def test_observer_and_wheel_limits(kind, method):
    p = development(kind, "combined", 301, n=24, fixed=True)
    data, _ = track(p, method)
    stats = summary(p.cfg, data)
    assert max(stats["violation"], stats["request_violation"]) < 1e-8
    np.testing.assert_allclose(data[:, 10], p.feed[: len(data), 0], atol=1e-10)
    gain = data[:, FIELDS.index("turn_gain")]
    expected = 1.0
    for i, a in enumerate(data[:-1, 10:12]):
        omega = a[1] if kind == "diff" else a[0] * np.tan(a[1]) / 2.7
        if abs(omega) > 0.02 and method != "position_only":
            expected += 0.4 * (1 / 1.15 - expected)
        assert abs(gain[i + 1] - expected) < 1e-12


@pytest.mark.parametrize(
    "method,alpha", [("observer", 0.4), ("raw_obs", 1.0), ("adaptive", 0.4)]
)
def test_constant_drift(method, alpha):
    p = development("diff", "nominal", 302)
    ctrl = Policy(p.cfg, method)
    state = p.initial
    u = np.array([1.0, 0.0])
    drift = np.array([0.0, 0.07, 0.0])
    for i in range(6):
        result = ctrl.decide(state, u, [], p.path[i : i + 11], p.feed[i : i + 10])
        np.testing.assert_allclose(
            result.innovation, drift * (1 - (1 - alpha) ** i), atol=1e-12
        )
        state = plant(p.cfg, state, u, 1.0, drift)
