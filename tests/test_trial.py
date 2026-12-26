from dataclasses import replace

import numpy as np
import pytest

from tracking.models import constraints, step, wrap
from tracking.trial import development, track, FIELDS, summary


@pytest.mark.parametrize("kind", ["car", "diff"])
@pytest.mark.parametrize("method", ["mpc", "observer", "nmpc", "lqr", "pursuit"])
def test_replay_and_delay(kind, method):
    p = development(kind, "combined", 303, n=16)
    cfg = p.cfg
    m = cfg.model
    data, status = track(p, method)
    seen = dict(zip(FIELDS, data.T, strict=True))
    previous = np.array([p.feed[0, 0], 0.0])
    expected = np.vstack([np.tile(previous, (p.delay, 1)), data[:, [14, 15]]])
    np.testing.assert_allclose(data[:, [10, 11]], expected[: len(data)], atol=1e-10)
    state = p.initial
    for i, (v, u) in enumerate(zip(seen["v"], seen["u"], strict=True)):
        c, d = constraints(m, previous, cfg.dt)
        assert max(c @ [v, u] - d) < 1e-8
        if kind == "diff":
            v = (seen["left"][i] + seen["right"][i]) / 2
            turn = (seen["right"][i] - seen["left"][i]) / (1.15 * m.length)
            action = [v, turn]
        else:
            action = [v, np.arctan(np.tan(u) / 1.15)]
        state = step(m, state, action, cfg.dt) + cfg.dt * p.disturbances[i]
        state[2] = wrap(state[2])
        np.testing.assert_allclose(state, data[i, 1:4], atol=1e-10)
        previous = np.array([v, u])
    score = summary(cfg, data)
    assert score["fallback"] == sum(s != "ok" for s in status)
    assert score["violation"] < 1e-8
    np.testing.assert_allclose(
        seen["cross"] ** 2 + seen["along"] ** 2,
        (seen["x"] - seen["rx"]) ** 2 + (seen["y"] - seen["ry"]) ** 2,
        rtol=1e-10,
    )


def test_no_clairvoyance():
    p = development("car", "combined", 302, n=12)
    d = p.disturbances.copy()
    d[5:] = [0.1, 0.2, 0.3]
    a, _ = track(p, "observer")
    b, _ = track(replace(p, disturbances=d), "observer")
    np.testing.assert_equal(a[:6, 14:16], b[:6, 14:16])
    # Identical active constraints can mask a change in innovation.
    est = FIELDS.index("est_x")
    np.testing.assert_equal(a[:6, est : est + 3], b[:6, est : est + 3])
    np.testing.assert_allclose(
        b[6, est : est + 3] - a[6, est : est + 3],
        p.cfg.smoothing * (d[5] - p.disturbances[5]),
        atol=1e-10,
    )
    assert not np.allclose(a[6:, 14:16], b[6:, 14:16])


def test_full_state_linear_disturbance_reconstruction():
    # Pannocchia (2015), section III.B: x_hat=y, C=I, constant state disturbance.
    a = np.array([[1.0, 0.1], [0.0, 1.0]])
    b = np.array([0.005, 0.1])
    x = np.array([-0.2, 0.5])
    past, requested = 0.7, -0.2
    for delta in (np.zeros(2), np.array([0.01, -0.03])):
        y = a @ x + b * past + delta
        estimated = y - (a @ x + b * past)
        np.testing.assert_allclose(estimated, delta, atol=1e-15)
        wrong = y - (a @ x + b * requested)
        np.testing.assert_allclose(wrong - delta, b * (past - requested), atol=1e-15)
        predicted = actual = y
        for u in np.linspace(-1, 1, 20):
            predicted = a @ predicted + b * u + estimated
            actual = a @ actual + b * u + delta
            np.testing.assert_allclose(actual, predicted, atol=1e-14)
        removed = a @ actual + b * requested
        np.testing.assert_allclose(
            a @ predicted + b * requested + estimated - removed, delta, atol=1e-14
        )
