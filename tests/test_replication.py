import numpy as np

from classical_cases import feedback, figure_eight, front
from tube_case import (
    N,
    A,
    B,
    RHO,
    START,
    DT,
    ETA,
    K,
    target,
    predict,
    segment,
    advance,
    applied,
    solve,
    BOX,
    LAMBDA,
    END,
)


def test_sun_offset_velocity():
    for t in [0.0, 4.0, 24.0]:
        p, v = target(t)
        np.testing.assert_allclose(
            (target(t + 1e-5)[0] - target(t - 1e-5)[0]) / 2e-5, v, atol=1e-10
        )
    assert abs(np.linalg.norm(START[:2] - target(0.0)[0]) - 0.17526542071) < 1e-10


def test_nominal_shooting_and_terminal_frame():
    sol = solve(START, 0.0, np.zeros(2 * N))
    assert sol.success and max(BOX @ sol.x) < LAMBDA + 1e-7
    cost, local = predict(START, 0.0, sol.x)
    assert abs(local).sum() < END + 1e-7
    q = START.copy()
    total = 0.0
    for i, a in enumerate(sol.x.reshape(N, 2) * [A, B]):
        mid = segment(q, a, DT / 2)
        yaw = mid[2]
        ref, feed = target((i + 0.5) * DT)
        s, c = np.sin(yaw), np.cos(yaw)
        vel = np.array([[c, -s], [s, c]]) @ (a * [1.0, RHO])
        total += DT * (
            0.2 * np.sum((ref - mid[:2]) ** 2) + 0.4 * np.sum((feed - vel) ** 2)
        )
        q = segment(q, a, DT)
    terminal = target(N * DT)[0] - q[:2]
    np.testing.assert_allclose(
        cost, total + 0.5 * terminal @ terminal, atol=1e-12, rtol=0
    )
    s, c = np.sin(q[2]), np.cos(q[2])
    np.testing.assert_allclose(
        local, np.array([[c, s], [-s, c]]) @ terminal, atol=1e-12, rtol=0
    )


def test_tube_against_exact_error_dynamics():
    n = START.copy()
    r = START.copy()
    action = np.array([0.04, 0.25])
    np.testing.assert_allclose(applied(n, r, action), action)
    for i in range(250):
        n, r = advance(n, r, action, i * 0.01, 0.01)
        t = (i + 1) * 0.01
        exact = ETA * (np.exp(1j * t) - np.exp(-K * t)) / (K + 1j)
        np.testing.assert_allclose(
            r[:2] - n[:2], [exact.real, exact.imag], atol=1e-10, rtol=0
        )


def test_stanley_and_feedforward():
    for t in np.linspace(0, 125, 151):
        q, v, w = figure_eight(t)
        np.testing.assert_allclose(feedback(q, q, v, w), [v, w])
    for e in [-1.0, 0.0, 1.0]:
        assert abs(front(e, 0)[0][0] + 2.5 * e / np.hypot(1, e / 4)) < 1e-12
