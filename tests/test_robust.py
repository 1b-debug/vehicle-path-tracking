from pathlib import Path
import numpy as np
import pytest
from robust import Controller, LIMIT, Vehicle, objective, route, metrics
from verify_robust import replay, table


def test_gradient():
    u = np.linspace(-0.2, 0.18, 16)
    args = (
        (0.1, 0.3, -0.1),
        [(0.35 * i, 0.2 * i, 0.02 * i) for i in range(1, 17)],
        np.zeros(16),
    )
    _, analytical = objective(u, *args)
    for i, step in enumerate(np.eye(16) * 1e-6):
        difference = (
            objective(u + step, *args)[0] - objective(u - step, *args)[0]
        ) / 2e-6
        assert analytical[i] == pytest.approx(difference, abs=1e-6)


def test_antiwindup_and_limits():
    pid = Controller("pid")
    for c in [pid, Controller("nmpc")]:
        assert abs(c.decide(Vehicle(0, 8, 0.3), route())[0]) <= LIMIT
    assert pid.integral == 0


def test_incomplete():
    rec = metrics([(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 51, "fallback:test")])
    assert not rec["complete"] and "rmse" not in rec
    assert rec["miss"] == rec["fallback"] == 1


def test_report():
    results = replay(Path("results/vehicle-v2"))
    assert len(results) == 72 and all(r["complete"] for r in results.values())
    assert table(results) in Path("docs/robustness.md").read_text(encoding="utf8")
