"""Continuous Stanley front-axle phase portrait and sampled unicycle tracking."""

import csv
import json
import sys
from pathlib import Path
from math import atan, atan2, cos, hypot, pi, radians, sin, sqrt
from itertools import product

import numpy as np

from tracking.models import Model, step, wrap

LIMIT = radians(24)


def front(error, heading):
    raw = heading + atan(0.25 * error)
    steer = max(-LIMIT, min(LIMIT, raw))
    return np.array([10 * sin(heading - steer), -10 * sin(steer) / 2.7]), raw


def portrait(out):
    points, high, low = [], 0, 0
    for err, psi in product(np.linspace(-10, 10, 81), np.linspace(-pi, pi, 101)):
        (de, dh), raw = front(err, psi)
        if abs(raw) < LIMIT:
            points.append(abs(de + 2.5 * err / sqrt(1 + (0.25 * err) ** 2)))
        elif raw >= LIMIT:
            high += 1
            assert dh < 0
        else:
            low += 1
            assert dh > 0
    endpoints = []
    with (out / "front.csv").open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["start_e", "start_heading", "t", "e", "heading", "raw"])
        for e, h in product([-6, 0, 6], [-1.0, 0.0, 1.0]):
            q = np.array([float(e), h])
            for i in range(1001):
                k1, u = front(*q)
                if not i % 10:
                    writer.writerow([e, h, i * 0.01, *q, u])
                if i == 1000:
                    break
                k2 = front(*(q + 0.005 * k1))[0]
                k3 = front(*(q + 0.005 * k2))[0]
                k4 = front(*(q + 0.01 * k3))[0]
                q += 0.01 / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            endpoints.append(max(abs(q)))
    assert max(points) < 1e-10 and max(endpoints) < 1e-6
    return dict(
        low=low, high=high, free=len(points), identity=max(points), end=max(endpoints)
    )


def figure_eight(t):
    x, y = sin(t / 10), sin(t / 20)
    dx, dy = 0.1 * cos(t / 10), 0.05 * cos(t / 20)
    ddx, ddy = -0.01 * x, -0.0025 * y
    return (
        np.array([x, y, atan2(dy, dx)]),
        hypot(dx, dy),
        (dx * ddy - dy * ddx) / (dx**2 + dy**2),
    )


def feedback(q, target, v, w, nonlinear=True):
    dx, dy, dtheta = target - q
    h = q[2]
    e1 = cos(h) * dx + sin(h) * dy
    e2 = -sin(h) * dx + cos(h) * dy
    d = wrap(dtheta)
    k = 1.4 * hypot(w, sqrt(10) * v)
    factor = sin(d) / d if d and nonlinear else 1.0
    return np.array([v * cos(d) + k * e1, w + 10 * v * factor * e2 + k * d])


def sampled(out):
    model = Model("diff", 0.6, 1.8, 2.0, 1.0, 3.0, 1.9, 1.2)
    end = 40 * pi
    results = {}
    for initial, nonlinear in product(["matched", "printed", "offset"], [False, True]):
        q = {
            "matched": figure_eight(0)[0],
            "printed": np.array([0.0, 0.0, pi / 6]),
            "offset": np.array([0.2, -0.3, pi / 3]),
        }[initial]
        name = initial + ("-nonlinear" if nonlinear else "-linear")
        rows = []
        for i in range(int(end / 0.05) + 1):
            t = i * 0.05
            target, v, w = figure_eight(t)
            a = feedback(q, target, v, w, nonlinear)
            assert max(abs(feedback(target, target, v, w, nonlinear) - [v, w])) < 1e-10
            rows.append([t, *q, *a, np.linalg.norm(q[:2] - target[:2])])
            q = step(model, q, a, min(0.05, end - t))
        a = np.array(rows)
        np.savetxt(
            out / (name + ".csv"),
            a,
            delimiter=",",
            header="time,x,y,yaw,v,omega,distance",
            comments="",
        )
        results[name] = dict(
            n=len(rows),
            mean=a[:, 6].mean(),
            peak=a[:, 6].max(),
            late_rms=np.mean(a[a[:, 0] >= end / 2, 6] ** 2) ** 0.5,
            max_v=max(abs(a[:, 4])),
            max_w=max(abs(a[:, 5])),
            final=np.linalg.norm(q[:2] - figure_eight(end)[0][:2]),
        )
    return results


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    report = dict(front=portrait(out), eight=sampled(out))
    text = json.dumps(report, indent=2, allow_nan=False)
    (out / "metrics.json").write_text(text)
    print(text)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
