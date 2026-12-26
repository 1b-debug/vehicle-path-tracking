"""Paired historical ablation. Run from the root with an unused output directory."""

import csv
import json
import random
import sys
from itertools import product
from math import atan, cos, sin
from pathlib import Path
from time import perf_counter

import numpy as np

from control import Vehicle, wrap
from predictive import dynamics, preview, qp
from robust import D, DT, FIELDS, L, LIMIT, V, Controller, metrics, route


def linear_ten(car, path):
    p = np.array([car.x, car.y])
    near, s, heading = path.project(p)
    error = np.array(
        [(p - near) @ [-sin(heading), cos(heading)], wrap(car.yaw - heading)]
    )
    feed = preview(path, s, D, L)
    h, g = qp(*dynamics(V, L, DT), error, feed)
    u = np.clip(feed, -LIMIT, LIMIT)
    for _ in range(10):
        u = np.clip(u - 0.006 * 2 * (h @ u + g), -LIMIT, LIMIT)
    return float(u[0]), "linear10"


def paired(method, case, seed):
    path = route()
    rng = random.Random(seed)
    car = Vehicle(
        0.0, -0.75 + rng.uniform(-0.15, 0.15), atan(0.72) + rng.uniform(-0.05, 0.05)
    )
    decide = linear_ten if method == "linear10" else Controller(method).decide
    queue = [0.0] * 4 if case in ("lag", "predicted") else []
    rows = []
    for i in range(401):
        p = np.array([car.x, car.y])
        near, s, h = path.project(p)
        lateral = (p - near) @ [-sin(h), cos(h)]
        start = perf_counter()
        estimate = car
        if case == "predicted":
            for pending in queue:
                estimate = estimate.step(pending, V, L, DT)
        u, status = decide(estimate, path)
        elapsed = (perf_counter() - start) * 1000
        queue.append(u)
        applied = queue.pop(0)
        rows.append(
            (
                i,
                car.x,
                car.y,
                car.yaw,
                s,
                lateral,
                wrap(car.yaw - h),
                u,
                applied,
                0.0,
                elapsed,
                status,
            )
        )
        if s >= 72:
            break
        car = car.step(applied, V, L * (1.15 if case == "mismatch" else 1), DT)
    return rows


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    start = perf_counter()
    result = {}
    for case, method, seed in product(
        ("normal", "mismatch", "lag", "predicted"),
        ("mpc", "linear10", "nmpc"),
        (41, 42, 43),
    ):
        if perf_counter() - start > 600:
            raise TimeoutError("diagnostic budget")
        key = f"{case}-{seed}-{method}"
        rows = paired(method, case, seed)
        with (out / (key + ".csv")).open("x", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            writer.writerows(rows)
        result[key] = metrics(rows)
        print(key, result[key].get("rmse"), flush=True)
        (out / "metrics.json").write_text(
            json.dumps(result, allow_nan=False, indent=2), encoding="utf8"
        )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
