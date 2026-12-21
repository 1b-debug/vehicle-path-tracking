"""六控制器闭环对照。所有角度使用弧度，速度及距离采用 SI 单位。"""

# ruff: noqa: E402
import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import csv
import json
import platform
import random
import sys
from datetime import UTC, datetime
from hashlib import sha256
from itertools import product
from math import atan, cos, sin, tan, radians
from pathlib import Path as File
from time import perf_counter

import numpy as np
import osqp
import scipy
from control import Path, Vehicle, wrap
from predictive import command, preview

DT, V, L, LIMIT = 0.05, 7.5, 2.7, radians(27)
D = DT * V
METHODS = ("pid", "pp", "stanley", "lqr", "mpc", "nmpc")
CASES = ("normal", "lag", "gust", "mismatch")
FIELDS = "step x y yaw arc lateral heading requested applied drift ms status".split()
PLAN = File("experiments/vehicle-v2.json")


def objective(u, state, reference, feed):
    """单次射击与离散伴随，用下一步相对参考点的法向投影评价误差。"""
    x, y, h = state
    cost = 0.0
    tape = []
    for a, (rx, ry, rh), f in zip(u, reference, feed, strict=True):
        cx, sy = cos(h), sin(h)
        x, y, h = x + D * cx, y + D * sy, h + D * tan(a) / L
        nx, ny = -sin(rh), cos(rh)
        e, b = (x - rx) * nx + (y - ry) * ny, wrap(h - rh)
        cost += e * e + 3 * b * b + 6 * (a - f) ** 2
        tape.append((2 * e * nx, 2 * e * ny, 6 * b, cx, sy))
    gx = gy = gh = 0.0
    grad = 12 * (u - feed)
    for i in reversed(range(len(u))):
        dx, dy, dh, cx, sy = tape[i]
        gx, gy, gh = gx + dx, gy + dy, gh + dh
        grad[i] += gh * D / (L * cos(u[i]) ** 2)
        gh += D * (-sy * gx + cx * gy)
    return cost, grad


class Controller:
    def __init__(self, method):
        self.method = method
        self.integral = 0.0
        self.last = None

    def decide(self, car, path):
        if self.method not in ("pid", "nmpc"):
            choice = command(self.method, car, path, V, L, DT, LIMIT)
            return choice.steer, choice.status
        p = np.array([car.x, car.y])
        near, s, h = path.project(p)
        feed = preview(path, s, D, L)
        if self.method == "pid":
            e = (p - near) @ [-sin(h), cos(h)]
            rate = 0 if self.last is None else (e - self.last) / DT
            self.last = e
            proposed = self.integral + DT * e
            raw = feed[0] - 0.32 * e - 0.025 * proposed - 0.15 * rate
            if abs(raw) <= LIMIT or raw * e > 0:
                self.integral = proposed
            return float(np.clip(raw, -LIMIT, LIMIT)), "ok"
        arc = s + D * np.arange(1, 17)
        xy = [np.interp(arc, path.arc, col) for col in path.xy.T]
        yaw = h + np.cumsum(np.tan(feed) * D / L)
        args = ((car.x, car.y, car.yaw), list(zip(*xy, yaw)), feed)
        u = np.clip(feed, -LIMIT, LIMIT)
        for _ in range(10):
            _, grad = objective(u, *args)
            u = np.clip(u - 0.006 * grad, -LIMIT, LIMIT)
        return float(u[0]), "fixed10"


def route():
    x = np.linspace(0, 180, 3601)
    return Path(np.column_stack((x, 3.6 * np.sin(0.2 * x))))


def trial(method, case, seed):
    path = route()
    rng = random.Random(seed)
    car = Vehicle(
        0.0, -0.75 + rng.uniform(-0.15, 0.15), atan(0.72) + rng.uniform(-0.05, 0.05)
    )
    sign = rng.choice([-1, 1])
    controller = Controller(method)
    pending = [0.0] * 4 if case == "lag" else []
    rows = []
    for i in range(401):
        p = np.array([car.x, car.y])
        near, s, h = path.project(p)
        lateral = (p - near) @ [-sin(h), cos(h)]
        begin = perf_counter()
        u, status = controller.decide(car, path)
        milliseconds = 1000 * (perf_counter() - begin)
        pending.append(u)
        applied = pending.pop(0)
        drift = sign * 0.8 * DT if case == "gust" and 60 <= i < 80 else 0.0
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
                drift,
                milliseconds,
                status,
            )
        )
        if s >= 72:
            break
        new = car.step(applied, V, L * (1.15 if case == "mismatch" else 1), DT)
        car = Vehicle(new.x, new.y + drift, new.yaw)
    return rows


def metrics(rows):
    a = np.array([r[:-1] for r in rows], float)
    s = a[:, 4]
    m = a[s > np.r_[-np.inf, np.maximum.accumulate(s[:-1])]]
    timing = a[:, 10]
    score = dict(
        complete=bool(s[-1] >= 72),
        steps=len(a),
        ms95=float(np.percentile(timing, 95)),
        miss=int(sum(timing > 50)),
        fallback=sum(r[-1].startswith("fallback") for r in rows),
    )
    if score["complete"]:
        grid = np.linspace(8, 72, 641)
        t, e, b = [np.interp(grid, m[:, 4], m[:, j]) for j in (0, 5, 6)]
        u = a[int(np.ceil(t[0])) : int(t[-1]) + 1, 8]
        score.update(
            rmse=float(np.mean(e**2) ** 0.5),
            max_error=float(abs(e).max()),
            heading_deg=float(np.degrees(np.mean(b**2) ** 0.5)),
            rate=float(abs(np.diff(u)).mean() / DT),
            sat=float(np.mean(abs(u) >= LIMIT - 1e-6)),
            duration=float((t[-1] - t[0]) * DT),
        )
    return score


def digest(p):
    return sha256(File(p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def run(out, pilot=False):
    out.mkdir(parents=True, exist_ok=False)
    plan = json.loads(PLAN.read_bytes()) if not pilot else {}
    names = ["control.py", "predictive.py", "robust.py", "requirements-control.txt"]
    if not pilot:
        names.append(PLAN)
    meta = dict(
        inputs={str(p).replace(chr(92), "/"): digest(p) for p in names},
        python=platform.python_version(),
        system=platform.system(),
        numpy=np.__version__,
        scipy=scipy.__version__,
        osqp=osqp.__version__,
        pilot=pilot,
        records={},
    )
    start = perf_counter()
    for case, seed, method in product(
        ("normal",) if pilot else CASES, [1, 2] if pilot else plan["seeds"], METHODS
    ):
        if perf_counter() - start > 600:
            raise TimeoutError("总预算已到")
        name = f"{case}-{seed}-{method}"
        pos = out / (name + ".csv")
        rec = dict(utc=datetime.now(UTC).isoformat())
        t = perf_counter()
        try:
            rows = trial(method, case, seed)
            with pos.open("x", newline="") as stream:
                w = csv.writer(stream)
                w.writerow(FIELDS)
                w.writerows(rows)
            rec.update(metrics(rows), sha256=digest(pos), exit_code=0)
        except Exception as exc:
            rec.update(complete=False, exit_code=1, event=type(exc).__name__)
        rec["seconds"] = perf_counter() - t
        meta["records"][name] = rec
        (out / "summary.json").write_text(
            json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
        print(name, rec.get("rmse"), rec.get("event", ""), flush=True)


if __name__ == "__main__":
    run(File(sys.argv[1]), "--pilot" in sys.argv)
