"""Sun et al. (2018), section 5. Numerical reconstruction of Algorithm 1."""

import csv
import json
import sys
import time
from math import cos, sin, pi
from pathlib import Path

import numpy as np
from scipy.optimize import minimize

RHO, A, B_PRINT = 0.0267, 0.13, 4.8598
B = A / RHO
DT, N, LAMBDA, END = 0.2, 10, 0.6636, 0.0542
ETA, K = 0.004, 2.3
SIGNS = np.array([[1.0, 1.0], [1.0, -1.0], [-1.0, 1.0], [-1.0, -1.0]])
BOX = np.kron(np.eye(N), SIGNS)
START = np.array([0.2, -0.2, -pi / 2])


def target(t):
    angle = pi / 3 + 0.04 * t
    c, s = np.cos(angle), np.sin(angle)
    center = 0.015 / 0.04 * np.stack([s - sin(pi / 3), cos(pi / 3) - c], axis=-1)
    pos = center - 0.1 * np.stack([c - s, s + c], axis=-1)
    vel = np.stack([0.019 * c + 0.004 * s, 0.019 * s - 0.004 * c], axis=-1)
    return pos, vel


def segment(x, action, h):
    """Exact displacement of head under constant (v, omega), from axle arc."""
    v, w = action
    z = 0.5 * h * w
    d = (h * v * (sin(z) / z if z else 1.0) + 2j * RHO * sin(z)) * np.exp(
        1j * (x[2] + z)
    )
    return x + [d.real, d.imag, 2 * z]


def predict(x, t, z):
    v, w = (z.reshape(N, 2) * [A, B]).T
    phi = x[2] + DT * (np.cumsum(w) - w)

    def delta(h):
        half = w * h / 2
        return (h * v * np.sinc(half / pi) + 2j * RHO * np.sin(half)) * np.exp(
            1j * (phi + half)
        )

    full = delta(DT)
    ends = complex(*x[:2]) + np.cumsum(full)
    mid = ends - full + delta(DT / 2)
    vel = (v + 1j * RHO * w) * np.exp(1j * (phi + DT * w / 2))
    ref, feed = target(t + DT * (np.arange(N) + 0.5))
    err = mid - (ref[:, 0] + 1j * ref[:, 1])
    diff = vel - (feed[:, 0] + 1j * feed[:, 1])
    terminal = target(t + N * DT)[0] - [ends[-1].real, ends[-1].imag]
    heading = phi[-1] + DT * w[-1]
    local = (
        np.array([[cos(heading), sin(heading)], [-sin(heading), cos(heading)]])
        @ terminal
    )
    cost = (
        DT * (0.2 * np.sum(abs(err) ** 2) + 0.4 * np.sum(abs(diff) ** 2))
        + 0.5 * terminal @ terminal
    )
    return cost, local


def solve(x, t, guess):
    def terminal(z):
        return END - SIGNS @ predict(x, t, z)[1]

    constraints = [
        dict(type="ineq", fun=lambda z: LAMBDA - BOX @ z, jac=lambda z: -BOX),
        dict(type="ineq", fun=terminal),
    ]
    return minimize(
        lambda z: 1e3 * predict(x, t, z)[0],
        guess,
        method="SLSQP",
        constraints=constraints,
        options={"ftol": 1e-9, "maxiter": 160},
    )


def applied(nom, real, a):
    v, w = a
    m = complex(v, RHO * w) * np.exp(1j * nom[2])
    m -= K * complex(*(real[:2] - nom[:2]))
    body = m * np.exp(-1j * real[2])
    return np.array([body.real, body.imag / RHO])


def advance(nom, real, a, t, h):
    """Integrate both head states using feedback at all four RK stages."""

    def derivative(offset, r):
        n = segment(nom, a, offset)
        v, w = applied(n, r, a)
        vel = complex(v, RHO * w) * np.exp(1j * r[2]) + ETA * np.exp(1j * (t + offset))
        return np.array([vel.real, vel.imag, w])

    k1 = derivative(0, real)
    k2 = derivative(h / 2, real + h * k1 / 2)
    k3 = derivative(h / 2, real + h * k2 / 2)
    k4 = derivative(h, real + h * k3)
    return segment(nom, a, h), real + (h / 6) * (k1 + 2 * k2 + 2 * k3 + k4)


def run(out):
    out.mkdir(parents=True, exist_ok=False)
    start = time.perf_counter()
    n = START.copy()
    r = n.copy()
    guess = np.zeros(2 * N)
    trace = []
    with (out / "feedback.csv").open("x", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            "time x y theta xn yn nominal_heading v omega input_ratio printed_ratio deviation error".split()
        )
        for i in range(200):
            if time.perf_counter() - start > 590:
                raise TimeoutError("budget")
            t = i * DT
            solution = solve(n, t, guess)
            z = solution.x
            cost, e = predict(n, t, z)
            record = dict(
                i=i,
                nominal=n.tolist(),
                controls=z.tolist(),
                iterations=solution.nit,
                ok=bool(solution.success),
                message=solution.message,
                cost=cost,
                terminal=float(abs(e).sum()),
                ratio=float(max(BOX @ z)),
            )
            trace.append(record)
            (out / "trace.json").write_text(json.dumps(trace, allow_nan=False))
            if (
                not solution.success
                or record["terminal"] > END + 1e-7
                or record["ratio"] > LAMBDA + 1e-7
            ):
                raise RuntimeError(record)
            a = z[:2] * [A, B]
            guess = np.r_[z[2:], z[-2:]]
            if i % 20 == 0:
                print(i, cost, solution.nit, flush=True)
            for j in range(20):
                now = t + j * 0.01
                v, w = applied(n, r, a)
                writer.writerow(
                    [
                        now,
                        *r,
                        *n,
                        v,
                        w,
                        abs(v) / A + abs(w) / B,
                        abs(v) / A + abs(w) / B_PRINT,
                        max(abs(r[:2] - n[:2])),
                        np.linalg.norm(r[:2] - target(now)[0]),
                    ]
                )
                n, r = advance(n, r, a, now, 0.01)
    data = np.loadtxt(out / "feedback.csv", delimiter=",", skiprows=1)
    result = dict(
        solves=len(trace),
        steps=len(data),
        input=max(data[:, 9]),
        printed=max(data[:, 10]),
        tube=max(data[:, 11]),
        last5=max(data[-500:, 12]),
        nominal=max(row["ratio"] for row in trace),
        terminal=max(row["terminal"] for row in trace),
    )
    print(result)
    assert (
        result["input"] <= 1 + 1e-7
        and result["tube"] <= ETA / K + 1e-7
        and result["last5"] < 0.005
    )


if __name__ == "__main__":
    run(Path(sys.argv[1]))
