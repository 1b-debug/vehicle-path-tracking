"""Delay-aware steering for a forward-moving rear-axle bicycle (SI units)."""

from dataclasses import dataclass
from math import cos, pi, sin
from time import perf_counter

import numpy as np
import osqp
from numpy.typing import NDArray
from scipy import sparse

from control import Path, Vehicle, pure_pursuit, stanley, wrap

Array = NDArray[np.float64]
Q = np.diag([1.0, 3.0])
R = 6.0


@dataclass(frozen=True)
class Decision:
    steer: float
    status: str
    saturated: bool


def dynamics(speed: float, wheelbase: float, dt: float) -> tuple[Array, Array]:
    distance = speed * dt
    return np.array([[1.0, distance], [0.0, 1.0]]), np.array(
        [[0.0], [distance / wheelbase]]
    )


def gain(a: Array, b: Array) -> Array:
    """Solve the discrete Riccati recursion to a relative Frobenius tolerance."""
    p = Q.copy()
    for _ in range(5000):
        k = (b.T @ p @ a) / (R + (b.T @ p @ b).item())
        next_p = Q + a.T @ p @ (a - b @ k)
        if np.linalg.norm(next_p - p) <= 1e-11 * np.linalg.norm(p):
            return k
        p = next_p
    raise ArithmeticError("Riccati iteration limit")


def qp(a: Array, b: Array, error: Array, feed: Array) -> tuple[Array, Array]:
    """Eliminate predicted states. Return Hessian and linear term for absolute steering."""
    n = len(feed)
    sensitivity = np.zeros((2, n))
    offset = error.copy()
    hessian = R * np.eye(n)
    linear = -R * feed.copy()
    for i, reference in enumerate(feed):
        sensitivity = a @ sensitivity
        sensitivity[:, i] += b[:, 0]
        offset = a @ offset - b[:, 0] * reference
        hessian += sensitivity.T @ Q @ sensitivity
        linear += sensitivity.T @ Q @ offset
    return hessian, linear


def solve(
    hessian: Array, linear: Array, limit: float, timeout: float
) -> tuple[float | None, str]:
    solver = osqp.OSQP()
    box = np.full(len(linear), limit)
    solver.setup(
        P=sparse.csc_matrix(hessian),
        q=linear,
        A=sparse.eye(len(linear), format="csc"),
        l=-box,
        u=box,
        verbose=False,
        eps_abs=1e-7,
        eps_rel=1e-7,
        time_limit=timeout,
    )
    result = solver.solve(raise_error=False)
    status = result.info.status
    if status != "solved" or result.x is None or not np.isfinite(result.x).all():
        return None, status
    return float(result.x[0]), status


def preview(path: Path, along: float, ds: float, wheelbase: float) -> Array:
    # Unwrap segment headings before interpolation, including across the pi cut.
    mid = path.arc[:-1] + 0.5 * path.lengths
    headings = np.unwrap(np.arctan2(path.segments[:, 1], path.segments[:, 0]))
    angles = np.interp(along + np.arange(17) * ds, mid, headings)
    return np.arctan(wheelbase * np.diff(angles) / ds)


def command(
    method: str,
    vehicle: Vehicle,
    path: Path,
    speed: float,
    wheelbase: float,
    dt: float,
    limit: float,
    pending: tuple[float, ...] = (),
    compensate: bool = False,
    timeout: float = 0.05,
) -> Decision:
    """pending contains already clipped actuator commands, oldest first."""
    started = perf_counter()
    if method not in ("pp", "stanley", "lqr", "mpc"):
        raise ValueError("unknown controller")
    values = [
        vehicle.x,
        vehicle.y,
        vehicle.yaw,
        speed,
        wheelbase,
        dt,
        limit,
        timeout,
        *pending,
    ]
    if (
        not np.isfinite(values).all()
        or min(wheelbase, dt, limit) <= 0
        or limit >= pi / 2
        or speed < 0
        or timeout < 0
    ):
        raise ValueError("invalid dynamics, state or deadline")
    if (
        not len(path.lengths)
        or not np.isfinite(path.lengths).all()
        or (path.lengths <= 0).any()
    ):
        raise ValueError("path requires distinct finite successive points")
    if any(abs(u) > limit for u in pending):
        raise ValueError("infeasible pending command")
    if compensate:
        for steer in pending:
            vehicle = vehicle.step(steer, speed, wheelbase, dt)
    status = "ok"
    if method in ("pp", "stanley") or speed * dt < 0.02:
        fn = stanley if method == "stanley" else pure_pursuit
        raw = fn(vehicle, path, speed, wheelbase)
        if method in ("lqr", "mpc"):
            status = "fallback:low-speed"
    else:
        point = np.array([vehicle.x, vehicle.y])
        near, along, heading = path.project(point)
        error = np.array(
            [
                (point - near) @ [-sin(heading), cos(heading)],
                wrap(vehicle.yaw - heading),
            ]
        )
        a, b = dynamics(speed, wheelbase, dt)
        feed = preview(path, along, speed * dt, wheelbase)
        try:
            if method == "lqr":
                raw = feed[0] - (gain(a, b) @ error).item()
            else:
                h, g = qp(a, b, error, feed)
                remaining = timeout - (perf_counter() - started)
                raw, status = (
                    solve(h, g, limit, remaining)
                    if remaining > 0
                    else (None, "timeout")
                )
                if perf_counter() - started > timeout:
                    raw, status = None, "timeout"
                if raw is None:
                    raise ArithmeticError(status)
        except (ArithmeticError, osqp.OSQPException) as exc:
            raw = pure_pursuit(vehicle, path, speed, wheelbase)
            status = "fallback:" + str(exc)
    if not np.isfinite(raw):
        raise ArithmeticError("non-finite steering")
    return Decision(
        float(np.clip(raw, -limit, limit)), status, bool(abs(raw) >= limit - 1e-6)
    )
