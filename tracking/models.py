"""Planar kinematics and one-step input polytopes. See docs/models.md for units."""

from dataclasses import dataclass
from functools import lru_cache
from math import cos, isfinite, pi, sin, tan
from typing import Literal

import numpy as np


@dataclass(frozen=True)
class Model:
    kind: Literal["car", "diff"]
    length: float
    vmax: float
    umax: float
    dv: float
    du: float
    wheel_max: float
    wheel_rate: float

    def __post_init__(self):
        if self.kind not in ("car", "diff"):
            raise ValueError("expected car or diff")
        for name in ("length", "vmax", "umax", "dv", "du", "wheel_max", "wheel_rate"):
            value = getattr(self, name)
            if not isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            if value == 0 and (self.kind == "diff" or not name.startswith("wheel_")):
                raise ValueError(f"{name} must be positive")
        if self.kind == "car" and self.umax >= pi / 2:
            raise ValueError("steering limit must be below pi/2")


def wrap(angle):
    """Map a scalar or an array of angles to [-pi, pi)."""
    return (angle + pi) % (2 * pi) - pi


def _vector(value, n):
    a = np.asarray(value, dtype=float)
    if a.shape != (n,) or not np.isfinite(a).all():
        raise ValueError(f"expected a finite vector of length {n}")
    return a


def _period(dt):
    if not isfinite(dt) or dt <= 0:
        raise ValueError("sample period must be finite and positive")


def _arc(model, state, action, dt):
    _period(dt)
    x, y, yaw = _vector(state, 3)
    v, u = _vector(action, 2)
    if model.kind == "car":
        if abs(u) >= pi / 2:
            raise ValueError("front steering angle outside (-pi/2, pi/2)")
        omega = v * tan(u) / model.length
    else:
        omega = u
    z = 0.5 * dt * omega
    if abs(z) < 1e-3:
        sinc = 1 + z * z * (-1 / 6 + z * z / 120)
        dsinc = z * (-1 / 3 + z * z / 30)
    else:
        sinc = sin(z) / z
        dsinc = (cos(z) - sinc) / z
    return x, y, yaw, v, u, z, sinc, dsinc, cos(yaw + z), sin(yaw + z)


def step(model: Model, state, action, dt: float) -> np.ndarray:
    """Exact zero-order hold. Physical bounds are enforced separately by project."""
    x, y, yaw, v, _, z, sinc, _, c, s = _arc(model, state, action, dt)
    distance = dt * v * sinc
    return np.array([x + distance * c, y + distance * s, wrap(yaw + 2 * z)])


def jacobian(model: Model, state, action, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """State and input derivatives in a local chart of the heading circle."""
    _, _, _, v, u, _, sinc, dsinc, c, s = _arc(model, state, action, dt)
    distance = dt * v * sinc
    a = np.array([[1, 0, -distance * s], [0, 1, distance * c], [0, 0, 1]])
    if model.kind == "car":
        scale = dt / (2 * model.length)
        zv, zu = scale * tan(u), scale * v / cos(u) ** 2
    else:
        zv, zu = 0.0, dt / 2
    dx = dt * v * (dsinc * c - sinc * s)
    dy = dt * v * (dsinc * s + sinc * c)
    b = np.array(
        [
            [dt * sinc * c + dx * zv, dx * zu],
            [dt * sinc * s + dy * zv, dy * zu],
            [2 * zv, 2 * zu],
        ]
    )
    return a, b


def wheel_speeds(model: Model, action) -> np.ndarray:
    """Signed left and right wheel rim speeds in metres per second."""
    if model.kind != "diff":
        raise ValueError("wheel speeds require a differential drive")
    v, omega = _vector(action, 2)
    d = omega * model.length / 2
    return np.array([v - d, v + d])


@lru_cache(maxsize=64)
def _bounds(model):
    normals = [[1, 0], [0, 1], [-1, 0], [0, -1]]
    high = [model.vmax, model.umax, 0, model.umax]
    rates = [model.dv, model.du] * 2
    if model.kind == "diff":
        h = model.length / 2
        normals.extend([[1, -h], [1, h], [-1, h], [-1, -h]])
        high.extend([model.wheel_max] * 4)
        rates.extend([model.wheel_rate] * 4)
    return np.array(normals, float), np.array(high, float), np.array(rates, float)


def _limits(model, previous, dt):
    _period(dt)
    normals, high, rates = _bounds(model)
    return normals, high, normals @ _vector(previous, 2) + dt * rates


def constraints(model: Model, previous, dt: float) -> tuple[np.ndarray, np.ndarray]:
    """C @ [v, u] <= d. Static rows first, then slew rows with matching normals."""
    normals, high, changes = _limits(model, previous, dt)
    return np.vstack((normals, normals)), np.concatenate((high, changes))


@lru_cache(maxsize=64)
def _intersections(model):
    # Coefficients for intersections of all nonparallel pairs of boundary lines.
    a = _bounds(model)[0]
    i, j = np.triu_indices(len(a), 1)
    det = a[i, 0] * a[j, 1] - a[j, 0] * a[i, 1]
    keep = det != 0
    i, j, det = i[keep], j[keep], det[keep, None]
    return i, j, a[j, ::-1] * [1, -1] / det, a[i, ::-1] * [-1, 1] / det


def project(model: Model, previous, action, dt: float) -> np.ndarray:
    """Euclidean projection in raw input coordinates, with no implicit rescaling."""
    target = _vector(action, 2)
    a, high, changes = _limits(model, previous, dt)
    b = np.minimum(high, changes)
    lo, hi = -b[2:4], b[:2]
    if (lo > hi + 1e-12).any():
        raise ValueError("empty input polytope")
    box = np.clip(target, lo, hi)
    if model.kind == "car" or (a[4:] @ box <= b[4:]).all():
        return box

    # An exterior point projects onto the interior of an edge or onto a vertex.
    feet = target - ((a @ target - b) / (a * a).sum(axis=1))[:, None] * a
    i, j, left, right = _intersections(model)
    vertices = left * b[i, None] + right * b[j, None]
    points = np.vstack((feet, vertices))
    points = points[(points @ a.T <= b + 1e-12).all(axis=1)]
    if not len(points):
        raise ValueError("empty input polytope")
    closest = np.argmin(((points - target) ** 2).sum(axis=1))
    return np.clip(points[closest], lo, hi)
