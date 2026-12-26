"""Causal tracking at a fixed sample period. No plant parameters enter the observer."""

from dataclasses import dataclass
from functools import lru_cache
from math import atan2, sin, cos, isfinite, tan, atan
from time import perf_counter

import numpy as np
import osqp
from scipy import sparse

from .models import Model, constraints, jacobian, project, step, wrap

METHODS = ("pursuit", "lqr", "mpc", "nmpc", "observer", "blind", "blind_obs", "raw_obs")
ADAPTIVE = ("adaptive", "gain_only", "position_only", "blind_adaptive")


@dataclass(frozen=True)
class Settings:
    model: Model
    dt: float
    horizon: int = 10
    weight: float = 1.0
    smoothing: float = 0.4
    fixed_speed: bool = False

    def __post_init__(self):
        if type(self.horizon) is not int or not 2 <= self.horizon <= 60:
            raise ValueError("horizon outside 2..60")
        if (
            not all(
                isfinite(x) and x > 0 for x in (self.dt, self.weight, self.smoothing)
            )
            or self.smoothing > 1
        ):
            raise ValueError("invalid tuning")


@dataclass(frozen=True)
class Command:
    action: np.ndarray
    status: str
    elapsed: float
    solve: float
    projected: bool
    innovation: np.ndarray
    iterations: int


def difference(x, y):
    d = np.subtract(x, y, dtype=float)
    d[..., 2] = wrap(d[..., 2])
    return d


def equivalent(m, a, gain):
    """Prediction-only change of turn response. Input limits stay in command units."""
    if gain == 1.0:
        return a, 1.0
    if m.kind == "diff":
        return (a[0], gain * a[1]), gain
    t = tan(a[1])
    return (a[0], atan(gain * t)), gain * (1 + t * t) / (1 + (gain * t) ** 2)


def advance(m, x, a, dt, bias, gain=1.0):
    q = step(m, x, equivalent(m, a, gain)[0], dt) + dt * bias
    q[2] = wrap(q[2])
    return q


@lru_cache(maxsize=64)
def weights(cfg):
    m = cfg.model
    scale = 1.0 if m.kind == "car" else 0.25
    q = np.array([0.6 / scale**2, cfg.weight / scale**2, cfg.weight * 2.5])
    r = np.array([0.18 / (0.25 * m.vmax) ** 2, 0.18 / m.umax**2])
    return q, r


def state_cost(q, theta):
    c, s = cos(theta), sin(theta)
    return np.array(
        [
            [q[0] * c * c + q[1] * s * s, (q[0] - q[1]) * s * c, 0],
            [(q[0] - q[1]) * s * c, q[0] * s * s + q[1] * c * c, 0],
            [0, 0, q[2]],
        ]
    )


def lqr(cfg, x, path, feed):
    q, r = weights(cfg)
    p = 4 * state_cost(q, path[-1, 2])
    for i in range(len(feed) - 1, -1, -1):
        a, b = jacobian(cfg.model, path[i], feed[i], cfg.dt)
        gain = np.linalg.solve(np.diag(r) + b.T @ p @ b, b.T @ p @ a)
        p = state_cost(q, path[i, 2]) + a.T @ p @ (a - b @ gain)
    return feed[0] - gain @ difference(x, path[0])


def pursuit(cfg, x, path, feed):
    m = cfg.model
    v = feed[0, 0]
    dx, dy = path[-1, :2] - x[:2]
    curvature = 2 * (dy * cos(x[2]) - dx * sin(x[2])) / max(dx * dx + dy * dy, 1e-10)
    return np.array(
        [v, atan2(m.length * curvature, 1) if m.kind == "car" else v * curvature]
    )


@lru_cache(maxsize=64)
def structure(cfg):
    m, n = cfg.model, cfg.horizon
    c, d = constraints(m, np.zeros(2), cfg.dt)
    k = len(c) // 2
    eye = np.eye(n)
    diff = eye - np.eye(n, k=-1)
    mat = np.vstack((np.kron(eye, c[:k]), np.kron(diff, c[:k])))
    upper = np.r_[np.tile(d[:k], n), np.tile(d[k:], n)]
    lower = np.full(len(upper), -np.inf)
    if cfg.fixed_speed:
        mat = np.vstack((mat, np.eye(2 * n)[::2]))
        upper = np.r_[upper, np.zeros(n)]
        lower = np.r_[lower, np.zeros(n)]
    return sparse.csc_matrix(mat), lower, upper, c[:k]


def domain(cfg, previous, feed):
    mat, lo, hi, normals = structure(cfg)
    hi = hi.copy()
    k = len(normals)
    hi[k * cfg.horizon : k * (cfg.horizon + 1)] += normals @ previous
    if cfg.fixed_speed:
        lo = lo.copy()
        lo[-cfg.horizon :] = hi[-cfg.horizon :] = feed[:, 0]
    return mat, lo, hi


def quadratic(cfg, x, path, feed, base, bias, gain=1.0):
    """Condense first-order trajectory sensitivities into absolute input variables."""
    q, r = weights(cfg)
    n = len(feed)
    h = np.diag(np.tile(r, n))
    g = -(feed * r).ravel()
    sensitivity = np.zeros((3, 2 * n))
    z = base.ravel()
    for i, u in enumerate(base):
        mapped, scale = equivalent(cfg.model, u, gain)
        a, b = jacobian(cfg.model, x, mapped, cfg.dt)
        b[:, 1] *= scale
        sensitivity = a @ sensitivity
        sensitivity[:, 2 * i : 2 * i + 2] = b
        x = advance(cfg.model, x, u, cfg.dt, bias, gain)
        e = difference(x, path[i + 1])
        w = state_cost(q, path[i + 1, 2]) * (4 if i == n - 1 else 1)
        s = sensitivity.T @ w
        h += s @ sensitivity
        g += s @ (e - sensitivity @ z)
    return h, g


class Rejected(ArithmeticError):
    pass


def optimize(h, g, bounds, remaining):
    if remaining <= 0:
        raise Rejected("timeout")
    mat, lo, hi = bounds
    solver = osqp.OSQP()
    solver.setup(
        P=sparse.csc_matrix(h),
        q=g,
        A=mat,
        l=lo,
        u=hi,
        verbose=False,
        eps_abs=2e-7,
        eps_rel=2e-7,
        max_iter=2000,
        time_limit=remaining,
    )
    result = solver.solve(raise_error=False)
    if result.info.status != "solved":
        raise Rejected(result.info.status)
    z = result.x
    if z is None or not np.isfinite(z).all():
        raise Rejected("invalid solution")
    values = mat @ z
    if max(np.max(lo - values), np.max(values - hi)) > 1e-5:
        raise Rejected("residual")
    return z.reshape(-1, 2), result.info.iter


class Policy:
    def __init__(self, cfg, method):
        if method not in METHODS + ADAPTIVE:
            raise ValueError("unknown policy")
        self.cfg = cfg
        self.method = method
        self.last_state = None
        self.bias = np.zeros(3)
        self.gain = 1.0

    def decide(self, state, previous, pending, path, feed, deadline=None):
        """previous was executed over the preceding interval. pending is oldest first."""
        start = perf_counter()
        cfg = self.cfg
        m = cfg.model
        dt = cfg.dt
        budget = dt if deadline is None else deadline
        if not isfinite(budget) or budget < 0:
            raise ValueError("invalid deadline")
        path, feed = np.asarray(path, float), np.asarray(feed, float)
        n = cfg.horizon
        span = n + len(pending)
        if (
            path.shape != (span + 1, 3)
            or feed.shape != (span, 2)
            or not np.isfinite(path).all()
            or not np.isfinite(feed).all()
        ):
            raise ValueError("invalid reference")
        x = np.asarray(state, float)
        previous = np.asarray(previous, float)
        if (
            x.shape != (3,)
            or previous.shape != (2,)
            or not np.isfinite(x).all()
            or not np.isfinite(previous).all()
        ):
            raise ValueError("invalid measurement")
        anchor = previous
        for a in pending:
            a = np.asarray(a, float)
            c, d = constraints(m, anchor, dt)
            if a.shape != (2,) or not np.isfinite(a).all() or np.max(c @ a - d) > 1e-8:
                raise ValueError("invalid pending command")
            anchor = a
        method = self.method
        if self.last_state is not None and method in (
            "observer",
            "blind_obs",
            "raw_obs",
        ):
            residual = difference(x, step(m, self.last_state, previous, dt)) / dt
            if method == "raw_obs":
                self.bias = residual
            else:
                caps = np.array([0.2 * m.vmax, 0.2 * m.vmax, 0.4])
                self.bias += cfg.smoothing * (
                    np.clip(residual, -caps, caps) - self.bias
                )
        if self.last_state is not None and method in ADAPTIVE:
            nominal = (
                previous[1]
                if m.kind == "diff"
                else previous[0] * tan(previous[1]) / m.length
            )
            if method != "position_only" and abs(nominal) > 0.02:
                measured = wrap(x[2] - self.last_state[2]) / dt
                self.gain += cfg.smoothing * (
                    np.clip(measured / nominal, 0.7, 1.4) - self.gain
                )
            if method != "gain_only":
                predicted = step(
                    m, self.last_state, equivalent(m, previous, self.gain)[0], dt
                )
                drift = (x[:2] - predicted[:2]) / dt
                self.bias[:2] += cfg.smoothing * (
                    np.clip(drift, -0.2 * m.vmax, 0.2 * m.vmax) - self.bias[:2]
                )
        self.last_state = x.copy()
        offset = 0
        if method not in ("blind", "blind_obs", "blind_adaptive"):
            for a in pending:
                x = advance(m, x, a, dt, self.bias, self.gain)
            offset = len(pending)
        path, feed = path[offset : offset + n + 1], feed[offset : offset + n]
        status = "ok"
        solve_time = 0.0
        iterations = 0
        try:
            if method == "pursuit":
                raw = pursuit(cfg, x, path, feed)
            elif method == "lqr":
                raw = lqr(cfg, x, path, feed)
            else:
                bounds = domain(cfg, anchor, feed)
                base = feed
                for _ in range(3 if method == "nmpc" else 1):
                    h, g = quadratic(cfg, x, path, feed, base, self.bias, self.gain)
                    before = perf_counter()
                    try:
                        base, it = optimize(h, g, bounds, budget - (before - start))
                    finally:
                        solve_time += perf_counter() - before
                    iterations += it
                raw = base[0]
            if cfg.fixed_speed:
                raw = np.array([feed[0, 0], raw[1]])
                c, d = constraints(m, anchor, dt)
                rhs = d - c[:, 0] * raw[0]
                col = c[:, 1]
                lo = max(rhs[col < 0] / col[col < 0])
                hi = min(rhs[col > 0] / col[col > 0])
                if min(rhs[col == 0]) < -1e-10 or lo > hi + 1e-10:
                    raise Rejected("fixed speed infeasible")
                action = np.array([raw[0], np.clip(raw[1], lo, hi)])
            else:
                action = project(m, anchor, raw, dt)
            projected = bool(np.max(abs(action - raw)) > 1e-6)
            if perf_counter() - start > budget:
                raise Rejected("timeout")
        except (Rejected, osqp.OSQPException, np.linalg.LinAlgError) as exc:
            status = "fallback:" + str(exc)
            action = project(m, anchor, anchor, dt)
            projected = False
        return Command(
            action,
            status,
            perf_counter() - start,
            solve_time,
            projected,
            self.bias.copy(),
            iterations,
        )
