"""Common input generation, closed-loop traces and metrics for the two platforms."""

from dataclasses import dataclass, replace
from math import sin, cos
from time import perf_counter
import numpy as np

from .policy import Policy, Settings, difference
from .models import Model, constraints, step, wrap, wheel_speeds

PLATFORMS = {
    "car": Model("car", 2.7, 10, 0.47, 3, 0.8, 0, 0),
    "diff": Model("diff", 0.48, 1.6, 2, 1.0, 3.0, 1.7, 1.25),
}
CASES = (
    "nominal",
    "geometry",
    "gust",
    "delay",
    "saturation",
    "combined",
    "reversal",
    "pulse",
)
FIELDS = "i x y yaw rx ry ryaw cross heading along v u rv ru sent_v sent_u left right dx dy dh est_x est_y est_h solver_ms cycle_ms iterations projected fallback late saturation violation".split()
FIELDS += ["turn_gain", "rate_limit", "request_violation"]


@dataclass(frozen=True)
class Problem:
    cfg: Settings
    case: str
    seed: int
    path: np.ndarray
    feed: np.ndarray
    initial: np.ndarray
    disturbances: np.ndarray
    delay: int
    length_ratio: float


def development(kind, case, seed, n=120, horizon=10, weight=1.0, fixed=False):
    if case not in CASES or seed not in range(301, 307):
        raise ValueError("development only")
    rng = np.random.default_rng(seed)
    car = kind == "car"
    m = PLATFORMS[kind]
    dt = 0.1
    cfg = Settings(m, dt, horizon, weight, fixed_speed=fixed)
    delay = 3 if case in ("delay", "combined", "reversal") else 0
    amp = 1.22 if case in ("saturation", "combined", "reversal") else 0.66
    speed = 6.0 if car else 1.0
    yaw = rng.uniform(-0.3, 0.3)
    jitter = rng.uniform(-0.3, 0.3)
    sign = rng.choice([-1, 1])
    offset = rng.uniform(0.18, 0.4) * (1.0 if car else 0.3)
    initial = np.array(
        [-sin(yaw) * offset, cos(yaw) * offset, yaw + rng.uniform(-0.065, 0.065)]
    )
    path = [np.array([0.0, 0.0, yaw])]
    feed = []
    for i in range(n + 30):
        t = i * dt
        wave = 0.82 * sin((0.89 + jitter) * t) + 0.18 * sin(1.74 * t)
        a = np.array([speed, m.umax * amp * wave])
        path.append(step(m, path[-1], a, dt))
        feed.append(a)
    disturbance = np.zeros((n, 3))
    amount = sign * (0.46 if car else 0.11)
    if case in ("gust", "combined", "reversal", "pulse"):
        disturbance[n // 4 : 3 * n // 4, 1] = amount
        if case == "reversal":
            disturbance[n // 2 : 3 * n // 4, 1] *= -1
        if case == "pulse":
            disturbance[n // 4 + 3 :, 1] = 0.0
    ratio = 1.15 if case in ("geometry", "combined", "reversal") else 1.0
    return Problem(
        cfg,
        case,
        seed,
        np.array(path),
        np.array(feed),
        initial,
        disturbance,
        delay,
        ratio,
    )


def plant(cfg, state, applied, ratio, disturbance):
    m = cfg.model
    if m.kind == "car":
        nxt = step(replace(m, length=m.length * ratio), state, applied, cfg.dt)
    else:
        left, right = wheel_speeds(m, applied)
        nxt = step(
            m, state, [(left + right) / 2, (right - left) / (m.length * ratio)], cfg.dt
        )
    nxt += cfg.dt * disturbance
    nxt[2] = wrap(nxt[2])
    return nxt


def track(problem, method, timeout=45.0):
    cfg = problem.cfg
    m = cfg.model
    controller = Policy(cfg, method)
    n = len(problem.disturbances)
    delay = problem.delay
    path, feed = problem.path, problem.feed
    if len(feed) < n + delay + cfg.horizon or len(path) != len(feed) + 1:
        raise ValueError("insufficient reference")
    start = perf_counter()
    state = problem.initial.copy()
    prev = np.array([feed[0, 0], 0.0])
    pending = [prev.copy() for _ in range(delay)]
    rows = []
    status = []
    for i, d in enumerate(problem.disturbances):
        if perf_counter() - start > timeout:
            raise TimeoutError("trial ceiling")
        begin = perf_counter()
        end = i + delay + cfg.horizon
        cmd = controller.decide(state, prev, pending, path[i : end + 1], feed[i:end])
        anchor = pending[-1] if pending else prev
        pending.append(cmd.action)
        applied = pending.pop(0)
        cycle = perf_counter() - begin
        c, b = constraints(m, prev, cfg.dt)
        slacks = b - c @ applied
        cr, br = constraints(m, anchor, cfg.dt)
        wheels = wheel_speeds(m, applied) if m.kind == "diff" else [0.0, 0.0]
        nxt = plant(cfg, state, applied, problem.length_ratio, d)
        ref = path[i + 1]
        dx, dy, heading = difference(nxt, ref)
        s, co = sin(ref[2]), cos(ref[2])
        cross = -s * dx + co * dy
        along = co * dx + s * dy
        rows.append(
            [
                i,
                *nxt,
                *ref,
                cross,
                heading,
                along,
                *applied,
                *feed[i],
                *cmd.action,
                *wheels,
                *d,
                *cmd.innovation,
                cmd.solve * 1000,
                cycle * 1000,
                cmd.iterations,
                int(cmd.projected),
                int(cmd.status != "ok"),
                int(cycle > cfg.dt),
                int(min(slacks[: len(b) // 2]) < 1e-6),
                max(0.0, -min(slacks)),
                controller.gain,
                int(min(slacks[len(b) // 2 :]) < 1e-6),
                max(0.0, max(cr @ cmd.action - br)),
            ]
        )
        status.append(cmd.status)
        state, prev = nxt, applied
    data = np.array(rows)
    if data.shape != (n, len(FIELDS)) or not np.isfinite(data).all():
        raise ArithmeticError("invalid trace")
    return data, status


def summary(cfg, data):
    col = dict(zip(FIELDS, data.T, strict=True))
    result = {}
    for key in ("cross", "heading", "along"):
        result[key + "_rms"] = float(np.sqrt(np.mean(col[key] ** 2)))
        result[key + "_peak"] = float(np.max(abs(col[key])))
    for key in ("v", "u"):
        result[key + "_variation"] = float(np.sum(abs(np.diff(col[key]))))
        result[key + "_avg"] = float(col[key].mean())
    for key in ("solver_ms", "cycle_ms"):
        for p in (50, 95, 99, 100):
            result[key + str(p)] = float(np.percentile(col[key], p))
    for key in ("fallback", "late", "projected", "saturation"):
        result[key] = int(col[key].sum())
    result["violation"] = float(col["violation"].max())
    result["request_violation"] = float(col["request_violation"].max())
    result["rate_limit"] = int(col["rate_limit"].sum())
    result["steps"] = len(data)
    result["distance"] = float(col["v"].sum() * cfg.dt)
    result["terminal"] = float(np.hypot(col["cross"][-1], col["along"][-1]))
    return result
