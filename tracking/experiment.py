"""Generate holdout inputs independently of control, and specify paired method blocks."""

from dataclasses import asdict, replace
from hashlib import sha256
import json
from math import sin, cos, pi

import numpy as np

from .models import step
from .policy import Settings
from .trial import PLATFORMS, Problem

SCENES = (
    "nominal",
    "geometry",
    "gust",
    "delay",
    "saturation",
    "combined",
    "hard",
    "reversal",
)
CORE = ("pursuit", "lqr", "mpc", "nmpc", "adaptive")


def methods(scene):
    if scene not in SCENES:
        raise ValueError("unknown scene")
    extra = ()
    if scene in ("combined", "hard", "reversal"):
        extra = (
            "gain_only",
            "position_only",
            "observer",
            "blind",
            "blind_adaptive",
            "mpc-fixed",
            "adaptive-fixed",
        )
    elif scene in ("delay", "geometry"):
        extra = ("blind",) if scene == "delay" else ("observer",)
    return CORE + extra


def make_problem(kind, scene, seed, family, steps=100, horizon=10, weight=1.0):
    """Separate turn programs from the sinusoidal development generator."""
    if scene not in SCENES or family not in ("bends", "chirp"):
        raise ValueError("unknown input class")
    m = PLATFORMS[kind]
    cfg = Settings(m, 0.1, horizon, weight)
    rng = np.random.default_rng(seed)
    car = kind == "car"
    yaw = rng.uniform(-pi, pi)
    sign = int(rng.choice([-1, 1]))
    gust_sign = int(rng.choice([-1, 1]))
    offset = rng.uniform(-1.0, 1.0) * (0.4 if car else 0.12)
    init = np.array(
        [-sin(yaw) * offset, cos(yaw) * offset, yaw + rng.uniform(-0.07, 0.07)]
    )
    ref = [np.array([0.0, 0.0, yaw])]
    controls = []
    stressed = scene in ("saturation", "hard", "reversal")
    scale = rng.uniform(0.52, 0.66) * (2.25 if stressed else 1.0)
    duration = rng.uniform(2.25, 3.25)
    rate = rng.uniform(0.38, 0.65)
    sweep = rng.uniform(0.08, 0.14)
    speed = 6.0 if car else 1.0
    for i in range(steps + horizon + 5):
        t = i * cfg.dt
        if family == "bends":
            segment = int(t / duration)
            f = (-1) ** segment * sin(pi * (t / duration - segment)) ** 2
        else:
            f = sin(rate * t + 0.5 * sweep * t * t)
        a = np.array([speed, sign * scale * m.umax * f])
        ref.append(step(m, ref[-1], a, cfg.dt))
        controls.append(a)
    ratio = rng.uniform(1.09, 1.19)
    delay = int(rng.integers(2, 5))
    amplitude = rng.uniform(0.36, 0.54) if car else rng.uniform(0.085, 0.135)
    onset = int(rng.integers(16, 26))
    finish = int(rng.integers(68, 83))
    disturbance = np.zeros((steps, 3))
    if scene in ("gust", "combined", "hard", "reversal"):
        normal = np.array([-sin(yaw), cos(yaw)])
        disturbance[onset:finish, :2] = gust_sign * amplitude * normal
        if scene == "reversal":
            disturbance[(onset + finish) // 2 : finish] *= -1
    if scene not in ("combined", "hard", "reversal", "delay"):
        delay = 0
    if scene not in ("combined", "hard", "reversal", "geometry"):
        ratio = 1.0
    return Problem(
        cfg,
        scene,
        seed,
        np.array(ref),
        np.array(controls),
        init,
        disturbance,
        delay,
        ratio,
    )


def matched(p, method):
    if method not in methods(p.case):
        raise ValueError("not a planned method")
    return replace(
        p, cfg=replace(p.cfg, fixed_speed=method.endswith("-fixed"))
    ), method.removesuffix("-fixed")


def digest(p):
    details = asdict(p.cfg)
    details.pop("fixed_speed")
    h = sha256(
        json.dumps(
            [details, p.seed, p.case, p.delay, p.length_ratio], sort_keys=True
        ).encode()
    )
    for array in [p.initial, p.path, p.feed, p.disturbances]:
        h.update(np.asarray(array, dtype="<f8").tobytes())
    return h.hexdigest()


def completed(cfg, stats):
    scale = 1.0 if cfg.model.kind == "car" else 0.25
    return (
        stats["terminal"] <= 1.5 * scale
        and stats["cross_peak"] <= 2.5 * scale
        and stats["along_peak"] <= 3 * scale
        and stats["violation"] <= 1e-8
        and stats["request_violation"] <= 1e-8
    )
