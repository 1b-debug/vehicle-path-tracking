"""Curvature speed cap and spatial acceleration/deceleration envelopes."""

import numpy as np


def sine_curvature(x, amplitude, frequency):
    heading_slope = amplitude * frequency * np.cos(frequency * x)
    return -amplitude * frequency**2 * np.sin(frequency * x) / (1 + heading_slope**2)**1.5


def plan_speed(arc, curvature, speed_limit, lateral_limit, accel, decel, initial):
    """Forward and backward reachability in squared speed, with no terminal stop."""
    arc, curvature = np.asarray(arc), np.asarray(curvature)
    if min(speed_limit, lateral_limit, accel, decel, initial) <= 0 or initial > speed_limit:
        raise ValueError('Expected positive speed and acceleration limits including a feasible initial speed')
    if (arc.ndim != 1 or arc.shape != curvature.shape or len(arc) < 2
            or not np.isfinite(arc).all() or not np.isfinite(curvature).all()):
        raise ValueError('Expected a finite curvature sample at each arc-length station')
    steps = np.diff(arc)
    if np.any(steps <= 0):
        raise ValueError('Arc-length stations must be strictly increasing')
    k = np.abs(curvature)
    capped = np.minimum(speed_limit**2, np.divide(lateral_limit, k, out=np.full_like(k, np.inf, dtype=float), where=k > 0))
    squared = capped.copy()
    for i in range(len(steps) - 1, -1, -1):
        squared[i] = min(squared[i], squared[i + 1] + 2 * decel * steps[i])
    if initial**2 > squared[0] + 1e-9:
        raise ValueError('Initial speed cannot brake enough before a downstream curvature cap')
    squared[0] = initial**2
    for i, step in enumerate(steps, 1):
        squared[i] = min(squared[i], squared[i - 1] + 2 * accel * step)
    return np.sqrt(squared), np.sqrt(capped)


def advance_speed(speed, target, accel, decel, dt):
    return speed + max(-decel * dt, min(accel * dt, target - speed))
