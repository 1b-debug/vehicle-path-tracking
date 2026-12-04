"""Rear-axle bicycle dynamics and two geometric steering controllers."""

from dataclasses import dataclass
from math import atan2, cos, pi, sin, tan

import numpy as np


def wrap(angle):
    return (angle + pi) % (2 * pi) - pi


def clip_steering(command, limit):
    return max(-limit, min(limit, command))


@dataclass(frozen=True)
class Vehicle:
    x: float
    y: float
    yaw: float

    def step(self, steer, speed, wheelbase, dt):
        return Vehicle(
            self.x + dt * speed * cos(self.yaw),
            self.y + dt * speed * sin(self.yaw),
            wrap(self.yaw + dt * speed * tan(steer) / wheelbase),
        )


class Path:
    def __init__(self, xy):
        self.xy = np.asarray(xy, dtype=float)
        self.segments = np.diff(self.xy, axis=0)
        self.lengths = np.linalg.norm(self.segments, axis=1)
        self.arc = np.r_[0, self.lengths.cumsum()]

    def project(self, point):
        relative = np.asarray(point) - self.xy[:-1]
        fraction = np.clip((relative * self.segments).sum(axis=1) / self.lengths**2, 0, 1)
        candidates = self.xy[:-1] + fraction[:, None] * self.segments
        distances = np.sum((candidates - point)**2, axis=1)
        index = int(np.argmin(distances))
        along = self.arc[index] + fraction[index] * self.lengths[index]
        angle = atan2(self.segments[index, 1], self.segments[index, 0])
        return candidates[index], along, angle

    def at(self, distance):
        return np.array([np.interp(distance, self.arc, self.xy[:, axis]) for axis in (0, 1)])


def pure_pursuit(vehicle, path, speed, wheelbase):
    rear = np.array([vehicle.x, vehicle.y])
    _, along, _ = path.project(rear)
    target = path.at(along + 2.0 + 0.34 * speed)
    dx, dy = target - rear
    distance = np.hypot(dx, dy)
    if distance < 1e-9:
        return 0.0
    heading_error = wrap(atan2(dy, dx) - vehicle.yaw)
    return atan2(2.0 * wheelbase * sin(heading_error), distance)


def stanley(vehicle, path, speed, wheelbase):
    front = np.array([vehicle.x + wheelbase * cos(vehicle.yaw), vehicle.y + wheelbase * sin(vehicle.yaw)])
    nearest, _, heading = path.project(front)
    path_left = np.array([-sin(heading), cos(heading)])
    cross_track = float(np.dot(nearest - front, path_left))
    return wrap(heading - vehicle.yaw + atan2(1.35 * cross_track, speed + 0.7))
