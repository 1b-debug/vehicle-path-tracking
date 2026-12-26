"""Generate feasible command sequences for the optional MATLAB cross-check."""
import csv
import sys
from pathlib import Path

import numpy as np

from tracking.models import Model, project, step, wheel_speeds


def generate(filename):
    rng = np.random.default_rng(7331)
    with filename.open("x", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow("diff length dt v u left right x y yaw".split())
        for model in (Model("car", 2.7, 10, 0.5, 3, 0.6, 0, 0),
                      Model("diff", 0.6, 1.8, 2, 1, 3, 1.9, 1.2)):
            state = np.array([1., -2., 3.1])
            prev = np.zeros(2)
            for i in range(240):
                if i % 20 == 0:
                    target = rng.uniform([-0.2, -1.4], [1.4, 1.4]) * [model.vmax, model.umax]
                action = project(model, prev, target, 0.1)
                diff = model.kind == "diff"
                wheels = wheel_speeds(model, action) if diff else (0, 0)
                state = step(model, state, action, 0.1)
                writer.writerow([int(diff), model.length, .1, *action, *wheels, *state])
                prev = action


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
