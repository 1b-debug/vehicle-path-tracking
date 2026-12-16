"""Factorial steering experiments with an actuator queue and replayable records."""

import csv
import json
import platform
import subprocess
from argparse import ArgumentParser
from collections import Counter
from datetime import UTC, datetime
from hashlib import sha256
from itertools import product
from math import atan, degrees
from pathlib import Path as File
from time import perf_counter

import numpy as np

from control import Path, Vehicle
from predictive import command
from run_matrix import SteeringDelay, measure
from simulate import DT, STEER_LIMIT, WHEELBASE
from speed_plan import advance_speed, plan_speed, sine_curvature

CONFIG = File("experiments/speed_plan.json")
METHODS = ("pp", "stanley", "lqr", "mpc")
FIELDS = ["time_s", "x_m", "y_m", "error_m", "steer_deg", "arc_m", "saturated", "yaw_rad", "speed_m_s", "requested_rad", "command_ms", "status"]


def trial(
    method: str, delay: float, compensate: bool, planned: bool
) -> tuple[dict, list]:
    config = json.loads(CONFIG.read_bytes())
    amplitude = config["path"]["amplitude_m"]
    freq = config["path"]["frequency_rad_per_m"]
    initial = config["constant_and_initial_speed_m_s"]
    x = np.linspace(0, 180, 3601)
    path = Path(np.column_stack([x, amplitude * np.sin(freq * x)]))
    accel = config["acceleration_limit_m_s2"]
    decel = config["deceleration_limit_m_s2"]
    profile, _ = plan_speed(
        path.arc,
        sine_curvature(x, amplitude, freq),
        config["speed_limit_m_s"],
        config["reference_lateral_acceleration_m_s2"],
        accel,
        decel,
        initial,
    )
    grid = np.linspace(*config["evaluation_arc_m"], 641)
    car = Vehicle(0, config["start_offset_m"], atan(amplitude * freq))
    queue = SteeringDelay(delay)
    rows = []
    v = initial
    for i in range(801):
        rear = np.array([car.x, car.y])
        nearest, arc, heading = path.project(rear)
        signed = (rear - nearest) @ [-np.sin(heading), np.cos(heading)]
        error = np.copysign(np.linalg.norm(rear - nearest), signed)
        start = perf_counter()
        decision = command(
            method,
            car,
            path,
            v,
            WHEELBASE,
            DT,
            STEER_LIMIT,
            tuple(queue.pending),
            compensate,
        )
        elapsed = (perf_counter() - start) * 1000
        applied = queue.step(decision.steer)
        rows.append(
            [
                i * DT,
                car.x,
                car.y,
                error,
                degrees(applied),
                arc,
                int(abs(applied) >= STEER_LIMIT - 1e-6),
                car.yaw,
                v,
                decision.steer,
                elapsed,
                decision.status,
            ]
        )
        if arc >= grid[-1]:
            break
        car = car.step(applied, v, WHEELBASE, DT)
        if planned:
            target = np.sqrt(np.interp(arc + DT * v, path.arc, profile**2))
            v = advance_speed(v, target, accel, decel, DT)
    result = summarize(rows, grid)
    return result, rows


def summarize(rows: list, grid: np.ndarray) -> dict:
    history = np.array([r[:-1] for r in rows], dtype=float)
    done = history[:, 5].max() >= grid[-1]
    stats = {
        "complete": bool(done),
        "steps": len(rows),
        "statuses": dict(Counter(r[-1] for r in rows)),
        "command_ms_p50_p95": np.percentile(history[10:, 10], [50, 95]).tolist(),
        "first_ms": float(history[0, 10]),
        "deadline_misses": int((history[:, 10] > 1000 * DT).sum()),
    }
    if done:
        metrics, _, _ = measure(history, grid, 0.5)
        stats.update(metrics)
        stats["elapsed_s"] = metrics["exit_time_s"] - metrics["entry_time_s"]
    return stats


def digest(path: File) -> str:
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def run(out: File, quick: bool) -> None:
    out.mkdir(parents=True, exist_ok=False)
    info = {
        "utc": datetime.now(UTC).isoformat(),
        "python": platform.python_version(),
        "platform": platform.system(),
        "quick": quick,
        "hardware": platform.processor(),
        "commit": subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True
        ).strip(),
        "inputs": {
            str(p.as_posix()): digest(p)
            for p in [
                CONFIG,
                File("requirements-control.txt"),
                File("experiments/control-study.md"),
                *sorted(File().glob("*.py")),
            ]
        },
    }
    (out / "manifest.json").write_text(json.dumps(info, indent=2))
    results = {}
    for method, delay, on, planned in product(
        METHODS,
        [0.4] if quick else [0, 0.2, 0.4],
        [False, True],
        [False] if quick else [False, True],
    ):
        key = f"{method}-{delay:.2f}-{int(on)}-{int(planned)}"
        stats, rows = trial(method, delay, on, planned)
        path = out / (key + ".csv")
        with path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(FIELDS)
            writer.writerows(rows)
        stats["trace_sha256_lf"] = digest(path)
        results[key] = stats
        print(key, stats.get("rmse_m"), stats["statuses"], flush=True)
    (out / "metrics.json").write_text(json.dumps(results, indent=2, allow_nan=False))


def replay(out: File) -> None:
    results = json.loads((out / "metrics.json").read_bytes())
    for key, stats in results.items():
        path = out / (key + ".csv")
        if digest(path) != stats.pop("trace_sha256_lf"):
            raise ValueError(f"trace checksum mismatch: {key}")
        with path.open() as f:
            rows = list(csv.reader(f))[1:]
        new = summarize(rows, np.linspace(8, 72, 641))
        for field, value in stats.items():
            if isinstance(value, dict):
                if value != new[field]:
                    raise ValueError(key)
            else:
                np.testing.assert_allclose(value, new[field], rtol=1e-9, atol=1e-9)
    print("Verified", len(results), "traces")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=File)
    parser.add_argument("--replay", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.replay:
        replay(args.output)
    else:
        run(args.output, args.quick)
