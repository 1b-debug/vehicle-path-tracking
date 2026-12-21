"""Independent integrity checks and discrete plant reconstruction for T12."""

import csv
import json
from itertools import product
from pathlib import Path

import numpy as np

from compare_control import FIELDS, digest, replay

ROOT = Path("results/control-v1")
SOURCES = {
    "control.py",
    "predictive.py",
    "compare_control.py",
    "speed_plan.py",
    "simulate.py",
    "run_matrix.py",
    "run_speed_plan.py",
    "experiments/control-study.md",
    "experiments/speed_plan.json",
    "requirements-control.txt",
}


# 基线 ce694f0 和中文展示版分别锁定。只有同时匹配文件名和旧版摘要才会转换。
DISPLAY_DIGESTS = {
    "experiments/control-study.md": (
        "51b8e7ba35cbdb870cd4027b0bc52e4068f0104556437716fd14adbca4cd0fd4",
        "f3e6fd1a6b76b18cd149a58db44e6cf659154eb67278b098950fe6f016b5f62a",
    ),
    "compare_control.py": (
        "45d3bcaefa3349174d3df9492eedf745b02d95fe4ae17d20dc3a200577e8fc7b",
        "3efb5daa0a459f5b2e7212c033d787ab215023d0600fb2fc2b457f1062275f3b",
    ),
    "run_matrix.py": (
        "ceead6c2fe01ec3e7e598aabeef781ecc4d58bec3befaf518a3bcfd5659133ed",
        "a4db288a3a6e7925c408484208a91b1082bd888d6974f6da434a08352d8b2119",
    ),
    "run_speed_plan.py": (
        "19243e3246c2887d9cbddf833cb08a0b5537f9b5674505903811770f8b93963a",
        "f31cd7007b9040f3498bd30042e9e078b0c0f1c3785c0fce28545b950769a1c2",
    ),
    "simulate.py": (
        "f53d48dbba89f942000201c905158d31d4c1332c1d102f5bc0fc9c99657294f8",
        "ac5dad01b7d9fbb9d606f8076b634eae4b0cdd5e76fa79da446f589f88f6cdea",
    ),
}


def verify(out: Path = ROOT) -> None:
    manifest = json.loads((out / "manifest.json").read_bytes())
    metrics = json.loads((out / "metrics.json").read_bytes())
    expected = {
        f"{method}-{delay:.2f}-{on}-{planned}"
        for method, delay, on, planned in product(
            ["lqr", "mpc", "stanley", "pp"], [0, 0.2, 0.4], [0, 1], [0, 1]
        )
    }
    if (
        set(metrics) != expected
        or {p.stem for p in out.glob("*.csv")} != expected
        or manifest["quick"]
    ):
        raise ValueError("incomplete controller matrix")
    if not SOURCES.issubset(manifest["inputs"]):
        raise ValueError("missing input digests")
    status = json.loads((out / "status.json").read_bytes())
    if status["exit_code"] or status["observations"] != sum(row["steps"] for row in metrics.values()):
        raise ValueError("run status or sample count mismatch")
    for name in ("metrics.json", "manifest.json"):
        if digest(out / name) != status["outputs_sha256_lf"][name]:
            raise ValueError(f"changed summary: {name}")
    for name, signature in manifest["inputs"].items():
        if name in DISPLAY_DIGESTS:
            old, current = DISPLAY_DIGESTS[name]
            if signature == old:
                signature = current
        if digest(Path(name)) != signature:
            raise ValueError(f"changed source: {name}")
    for key, result in metrics.items():
        with (out / f"{key}.csv").open() as f:
            reader = csv.reader(f)
            if next(reader) != FIELDS:
                raise ValueError(key)
            data = np.asarray([r[:-1] for r in reader], dtype=float)
        if (
            not np.isfinite(data).all()
            or len(data) != result["steps"]
            or not 11 <= len(data) <= 801
        ):
            raise ValueError(f"bad row count or value: {key}")
        time, x, y, _, steer, arc, _, yaw, speed, requested, latency = data.T
        delay = round(float(key.split("-")[1]) / 0.05)
        actual = np.radians(steer)
        np.testing.assert_allclose(time, np.arange(len(time)) * 0.05, atol=1e-12)
        np.testing.assert_allclose(
            actual, np.r_[np.zeros(delay), requested][: len(time)], atol=1e-12
        )
        if (
            max(abs(steer)) > 27 + 1e-9
            or min(latency) < 0
            or max(arc[:-1]) >= 72
            or (arc[-1] < 72 and len(time) != 801)
        ):
            raise ValueError(f"constraint violation: {key}")
        if key.endswith("-0"):
            np.testing.assert_allclose(speed, 7.5)
        np.testing.assert_allclose(
            np.diff(x), (0.05 * speed * np.cos(yaw))[:-1], atol=1e-10
        )
        np.testing.assert_allclose(
            np.diff(y), (0.05 * speed * np.sin(yaw))[:-1], atol=1e-10
        )
        np.testing.assert_allclose(
            np.diff(np.unwrap(yaw)),
            (0.05 * speed * np.tan(actual) / 2.7)[:-1],
            atol=1e-10,
        )
    replay(out)
    print("历史对照复核通过，已检查 48 组轨迹。")


if __name__ == "__main__":
    verify()
