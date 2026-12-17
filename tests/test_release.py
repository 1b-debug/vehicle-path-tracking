"""Check each published number against the underlying runs."""

import csv
import json
import math
import re
from bisect import bisect_left
from pathlib import Path

import pytest

ROOT = Path("results/control-v1")


def test_spatial_rmse():
    metrics = json.loads((ROOT / "metrics.json").read_bytes())
    assert len(metrics) == 48
    assert sum(m["steps"] for m in metrics.values()) == 11304
    assert sum(m["deadline_misses"] for m in metrics.values()) == 1
    for name, record in metrics.items():
        assert record["complete"]
        stations, errors = [], []
        with (ROOT / (name + ".csv")).open() as stream:
            for row in csv.DictReader(stream):
                s = float(row["arc_m"])
                if not stations or s > stations[-1]:
                    stations.append(s)
                    errors.append(float(row["error_m"]))
        squares = []
        for i in range(80, 721):
            x = i / 10
            j = bisect_left(stations, x)
            assert 0 < j < len(stations)
            ratio = (x - stations[j - 1]) / (stations[j] - stations[j - 1])
            squares.append((errors[j - 1] + ratio * (errors[j] - errors[j - 1])) ** 2)
        score = math.sqrt(math.fsum(squares) / len(squares))
        assert score == pytest.approx(record["rmse_m"], abs=1e-9, rel=0)


def test_readme_tables_and_links():
    metrics = json.loads((ROOT / "metrics.json").read_bytes())
    commands = []
    for name in ("README.md", "README.en.md"):
        text = Path(name).read_text(encoding="utf8")
        commands.append(re.findall(r"^python .*", text, re.M))
        for url in re.findall(r"\]\(([^)]+)\)", text):
            if url.startswith("#"):
                assert "## " + url[1:] in text
            elif not url.startswith("https://"):
                assert Path(url).exists(), url
        for method, label in zip(
            ("pp", "stanley", "lqr", "mpc"),
            ("Pure Pursuit", "Stanley", "LQR", "MPC"),
            strict=True,
        ):
            pair = [metrics[f"{method}-0.40-{i}-0"] for i in (0, 1)]
            line = next(s for s in text.splitlines() if s.startswith(f"| {label} |"))
            actual = [float(v) for v in re.findall(r"\d+(?:\.\d+)?", line)]
            expected = [round(r["rmse_m"], 3) for r in pair]
            expected += [round(r["elapsed_s"], 2) for r in pair]
            expected += [round(100 * r["steer_saturation_fraction"], 1) for r in pair]
            expected += [round(v, 3) for v in pair[1]["command_ms_p50_p95"]]
            assert actual == expected
    assert commands[0] == commands[1] and len(commands[0]) == 11
