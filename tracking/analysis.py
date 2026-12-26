"""Summarize the archived trajectory table without solver dependencies."""

import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np


def interval(samples, labels, seed=14392):
    values = np.array(samples, dtype=float)
    if not np.isfinite(values).all() or len(values) != len(labels):
        raise ValueError("incomplete paired population")
    rng = np.random.default_rng(seed)
    boot = np.zeros(20000)
    for label in sorted(set(labels)):
        subset = values[np.array(labels) == label]
        if len(subset) < 2:
            raise ValueError("need two independent programs per family")
        boot += rng.choice(subset, (len(boot), len(subset))).sum(axis=1)
    return {
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "better": int(sum(values < 0)),
        "n": len(values),
        "interval975": np.quantile(boot / len(values), [0.0125, 0.9875]).tolist(),
        "interval95": np.quantile(boot / len(values), [0.025, 0.975]).tolist(),
    }


def comparison(rows, expected):
    grouped = defaultdict(dict)
    for row in rows:
        key = (row["kind"], row["scene"], row["method"])
        seed = int(row["seed"])
        if (
            seed not in expected
            or expected[seed] != row["family"]
            or seed in grouped[key]
        ):
            raise ValueError("duplicate or foreign program")
        grouped[key][seed] = row
    if not grouped or any(set(rows) != set(expected) for rows in grouped.values()):
        raise ValueError("missing block")
    report = {}
    ordered = sorted(expected)
    for key in sorted(grouped):
        kind, scene, label = key
        group = grouped[key]
        base = grouped[
            (kind, scene, "mpc-fixed" if label.endswith("-fixed") else "mpc")
        ]
        if any(group[i]["input"] != base[i]["input"] for i in ordered):
            raise ValueError("inputs differ")
        out = {
            "count": len(ordered),
            "failures": sum(int(r["exit"]) != 0 for r in group.values()),
            "complete": sum(int(r["complete"]) for r in group.values()),
        }
        if not out["failures"]:
            cols = [
                "cross_rms",
                "heading_rms",
                "along_rms",
                "v_avg",
                "v_variation",
                "u_variation",
                "distance",
                "terminal",
                "solver_ms50",
                "solver_ms95",
                "solver_ms99",
                "cycle_ms50",
                "cycle_ms95",
                "cycle_ms99",
            ]
            for col in cols:
                out[col] = float(np.mean([float(group[i][col]) for i in ordered]))
            for col in (
                "cross_peak",
                "heading_peak",
                "along_peak",
                "violation",
                "request_violation",
                "cycle_ms100",
            ):
                out[col] = max(float(r[col]) for r in group.values())
            for col in (
                "fallback",
                "late",
                "saturation",
                "rate_limit",
                "steps",
                "projected",
            ):
                out[col] = sum(int(r[col]) for r in group.values())
            if all(int(r["exit"]) == 0 for r in base.values()):
                diff = [
                    float(group[i]["cross_rms"]) - float(base[i]["cross_rms"])
                    for i in ordered
                ]
                out["paired"] = interval(diff, [expected[i] for i in ordered])
                out["family_means"] = {
                    name: float(
                        np.mean(
                            [
                                v
                                for v, i in zip(diff, ordered, strict=True)
                                if expected[i] == name
                            ]
                        )
                    )
                    for name in sorted(set(expected.values()))
                }
        report["/".join(key)] = out
    return report


def reproduce(folder):
    plan = json.loads((folder / "plan.json").read_bytes())
    with (folder / "scores.csv").open(encoding="utf8", newline="") as stream:
        rows = list(csv.DictReader(stream))
    expected = {int(k): v for k, v in plan["seeds"].items()}
    keys = {
        (kind, case, method)
        for kind in ("car", "diff")
        for case, labels in plan["methods"].items()
        for method in labels
    }
    if (
        not keys
        or len(rows) != len(keys) * len(expected)
        or keys != {(r["kind"], r["scene"], r["method"]) for r in rows}
    ):
        raise ValueError("incomplete design")
    return comparison(rows, expected)


if __name__ == "__main__":
    report = reproduce(Path(sys.argv[1]))
    print(
        json.dumps(
            {
                key: report[key]
                for key in ["car/combined/adaptive", "diff/combined/adaptive"]
            },
            allow_nan=False,
            indent=2,
        )
    )
