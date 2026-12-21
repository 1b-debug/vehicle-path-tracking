"""从原始轨迹重建状态、时延与逐组结果，生成技术报告表格。"""

import csv
import json
import math
import sys
from pathlib import Path
from statistics import mean
from itertools import product
from bisect import bisect_left

from robust import CASES, METHODS, PLAN, digest, route
import numpy as np


def check(ok, name):
    if not ok:
        raise ValueError(name)


def replay(root):
    data = json.loads((root / "summary.json").read_bytes())
    records = data["records"]
    for file, hash_value in data["inputs"].items():
        check(digest(file) == hash_value, file)
    seeds = json.loads(PLAN.read_bytes())["seeds"]
    expected = {f"{c}-{s}-{m}" for c, s, m in product(CASES, seeds, METHODS)}
    check(
        set(records) == expected and {f.stem for f in root.glob("*.csv")} == expected,
        "组数",
    )
    path = route()
    starts = {}
    for name, rec in records.items():
        file = root / (name + ".csv")
        case, seed, _ = name.split("-")
        check(rec["exit_code"] == 0 and digest(file) == rec["sha256"], name)
        with file.open() as stream:
            rows = list(csv.reader(stream))[1:]
        a = np.array([row[:-1] for row in rows], float)
        i, x, y, h, s, e, b, q, u, w, ms = a.T
        check(
            len(i) == rec["steps"]
            and np.isfinite(a).all()
            and max(abs(u)) <= math.radians(27) + 1e-10
            and min(ms) >= 0,
            name,
        )
        check(tuple(a[0, 1:4]) == starts.setdefault(seed, tuple(a[0, 1:4])), name)
        check(
            max(s[:-1]) < 72
            and (s[-1] >= 72) == rec["complete"]
            and (rec["complete"] or len(i) == 401),
            name,
        )
        np.testing.assert_equal(i, np.arange(len(i)))
        np.testing.assert_equal(u, np.r_[np.zeros(4), q[:-4]] if case == "lag" else q)
        np.testing.assert_allclose(
            abs(w), 0.04 * ((i >= 60) & (i < 80)) if case == "gust" else 0
        )
        np.testing.assert_allclose(np.diff(x), 0.375 * np.cos(h[:-1]), atol=1e-12)
        np.testing.assert_allclose(
            np.diff(y), 0.375 * np.sin(h[:-1]) + w[:-1], atol=1e-12
        )
        np.testing.assert_allclose(
            np.sin(
                np.diff(h) / 2
                - 0.375
                * np.tan(u[:-1])
                / (2 * 2.7 * (1.15 if case == "mismatch" else 1))
            ),
            0,
            atol=1e-12,
        )
        stations = []
        for j, p in enumerate(a[:, 1:3]):
            near, arc, angle = path.project(p)
            np.testing.assert_allclose(
                [
                    arc,
                    (p - near) @ [-math.sin(angle), math.cos(angle)],
                    math.remainder(h[j] - angle, 2 * math.pi),
                ],
                [s[j], e[j], b[j]],
                atol=1e-10,
            )
            if not stations or s[j] > s[stations[-1]]:
                stations.append(j)
        check(
            sum(ms > 50) == rec["miss"]
            and sum(r[-1].startswith("fallback") for r in rows) == rec["fallback"],
            name,
        )
        np.testing.assert_allclose(rec["ms95"], np.percentile(ms, 95))
        if not rec["complete"]:
            continue
        samples = []
        for z in range(80, 721):
            k = bisect_left(s[stations], z / 10)
            left, right = stations[k - 1 : k + 1]
            samples.append(
                a[left]
                + (a[right] - a[left]) * ((z / 10 - s[left]) / (s[right] - s[left]))
            )
        arr = np.array(samples)
        first, last = arr[0, 0], arr[-1, 0]
        steering = u[math.ceil(first) : math.floor(last) + 1]
        for key, val in dict(
            rmse=np.linalg.norm(arr[:, 5]) / math.sqrt(641),
            heading_deg=math.degrees(np.linalg.norm(arr[:, 6]) / math.sqrt(641)),
            max_error=max(abs(arr[:, 5])),
            duration=(last - first) / 20,
            rate=20 * sum(abs(np.diff(steering))) / (len(steering) - 1),
            sat=sum(abs(steering) >= math.radians(27) - 1e-6) / len(steering),
        ).items():
            check(math.isclose(rec[key], val, abs_tol=1e-10), name + key)
    return records


def table(records):
    lines = [
        "|工况|控制器|完成|横误 m|最差 m|航误 °|转角变化 rad/s|饱和 %|区间 s|P95 ms|超期/命令|回退|",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for c, label in zip(CASES, ["正常", "延迟", "侧扰", "轴距失配"]):
        for m, title in zip(
            METHODS, ["PID", "Pure Pursuit", "Stanley", "LQR", "MPC", "NMPC"]
        ):
            group = [
                r
                for n, r in records.items()
                if n.startswith(c + "-") and n.endswith("-" + m)
            ]
            good = [r for r in group if r["complete"]]
            values = [
                f"{mean(r[key] for r in good) * (100 if key == 'sat' else 1):.3f}"
                if good
                else "—"
                for key in ["rmse", "heading_deg", "rate", "sat", "duration"]
            ]
            values.insert(
                1, f"{max(r['max_error'] for r in good):.3f}" if good else "—"
            )
            values.extend(
                [
                    f"{max(r['ms95'] for r in group):.3f}",
                    f"{sum(r['miss'] for r in group)}/{sum(r['steps'] for r in group)}",
                    str(sum(r["fallback"] for r in group)),
                ]
            )
            lines.append(f"|{label}|{title}|{len(good)}/3|" + "|".join(values) + "|")
    return "\n".join(lines)


if __name__ == "__main__":
    print(
        table(replay(Path(sys.argv[1] if len(sys.argv) > 1 else "results/vehicle-v2")))
    )
