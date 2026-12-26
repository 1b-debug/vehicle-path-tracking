"""Check the released paired data or recompute trajectories into an independent folder."""

import argparse
import csv
import hashlib
import json
import os
import shutil
import subprocess
import sys
from collections import Counter, defaultdict
from pathlib import Path

for name in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "1"

ROOT = Path(__file__).resolve().parent
RELEASE = ROOT / "results" / "control-v2"


def parse_plan():
    planfile = RELEASE / "plan.json"
    payload = planfile.read_bytes().replace(b"\r\n", b"\n")
    digest = hashlib.sha256(payload).hexdigest()
    if digest != (RELEASE / "plan.sha256").read_text().split()[0]:
        raise ValueError("方案摘要不符")
    plan = json.loads(payload)
    from tracking.batch import signature
    from tracking.experiment import SCENES, methods

    if (
        signature() != plan["source"]
        or {s: list(methods(s)) for s in SCENES} != plan["methods"]
    ):
        raise ValueError("运行程序或实验条件与方案不符")
    return plan, digest


def scores(folder, plan, digest, pooled=None):
    import numpy as np
    from tracking.batch import read_trial, sequence
    from tracking.experiment import make_problem, digest as key, completed
    from tracking.trial import FIELDS, summary

    manifest = (
        json.loads((RELEASE / "inputs.json").read_bytes()) if pooled is not None else {}
    )

    for seed, family in plan["seeds"].items():
        for kind in ("car", "diff"):
            for scene, labels in plan["methods"].items():
                p = make_problem(kind, scene, int(seed), family)
                raw = (
                    manifest[f"{seed}-{kind}-{scene}"] if pooled is not None else key(p)
                )
                for method in labels:
                    name = f"{kind}-{scene}-{method}.npz"
                    metadata = dict(
                        kind=kind,
                        scene=scene,
                        method=method,
                        seed=int(seed),
                        family=family,
                        input=raw,
                        rank=sequence(int(seed), kind, scene).index(method),
                    )
                    data, status, rec = read_trial(
                        folder / seed / name,
                        dict(**metadata, batch=digest, source=plan["source"]),
                    )
                    row = dict(
                        **metadata,
                        exit=rec["exit"],
                        complete=int(rec["complete"]),
                        hash=rec["hash"],
                    )
                    if rec["exit"]:
                        row["error"] = rec["error"]
                    else:
                        if (
                            data.shape != (100, len(FIELDS))
                            or len(status) != 100
                            or rec["fields"] != FIELDS
                        ):
                            raise ValueError(name)
                        np.testing.assert_allclose(
                            data[:, 4:7], p.path[1:101], rtol=0, atol=1e-10
                        )
                        np.testing.assert_array_equal(
                            data[:, FIELDS.index("fallback")], status != "ok"
                        )
                        np.testing.assert_array_equal(
                            data[:, FIELDS.index("late")],
                            data[:, FIELDS.index("cycle_ms")] > 100,
                        )
                        stats = summary(p.cfg, data)
                        for column, value in stats.items():
                            np.testing.assert_allclose(
                                value, rec["metrics"][column], atol=1e-12, rtol=1e-12
                            )
                        if completed(p.cfg, stats) != rec["complete"]:
                            raise ValueError("逐帧复算不符 " + name)
                        if pooled is not None:
                            pooled[f"{kind}/{scene}/{method}"].append(
                                (
                                    data[
                                        :,
                                        [
                                            FIELDS.index("solver_ms"),
                                            FIELDS.index("cycle_ms"),
                                        ],
                                    ],
                                    status,
                                )
                            )
                        row.update(stats)
                    yield row


def match_rows(actual, saved):
    """Match independent traversals by identity, rejecting duplicate and missing trials."""

    def identity(row):
        return tuple(str(row[k]) for k in ("seed", "kind", "scene", "method"))

    index = {}
    for row in saved:
        key = identity(row)
        if key in index:
            raise ValueError(("汇总记录重复", key))
        index[key] = row
    for row in actual:
        key = identity(row)
        if key not in index:
            raise ValueError(("汇总记录缺失或原始记录重复", key))
        yield row, index.pop(key)
    if index:
        raise ValueError(("原始记录缺失", next(iter(index))))


def validate_frames(folder, plan, digest):
    import numpy as np

    pooled = defaultdict(list)
    with (RELEASE / "scores.csv").open(encoding="utf8", newline="") as stream:
        for row, saved in match_rows(
            scores(folder, plan, digest, pooled), csv.DictReader(stream)
        ):
            if row.keys() != {k for k, v in saved.items() if v != ""}:
                raise ValueError("列名不符")
            for k, v in row.items():
                if isinstance(v, float):
                    if abs(float(saved[k]) - v) <= 1e-12 * max(1, abs(v)):
                        continue
                elif saved[k] == str(v):
                    continue
                raise ValueError((row["seed"], row["method"], k))
    stored = json.loads((RELEASE / "tables.json").read_bytes())
    for name, blocks in pooled.items():
        times = np.vstack([a for a, _ in blocks])
        counts = Counter(str(x) for _, s in blocks for x in s)
        if dict(counts) != stored[name]["status"]:
            raise ValueError("回退原因不符 " + name)
        for k, values in [
            ("cycle_pooled", times[:, 1]),
            ("solve_pooled", times[times[:, 0] > 0, 0]),
        ]:
            result = np.percentile(values, [50, 95, 99, 100]) if len(values) else []
            np.testing.assert_allclose(stored[name][k], result, rtol=1e-12, atol=1e-12)
    print("原始数据核对通过，含逐帧计时和回退原因")


def decisions(stats, cases):
    result = {}
    for kind, threshold in [("car", 0.02), ("diff", 0.005)]:
        key = kind + "/combined/"
        candidate = stats[key + "adaptive"]
        pair = candidate.get("paired")
        fixed = stats[key + "adaptive-fixed"].get("paired")
        subset = [
            r
            for r in cases
            if (r["kind"], r["scene"], r["method"]) == (kind, "combined", "adaptive")
        ]
        result[kind] = dict(
            eligible=pair is not None,
            practical=bool(pair and pair["mean"] <= -threshold),
            interval=bool(pair and pair["interval975"][1] < 0),
            completion=candidate["complete"] >= stats[key + "mpc"]["complete"],
            constraints=bool(
                pair
                and max(candidate["violation"], candidate["request_violation"]) <= 1e-8
            ),
            deadline=bool(
                pair
                and candidate["late"] <= candidate["steps"] * 0.01
                and all(float(r["cycle_ms99"]) <= 100 for r in subset)
            ),
            speed=bool(fixed and fixed["mean"] < 0),
        )
    return result


def regenerate(folder, plan, digest, only):
    folder = folder.resolve()
    if folder == ROOT or folder == RELEASE or RELEASE in folder.parents:
        raise ValueError("请使用独立输出目录")
    if only is not None and only not in plan["seeds"]:
        raise ValueError("种子不在冻结清单内")
    folder.mkdir(exist_ok=True, parents=True)
    if shutil.disk_usage(folder).free < 2 * 2**30:
        raise OSError("需要至少 2 GiB 空间")
    for seed, family in plan["seeds"].items():
        if only is not None and only != seed:
            continue
        if (folder / "STOP").exists():
            return
        subprocess.run(
            [
                sys.executable,
                "-B",
                "-m",
                "tracking.batch",
                folder / seed,
                "--family",
                family,
                "--seed",
                seed,
                "--batch",
                digest,
            ],
            check=True,
            cwd=ROOT,
        )
    if only is not None:
        return
    table = folder / "recomputed"
    table.mkdir()
    rows = list(scores(folder, plan, digest))
    with (table / "scores.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(
            stream, fieldnames=list(dict.fromkeys(k for r in rows for k in r))
        )
        writer.writeheader()
        writer.writerows(rows)
    shutil.copyfile(RELEASE / "plan.json", table / "plan.json")
    report(table, plan, False)


def report(folder, plan, compare=True):
    from tracking.analysis import reproduce
    import numpy as np

    stats = reproduce(folder)
    if compare:
        stored = json.loads((RELEASE / "tables.json").read_bytes())
        if stats.keys() != stored.keys():
            raise ValueError("组别不完整")
        with (RELEASE / "scores.csv").open(encoding="utf8", newline="") as stream:
            cases = list(csv.DictReader(stream))
        raw = (RELEASE / "inputs.json").read_bytes()
        if (
            hashlib.sha256(
                raw.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")
            ).hexdigest()
            != plan["input_manifest"]
        ):
            raise ValueError("输入清单摘要不符")
        inputs = json.loads(raw)
        if decisions(stats, cases) != json.loads(
            (RELEASE / "decision.json").read_bytes()
        ):
            raise ValueError("预注册判断不符")
        if len(cases) != plan["budget"]["trajectories"] or any(
            inputs["-".join(r[k] for k in ("seed", "kind", "scene"))] != r["input"]
            for r in cases
        ):
            raise ValueError("输入配对不符")
        for name, results in stats.items():
            for key, value in results.items():
                saved = stored[name][key]
                if isinstance(value, dict):
                    if saved.keys() != value.keys():
                        raise ValueError(key)
                    for k, v in value.items():
                        np.testing.assert_allclose(saved[k], v, atol=1e-12, rtol=1e-12)
                else:
                    np.testing.assert_allclose(value, saved, rtol=1e-12, atol=1e-12)
    print("分组数", len(stats), "轨迹数", sum(g["count"] for g in stats.values()))
    for platform in ["car", "diff"]:
        key = platform + "/combined/adaptive"
        print(key, stats[key].get("paired", "有失败，未计算配对区间"))


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--simulate", type=Path)
    group.add_argument("--raw", type=Path)
    parser.add_argument("--seed")
    args = parser.parse_args()
    plan, h = parse_plan()
    if args.simulate is None:
        if args.seed:
            parser.error("--seed 需要 --simulate")
        report(RELEASE, plan)
        if args.raw:
            validate_frames(args.raw, plan, h)
    else:
        regenerate(args.simulate, plan, h, args.seed)


if __name__ == "__main__":
    main()
