"""Generate paper tables from the complete released CSV and frame statistics."""

import csv
import json
from pathlib import Path
import sys

here = Path(__file__).resolve().parent
src = (
    Path(sys.argv[1])
    if len(sys.argv) > 1
    else here.parents[1] / "results" / "control-v2"
)
report = json.loads((src / "tables.json").read_bytes())
verdict = json.loads((src / "decision.json").read_bytes())
with (src / "scores.csv").open(encoding="utf8", newline="") as f:
    rows = list(csv.DictReader(f))
assert len(rows) == 5040 and len(report) == 126
if any(int(r["exit"]) for r in rows):
    raise SystemExit(
        "Numerical failure present. Review missing denominators before writing tables."
    )
models = {"car": "车辆", "diff": "差速"}
scenes = {
    "nominal": "正常",
    "geometry": "尺寸失配",
    "gust": "侧扰",
    "delay": "延迟",
    "saturation": "饱和",
    "combined": "常规组合",
    "hard": "超限组合",
    "reversal": "超限换向",
}
methods = {
    "pursuit": "纯追踪",
    "lqr": "LQR",
    "mpc": "MPC",
    "nmpc": "NMPC",
    "adaptive": "自适应",
    "gain_only": "仅增益",
    "position_only": "仅平移",
    "observer": "加性估计",
    "blind": "无推演 MPC",
    "blind_adaptive": "无推演自适应",
    "mpc-fixed": "等速 MPC",
    "adaptive-fixed": "等速自适应",
}


def group(m, s, a):
    return report["/".join((m, s, a))]


def table(name, fmt, head, body):
    lines = [
        r"\begin{center}\small",
        r"\begin{tabular}{" + fmt + r"}\toprule",
        head + r"\\\midrule",
    ]
    for row in body:
        lines.append(r"\midrule" if row is None else " & ".join(map(str, row)) + r"\\")
    lines.extend([r"\bottomrule\end{tabular}", r"\end{center}"])
    (here / (name + ".tex")).write_text("\n".join(lines) + "\n", encoding="utf8")


def combined():
    for m, label in models.items():
        if m == "diff":
            yield None
        for s in ["combined", "hard", "reversal"]:
            g = group(m, s, "adaptive")
            b = group(m, s, "mpc")
            p = g["paired"]
            yield [
                label,
                scenes[s],
                f"{1000 * b['cross_rms']:.1f}",
                f"{1000 * g['cross_rms']:.1f}",
                f"{1000 * p['mean']:+.1f}",
                "[" + ", ".join(f"{1000 * x:+.1f}" for x in p["interval975"]) + "]",
                p["better"],
                f"{b['complete']}/{g['complete']}",
            ]


def stress():
    for m, label in models.items():
        if m == "diff":
            yield None
        for s, condition in scenes.items():
            values = [group(m, s, a) for a in list(methods)[:5]]
            yield [
                label,
                condition,
                *[f"{1000 * g['cross_rms']:.1f}" for g in values],
                f"{values[-1]['cross_peak']:.3f}",
                f"{100 * values[-1]['saturation'] / values[-1]['steps']:.1f}",
            ]


def breakdown():
    for a, label in methods.items():
        if a in ("gain_only", "mpc-fixed"):
            yield None
        item = [label]
        for m in models:
            g = group(m, "combined", a)
            item += [
                f"{g['cross_rms'] * 1000:.1f}",
                f"{g['heading_rms'] * 1000:.1f}",
                f"{g['v_avg']:.3f}",
                g["complete"],
            ]
        yield item


def timing():
    for m, label in models.items():
        if m == "diff":
            yield None
        for a in list(methods)[:5]:
            g = group(m, "combined", a)
            solve = g["solve_pooled"]
            yield [
                label,
                methods[a],
                *([f"{x:.3f}" for x in solve[:3]] if solve else ["--"] * 3),
                *[f"{x:.3f}" for x in g["cycle_pooled"][:3]],
                g["late"],
                g["fallback"],
            ]


def fixed():
    for m, label in models.items():
        if m == "diff":
            yield None
        for s in ("combined", "hard", "reversal"):
            values = [
                group(m, s, a)
                for a in ("mpc", "adaptive", "mpc-fixed", "adaptive-fixed")
            ]
            pairs = [values[1]["paired"], values[3]["paired"]]
            yield [
                label,
                scenes[s],
                f"{values[1]['v_avg'] - values[0]['v_avg']:+.3f}",
                *[f"{p['mean'] * 1000:+.1f}" for p in pairs],
                *[
                    f"{values[1]['family_means'][k] * 1000:+.1f}"
                    for k in ("bends", "chirp")
                ],
                f"{pairs[0]['median'] * 1000:+.1f}",
            ]


def plot():
    lines = [r"\begin{center}\begin{tikzpicture}[x=1cm,y=1cm,font=\small]"]
    for j, (m, label) in enumerate(models.items()):
        points = {}
        for a in ["mpc", "adaptive"]:
            points[a] = {
                int(r["seed"]): float(r["cross_rms"]) * 1000
                for r in rows
                if r["scene"] == "combined" and r["method"] == a and r["kind"] == m
            }
        vals = [points["adaptive"][i] - points["mpc"][i] for i in range(5101, 5141)]
        assert len(vals) == 40
        limit = max(1, int(max(map(abs, vals)) // 10 + 1) * 10)
        lines.append(r"\begin{scope}[shift={(" + str(j * 7.7) + ",0)}]")
        lines.append(
            r"\node[anchor=west] at (0,2.05){" + label + r" \quad 配对差（mm）};"
        )
        for y in [-1, 0, 1]:
            level = 1.4 * y
            lines.append(
                r"\draw[quiet!40] (0," + str(level) + ") -- (6," + str(level) + ");"
            )
            lines.append(
                r"\node[anchor=east,font=\footnotesize] at (0,"
                + str(level)
                + "){"
                + str(y * limit)
                + "};"
            )
        for i, x in enumerate(vals):
            lines.append(
                r"\fill["
                + ("teal" if i % 2 == 0 else "rust")
                + "] ("
                + f"{0.075 + 0.15 * i:.3f},{1.4 * x / limit:.6f}"
                + ") circle (1.45pt);"
            )
        for i in [0, 9, 19, 29, 39]:
            lines.append(
                r"\node[font=\footnotesize] at ("
                + str(0.075 + 0.15 * i)
                + ",-1.75){"
                + str(5101 + i)
                + "};"
            )
        lines.append(r"\end{scope}")
    lines.append(r"\end{tikzpicture}\end{center}")
    (here / "pairs.tex").write_text("\n".join(lines) + "\n", encoding="utf8")


table(
    "paired",
    "llrrrrrr",
    r"底盘 & 工况 & 名义 & 更新 & 差值 & 97.5\% 区间 & 降低 & 完成",
    combined(),
)
table(
    "ablation",
    "lrrrrrrrr",
    "方法 & 车横 & 车角 & 车速 & 完成 & 差横 & 差角 & 差速 & 完成",
    breakdown(),
)
table(
    "matrix",
    "llrrrrrrr",
    r"底盘 & 工况 & 追踪 & LQR & MPC & NMPC & 更新 & 峰值 & 饱和",
    stress(),
)
table(
    "constant",
    "llrrrrrr",
    r"底盘 & 工况 & 速度差 & 变速差 & 等速差 & 交替弯 & 扫频 & 中位差",
    fixed(),
)
table(
    "cycles",
    "llrrrrrrrr",
    "底盘 & 方法 & 解 50 & 解 95 & 解 99 & 周 50 & 周 95 & 周 99 & 超期 & 回退",
    timing(),
)
plot()
for k, v in verdict.items():
    print(k, v)
