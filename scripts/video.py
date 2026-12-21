"""将 41 号种子的实测横向误差曲线与三个种子的均值并列展示。"""

import csv
import json
from pathlib import Path
from statistics import mean
import cv2
import numpy as np
import sys

from PIL import Image, ImageDraw, ImageFont

root = Path("results/vehicle-v2")
data = json.loads((root / "summary.json").read_bytes())["records"]
fonts = {n: ImageFont.truetype("msyh.ttc", n) for n in [18, 21, 24, 30, 38]}
ink = "#eaf3f8"
muted = "#a6bccd"
colors = ["#6de8d0", "#ffbf73"]
fps = 20
cases = [
    (
        "normal",
        "正常工况",
        "两种预测都看向未来 16 步，非线性模型在此路径上的误差较小。",
    ),
    (
        "mismatch",
        "实际轴距增加 15%",
        "控制器仍按 2.7 m 预测。两组误差都增大，差距缩小到约 2.2 cm。",
    ),
    ("lag", "执行延迟 200 ms", "四步队列没有补偿。NMPC 的平均误差反而高出约 2.7 cm。"),
    (
        "gust",
        "持续一秒的侧向扰动",
        "第 3 至 4 秒沿世界纵轴叠加位移。结论仅限此仿真路径和三个种子。",
    ),
]
out = Path(sys.argv[1])
if out.exists():
    raise FileExistsError(out)
cv2.setNumThreads(1)
encoder = cv2.VideoWriter(str(out), cv2.VideoWriter_fourcc(*"VP80"), fps, (1280, 720))
if not encoder.isOpened():
    raise RuntimeError("编码器不可用")
for k, (case, title, caption) in enumerate(cases):
    base = Image.new("RGB", (1280, 720), "#0d1c2a")
    g = ImageDraw.Draw(base)

    def put(x, y, text, n=24, color=ink):
        g.text((x, y), text, font=fonts[n], fill=color)

    put(58, 38, "车辆路径跟踪    /    线性与非线性预测控制", 24, muted)
    put(1100, 38, f"0{k + 1}  /  04", 24, muted)
    put(58, 87, title, 38)
    put(620, 103, "恒速 7.5 m/s    ·    控制周期 50 ms    ·    转角上限 ±27°", 21)
    put(60, 174, "种子 41    /    后轴横向误差（m）", 21, muted)
    put(865, 174, "三个种子的平均 RMSE", 21, muted)
    for tick in range(-2, 3):
        y = 375 - tick * 68
        g.line((118, y, 809, y), fill="#557085" if not tick else "#263f53", width=2)
        put(58, y - 13, f"{tick * 0.3:.1f}", 18, muted)
    for tick in range(0, 65, 16):
        put(109 + tick * 10.8, 530, str(8 + tick), 18, muted)
    put(362, 565, "参考弧长（m）", 18, muted)
    traces = []
    for j, method in enumerate(["mpc", "nmpc"]):
        rmse = mean(data[f"{case}-{seed}-{method}"]["rmse"] for seed in (41, 42, 43))
        put(866, 240 + j * 132, method.upper(), 24, colors[j])
        put(866, 277 + j * 132, f"{rmse:.3f} m", 38)
        with (root / f"{case}-41-{method}.csv").open() as f:
            trace = [
                (
                    118 + (float(r["arc"]) - 8) * 10.8,
                    375 - float(r["lateral"]) * 68 / 0.3,
                )
                for r in csv.DictReader(f)
                if 8 <= float(r["arc"]) <= 72
            ]
        traces.append(trace)
    put(865, 530, "来源  vehicle-v2   /   运动学仿真", 18, muted)
    put(58, 616, caption, 24)
    for i in range(9 * fps):
        frame = base.copy()
        draw = ImageDraw.Draw(frame)
        for trace, color in zip(traces, colors):
            section = [pt for pt in trace if pt[0] <= 128 + 692 * i / (7 * fps)]
            if section:
                draw.line(section, fill=color, width=4)
                x, y = section[-1]
                draw.ellipse((x - 6, y - 6, x + 6, y + 6), fill=color)
        draw.line(
            (0, 710, 1280 * (k + i / (9 * fps)) / 4, 710), fill=colors[0], width=6
        )
        encoder.write(cv2.cvtColor(np.asarray(frame), cv2.COLOR_RGB2BGR))
encoder.release()
