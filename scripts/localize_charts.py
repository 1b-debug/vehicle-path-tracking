"""替换旧版 Matplotlib SVG 的文本组，保留曲线、坐标、字形定义和旧实验源码。"""

import re
from pathlib import Path

LABELS = {
    "nominal: paths": "常规弯道轨迹",
    "tight_fast: paths": "高速急弯轨迹",
    "Reference arc length (m)": "参考弧长 (m)",
    "Reference": "参考线",
    "Rear axle error": "后轴误差",
    "Signed error (m)": "有符号误差 (m)",
    "Applied steering": "执行转角",
    "Time (s)": "时间 (s)",
    "Steering (deg)": "转角 (°)",
    "Steer (deg)": "转角 (°)",
    "Error (m)": "误差 (m)",
    "Applied steer (deg)": "执行转角 (°)",
    "Rear-axle error (m)": "后轴误差 (m)",
    "Rear-axle RMSE (m)": "后轴 RMSE (m)",
    "Constant speed": "恒速",
    "Curvature plan": "曲率规划",
    "Curvature speed cap": "曲率限速",
    "Speed (m/s)": "车速 (m/s)",
    "Curvature (1/m)": "曲率 (1/m)",
    "Uncompensated": "未补偿",
    "Queue prediction": "队列预测",
    "s steering delay": "s 转向延迟",
    "s delay · applied steering": "s 延迟 · 执行转角",
    "s delay · lateral error": "s 延迟 · 横向误差",
    "high curvature": "急弯",
    "low curvature": "缓弯",
}


def localize(match):
    original, transform, scale, body = match.groups()
    label = original
    for source, target in LABELS.items():
        label = label.replace(source, target)
    if label == original:
        return match[0]
    definitions = "".join(re.findall(r"<defs>.*?</defs>", body, re.S))
    return f'{definitions}<text transform="{transform.strip()}" font-size="{float(scale) * 96:.2f}" font-family="Microsoft YaHei, Noto Sans CJK SC, sans-serif">{label}</text>'


if __name__ == "__main__":
    pattern = r'<!-- ([^<>]+) -->\s*<g transform="([^"]*?)scale\(([\d.]+) -[\d.]+\)">(.*?)</g>'
    for name in (
        "comparison.svg",
        "matrix/delay.svg",
        "matrix/matrix.svg",
        "control-v1/paired.svg",
        "speed-plan/comparison.svg",
    ):
        path = Path("results") / name
        svg = path.read_text(encoding="utf8")
        translated = re.sub(pattern, localize, svg, flags=re.S)
        if translated != svg:
            path.write_text(translated, encoding="utf8", newline="\n")
