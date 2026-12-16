"""Rebuild the paired delay comparison from the published metrics."""
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

root = Path("results/control-v1")
data = json.loads((root / "metrics.json").read_bytes())
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
methods = ["pp", "stanley", "lqr", "mpc"]
for ax, delay in zip(axes, [0.2, 0.4], strict=True):
    for on, label, color in [(0, "Uncompensated", "#245477"), (1, "Queue prediction", "#c64c23")]:
        values = [data[f"{method}-{delay:.2f}-{on}-0"]["rmse_m"] for method in methods]
        bars = ax.bar(np.arange(4) + (on - 0.5) * .38, values, .38, label=label, color=color)
        ax.bar_label(bars, fmt="%.3f", fontsize=8, padding=3)
    ax.set_xticks(range(4), ["Pure Pursuit", "Stanley", "LQR", "MPC"])
    ax.set_title(f"{delay:.2f} s steering delay", loc="left")
    ax.set_ylabel("Rear-axle RMSE (m)")
    ax.margins(y=.2)
    ax.spines[["top","right"]].set_visible(False)
axes[1].legend(frameon=False, loc="upper left")
output = root / "paired.svg"
plt.rcParams["svg.hashsalt"] = "steering-v1"
fig.savefig(output, metadata={"Date": None})
output.write_text("\n".join(line.rstrip() for line in output.read_text().splitlines()) + "\n")
