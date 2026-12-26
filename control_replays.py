"""Generate the demonstration matrix without using held-out results."""

import json
from dataclasses import asdict, replace
from itertools import product
from pathlib import Path
import sys
import time

from tracking.trial import PLATFORMS, FIELDS, development, track, summary


def generate(out):
    if out.exists():
        raise FileExistsError(out)
    runs = {}
    start = time.monotonic()
    for kind, w, n, percent, delay, label in product(
        ("car", "diff"), (1, 3), (6, 10), (0, 15), (0, 3), ("mpc", "adaptive")
    ):
        if time.monotonic() - start > 600:
            raise TimeoutError("demo budget")
        p = replace(
            development(kind, "combined", 301, horizon=n, weight=w),
            length_ratio=1 + percent / 100,
            delay=delay,
        )
        data, status = track(p, label)
        key = f"{kind}-{w}-{n}-{percent}-{delay}-{label}"
        stats = summary(p.cfg, data)
        runs[key] = dict(rows=data.tolist(), status=status, metrics=stats)
        print(key, stats["cross_rms"], stats["fallback"], flush=True)
    assert len(runs) == 64
    with out.open("x", encoding="utf8") as stream:
        json.dump(
            dict(
                version=1,
                source="96e108f / development 301 / combined",
                seed=301,
                dt=0.1,
                fields=FIELDS,
                models={k: asdict(v) for k, v in PLATFORMS.items()},
                runs=runs,
            ),
            stream,
            separators=(",", ":"),
            allow_nan=False,
        )


if __name__ == "__main__":
    generate(Path(sys.argv[1]))
