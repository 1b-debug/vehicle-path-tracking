"""One resumable, single-thread block. An interrupted trial never becomes a receipt."""

import argparse
import hashlib
import json
import os
import random
import shutil
import time
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy
import osqp

from .experiment import SCENES, completed, digest, make_problem, matched, methods
from .trial import FIELDS, summary, track

ROOT = Path(__file__).resolve().parent


def utc():
    return datetime.now(timezone.utc).isoformat()


def signature():
    files = [
        ROOT / name
        for name in ("batch.py", "experiment.py", "models.py", "policy.py", "trial.py")
    ]
    return {
        f.name: hashlib.sha256(f.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
        for f in files
    }


def arrays_hash(data, status):
    return hashlib.sha256(
        data.astype("<f8").tobytes() + json.dumps(status.tolist()).encode()
    ).hexdigest()


def read_trial(path, expected):
    with np.load(path, allow_pickle=False) as f:
        data, status, meta = f["data"], f["status"], json.loads(str(f["receipt"]))
    if any(meta.get(k) != v for k, v in expected.items()):
        raise ValueError("foreign result " + path.name)
    if (
        meta["hash"] != arrays_hash(data, status)
        or len(status) != len(data)
        or meta["fields"] != FIELDS
    ):
        raise ValueError("damaged result " + path.name)
    return data, status, meta


def sequence(seed, kind, scene):
    order = list(methods(scene))
    random.Random(f"{seed}-{kind}-{scene}").shuffle(order)
    return order


def run_block(
    folder,
    seed,
    family,
    limit=None,
    scenes=SCENES,
    kinds=("car", "diff"),
    batch="example",
    ceiling=480,
):
    start = time.monotonic()
    folder = Path(folder)
    folder.mkdir(exist_ok=True, parents=True)
    source = signature()
    counts = {"new": 0, "reused": 0, "failed": 0}
    base = {
        "source": source,
        "batch": batch,
        "family": family,
        "seed": seed,
        "versions": [np.__version__, scipy.__version__, osqp.__version__],
    }
    for scene in scenes:
        for kind in kinds:
            shared = make_problem(kind, scene, seed, family)
            for rank, label in enumerate(sequence(seed, kind, scene)):
                key = f"{kind}-{scene}-{label}"
                path = folder / (key + ".npz")
                p, method = matched(shared, label)
                expected = dict(
                    base,
                    kind=kind,
                    scene=scene,
                    method=label,
                    input=digest(p),
                    rank=rank,
                )
                if path.exists():
                    _, _, record = read_trial(path, expected)
                    counts["reused"] += 1
                else:
                    if time.monotonic() - start > ceiling:
                        raise TimeoutError("block budget exceeded")
                    tmp = folder / (key + f".{os.getpid()}.{time.time_ns()}.partial")
                    record = dict(expected, started=utc(), fields=FIELDS)
                    t = time.perf_counter()
                    cpu = time.process_time()
                    try:
                        data, status = track(p, method)
                        stats = summary(p.cfg, data)
                        record.update(
                            metrics=stats, complete=completed(p.cfg, stats), exit=0
                        )
                    except (ArithmeticError, TimeoutError) as exc:
                        data = np.empty((0, len(FIELDS)))
                        status = []
                        record.update(
                            error=type(exc).__name__ + " " + str(exc),
                            complete=False,
                            exit=1,
                        )
                    record.update(
                        end=utc(),
                        elapsed=time.perf_counter() - t,
                        cpu=time.process_time() - cpu,
                    )
                    status = np.array(status, dtype=str)
                    record["hash"] = arrays_hash(data, status)
                    with tmp.open("xb") as f:
                        np.savez_compressed(
                            f,
                            data=data,
                            status=status,
                            receipt=json.dumps(record, allow_nan=False),
                        )
                        f.flush()
                        os.fsync(f.fileno())
                    if path.exists():
                        raise FileExistsError(path)
                    tmp.rename(path)
                    counts["new"] += 1
                    print(
                        key,
                        record["exit"],
                        record["complete"],
                        round(record["elapsed"], 3),
                        flush=True,
                    )
                counts["failed"] += record["exit"]
                if counts["failed"] >= 3:
                    raise RuntimeError("three solver or numeric failures in one block")
                if limit is not None and counts["new"] >= limit:
                    raise InterruptedError("requested test interruption")
    return counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("folder", type=Path)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--family", choices=["bends", "chirp"], required=True)
    parser.add_argument("--batch", default="example")
    parser.add_argument("--mini", action="store_true")
    parser.add_argument("--interrupt", type=int)
    args = parser.parse_args()
    args.folder.mkdir(parents=True, exist_ok=True)
    if shutil.disk_usage(args.folder).free < 200 * 2**20:
        raise OSError("free space")
    params = dict(scenes=("nominal",), kinds=("car",)) if args.mini else {}
    lock = args.folder / "active.lock"
    with lock.open("x") as stream:
        stream.write(json.dumps(dict(pid=os.getpid(), utc=utc())))
    try:
        print(
            run_block(
                args.folder,
                args.seed,
                args.family,
                limit=args.interrupt,
                batch=args.batch,
                **params,
            )
        )
    finally:
        lock.unlink()


if __name__ == "__main__":
    main()
