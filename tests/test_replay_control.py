"""Decision edges, mixed outcomes, and interruption before the next block."""

import pytest

import replay_control as replay


def test_matching_independent_orders():
    rows = [
        dict(seed=5101, kind=m, scene=s, method="mpc")
        for m in ("car", "diff")
        for s in ("nominal", "gust")
    ]
    saved = [dict(rows[i], seed="5101", offset=i) for i in (0, 2, 1, 3)]
    assert [r["offset"] for _, r in replay.match_rows(rows, saved)] == [0, 1, 2, 3]
    for original, table in [
        (rows, saved[1:]),
        (rows[1:], saved),
        (rows, saved + saved),
        (rows + rows, saved),
    ]:
        with pytest.raises(ValueError):
            list(replay.match_rows(original, table))


def example():
    stats, rows = {}, []
    for kind, threshold in (("car", 0.02), ("diff", 0.005)):
        k = kind + "/combined/"
        stats[k + "adaptive"] = dict(
            paired=dict(mean=-threshold, interval975=[-0.08, -0.001]),
            complete=37,
            violation=1e-8,
            request_violation=1e-8,
            late=40,
            steps=4000,
        )
        stats[k + "mpc"] = dict(complete=37)
        stats[k + "adaptive-fixed"] = dict(paired=dict(mean=-0.001))
        rows.extend(
            dict(kind=kind, scene="combined", method="adaptive", cycle_ms99=100)
            for _ in range(40)
        )
    return stats, rows


def test_at_thresholds():
    stats, rows = example()
    assert all(all(v.values()) for v in replay.decisions(stats, rows).values())


@pytest.mark.parametrize(
    "field,value,gate",
    [
        ("late", 41, "deadline"),
        ("complete", 36, "completion"),
        ("request_violation", 1.01e-8, "constraints"),
        ("violation", 1.01e-8, "constraints"),
        ("mean", -0.019, "practical"),
        ("interval975", [-0.08, 0], "interval"),
        ("cycle_ms99", 100.01, "deadline"),
    ],
)
def test_gate_is_specific(field, value, gate):
    stats, rows = example()
    group = stats["car/combined/adaptive"]
    if field in group["paired"]:
        group["paired"][field] = value
    elif field == "cycle_ms99":
        rows[39][field] = value
    else:
        group[field] = value
    check = replay.decisions(stats, rows)
    assert all(check["diff"].values())
    assert {k for k, v in check["car"].items() if not v} == {gate}


def test_unsupported_or_confounded():
    stats, rows = example()
    del stats["car/combined/adaptive"]["paired"]
    stats["diff/combined/adaptive-fixed"]["paired"]["mean"] = 0
    result = replay.decisions(stats, rows)
    assert not any(result["car"][k] for k in ("eligible", "interval", "practical"))
    assert result["diff"]["eligible"] and not result["diff"]["speed"]


def test_no_work_on_stop_or_bad_seed(tmp_path, monkeypatch):
    monkeypatch.setattr(
        replay.subprocess, "run", lambda *a, **kw: pytest.fail("unexpected launch")
    )
    monkeypatch.setattr(
        replay.shutil, "disk_usage", lambda *a: type("Usage", (), dict(free=5 * 2**30))
    )
    plan = {"seeds": {"5101": "bends"}}
    (tmp_path / "STOP").touch()
    replay.regenerate(tmp_path, plan, "hash", None)
    with pytest.raises(ValueError):
        replay.regenerate(tmp_path, plan, "hash", "301")
    with pytest.raises(ValueError):
        replay.regenerate(replay.RELEASE / "rerun", plan, "hash", None)
