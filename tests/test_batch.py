import json

import numpy as np
import pytest

from tracking.batch import run_block, read_trial, sequence
from tracking.experiment import make_problem, digest, matched, methods, SCENES
from tracking.models import wrap
from tracking.policy import Policy
from tracking.trial import plant


@pytest.mark.parametrize("kind", ["car", "diff"])
def test_input_pairs_and_excitation(kind):
    for family in ("bends", "chirp"):
        p = make_problem(kind, "combined", 302, family)
        q = make_problem(kind, "nominal", 302, family)
        np.testing.assert_equal(p.path, q.path)
        assert p.delay > 0 and p.length_ratio > 1
        assert digest(p) != digest(q)
        for label in methods("combined"):
            assert digest(matched(p, label)[0]) == digest(p)
        for case in SCENES:
            assert set(sequence(302, kind, case)) == set(methods(case))
    assert (
        len(
            {
                digest(make_problem(kind, "combined", i, f))
                for i in (301, 302)
                for f in ("bends", "chirp")
            }
        )
        == 4
    )


def test_interrupt_resume_and_tampering(tmp_path):
    args = dict(
        folder=tmp_path, seed=302, family="bends", scenes=("nominal",), kinds=("diff",)
    )
    with pytest.raises(InterruptedError):
        run_block(**args, limit=2)
    keep = {p: p.read_bytes() for p in tmp_path.glob("*.npz")}
    assert len(keep) == 2
    assert run_block(**args) == {"new": 3, "reused": 2, "failed": 0}
    assert all(p.read_bytes() == b for p, b in keep.items())
    assert run_block(**args) == {"new": 0, "reused": 5, "failed": 0}
    with pytest.raises(ValueError, match="foreign"):
        run_block(**args, batch="foreign")
    first = next(iter(keep))
    data, status, meta = read_trial(first, {})
    data[1, 1] += 1
    np.savez_compressed(first, data=data, status=status, receipt=json.dumps(meta))
    with pytest.raises(ValueError, match="damaged"):
        run_block(**args)


@pytest.mark.parametrize("kind", ["car", "diff"])
def test_turn_reversal_crossing_branch_and_extra_yaw(kind):
    p = make_problem(kind, "nominal", 302, "bends")
    cfg = p.cfg
    controller = Policy(cfg, "adaptive")

    def observe(x, u):
        controller.decide(x, u, [], p.path[:11], p.feed[:10], 2.0)

    q = np.array([0.0, 0.0, np.pi - 0.001])
    u = np.array([p.feed[0, 0], 0.0])
    observe(q, u)
    for second in [1e-6, 0.2, -0.2, 0.0]:
        u[1] = second
        last = controller.gain
        nxt = plant(cfg, q, u, 1.15, np.zeros(3))
        omega = wrap(nxt[2] - q[2]) * 1.15 / cfg.dt
        if second == 0.2:
            assert q[2] > 0 > nxt[2]
        observe(nxt, u)
        truth = last + 0.4 * (1 / 1.15 - last) if abs(omega) > 0.02 else last
        assert abs(controller.gain - truth) < 1e-12
        q = nxt
    u[1] = 0.2
    last = controller.gain
    nxt = plant(cfg, q, u, 1.15, np.array([0.0, 0.0, 0.25]))
    observe(nxt, u)
    assert (
        controller.gain > last
    )  # additive yaw violates the gain-only identification model
