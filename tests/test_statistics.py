import pytest
import numpy as np
from tracking.analysis import interval, comparison
from tracking.experiment import make_problem, methods, SCENES


def test_stratified():
    r = interval([1, 1, -2, -2], ["a", "a", "b", "b"])
    assert r["mean"] == -0.5 and r["interval975"] == [-0.5, -0.5]
    assert r["better"] == 2
    with pytest.raises(ValueError):
        interval([1, 2], ["a", "b"])
    with pytest.raises(ValueError):
        interval([1, np.nan], ["a", "a"])
    row = dict(kind="diff", scene="nominal", method="mpc", seed=301, family="bends")
    with pytest.raises(ValueError):
        comparison([row, row], {301: "bends"})
    with pytest.raises(ValueError):
        comparison([row], {301: "bends", 302: "bends"})


@pytest.mark.parametrize("kind", ["car", "diff"])
def test_interventions(kind):
    group = {c: make_problem(kind, c, 303, "bends") for c in SCENES}
    assert sum(len(methods(c)) for c in SCENES) == 63
    for p in group.values():
        np.testing.assert_equal(p.initial, group["nominal"].initial)
    for case in ["nominal", "delay", "gust", "geometry"]:
        np.testing.assert_equal(group[case].path, group["combined"].path)
    for case in ["reversal", "saturation"]:
        np.testing.assert_equal(group[case].path, group["hard"].path)
    np.testing.assert_equal(group["combined"].disturbances, group["hard"].disturbances)
    assert np.any(group["hard"].disturbances != group["reversal"].disturbances)
    assert group["geometry"].length_ratio == group["combined"].length_ratio
    assert group["delay"].delay == group["combined"].delay
