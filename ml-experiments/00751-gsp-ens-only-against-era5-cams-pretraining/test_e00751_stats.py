"""Tests of experiment 751's contrast arithmetic, verdict map, and ship rule."""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np
import pytest

HERE = Path(__file__).resolve().parent


def load_stats() -> ModuleType:
    """Import `e00751_stats` by path, so the test needs neither torch nor experiment 740."""
    spec = importlib.util.spec_from_file_location("e00751_stats", HERE / "e00751_stats.py")
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["e00751_stats"] = module
    spec.loader.exec_module(module)
    return module


stats = load_stats()


def blocks(*, full: list[float], loo: list[list[float]], counts: list[float]) -> Any:
    """Return `ArmBlocks` with the given block sums and no single-seed rows."""
    n_seeds = len(loo)
    return stats.ArmBlocks(
        months=[f"2026-{m + 1:02d}" for m in range(len(full))],
        counts=np.array(counts),
        full=np.array(full),
        leave_out=np.array(loo),
        single=np.zeros((n_seeds, len(full))),
        seeds=list(range(n_seeds)),
    )


def test_family_t_is_the_99_percent_quantile_on_7_degrees_of_freedom() -> None:
    """Eight blocks and 5 contrasts give t of 3.4995, the two-sided 99% quantile on 7 df."""
    assert stats.family_t(blocks=8) == pytest.approx(3.4995, abs=1e-4)
    assert stats.family_t(blocks=12) < stats.family_t(blocks=8) < stats.family_t(blocks=4)


def test_jackknife_variance_has_no_rescaling() -> None:
    """The variance of [1, 2, 3] is (2 / 3) times the sum of squared deviations, 2."""
    thetas = np.array([1.0, 2.0, 3.0])
    assert stats.jackknife_variance(thetas=thetas) == pytest.approx(4 / 3)


def test_identical_arms_have_a_zero_contrast_and_no_variance() -> None:
    """Two arms with the same sums differ by nothing, in the point and in both variances."""
    a = blocks(
        full=[10.0, 12.0, 11.0], loo=[[9.0, 11.0, 10.0], [10.0, 12.0, 11.0]], counts=[5, 5, 5]
    )
    result = stats.contrast(a=a, b=a, seed_variance="paired", t=2.0)
    assert result["point"] == 0
    assert result["variance_bootstrap"] == 0
    assert result["variance_seed_paired"] == 0
    assert result["half_width"] == 0


def test_point_and_independent_jackknife_are_hand_computable() -> None:
    """With constant per-row losses the point is their gap, and the jackknife adds both arms."""
    a = blocks(full=[20.0, 20.0], loo=[[19.0, 19.0], [21.0, 21.0]], counts=[10, 10])
    b = blocks(full=[10.0, 10.0], loo=[[10.0, 10.0], [10.0, 10.0]], counts=[10, 10])
    result = stats.contrast(a=a, b=b, seed_variance="independent", t=1.0, resamples=500)
    assert result["point"] == pytest.approx(1.0)
    # Arm a's leave-one-out means are 1.9 and 2.1 (a per-row loss of 2 plus or minus 0.1).
    assert result["variance_seed_independent"] == pytest.approx(0.5 * 2 * 0.1**2)
    assert result["variance_bootstrap"] == pytest.approx(0, abs=1e-12)
    assert result["half_width"] == pytest.approx(np.sqrt(0.01))


def test_the_paired_jackknife_cancels_a_shared_seed_effect() -> None:
    """Leaving the same seed out of both arms removes a seed effect that both arms share."""
    a = blocks(full=[20.0, 20.0], loo=[[19.0, 19.0], [21.0, 21.0]], counts=[10, 10])
    b = blocks(full=[10.0, 10.0], loo=[[9.0, 9.0], [11.0, 11.0]], counts=[10, 10])
    paired = stats.contrast(a=a, b=b, seed_variance="paired", t=1.0, resamples=500)
    independent = stats.contrast(a=a, b=b, seed_variance="independent", t=1.0, resamples=500)
    assert paired["variance_seed_paired"] == pytest.approx(0)
    assert independent["variance_seed_independent"] > 0
    assert paired["variance_seed"] == paired["variance_seed_paired"]


def test_contrast_refuses_arms_with_different_rows() -> None:
    """Arms that hold different row counts cannot be compared block by block."""
    a = blocks(full=[1.0, 1.0], loo=[[1.0, 1.0]], counts=[5, 5])
    b = blocks(full=[1.0, 1.0], loo=[[1.0, 1.0]], counts=[5, 6])
    with pytest.raises(ValueError, match="different blocks"):
        stats.contrast(a=a, b=b, seed_variance="paired", t=1.0)
    with pytest.raises(ValueError, match="seed_variance"):
        stats.contrast(a=a, b=a, seed_variance="other", t=1.0)


def interval(*, point: float, half: float) -> dict[str, float]:
    """Return a contrast record with the given point and half-width."""
    return {"point": point, "half_width": half, "lower": point - half, "upper": point + half}


@pytest.mark.parametrize(
    ("c1", "c3", "expected"),
    [
        (interval(point=0.1, half=0.05), interval(point=0.03, half=0.1), "supported"),
        (interval(point=0.1, half=0.05), interval(point=-0.03, half=0.1), "partly supported"),
        (interval(point=0.1, half=0.05), interval(point=0.0, half=0.1), "partly supported"),
        (interval(point=-0.1, half=0.05), interval(point=0.5, half=0.1), "refuted"),
        (interval(point=0.02, half=0.05), interval(point=0.5, half=0.1), "inconclusive"),
    ],
)
def test_verdict_map(*, c1: dict[str, float], c3: dict[str, float], expected: str) -> None:
    """The map reads C1's bounds and C3's point; a lower bound of exactly 0 is not above 0."""
    assert stats.hypothesis_verdict(c1=c1, c3=c3) == expected


def test_a_wide_interval_caps_the_verdict_at_inconclusive() -> None:
    """If C1's half-width exceeds 0.05, a supported verdict is reported as inconclusive."""
    c3 = interval(point=0.2, half=0.1)
    wide = stats.final_verdict(c1=interval(point=0.5, half=0.06), c3=c3)
    assert wide["mechanical"] == "supported"
    assert wide["screen"]
    assert wide["reported"] == "inconclusive"
    narrow = stats.final_verdict(c1=interval(point=0.5, half=0.05), c3=c3)
    assert not narrow["screen"]
    assert narrow["reported"] == "supported"


def test_the_prediction_fails_when_c1_lies_wholly_below_the_predicted_size() -> None:
    """The prediction fails if C1's upper bound is below +0.05."""
    c3 = interval(point=0.2, half=0.1)
    assert stats.final_verdict(c1=interval(point=0.0, half=0.04), c3=c3)["prediction_fails"]
    assert not stats.final_verdict(c1=interval(point=0.0, half=0.06), c3=c3)["prediction_fails"]


def test_ship_rule() -> None:
    """An arm ships only if its upper bound at series 28 and its point at series 27 pass."""
    good = interval(point=-0.05, half=0.02)
    bad = interval(point=0.01, half=0.02)
    series_27_ok = interval(point=-0.01, half=0.1)
    series_27_worse = interval(point=0.01, half=0.1)
    sums = {"O": 24.0, "R3L": 24.5, "R3": 25.0}
    both = stats.ship_rule(
        c5_28=good, c5_27=series_27_ok, c4_28=good, c4_27=series_27_ok, crps_sum=sums
    )
    assert both["ships"] == "O"
    only_r3l = stats.ship_rule(
        c5_28=bad, c5_27=series_27_ok, c4_28=good, c4_27=series_27_ok, crps_sum=sums
    )
    assert only_r3l["ships"] == "R3L"
    blocked = stats.ship_rule(
        c5_28=good, c5_27=series_27_worse, c4_28=bad, c4_27=series_27_ok, crps_sum=sums
    )
    assert blocked["ships"] == "R3"
    lower_r3l = stats.ship_rule(
        c5_28=good, c5_27=series_27_ok, c4_28=good, c4_27=series_27_ok,
        crps_sum={"O": 25.0, "R3L": 24.0, "R3": 26.0},
    )  # fmt: skip
    assert lower_r3l["ships"] == "R3L"


def test_an_arm_moves_when_its_interval_excludes_zero() -> None:
    """The climatological readout's "moves" is a 95% interval that excludes zero."""
    assert stats.moves(lower=0.01, upper=0.2)
    assert stats.moves(lower=-0.2, upper=-0.01)
    assert not stats.moves(lower=-0.01, upper=0.2)
