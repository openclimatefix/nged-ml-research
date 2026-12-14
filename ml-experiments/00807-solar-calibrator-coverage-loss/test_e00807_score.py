"""Tests of experiment 807's verdict code, selection rule, and CPU projection."""

import e00807_checks as checks
import e00807_common as paths
import e00807_score as score
import pytest


@pytest.mark.parametrize(("name", "inputs", "expected"), checks.verdict_cases())
def test_candidate_rows(name: str, inputs: dict, expected: str) -> None:
    """Each constructed case reaches the row the plan registers."""
    assert score.candidate_row(inp=inputs)["row"] == expected, name


def test_decide_invalid_and_control_failure() -> None:
    """Rows a and b take priority over any candidate's row."""
    inputs = {"Vcov": checks.verdict_input()}
    assert score.decide(inputs=inputs, controls_ok=True, invalid=True)["row"] == "a"
    assert score.decide(inputs=inputs, controls_ok=False, invalid=False)["row"] == "b"
    assert score.decide(inputs=inputs, controls_ok=True, invalid=False)["row"] == "d"


def test_decide_picks_best_row_and_claim() -> None:
    """The best candidate has the best row, and a failed Vcov beside a passing arm gives a claim."""
    inputs = {
        "Vcov": checks.verdict_input(inside90=96.0, inside90_nm=96.0),
        "Vrecent": checks.verdict_input(inside90=91.0, crps_point=7.2),
    }
    out = score.decide(inputs=inputs, controls_ok=True, invalid=False)
    assert out["best_candidate"] == "Vrecent"
    assert "Vrecent" in out["cause_claim"]


def test_cloud_verdict() -> None:
    """Supported, small gain, refuted, and inconclusive follow the 99.4% interval and the margin."""
    placebo = 7.0
    margin = paths.MARGIN_SHARE * placebo
    supported = score.cloud_verdict(
        contrast={"point": -0.2, "interval": [-0.3, -0.1]}, crps_placebo=placebo, months_scored=3
    )
    assert supported["verdict"] == "supported"
    small = score.cloud_verdict(
        contrast={"point": -margin / 2, "interval": [-margin, -0.001]},
        crps_placebo=placebo,
        months_scored=3,
    )
    assert small["verdict"] == "small gain"
    refuted = score.cloud_verdict(
        contrast={"point": 0.2, "interval": [margin + 0.01, 0.3]},
        crps_placebo=placebo,
        months_scored=3,
    )
    assert refuted["verdict"] == "refuted"
    unclear = score.cloud_verdict(
        contrast={"point": 0.0, "interval": [-0.1, 0.1]}, crps_placebo=placebo, months_scored=3
    )
    assert unclear["verdict"] == "inconclusive"
    assert (
        score.cloud_verdict(contrast={}, crps_placebo=placebo, months_scored=0)["verdict"]
        == "inconclusive"
    )


def test_select_rule() -> None:
    """The form nearest 90% among eligible forms wins; with none eligible the lowest CRPS wins."""
    table = {
        "F1a": {"crps_minus_cmed": 0.01, "inside90_mean_clamps": 88.0, "crps": 7.1},
        "F2": {"crps_minus_cmed": 0.04, "inside90_mean_clamps": 90.5, "crps": 7.2},
        "F3": {"crps_minus_cmed": 0.20, "inside90_mean_clamps": 90.0, "crps": 7.4},
    }
    out = score.select_rule(table=table)
    assert out["form"] == "F2"
    assert out["eligible"] == ["F1a", "F2"]
    none = score.select_rule(table={f: {**v, "crps_minus_cmed": 1.0} for f, v in table.items()})
    assert none["no_form_eligible"]
    assert none["form"] == "F1a"


def test_project_cpu_hours() -> None:
    """Projection scales the logged seconds per fit to the planned fit count."""
    out = checks.project_cpu_hours(
        jobs=[("fit Cmed 2025-09", 3600.0)], other_seconds=0.0, fits_total=10
    )
    done = paths.ARMS["Cmed"].seeds
    assert out["fits_done"] == float(done)
    assert out["seconds_per_fit"] == pytest.approx(3600.0 / done)
    assert out["projected_cpu_process_hours"] == pytest.approx(10 * 3600.0 / done / 3600.0)
