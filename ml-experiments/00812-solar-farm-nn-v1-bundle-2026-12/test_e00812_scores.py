# ruff: noqa: E402, D103
"""Tests of experiment 812's December scorer, on synthetic frames only (no data, no fit).

The tests that need experiment 807's code skip where its pinned checkout is missing. The output
folder is a scratch folder unless `E00812_DATA_DIR` is set.
"""

import atexit
import importlib
import json
import os
import shutil
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

HERE = Path(__file__).resolve().parent
if "E00812_DATA_DIR" not in os.environ:
    _scratch = tempfile.mkdtemp(prefix="e00812-test-")
    os.environ["E00812_DATA_DIR"] = _scratch
    atexit.register(shutil.rmtree, _scratch, ignore_errors=True)
for _name, _value in (
    ("NGED_S3_BUCKET_URL", "https://example.com"),
    ("NGED_S3_BUCKET_ACCESS_KEY", "dummy"),
    ("NGED_S3_BUCKET_SECRET", "dummy"),
):
    os.environ.setdefault(_name, _value)
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import e00812_calibrator_release as release
import e00812_common as common
import e00812_scores as scores
import numpy as np
import polars as pl

needs_807 = pytest.mark.skipif(
    not release.PINNED_807_DIR.exists(), reason="experiment 807's pinned checkout is missing"
)
RUN = datetime(2026, 11, 28, tzinfo=UTC)


def evidence(
    *,
    days: int = 13,
    farms: int = 6,
    inside: float = 90.0,
    above99: float = 1.0,
    below01: float = 1.0,
) -> scores.Evidence:
    return scores.Evidence(
        distinct_days=days,
        farms_with_power=farms,
        inside90=inside,
        above99=above99,
        below01=below01,
    )


@pytest.mark.parametrize(
    ("gates", "ev", "expected"),
    [
        (False, evidence(), "invalid"),
        (False, evidence(days=2), "invalid"),
        (True, evidence(days=9), "inconclusive"),
        (True, evidence(farms=3), "inconclusive"),
        (True, evidence(days=10, farms=4), "supported"),
        (True, evidence(inside=85.0), "supported"),
        (True, evidence(inside=95.0), "supported"),
        (True, evidence(above99=1.5, below01=1.5), "supported"),
        (True, evidence(inside=95.01), "partly supported"),
        (True, evidence(inside=97.0), "partly supported"),
        (True, evidence(inside=84.99), "not supported"),
        (True, evidence(above99=1.51), "not supported"),
        (True, evidence(below01=1.51), "not supported"),
        (True, evidence(inside=96.0, above99=1.6), "not supported"),
        (True, evidence(inside=97.01), "inconclusive (too wide)"),
        (True, evidence(inside=99.0, above99=0.0, below01=0.0), "inconclusive (too wide)"),
    ],
)
def test_verdict_covers_every_branch(gates: bool, ev: scores.Evidence, expected: str) -> None:
    assert scores.verdict(gates_passed=gates, evidence=ev) == expected


def test_every_verdict_name_is_reachable() -> None:
    reached = {
        scores.verdict(gates_passed=g, evidence=e)
        for g, e in (
            (False, evidence()),
            (True, evidence(days=1)),
            (True, evidence()),
            (True, evidence(inside=96.0)),
            (True, evidence(inside=50.0)),
            (True, evidence(inside=98.0)),
        )
    }
    assert reached == {
        "invalid",
        "inconclusive",
        "supported",
        "partly supported",
        "not supported",
        "inconclusive (too wide)",
    }


def test_bootstrap_on_a_tiny_frame() -> None:
    days = [datetime(2026, 12, d, tzinfo=UTC) for d in (1, 1, 2, 2, 3)]
    data: dict[str, object] = {"day": [d.date() for d in days]}
    for column in scores.METRICS:
        data[column] = [10.0] * 5
    data["inside90"] = [100.0, 100.0, 0.0, 0.0, 100.0]
    boot = scores.day_block_bootstrap(stats=pl.DataFrame(data), resamples=500, seed=1)
    assert boot.blocks == 3
    assert boot.intervals["crps"] == (10.0, 10.0)
    low, high = boot.intervals["inside90"]
    assert 0.0 <= low <= high <= 100.0
    assert high > low
    again = scores.day_block_bootstrap(stats=pl.DataFrame(data), resamples=500, seed=1)
    assert again == boot


def test_bootstrap_refuses_an_empty_frame() -> None:
    empty = pl.DataFrame({"day": [], **{c: [] for c in scores.METRICS}})
    with pytest.raises(ValueError, match="empty"):
        scores.day_block_bootstrap(stats=empty)


def test_labels_are_anonymous_stable_and_complete() -> None:
    ids = [3, 7, 9, 12, 15, 20]
    path = common.SCORE_DIR / "test_farm_order.json"
    first = scores.farm_labels(time_series_ids=ids, path=path)
    second = scores.farm_labels(time_series_ids=ids, path=path)
    assert first == second
    assert sorted(first.values()) == [f"Farm {i}" for i in range(1, 7)]
    stored = json.loads(path.read_text())
    assert sorted(stored["order"]) == ids


def test_labels_never_hold_a_farm_name() -> None:
    scores.check_labels(labels={1: "Farm 1", 2: "Farm 2"})
    for bad in ("Hill Farm Solar", "Farm Hill", "Farm 1 (A)", "A", "Farm 1 "):
        with pytest.raises(ValueError, match="farm labels"):
            scores.check_labels(labels={1: bad})
    with pytest.raises(ValueError, match="farm labels"):
        scores.check_labels(labels={1: "Farm 1", 2: "Farm 1"})


def test_labels_refuse_a_stored_order_for_other_farms() -> None:
    path = common.SCORE_DIR / "test_farm_order_other.json"
    scores.farm_labels(time_series_ids=[1, 2], path=path)
    with pytest.raises(ValueError, match="stored label order"):
        scores.farm_labels(time_series_ids=[1, 2, 3], path=path)


def test_label_file_is_refused_outside_the_experiment_folder() -> None:
    with pytest.raises(ValueError, match="refusing to write outside"):
        scores.farm_labels(time_series_ids=[1], path=common.EXPERIMENT_DIRS[807] / "labels.json")


QUANTILES = (
    "q01",
    "q02",
    "q05",
    "q10",
    "q20",
    "q35",
    "q50",
    "q65",
    "q80",
    "q90",
    "q95",
    "q98",
    "q99",
)


def a2_rows(*, times: list[datetime], run: datetime) -> pl.DataFrame:
    n = len(times)
    return pl.DataFrame(
        {
            "time_series_id": [1] * n,
            "init_time": [run] * n,
            "time": times,
            "new_mw": [10.0] * n,
            "mean_mw": [4.0] * n,
            **{q: [float(i)] * n for i, q in enumerate(QUANTILES)},
        },
        schema_overrides={"time_series_id": pl.Int8},
    )


def side_rows(*, times: list[datetime], run: datetime, elevation: list[float]) -> pl.DataFrame:
    n = len(times)
    return pl.DataFrame(
        {
            "time_series_id": [1] * n,
            "init_time": [run] * n,
            "time": times,
            **{c: [0.5] * n for c in scores.SPREAD_COLUMNS},
            "elevation_deg": elevation,
        },
        schema_overrides={"time_series_id": pl.Int8},
    )


def test_assemble_rows_needs_an_a2_row_for_every_daylight_half_hour() -> None:
    times = [datetime(2026, 12, 1, h, tzinfo=UTC) for h in (3, 12)]
    capacity = pl.DataFrame(
        {"time_series_id": [1], "cap_mw": [8.0]}, schema_overrides={"time_series_id": pl.Int8}
    )
    observed = pl.DataFrame(
        {"time_series_id": [1], "time": [times[1]], "actual": [0.3]},
        schema_overrides={"time_series_id": pl.Int8},
    )
    side = side_rows(times=times, run=RUN, elevation=[-20.0, 10.0])
    rows = scores.assemble_rows(
        a2=a2_rows(times=times[1:], run=RUN), side=side, capacity=capacity, observed=observed
    )
    assert rows["daylight"].to_list() == [False, True]
    assert rows["actual"].to_list() == [None, 0.3]
    assert rows["q50"].null_count() == 1
    with pytest.raises(ValueError, match="no release A2 forecast"):
        scores.assemble_rows(
            a2=a2_rows(times=times[:1], run=RUN), side=side, capacity=capacity, observed=observed
        )


def test_scoring_rows_keep_december_valid_times_of_the_chosen_runs_only() -> None:
    rows = pl.DataFrame(
        {
            "init_time": [
                datetime(2026, 11, 27, tzinfo=UTC),
                datetime(2026, 11, 28, tzinfo=UTC),
                datetime(2026, 11, 28, tzinfo=UTC),
                datetime(2026, 11, 28, tzinfo=UTC),
                datetime(2026, 11, 28, tzinfo=UTC),
            ],
            "time": [
                datetime(2026, 12, 1, 12, tzinfo=UTC),
                datetime(2026, 12, 1, 12, tzinfo=UTC),
                datetime(2026, 11, 30, 12, tzinfo=UTC),
                datetime(2026, 12, 2, 12, tzinfo=UTC),
                datetime(2026, 12, 3, 12, tzinfo=UTC),
            ],
            "daylight": [True, True, True, False, True],
            "actual": [0.1, 0.1, 0.1, 0.1, None],
        }
    )
    pre = scores.scoring_rows(rows=rows, first_run=scores.RUN_FIRST_PREREGISTERED)
    assert pre.height == 1
    both = scores.scoring_rows(rows=rows, first_run=scores.RUN_NOT_PREREGISTERED)
    assert both.height == 2


def test_lead_bands_cover_the_horizon_without_overlap() -> None:
    leads = [0.5, 24.0, 24.5, 72.0, 168.0, 168.5, 347.5, 400.0]
    out = pl.DataFrame({"lead_hours": leads}).select(band=scores.lead_band_expression())["band"]
    assert out.to_list() == [
        "0-24 h",
        "0-24 h",
        "24-72 h",
        "24-72 h",
        "72-168 h",
        "168-348 h",
        "168-348 h",
        "other",
    ]


def test_farms_with_power_counts_the_share_of_december_half_hours() -> None:
    first = scores.VALID_FIRST
    steps = [first + timedelta(minutes=30 * i) for i in range(10)]
    observed = pl.DataFrame(
        {
            "time_series_id": [1] * 10 + [2] * 4,
            "time": steps + steps[:4],
            "actual": [0.1] * 14,
        },
        schema_overrides={"time_series_id": pl.Int8},
    )
    table = scores.farms_with_power(observed=observed).sort("time_series_id")
    assert table["share"].to_list() == [1.0, 0.4]
    assert int(table.filter(pl.col("share") >= scores.MIN_POWER_SHARE).height) == 1


def test_leakage_checks_read_the_calibrator_summary() -> None:
    good = {
        "train_last_valid_time": "2026-10-01 00:00:00+00:00",
        "train_last_init_time": "2026-11-27 00:00:00+00:00",
        "stop_last_valid_time": "2026-11-29 23:30:00+00:00",
        "stop_last_init_time": "2026-11-27 00:00:00+00:00",
    }
    assert all(scores.leakage_checks(summary=good, seeds=5).values())
    bad = {**good, "stop_last_valid_time": "2026-12-02 00:00:00+00:00"}
    checks = scores.leakage_checks(summary=bad, seeds=5)
    assert not checks["stop_valid_before_cutoff"]
    assert not all(scores.leakage_checks(summary=good, seeds=4).values())


def test_gates_missing_count_as_failed() -> None:
    missing = common.DATA_DIR / "no_such_gates.json"
    assert not any(scores.read_gates(path=missing).values())
    partial = common.DATA_DIR / "partial_gates.json"
    release.write_json(payload={"refit_gate": True}, path=partial)
    gates = scores.read_gates(path=partial)
    assert gates["refit_gate"]
    assert not gates["fixture_gate"]
    assert set(gates) == set(scores.REQUIRED_GATES)


def test_backtest_table_holds_only_the_numbers_the_plan_quotes() -> None:
    table = scores.backtest_table()
    values = sorted(table["value"].to_list())
    assert values == sorted([92.6, 88.9, 89.0, 1.65, 89.7, 89.0, 90.5, 0.58, 7.1])
    assert all(table["source"].str.starts_with("Experiment 807"))


@needs_807
def test_attributes_taken_from_other_modules_exist() -> None:
    release.ensure_import_paths()
    wanted = {
        "e00788_decompose": ("observed_power",),
        "studies.pv_dataset": ("pv_sites",),
        "plotting.ocf_theme": (
            "BLACK_1",
            "BRAND_ORANGE",
            "DATA_BLUE",
            "DATA_PURPLE",
            "GREY_1",
            "GREY_3",
        ),
    }
    for name, attributes in wanted.items():
        module = importlib.import_module(name)
        missing = [a for a in attributes if not hasattr(module, a)]
        assert not missing, f"{name} lacks {missing}"


@needs_807
def test_row_statistics_use_experiment_807_definitions_on_two_rows() -> None:
    modules = release.load_807(need_torch=False)
    keys = {
        "time_series_id": [1, 1],
        "init_time": [RUN, RUN],
        "time": [datetime(2026, 12, 1, 12, tzinfo=UTC), datetime(2026, 12, 1, 12, 30, tzinfo=UTC)],
    }
    levels = np.array(
        [0.01, 0.02, 0.05, 0.10, 0.20, 0.35, 0.50, 0.65, 0.80, 0.90, 0.95, 0.98, 0.99]
    )
    served = pl.DataFrame(
        {
            **keys,
            "new_mw": [10.0, 10.0],
            "mean_mw": [5.0, 5.0],
            **{q: [10.0 * v, 10.0 * v] for q, v in zip(QUANTILES, levels, strict=True)},
        },
        schema_overrides={"time_series_id": pl.Int8},
    )
    rows = pl.DataFrame(
        {**keys, "cap_mw": [10.0, 10.0], "actual": [0.5, 0.995], "lead_hours": [12.5, 13.0]},
        schema_overrides={"time_series_id": pl.Int8},
    )
    stats = scores.row_statistics(rows=rows, served=served, modules=modules).sort("time")
    assert stats["inside90"].to_list() == [100.0, 0.0]
    assert stats["above99"].to_list() == [0.0, 1.0 * 100.0]
    assert stats["above95"].to_list() == [0.0, 100.0]
    assert stats["below01"].to_list() == [0.0, 0.0]
    assert stats["lead_band"].to_list() == ["0-24 h", "0-24 h"]
    assert stats["abs"][0] == pytest.approx(0.0)
    assert stats["gap"][0] == pytest.approx(0.0)
    assert (stats["crps"] > 0).all()
    assert stats["at_cap"].to_list() == [0.0, 0.0]


def forecast_frame() -> pl.DataFrame:
    hours = [0.5 * i for i in range(1, 700)]
    return pl.DataFrame(
        {
            "hours": hours,
            "q05": [1.0] * len(hours),
            "q50": [2.0] * len(hours),
            "q95": [3.0] * len(hours),
            "observed": [2.5 if i % 3 else None for i in range(len(hours))],
        }
    )


def test_forecast_figure_is_valid_and_carries_no_calendar_date() -> None:
    chart = scores.forecast_figure(data=forecast_frame(), label="Farm 1")
    spec = json.dumps(chart.to_dict())
    assert "Hours since the run started" in spec
    assert "2026-" not in spec
    assert '"aria": false' in spec


def test_key_chart_has_a_glyph_and_a_label_for_each_entry() -> None:
    glyphs = [
        scores.Glyph(kind="line", colour="#306BFF", label="Training loss"),
        scores.Glyph(kind="dashed", colour="#306BFF", label="Validation loss"),
        scores.Glyph(kind="dot", colour="#000000", label="Observed"),
        scores.Glyph(kind="diamond", colour="#FF4901", label="Stored epoch"),
        scores.Glyph(kind="swatch", colour="#FF4901", label="Band", opacity=0.25),
    ]
    spec = scores.key_chart(glyphs=glyphs).to_dict()
    text = json.dumps(spec)
    for label in ("Training loss", "Validation loss", "Observed", "Stored epoch", "Band"):
        assert label in text
    assert "[6, 4]" in json.dumps(spec, separators=(", ", ": "))


def audit_stats(*, farms: list[int], inside: dict[int, float], crps: float = 5.0) -> pl.DataFrame:
    """Return per-row statistics: one row per farm and day, on 12 days, with set inside90 values."""
    rows = [
        (farm, day)
        for farm in farms
        for day in (datetime(2026, 12, d, tzinfo=UTC) for d in range(1, 13))
    ]
    data: dict[str, list] = {
        "farm": [f for f, _ in rows],
        "day": [d.date() for _, d in rows],
    }
    for column in scores.METRICS:
        data[column] = [1.0] * len(rows)
    data["inside90"] = [inside[f] for f, _ in rows]
    data["above99"] = [0.5] * len(rows)
    data["below01"] = [0.5] * len(rows)
    data["crps"] = [crps] * len(rows)
    return pl.DataFrame(data)


def test_audit_triggers_state_which_fired_and_which_cannot_be_evaluated() -> None:
    stats = audit_stats(farms=[1, 2, 3], inside={1: 90.0, 2: 90.0, 3: 90.0})
    states = scores.audit_triggers(
        gates_passed=True, outcome="supported", prereg=stats, extra=stats, farms_with_power=6
    )
    assert len(states) == 7
    fired = [name for name, state in states.items() if state == "fired"]
    assert fired == []
    assert sum(state == "not evaluable here" for state in states.values()) == 3
    failed = scores.audit_triggers(
        gates_passed=False, outcome="invalid", prereg=stats, extra=stats, farms_with_power=6
    )
    assert failed["1. a control (gate or leakage check) fails"] == "fired"


def test_audit_trigger_three_fires_when_crps_and_the_median_error_disagree() -> None:
    stats = audit_stats(farms=[1, 2], inside={1: 90.0, 2: 90.0})
    worse_crps_better_median = stats.with_columns(
        crps=pl.col("crps") + 1.0, abs=pl.col("abs") - 0.5
    )
    states = scores.audit_triggers(
        gates_passed=True,
        outcome="supported",
        prereg=stats,
        extra=worse_crps_better_median,
        farms_with_power=6,
    )
    assert states["3. the CRPS and the median's error change in different directions"] == "fired"


def test_audit_trigger_four_fires_when_one_farm_flips_the_verdict() -> None:
    stats = audit_stats(farms=[1, 2, 3], inside={1: 99.0, 2: 85.0, 3: 85.0})
    pooled = scores.verdict(
        gates_passed=True,
        evidence=scores.Evidence(
            distinct_days=13, farms_with_power=6, inside90=89.7, above99=0.5, below01=0.5
        ),
    )
    states = scores.audit_triggers(
        gates_passed=True, outcome=pooled, prereg=stats, extra=stats, farms_with_power=6
    )
    # Without farm 1 the pooled inside90 is 85 (still supported), so no farm flips the verdict.
    assert states["4. leaving one farm out flips the verdict"] == "not fired"
    flipped = audit_stats(farms=[1, 2, 3], inside={1: 99.0, 2: 99.0, 3: 80.0})
    # Pooled 92.7 is supported; without farm 3 it is 99 (too wide).
    states = scores.audit_triggers(
        gates_passed=True, outcome="supported", prereg=flipped, extra=flipped, farms_with_power=6
    )
    assert states["4. leaving one farm out flips the verdict"] == "fired"


def test_a2_loss_path_picks_the_release_refit_not_the_gate_fit() -> None:
    folder = common.A2_DIR / "fits" / "test_loss_path"
    folder.mkdir(parents=True, exist_ok=True)
    gate = folder / "refit=2026-11-01_seed=9990.json"
    release_file = folder / "refit=2026-12-01_seed=9990.json"
    gate.write_text("{}")
    release_file.write_text("{}")
    assert scores.a2_loss_path(seed=9990) == release_file
    release_file.unlink()
    with pytest.raises(FileNotFoundError):
        scores.a2_loss_path(seed=9990)


def test_a_stored_invalid_check_does_not_block_a_rerun_but_a_valid_one_does() -> None:
    path = common.DATA_DIR / "blocks_rescoring_check.json"
    path.unlink(missing_ok=True)
    assert not scores.blocks_rescoring(path=path)
    release.write_json(payload={"verdict": "invalid"}, path=path)
    assert not scores.blocks_rescoring(path=path)
    for name in ("supported", "inconclusive", "not supported"):
        release.write_json(payload={"verdict": name}, path=path)
        assert scores.blocks_rescoring(path=path)
    release.write_json(payload={"verdict": "inconclusive", "no_december_rows": True}, path=path)
    assert not scores.blocks_rescoring(path=path)
    path.unlink()


def test_figure_two_picks_the_first_label_that_has_scored_rows() -> None:
    labels = {10: "Farm 2", 11: "Farm 1", 12: "Farm 3", 13: "Farm 10"}
    rows = pl.DataFrame({"time_series_id": [12, 10, 12]})
    assert scores.figure_farm(rows=rows, labels=labels) == (10, "Farm 2")
    assert scores.figure_farm(rows=pl.DataFrame({"time_series_id": [13]}), labels=labels) == (
        13,
        "Farm 10",
    )
    with pytest.raises(ValueError, match="no farm has a scored row"):
        scores.figure_farm(rows=pl.DataFrame({"time_series_id": [99]}), labels=labels)


def patch_main(*, monkeypatch: pytest.MonkeyPatch, gates_ok: bool, scored_rows: int) -> Path:
    """Replace everything `main` reads, so it runs on synthetic frames; return the check path."""
    check_path = common.DATA_DIR / "main_check_test.json"
    check_path.unlink(missing_ok=True)
    monkeypatch.setattr(scores, "CHECK_PATH", check_path)
    monkeypatch.setattr(
        scores,
        "parse_args",
        lambda: scores.argparse.Namespace(no_figures=True, again=False, a2_seed=310),
    )
    monkeypatch.setattr(release, "load_807", lambda: None)
    monkeypatch.setattr(release, "load_seed", lambda **_: None)
    monkeypatch.setattr(release, "log_time", lambda **_: None)
    monkeypatch.setattr(
        scores, "read_gates", lambda: dict.fromkeys(scores.REQUIRED_GATES, gates_ok)
    )
    monkeypatch.setattr(scores, "leakage_checks", lambda **_: {"ok": True})
    empty = pl.DataFrame({"time_series_id": [1]})
    monkeypatch.setattr(scores, "load_inputs", lambda **_: (empty, empty, empty, empty))
    monkeypatch.setattr(scores, "assemble_rows", lambda **_: empty)
    monkeypatch.setattr(scores, "calibrated_table", lambda **_: empty)
    monkeypatch.setattr(scores, "farm_labels", lambda **_: {1: "Farm 1"})
    monkeypatch.setattr(scores, "scoring_rows", lambda **_: empty)
    monkeypatch.setattr(
        scores,
        "row_statistics",
        lambda **_: pl.DataFrame({"day": []}) if scored_rows == 0 else pytest.fail("not used"),
    )
    monkeypatch.setattr(
        scores,
        "farms_with_power",
        lambda **_: pl.DataFrame({"time_series_id": [1], "share": [1.0]}),
    )
    return check_path


def test_no_december_rows_records_the_verdict_inconclusive(monkeypatch: pytest.MonkeyPatch) -> None:
    path = patch_main(monkeypatch=monkeypatch, gates_ok=True, scored_rows=0)
    scores.main()
    stored = json.loads(path.read_text())
    assert stored["verdict"] == "inconclusive"
    assert stored["evidence"]["distinct_days"] == 0
    assert stored["no_december_rows"]
    assert not scores.blocks_rescoring(path=path)


def test_a_failed_gate_stores_invalid_and_can_be_rerun(monkeypatch: pytest.MonkeyPatch) -> None:
    path = patch_main(monkeypatch=monkeypatch, gates_ok=False, scored_rows=0)
    with pytest.raises(SystemExit):
        scores.main()
    assert json.loads(path.read_text())["verdict"] == "invalid"
    assert not scores.blocks_rescoring(path=path)
    monkeypatch.setattr(scores, "read_gates", lambda: dict.fromkeys(scores.REQUIRED_GATES, True))
    scores.main()  # no --again needed: the stored check is invalid
    assert json.loads(path.read_text())["verdict"] == "inconclusive"
    scores.main()  # the stored check read no December row, so it does not block either
