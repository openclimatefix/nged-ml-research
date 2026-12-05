# ruff: noqa: E402, D103, PT018
"""Experiment 763: guard tests for the capacity arms (CPU).

The tests run on the CPU and read no stored forecast and fit nothing. A test that needs `torch`
skips where it is absent (CI has none). They cover the capacity lookup and its origin-time rule,
the per-fold standardisers (pre-cut-off origins only), the Ta line, the review markers, the
GPU-hours accountant, the scorer's guards and arithmetic, the model's equality with arm R at the
start of stage 2 (torch), the strict load of stage 1 (torch), the auxiliary loss (torch), the
gradients and optimiser groups of the capacity vectors (torch), the exact zero of arm Ca0's
vectors (torch), and that every attribute taken from another module exists.
"""

import ast
import importlib
import json
import shutil
import sys
import uuid
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

HERE = Path(__file__).resolve().parent
# pytest leaves the experiment folders off `sys.path`: add this folder and every earlier one.
for _folder in [HERE, *sorted(HERE.parent.glob("0*/"))]:
    if str(_folder) not in sys.path:
        sys.path.append(str(_folder))

import e00763_capacity as cap
import e00763_common as common
import numpy as np
import polars as pl
import pytest

REPO: Final[Path] = HERE.parents[1]
STEP_DAY: Final[datetime] = datetime(2025, 1, 30, tzinfo=UTC)
N_B1: Final[int] = 5
N_PRIMARIES: Final[int] = 2
N_KNOTS: Final[int] = 4
N_ROWS: Final[int] = 12
N_GRID: Final[int] = 50


# --- helpers -------------------------------------------------------------------------------------


@pytest.fixture(autouse=True)
def no_smoke_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test without the smoke variables, which `run_fits.sh --smoke` exports."""
    monkeypatch.delenv(common.SMOKE_ENV, raising=False)
    monkeypatch.delenv(common.ROOT_ENV, raising=False)


@pytest.fixture
def scratch() -> Generator[Path]:
    """A folder under the repository's `.claude/scratch`, removed afterwards."""
    folder = REPO / ".claude" / "scratch" / "e763_tests" / uuid.uuid4().hex
    folder.mkdir(parents=True)
    yield folder
    shutil.rmtree(folder, ignore_errors=True)


def make_table(*, steps: list[tuple[datetime, float]], base: float = 100.0) -> cap.SeriesTable:
    """Return a half-hourly table from 2021-09-01 to 2026-12-31 with capacity steps at dates.

    A half-hour whose start is at or after a step's date holds the stepped capacity.
    """
    start = cap.us_of(moment=datetime(2021, 9, 1, tzinfo=UTC))
    stop = cap.us_of(moment=datetime(2026, 12, 31, tzinfo=UTC))
    starts = np.arange(start, stop, common.STEP_US, dtype=np.int64)
    values = np.full(len(starts), base)
    for date, size in steps:
        values = values + np.where(starts >= cap.us_of(moment=date), size, 0.0)
    return cap.SeriesTable(end_us=starts + common.STEP_US, value=values)


def make_lookup(*, late_step: bool = True) -> cap.CapacityLookup:
    """Return a lookup of two series with steps in 2023, 2025, and (optionally) 2026-03."""
    steps = [
        (datetime(2023, 3, 31, tzinfo=UTC), 40.0),
        (STEP_DAY, 70.0),
    ]
    if late_step:
        steps.append((datetime(2026, 3, 15, tzinfo=UTC), 55.0))
    return cap.CapacityLookup(
        tables={28: make_table(steps=steps), 27: make_table(steps=steps[:1], base=200.0)}
    )


def idx_of(*, moment: datetime) -> int:
    """Return the grid index of a UTC instant."""
    return (cap.us_of(moment=moment) - common.GRID_START_US) // common.STEP_US


# --- the lookup ----------------------------------------------------------------------------------


def test_lookup_reads_the_half_hour_that_ended_by_the_origin() -> None:
    table = make_table(steps=[(STEP_DAY, 70.0)])
    at = lambda moment: cap.lookup_at(  # noqa: E731
        table=table, at_us=np.array([cap.us_of(moment=moment)])
    )[0][0]
    assert at(STEP_DAY) == 100.0  # the half-hour 00:00 to 00:30 has not ended at 00:00
    assert at(STEP_DAY + timedelta(minutes=30)) == 170.0
    assert at(STEP_DAY - timedelta(minutes=30)) == 100.0


def test_lookup_never_reads_past_the_origin() -> None:
    table = make_table(steps=[(STEP_DAY, 70.0)])
    origins = cap.origin_us_of(
        origin_idx=np.arange(idx_of(moment=STEP_DAY) - 400, idx_of(moment=STEP_DAY) + 400)
    )
    value, _ = cap.lookup_at(table=table, at_us=origins)
    index = np.searchsorted(table.end_us, origins, side="right") - 1
    assert (table.end_us[index] <= origins).all()
    assert (table.end_us[index + 1] > origins).all()
    perturbed = cap.SeriesTable(
        end_us=table.end_us,
        value=np.where(table.end_us[:, None].ravel() > origins.max(), -1.0, table.value),
    )
    again, _ = cap.lookup_at(table=perturbed, at_us=origins)
    assert np.array_equal(value, again), "a value after the last origin changed a lookup"


def test_lookup_matches_the_independent_loop() -> None:
    table = make_table(steps=[(STEP_DAY, 70.0)])
    rng = np.random.default_rng(1)
    origins = rng.integers(
        cap.us_of(moment=datetime(2022, 1, 1, tzinfo=UTC)),
        cap.us_of(moment=datetime(2026, 6, 1, tzinfo=UTC)),
        size=200,
    )
    value, _ = cap.lookup_at(table=table, at_us=origins)
    expected = [cap.lookup_loop(table=table, at_us=int(o)) for o in origins]
    assert np.array_equal(value, np.array(expected))


def test_lookup_holds_the_last_value_and_flags_it() -> None:
    table = make_table(steps=[])
    after = np.array([table.end_us[-1], table.end_us[-1] + 10 * common.STEP_US])
    value, held = cap.lookup_at(table=table, at_us=after)
    assert (value == table.value[-1]).all()
    assert held.tolist() == [False, True]


def test_lookup_refuses_an_origin_before_the_first_half_hour() -> None:
    table = make_table(steps=[])
    with pytest.raises(ValueError, match="before the first"):
        cap.lookup_at(table=table, at_us=np.array([table.end_us[0] - 1]))


def test_rows_read_their_own_primary_and_origin_not_the_valid_time() -> None:
    lookup = make_lookup()
    origin = idx_of(moment=STEP_DAY - timedelta(days=2, hours=-9))
    value, _ = lookup.for_rows(primary=np.array([0, 1]), origin_idx=np.array([origin, origin]))
    assert value.tolist() == [140.0, 240.0]
    with pytest.raises(ValueError, match="primary"):
        lookup.for_rows(primary=np.array([2]), origin_idx=np.array([origin]))


def test_negative_control_shows_the_origin_rule_has_power() -> None:
    result = cap.negative_control(lookup=make_lookup())
    assert result["rows_that_differ"] > 0


# --- the standardiser and the Ta line ------------------------------------------------------------


def test_standardiser_reads_origins_before_the_cutoff_only() -> None:
    month = "2026-03"
    window = cap.window_origins_us(month=month)
    latest = cap.cutoff_us_of(month=month) - int(common.CUTOFF_AGE.total_seconds() * 1e6)
    assert window.max() <= latest
    assert window.min() >= cap.us_of(moment=common.WINDOW_START)
    plain = make_lookup()
    tampered_tables = {}
    for series, table in plain.tables.items():
        cut = cap.cutoff_us_of(month=month)
        tampered_tables[series] = cap.SeriesTable(
            end_us=table.end_us, value=np.where(table.end_us > cut, table.value * 7, table.value)
        )
    tampered = cap.CapacityLookup(tables=tampered_tables)
    for kind in ("capacity", "line"):
        a = cap.fold_standardiser(lookup=plain, month=month, kind=kind)
        b = cap.fold_standardiser(lookup=tampered, month=month, kind=kind)
        assert a == b, f"{kind}: a capacity after the cut-off changed the standardiser"


def test_standardiser_sees_a_step_before_the_cutoff() -> None:
    with_step = cap.fold_standardiser(lookup=make_lookup(), month="2026-06", kind="capacity")
    without = cap.fold_standardiser(
        lookup=make_lookup(late_step=False), month="2026-06", kind="capacity"
    )
    assert with_step.sha256 != without.sha256
    assert with_step.mean[0] > without.mean[0]


def test_standardiser_is_per_series() -> None:
    standard = cap.fold_standardiser(lookup=make_lookup(), month="2026-06", kind="capacity")
    assert standard.mean[0] != standard.mean[1]
    assert standard.std[0] != standard.std[1]


def test_z_is_standardised_over_the_window() -> None:
    lookup = make_lookup()
    origins = cap.window_origins_us(month="2026-06")
    index = (origins - common.GRID_START_US) // common.STEP_US
    for kind in ("capacity", "line"):
        for primary in (0, 1):
            z = cap.z_for_rows(
                lookup=lookup, month="2026-06", kind=kind, primary=np.full(len(index), primary),
                origin_idx=index,
            )  # fmt: skip
            assert abs(float(z.mean())) < 1e-4
            assert abs(float(z.std()) - 1.0) < 1e-4


def test_line_endpoints_and_hold() -> None:
    lookup = make_lookup()
    month = "2026-06"
    start = cap.us_of(moment=common.WINDOW_START)
    stop = cap.cutoff_us_of(month=month)
    c0 = lookup.at_us(series=28, at_us=np.array([start]))[0][0]
    c1 = lookup.at_us(series=28, at_us=np.array([stop]))[0][0]
    at = np.array(
        [start - 10 * cap.DAY_US, start, (start + stop) // 2, stop, stop + 30 * cap.DAY_US]
    )
    line = cap.line_values(lookup=lookup, series=28, month=month, origin_us=at)
    assert line[0] == line[1] == c0
    assert line[2] == pytest.approx((c0 + c1) / 2)
    assert line[3] == line[4] == c1
    assert c1 > c0, "the synthetic capacity rises, so the line must rise"


def test_ta_has_the_endpoint_capacities_of_ca() -> None:
    lookup = make_lookup()
    month = "2026-06"
    for series in common.PRIMARY_SERIES:
        origins = cap.window_origins_us(month=month)
        ca = lookup.at_us(series=series, at_us=origins)[0]
        ta = cap.line_values(lookup=lookup, series=series, month=month, origin_us=origins)
        assert ta[0] == pytest.approx(ca[0], rel=0.02)
        stop_ta = cap.line_values(
            lookup=lookup,
            series=series,
            month=month,
            origin_us=np.array([cap.cutoff_us_of(month=month)]),
        )[0]
        stop_ca = lookup.at_us(series=series, at_us=np.array([cap.cutoff_us_of(month=month)]))[0][0]
        assert stop_ta == stop_ca


def test_readout_variants_change_only_the_capacity() -> None:
    lookup = make_lookup()
    month = "2026-06"
    index = np.array([idx_of(moment=datetime(2026, 6, 10, 9, tzinfo=UTC))] * 2)
    primary = np.array([0, 0])
    base, cut, plus = (
        cap.z_for_rows(
            lookup=lookup,
            month=month,
            kind="capacity",
            primary=primary,
            origin_idx=index,
            variant=v,
        )
        for v in ("base", "cut", "plus20")
    )
    standard = cap.fold_standardiser(lookup=lookup, month=month, kind="capacity")
    c = lookup.at_us(series=28, at_us=np.array([cap.cutoff_us_of(month=month)]))[0][0]
    assert cut[0] == pytest.approx((c - standard.mean[0]) / standard.std[0], rel=1e-5)
    assert plus[0] == pytest.approx((1.2 * 265.0 - standard.mean[0]) / standard.std[0], rel=1e-5)
    assert base[0] != plus[0]
    with pytest.raises(ValueError, match="capacity of arm Ca only"):
        cap.z_for_rows(
            lookup=lookup,
            month=month,
            kind="line",
            primary=primary,
            origin_idx=index,
            variant="cut",
        )


def test_collinearity_table_has_a_row_per_fold_and_series() -> None:
    table = cap.collinearity_table(lookup=make_lookup(), months=("2025-11", "2026-06"))
    assert table.height == 4
    assert set(table["series"].to_list()) == {28, 27}
    assert (table["corr_ca_ta"].drop_nulls().abs() <= 1.0 + 1e-9).all()


@pytest.mark.skipif(not common.PVLIVE_PATH.exists(), reason="PV_Live file not on this machine")
def test_real_tables_are_valid_and_stable(scratch: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(common.ROOT_ENV, str(scratch))
    lookup = cap.CapacityLookup(tables=cap.load_pvlive())
    report = cap.validation_report(lookup=lookup)
    assert report["passed"], report
    folder = cap.write_tables(lookup=lookup)
    standard = pl.read_parquet(folder / "standardisers.parquet")
    assert standard.height == len(common.MONTHS) * 2 * 2
    first = standard["sha256"].to_list()
    cap.write_tables(lookup=lookup)
    assert pl.read_parquet(folder / "standardisers.parquet")["sha256"].to_list() == first
    held = lookup.for_rows(
        primary=np.array([0]),
        origin_idx=np.array([idx_of(moment=datetime(2026, 10, 20, 9, tzinfo=UTC))]),
    )[1]
    assert held.tolist() == [True]


# --- review markers, exit codes, and the accountant ----------------------------------------------


def hashes_body() -> str:
    return json.dumps({"scripts": common.script_hashes()})


def test_a_marker_without_a_scripts_body_is_refused(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(common, "DATA_DIR", scratch)
    (scratch / "reviews").mkdir()
    for text in ("", "not json", "{}", '{"scripts": {}}', "[1]"):
        (scratch / "reviews" / "smoke_review.ok").write_text(text)
        with pytest.raises(common.GateError, match="records no scripts"):
            common.require_marker(marker="smoke_review", script="e00763_fit.py")


def test_marker_hashes_cover_the_closure_scripts_and_src_studies() -> None:
    hashes = common.script_hashes()
    assert "e00763_fit.py" in hashes and "run_fits.sh" in hashes
    for prefix in common.CLOSURE_FOLDERS:
        assert any(k.startswith(f"{prefix}-") and "/e00" in k for k in hashes), prefix
    assert any(k.startswith("00751-") and k.endswith("e00751_fit.py") for k in hashes)
    assert "src/studies/sources.py" in hashes
    assert not any("test_" in k.rsplit("/", 1)[-1] for k in hashes if "/" in k)


def test_every_command_has_a_review_stage() -> None:
    import e00763_fit as fit

    for command in fit.COMMANDS:
        assert command in common.STAGE_MARKERS, command
    assert common.markers_needed(command="step2", smoke=True) == ("code_review",)
    assert common.markers_needed(command="step2", smoke=False) == ("smoke_review",)
    with pytest.raises(KeyError):
        common.markers_needed(command="nonsense", smoke=False)


def test_a_stage_refuses_without_its_marker(scratch: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(common, "DATA_DIR", scratch)
    with pytest.raises(common.GateError, match="missing"):
        common.gate_command(command="fit", smoke=False, script="e00763_fit.py")
    (scratch / "reviews").mkdir()
    (scratch / "reviews" / "smoke_review.ok").write_text(hashes_body())
    common.gate_command(command="fit", smoke=False, script="e00763_fit.py")
    with pytest.raises(common.GateError, match="missing"):
        common.gate_command(command="prepare", smoke=False, script="e00763_fit.py")


def test_a_marker_goes_stale_when_a_script_changes(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(common, "DATA_DIR", scratch)
    (scratch / "reviews").mkdir()
    body = {"scripts": common.script_hashes()}
    (scratch / "reviews" / "smoke_review.ok").write_text(json.dumps(body))
    common.require_marker(marker="smoke_review", script="e00763_fit.py")
    stale = {"scripts": {**body["scripts"], "e00763_fit.py": "0" * 64}}
    (scratch / "reviews" / "smoke_review.ok").write_text(json.dumps(stale))
    with pytest.raises(common.GateError, match="changed"):
        common.require_marker(marker="smoke_review", script="e00763_fit.py")
    only_common = {"scripts": {"e00763_common.py": body["scripts"]["e00763_common.py"]}}
    (scratch / "reviews" / "smoke_review.ok").write_text(json.dumps(only_common))
    with pytest.raises(common.GateError, match="not among"):
        common.require_marker(marker="smoke_review", script="e00763_fit.py")


def test_fit_refuses_phase_b_arms_and_waits_for_the_known_answer(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    import e00763_fit as fit

    monkeypatch.setattr(common, "DATA_DIR", scratch)
    monkeypatch.setattr(sys, "argv", ["e00763_fit.py"])
    monkeypatch.setenv(common.ROOT_ENV, str(scratch))
    (scratch / "reviews").mkdir()
    (scratch / "reviews" / "smoke_review.ok").write_text(hashes_body())
    for arm in ("Cb", "Tb"):
        with pytest.raises(common.PhaseBError):
            fit.gate(args=argparse.Namespace(arm=arm, command="fit", smoke=False))
    with pytest.raises(common.GateError, match="known-answer"):
        fit.gate(args=argparse.Namespace(arm="Ca", command="step2", smoke=False))
    gate_file = scratch / "Ca0" / "checks" / fit.KNOWN_ANSWER_FILE
    gate_file.parent.mkdir(parents=True)
    gate_file.write_text(json.dumps({"passed": True}))
    fit.gate(args=argparse.Namespace(arm="Ca", command="step2", smoke=False))
    fit.gate(args=argparse.Namespace(arm="Ca0", command="step2", smoke=False))


def test_gpu_hours_count_only_gpu_phases_and_stop_at_nine(scratch: Path) -> None:
    start = datetime(2026, 12, 6, 10, 0, tzinfo=UTC)
    log = scratch / "phase_times.tsv"
    common.append_phase_time(
        arm="Ca",
        phase="fit",
        device="gpu",
        start=start,
        end=start + timedelta(hours=2),
        code=0,
        folder=scratch,
    )
    common.append_phase_time(
        arm="Ca",
        phase="assemble",
        device="cpu",
        start=start,
        end=start + timedelta(hours=20),
        code=0,
        folder=scratch,
    )
    assert common.phase_seconds(log=log) == {"cpu": 72_000, "gpu": 7_200}
    assert common.gpu_hours(log=log) == pytest.approx(2.0)
    assert not common.stop_line_passed(hours=common.gpu_hours(log=log))
    common.append_phase_time(
        arm="Ta",
        phase="fit",
        device="gpu",
        start=start,
        end=start + timedelta(hours=7.5),
        code=0,
        folder=scratch,
    )
    assert common.stop_line_passed(hours=common.gpu_hours(log=log))
    assert common.GPU_HOURS_STOP == 9.0
    assert common.GPU_HOURS_STOP_EXIT not in {common.GPU_BUSY_EXIT, common.GPU_MEMORY_EXIT}
    assert common.NAN_LOSS_EXIT not in {common.GPU_BUSY_EXIT, common.GPU_MEMORY_EXIT}


def test_smoke_mode_refuses_the_data_folder(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(common.SMOKE_ENV, "1")
    monkeypatch.delenv(common.ROOT_ENV, raising=False)
    with pytest.raises(common.GateError, match="smoke mode"):
        common.top_root()


def test_run_fits_dry_run_lists_phases_and_stays_under_the_stop_line() -> None:
    import os
    import subprocess

    env = {
        **os.environ,
        "E763_ENV_SOURCED": "1",
        "DATA_PATH_INTERNAL": os.environ.get("DATA_PATH_INTERNAL", "/nonexistent"),
    }
    result = subprocess.run(
        ["bash", str(HERE / "run_fits.sh"), "--dry-run"],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert "Ca0-known-answer" in result.stdout
    assert "Ca-hidden-compare" in result.stdout
    assert "Cb" not in result.stdout.replace("Cb and Tb", "")
    projected = float(result.stdout.strip().splitlines()[-1].split("phase A): ")[1].split(";")[0])
    assert 0 < projected < common.GPU_HOURS_STOP


# --- the scorer ----------------------------------------------------------------------------------


def test_scorer_refuses_valid_times_on_or_after_the_sealed_block() -> None:
    import e00740_common as k740  # ty: ignore[unresolved-import]
    import e00763_score as score

    ok = pl.Series("valid_time", [datetime(2026, 6, 30, 23, 30, tzinfo=UTC)]).cast(
        pl.Datetime("us", "UTC")
    )
    score.assert_development_only(valid_time=ok)
    for moment in (datetime(2026, 7, 1, tzinfo=UTC), datetime(2026, 11, 1, tzinfo=UTC)):
        bad = pl.Series("valid_time", [moment]).cast(pl.Datetime("us", "UTC"))
        with pytest.raises(k740.IsolationError):
            score.assert_development_only(valid_time=bad)
    score.assert_scored_fold(month="2026-06")
    with pytest.raises(k740.IsolationError):
        score.assert_scored_fold(month="2026-07")
    assert common.DEVELOPMENT_MONTHS[-1] == "2026-06"
    assert datetime(2026, 7, 1, tzinfo=UTC) == common.SELECTION_END
    assert common.Z_FAMILY == 2.2414


def synthetic_forecast(
    *, rows: int, seeds: int, shift: float, rng: np.random.Generator
) -> tuple[np.ndarray, np.ndarray]:
    """Return (seeds, rows, 13) sorted quantiles around a noisy level, and the observed values."""
    y = rng.normal(0.3, 0.1, size=rows)
    levels = np.array(common_levels())
    noise = rng.normal(0, 0.01, size=(seeds, rows, 1))
    q = y[None, :, None] + shift + noise + 0.1 * (levels[None, None, :] - 0.5)
    return np.sort(q, axis=2), y


def common_levels() -> tuple[float, ...]:
    import e00753_common as k753  # ty: ignore[unresolved-import]

    return tuple(k753.DELIVERY_LEVELS)


def test_block_sums_and_the_contrast_arithmetic() -> None:
    import e00763_score as score

    rng = np.random.default_rng(3)
    months = ["2025-11", "2025-12", "2026-01", "2026-02"]
    seeds = 4
    parts = {"a": {}, "b": {}}
    for month in months:
        qa, y = synthetic_forecast(rows=300, seeds=seeds, shift=0.0, rng=rng)
        qb = qa + 0.05
        mask = {"all": np.ones(300, dtype=bool), "top": y > 0.35}
        for name, q in (("a", qa), ("b", qb)):
            parts[name][month] = score.block_sums(q=q, y=y, mask=mask)["all"]
        assert score.block_sums(q=qa, y=y, mask=mask)["top"]["count"] == int((y > 0.35).sum())
    blocks_a = score.blocks_of(parts=parts["a"], months=months)
    blocks_b = score.blocks_of(parts=parts["b"], months=months)
    assert blocks_a.leave_out.shape == (seeds, len(months))
    assert blocks_a.single.shape == (seeds, len(months))
    interval = score.stats751.contrast(
        a=blocks_a, b=blocks_b, seed_variance="paired", t=common.Z_FAMILY, resamples=500
    )
    assert interval["point"] < 0, "the shifted arm is worse, so a minus b is negative"
    assert interval["lower"] <= interval["point"] <= interval["upper"]
    status = score.contrast_status(
        interval=interval, single_a=blocks_a.single, single_b=blocks_b.single
    )
    assert status["pairs_below_zero"] == seeds
    assert status["supported"] is False or interval["upper"] < 0
    assert status["refuted"] is False


def test_contrast_status_needs_both_the_interval_and_seven_pairs() -> None:
    import e00763_score as score

    below = np.full((10, 3), -1.0)
    mixed = below.copy()
    mixed[:4] = 1.0
    zero = np.zeros_like(below)
    good = {"upper": -0.1, "lower": -0.5, "point": -0.3}
    assert score.contrast_status(interval=good, single_a=below, single_b=zero)["supported"]
    assert not score.contrast_status(interval=good, single_a=mixed, single_b=zero)["supported"]
    wide = {"upper": 0.1, "lower": -0.5, "point": -0.3}
    assert not score.contrast_status(interval=wide, single_a=below, single_b=zero)["supported"]
    assert score.contrast_status(
        interval={"upper": 0.5, "lower": 0.1, "point": 0.3}, single_a=mixed, single_b=zero
    )["refuted"]


def test_improvement_needs_a_supported_placebo_contrast_and_a_gap_of_five_hundredths() -> None:
    import e00763_score as score

    assert score.improvement(q1={"supported": True}, gap={"point": -0.05})
    assert not score.improvement(q1={"supported": True}, gap={"point": -0.04})
    assert not score.improvement(q1={"supported": False}, gap={"point": -0.2})


def test_strata_use_forecast_columns_and_thresholds_are_per_series() -> None:
    import e00763_score as score

    rng = np.random.default_rng(5)
    pooled = {
        28: {
            "sw": [rng.uniform(0, 800, 500)],
            "csi": [rng.uniform(0, 1, 500)],
            "lf": [rng.uniform(0, 1, 500)],
        },
        27: {
            "sw": [rng.uniform(0, 400, 500)],
            "csi": [rng.uniform(0, 1, 500)],
            "lf": [rng.uniform(0, 1, 500)],
        },
    }
    limit = score.thresholds(pooled=pooled)
    assert limit[28]["sw"] > limit[27]["sw"], "thresholds are per series"
    values = {"sw": pooled[28]["sw"][0], "csi": pooled[28]["csi"][0], "lf": pooled[28]["lf"][0]}
    masks = score.strata_masks(values=values, limit=limit[28])
    assert set(masks) == set(score.STRATA)
    assert abs(masks["sunny_sw"].mean() - 0.1) < 0.01
    assert masks["all"].all()
    values["csi"] = values["csi"].copy()
    values["csi"][:10] = np.nan
    assert not score.strata_masks(values=values, limit=limit[28])["sunny_csi"][:10].any()


# --- the model (torch) ---------------------------------------------------------------------------


@pytest.fixture
def torch_modules() -> dict[str, Any]:
    """Return the torch-dependent modules, or skip the test where torch is absent."""
    torch = pytest.importorskip("torch")
    try:
        net = importlib.import_module("e00763_model")
        aux = importlib.import_module("e00591_model")
        mod = importlib.import_module("e00574_model")
        m = importlib.import_module("e00559_model")
    except ImportError as error:  # experiment 397's network code is not on this machine
        pytest.skip(f"the network modules are not importable: {error}")
    return {"torch": torch, "net": net, "aux": aux, "mod": mod, "m": m}


def build_pair(*, mods: dict[str, Any], mode: str = "input") -> tuple[Any, Any]:
    """Return arm R's network and the capacity network with the same weights, in eval mode."""
    torch, net, aux = mods["torch"], mods["net"], mods["aux"]
    torch.manual_seed(0)
    parent = aux.AuxLagMdn(
        n_primaries=N_PRIMARIES, stage="ft", n_knots=N_KNOTS, n_b1=N_B1, kind="shared"
    )
    for q in parent.parameters():
        torch.nn.init.normal_(q, std=0.1) if q.dim() > 1 else torch.nn.init.normal_(q, std=0.05)
    child = net.CapacityLagMdn(
        n_primaries=N_PRIMARIES, stage="ft", n_knots=N_KNOTS, n_b1=N_B1, cap_mode=mode
    )
    missing = child.load_state_dict(parent.state_dict(), strict=False)
    assert all(k.startswith("cap_") for k in missing.missing_keys), missing
    assert not missing.unexpected_keys
    table = torch.randn(N_PRIMARIES, N_GRID, 28)
    parent.table, child.table = table, table
    return parent.eval(), child.eval()


def make_rows(*, mods: dict[str, Any], width: int, z: float | None = None) -> tuple[Any, Any]:
    """Return random rows of `width` columns (the lag indices set) and their primaries."""
    torch = mods["torch"]
    generator = torch.Generator().manual_seed(7)
    x = torch.randn(N_ROWS, width, generator=generator)
    x[:, 43] = torch.randint(-1, N_GRID, (N_ROWS,), generator=generator).float()
    x[:, 44] = torch.randint(-1, N_GRID, (N_ROWS,), generator=generator).float()
    x[:, mods["mod"].TAU] = torch.rand(N_ROWS, generator=generator) * (N_KNOTS - 1)
    primary = torch.randint(0, N_PRIMARIES, (N_ROWS,), generator=generator)
    if z is not None:
        x[:, width - 1] = z
    return x, primary


def test_the_new_network_equals_arm_r_at_the_start(torch_modules: dict[str, Any]) -> None:
    torch = torch_modules["torch"]
    for mode in ("input", "zero"):
        parent, child = build_pair(mods=torch_modules, mode=mode)
        x_child, primary = make_rows(mods=torch_modules, width=child.label_col)
        x_parent = x_child[:, : parent.label_col]
        with torch.no_grad():
            assert torch.equal(parent(x_parent, primary), child(x_child, primary)), mode


def test_label_column_follows_z_and_the_stage_1_width_is_arm_rs(
    torch_modules: dict[str, Any],
) -> None:
    mod = torch_modules["mod"]
    parent, child = build_pair(mods=torch_modules)
    assert child.n_b1 == parent.n_b1 == N_B1
    assert child.z_col == mod.TAU + 1 + N_B1
    assert child.label_col == child.z_col + 1 == parent.label_col + 1


def test_stage_1_loads_strictly_apart_from_the_new_parameters(
    torch_modules: dict[str, Any],
) -> None:
    torch, net, aux = torch_modules["torch"], torch_modules["net"], torch_modules["aux"]
    pre = aux.AuxLagMdn(
        n_primaries=N_PRIMARIES, stage="pre", n_knots=N_KNOTS, n_b1=N_B1, kind="shared"
    )
    for q in pre.parameters():
        torch.nn.init.normal_(q, std=0.1)
    for mode in ("input", "zero"):
        child = net.CapacityLagMdn(
            n_primaries=N_PRIMARIES, stage="ft", n_knots=N_KNOTS, n_b1=N_B1, cap_mode=mode
        )
        net.load_stage1_into_ft(model=child, state=pre.state_dict())
        state = child.state_dict()
        for name, value in pre.state_dict().items():
            if name == "knots" or name.startswith("mixer_ft."):
                continue
            assert torch.equal(state[name], value), name
    broken = {**pre.state_dict(), "unexpected_tensor": torch.zeros(1)}
    with pytest.raises(AssertionError):
        net.load_stage1_into_ft(model=child, state=broken)


def test_the_auxiliary_loss_is_nonzero_on_a_labelled_batch(torch_modules: dict[str, Any]) -> None:
    torch, aux = torch_modules["torch"], torch_modules["aux"]
    _, child = build_pair(mods=torch_modules)
    x, primary = make_rows(mods=torch_modules, width=child.label_col)
    labels = torch.randn(N_ROWS, 2)
    child.train()
    aux.STASH.clear()
    child(torch.cat([x, labels], dim=1), primary)
    assert "aux" in aux.STASH and float(aux.STASH["aux"].detach().abs().sum()) > 0
    aux.STASH.clear()
    child(x, primary)
    assert "aux" not in aux.STASH, "an unlabelled batch must not set the auxiliary loss"
    with pytest.raises(ValueError, match="input width"):
        child(torch.cat([x, labels, labels], dim=1), primary)


def test_capacity_vectors_get_gradients_with_encoders_frozen_and_sit_in_one_group(
    torch_modules: dict[str, Any],
) -> None:
    torch, net = torch_modules["torch"], torch_modules["net"]
    _, child = build_pair(mods=torch_modules)
    for part in (child.weather, child.datetime):
        for q in part.parameters():
            q.requires_grad_(False)
    x, primary = make_rows(mods=torch_modules, width=child.label_col, z=1.5)
    child.train()
    child(x, primary).square().sum().backward()
    for name in net.CAP_NAMES:
        grad = getattr(child, name).grad
        assert grad is not None and float(grad.abs().sum()) > 0, name
    assert all(q.grad is None for q in child.weather.parameters())
    for fresh in (False, True):
        groups = net.training_groups(model=child, frozen=True, fresh=fresh)
        ids = [[id(q) for q in g] for g in groups]
        for name in net.CAP_NAMES:
            homes = [i for i, g in enumerate(ids) if id(getattr(child, name)) in g]
            assert homes == [0], (name, fresh)
        assert not any(id(q) in ids[0] for q in child.weather.parameters())
    del torch


def test_ca0_vectors_stay_exactly_zero_through_a_training_step(
    torch_modules: dict[str, Any],
) -> None:
    torch, net = torch_modules["torch"], torch_modules["net"]
    parent, child = build_pair(mods=torch_modules, mode="zero")
    assert not {n for n, _ in child.named_parameters()} & set(net.CAP_NAMES)
    assert set(net.CAP_NAMES) <= set(child.state_dict())
    x, primary = make_rows(mods=torch_modules, width=child.label_col, z=2.0)
    optimiser = torch.optim.AdamW(child.parameters(), lr=1e-2, weight_decay=1e-3)
    child.train()
    for _ in range(3):
        optimiser.zero_grad()
        child(x, primary).square().sum().backward()
        optimiser.step()
    for q in child.parameters():
        q.requires_grad_(True)
    net.assert_cap_zero(model=child)
    child.eval()
    parent.load_state_dict(
        {k: v for k, v in child.state_dict().items() if not k.startswith("cap_")}
    )
    with torch.no_grad():
        assert torch.equal(parent(x[:, : parent.label_col], primary), child(x, primary))
    _, trainable = build_pair(mods=torch_modules, mode="input")
    with pytest.raises(AssertionError):
        net.assert_cap_zero(model=trainable)


def test_expected_equals_experiment_574s_at_z_zero(torch_modules: dict[str, Any]) -> None:
    torch, mod = torch_modules["torch"], torch_modules["mod"]
    _, child = build_pair(mods=torch_modules)
    for name in ("cap_weather", "cap_datetime", "cap_mixer"):
        torch.nn.init.normal_(getattr(child, name), std=1.0)
    x, primary = make_rows(mods=torch_modules, width=child.label_col, z=0.0)
    emb = child.embedding(primary)
    with torch.no_grad():
        mine = child._expected(x=x, primary=primary, emb=emb)
        theirs = mod.PartDMdn._expected(child, x=x, primary=primary, emb=emb)
    for (hw, hd), (hw_574, hd_574) in zip(mine, theirs, strict=True):
        assert torch.equal(hw, hw_574) and torch.equal(hd, hd_574)
    x[:, child.z_col] = 1.0
    with torch.no_grad():
        moved = child._expected(x=x, primary=primary, emb=emb)
    assert not torch.equal(moved[0][0], theirs[0][0]), (
        "a non-zero vector and z must change the term"
    )


def test_a_nonzero_vector_changes_the_forecast(torch_modules: dict[str, Any]) -> None:
    torch = torch_modules["torch"]
    _, child = build_pair(mods=torch_modules)
    x, primary = make_rows(mods=torch_modules, width=child.label_col, z=1.0)
    with torch.no_grad():
        before = child(x, primary).clone()
        child.cap_mixer.fill_(0.3)
        after = child(x, primary)
    assert not torch.equal(before, after)


def test_the_optimiser_group_check_rejects_a_frozen_encoder_parameter(
    torch_modules: dict[str, Any],
) -> None:
    import e00763_fit as fit
    from e00740_common import IsolationError  # ty: ignore[unresolved-import]

    torch = torch_modules["torch"]
    _, child = build_pair(mods=torch_modules)
    for part in (child.weather, child.datetime):
        for q in part.parameters():
            q.requires_grad_(False)
    trainable = [q for q in child.parameters() if q.requires_grad]
    with fit.record_optimiser_groups(model=child):
        torch.optim.AdamW([{"params": trainable, "lr": 5e-4}], weight_decay=1e-3)
    record = fit.check_groups(expected_lr=5e-4, expected_decay=1e-3)
    assert any(n.startswith("weather.") for n in record["frozen"])
    leaked = [*trainable, next(child.weather.parameters())]
    with fit.record_optimiser_groups(model=child):
        torch.optim.AdamW([{"params": leaked, "lr": 5e-4}], weight_decay=1e-3)
    with pytest.raises(IsolationError, match="frozen"):
        fit.check_groups(expected_lr=5e-4, expected_decay=1e-3)


def test_the_optimiser_group_record_catches_a_misplaced_vector(
    torch_modules: dict[str, Any],
) -> None:
    import e00763_fit as fit
    from e00740_common import IsolationError  # ty: ignore[unresolved-import]

    torch = torch_modules["torch"]
    _, child = build_pair(mods=torch_modules)
    for part in (child.weather, child.datetime):
        for q in part.parameters():
            q.requires_grad_(False)
    groups = [q for q in child.parameters() if q.requires_grad]
    with fit.record_optimiser_groups(model=child):
        torch.optim.AdamW([{"params": groups, "lr": 5e-4}], weight_decay=1e-3)
    record = fit.check_groups(expected_lr=5e-4, expected_decay=1e-3)
    assert record["weight_decay"] == 1e-3
    with fit.record_optimiser_groups(model=child):
        torch.optim.AdamW(
            [{"params": groups[:1], "lr": 5e-4}, {"params": groups[1:], "lr": 1e-3}],
            weight_decay=1e-3,
        )
    with pytest.raises(IsolationError):
        fit.check_groups(expected_lr=5e-4, expected_decay=1e-3)


# --- imported names ------------------------------------------------------------------------------


def imported_attributes(*, path: Path) -> dict[str, set[str]]:
    """Return, per imported module of another experiment (or `studies`), the attributes used."""
    tree = ast.parse(path.read_text())
    alias: dict[str, str] = {}
    used: dict[str, set[str]] = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.startswith(("e00", "studies")):
                    alias[a.asname or a.name] = a.name
        elif (
            isinstance(node, ast.ImportFrom)
            and node.module
            and node.module.startswith(("e00", "studies"))
        ):
            used.setdefault(node.module, set()).update(a.name for a in node.names)
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Attribute)
            and isinstance(node.value, ast.Name)
            and node.value.id in alias
        ):
            used.setdefault(alias[node.value.id], set()).add(node.attr)
    return used


def test_every_attribute_taken_from_another_module_exists() -> None:
    checked = 0
    skipped: list[str] = []
    for path in sorted(HERE.glob("e00763_*.py")):
        for module_name, attributes in imported_attributes(path=path).items():
            try:
                module = importlib.import_module(module_name)
            except ImportError:
                skipped.append(f"{path.name}: {module_name}")
                continue
            missing = sorted(a for a in attributes if not hasattr(module, a))
            assert not missing, f"{path.name}: {module_name} lacks {missing}"
            checked += len(attributes)
    assert checked > 50, f"only {checked} attributes were checked; skipped {skipped}"


def test_attributes_taken_from_experiment_574s_module_exist() -> None:
    """Experiment 574's module parses arguments at import, so its names are read from its source."""
    folder = next(HERE.parent.glob("00574-*"))
    tree = ast.parse((folder / "e00574_fit.py").read_text())
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                for sub in ast.walk(t):
                    if isinstance(sub, ast.Name):
                        names.add(sub.id)
        elif isinstance(node, ast.Import | ast.ImportFrom):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
    used: set[str] = set()
    for file in ("e00763_fit.py", "e00763_model.py"):
        for node in ast.walk(ast.parse((HERE / file).read_text())):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "e"
            ):
                used.add(node.attr)
    # `e.W560`, `e.W`, and `e.k.*` are set or imported by experiment 669's closure at import.
    missing = sorted(a for a in used if a not in names and a not in {"W", "W560"})
    assert not missing, f"experiment 574's module lacks {missing}"
    assert {"finetune_b1_columns", "train", "new_model", "fresh_mixer"} <= used


ENTRY_MODULES: Final[tuple[str, ...]] = (
    "e00763_capacity", "e00763_common", "e00763_score", "e00763_fit", "e00763_model",
    "e00751_fit", "e00753_score", "e00753_columns", "e00740_fit", "e00418_prep", "e00611_pool",
    "e00633_common", "e00669_common", "e00669_fold", "e00669_testrows", "e00669_fit",
)  # fmt: skip
"""Every module the chain imports from another folder, directly or through experiment 669."""


# --- findings of the code review -----------------------------------------------------------------


def test_blocks_json_has_string_keys_and_the_writer_runs() -> None:
    import e00763_score as score

    parts = {("Ca", 28, "all"): {"2026-03": {"count": 3, "full": np.float64(1.5), "single": [1.0]}}}
    text = score.blocks_json(parts=parts)
    loaded = json.loads(text)
    assert list(loaded) == ["Ca|28|all"]
    assert loaded["Ca|28|all"]["2026-03"]["full"] == 1.5


def test_twcrps_clips_below_the_threshold_for_the_upper_tail_and_above_for_the_lower() -> None:
    import e00763_score as score
    from e00753_score import crps_of  # ty: ignore[unresolved-import]

    rng = np.random.default_rng(3)
    y = rng.uniform(0.2, 0.9, 50)
    q = np.sort(rng.uniform(0.2, 0.9, (50, 13)), axis=1)
    np.testing.assert_allclose(score.twcrps_of(q=q, y=y, threshold=0.0), crps_of(q=q, y=y))
    np.testing.assert_allclose(score.twcrps_of(q=q, y=y, threshold=1.0), 0.0, atol=1e-12)
    mid = score.twcrps_of(q=q, y=y, threshold=0.6)
    assert (mid >= 0).all() and mid.sum() < crps_of(q=q, y=y).sum()
    np.testing.assert_allclose(
        score.twcrps_of(q=q, y=y, threshold=1.0, tail="lower"), crps_of(q=q, y=y)
    )
    np.testing.assert_allclose(
        score.twcrps_of(q=q, y=y, threshold=0.0, tail="lower"), 0.0, atol=1e-12
    )
    low = score.twcrps_of(q=q, y=y, threshold=0.5, tail="lower")
    assert low.sum() < crps_of(q=q, y=y).sum()
    with pytest.raises(ValueError, match="tail"):
        score.twcrps_of(q=q, y=y, threshold=0.5, tail="middle")


def test_training_thresholds_read_the_12_months_before_the_first_fold() -> None:
    import e00763_score as score

    inside = datetime(2025, 5, 1, tzinfo=UTC)
    before, late = datetime(2024, 5, 1, tzinfo=UTC), datetime(2026, 1, 1, tzinfo=UTC)
    rows = []
    for series in common.SERIES:
        rows += [(series, inside, float(v)) for v in range(11)]  # 0..10: p90 is 9, p10 is 1
        rows += [(series, before, 1e6), (series, late, 1000.0)]
    truth = pl.DataFrame(
        rows, schema=["time_series_id", "valid_time", "observed"], orient="row"
    ).with_columns(pl.col("valid_time").cast(pl.Datetime("us", "UTC")))
    assert score.training_thresholds(truth=truth) == {
        "upper": {28: 9.0, 27: 9.0},
        "lower": {28: 1.0, 27: 1.0},
    }


def test_retirement_rule_retires_the_outcome_stratum() -> None:
    import e00763_score as score

    flags = score.retirement_flags(
        median_err={"all": 0.0, "sunny_sw": -0.4, "sunny_csi": 0.6, "outcome": 1.0}
    )
    assert flags == {"sunny_sw": True, "sunny_csi": False}
    flags = score.retirement_flags(
        median_err={"all": 0.0, "sunny_sw": 0.5, "sunny_csi": 0.0, "outcome": -1.0}
    )
    assert flags == {"sunny_sw": False, "sunny_csi": True}, "0.5 is not under 0.5"


def test_climatology_rule_flags_a_model_worse_than_climatology() -> None:
    import e00763_score as score

    accumulated = {("Ca", 28): [10.0, 12.0, 5.0], ("Ta", 28): [13.0, 12.0, 5.0]}
    assert score.climatology_offenders(accumulated=accumulated) == ["Ta|28"]
    assert score.climatology_offenders(accumulated={}) == []


def write_headline(*, path: Path, crps: float, rows: int, by_month: dict[str, float]) -> None:
    overall = [
        {"model": "R3L", "time_series_id": s, "crps13": crps, "rows": rows * len(by_month)}
        for s in common.SERIES
    ] + [{"model": "O", "time_series_id": 28, "crps13": 99.0, "rows": 1}]
    monthly = [
        {"model": "R3L", "time_series_id": s, "month": m, "crps13": v, "rows": rows}
        for s in common.SERIES
        for m, v in by_month.items()
    ]
    path.write_text(json.dumps({"scope": {"selection": {"overall": overall, "by_month": monthly}}}))


def test_the_control_must_equal_experiment_751s_headline(scratch: Path) -> None:
    import e00740_common as k740  # ty: ignore[unresolved-import]
    import e00763_score as score

    months = ("2026-03", "2026-04")
    path = scratch / "headline.json"
    write_headline(path=path, crps=11.0, rows=10, by_month={"2026-03": 10.0, "2026-04": 12.0})
    expected = score.expected_control(path=path)
    got = {
        (s, m): (v * 10, 10)
        for s in common.SERIES
        for m, v in zip(months, (10.0, 12.0), strict=True)
    }
    diff = score.assert_control_matches(expected=expected, got=got, months=months)
    assert set(diff) == {f"{s}|{m}" for s in common.SERIES for m in months}, "no overall: partial"
    wrong = {**got, (28, "2026-04"): (12.0 * 10 + 1e-4, 10)}
    with pytest.raises(k740.IsolationError, match="2026-04"):
        score.assert_control_matches(expected=expected, got=wrong, months=months)
    short = {**got, (28, "2026-04"): (12.0 * 9, 9)}
    with pytest.raises(k740.IsolationError, match="rows"):
        score.assert_control_matches(expected=expected, got=short, months=months)
    full = common.DEVELOPMENT_MONTHS
    write_headline(path=path, crps=11.0, rows=10, by_month=dict.fromkeys(full, 11.0))
    expected = score.expected_control(path=path)
    got = {(s, m): (110.0, 10) for s in common.SERIES for m in full}
    assert "28|overall" in score.assert_control_matches(expected=expected, got=got, months=full)
    write_headline(path=path, crps=11.5, rows=10, by_month=dict.fromkeys(full, 11.0))
    with pytest.raises(k740.IsolationError, match="overall"):
        score.assert_control_matches(
            expected=score.expected_control(path=path), got=got, months=full
        )


def test_a_required_model_that_is_missing_raises(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import e00740_common as k740  # ty: ignore[unresolved-import]
    import e00763_score as score

    monkeypatch.setattr(common, "model_dir", lambda *, model: scratch / model.replace("-", "_"))
    with pytest.raises(k740.IsolationError, match="RL"):
        score.require_models(require_cut=False)
    for name in ("RL", "Ca", "Ta"):
        (scratch / name).mkdir()
    assert score.require_models(require_cut=False) == ["RL", "Ca", "Ta"]
    with pytest.raises(k740.IsolationError, match="Ca-cut"):
        score.require_models(require_cut=True)
    (scratch / "Ca_cut").mkdir()
    assert score.require_models(require_cut=True) == ["RL", "Ca", "Ta", "Ca-cut"]
    (scratch / "Ta").rmdir()
    with pytest.raises(k740.IsolationError, match="Ta"):
        score.require_models(require_cut=False)


def test_the_scorer_exits_5_inside_the_guard_when_the_marker_is_missing(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import e00763_score as score

    monkeypatch.setattr(common, "DATA_DIR", scratch)
    monkeypatch.setenv("E00740_ROOT", str(scratch / "Ca0"))
    monkeypatch.setattr(sys, "argv", ["e00763_score.py"])
    with pytest.raises(SystemExit) as exit_info:
        score.main()
    assert exit_info.value.code == common.MISSING_MARKER_EXIT


def test_the_hidden_gate_fold_is_a_parameter_of_the_run() -> None:
    import e00763_fit as fit

    assert common.hidden_month(smoke=False) == "2025-11"
    assert common.hidden_month(smoke=True) == common.SMOKE_MONTH == "2026-03"
    text = (HERE / "e00763_fit.py").read_text()
    body = text[text.index("def hidden_compare") : text.index("# --- the command")]
    assert "HIDDEN_MONTH" not in body, "the month comes from the arguments"
    assert callable(fit.hidden_compare)


def test_the_smoke_chain_reads_out_test_rows_and_scores_the_smoke_fold() -> None:
    text = (HERE / "run_fits.sh").read_text()
    assert "--hidden --months 2026-03 --seeds 0" in text, "smoke hidden fold is the smoke fold"
    assert "readout-test-gate" in text and "readout-test-$label" in text
    assert "SCORE_ARGS=(--months 2026-03 --seeds 0)" in text
    assert 'e00763_score.py "${SCORE_ARGS[@]}"' in text
    gpu = (HERE / "gpu.sh").read_text()
    assert "-lt 13000" in gpu and "0|3|4|5|6|78)" in gpu


def test_train_wrapper_converts_only_the_never_improved_assertion() -> None:
    import e00763_fit as fit

    def train() -> None:
        best_state = None
        assert best_state is not None

    def other_train() -> None:
        best_state = {"w": 1}
        assert best_state is None, "some other assertion"

    def elsewhere() -> None:
        best_state = None
        assert best_state is not None

    with pytest.raises(AssertionError) as never:
        train()
    assert fit.never_improved(error=never.value)
    with pytest.raises(AssertionError) as other:
        other_train()
    assert not fit.never_improved(error=other.value)
    with pytest.raises(AssertionError) as named_otherwise:
        elsewhere()
    assert not fit.never_improved(error=named_otherwise.value)
    assert not fit.never_improved(error=AssertionError("no traceback"))


def test_weights_log_stops_when_any_one_vector_is_below_1e_6(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    import e00763_fit as fit
    from e00751_common import GateFailedError  # ty: ignore[unresolved-import]

    monkeypatch.setenv(common.ROOT_ENV, str(scratch))
    path = common.work_dir(arm="Ca") / "step2" / common.TAG / "2026-03_s0.pt"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"")
    args = argparse.Namespace(arm="Ca", months=["2026-03"], seeds=[0], smoke=False)
    norms = {"cap_weather": 0.5, "cap_datetime": 0.5, "cap_mixer": 0.5}
    monkeypatch.setattr(fit, "state_norms", lambda *, path: norms)
    fit.weights_log(args=args)
    norms = {"cap_weather": 0.5, "cap_datetime": 1e-7, "cap_mixer": 0.5}
    with pytest.raises(GateFailedError, match="cap_datetime"):
        fit.weights_log(args=args)
    assert common.CAP_NORM_STOP == 1e-6


def run_fits(*args: str) -> Any:
    import os
    import subprocess

    env = {
        **os.environ,
        "E763_ENV_SOURCED": "1",
        "DATA_PATH_INTERNAL": os.environ.get("DATA_PATH_INTERNAL", "/nonexistent"),
    }
    return subprocess.run(
        ["bash", str(HERE / "run_fits.sh"), *args],
        capture_output=True, text=True, env=env, check=False,
    )  # fmt: skip


def test_run_fits_parses_its_flags_in_any_order_and_refuses_others() -> None:
    for flags in (("--dry-run", "--smoke"), ("--smoke", "--dry-run")):
        result = run_fits(*flags)
        assert result.returncode == 0, result.stderr
        assert "--smoke" in result.stdout and "[dry-run]" in result.stdout
    result = run_fits("--dry-run", "--typo")
    assert result.returncode == 2 and "unknown argument" in result.stderr
    text = (HERE / "run_fits.sh").read_text()
    assert "env -u E763_SMOKE -u E763_ROOT" in text, "guard tests run without smoke variables"


def test_the_marker_closure_covers_every_experiment_folder_the_entry_modules_load() -> None:
    import os
    import re
    import subprocess

    pytest.importorskip("torch")
    code = (
        "import sys, importlib, glob, re\n"
        f"sys.path += sorted(glob.glob({str(HERE.parent)!r} + '/0*/'))\n"
        "sys.argv = ['e00669_fit.py', 'fit', '--group', 'gsp', '--months', '2026-03',\n"
        "            '--seeds', '0']\n"
        "for m in %r:\n"
        "    importlib.import_module(m)\n"
        "folders = set()\n"
        "for mod in list(sys.modules.values()):\n"
        "    f = getattr(mod, '__file__', None) or ''\n"
        "    r = re.search(r'/ml-experiments/(\\d{5})-', f)\n"
        "    if r: folders.add(r.group(1))\n"
        "print(' '.join(sorted(folders)))\n"
    ) % (list(ENTRY_MODULES),)
    env = {
        **os.environ,
        "DATA_PATH_INTERNAL": os.environ.get("DATA_PATH_INTERNAL", "/nonexistent"),
        "NGED_S3_BUCKET_URL": "x", "NGED_S3_BUCKET_ACCESS_KEY": "x", "NGED_S3_BUCKET_SECRET": "x",
    }  # fmt: skip
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, env=env, check=False
    )
    assert result.returncode == 0, result.stderr[-2000:]
    loaded = set(result.stdout.strip().splitlines()[-1].split())
    assert re.fullmatch(r"[0-9 ]+", " ".join(sorted(loaded)))
    uncovered = loaded - {*common.CLOSURE_FOLDERS, "00763"}
    assert not uncovered, f"folders loaded but not hashed by the markers: {sorted(uncovered)}"


def test_readout_defaults_to_the_base_variant_and_readout_variants_to_the_capacity_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The smoke run found that `readout` defaulted to the capacity variants, which experiment 740's
    # readout does not know.
    import e00763_fit as fit

    for command, expected in (
        ("readout", ["base"]),
        ("readout-variants", list(common.READOUT_VARIANTS)),
    ):
        monkeypatch.setattr(
            sys, "argv", ["e00763_fit.py", command, "--arm", "Ca", "--months", "2026-03"]
        )
        assert fit.parse_args().variants == expected
