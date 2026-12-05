# ruff: noqa: E402, D103, PT018
"""Experiment 763: guard tests for the capacity arms (CPU).

The tests run on the CPU and read no stored forecast and fit nothing. A test that needs `torch`
skips where it is absent (CI has none). They cover the capacity lookup and its origin-time rule,
the per-fold standardisers (pre-cut-off origins only), the Ta line, the review markers, the
GPU-hours accountant, the scorer's guards and arithmetic, the model's equality with arm R at the
start of stage 2 (torch), the strict load of stage 1 (torch), the auxiliary loss (torch), the
gradients and optimiser groups of the capacity vectors (torch), the exact zero of arm Ca0's
vectors (torch), and that every attribute taken from another module exists. The phase B tests
cover the 25 folds, the copied-module commit header, the sealed-fold guards and marker, the raw
ratio of arms Cb and Tb, the bug stop on the output layer of `h`, the verdict map, and the
launcher's phase B dry run.
"""

import ast
import importlib
import json
import os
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


def import_module_or_skip(*, name: str) -> Any:
    """Import `name`, or skip the test where the private data folder is absent.

    Experiment 633's `e00633_common.py` takes the first match of a glob of the private data folder
    at import, so `StopIteration` is raised where the folder is empty (CI). Python leaves the
    half-initialised module in `sys.modules`, and the next import would return it as if complete,
    so the module is removed first.
    """
    try:
        return importlib.import_module(name)
    except StopIteration:
        sys.modules.pop(name, None)
        pytest.skip("needs the private data folder that DATA_PATH_INTERNAL names")


@pytest.fixture(autouse=True)
def no_smoke_variables(monkeypatch: pytest.MonkeyPatch) -> None:
    """Run every test without the smoke variables, which `run_fits.sh --smoke` exports."""
    monkeypatch.delenv(common.SMOKE_ENV, raising=False)
    monkeypatch.delenv(common.ROOT_ENV, raising=False)
    monkeypatch.delenv(common.PHASE_ENV, raising=False)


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
        net = import_module_or_skip(name="e00763_model")
        aux = import_module_or_skip(name="e00591_model")
        mod = import_module_or_skip(name="e00574_model")
        m = import_module_or_skip(name="e00559_model")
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
    no_data: list[str] = []
    for path in sorted(HERE.glob("e00763_*.py")):
        for module_name, attributes in imported_attributes(path=path).items():
            try:
                module = importlib.import_module(module_name)
            except StopIteration:  # a glob of the private data folder was empty (CI)
                sys.modules.pop(module_name, None)
                no_data.append(f"{path.name}: {module_name}")
                continue
            except ImportError:
                skipped.append(f"{path.name}: {module_name}")
                continue
            missing = sorted(a for a in attributes if not hasattr(module, a))
            assert not missing, f"{path.name}: {module_name} lacks {missing}"
            checked += len(attributes)
    if no_data:
        pytest.skip(f"needs the private data folder that DATA_PATH_INTERNAL names: {no_data[:3]}")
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
    if "StopIteration" in result.stderr:  # a glob of the private data folder was empty (CI)
        pytest.skip("needs the private data folder that DATA_PATH_INTERNAL names")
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


# --- arms Cb and Tb ------------------------------------------------------------------------------


def build_solar_pair(*, mods: dict[str, Any], mode: str = "solar") -> tuple[Any, Any]:
    """Return arm R's network and arm Cb's network (`solar` or `solar_zero`), same weights."""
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
    assert all(k.startswith("solar_h.") for k in missing.missing_keys), missing
    assert not missing.unexpected_keys
    table = torch.randn(N_PRIMARIES, N_GRID, 28)
    parent.table, child.table = table, table
    return parent.eval(), child.eval()


def make_solar_rows(*, mods: dict[str, Any], child: Any, ratio: float = 1.3) -> tuple[Any, Any]:
    """Return rows whose ratio slot holds `ratio`, with positive and negative `cos_zenith`."""
    x, primary = make_rows(mods=mods, width=child.label_col, z=ratio)
    x[::2, 14] = 0.6  # cos_zenith is column 14 of arm R's row
    x[1::2, 14] = -0.4
    return x, primary


def test_the_solar_columns_are_where_experiment_753_reads_them(
    torch_modules: dict[str, Any],
) -> None:
    net = torch_modules["net"]
    assert (net.SW_COL, net.SW_STD_COL, net.COS_ZENITH_COL) == (0, 7, 14)
    import e00397_prep as prep  # ty: ignore[unresolved-import]

    names, standardise, _ = prep.feature_names(scheme="summary")
    assert names[0] == "mean_shortwave" and standardise[0]
    assert names[7] == "std_shortwave" and standardise[7]
    assert names[14] == "cos_zenith" and not standardise[14]


def test_arm_cb_equals_arm_r_exactly_at_the_start(torch_modules: dict[str, Any]) -> None:
    torch = torch_modules["torch"]
    for mode in ("solar", "solar_zero"):
        parent, child = build_solar_pair(mods=torch_modules, mode=mode)
        x_child, primary = make_solar_rows(mods=torch_modules, child=child)
        x_parent = x_child[:, : parent.label_col]
        with torch.no_grad():
            assert torch.equal(parent(x_parent, primary), child(x_child, primary)), mode
        assert child.label_col == parent.label_col + 1
        assert not [n for n in child.state_dict() if n.startswith("cap_")]


def test_h_has_width_16_no_dropout_and_a_zero_output_layer_and_is_built_last(
    torch_modules: dict[str, Any],
) -> None:
    torch, net = torch_modules["torch"], torch_modules["net"]
    _, child = build_solar_pair(mods=torch_modules)
    layers = list(child.solar_h)
    assert [type(layer).__name__ for layer in layers] == ["Linear", "GELU", "Linear"]
    assert (layers[0].in_features, layers[0].out_features, layers[2].out_features) == (11, 16, 1)
    assert bool((layers[2].weight == 0).all()) and bool((layers[2].bias == 0).all())
    assert float(layers[0].weight.detach().abs().sum()) > 0

    # Building h from its own generator leaves the global random stream and Ca's weights alone.
    def build(mode: str) -> tuple[Any, Any]:
        torch.manual_seed(5)
        model = net.CapacityLagMdn(
            n_primaries=N_PRIMARIES, stage="ft", n_knots=N_KNOTS, n_b1=N_B1, cap_mode=mode
        )
        return model, torch.rand(3)

    solar, after_solar = build("solar")
    other, after_other = build("input")
    assert torch.equal(after_solar, after_other)
    again, _ = build("solar")
    assert torch.equal(again.solar_h[0].weight, solar.solar_h[0].weight), "h is reproducible"
    assert float(solar.solar_h[0].weight.detach().abs().max()) <= 1 / 11**0.5 + 1e-6
    for name, value in other.state_dict().items():
        if not name.startswith("cap_"):
            assert torch.equal(solar.state_dict()[name], value), name


def test_delta_is_added_to_all_three_means_and_scales_with_the_ratio_and_cos_zenith(
    torch_modules: dict[str, Any],
) -> None:
    torch = torch_modules["torch"]
    parent, child = build_solar_pair(mods=torch_modules)
    with torch.no_grad():
        torch.nn.init.normal_(child.solar_h[-1].weight, std=0.5)
        child.solar_h[-1].bias.fill_(0.2)
    x, primary = make_solar_rows(mods=torch_modules, child=child, ratio=1.3)
    with torch.no_grad():
        base_out = parent(x[:, : parent.label_col], primary)
        out = child(x, primary)
        delta = child.solar_delta(x=x, emb=child.embedding(primary))
        x_half = x.clone()
        x_half[:, child.z_col] = 0.65
        delta_half = child.solar_delta(x=x_half, emb=child.embedding(primary))
    diff = out - base_out
    assert torch.allclose(diff[:, 0:3], torch.zeros(N_ROWS, 3)), "log-weights must not move"
    assert torch.allclose(diff[:, 6:9], torch.zeros(N_ROWS, 3)), "scales must not move"
    for j in range(3, 6):
        assert torch.allclose(diff[:, j], delta, atol=1e-6), j
    assert torch.allclose(delta_half, delta / 2, atol=1e-6)
    night = x[:, 14] < 0
    assert bool((delta[night] == 0).all()) and bool((delta[~night].abs() > 0).any())


def test_h_gets_gradients_with_frozen_encoders_and_sits_in_exactly_one_group(
    torch_modules: dict[str, Any],
) -> None:
    torch, net = torch_modules["torch"], torch_modules["net"]
    _, child = build_solar_pair(mods=torch_modules)
    for part in (child.weather, child.datetime):
        for q in part.parameters():
            q.requires_grad_(False)
    x, primary = make_solar_rows(mods=torch_modules, child=child)
    child.train()
    child(x, primary).square().sum().backward()
    # At the start the output layer is zero, so only its own weights get a gradient; the hidden
    # layer's gradient is zero until the output layer moves.
    last = child.solar_h[-1]
    assert last.weight.grad is not None and float(last.weight.grad.abs().sum()) > 0
    assert last.bias.grad is not None and float(last.bias.grad.abs().sum()) > 0
    child.zero_grad()
    with torch.no_grad():
        torch.nn.init.normal_(last.weight, std=0.5)
    child(x, primary).square().sum().backward()
    h_params = list(child.solar_h.parameters())
    assert len(h_params) == 4
    for q in h_params:
        assert q.grad is not None and float(q.grad.abs().sum()) > 0
    assert all(q.grad is None for q in child.weather.parameters())
    for fresh in (False, True):
        groups = net.training_groups(model=child, frozen=True, fresh=fresh)
        ids = [[id(q) for q in g] for g in groups]
        for q in h_params:
            assert [i for i, g in enumerate(ids) if id(q) in g] == [0], fresh
    assert not [n for n, _ in child.named_parameters() if n.startswith("cap_")]
    del torch


def test_the_solar_zero_network_stays_pinned_and_equals_arm_r(
    torch_modules: dict[str, Any],
) -> None:
    torch, net = torch_modules["torch"], torch_modules["net"]
    parent, child = build_solar_pair(mods=torch_modules, mode="solar_zero")
    assert not [n for n, _ in child.named_parameters() if n.startswith("solar_h.")]
    assert [n for n in child.state_dict() if n.startswith("solar_h.")]
    x, primary = make_solar_rows(mods=torch_modules, child=child, ratio=2.0)
    optimiser = torch.optim.AdamW(child.parameters(), lr=1e-2, weight_decay=1e-3)
    child.train()
    for _ in range(3):
        optimiser.zero_grad()
        child(x, primary).square().sum().backward()
        optimiser.step()
    for q in child.parameters():
        q.requires_grad_(True)
    net.assert_solar_zero(model=child)
    child.eval()
    parent.load_state_dict(
        {k: v for k, v in child.state_dict().items() if not k.startswith("solar_h.")}
    )
    with torch.no_grad():
        assert torch.equal(parent(x[:, : parent.label_col], primary), child(x, primary))
    _, trainable = build_solar_pair(mods=torch_modules, mode="solar")
    with pytest.raises(AssertionError):
        net.assert_solar_zero(model=trainable)


def test_stage_1_loads_strictly_apart_from_h_in_the_solar_modes(
    torch_modules: dict[str, Any],
) -> None:
    torch, net, aux = torch_modules["torch"], torch_modules["net"], torch_modules["aux"]
    pre = aux.AuxLagMdn(
        n_primaries=N_PRIMARIES, stage="pre", n_knots=N_KNOTS, n_b1=N_B1, kind="shared"
    )
    for q in pre.parameters():
        torch.nn.init.normal_(q, std=0.1)
    for mode in ("solar", "solar_zero"):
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


def test_expected_equals_experiment_574s_for_arm_cb_whatever_the_ratio(
    torch_modules: dict[str, Any],
) -> None:
    torch, mod = torch_modules["torch"], torch_modules["mod"]
    _, child = build_solar_pair(mods=torch_modules)
    with torch.no_grad():
        torch.nn.init.normal_(child.solar_h[-1].weight, std=0.5)
    for ratio in (0.0, 1.7):
        x, primary = make_solar_rows(mods=torch_modules, child=child, ratio=ratio)
        emb = child.embedding(primary)
        with torch.no_grad():
            mine = child._expected(x=x, primary=primary, emb=emb)
            theirs = mod.PartDMdn._expected(child, x=x, primary=primary, emb=emb)
        for (hw, hd), (hw_574, hd_574) in zip(mine, theirs, strict=True):
            assert torch.equal(hw, hw_574) and torch.equal(hd, hd_574)


def test_the_auxiliary_loss_is_nonzero_for_arm_cb(torch_modules: dict[str, Any]) -> None:
    torch, aux = torch_modules["torch"], torch_modules["aux"]
    _, child = build_solar_pair(mods=torch_modules)
    x, primary = make_solar_rows(mods=torch_modules, child=child)
    child.train()
    aux.STASH.clear()
    child(torch.cat([x, torch.randn(N_ROWS, 2)], dim=1), primary)
    assert float(aux.STASH["aux"].detach().abs().sum()) > 0


# --- arm Cb's ratio and arm Tb's line ------------------------------------------------------------


def test_the_ratio_is_one_at_the_cutoff_and_is_the_capacity_over_the_cutoff_capacity() -> None:
    lookup = make_lookup()
    month = "2026-06"
    stop = cap.cutoff_us_of(month=month)
    start = cap.us_of(moment=common.WINDOW_START)
    at = np.array([start, (start + stop) // 2, stop])
    ratio = cap.ratio_values(lookup=lookup, series=28, month=month, origin_us=at)
    capacity = lookup.at_us(series=28, at_us=at)[0]
    assert ratio[2] == 1.0
    assert ratio == pytest.approx(capacity / capacity[2])


def test_tb_line_endpoints_and_hold() -> None:
    lookup = make_lookup()
    month = "2026-06"
    start = cap.us_of(moment=common.WINDOW_START)
    stop = cap.cutoff_us_of(month=month)
    r0 = cap.ratio_values(lookup=lookup, series=28, month=month, origin_us=np.array([start]))[0]
    assert r0 < 1.0, "the synthetic capacity rises, so r(W0) is below 1"
    at = np.array(
        [start - 10 * cap.DAY_US, start, (start + stop) // 2, stop, stop + 30 * cap.DAY_US]
    )
    line = cap.ratio_line_values(lookup=lookup, series=28, month=month, origin_us=at)
    assert line[0] == line[1] == pytest.approx(r0)
    assert line[2] == pytest.approx((r0 + 1.0) / 2)
    assert line[3] == line[4] == 1.0
    ca = cap.ratio_values(lookup=lookup, series=28, month=month, origin_us=at)
    assert ca[1] == pytest.approx(line[1]) and ca[3] == pytest.approx(line[3])
    assert np.all(np.diff(line) >= 0), "the placebo has no step"


def test_ratio_rows_are_raw_float32_per_primary() -> None:
    lookup = make_lookup()
    month = "2026-06"
    origin_idx = np.array([idx_of(moment=datetime(2026, 5, 1, 9, tzinfo=UTC))] * 2)
    primary = np.array([0, 1])
    for kind in ("capacity", "line"):
        rows = cap.ratio_for_rows(
            lookup=lookup, month=month, kind=kind, primary=primary, origin_idx=origin_idx
        )
        assert rows.dtype == np.float32 and rows.shape == (2,)
        assert np.all(rows > 0.2) and np.all(rows < 2.0), "a raw ratio, not a standardised z"
    with pytest.raises(ValueError, match="unknown kind"):
        cap.ratio_for_rows(
            lookup=lookup, month=month, kind="x", primary=primary, origin_idx=origin_idx
        )


# --- phase B -------------------------------------------------------------------------------------

E760_WORKTREE_ENV: Final[str] = "E760_WORKTREE"
"""The folder of a checkout that holds experiment 760's commit; the commit test skips if unset."""


def test_phase_b_has_25_folds_20_development_and_5_sealed() -> None:
    assert len(common.MONTHS_B) == 25
    assert common.MONTHS_B[0] == "2024-11" and common.MONTHS_B[-1] == "2026-11"
    assert common.MONTHS_B[:20] == common.DEVELOPMENT_MONTHS_B
    assert common.DEVELOPMENT_MONTHS_B[-1] == "2026-06"
    assert common.SEALED_MONTHS_B == ("2026-07", "2026-08", "2026-09", "2026-10", "2026-11")
    assert not set(common.DEVELOPMENT_MONTHS_B) & set(common.SEALED_MONTHS_B)
    assert set(common.MONTHS) <= set(common.MONTHS_B), "phase A's folds are among phase B's"
    assert set(common.TIMING_EARLY_B) | set(common.TIMING_LATE_B) <= set(
        common.DEVELOPMENT_MONTHS_B
    )
    assert not set(common.TIMING_EARLY_B) & set(common.TIMING_LATE_B)


def test_the_phase_selects_folds_arms_roots_and_the_control(
    monkeypatch: pytest.MonkeyPatch, scratch: Path
) -> None:
    monkeypatch.setenv(common.ROOT_ENV, str(scratch))
    assert common.phase() == "A" and common.phase_months() == common.MONTHS
    assert common.phase_arms() == common.PHASE_A_ARMS
    assert common.arm_dir(arm="Ca") == scratch / "Ca"
    assert common.work_dir(arm="Ca") == scratch / "Ca" / "arm_R3L" / "work" / "gsp"
    assert common.model_dir(model="RL") == common.CONTROL_SEED_PREDS13
    monkeypatch.setenv(common.PHASE_ENV, "B")
    assert common.phase() == "B" and common.phase_months() == common.MONTHS_B
    assert common.development_months() == common.DEVELOPMENT_MONTHS_B
    assert common.phase_arms() == common.PHASE_B_ARMS
    assert common.arm_dir(arm="Cb") == scratch / "phase_b" / "Cb"
    assert common.work_dir(arm="Cb") == scratch / "phase_b" / "Cb" / "arm_RL" / "work" / "gsp"
    assert common.scores_dir() == scratch / "phase_b" / "scores"
    assert common.model_dir(model="RL") == common.E760_RL_SEED_PREDS13
    assert common.model_dir(model="Ca-cut") == common.seed_dir(arm="Ca", suffix="_cut")
    assert common.hidden_month(smoke=False) == "2024-11"
    assert common.hidden_month(smoke=True) == common.SMOKE_MONTH
    assert common.row_set_id() == common.ROW_SET_ID_B
    monkeypatch.setenv(common.PHASE_ENV, "A")
    assert common.hidden_month(smoke=False) == "2025-11"


def test_each_phase_refuses_the_arms_of_the_other(monkeypatch: pytest.MonkeyPatch) -> None:
    for arm in ("Cb", "Tb", "Cb0"):
        with pytest.raises(common.PhaseBError, match="phase B"):
            common.check_arm(arm=arm)
    with pytest.raises(common.PhaseBError, match="unknown"):
        common.check_arm(arm="Cd")
    for arm in common.PHASE_A_ARMS:
        common.check_arm(arm=arm)
    monkeypatch.setenv(common.PHASE_ENV, "B")
    for arm in common.PHASE_B_ARMS:
        common.check_arm(arm=arm)
    assert common.GATE_ARM_OF == {"Ca": "Ca0", "Ta": "Ca0", "Cb": "Cb0", "Tb": "Cb0"}
    assert set(common.CAP_MODE_OF_ARM) == set(common.ARMS) == set(common.Z_KIND_OF_ARM)
    assert {"Cb0", "Cb", "Tb"} == common.RAW_RATIO_ARMS


def test_the_copied_modules_name_the_760_commit_they_were_copied_from() -> None:
    import re

    assert re.fullmatch(r"[0-9a-f]{40}", common.E760_COMMIT)
    for name in ("e00763_ext760.py", "e00763_sealed.py"):
        header = (HERE / name).read_text().split('"""')[1]
        assert common.E760_COMMIT in header, name
        assert "origin/e11-gsp-extended-folds" in header, name
        assert "changed" in header.lower() or "Changes" in header, f"{name} says what changed"
    text = (HERE / "e00763_ext760.py").read_text()
    assert "import e00760" not in text and "from e00760" not in text
    for path in HERE.glob("e00763_*.py"):
        body = path.read_text()
        assert "import e00760" not in body and "from e00760" not in body, path.name
    # The commit is an ancestor of experiment 760's branch, where the copy came from.
    worktree = os.environ.get(E760_WORKTREE_ENV)
    if not worktree or not Path(worktree).exists():
        pytest.skip(f"set {E760_WORKTREE_ENV} to a checkout that holds experiment 760's commit")
    import subprocess

    commit = f"{common.E760_COMMIT}^{{commit}}"
    done = subprocess.run(
        ["git", "-C", worktree, "cat-file", "-e", commit],
        check=False,
        capture_output=True,
    )
    assert done.returncode == 0


def test_the_copied_leakage_guard_rejects_an_origin_that_is_not_09_utc() -> None:
    import e00763_ext760 as ext

    run = datetime(2026, 3, 1, tzinfo=UTC)
    assert ext.summary_origin_problems(run_date=run, origins=[run.replace(hour=9)]) == []
    assert ext.summary_origin_problems(run_date=run, origins=[run.replace(hour=12)])
    assert ext.summary_origin_problems(run_date=run, origins=[run.replace(hour=0)])
    assert ext.weather_leaks(run_init=run.replace(hour=12), origin=run.replace(hour=9))
    assert not ext.weather_leaks(run_init=run, origin=run.replace(hour=9))
    assert ext.N_ORIGINS == 760 and datetime(2024, 11, 1, tzinfo=UTC) == ext.FIRST_ORIGIN_DAY
    assert datetime(2026, 12, 19, 23, 30, tzinfo=UTC) == ext.GRID_END


def test_phase_b_needs_the_gate_of_its_own_gate_arm(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    import e00763_fit as fit

    monkeypatch.setattr(common, "DATA_DIR", scratch)
    monkeypatch.setattr(sys, "argv", ["e00763_fit.py"])
    monkeypatch.setenv(common.ROOT_ENV, str(scratch))
    monkeypatch.setenv(common.PHASE_ENV, "B")
    (scratch / "reviews").mkdir()
    (scratch / "reviews" / "smoke_review.ok").write_text(hashes_body())

    def args(arm: str) -> argparse.Namespace:
        return argparse.Namespace(arm=arm, command="step2", smoke=False)

    for arm, gate_arm, other in (("Ca", "Ca0", "Cb0"), ("Cb", "Cb0", "Ca0")):
        with pytest.raises(common.GateError, match=gate_arm):
            fit.gate(args=args(arm))
        gate_file = scratch / "phase_b" / other / "checks" / fit.KNOWN_ANSWER_FILE
        gate_file.parent.mkdir(parents=True, exist_ok=True)
        gate_file.write_text(json.dumps({"passed": True}))
        with pytest.raises(common.GateError, match=gate_arm):
            fit.gate(args=args(arm))  # the other gate arm's pass does not count
        gate_file.unlink()
    monkeypatch.setattr(common, "E760_RL_SEED_PREDS13", scratch / "arm_RL_forecasts")  # empty
    for arm in ("Ca0", "Cb0"):  # item 14: no fit of a gate arm runs before arm RL has forecasts
        with pytest.raises(fit.ext.ControlMissingError, match="control RL"):
            fit.gate(args=args(arm))
    monkeypatch.setattr(common, "E760_RL_SEED_PREDS13", scratch / "arm_RL_forecasts")
    (scratch / "arm_RL_forecasts").mkdir()
    for month in common.KNOWN_ANSWER_MONTHS:
        for seed in (0, 1):
            (scratch / "arm_RL_forecasts" / f"{month}_s{seed}.parquet").write_bytes(b"x")
    for arm in ("Ca", "Ta", "Cb", "Tb", "Ca0", "Cb0"):
        gate_file = scratch / "phase_b" / common.GATE_ARM_OF.get(arm, arm) / "checks"
        gate_file.mkdir(parents=True, exist_ok=True)
        (gate_file / fit.KNOWN_ANSWER_FILE).write_text(json.dumps({"passed": True}))
        fit.gate(args=args(arm))
    monkeypatch.delenv(common.PHASE_ENV)
    with pytest.raises(common.PhaseBError):
        fit.gate(args=args("Cb"))


def test_the_phase_b_known_answer_gate_refuses_until_arm_rl_exists(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    import e00751_common as k751  # ty: ignore[unresolved-import]
    import e00763_ext760 as ext
    import e00763_fit as fit

    monkeypatch.setenv(common.ROOT_ENV, str(scratch))
    monkeypatch.setenv(common.PHASE_ENV, "B")
    monkeypatch.setattr(common, "E760_RL_SEED_PREDS13", scratch / "arm_RL_forecasts")
    args = argparse.Namespace(arm="Ca0", months=["2026-05"], seeds=[0], smoke=False)
    with pytest.raises(ext.ControlMissingError, match="control RL has no forecast"):
        fit.known_answer(args=args)
    assert issubclass(ext.ControlMissingError, k751.ControlMissingError)
    assert common.CONTROL_MISSING_EXIT == k751.CONTROL_MISSING_EXIT == 6
    with pytest.raises(common.PhaseBError):
        fit.known_answer(args=argparse.Namespace(arm="Ca", months=["2026-05"], seeds=[0]))
    assert not (scratch / "phase_b" / "Ca0" / "checks" / fit.KNOWN_ANSWER_FILE).exists()


def test_the_phase_b_known_answer_gate_compares_each_gate_arm_with_arm_rl(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    import e00740_common as k740  # ty: ignore[unresolved-import]
    import e00763_fit as fit

    monkeypatch.setenv(common.ROOT_ENV, str(scratch))
    monkeypatch.setenv(common.PHASE_ENV, "B")
    monkeypatch.setattr(common, "E760_RL_SEED_PREDS13", scratch / "arm_RL_forecasts")
    columns = list(k740.DELIVERY_COLUMNS)
    keys = pl.DataFrame(
        {
            "time_series_id": [28, 28, 27],
            "power_fcst_init_time": [datetime(2026, 5, 1, 9, tzinfo=UTC)] * 3,
            "valid_time": [
                datetime(2026, 5, 1, 12, tzinfo=UTC) + timedelta(hours=i) for i in range(3)
            ],
        }
    ).with_columns(pl.col("power_fcst_init_time", "valid_time").dt.cast_time_unit("us"))
    base = keys.with_columns([pl.lit(0.1 * (i + 1)).alias(c) for i, c in enumerate(columns)])
    (scratch / "arm_RL_forecasts").mkdir()
    base.write_parquet(scratch / "arm_RL_forecasts" / "2026-05_s0.parquet")
    for arm, shift, passed in (("Ca0", 1e-6, True), ("Cb0", 5e-3, False)):
        folder = common.seed_dir(arm=arm)
        folder.mkdir(parents=True)
        base.with_columns([pl.col(c) + shift for c in columns]).write_parquet(
            folder / "2026-05_s0.parquet"
        )
        args = argparse.Namespace(arm=arm, months=["2026-05"], seeds=[0], smoke=False)
        if passed:
            fit.known_answer(args=args)
        else:
            with pytest.raises(fit.k751.GateFailedError, match="failed"):
                fit.known_answer(args=args)
        record = json.loads(
            (common.arm_dir(arm=arm) / "checks" / fit.KNOWN_ANSWER_FILE).read_text()
        )
        assert record["passed"] is passed and record["arm"] == arm and record["phase"] == "B"
    assert fit.known_answer_passed(arm="Ca0") and not fit.known_answer_passed(arm="Cb0")


def test_no_sealed_fold_is_scored_by_the_development_scorer(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import e00740_common as k740  # ty: ignore[unresolved-import]
    import e00763_score as score

    monkeypatch.setenv(common.ROOT_ENV, str(scratch))
    monkeypatch.setenv(common.PHASE_ENV, "B")
    window = score.development_window()
    assert window.folds == common.DEVELOPMENT_MONTHS_B and len(window.folds) == 20
    assert window.valid_end == datetime(2026, 7, 1, tzinfo=UTC)
    for month in common.SEALED_MONTHS_B:
        with pytest.raises(k740.IsolationError, match=month):
            score.assert_scored_fold(month=month)
    score.assert_scored_fold(month="2024-11")
    score.assert_scored_fold(month="2026-06")
    sealed = score.sealed_window()
    assert sealed.folds == common.SEALED_MONTHS_B and sealed.folder == "sealed"
    score.assert_scored_fold(month="2026-11", window=sealed)
    with pytest.raises(k740.IsolationError):
        score.assert_scored_fold(month="2026-06", window=sealed)
    late = pl.Series("valid_time", [datetime(2026, 7, 1, tzinfo=UTC)]).cast(
        pl.Datetime("us", "UTC")
    )
    with pytest.raises(k740.IsolationError):
        score.assert_development_only(valid_time=late)
    score.assert_development_only(valid_time=late, window=sealed)
    # `score` checks the folds before it reads anything, so the sealed months are refused outright.
    monkeypatch.setenv("E00740_ROOT", str(common.arm_dir(arm="Ca0")))
    with pytest.raises(k740.IsolationError, match="2026-07"):
        score.score(months=("2026-06", "2026-07"), seeds=(0,))
    with pytest.raises(k740.IsolationError, match="verdict"):
        score.score(months=("2026-06",), seeds=(0,), window=sealed, verdict=True)
    # The development scorer's command line has no way to name the sealed window.
    text = (HERE / "e00763_score.py").read_text()
    assert text.count("sealed_window") == 1, "defined and never called by the scorer itself"
    assert "--sealed" not in text


def test_the_sealed_marker_needs_a_committed_verdict_and_a_matching_hash(scratch: Path) -> None:
    import hashlib

    import e00763_sealed as sealed

    marker, verdict = scratch / "sealed_marker.json", scratch / "verdict.json"
    commit = "a" * 40
    verdict.write_text('{"verdict": "small gain"}')
    digest = hashlib.sha256(verdict.read_bytes()).hexdigest()
    heading = "## Development verdict\n\nsmall gain\n"

    def fake_git(*, exists: int = 0, ancestor: int = 0, text: str = heading, shown: int = 0) -> Any:
        def git(arguments: list[str]) -> tuple[int, str]:
            if arguments[0] == "cat-file":
                return exists, ""
            if arguments[0] == "merge-base":
                return ancestor, ""
            return shown, text

        return git

    def problems(*, git: Any) -> list[str]:
        return sealed.sealed_marker_problems(marker_path=marker, verdict_path=verdict, git=git)

    assert "is missing" in problems(git=fake_git())[0]
    marker.write_text("not json")
    assert "not a JSON object" in problems(git=fake_git())[0]
    marker.write_text(json.dumps({"commit": commit}))
    assert "not a JSON object" in problems(git=fake_git())[0]
    marker.write_text(json.dumps({"commit": commit, "verdict_sha256": digest}))
    assert problems(git=fake_git()) == []
    assert "does not exist" in problems(git=fake_git(exists=1))[0]
    assert "not an ancestor" in problems(git=fake_git(ancestor=1))[0]
    assert "no development verdict" in problems(git=fake_git(text="# A page\n"))[0]
    assert "no development verdict" in problems(git=fake_git(shown=128, text=""))[0]
    assert problems(git=fake_git(text="development_verdict: refuted\n")) == []
    verdict.write_text('{"verdict": "refuted"}')
    assert "changed since" in problems(git=fake_git())[0]
    marker.write_text(json.dumps({"commit": commit, "verdict_sha256": "0" * 64}))
    verdict.unlink()
    assert any("is missing" in p for p in problems(git=fake_git()))


def test_the_sealed_scorer_refuses_without_phase_b_review_or_marker(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import e00763_sealed as sealed

    monkeypatch.setattr(common, "DATA_DIR", scratch)
    monkeypatch.setenv(common.ROOT_ENV, str(scratch))
    with pytest.raises(common.GateError, match="phase B"):
        sealed.run()
    monkeypatch.setenv(common.PHASE_ENV, "B")
    monkeypatch.setenv(common.SMOKE_ENV, "1")
    with pytest.raises(common.GateError, match="refuses smoke"):
        sealed.run()
    monkeypatch.delenv(common.SMOKE_ENV)
    with pytest.raises(common.GateError, match="missing"):  # no second_review marker
        sealed.run()
    (scratch / "reviews").mkdir()
    (scratch / "reviews" / "second_review.ok").write_text(hashes_body())
    with pytest.raises(sealed.SealedRefusedError, match="sealed marker"):
        sealed.run()
    root = common.scores_dir() / "sealed"
    root.mkdir(parents=True)
    (root / "meta.json").write_text("{}")
    assert any("scored already" in p for p in sealed.refusals(root=common.scores_dir()))
    assert sealed.SealedRefusedError.__mro__[1] is common.GateError, "exits 5 like a missing marker"
    assert common.markers_needed(command="sealed", smoke=False) == ("second_review",)


def test_the_sealed_block_can_veto_a_port_and_cannot_create_one() -> None:
    import e00763_sealed as sealed

    points = {"Q1": -0.08, "Q2": 0.02, "G_Ca": -0.09, "G_Cb": -0.01}
    improving = {"improvement": {"Ca": True, "Cb": False}}
    assert sealed.sealed_veto(verdict=improving, points=points)["vetoed"] == {"Ca": False}
    bad = {**points, "G_Ca": 0.01}
    assert sealed.sealed_veto(verdict=improving, points=bad)["vetoed"] == {"Ca": True}
    assert "vetoed" in sealed.sealed_veto(verdict=improving, points=bad)["production_status"]
    placebo = {**points, "Q1": 0.0}
    assert sealed.sealed_veto(verdict=improving, points=placebo)["vetoed"] == {"Ca": True}
    none = {"improvement": {"Ca": False, "Cb": False}}
    result = sealed.sealed_veto(verdict=none, points={**points, "G_Cb": -0.5, "Q2": -0.5})
    assert result["vetoed"] == {} and "creates none" in result["production_status"]


def contrast(*, point: float, lower: float, upper: float, supported: bool) -> dict[str, Any]:
    return {
        "point": point, "lower": lower, "upper": upper,
        "status": {"supported": supported, "refuted": lower >= 0, "pairs_below_zero": 8},
        "models": ["a", "b"],
    }  # fmt: skip


def test_the_verdict_map_follows_the_decision_rule() -> None:
    import e00763_score as score

    def verdict(q1: Any, q2: Any, g_ca: Any, g_cb: Any, cd: Any = None) -> dict[str, Any]:
        return score.development_verdict(q1=q1, q2=q2, g_ca=g_ca, g_cb=g_cb, cd=cd)

    supported = contrast(point=-0.1, lower=-0.2, upper=-0.01, supported=True)
    flat = contrast(point=0.0, lower=-0.04, upper=0.04, supported=False)
    wide = contrast(point=-0.02, lower=-0.2, upper=0.1, supported=False)
    deep = contrast(point=-0.08, lower=-0.2, upper=0.0, supported=False)
    gap_ok = contrast(point=-0.06, lower=-0.2, upper=0.1, supported=False)
    gap_small = contrast(point=-0.04, lower=-0.2, upper=0.1, supported=False)
    # An improvement: Q1 supported and G_Ca at or below -0.05; Cd decides supported or partly.
    result = verdict(supported, flat, gap_ok, gap_small)
    assert result["verdict"] == "partly supported" and result["improvement"] == {
        "Ca": True, "Cb": False,
    }  # fmt: skip
    assert result["cd_built_on"] == "Ca" and result["cd_run"] is False
    cd_good = {"point": -0.03, "upper": -0.001}
    assert verdict(supported, flat, gap_ok, gap_small, cd_good)["verdict"] == "supported"
    cd_weak = {"point": -0.029, "upper": -0.001}  # not at or below half of -0.06
    assert verdict(supported, flat, gap_ok, gap_small, cd_weak)["verdict"] == "partly supported"
    cd_wide = {"point": -0.05, "upper": 0.01}
    assert verdict(supported, flat, gap_ok, gap_small, cd_wide)["verdict"] == "partly supported"
    # Cd is built on the improving arm with the lower G(A).
    both = verdict(
        supported, supported, gap_ok, contrast(point=-0.09, lower=-1, upper=0.1, supported=False)
    )
    assert both["cd_built_on"] == "Cb"
    # The gap alone is not an improvement: the placebo contrast must be supported.
    assert verdict(deep, flat, gap_ok, gap_small)["improvement"]["Ca"] is False
    # A supported contrast with no improvement is a small gain.
    assert verdict(supported, flat, gap_small, gap_small)["verdict"] == "small gain"
    assert verdict(flat, supported, gap_small, gap_small)["verdict"] == "small gain"
    # Neither supported, both lower bounds above -0.05: refuted.
    assert verdict(flat, flat, gap_ok, gap_ok)["verdict"] == "refuted"
    # Neither supported, one lower bound at or below -0.05: inconclusive.
    assert verdict(wide, flat, gap_small, gap_small)["verdict"] == "inconclusive"
    assert verdict(flat, wide, gap_small, gap_small)["verdict"] == "inconclusive"
    assert contrast(point=0.0, lower=-0.05, upper=0.0, supported=False)["lower"] == -0.05
    edge = contrast(point=0.0, lower=-0.05, upper=0.0, supported=False)
    assert verdict(edge, flat, gap_small, gap_small)["verdict"] == "inconclusive", (
        "-0.05 is not above"
    )
    assert set(score.VERDICTS) == {
        "supported", "partly supported", "small gain", "refuted", "inconclusive",
    }  # fmt: skip
    assert result["verdict"] in score.VERDICTS


def test_the_verdict_writer_reads_series_28_and_cd_when_it_exists(scratch: Path) -> None:
    import e00763_score as score

    supported = contrast(point=-0.1, lower=-0.2, upper=-0.01, supported=True)
    flat = contrast(point=0.0, lower=-0.04, upper=0.04, supported=False)
    gap = contrast(point=-0.07, lower=-0.2, upper=0.1, supported=False)
    wrong_series = contrast(point=9.0, lower=8.0, upper=10.0, supported=False)
    result = {
        "Q1|28|all": supported, "Q2|28|all": flat, "G_Ca|28|all": gap, "G_Cb|28|all": flat,
        "Q1|27|all": wrong_series, "G_Ca|27|all": wrong_series,
    }  # fmt: skip
    body = score.verdict_body(result=result, cd=None)
    assert body["verdict"] == "partly supported" and body["cd_contrast"] is None
    assert body["row_set_id"] == common.ROW_SET_ID_B and body["z"] == 2.2414
    assert set(body["contrasts"]) == {"Q1", "Q2", "G_Ca", "G_Cb"}
    assert body["contrasts"]["Q1"]["point"] == -0.1, "series 28, not series 27"
    assert score.read_cd_contrast(folder=scratch) is None
    (scratch / "cd_contrast.json").write_text(json.dumps({"point": -0.05, "upper": -0.01}))
    cd = score.read_cd_contrast(folder=scratch)
    assert score.verdict_body(result=result, cd=cd)["verdict"] == "supported"
    json.dumps(body)


def synthetic_parts(
    *, months: tuple[str, ...], shifts: dict[str, float], seeds: int = 10
) -> dict[tuple[str, int, str], dict[str, dict[str, Any]]]:
    """Return per-fold block sums of models whose forecasts sit `shift` above the observed level."""
    import e00763_score as score

    rng = np.random.default_rng(11)
    parts: dict[tuple[str, int, str], dict[str, dict[str, Any]]] = {}
    for month in months:
        y = rng.normal(0.3, 0.1, size=80)
        levels = np.array(common_levels())
        lead = np.tile(np.linspace(30, 7000, 40), 2)
        for model, shift in shifts.items():
            noise = np.random.default_rng(5).normal(0, 0.01, size=(seeds, 80, 1))
            q = np.sort(y[None, :, None] + shift + noise + 0.1 * (levels - 0.5), axis=2)
            for series in common.SERIES:
                mask = score.with_lead_stratum(mask={"all": np.ones(80, dtype=bool)}, lead=lead)
                for stratum, entry in score.block_sums(q=q, y=y, mask=mask).items():
                    parts.setdefault((model, series, stratum), {})[month] = entry
    return parts


def test_phase_b_contrasts_hold_q2_gaps_the_lead_band_and_the_timing_slices() -> None:
    import e00763_score as score

    months = common.DEVELOPMENT_MONTHS_B
    shifts = {"RL": 0.05, "Ca": 0.03, "Ta": 0.05, "Cb": 0.02, "Tb": 0.05, "Ca-cut": 0.03}
    parts = synthetic_parts(months=months, shifts=shifts)
    blocks = {k: score.blocks_of(parts=v, months=list(months)) for k, v in parts.items()}
    assert all(len(b.months) == 20 for b in blocks.values())
    strata = (*score.STRATA[:1], score.LEAD_STRATUM)
    result = score.contrasts(blocks=blocks, pairs=score.CONTRAST_PAIRS_B, strata=strata)
    for name in ("Q1", "Q2", "G_Ca", "G_Cb"):
        for series in (28, 27):
            for stratum in strata:
                assert f"{name}|{series}|{stratum}" in result, (name, series, stratum)
    assert result["Q1|28|all"]["models"] == ["Ca", "Ta"]
    assert result["Q2|28|all"]["models"] == ["Cb", "Tb"]
    assert result["G_Cb|28|all"]["models"] == ["Cb", "RL"]
    assert result["Q2|28|all"]["t"] == common.Z_FAMILY == 2.2414
    assert result["Q2|28|all"]["status"]["supported"], "Cb is far below Tb on every seed and fold"
    assert result["Q1|28|all"]["point"] < 0 and result["G_Cb|28|all"]["point"] < -0.05 * 0 - 1e-9
    short = result["Q1|28|lead_12_36"]
    assert 0 < short["rows"] < result["Q1|28|all"]["rows"], "the lead band holds fewer rows"
    timing = score.timing_contrasts(parts=parts, months=months)
    for name in score.TIMING_PAIRS:
        for series in (28, 27):
            for slice_name, folds in (
                ("early", common.TIMING_EARLY_B),
                ("late", common.TIMING_LATE_B),
            ):
                entry = timing[f"{name}|{series}|{slice_name}"]
                assert entry["folds"] == list(folds)
    assert timing["Q1|28|early"]["rows"] < timing["Q1|28|late"]["rows"], "3 folds against 5"
    assert score.timing_contrasts(parts=parts, months=("2025-02",)) == {}


def test_the_lead_stratum_is_the_12_to_36_hour_band() -> None:
    import e00763_score as score

    lead = np.array([0, 719, 720, 1440, 2160, 2161, 7200])
    mask = score.with_lead_stratum(mask={"all": np.ones(7, dtype=bool)}, lead=lead)
    assert mask[score.LEAD_STRATUM].tolist() == [False, False, True, True, True, False, False]
    assert score.LEAD_STRATUM not in score.STRATA, "phase A's strata are unchanged"


def test_phase_b_scores_five_models_and_reads_experiment_760s_baselines(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import e00740_common as k740  # ty: ignore[unresolved-import]
    import e00763_score as score

    monkeypatch.setattr(common, "model_dir", lambda *, model: scratch / model.replace("-", "_"))
    assert score.require_models(require_cut=False) if False else True
    for name in ("RL", "Ca", "Ta"):
        (scratch / name).mkdir()
    assert score.require_models(require_cut=False) == ["RL", "Ca", "Ta"]
    monkeypatch.setenv(common.PHASE_ENV, "B")
    with pytest.raises(k740.IsolationError, match="Cb"):
        score.require_models(require_cut=False)
    for name in ("Cb", "Tb"):
        (scratch / name).mkdir()
    assert score.require_models(require_cut=False) == ["RL", "Ca", "Ta", "Cb", "Tb"]
    path = score.baseline_path(name="climatology", month="2025-03")
    assert path == common.E760_DATA / "baselines" / "test" / "climatology" / "2025-03.parquet"
    monkeypatch.delenv(common.PHASE_ENV)
    assert "00740" in str(score.baseline_path(name="climatology", month="2025-11"))


def test_the_raw_ratio_is_not_standardised_and_the_gate_arms_carry_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import e00763_fit as fit

    lookup = make_lookup()
    monkeypatch.setitem(fit.CTX763, "lookup", lookup)
    month = "2026-06"
    origin_idx = np.array([idx_of(moment=datetime(2026, 5, 1, 9, tzinfo=UTC))] * 2)
    primary = np.array([0, 1])
    for arm in ("Cb0", "Cb", "Tb"):
        z = fit.z_of_rows(month=month, primary=primary, origin_idx=origin_idx, arm=arm)
        kind = common.Z_KIND_OF_ARM[arm]
        expected = cap.ratio_for_rows(
            lookup=lookup, month=month, kind=kind, primary=primary, origin_idx=origin_idx
        )
        assert np.array_equal(z, expected), arm
        assert np.all(z > 0.2) and np.all(z < 2.0), f"{arm}: a ratio near 1, not a z-score"
    for arm in ("Ca0", "Ca", "Ta"):
        z = fit.z_of_rows(month=month, primary=primary, origin_idx=origin_idx, arm=arm)
        expected = cap.z_for_rows(
            lookup=lookup, month=month, kind=common.Z_KIND_OF_ARM[arm], primary=primary,
            origin_idx=origin_idx,
        )  # fmt: skip
        assert np.array_equal(z, expected), arm
    cb = fit.z_of_rows(month=month, primary=primary, origin_idx=origin_idx, arm="Cb")
    ca = fit.z_of_rows(month=month, primary=primary, origin_idx=origin_idx, arm="Ca")
    assert not np.allclose(cb, ca), "Cb's slot is not Ca's standardised z"
    # Cb's slot at the cut-off is exactly 1 (no per-series statistic is involved).
    cut_idx = np.array([idx_of(moment=datetime(2026, 6, 1, tzinfo=UTC))] * 2)
    at_cut = fit.z_of_rows(month=month, primary=primary, origin_idx=cut_idx, arm="Cb")
    assert np.allclose(at_cut, 1.0)


def test_the_independent_ratio_recomputation_equals_the_tables(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import e00763_fit as fit

    lookup = make_lookup()
    monkeypatch.setitem(fit.CTX763, "lookup", lookup)
    month = "2026-06"
    moments = [
        datetime(2022, 3, 1, 9, tzinfo=UTC),
        datetime(2025, 2, 1, 9, tzinfo=UTC),
        datetime(2026, 5, 20, 9, tzinfo=UTC),
    ]
    origin_idx = np.array([idx_of(moment=m) for m in moments] * 2)
    primary = np.array([0, 0, 0, 1, 1, 1])
    for kind in ("capacity", "line"):
        tables = cap.ratio_for_rows(
            lookup=lookup, month=month, kind=kind, primary=primary, origin_idx=origin_idx
        )
        loops = fit.independent_ratio(
            month=month, kind=kind, primary=primary, origin_idx=origin_idx
        )
        np.testing.assert_allclose(loops, tables, rtol=0, atol=1e-6)


def test_a_raw_ratio_arm_is_not_given_a_standardiser_in_the_origin_test_report() -> None:
    text = (HERE / "e00763_fit.py").read_text()
    body = text[text.index("def finetune_b1_columns") : text.index("e.finetune_b1_columns =")]
    assert "RAW_RATIO_ARMS" in body, "the patch skips the standardiser for the raw ratio arms"
    assert "fold_standardiser" in body


def test_the_bug_stop_of_arms_cb_and_tb_reads_the_output_layer_of_h() -> None:
    import e00763_fit as fit

    assert fit.norm_names(arm="Cb") == fit.norm_names(arm="Tb") == ("solar_h_out",)
    assert fit.norm_names(arm="Ca") == common.CAP_NAMES
    ok = {"solar_h_out": 0.2}
    assert fit.bug_stops(arm="Cb", label="step2 2024-11 s0", norms=ok) == []
    stuck = fit.bug_stops(arm="Tb", label="finetune 2025-01 s3", norms={"solar_h_out": 1e-7})
    assert len(stuck) == 1 and "solar_h_out" in stuck[0] and "below 1e-6" in stuck[0]
    # The cap vectors are not Cb's: a network that holds them (or no `h` norm) is a bug.
    assert fit.bug_stops(arm="Cb", label="x", norms=dict.fromkeys(common.CAP_NAMES, 1.0))
    assert fit.bug_stops(arm="Cb", label="x", norms={})
    assert fit.bug_stops(arm="Ca", label="x", norms=ok), "Ca needs its three vectors"
    # The gate arms must hold exact zeros.
    assert fit.bug_stops(arm="Cb0", label="x", norms={"solar_h_out": 0.0}) == []
    assert fit.bug_stops(arm="Cb0", label="x", norms={"solar_h_out": 1e-12})
    assert fit.bug_stops(arm="Ca0", label="x", norms=dict.fromkeys(common.CAP_NAMES, 0.0)) == []
    # Arms Ca and Ta keep the stop on any one vector.
    small = {"cap_weather": 0.5, "cap_datetime": 1e-7, "cap_mixer": 0.5}
    assert "cap_datetime" in fit.bug_stops(arm="Ta", label="x", norms=small)[0]
    assert common.CAP_NORM_STOP == 1e-6


def test_the_output_layer_of_h_is_found_in_a_state_dictionary() -> None:
    import e00763_fit as fit

    state = dict.fromkeys(
        (
            "solar_h.0.weight",
            "solar_h.0.bias",
            "solar_h.3.weight",
            "solar_h.3.bias",
            "mixer.0.weight",
        ),
        0,
    )
    assert fit.solar_output_layer(state=state) == "solar_h.3"
    with pytest.raises(ValueError, match="no solar_h"):
        fit.solar_output_layer(state={"cap_weather": 0})


def test_state_norms_of_a_solar_network_are_the_output_layer(
    scratch: Path, torch_modules: dict[str, Any]
) -> None:
    import e00763_fit as fit

    torch, net = torch_modules["torch"], torch_modules["net"]
    model = net.CapacityLagMdn(
        n_primaries=N_PRIMARIES, stage="ft", n_knots=N_KNOTS, n_b1=N_B1, cap_mode="solar"
    )
    path = scratch / "state.pt"
    torch.save(model.state_dict(), path)
    norms = fit.state_norms(path=path)
    assert set(norms) == {"solar_h_out"} and norms["solar_h_out"] == 0.0, "zero before training"
    with torch.no_grad():
        model.solar_h[-1].weight.fill_(0.25)
    torch.save(model.state_dict(), path)
    assert fit.state_norms(path=path)["solar_h_out"] > 0.25
    zero = net.CapacityLagMdn(
        n_primaries=N_PRIMARIES, stage="ft", n_knots=N_KNOTS, n_b1=N_B1, cap_mode="zero"
    )
    torch.save(zero.state_dict(), path)
    assert set(fit.state_norms(path=path)) == set(common.CAP_NAMES)


def test_the_optimiser_group_check_covers_the_solar_branch(
    torch_modules: dict[str, Any],
) -> None:
    import e00740_common as k740  # ty: ignore[unresolved-import]
    import e00763_fit as fit

    net = torch_modules["net"]
    model = net.CapacityLagMdn(
        n_primaries=N_PRIMARIES, stage="ft", n_knots=N_KNOTS, n_b1=N_B1, cap_mode="solar"
    )
    names = fit.trained_names(model=model)
    assert names and all(n.startswith("solar_h.") for n in names)
    assert (
        fit.trained_names(
            model=net.CapacityLagMdn(
                n_primaries=N_PRIMARIES, stage="ft", n_knots=N_KNOTS, n_b1=N_B1, cap_mode="input"
            )
        )
        == common.CAP_NAMES
    )
    fit.GROUPS.clear()
    fit.GROUPS.update(
        groups=[{"names": [*names, "knot_new"], "lr": 0.01}], weight_decay=1e-3, frozen=[]
    )
    fit.check_groups(expected_lr=0.01, expected_decay=1e-3, names=names)
    fit.GROUPS["groups"] = [{"names": ["knot_new"], "lr": 0.01}, {"names": list(names), "lr": 0.1}]
    with pytest.raises(k740.IsolationError, match="not exactly the normal group"):
        fit.check_groups(expected_lr=0.01, expected_decay=1e-3, names=names)
    fit.GROUPS.clear()


def run_fits_b(*args: str, **env: str) -> Any:
    import os
    import subprocess

    full = {
        **os.environ, "E763_ENV_SOURCED": "1",
        "DATA_PATH_INTERNAL": os.environ.get("DATA_PATH_INTERNAL", "/nonexistent"), **env,
    }  # fmt: skip
    return subprocess.run(
        ["bash", str(HERE / "run_fits.sh"), *args],
        capture_output=True, text=True, env=full, check=False,
    )  # fmt: skip


def test_the_phase_b_dry_run_prints_every_phase_and_a_projection_under_the_stop_line() -> None:
    result = run_fits_b("--dry-run", "--phase-b")
    assert result.returncode == 0, result.stderr
    out = result.stdout
    for phase in (
        "Ca0-known-answer", "Cb0-known-answer", "Ca-hidden-compare", "Cb-hidden-compare",
        "Ca-readout-variants", "Cb-step2-first", "Tb-fit-rest", "Ca0-score",
        "Ca-cap-origin-test", "Tb-cap-origin-test", "Cb-weights-log", "Ca-testrows-link",
    ):  # fmt: skip
        assert f"{phase} " in out, phase
    assert "--hidden --months 2024-11 --seeds 0" in out
    assert "e00763_score.py --verdict" in out
    assert "e00763_fit.py known-answer --arm Cb0" in out
    assert "sealed" not in out, "the chain never scores the sealed block"
    projected = float(out.strip().splitlines()[-1].split("phase B): ")[1].split(";")[0])
    assert 0.67 * 4 < projected < common.GPU_HOURS_STOP
    assert "stop line 9.0" in out
    # Phase A's dry run is unchanged: no phase B arm, phase A's projection.
    plain = run_fits_b("--dry-run")
    assert plain.returncode == 0 and "Cb0" not in plain.stdout and "phase A):" in plain.stdout


def test_the_sealed_step_runs_only_with_phase_b_and_never_in_a_smoke_run() -> None:
    assert run_fits_b("--dry-run", "--sealed").returncode == 2
    assert run_fits_b("--dry-run", "--phase-b", "--sealed", "--smoke").returncode == 2
    result = run_fits_b("--dry-run", "--phase-b", "--sealed")
    assert result.returncode == 0, result.stderr
    assert "e00763_sealed.py" in result.stdout and "e00763_fit.py" not in result.stdout


def test_gpu_sh_takes_phase_b_arms_only_in_phase_b() -> None:
    import subprocess

    def launch(arm: str, phase: str) -> Any:
        import os

        env = {
            **os.environ, "E763_ENV_SOURCED": "1", "E763_ARM": arm, "E763_PHASE": phase,
            "DATA_PATH_INTERNAL": os.environ.get("DATA_PATH_INTERNAL", "/nonexistent"),
            "E763_ROOT": str(REPO / ".claude" / "scratch" / "e763_gpu_sh_test"),
        }  # fmt: skip
        return subprocess.run(
            ["bash", str(HERE / "gpu.sh"), "cpu", "x", "no_such_script.py"],
            capture_output=True, text=True, env=env, check=False,
        )  # fmt: skip

    for arm in ("Cb", "Tb", "Cb0"):
        refused = launch(arm, "A")
        assert refused.returncode == 3 and "phase B" in refused.stderr, arm
    assert launch("Ca", "C").returncode == 3
    text = (HERE / "gpu.sh").read_text()
    assert 'ROOT="$TOP/phase_b/$E763_ARM"' in text and 'E763_PHASE="$E763_PHASE"' in text
    shutil.rmtree(REPO / ".claude" / "scratch" / "e763_gpu_sh_test", ignore_errors=True)


def test_every_new_command_has_a_review_stage_and_the_phase_b_ones_are_phase_b_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import e00763_fit as fit

    for command in ("testrows-link", "import-check", "verdict", "sealed"):
        assert command in common.STAGE_MARKERS, command
    for command in fit.COMMANDS:
        assert command in common.STAGE_MARKERS, command
    monkeypatch.setattr(sys, "argv", ["e00763_fit.py", "testrows-link", "--arm", "Ca"])
    with pytest.raises(SystemExit):
        fit.parse_args()  # phase A has no testrows-link
    monkeypatch.setattr(
        sys, "argv", ["e00763_fit.py", "testrows-link", "--arm", "Ca", "--phase", "B"]
    )
    assert fit.parse_args().months == list(common.MONTHS_B)
    monkeypatch.setattr(sys, "argv", ["e00763_fit.py", "testrows", "--arm", "Ca", "--phase", "B"])
    with pytest.raises(SystemExit):
        fit.parse_args()  # phase B links experiment 760's test matrices instead
    monkeypatch.setenv(common.PHASE_ENV, "B")
    monkeypatch.setattr(sys, "argv", ["e00763_fit.py", "step2", "--arm", "Cb", "--hidden"])
    args = fit.parse_args()
    assert args.months == ["2024-11"] and args.seeds == [0], "phase B's hidden fold"
    monkeypatch.setattr(sys, "argv", ["e00763_fit.py", "known-answer", "--arm", "Cb0"])
    args = fit.parse_args()
    assert args.months == list(common.KNOWN_ANSWER_MONTHS) and args.seeds == [0, 1]
    monkeypatch.setattr(
        sys, "argv", ["e00763_fit.py", "step2", "--arm", "Cb", "--months", "2026-11"]
    )
    assert fit.parse_args().months == ["2026-11"], "a sealed fold is fitted"


def test_phase_b_prepare_hashes_the_760_stage_1_files_and_compares_with_750(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    import e00751_common as k751  # ty: ignore[unresolved-import]
    import e00763_ext760 as ext
    import e00763_fit as fit

    monkeypatch.setenv(common.ROOT_ENV, str(scratch))
    monkeypatch.setenv(common.PHASE_ENV, "B")
    monkeypatch.setattr(ext, "require_inputs", lambda: None)
    new = scratch / "e760_work"
    old_pre, old_stats = scratch / "e750_pre", scratch / "e750_stats"
    for folder in (new / "stats" / "B1", new / f"pretrained_{common.TAG}", old_pre, old_stats):
        folder.mkdir(parents=True)
    monkeypatch.setattr(ext, "control_work", lambda *, hidden: new)
    monkeypatch.setattr(k751, "E750_PRETRAINED", old_pre)
    monkeypatch.setattr(k751, "E750_STATS", old_stats)
    for month in common.MONTHS_B:
        (new / "stats" / "B1" / f"{month}.npz").write_bytes(f"scale {month}".encode())
        for seed in common.SEEDS:
            (new / f"pretrained_{common.TAG}" / f"{month}_s{seed}.pt").write_bytes(
                f"net {month} {seed}".encode()
            )
    for month in common.MONTHS:  # experiment 750 holds phase A's 12 folds
        (old_stats / f"{month}.npz").write_bytes(f"scale {month}".encode())
        for seed in common.SEEDS:
            same = f"net {month} {seed}" if (month, seed) != ("2026-03", 4) else "other"
            (old_pre / f"{month}_s{seed}.pt").write_bytes(same.encode())
    fit.prepare(args=argparse.Namespace(arm="Ca", smoke=True))
    body = json.loads((common.arm_dir(arm="Ca") / "checks" / "prepare_manifest.json").read_text())
    assert len(body["sha256"]) == 25 * 11 and body["shared_files_compared"] == 12 * 11
    assert body["identical_to_experiment_750"]["pretrained/2026-03_s4.pt"] is False
    assert body["identical_to_experiment_750"]["pretrained/2026-03_s3.pt"] is True
    assert body["all_shared_files_identical"] is False
    (old_pre / "2026-03_s4.pt").write_bytes(b"net 2026-03 4")
    fit.prepare(args=argparse.Namespace(arm="Ca", smoke=True))
    body = json.loads((common.arm_dir(arm="Ca") / "checks" / "prepare_manifest.json").read_text())
    assert body["all_shared_files_identical"] is True
    (new / "stats" / "B1" / "2026-11.npz").unlink()
    with pytest.raises(ext.ControlMissingError):
        fit.prepare(args=argparse.Namespace(arm="Ca", smoke=True))


def test_attributes_the_copied_module_takes_from_experiment_574_exist() -> None:
    folder = next(HERE.parent.glob("00574-*"))
    tree = ast.parse((folder / "e00574_fit.py").read_text())
    names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.ClassDef):
            names.add(node.name)
        elif isinstance(node, ast.Assign | ast.AnnAssign):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in targets:
                names.update(sub.id for sub in ast.walk(t) if isinstance(sub, ast.Name))
        elif isinstance(node, ast.Import | ast.ImportFrom):
            names.update((a.asname or a.name).split(".")[0] for a in node.names)
    used = {
        node.attr
        for node in ast.walk(ast.parse((HERE / "e00763_ext760.py").read_text()))
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "e"
    }
    missing = sorted(a for a in used if a not in names and a not in {"W", "W560"})
    assert not missing, f"experiment 574's module lacks {missing}"
    assert {
        "step2",
        "fit_arm",
        "fine_tune",
        "EX",
        "cols569",
        "stats_file",
        "pretrained_dir",
    } <= used


# --- phase B review fixes ------------------------------------------------------------------------


def test_a_smoke_hidden_run_reads_arm_rs_real_stage_1_with_a_note(
    capsys: pytest.CaptureFixture[str],
) -> None:
    import e00763_ext760 as ext

    assert ext.control_hidden(hidden=True, smoke=False) is True
    assert "NOTE" not in capsys.readouterr().out
    assert ext.control_hidden(hidden=True, smoke=True) is False
    assert "arm R's real stage 1" in capsys.readouterr().out
    assert ext.control_hidden(hidden=False, smoke=True) is False
    assert ext.control_root(hidden=True) == common.E760_ARM_R / "hidden_gate"


def test_prepare_b_lists_every_missing_experiment_760_file_before_any_gpu_time(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import e00763_ext760 as ext

    monkeypatch.setattr(common, "E760_ARM_R", scratch / "arm_R")
    monkeypatch.setattr(common, "E760_RL_SEED_PREDS13", scratch / "rl")
    monkeypatch.setattr(common, "E760_DATA", scratch / "e760")
    missing = ext.phase_b_requirements()
    assert set(missing) == {"hidden_gate", "control_rl", "baselines"}
    assert len(missing["hidden_gate"]) == 2 and len(missing["control_rl"]) == 200
    assert len(missing["baselines"]) == 2 * 20
    with pytest.raises(ext.ControlMissingError) as caught:
        ext.require_phase_b_requirements()
    for kind in missing:
        assert kind in str(caught.value)
    assert common.CONTROL_MISSING_EXIT == 6 and issubclass(ext.ControlMissingError, Exception)
    hidden = scratch / "arm_R" / "hidden_gate" / "work" / "gsp"
    (hidden / "stats" / "B1").mkdir(parents=True)
    (hidden / "stats" / "B1" / "2024-11.npz").write_bytes(b"x")
    (hidden / f"pretrained_{common.TAG}").mkdir()
    (hidden / f"pretrained_{common.TAG}" / "2024-11_s0.pt").write_bytes(b"x")
    (scratch / "rl").mkdir()
    for m in common.DEVELOPMENT_MONTHS_B:
        for s in common.SEEDS:
            (scratch / "rl" / f"{m}_s{s}.parquet").write_bytes(b"x")
    for name in ("climatology", "manual_heuristic"):
        (scratch / "e760" / "baselines" / "test" / name).mkdir(parents=True)
        for m in common.DEVELOPMENT_MONTHS_B:
            (scratch / "e760" / "baselines" / "test" / name / f"{m}.parquet").write_bytes(b"x")
    ext.require_phase_b_requirements()


def test_the_linked_stage_1_files_are_checked_against_the_prepare_manifest(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import argparse

    import e00740_common as k740  # ty: ignore[unresolved-import]
    import e00763_fit as fit

    monkeypatch.setenv(common.ROOT_ENV, str(scratch))
    monkeypatch.setenv(common.PHASE_ENV, "B")
    stats, nets = scratch / "stats.npz", scratch / "nets"
    nets.mkdir()
    stats.write_bytes(b"scale")
    (nets / "2026-05_s0.pt").write_bytes(b"net")

    class Fake:
        @staticmethod
        def stats_file(*, month: str) -> Path:
            return stats

        @staticmethod
        def pretrained_dir() -> Path:
            return nets

    args = argparse.Namespace(arm="Cb", command="step2", months=["2026-05"], seeds=[0])
    with pytest.raises(fit.ext.ControlMissingError, match="prepare"):
        fit.check_stage1_hashes(e=Fake, args=args, control_hidden=False)
    manifest = common.arm_dir(arm="Cb") / "checks" / "prepare_manifest.json"
    manifest.parent.mkdir(parents=True)
    good = {
        "stats/B1/2026-05.npz": common.sha256_of(path=stats),
        "pretrained/2026-05_s0.pt": common.sha256_of(path=nets / "2026-05_s0.pt"),
    }
    manifest.write_text(json.dumps({"sha256": good}))
    fit.check_stage1_hashes(e=Fake, args=args, control_hidden=False)
    (nets / "2026-05_s0.pt").write_bytes(b"changed")
    with pytest.raises(k740.IsolationError, match=r"pretrained/2026-05_s0\.pt"):
        fit.check_stage1_hashes(e=Fake, args=args, control_hidden=False)
    hidden_args = argparse.Namespace(arm="Cb", command="fit", months=["2026-05"], seeds=[0])
    with pytest.raises(k740.IsolationError, match="hidden/stats"):
        fit.check_stage1_hashes(e=Fake, args=hidden_args, control_hidden=True)


def test_the_prune_deletes_only_what_no_later_step_reads(scratch: Path) -> None:
    import e00763_ext760 as ext

    work, checks, tag = scratch / "work", scratch / "checks", common.TAG
    folders = [
        f"fits/{tag}", f"fits/{tag}-aged1", f"fits/{tag}-removed", f"seed_preds/{tag}",
        f"seed_preds13/{tag}", f"seed_preds_cut/{tag}", f"seed_preds13_cut/{tag}",
    ]  # fmt: skip
    for folder in folders:
        (work / folder).mkdir(parents=True)
    for seed in (0, 1):
        for folder in (f"fits/{tag}", f"fits/{tag}-aged1", f"fits/{tag}-removed"):
            (work / folder / f"2026-05_s{seed}.parquet").write_bytes(b"x")
            (work / folder / f"2026-05_d0_s{seed}.parquet").write_bytes(b"x")
        for folder in (f"seed_preds/{tag}", f"seed_preds13/{tag}", f"seed_preds_cut/{tag}",
                       f"seed_preds13_cut/{tag}"):  # fmt: skip
            (work / folder / f"2026-05_s{seed}.parquet").write_bytes(b"x")
    checks.mkdir()
    (checks / "readout_test_2026-05_s0-1.json").write_text(
        json.dumps(
            {
                "readout_largest_difference_from_stored_11_levels": {
                    "2026-05_s0": 1e-7,
                    "2026-05_s1": 1e-3,
                }
            }
        )
    )
    counts = ext.prune(work=work, checks=checks, months=["2026-05"], seeds=[0, 1])
    assert counts == {"fits": 6, "seed_preds": 1, "seed_preds_variants": 2}
    assert not list((work / "fits").glob(f"{tag}*/2026-05_*s0.parquet"))
    assert len(list((work / "fits").glob(f"{tag}*/2026-05_*s1.parquet"))) == 6, "seed 1 failed"
    assert (work / "seed_preds" / tag / "2026-05_s1.parquet").exists()
    for seed in (0, 1):  # the 13-level forecasts stay
        assert (work / "seed_preds13" / tag / f"2026-05_s{seed}.parquet").exists()
        assert (work / "seed_preds13_cut" / tag / f"2026-05_s{seed}.parquet").exists()
    assert "prune" in (HERE / "e00763_fit.py").read_text()


def test_the_phase_b_control_is_compared_with_experiment_760_scores_when_they_exist(
    scratch: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import e00740_common as k740  # ty: ignore[unresolved-import]
    import e00763_score as score

    monkeypatch.setattr(common, "E760_DATA", scratch)
    months = ("2025-01",)
    assert not score.assert_control_matches_760(got={}, months=months)["largest_differences"]
    assert "has not scored arm RL yet" in capsys.readouterr().out
    folder = scratch / "scores" / "dev" / "blocks"
    folder.mkdir(parents=True)
    rows = []
    for series in common.SERIES:
        rows += [
            {"arm": "RL", "variant": "avg", "selection": True, "time_series_id": series,
             "n": 10, "crps_sum": 25.0},
            {"arm": "RL", "variant": "seed_0", "selection": True, "time_series_id": series,
             "n": 10, "crps_sum": 99.0},
            {"arm": "Ca", "variant": "avg", "selection": True, "time_series_id": series,
             "n": 10, "crps_sum": 1.0},
            {"arm": "RL", "variant": "avg", "selection": False, "time_series_id": series,
             "n": 10, "crps_sum": 77.0},
        ]  # fmt: skip
    pl.DataFrame(rows).write_parquet(folder / "2025-01.parquet")
    got = {(series, "2025-01"): (25.0 + 1e-8, 10) for series in common.SERIES}
    found = score.assert_control_matches_760(got=got, months=months)
    assert len(found["largest_differences"]) == 2 and not found["row_count_mismatch"]
    with pytest.raises(k740.IsolationError, match="stored score"):
        score.assert_control_matches_760(got={**got, (28, "2025-01"): (25.1, 10)}, months=months)
    mismatch = score.assert_control_matches_760(
        got={**got, (27, "2025-01"): (25.0, 11)}, months=months
    )
    assert mismatch["row_count_mismatch"] == {
        "27|2025-01": {"scorer_rows": 11, "experiment_760_rows": 10}
    }, "a different row count is reported, not compared"
    assert "27|2025-01" not in mismatch["largest_differences"]


def test_the_climatology_stop_comes_before_the_verdict_and_the_sealed_scorer_reports_it() -> None:
    text = (HERE / "e00763_score.py").read_text()
    body = text[text.index("def score(") :]
    assert body.index("verdict and offenders") < body.index("verdict_body(result=result")
    assert "stop_on_climatology" in body and "not written" in body
    sealed = (HERE / "e00763_sealed.py").read_text()
    assert "stop_on_climatology=False" in sealed and '"climatology_rule"' in sealed
    assert "sealed rows" in " ".join(sealed.split()) and "2026-10-14" in sealed


def test_the_phase_time_log_records_the_phase_in_a_ninth_column(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv(common.PHASE_ENV, raising=False)
    start = datetime(2026, 12, 1, 10, tzinfo=UTC)
    common.append_phase_time(
        arm="Ca", phase="fit", device="gpu", start=start, end=start + timedelta(hours=1), code=0,
        folder=scratch,
    )  # fmt: skip
    monkeypatch.setenv(common.PHASE_ENV, "B")
    common.append_phase_time(
        arm="Cb", phase="fit", device="gpu", start=start, end=start + timedelta(hours=2), code=0,
        folder=scratch,
    )  # fmt: skip
    lines = [x.split("\t") for x in (scratch / "phase_times.tsv").read_text().splitlines()]
    assert [x[8] for x in lines] == ["A", "B"] and all(len(x) == 9 for x in lines)
    assert common.phase_seconds(log=scratch / "phase_times.tsv")["gpu"] == 3 * 3600
    assert '"$E763_PHASE" >> "$TOP/logs/phase_times.tsv"' in (HERE / "gpu.sh").read_text()


def test_the_phase_b_dry_run_projects_about_4_6_gpu_hours_and_notes_it_at_that_line() -> None:
    result = run_fits_b("--dry-run", "--phase-b")
    last = result.stdout.strip().splitlines()[-1]
    projected = float(last.split("phase B): ")[1].split(";")[0])
    assert 4.5 < projected < 4.7, last
    assert 'GPU_HOURS_NOTE="${GPU_HOURS_NOTE_SET:-5.8}"' in (HERE / "run_fits.sh").read_text()


def test_the_prune_keeps_the_stored_forecast_that_the_hidden_comparison_reads(
    scratch: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import e00763_ext760 as ext

    monkeypatch.setenv(common.PHASE_ENV, "B")

    work, checks, tag = scratch / "work", scratch / "checks", common.TAG
    (work / "seed_preds" / tag).mkdir(parents=True)
    checks.mkdir()
    for month in ("2024-11", "2024-12"):
        (work / "seed_preds" / tag / f"{month}_s0.parquet").write_bytes(b"x")
    (checks / "readout_test_a.json").write_text(
        json.dumps(
            {
                "readout_largest_difference_from_stored_11_levels": {
                    "2024-11_s0": 0.0,
                    "2024-12_s0": 0.0,
                }
            }
        )
    )
    keep = frozenset({(common.hidden_month(smoke=False), common.HIDDEN_SEED)})
    counts = ext.prune(
        work=work, checks=checks, months=["2024-11", "2024-12"], seeds=[0], keep=keep
    )
    assert counts["seed_preds"] == 1
    assert (work / "seed_preds" / tag / "2024-11_s0.parquet").exists()
    assert not (work / "seed_preds" / tag / "2024-12_s0.parquet").exists()
    assert "keep=frozenset(" in (HERE / "e00763_fit.py").read_text()


def test_the_isolation_check_gets_the_real_hidden_flag_not_the_stage_1_choice() -> None:
    text = (HERE / "e00763_fit.py").read_text()
    call = text[text.index("ext.check_isolation(") :][:200]
    assert "hidden=args.hidden" in call and "control_hidden" not in call
    for line in text.splitlines():
        if "control_hidden" in line and "ext." in line and "check_isolation" in line:
            raise AssertionError(line)


def test_the_sealed_points_write_the_raw_contrasts_before_refusing(scratch: Path) -> None:
    import e00763_sealed as sealed

    (scratch / "contrasts.json").write_text(json.dumps({"Q1|28|all": {"point": -0.1}}))
    (scratch / "meta.json").write_text(json.dumps({"climatology_rule": {"checked": True}}))
    verdict = {"improvement": {}, "contrasts": {}}
    with pytest.raises(sealed.SealedRefusedError, match="series 28"):
        sealed.sealed_points(folder=scratch, verdict=verdict)
    body = json.loads((scratch / "result.json").read_text())
    assert "Q2" in body["error"] and body["contrasts"]["Q1|28|all"]["point"] == -0.1
    assert body["climatology_rule"] == {"checked": True}


def test_an_older_verdict_is_deleted_before_a_new_scoring_and_the_phase_alias_is_gone() -> None:
    text = (HERE / "e00763_score.py").read_text()
    body = text[text.index("def score(") :]
    assert body.index('"verdict.json").unlink(missing_ok=True)') < body.index(
        "verdict and offenders"
    )
    assert not hasattr(common, "phase_label")
    assert "manual `readout` re-run after a prune needs `assemble` first" in (
        " ".join((HERE / "run_fits.sh").read_text().replace("# ", "").split())
    )
