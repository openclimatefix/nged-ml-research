# ruff: noqa: DTZ001, E402 - the tables hold naive UTC times; sys.path is set first
"""Tests of experiment 801's screen and final scorers on small synthetic chains.

The chains hold a constant error per system, so the contrasts are known in advance. The tests read
no data file and need no `torch`.
"""

import json
import sys
from dataclasses import dataclass, replace
from datetime import date, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00801_paths import add_to_sys_path

add_to_sys_path()

import e00799_score
import e00801_score
from e00799_gate import chain_dir, failure_path
from e00799_score import BENCHMARK_COLUMNS, QUANTILE_COLUMNS
from e00801_report import REPORTED_SLICES, reported_slices
from e00801_settings import GB_801, MsaSettings

MONTHS = ("2024-01", "2024-04", "2024-07", "2024-12")
SCREEN_MONTHS = MONTHS[:3]
SEEDS = (0, 1, 2)
BIAS_MW = {"m": 50.0, "q": 70.0, "k": 80.0, "k1": 100.0}
"""Each system's constant absolute error, in MW."""
BENCHMARK_BIAS_MW = 500.0
GSP = "_A"


def small_settings() -> MsaSettings:
    """Return the settings with four development months, three of them screen months."""
    country = replace(GB_801.base.country, dev_months=MONTHS, screen_months=SCREEN_MONTHS)
    return replace(GB_801, base=replace(GB_801.base, country=country), seeds=SEEDS)


def scored_rows() -> pl.DataFrame:
    """Return two days (the 24th and 25th) of 24 scored hours in each month, with benchmarks."""
    rows = [
        {
            "time": datetime(day.year, day.month, day.day, hour),
            "local_date": day,
            "local_hour": hour,
            "month": month,
            "actual_mw": 30_000.0 + 100.0 * hour,
            "daily_temperature_c": float(day.month - 3 + day.day % 3),
            "midday_ssrd_w_m2": 100.0 * day.month,
            "public_holiday": day == date(2024, 12, 25),
        }
        for month in MONTHS
        for day in (
            date.fromisoformat(f"{month}-24"),
            date.fromisoformat(f"{month}-24") + timedelta(days=1),
        )
        for hour in range(24)
    ]
    frame = pl.DataFrame(rows)
    return frame.with_columns(
        **{
            column: pl.col("actual_mw") + BENCHMARK_BIAS_MW + i
            for i, column in enumerate(BENCHMARK_COLUMNS.values())
        }
    )


def write_chain(*, root: Path, arm: str, month: str, seed: int, rows: pl.DataFrame) -> None:
    """Write one finished chain: national and GSP forecasts of the month's scored hours."""
    folder = chain_dir(root=root, arm=arm, month=month, seed=seed)
    folder.mkdir(parents=True)
    hours = rows.filter(pl.col("month") == month)
    parts = []
    for series, level in (("GB", 1.0), (GSP, 0.1)):
        actual = pl.col("actual_mw") * level
        parts.append(
            hours.select(
                series_id=pl.lit(series),
                time="time",
                local_date="local_date",
                row_kind=pl.lit("test"),
                target_mw=actual,
                **{
                    column: actual + BIAS_MW[arm] * level + (k - 5) * 10.0
                    for k, column in enumerate(QUANTILE_COLUMNS)
                },
            )
        )
    pl.concat(parts).write_parquet(folder / "predictions.parquet")
    (folder / "done.json").write_text(json.dumps({"fingerprint": "x"}))


@dataclass(frozen=True)
class Harness:
    """The synthetic folders and rows of one scoring test.

    Attributes:
        rows: The scored national rows.
        source: A stand-in for experiment 793's data folder.
        reference: A stand-in for experiment 799's output folder, which holds K1's chains.
        root: This experiment's output folder.
    """

    rows: pl.DataFrame
    source: Path
    reference: Path
    root: Path


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Harness:
    """Point the scorer at synthetic rows, a synthetic reference root, and short resamples."""
    rows = scored_rows()
    source = tmp_path / "source"
    (source / "tables").mkdir(parents=True)
    rows.select(gsp_group=pl.lit(GSP), time="time", sf_mw=pl.col("actual_mw") * 0.1).write_parquet(
        source / "tables" / "regional_hourly.parquet"
    )
    reference = tmp_path / "reference"
    monkeypatch.setattr(e00801_score, "reference_root", lambda: reference)
    monkeypatch.setattr(
        e00801_score,
        "scored_national_rows",
        lambda **kwargs: rows.filter(pl.col("month").is_in(kwargs["months"])),
    )
    monkeypatch.setattr(e00799_score, "N_RESAMPLES", 200)
    defaults = e00799_score.sensitivity_interval.__kwdefaults__ or {}
    monkeypatch.setitem(defaults, "n_resamples", 200)
    root = tmp_path / "root"
    (root / "scores").mkdir(parents=True)
    return Harness(rows=rows, source=source, reference=reference, root=root)


def fill(*, world: Harness, arms: tuple[str, ...], months: tuple[str, ...]) -> None:
    """Write every seed's chain of the arms of this experiment and of K1 for the months."""
    for month in months:
        for seed in SEEDS:
            for arm in arms:
                write_chain(root=world.root, arm=arm, month=month, seed=seed, rows=world.rows)
            write_chain(root=world.reference, arm="k1", month=month, seed=seed, rows=world.rows)


def test_final_scoring_without_q_and_k_leaves_c2_and_c3_pending(world: Harness) -> None:
    """Without Q and K on every month the verdict is at most `partly supported`."""
    fill(world=world, arms=("m",), months=MONTHS)
    e00801_score.score_final(settings=small_settings(), root=world.root, source=world.source)
    scores = world.root / "scores"
    final = json.loads((scores / "final.json").read_text())
    assert not final["comparison_ran"]
    assert "pending" in final["contrasts"]["C2"]
    assert "pending" in final["contrasts"]["C3"]
    c1 = final["contrasts"]["C1"]
    assert c1["estimate"] == pytest.approx(50.0 - 0.98 * 100.0)
    for name in ("season_lower", "season_upper", "block3_lower", "block3_upper"):
        assert name in c1
    verdict = json.loads((scores / "verdict.json").read_text())
    assert verdict["verdict"] == "partly supported"
    assert verdict["attention_credited"] is None
    assert final["maes"]["m"]["seeds"] == len(SEEDS)
    for name in ("slices", "temperature_deciles", "regional", "rows"):
        assert (scores / f"{name}.parquet").exists()


def test_final_scoring_with_every_arm_computes_c2_and_c3_and_supports_the_hypothesis(
    world: Harness,
) -> None:
    """M beats 0.98 K1, Q, and K by constant margins, so every contrast is below zero."""
    fill(world=world, arms=("m", "q", "k"), months=MONTHS)
    e00801_score.score_final(settings=small_settings(), root=world.root, source=world.source)
    scores = world.root / "scores"
    final = json.loads((scores / "final.json").read_text())
    assert final["comparison_ran"]
    assert final["contrasts"]["C2"]["estimate"] == pytest.approx(50.0 - 70.0)
    assert final["contrasts"]["C3"]["estimate"] == pytest.approx(50.0 - 80.0)
    assert final["contrasts"]["C3"]["season_upper"] < 0
    verdict = json.loads((scores / "verdict.json").read_text())
    assert verdict["verdict"] == "supported"
    assert verdict["attention_credited"] is True
    slices = pl.read_parquet(scores / "slices.parquet")
    assert not reported_slices(slices=slices).is_empty()
    assert set(REPORTED_SLICES) == set(reported_slices(slices=slices)["slice"].unique().to_list())


def test_screen_advances_when_one_chain_failed_and_counts_it(world: Harness) -> None:
    """One permanently failed Q chain (1 of 27, under 5%) neither crashes the scorer nor stops B."""
    fill(world=world, arms=("m", "q", "k"), months=SCREEN_MONTHS)
    missing = chain_dir(root=world.root, arm="q", month=SCREEN_MONTHS[1], seed=2)
    (missing / "done.json").unlink()
    failure_path(root=world.root, arm="q", month=SCREEN_MONTHS[1], seed=2).write_text("{}")
    e00801_score.score_screen(settings=small_settings(), root=world.root, source=world.source)
    screen = json.loads((world.root / "scores" / "screen.json").read_text())
    assert screen["failed_chains"] == 1
    assert screen["total_chains"] == 27
    assert screen["advance"]
    assert screen["m_over_k1_mae"] == pytest.approx(50.0 / 100.0)
    assert "q" in screen["against_m"]
    assert "pending" not in screen["against_m"]["q"]


def test_screen_refuses_stage_b_when_more_than_five_percent_of_chains_failed(
    world: Harness,
) -> None:
    """Two failed chains of 27 (7.4%) fail the 5% rule, and the scorer still writes its decision."""
    fill(world=world, arms=("m", "q", "k"), months=SCREEN_MONTHS)
    for arm, month in (("q", SCREEN_MONTHS[0]), ("k", SCREEN_MONTHS[2])):
        (chain_dir(root=world.root, arm=arm, month=month, seed=1) / "done.json").unlink()
    e00801_score.score_screen(settings=small_settings(), root=world.root, source=world.source)
    screen = json.loads((world.root / "scores" / "screen.json").read_text())
    assert not screen["advance"]
    assert screen["failed_chains"] == 2
    assert any("failed" in reason for reason in screen["reasons"])


def test_screen_with_no_finished_arm_marks_the_contrast_pending(world: Harness) -> None:
    """If every chain of arm K failed, its interim contrast is pending and the gate fails the 5%."""
    fill(world=world, arms=("m", "q"), months=SCREEN_MONTHS)
    e00801_score.score_screen(settings=small_settings(), root=world.root, source=world.source)
    screen = json.loads((world.root / "scores" / "screen.json").read_text())
    assert "pending" in screen["against_m"]["k"]
    assert not screen["advance"]
    assert screen["failed_chains"] == 9


def test_screen_without_a_finished_m_chain_does_not_advance(world: Harness) -> None:
    """With no chain of M the gate says so and stage B does not start."""
    fill(world=world, arms=("q", "k"), months=SCREEN_MONTHS)
    e00801_score.score_screen(settings=small_settings(), root=world.root, source=world.source)
    screen = json.loads((world.root / "scores" / "screen.json").read_text())
    assert not screen["advance"]
    assert screen["m_over_k1_mae"] is None
    assert any("no chain of M" in reason for reason in screen["reasons"])


def test_k1_chains_are_required_even_for_the_screen(world: Harness) -> None:
    """A missing K1 chain is an error, not a skipped chain."""
    fill(world=world, arms=("m", "q", "k"), months=SCREEN_MONTHS)
    (
        chain_dir(root=world.reference, arm="k1", month=SCREEN_MONTHS[0], seed=0) / "done.json"
    ).unlink()
    with pytest.raises(FileNotFoundError):
        e00801_score.score_screen(settings=small_settings(), root=world.root, source=world.source)


def test_the_report_refuses_a_slice_table_that_lacks_a_planned_slice() -> None:
    """The report prints the nine fixed slices and raises when one has no rows."""
    assert len(REPORTED_SLICES) == 9
    table = pl.DataFrame({"slice": list(REPORTED_SLICES), "system": ["m"] * 9, "mae_mw": [1.0] * 9})
    assert reported_slices(slices=table).height == 9
    with pytest.raises(ValueError, match="winter_weekdays"):
        reported_slices(slices=table.filter(pl.col("slice") != "winter_weekdays"))
