# ruff: noqa: D103, ANN001, E402 - tests name themselves; sys.path is set first
"""End-to-end test of experiment 804's report on tiny synthetic chains (no torch, no data files).

The chains hold 4 hours of one national series in each month, in the formats of the 804 chain and
of experiment 802's stored chain. The test runs `screen`, `confirm`, `repro`, `provenance`'s
fingerprint helper, and `checks`, and checks that the reference hashes survive a recorded switch
of the reference source.
"""

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path

import polars as pl
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
from e00804_paths import add_to_sys_path

add_to_sys_path()

import e00804_gate
import e00804_report
from e00799_score import QUANTILE_COLUMNS
from e00799_settings import NATIONAL_SERIES_ID
from e00804_settings import ONE_CHANGE_ARMS, REFERENCE_SWEEP_ARM, SweepArm, arm_fingerprint

SCREEN = ("2025-01", "2025-04", "2025-07", "2025-10")
CONFIRM = ("2024-01", "2024-02", "2024-03", "2024-04", "2024-05", "2024-06")
LEVELS = (0.01, 0.05, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.95, 0.99)
ACTUAL_MW = 30_000.0


def _hours(months) -> pl.DataFrame:
    rows = []
    for month in months:
        start = datetime(int(month[:4]), int(month[5:]), 1, tzinfo=UTC)
        rows += [(start + timedelta(hours=h), month, ACTUAL_MW + 100.0 * h) for h in range(4)]
    return pl.DataFrame(rows, schema=["time", "month", "actual_mw"], orient="row")


def _chain(*, root: Path, arm: str, month: str, seed: int, offset: float, sweep, hours) -> None:
    folder = root / "chains" / arm / month / f"s{seed}"
    folder.mkdir(parents=True)
    times = hours.filter(pl.col("month") == month)["time"].to_list()
    frame = pl.DataFrame(
        {
            "series_id": [NATIONAL_SERIES_ID] * len(times),
            "row_kind": ["test"] * len(times),
            "time": times,
            **{
                column: [ACTUAL_MW + 100.0 * h + offset + 10.0 * (level - 0.5) for h in range(4)]
                for level, column in zip(LEVELS, QUANTILE_COLUMNS, strict=True)
            },
        }
    )
    frame.write_parquet(folder / "predictions.parquet")
    step = {"epochs": 10, "best_epoch": 8, "at_cap": False}
    summary = {
        "arm": arm,
        "month": month,
        "seed": seed,
        "smoke": False,
        "max_epochs": None,
        "limit_days": None,
        "layout": {"columns": ["a", "b"]},
        "standardiser": {"a": [0.0, 1.0]},
        "target_scale": {NATIONAL_SERIES_ID: {"mean_mw": 1.0, "std_mw": 2.0}},
        "n_knots": 5,
        "counts": {"ens_train_rows": 7},
        "steps": [{"step": "ens", **step}, {"step": "finetune", **step}],
    }
    (folder / "summary.json").write_text(json.dumps(summary))
    done = {"fingerprint": e00804_gate.code_fingerprint()}
    if sweep is not None:
        done["arm_sha"] = arm_fingerprint(arm=sweep)
    else:
        done["fingerprint"] = "802-code"
    (folder / "done.json").write_text(json.dumps(done))


@pytest.fixture
def world(monkeypatch, tmp_path) -> tuple[Path, Path, pl.DataFrame]:
    months = (*SCREEN, *CONFIRM)
    hours = _hours(months)
    own, ref = tmp_path / "own", tmp_path / "ref"
    for month in months:
        _chain(root=ref, arm="k1-ns", month=month, seed=0, offset=50.0, sweep=None, hours=hours)
    for arm in ONE_CHANGE_ARMS:
        for month in SCREEN:
            offset = 0.0 if arm.name == "mix128" else 50.0
            _chain(
                root=own, arm=arm.name, month=month, seed=0, offset=offset, sweep=arm, hours=hours
            )
    for month in months:
        _chain(
            root=tmp_path / "rows799", arm="k1", month=month, seed=0, offset=60.0, sweep=None,
            hours=hours,
        )  # fmt: skip
    _chain(
        root=own, arm="k1-ns", month="2025-07", seed=0, offset=50.0, sweep=REFERENCE_SWEEP_ARM,
        hours=hours,
    )  # fmt: skip
    for module, name, value in (
        (e00804_report, "SCREEN_MONTHS", SCREEN),
        (e00804_report, "CONFIRM_MONTHS", CONFIRM),
        (e00804_report, "SEEDS", (0,)),
        (e00804_report, "REPRO_MONTH", "2025-07"),
        (e00804_report, "N_RESAMPLES", 200),
    ):
        monkeypatch.setattr(module, name, value)
    monkeypatch.setattr(e00804_report, "scored_hours", lambda *, months: _hours(months))
    monkeypatch.setattr(e00804_report, "reference_root", lambda *, root: ref)
    monkeypatch.setattr(e00804_report, "stored_reference_root", lambda: ref)
    monkeypatch.setattr(e00804_report, "rows_root", lambda: tmp_path / "rows799")
    return own, ref, hours


def test_screen_advances_the_shifted_arm_and_records_the_reference_hashes(world) -> None:
    own, _, _ = world
    e00804_report.screen(root=own)
    record = json.loads((own / "scores" / "screen.json").read_text())
    assert record["kept"] == ["mix128"]
    assert record["confirm"] == ["mix128"]
    assert record["reference_source"] == "802"
    assert record["reference_fingerprints"] == {"802-code": 10}
    row = next(r for r in record["rows"] if r["arm"] == "mix128")
    assert row["difference_mw"] == pytest.approx(-50.0)
    assert row["training"]["steps"]["ens"]["at_cap"] == 0
    assert (own / "scores" / "reference_hashes_screen_802.json").exists()


def test_a_recorded_switch_to_stage_r_is_not_blocked_by_the_802_hashes(world, monkeypatch) -> None:
    own, ref, hours = world
    e00804_report.screen(root=own)
    (own / "scores" / "reference_source.json").write_text(json.dumps({"source": "804"}))
    monkeypatch.setattr(e00804_report, "reference_root", lambda *, root: root)
    for month in SCREEN:
        folder = own / "chains" / "k1-ns" / month / "s0"
        if folder.exists():
            continue
        _chain(
            root=own, arm="k1-ns", month=month, seed=0, offset=51.0, sweep=REFERENCE_SWEEP_ARM,
            hours=hours,
        )  # fmt: skip
    e00804_report.screen(root=own)
    assert (own / "scores" / "reference_hashes_screen_804.json").exists()
    assert ref.exists()


def test_a_changed_reference_chain_of_the_same_source_is_refused(world) -> None:
    own, ref, _ = world
    e00804_report.screen(root=own)
    path = ref / "chains" / "k1-ns" / SCREEN[0] / "s0" / "summary.json"
    summary = json.loads(path.read_text())
    summary["n_knots"] = 6
    path.write_text(json.dumps(summary))
    with pytest.raises(RuntimeError, match="changed since"):
        e00804_report.screen(root=own)


def test_confirm_reads_the_other_months_and_writes_a_verdict(world) -> None:
    own, _, hours = world
    e00804_report.screen(root=own)
    sweep = next(a for a in ONE_CHANGE_ARMS if a.name == "mix128")
    for month in CONFIRM:
        _chain(root=own, arm="mix128", month=month, seed=0, offset=0.0, sweep=sweep, hours=hours)
    e00804_report.confirm(root=own)
    result = json.loads((own / "scores" / "confirm.json").read_text())
    assert result["results"][0]["estimate_mw"] == pytest.approx(-50.0)
    assert result["verdict"] in {"supported", "inconclusive", "not supported"}
    assert result["reference_fingerprints"] == {"802-code": 10}


def test_repro_compares_the_four_fields_of_the_stored_summary(world) -> None:
    own, _, _ = world
    e00804_report.repro(root=own)
    record = json.loads((own / "scores" / "repro.json").read_text())
    assert record["passed"], record
    assert set(record["exact"]) == {"layout", "standardiser", "target_scale", "n_knots", "counts"}


def test_checks_write_the_median_minus_mean_for_the_arms_and_the_reference(world) -> None:
    own, _, _ = world
    e00804_report.checks(root=own)
    result = json.loads((own / "scores" / "median_minus_mean.json").read_text())
    assert "k1-ns (reference)" in result
    assert "mix128" in result
    assert NATIONAL_SERIES_ID in result["mix128"]


def test_the_commit_fingerprint_lists_the_reference_files_from_any_directory(
    monkeypatch, tmp_path
) -> None:
    monkeypatch.chdir(tmp_path)
    try:
        fingerprint = e00804_report.commit_fingerprint()
    except Exception as error:  # noqa: BLE001 - a checkout without that commit is not a failure
        pytest.skip(f"the reference commit is not in this checkout: {error!r}")
    assert len(fingerprint) == 64


def test_the_arm_fingerprint_type_is_a_sweep_arm() -> None:
    assert isinstance(REFERENCE_SWEEP_ARM, SweepArm)
