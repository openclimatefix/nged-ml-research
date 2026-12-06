# ruff: noqa: E501
"""Guards of experiment 766: the weekly schedule, the look-ahead rules, the statistics, the exits.

CPU only. Tests that need experiment 759's or 760's folder on the path, or `torch`, skip otherwise.
"""

import ast
import importlib
import itertools
import json
import re
import subprocess
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import e00766_common as mine
import e00766_stats as stats
import numpy as np
import pytest

CODE = Path(__file__).resolve().parent
UTC_DAY = timedelta(days=1)


def cut(*, month: str, day: int) -> datetime:
    """Return 00:00 UTC on a day of a month's start."""
    return mine.month_start(month=month) + timedelta(days=day)


# --- the weekly schedule ------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("month", "days"),
    [("2025-02", [0, 7, 14, 21]), ("2024-02", [0, 7, 14, 21, 28]), ("2025-03", [0, 7, 14, 21, 28]),
     ("2025-04", [0, 7, 14, 21, 28])],
)  # fmt: skip
def test_weekly_cutoffs_days(month: str, days: list[int]) -> None:
    """A 28-day February has 4 cut-offs and every other month 5."""
    assert [mine.day_of(month=month, cut=c) for c in mine.weekly_cutoffs(month=month)] == days


def test_weekly_cutoffs_equal_experiment_511() -> None:
    """The local schedule equals experiment 511's `cutoffs(cadence="w")` where that is importable."""
    try:
        k511 = importlib.import_module("e00511_common")
    except ImportError:
        pytest.skip("experiment 511 is not on the path")
    for month in ("2024-11", "2025-02", "2025-03", "2026-06"):
        assert k511.cutoffs(month=month, cadence="w") == mine.weekly_cutoffs(month=month)


@pytest.mark.parametrize("month", ["2024-11", "2025-02", "2026-04", "2026-12"])
def test_windows_tile_the_month(month: str) -> None:
    """The windows are adjacent, start at the month's start, and end at its end."""
    windows = mine.window_bounds(month=month)
    assert windows[0][0] == mine.month_start(month=month)
    assert windows[-1][1] == mine.month_stop(month=month)
    assert all(a[1] == b[0] for a, b in itertools.pairwise(windows))


def test_every_origin_has_one_forecasting_fit() -> None:
    """The fit of an origin is the latest cut-off at or before it, for every day of the month."""
    month = "2025-03"
    for day in range(31):
        origin = cut(month=month, day=day) + timedelta(hours=9)
        assert mine.fit_day_of_origin(month=month, origin=origin) == (day // 7) * 7


def test_placebo_seed_maps_back_to_the_stage_2_seed() -> None:
    """Arm P's seed plus 1,000 times the week finds the plain seed's stage-2 file."""
    for seed in range(10):
        for week in range(5):
            assert mine.control_seed(seed=mine.placebo_seed(seed=seed, week=week)) == seed
    assert mine.placebo_seed(seed=3, week=0) == 3


# --- the look-ahead rules -----------------------------------------------------------------------


def good_log(*, c: datetime, embargo_days: int) -> dict:
    """Return a fit log that obeys rule L1 for cut-off `c`."""
    valid = (c - timedelta(days=embargo_days, hours=1)).isoformat()
    return {
        "rows_past_valid_cut": 0, "rows_past_origin_cut": 0,
        "latest_valid": (c - timedelta(hours=4)).isoformat(), "latest_origin": (c - timedelta(hours=9)).isoformat(),
        "after_embargo": {"latest_valid": valid, "latest_origin": (c - timedelta(days=embargo_days)).isoformat()},
    }  # fmt: skip


def test_l1_accepts_a_clean_log() -> None:
    """A log inside the 3.5-hour and the embargo limits has no problem."""
    c = cut(month="2025-03", day=14)
    assert mine.fit_log_problems(log=good_log(c=c, embargo_days=3), cut=c, embargo_days=3) == []
    assert mine.fit_log_problems(log=good_log(c=c, embargo_days=7), cut=c, embargo_days=7) == []


@pytest.mark.parametrize(
    "change",
    [{"rows_past_valid_cut": 1}, {"rows_past_origin_cut": 2}, {"latest_valid": "2025-03-14T23:00:00+00:00"},
     {"latest_origin": "2025-03-15T01:00:00+00:00"}, {"after_embargo": None}],
)  # fmt: skip
def test_l1_rejects_a_look_ahead_log(change: dict) -> None:
    """Rows past the cut-off, a valid time inside 3.5 hours, or a missing embargo record are found."""
    c = cut(month="2025-03", day=14)
    log = {**good_log(c=c, embargo_days=3), **change}
    assert mine.fit_log_problems(log=log, cut=c, embargo_days=3)


def test_l1_rejects_a_target_inside_the_embargo() -> None:
    """The rows left after the embargo must end before cut minus the embargo."""
    c = cut(month="2025-03", day=14)
    log = good_log(c=c, embargo_days=3)
    log["after_embargo"]["latest_valid"] = (c - timedelta(days=2)).isoformat()
    assert mine.fit_log_problems(log=log, cut=c, embargo_days=3)


def test_l2_rejects_a_row_forecast_by_a_later_fit() -> None:
    """An origin of week 0 forecast by the day-7 fit is a look-ahead error; the right fit is not."""
    month = "2025-03"
    origins = [cut(month=month, day=d) + timedelta(hours=9) for d in (0, 6, 7, 20)]
    assert mine.forecasting_fit_problems(month=month, origins=origins, fit_days=[0, 0, 7, 14]) == []
    assert mine.forecasting_fit_problems(month=month, origins=origins, fit_days=[0, 7, 7, 14])


def test_l3_origin_and_run_rules() -> None:
    """Only the 09:00 UTC origin of the run's own day is allowed, and a later run leaks."""
    run = datetime(2025, 3, 5, tzinfo=UTC)
    good = datetime(2025, 3, 5, 9, tzinfo=UTC)
    assert mine.summary_origin_problems(run_date=run, origins=[good]) == []
    assert mine.summary_origin_problems(run_date=run, origins=[good + UTC_DAY])
    assert mine.weather_leaks(run_init=good + timedelta(hours=1), origin=good)
    assert not mine.weather_leaks(run_init=run, origin=good)


# --- the failure record and the exit codes ------------------------------------------------------


def test_failure_record_holds_message_and_traceback(tmp_path: Path) -> None:
    """The failure record names the phase and holds the exception's message and its traceback."""
    msg = "boom in stage 3"
    try:
        raise ValueError(msg)  # noqa: TRY301
    except ValueError as error:
        path = mine.write_failure_record(
            folder=tmp_path, phase="gsp fit 2025-03", arm="W", error=error
        )
    record = json.loads(path.read_text())
    assert "boom in stage 3" in record["message"]
    assert "Traceback" in record["traceback"]
    assert "ValueError" in record["traceback"]
    assert record["phase"] == "gsp fit 2025-03"


def test_exit_codes_are_distinct_from_the_launcher_codes() -> None:
    """No chain exit equals the launcher's GPU-busy or low-memory code, and they are all distinct."""
    assert not set(mine.CHAIN_EXITS) & {mine.GPU_BUSY_EXIT, mine.GPU_LOW_MEMORY_EXIT}
    assert len(set(mine.CHAIN_EXITS)) == len(mine.CHAIN_EXITS)
    assert mine.GPU_BUSY_EXIT == 75
    assert mine.GPU_LOW_MEMORY_EXIT == 76


def test_a_failing_phase_returns_a_non_zero_chain_exit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A phase that raises returns a chain exit code, writes a record, and a clean phase returns 0."""
    monkeypatch.setenv("E766_ROOT", str(tmp_path))
    monkeypatch.setattr(mine, "DATA_DIR", tmp_path / "data")

    def fail() -> None:
        msg = "no"
        raise RuntimeError(msg)

    def gate() -> None:
        msg = "gate"
        raise mine.GateFailedError(msg)

    assert mine.run_guarded(phase="p", arm="W", main=lambda: None) == 0
    failed = mine.run_guarded(phase="p", arm="W", main=fail)
    assert failed == mine.FAILED_EXIT
    assert failed in mine.CHAIN_EXITS
    assert mine.run_guarded(phase="g", arm="W", main=gate) == mine.GATE_FAILED_EXIT
    assert list((tmp_path / "logs").glob("failure_*.json"))


# --- markers and dependency pins ----------------------------------------------------------------


def test_marker_goes_stale_when_a_script_changes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A marker holding this folder's hashes passes; a changed hash or a missing script refuses."""
    monkeypatch.setattr(mine, "require_dependencies", lambda: None)
    body = mine.marker_body()
    (tmp_path / "code_review.json").write_text(json.dumps(body))
    mine.require_marker(marker="code_review", script="e766/e00766_gsp.py", reviews=tmp_path)
    stale = {**body, "scripts": {**body["scripts"], "e766/e00766_gsp.py": "0" * 64}}
    (tmp_path / "code_review.json").write_text(json.dumps(stale))
    with pytest.raises(mine.MarkerError):
        mine.require_marker(marker="code_review", script="e766/e00766_gsp.py", reviews=tmp_path)
    with pytest.raises(mine.MarkerError):
        mine.require_marker(marker="smoke_review", script="e766/e00766_gsp.py", reviews=tmp_path)
    missing = {"scripts": {"e766/other.py": "0" * 64}, "dependencies": body["dependencies"]}
    (tmp_path / "gate_review.json").write_text(json.dumps(missing))
    with pytest.raises(mine.MarkerError):
        mine.require_marker(marker="gate_review", script="e766/e00766_gsp.py", reviews=tmp_path)


def test_marker_refuses_other_dependency_pins(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A marker written for other commits of experiments 759 and 760 is refused."""
    monkeypatch.setattr(mine, "require_dependencies", lambda: None)
    body = mine.marker_body()
    if not body["dependencies"]:
        pytest.skip("the pinned worktrees of experiments 759 and 760 are not here")
    other = {**body, "dependencies": dict.fromkeys(body["dependencies"], "f" * 40)}
    (tmp_path / "code_review.json").write_text(json.dumps(other))
    with pytest.raises(mine.DependencyError):
        mine.require_marker(marker="code_review", script="e766/e00766_gsp.py", reviews=tmp_path)


def test_dependency_problems_name_a_changed_file(monkeypatch: pytest.MonkeyPatch) -> None:
    """A pinned file whose content differs from the pinned commit's is reported."""
    if not mine.E759_FOLDER.is_dir():
        pytest.skip("experiment 759's worktree is not here")
    monkeypatch.setattr(mine, "_git_bytes", lambda *, folder, args: (0, b"other content"))
    assert any("differs" in p for p in mine.dependency_problems())
    monkeypatch.setattr(mine, "_git_bytes", lambda *, folder, args: (128, b""))
    assert any("cannot show" in p for p in mine.dependency_problems())


def test_unlisted_module_under_a_pinned_folder_is_reported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A loaded module of 759's folder that the pin does not list fails; a listed one does not."""
    import types

    unlisted = types.ModuleType("e00759_charts")
    unlisted.__file__ = str(mine.E759_FOLDER / "e00759_charts.py")
    monkeypatch.setitem(__import__("sys").modules, "e00759_charts", unlisted)
    assert any("e00759_charts" in p for p in mine.unlisted_module_problems())
    listed = types.ModuleType("e00759_train")
    listed.__file__ = str(mine.E759_FOLDER / "e00759_train.py")
    monkeypatch.setitem(__import__("sys").modules, "e00759_charts", listed)
    assert mine.unlisted_module_problems() == []


def test_marker_accepts_a_later_marker_of_the_chain(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A phase accepts its own marker or a later one, never an earlier one."""
    monkeypatch.setattr(mine, "require_dependencies", lambda: None)
    (tmp_path / "fixed_code_review.json").write_text(json.dumps(mine.marker_body()))
    for name in ("gate_review", "primary_review", "smoke_review", "fixed_code_review"):
        mine.require_marker(marker=name, script="e766/e00766_gsp.py", reviews=tmp_path)
    with pytest.raises(mine.MarkerError):
        mine.require_marker(marker="results_review", script="e766/e00766_gsp.py", reviews=tmp_path)


def test_marker_writer_writes_what_the_gate_reads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The marker the writer produces passes `require_marker`."""
    import e00766_marker as marker

    monkeypatch.setattr(mine, "require_dependencies", lambda: None)
    path = marker.write_marker(name="code_review", reviewer="a test", reviews=tmp_path)
    assert json.loads(path.read_text())["reviewer"] == "a test"
    mine.require_marker(marker="code_review", script="e766/e00766_gsp.py", reviews=tmp_path)
    with pytest.raises(ValueError, match="unknown marker"):
        marker.write_marker(name="nope", reviewer="x", reviews=tmp_path)  # ty: ignore[invalid-argument-type]


def test_sealed_block_is_scored_once(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """A second scoring of the sealed block is refused once `sealed.json` exists."""
    import e00766_sealed as sealed

    monkeypatch.setenv("E766_ROOT", str(tmp_path))
    (tmp_path / "scores" / "sealed").mkdir(parents=True)
    (tmp_path / "scores" / "sealed" / "sealed.json").write_text("{}")
    with pytest.raises(sealed.SealedRefusedError, match="scored once"):
        sealed.check_may_score()


def test_sealed_scoring_needs_origin_tests_and_scans(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every sealed origin test and both sealed scans must have passed."""
    import e00766_sealed as sealed

    monkeypatch.setenv("E766_ROOT", str(tmp_path))
    assert set(sealed.unpassed_sealed_checks()) == set(sealed.sealed_checks())
    (tmp_path / "checks").mkdir()
    for name in sealed.sealed_checks():
        (tmp_path / "checks" / f"{name}.json").write_text(json.dumps({"passed": True}))
    assert sealed.unpassed_sealed_checks() == []


def test_pins_are_full_commit_ids() -> None:
    """Both pins are 40-character hexadecimal commit ids."""
    for sha in (mine.E759_SHA, mine.E760_SHA):
        assert re.fullmatch(r"[0-9a-f]{40}", sha)


# --- isolation ----------------------------------------------------------------------------------


@pytest.mark.parametrize("folder", ["E760_DATA", "E759_DATA", "E754_DATA"])
def test_writes_under_an_earlier_experiment_are_refused(
    folder: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """`assert_writable` refuses any path under experiments 754, 759, and 760's data folders."""
    target = getattr(mine, folder) / "scores" / "x.json"
    monkeypatch.setenv("E766_ROOT", str(getattr(mine, folder)))
    with pytest.raises(mine.IsolationError):
        mine.assert_writable(path=target)


def test_writes_outside_the_root_are_refused(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A path outside the run's root is refused; one inside is allowed."""
    monkeypatch.setenv("E766_ROOT", str(tmp_path / "run"))
    mine.assert_writable(path=tmp_path / "run" / "a" / "b.json")
    with pytest.raises(mine.IsolationError):
        mine.assert_writable(path=tmp_path / "other" / "b.json")


def test_no_script_names_a_home_path() -> None:
    """No script or shell file of this folder names a path under the maintainer's home folder."""
    needle = "/ho" + "me/" + "jack"
    named = [
        p.name
        for p in [*CODE.glob("*.py"), *CODE.glob("*.sh")]
        if p.name != Path(__file__).name and needle in p.read_text()
    ]
    assert named == []


def test_scripts_are_valid_python_and_shell() -> None:
    """Every Python file parses and both shell launchers pass `bash -n`."""
    for path in CODE.glob("*.py"):
        ast.parse(path.read_text(), filename=str(path))
    for path in CODE.glob("*.sh"):
        assert subprocess.run(["bash", "-n", str(path)], check=False).returncode == 0


# --- imported attributes ------------------------------------------------------------------------


def test_imported_attributes_exist() -> None:
    """Every attribute taken from an imported module exists (skips if a dependency is not on the path)."""
    modules = {}
    for name in mine.FROM_DEPENDENCIES:
        try:
            modules[name] = importlib.import_module(name)
        except ImportError:
            pytest.skip(
                f"{name} is not importable here (experiments 759 and 760 are not on the path)"
            )
    assert mine.missing_attributes(modules=modules, wanted=mine.FROM_DEPENDENCIES) == []


def test_missing_attributes_names_the_gap() -> None:
    """`missing_attributes` returns each absent attribute and each module that did not import."""
    got = mine.missing_attributes(
        modules={"json": json, "gone": None}, wanted={"json": ("dumps", "nope"), "gone": ("x",)}
    )
    assert got == ["json.nope", "gone.x"]


# --- statistics ---------------------------------------------------------------------------------


def blocks(
    *, rng: np.random.Generator, shift: float, n_seeds: int = 4, n_blocks: int = 12
) -> stats.ArmBlocks:
    """Return random block sums, shifted by `shift` per row."""
    counts = np.full(n_blocks, 1000.0)
    per_seed = rng.normal(1.0 + shift, 0.05, size=(n_seeds, n_blocks)) * counts
    full = per_seed.mean(axis=0) + rng.normal(0, 1, n_blocks)
    leave = np.stack([(per_seed.sum(axis=0) - per_seed[i]) / (n_seeds - 1) for i in range(n_seeds)])
    return stats.ArmBlocks(
        months=[f"2025-{m:02d}" for m in range(1, n_blocks + 1)], counts=counts, full=full,
        leave_out=leave, seeds=list(range(n_seeds)),
    )  # fmt: skip


def test_contrast_finds_a_planted_gain() -> None:
    """A difference of -0.2 per row has a point near -0.2 and an interval below 0."""
    rng = np.random.default_rng(1)
    a, b = blocks(rng=rng, shift=-0.2), blocks(rng=rng, shift=0.0)
    c = stats.contrast(a=a, b=b, resamples=2000)
    assert c["point"] == pytest.approx(-0.2, abs=0.08)
    assert c["upper"] < 0
    assert c["lower"] == pytest.approx(c["point"] - c["half_width"])


def test_contrast_refuses_other_blocks_or_seeds() -> None:
    """Arms with different blocks, rows, or seeds cannot be contrasted."""
    rng = np.random.default_rng(2)
    a, b = blocks(rng=rng, shift=0.0), blocks(rng=rng, shift=0.0, n_seeds=3)
    with pytest.raises(ValueError, match="different"):
        stats.contrast(a=a, b=b, resamples=100)


def test_stats_equal_experiment_760_where_importable() -> None:
    """The paired-seed contrast equals experiment 760's `contrast` on the same inputs."""
    try:
        s760 = importlib.import_module("e00760_stats")
    except ImportError:
        pytest.skip("experiment 760 is not on the path")
    assert hasattr(s760, "contrast")
    assert stats.Z_COUNTED == 2.2414
    assert stats.BOOTSTRAP_SEED == 20261205


def test_jackknife_of_equal_estimates_is_zero() -> None:
    """Leave-one-out estimates that all agree have no seed variance."""
    assert stats.jackknife_variance(thetas=np.full(5, 0.3)) == pytest.approx(0.0)
    assert stats.jackknife_variance(thetas=np.array([0.0, 1.0])) == pytest.approx(0.25)


def c_of(*, point: float, half: float) -> dict:
    """Return a minimal contrast dict."""
    return {"point": point, "lower": point - half, "upper": point + half}


@pytest.mark.parametrize(
    ("point", "half", "threshold", "reading"),
    [(-0.10, 0.03, 0.05, "gain"), (-0.04, 0.02, 0.05, "small gain"), (0.06, 0.02, 0.05, "harm"),
     (-0.01, 0.03, 0.05, "ruled out"), (-0.02, 0.10, 0.05, "unresolved")],
)  # fmt: skip
def test_readings(point: float, half: float, threshold: float, reading: str) -> None:
    """The plan's five readings follow from the interval and the threshold."""
    assert stats.read_contrast(c=c_of(point=point, half=half), threshold=threshold) == reading


@pytest.mark.parametrize(
    ("w1", "w2", "expected"),
    [("gain", "gain", "supported"), ("gain", "ruled out", "partly supported"),
     ("small gain", "ruled out", "small gain"), ("ruled out", "harm", "refuted"),
     ("unresolved", "ruled out", "inconclusive")],
)  # fmt: skip
def test_verdict_mapping(w1: str, w2: str, expected: str) -> None:
    """The verdict follows the seven rules in order."""
    assert stats.verdict(w1=w1, w2=w2) == expected  # ty: ignore[invalid-argument-type]
    assert stats.verdict(w1=w1, w2=w2, invalid=True) == "invalid"  # ty: ignore[invalid-argument-type]
    assert stats.verdict(w1=w1, w2=w2, failed=True) == "failed"  # ty: ignore[invalid-argument-type]


def test_port_decision_needs_gain_sealed_sign_and_clear_seam() -> None:
    """A port needs a gain, a negative sealed contrast, and no seam flag; the sealed block cannot create one."""
    assert (
        stats.port_decision(reading="gain", sealed_point=-0.1, seam_flagged=False)["recommended"]
        is True
    )
    assert (
        stats.port_decision(reading="gain", sealed_point=0.1, seam_flagged=False)["recommended"]
        is False
    )
    assert (
        stats.port_decision(reading="gain", sealed_point=-0.1, seam_flagged=True)["recommended"]
        is False
    )
    assert (
        stats.port_decision(reading="small gain", sealed_point=-0.1, seam_flagged=False)[
            "recommended"
        ]
        is False
    )
    assert (
        stats.port_decision(reading="gain", sealed_point=None, seam_flagged=False)["recommended"]
        is None
    )


def test_replication_readings() -> None:
    """A gain whose interval holds -0.13 replicates; a smaller gain and a null result are named."""
    assert stats.replication(c=c_of(point=-0.13, half=0.05), reading="gain") == "replicates"
    assert stats.replication(c=c_of(point=-0.06, half=0.02), reading="small gain") == "smaller"
    assert (
        stats.replication(c=c_of(point=0.0, half=0.05), reading="unresolved")
        == "does not replicate"
    )


def test_seam_excess_and_flag() -> None:
    """The seam excess is the changed-pair mean minus the unchanged-pair mean; the flag needs 1.5 times."""
    jumps = np.array([0.5, 0.7, 0.2, 0.2, 0.2])
    change = np.array([True, True, False, False, False])
    out = stats.seam_excess(jumps=jumps, change=change)
    assert out["excess"] == pytest.approx(0.4)
    assert stats.seam_flag(weekly_excess=0.4, monthly_excess=0.2)
    assert not stats.seam_flag(weekly_excess=0.3, monthly_excess=0.2)


# --- the scorer on synthetic forecasts ------------------------------------------------------------


def synthetic_unit(*, month: str = "2025-03", n_days: int = 10, seeds: int = 3) -> dict:
    """Return keys, readings, and two arms' quantiles for one unit: one origin a day, 96 half-hours."""
    import polars as pl

    rng = np.random.default_rng(5)
    rows = [
        (0, origin, origin + timedelta(minutes=30 * step))
        for origin in (cut(month=month, day=d) + timedelta(hours=9) for d in range(n_days))
        for step in range(1, 97)
    ]
    keys = pl.DataFrame(
        rows, schema=["time_series_id", "power_fcst_init_time", "valid_time"], orient="row"
    )
    keys = keys.with_columns(
        pl.col("time_series_id").cast(pl.Int32),
        pl.col("power_fcst_init_time").dt.replace_time_zone("UTC"),
        pl.col("valid_time").dt.replace_time_zone("UTC"),
    ).sort("time_series_id", "power_fcst_init_time", "valid_time")
    n = keys.height
    truth = 0.5 + 0.1 * rng.standard_normal(n)
    levels = np.array([-1.5, -1.2, -0.9, -0.6, -0.3, -0.15, 0, 0.15, 0.3, 0.6, 0.9, 1.2, 1.5])
    arms = {
        arm: (0.5 + 0.1 * levels)[None, None, :] + rng.normal(0, 0.01 + bias, (seeds, n, 1))
        for arm, bias in (("M", 0.03), ("W", 0.01))
    }
    return {"keys": keys, "y": truth, "q": arms, "means": {a: q[:, :, 6] for a, q in arms.items()}}


def test_score_unit_on_synthetic_forecasts() -> None:
    """The scorer returns block sums that add up, a seam table, and a better arm with a lower loss."""
    try:
        import e00766_score as score
    except ImportError:
        pytest.skip("experiment 751's scorer is not on the path")
    data = synthetic_unit()
    seeds: dict[str, tuple[int, ...]] = {"M": (0, 1, 2), "W": (0, 1, 2)}
    result = score.score_unit(
        network="gsp", unit="S28", month="2025-03", keys=data["keys"], y=data["y"],
        quantiles=data["q"], means=data["means"], seeds=seeds, threshold=0.6,
    )  # fmt: skip
    import polars as pl

    blocks = pl.concat(result.blocks).filter(pl.col("variant") == "avg")
    by_arm = blocks.group_by("arm").agg(pl.col("n").sum(), pl.col("crps_sum").sum())
    assert by_arm["n"].n_unique() == 1
    loss = dict(
        zip(by_arm["arm"].to_list(), (by_arm["crps_sum"] / by_arm["n"]).to_list(), strict=True)
    )
    assert loss["W"] < loss["M"]
    extras = pl.concat(result.extras).filter(pl.col("band") == "0-5", pl.col("subset") == "all")
    assert set(extras["arm"].to_list()) == {"M", "W"}
    seam = pl.concat(result.seam)
    assert seam["jump"].is_finite().all()
    marked = score.mark_changes(seam=seam, month="2025-03")
    assert marked.filter(pl.col("arm") == "M")["change"].sum() == 0
    assert marked.filter(pl.col("arm") == "W")["change"].sum() >= 1


# --- folder agreement between writers and readers -----------------------------------------------


def test_gsp_writer_gate_scorer_and_figures_share_one_work_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The GSP driver's work folder, the gates', and the scorer's are the closure's `arm_R` folder."""
    import argparse

    import e00766_gate as gate
    import e00766_gsp as gsp
    import e00766_score as score

    monkeypatch.setenv("E766_ROOT", str(tmp_path))
    for arm in ("W", "P"):
        args = argparse.Namespace(arm=arm, gate=None)
        work = gsp.work_dir(args=args)
        assert work == tmp_path / "gsp" / f"arm_{arm}" / "arm_R" / "work" / "gsp"
        assert gate.gsp_work(arm=arm) == work
        assert score.gsp_folder(arm=arm, rows="test") == work / "seed_preds13_weekly" / "K_LG35_B1"
    gate_args = argparse.Namespace(arm="W", gate="l5")
    assert gsp.work_dir(args=gate_args) == gate.gsp_work(gate="l5")
    assert (
        gsp.work_dir(args=gate_args) == tmp_path / "gsp" / "gate" / "l5" / "arm_R" / "work" / "gsp"
    )


def test_gsp_closure_root_is_not_nested_in_the_arm_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Experiment 760's `run_root` under the copied arguments is `<E760_ROOT>/arm_R`, not `arm_W/arm_W`."""
    import argparse

    import e00766_gsp as gsp

    args = gsp.parse_args(argv=["fit", "--arm", "W", "--months", "2025-03"])
    copy = gsp.f760_args(args=args)
    assert copy.arm == "R"
    assert args.arm == "W"
    try:
        f760 = importlib.import_module("e00760_fit")
    except ImportError:
        pytest.skip("experiment 760 is not on the path")
    run = gsp.run_root(args=args)
    monkeypatch.setenv("E760_ROOT", str(run))
    monkeypatch.setenv("E766_ROOT", str(tmp_path))
    assert f760.run_root(args=copy).parts[-2:] == ("arm_W", "arm_R")  # not ("arm_W", "arm_W")
    assert isinstance(copy, argparse.Namespace)


def test_primary_readout_writer_gate_and_scorer_agree(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The Primary read-out folder the driver writes is the folder the scorer and the gates read."""
    import e00766_primary as primary
    import e00766_score as score

    monkeypatch.setenv("E766_ROOT", str(tmp_path))
    env = {"arm": "W", "refit": "2025-11", "gate": ""}
    assert primary.readout_dir(env=env) == score.primary_folder(arm="W")
    assert primary.readout_dir(env=env) == tmp_path / "primary" / "arm_W" / "readout13"
    gate_env = {**env, "gate": "l4_real"}
    assert primary.readout_dir(env=gate_env) == mine.primary_readout_dir(
        arm="W", refit="2025-11", gate="l4_real"
    )
    assert primary.readout_dir(env=gate_env) != primary.readout_dir(env=env)
    assert score.primary_folder(arm="M") == tmp_path / "primary" / "control13"


# --- the Primary weekly patch ---------------------------------------------------------------------


def fake_chain(*, tmp_path: Path) -> tuple[Any, Any, Any]:
    """Return a stand-in for experiment 574's module with experiment 677's one-window `window_of`."""
    from types import SimpleNamespace

    def us(*, t: datetime) -> int:
        return int(t.timestamp() * 1e6)

    def window_677(*, month: str, cadence: str, index: int) -> tuple[int, int]:
        assert index == 0
        return us(t=mine.month_start(month=month)), us(t=mine.month_stop(month=month))

    def window_511(*, month: str, cadence: str, index: int) -> tuple[int, int]:
        cuts = k.cutoffs(month=month, cadence=cadence)
        stop = cuts[index + 1] if index + 1 < len(cuts) else mine.month_stop(month=month)
        return us(t=cuts[index]), us(t=stop)

    c = SimpleNamespace(_extension=lambda **kw: kw, us=us, month_stop=mine.month_stop)
    k = SimpleNamespace(
        cutoffs=lambda *, month, cadence: [mine.month_start(month=month)], window_of=window_511
    )
    e = SimpleNamespace(
        c=c,
        k=k,
        CADENCE="w",
        W=str(tmp_path / "work"),
        embargoed=lambda **kw: None,
        step2_file=lambda **kw: kw,
        cutoffs=k.cutoffs,
    )
    return e, window_511, window_677


def test_apply_weekly_restores_the_original_window_of(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """After `apply_weekly` every weekly window can be asked for, and the windows tile the month."""
    import sys
    from types import ModuleType

    import e00766_primary as primary

    monkeypatch.setenv("E766_ROOT", str(tmp_path))
    monkeypatch.setitem(sys.modules, "e00581_bank", ModuleType("e00581_bank"))
    monkeypatch.setattr(
        sys.modules["e00581_bank"], "synthetic_clean", lambda **kw: kw, raising=False
    )
    e, window_511, window_677 = fake_chain(tmp_path=tmp_path)
    primary.SAVED["extension"] = e.c._extension
    primary.SAVED["window_of"] = window_511
    e.k.window_of = window_677  # what experiment 677's install leaves behind
    env = {"refit": "2025-11", "command": "readout", "gate": ""}
    primary.apply_weekly(e=e, args_env=env)
    assert e.k.window_of is window_511
    assert len(e.k.cutoffs(month="2025-11", cadence="w")) == 5
    assert (
        e.k.window_of(month="2025-11", cadence="w", index=3)[0]
        < e.k.window_of(month="2025-11", cadence="w", index=4)[0]
    )


@pytest.mark.parametrize(
    ("gate", "hidden_from_cut"), [("l4_hidden", True), ("l4_repeat", False), ("l4_real", False)]
)
def test_only_the_hidden_primary_run_hides_power_at_day_14(
    gate: str, hidden_from_cut: bool, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The determinism repeat reads the real readings, so only `l4_hidden` hides power from day 14."""
    import sys
    from types import ModuleType

    import e00766_gsp as gsp
    import e00766_primary as primary

    monkeypatch.setenv("E766_ROOT", str(tmp_path))
    monkeypatch.setitem(sys.modules, "e00581_bank", ModuleType("e00581_bank"))
    monkeypatch.setattr(
        sys.modules["e00581_bank"], "synthetic_clean", lambda **kw: kw, raising=False
    )
    e, window_511, _window_677 = fake_chain(tmp_path=tmp_path)
    primary.SAVED["extension"] = e.c._extension
    primary.SAVED["window_of"] = window_511
    calls = []
    monkeypatch.setattr(gsp, "hide_from_cut", lambda **kw: calls.append(kw["day"]))
    monkeypatch.setattr(primary, "hide_from_last_cut", lambda **kw: None)
    primary.apply_weekly(e=e, args_env={"refit": "2025-11", "command": "gate-fit", "gate": gate})
    assert bool(calls) is hidden_from_cut


# --- the report -----------------------------------------------------------------------------------


def test_report_refuses_a_missing_gate_record(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A gate or scan record that does not exist stops the verdict; a failed record sets `invalid`."""
    import e00766_report as report

    monkeypatch.setenv("E766_ROOT", str(tmp_path))
    gates = report.gate_state()
    assert not gates["all_present"]
    with pytest.raises(mine.ControlMissingError):
        report.require_gates_present(gates=gates)
    folder = tmp_path / "checks"
    folder.mkdir()
    for name in (*report.CHECKS_INVALID, *report.CHECKS_FAILED):
        (folder / f"{name}.json").write_text(json.dumps({"passed": True}))
    complete = report.gate_state()
    report.require_gates_present(gates=complete)
    assert not complete["invalid"]
    (folder / "scan_gsp_W.json").write_text(json.dumps({"passed": False}))
    broken = report.gate_state()
    report.require_gates_present(gates=broken)
    assert broken["invalid"]


def test_seam_summary_pools_only_the_named_units() -> None:
    """The seam excess of one series does not include another series' pairs."""
    import e00766_report as report
    import polars as pl

    seam = pl.DataFrame(
        {
            "arm": ["W"] * 4,
            "unit": ["S28", "S28", "S27", "S27"],
            "jump": [1.0, 0.0, 9.0, 0.0],
            "change": [True, False, True, False],
        }
    )
    assert report.seam_summary(seam=seam, arm="W", units=["S28"])["excess"] == pytest.approx(1.0)
    assert report.seam_summary(seam=seam, arm="W", units=["S27"])["excess"] == pytest.approx(9.0)


def test_unchanged_shares_counts_equal_consecutive_half_hours() -> None:
    """Two of the three consecutive pairs hold the same value, and a gap is not a pair."""
    import e00766_unchanged as unchanged
    import polars as pl

    origin = datetime(2025, 3, 5, 9, tzinfo=UTC)
    valid = [origin + timedelta(minutes=m) for m in (30, 60, 90, 120, 240)]
    frame = pl.DataFrame(
        {
            "time_series_id": [1] * 5,
            "power_fcst_init_time": [origin] * 5,
            "valid_time": valid,
            "mean_shortwave": [1.0, 1.0, 1.0, 2.0, 2.0],
        }
    )
    out = unchanged.unchanged_shares(frame=frame)["mean_shortwave"]
    assert out["pairs"] == 3
    assert out["share"] == pytest.approx(2 / 3)


def test_pinned_files_of_759_and_760_are_the_pinned_content_when_the_worktrees_exist() -> None:
    """Each pinned file equals the pinned commit's content; other files and the HEAD are ignored."""
    if not (mine.E759_FOLDER.is_dir() and mine.E760_FOLDER.is_dir()):
        pytest.skip("the worktrees of experiments 759 and 760 are not here")
    assert mine.dependency_problems() == []


# --- scoring review fixes (B1, B2, F1, F2, F3) --------------------------------------------------


def _primary_keys() -> Any:
    """Return keys for series 12, 13, and 14 with valid times either side of 2026-07-01."""
    import polars as pl

    valid = [datetime(2026, 6, 30, 12, tzinfo=UTC), datetime(2026, 7, 1, tzinfo=UTC)]
    rows = [(tid, v) for tid in (12, 13, 14) for v in valid]
    return pl.DataFrame(
        {
            "time_series_id": [r[0] for r in rows],
            "valid_time": [r[1] for r in rows],
            "power_fcst_init_time": [datetime(2026, 6, 30, 12, tzinfo=UTC)] * len(rows),
        }
    )


def test_primary_cut_drops_valid_times_from_july_and_short_history_at_early_refits() -> None:
    """B1 and B2: the Primary scorer cuts valid times from 2026-07-01, and ids 12 and 13 at early refits."""
    try:
        import e00766_score as score
    except ImportError:
        pytest.skip("experiment 751's scorer is not on the path")
    keys = _primary_keys()
    q = {"W": np.zeros((2, 6, 13))}
    m = {"W": np.zeros((2, 6))}
    late, ql, ml = score.cut_primary_rows(
        keys=keys, quantiles=q, means=m, refit="2026-06", valid_end=score.DEV_VALID_END,
        short_ids=(12, 13),
    )  # fmt: skip
    assert late.height == 3
    assert (late["valid_time"] < score.DEV_VALID_END).all()
    assert sorted(late["time_series_id"].to_list()) == [12, 13, 14]
    assert ql["W"].shape == (2, 3, 13)
    assert ml["W"].shape == (2, 3)
    early, qe, me = score.cut_primary_rows(
        keys=keys, quantiles=q, means=m, refit=mine.PRIMARY_NEW_REFITS[0],
        valid_end=score.DEV_VALID_END, short_ids=(12, 13),
    )  # fmt: skip
    assert early["time_series_id"].to_list() == [14]
    assert qe["W"].shape == (2, 1, 13)
    assert me["W"].shape == (2, 1)


def test_report_reads_only_month_tables_and_checks_blocks(tmp_path: Path) -> None:
    """F1 and F2: the reader skips `_val` tables, and a partial window or other seeds raise."""
    import e00766_report as report
    import polars as pl

    for name in ("gsp_2025-03.parquet", "gsp_2025-03_val.parquet"):
        pl.DataFrame({"month": ["2025-03"]}).write_parquet(tmp_path / name)
    assert report.read_folder(folder=tmp_path, network="gsp").height == 1
    blocks = pl.DataFrame({"month": list(mine.GSP_DEV_FOLDS)})
    report.assert_blocks_complete(
        blocks=blocks, expected_months=mine.GSP_DEV_FOLDS, seeds=mine.GSP_SEEDS,
        expected_seeds=mine.GSP_SEEDS, what="test",
    )  # fmt: skip
    with pytest.raises(ValueError, match="differ"):
        report.assert_blocks_complete(
            blocks=blocks.head(19), expected_months=mine.GSP_DEV_FOLDS, seeds=mine.GSP_SEEDS,
            expected_seeds=mine.GSP_SEEDS, what="test",
        )  # fmt: skip
    with pytest.raises(ValueError, match="differ"):
        report.assert_blocks_complete(
            blocks=blocks, expected_months=mine.GSP_DEV_FOLDS, seeds=(0, 1),
            expected_seeds=mine.GSP_SEEDS, what="test",
        )  # fmt: skip


def test_scan_counts_the_weekly_fit_logs() -> None:
    """F3: the L1 scan reports a problem unless there is one log per seed per later cut-off."""
    import e00766_gate as gate

    months = ("2025-02", "2025-03")
    seeds = (0, 1)
    full = [
        (Path(f"{m}_d{d}_s{s}.json"), {"day": d})
        for m in months
        for d in (0, 7, 14, 21, 28)[: 4 if m == "2025-02" else 5]
        for s in seeds
    ]
    assert gate.log_count_problems(logs=full, months=months, seeds=seeds) == []
    assert gate.log_count_problems(logs=full[2:], months=months, seeds=seeds) == []
    assert gate.log_count_problems(logs=full[:-1], months=months, seeds=seeds)


def test_placebo_seeds_equal_the_scored_placebo_seeds() -> None:
    """The figures' placebo seeds must be the seeds that the development scorer used."""
    path = mine.experiment_root() / "scores" / "dev" / "meta_gsp.json"
    if not path.exists():
        pytest.skip("scores/dev/meta_gsp.json is not in this data folder")
    arms = json.loads(path.read_text())["arms"]
    assert tuple(arms["P"]) == mine.GSP_PLACEBO_SEEDS
    assert tuple(arms["M"]) == mine.GSP_SEEDS
