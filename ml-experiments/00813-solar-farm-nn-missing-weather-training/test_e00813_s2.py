"""Tests of stage 2 of experiment 813: calibrator rows, the fold rule, scoring lines, the floor."""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import e00813_common as paths  # noqa: E402
import e00813_s2_cal as cal  # noqa: E402
import e00813_s2_score as score  # noqa: E402
import e00813_score as s1  # noqa: E402

N_Q = cal.N_QUANTILES


def make_rows(
    *, refit: datetime, n: int = 400, seed: int = 0, y_zero_share: float = 0.0
) -> cal.Rows:
    """Return synthetic rows of one refit month with five distinct configurations."""
    rng = np.random.default_rng(seed)
    start = np.datetime64(refit.replace(tzinfo=None), "us")
    time = start + (rng.integers(0, 28 * 48, size=n) * np.timedelta64(30, "m"))
    levels = np.sort(rng.uniform(0.0, 1.0, size=(n, N_Q)), axis=1)
    configs = {
        c: np.clip(levels + 0.01 * i, 0.0, paths.QUANTILE_CAP) for i, c in enumerate(paths.CONFIGS)
    }
    y = rng.uniform(0.0, 1.0, size=n)
    y[rng.uniform(size=n) < y_zero_share] = 0.0
    return cal.Rows(
        refit=refit,
        keys=None,
        time=time,
        run_day=(time.astype("datetime64[D]").astype(np.int64) - 1),
        farm=rng.integers(0, 6, size=n),
        lead=rng.uniform(12.0, 347.0, size=n),
        y=y,
        elevation=rng.uniform(5.0, 60.0, size=n),
        spreads=rng.uniform(0.1, 1.0, size=(n, 4)),
        configs=configs,
    )


def test_input_names_are_807s_21_plus_two_indicators() -> None:
    """The calibrator reads 807's 21 inputs and the two indicators, the indicators last."""
    assert cal.N_INPUTS == 23
    assert cal.INPUT_NAMES[-2:] == ("w_missing", "member_share")
    assert cal.INPUT_NAMES[0] == "q50_frac"
    assert cal.INPUT_NAMES[13:17] == ("ghi_sd", "temp_sd", "wind_sd", "pl_sd")


def test_whole_rows_take_the_mean_spread_and_the_indicator() -> None:
    """A whole-run row has w_missing 1, share 0, and the four spreads at the training mean."""
    rows = make_rows(refit=datetime(2025, 1, 1, tzinfo=UTC))
    mean = np.array([0.5, 0.6, 0.7, 0.8])
    names = np.array(["whole", "full", "members10", "members2"] * 100, dtype=object)
    x, q, _, hi = cal.design_rows(rows=rows, names=names, spread_mean=mean)
    assert x.shape == (400, 23)
    whole = names == "whole"
    assert np.allclose(x[whole][:, cal.SPREAD_SLICE], mean)
    assert (x[whole][:, 21] == 1.0).all()
    assert (x[whole][:, 22] == 0.0).all()
    assert np.allclose(x[names == "full"][:, cal.SPREAD_SLICE], rows.spreads[names == "full"])
    assert np.allclose(x[names == "members10"][:, 22], 1.0 - 10 / 51)
    assert (x[names == "members10"][:, 21] == 0.0).all()
    assert np.allclose(q[whole], rows.configs["whole"][whole])
    assert np.allclose(q[names == "members2"], rows.configs["members2"][names == "members2"])
    assert (hi == paths.QUANTILE_CAP).all()


def test_training_design_doubles_the_rows_and_is_deterministic() -> None:
    """Each row appears as the original and as its masked copy; the draw repeats exactly."""
    rows = make_rows(refit=datetime(2025, 1, 1, tzinfo=UTC))
    mean = rows.spreads.mean(axis=0)
    a = cal.training_design(rows=rows, spread_mean=mean, mask_seed=8130)
    b = cal.training_design(rows=rows, spread_mean=mean, mask_seed=8130)
    c = cal.training_design(rows=rows, spread_mean=mean, mask_seed=8131)
    assert a[0].shape == (800, 23)
    assert all(np.array_equal(u, v) for u, v in zip(a, b, strict=True))
    assert not np.array_equal(a[0], c[0])
    assert (a[0][:400, 21] == 0.0).all()
    assert a[0][400:, 21].mean() > 0.2


def test_fold_split_uses_only_earlier_months_before_the_cutoff_and_drops_zero_rows() -> None:
    """The pool holds earlier refit months only, valid before fold minus one day, no zero rows."""
    fold = datetime(2025, 9, 1, tzinfo=UTC)
    months = [
        make_rows(refit=datetime(2025, m, 1, tzinfo=UTC), seed=m, y_zero_share=0.3)
        for m in range(1, 11)
    ]
    train, stop = cal.split_fold(months=months, fold=fold)
    cutoff = np.datetime64((fold - timedelta(days=1)).replace(tzinfo=None), "us")
    for part in (train, stop):
        assert (part.time < cutoff).all()
        assert not ((part.y == 0.0) & (part.elevation >= 5.0)).any()
        assert np.isfinite(part.y).all()
    stop_start = cutoff - np.timedelta64(61, "D")
    assert (train.time < stop_start).all()
    assert (stop.time >= stop_start).all()
    assert train.n > stop.n > 0


def test_fold_split_raises_on_an_empty_pool() -> None:
    """A fold with no earlier month has no pool."""
    with pytest.raises(ValueError, match="pool is empty"):
        cal.split_fold(
            months=[make_rows(refit=datetime(2025, 9, 1, tzinfo=UTC))],
            fold=datetime(2025, 9, 1, tzinfo=UTC),
        )


def test_config_of_mask_maps_each_pattern_to_a_stored_configuration() -> None:
    """Whole-run loss maps to `whole`, a member count to its `members<k>`, the rest to `full`."""
    from e00813_masks import Mask

    mask = Mask(
        w_missing=np.array([True, False, False, False]),
        members=np.array([51, 25, 10, 51]),
    )
    names = cal.config_of_mask(mask=mask)
    assert list(names) == ["whole", "members25", "members10", "full"]
    assert set(names) <= set(paths.CONFIGS)


def test_day_of_year_matches_the_calendar() -> None:
    """January 1 is day 1, and December 31 of a leap year is day 366."""
    t = np.array(
        ["2026-01-01T00:30", "2028-12-31T12:00", "2026-03-01T00:00"], dtype="datetime64[us]"
    )
    assert list(cal.day_of_year(time=t)) == [1, 366, 60]


def test_stage2_scoring_lines_on_a_calibrated_forecast_that_beats_the_fallback() -> None:
    """A narrow forecast near the truth passes J1 and J2; a wide, flat F loses; widths widen."""
    rng = np.random.default_rng(1)
    n = 40_000
    lead = rng.uniform(12.0, 347.0, size=n)
    y = rng.uniform(0.2, 0.8, size=n)
    levels = np.asarray(s1.LEVELS)

    centre = y + 0.05 * rng.standard_normal(n)

    def around(width: float) -> np.ndarray:
        from scipy.stats import norm

        return np.clip(centre[:, None] + width * norm.ppf(levels)[None, :], 0.0, 1.025)

    narrow, wide, f = around(0.05), around(0.06), np.tile(np.linspace(0.0, 1.0, N_Q), (n, 1))
    systems = {
        "cal_whole": wide,
        "cal_full": narrow,
        "A_raw_whole": wide,
        "A_raw_full": narrow,
        "F": f,
    }
    for config in paths.CONFIGS:
        systems.setdefault(f"cal_{config}", wide)
        systems.setdefault(f"A_raw_{config}", wide)
    data = s1.Rows(
        refit=datetime(2025, 9, 1, tzinfo=UTC),
        lead=lead,
        y=y,
        valid_day=rng.integers(0, 60, size=n),
        run_day=rng.integers(0, 60, size=n),
        farm=rng.integers(0, 6, size=n),
        stale_valid=np.ones(n, dtype=bool),
        systems=systems,
    )
    result = score.score_stage2(data=data)
    assert result["label"].startswith("EXPLORATORY")
    assert result["summary"]["J1"]
    assert result["summary"]["J2"]
    assert result["summary"]["J4"]
    ratio = result["width_ratio"]["whole|1-3"]["ratio"]
    assert ratio == pytest.approx(0.06 / 0.05, rel=0.05)
    assert result["calibration_gain"]["whole"]["cal_minus_raw_crps"] == pytest.approx(0.0)


def test_stage2_j4_bound_is_looser_in_the_last_band() -> None:
    """The J4 bound is 1.00 at lead days 1 to 7 and 0.98 at lead days 8 to 14."""
    assert score.J4_BOUND_LATE == 0.98


def test_stage2_refuses_rows_outside_the_lead_days() -> None:
    """A lead of 400 hours is not in lead days 1 to 14."""
    n = 10
    systems = {
        k: np.tile(np.linspace(0, 1, N_Q), (n, 1))
        for k in [f"{p}_{c}" for p in ("cal", "A_raw") for c in paths.CONFIGS] + ["F", "C_full"]
    }
    data = s1.Rows(
        refit=datetime(2025, 9, 1, tzinfo=UTC),
        lead=np.full(n, 400.0),
        y=np.full(n, 0.5),
        valid_day=np.arange(n),
        run_day=np.arange(n),
        farm=np.zeros(n, dtype=int),
        stale_valid=np.ones(n, dtype=bool),
        systems=systems,
    )
    with pytest.raises(AssertionError, match="outside lead days"):
        score.score_stage2(data=data)


def test_december_floor_counts_farms_on_daylight_half_hours() -> None:
    """A farm counts when it holds power on at least half the daylight half-hours from 1 Dec."""
    base = np.datetime64("2026-12-01T09:00", "us")
    times = base + np.arange(10) * np.timedelta64(30, "m")
    farm = np.repeat([0, 1], 10)
    t = np.tile(times, 2)
    observed = np.concatenate([np.ones(10, dtype=bool), np.array([True] * 4 + [False] * 6)])
    n_ok, shares = score.farms_meeting_floor(
        farm=farm, time=t, observed=observed, first=np.datetime64("2026-12-01T00:00", "us")
    )
    assert n_ok == 1
    assert shares == {0: 1.0, 1: 0.4}
    n_none, _ = score.farms_meeting_floor(
        farm=farm,
        time=t,
        observed=np.zeros(20, dtype=bool),
        first=np.datetime64("2026-12-01", "us"),
    )
    assert n_none == 0


def test_write_json_new_refuses_to_overwrite(tmp_path: Path) -> None:
    """A score file is written once, so a month is never scored twice."""
    path = tmp_path / "stage2_judge.json"
    score.write_json_new(payload={"a": 1}, path=path)
    assert json.loads(path.read_text()) == {"a": 1}
    with pytest.raises(FileExistsError, match="never overwritten"):
        score.write_json_new(payload={"a": 2}, path=path)
    assert json.loads(path.read_text()) == {"a": 1}


def test_rows_and_valid_days_must_equal_stage_ones(tmp_path: Path) -> None:
    """Stage 2 refuses a block whose row count or valid days differ from stage 1's judge file."""
    (tmp_path / "stage1_judge.json").write_text(json.dumps({"rows": 100, "valid_days": 10}))
    score.assert_against_stage1(
        result={"rows": 100, "valid_days": 10}, name="stage1_judge.json", folder=tmp_path
    )
    with pytest.raises(AssertionError, match="valid_days"):
        score.assert_against_stage1(
            result={"rows": 100, "valid_days": 11}, name="stage1_judge.json", folder=tmp_path
        )
    with pytest.raises(AssertionError, match="rows"):
        score.assert_against_stage1(
            result={"rows": 99, "valid_days": 10}, name="stage1_judge.json", folder=tmp_path
        )


def test_the_decisive_months_are_fixed_outside_a_smoke_run(tmp_path: Path) -> None:
    """`--refits` may not change the set of decisive months in a real run."""
    assert len(score.DECISIVE_REFITS) == 14
    assert score.DECISIVE_REFITS[0] == datetime(2025, 9, 1, tzinfo=UTC)
    assert score.DECISIVE_REFITS[-1] == datetime(2026, 10, 1, tzinfo=UTC)
    assert not paths.SMOKE
    with pytest.raises(ValueError, match="only in a smoke run"):
        score.run_decisive(out_dir=tmp_path, refits=[datetime(2025, 9, 1, tzinfo=UTC)])


def test_all_three_coverage_lines_are_judged_per_lead_day() -> None:
    """A forecast whose readings often fall below q01 fails the q01 line of the coverage check."""
    rng = np.random.default_rng(3)
    n = 60_000
    lead = rng.uniform(12.0, 347.0, size=n)
    levels = np.asarray(s1.LEVELS)
    y = rng.uniform(0.3, 0.7, size=n)
    from scipy.stats import norm

    centre = y + 0.05 * rng.standard_normal(n)
    q = np.clip(centre[:, None] + 0.05 * norm.ppf(levels)[None, :], 0.0, 1.025)
    f = np.tile(np.linspace(0.0, 1.0, N_Q), (n, 1))
    # Shift the lowest tail up so that a large share of readings falls below q01.
    biased = q.copy()
    biased[:, 0] = np.maximum(biased[:, 0], y + 0.001 * rng.standard_normal(n) + 0.002)
    biased = np.sort(biased, axis=1)
    losses = {
        "cal_whole": s1.row_losses(q=biased, y=y),
        "F": s1.row_losses(q=f, y=y),
    }
    lead_day = np.floor((lead - s1.FIRST_LEAD_HOURS) / 24.0).astype(int) + 1
    patterns = {"whole": np.ones(n, dtype=bool)}
    judged, _ = score.judge_against_fallback(
        system="cal_whole",
        losses=losses,
        patterns=patterns,
        lead_day=lead_day,
        blocks=rng.integers(0, 60, size=n),
    )
    cell = judged["whole|1"]
    assert {"below01_pass", "above99_pass", "coverage_pass", "below01_x", "above99_x"} <= set(cell)
    assert cell["below01_x"] > score.TAIL_LIMIT
    assert not cell["below01_pass"]
    assert not cell["coverage_pass"]


def test_december_tail_lines_use_the_percent_limits() -> None:
    """The three December lines: inside 85 to 95, below q01 and above q99 at most 1.5."""
    ok = score.tail_lines_percent(shares={"inside90": 90.0, "below01": 1.4, "above99": 0.5})
    assert all(ok.values())
    bad = score.tail_lines_percent(shares={"inside90": 96.449, "below01": 1.888, "above99": 0.5})
    assert not bad["inside90_in_85_95"]
    assert not bad["below01_at_most_limit"]
    assert bad["above99_at_most_limit"]


def test_the_reproduction_file_is_written_once_and_checked_after(tmp_path: Path) -> None:
    """A second reproduction must give the same numbers; it never rewrites the file."""
    path = tmp_path / "december_reproduction_812.json"
    result = {"calibrated_812": {"inside90": 96.449, "below01": 1.888, "rows": 9801, "days": 14}}
    score.store_reproduction(result=result, path=path)
    score.store_reproduction(result=result, path=path)
    moved = {"calibrated_812": {"inside90": 96.0, "below01": 1.888, "rows": 9801, "days": 14}}
    with pytest.raises(AssertionError, match="other shares"):
        score.store_reproduction(result=moved, path=path)


def test_combine_refuses_a_seed_table_with_other_keys(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Every calibrator seed table must carry the fold's keys."""
    import polars as pl

    fold = datetime(2025, 9, 1, tzinfo=UTC)
    monkeypatch.setattr(cal, "CAL_DIR", tmp_path)
    t0 = datetime(2025, 9, 1, tzinfo=UTC)
    keys = pl.DataFrame(
        {"series": ["A", "A"], "init_time": [t0, t0], "time": [t0, t0 + timedelta(minutes=30)]}
    ).with_columns(pl.col("init_time", "time").dt.cast_time_unit("us"))
    columns = {f"cal_{c}_{q}": [0.1, 0.2] for c in paths.CONFIGS for q in cal.QUANTILES}
    good = keys.with_columns([pl.Series(k, v) for k, v in columns.items()])
    other = good.with_columns(series=pl.Series(["B", "B"]))
    good.write_parquet(cal.seed_path(fold=fold, index=0))
    other.write_parquet(cal.seed_path(fold=fold, index=1))
    with pytest.raises(ValueError, match="seed 1 covers different row keys"):
        cal.combine(fold=fold, keys=keys, n_seeds=2)


def test_the_phases_script_uses_gate_records_marker_names() -> None:
    """The launcher checks the three names `gate_record.py` writes, in a separate marker folder."""
    text = (Path(__file__).parent / "e00813_s2_phases.sh").read_text()
    assert "need code_review fixed_code_review smoke_review" in text
    assert "stage2_code_review" not in text
    assert "00813-stage2-markers/00813-solar-farm-nn-missing-weather-training" in text
    assert "E00812_807_DIR" in text
    assert "E00813_GPU_PROCESS_LIMIT:-3" in text


def test_the_december_floor_counts_only_the_daylight_rows_it_is_given() -> None:
    """A night half-hour that is absent from the rows never enters a farm's expected count."""
    base = np.datetime64("2026-12-01T08:00", "us")
    day = base + np.arange(4) * np.timedelta64(30, "m")
    n_ok, shares = score.farms_meeting_floor(
        farm=np.zeros(4, dtype=int),
        time=day,
        observed=np.ones(4, dtype=bool),
        first=np.datetime64("2026-12-01T00:00", "us"),
    )
    assert n_ok == 1
    assert shares == {0: 1.0}
