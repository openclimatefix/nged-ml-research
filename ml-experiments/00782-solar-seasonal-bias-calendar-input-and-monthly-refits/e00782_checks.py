"""Known-answer and look-ahead checks of experiment 782's own machinery, run before any fit.

Each check raises `AssertionError` on a failure and prints one line on success; the run writes
`checks.json` to the experiment's data folder.

1. **Calendar pair.** The sine and the cosine depend on the valid time alone (a changed origin or
   run time leaves them unchanged), lie on the unit circle, repeat across the 366 days, and the
   permuted pair of family NP is a bijection of the day of the year that fixes no season.
2. **Refit and age bookkeeping.** The quarterly cadence serves each origin month from the latest
   quarterly refit; every origin month has ages 0, 1, and 2 among the 14 monthly refits; the first
   refit is 2025-09-01.
3. **Bootstrap known answer.** On a synthetic table with known monthly errors, SB equals the mean
   absolute monthly error, an arm that adds a known shift to every month moves SB by that shift, a
   table whose blocks are all equal gives a zero-width interval, and each month's resample draws
   only that month's own blocks.
4. **Block split.** Origins on 2026-06-16 are development, 2026-06-17 to 2026-06-30 belong to
   neither block, and 2026-07-01 is confirmatory.
"""

import json
import os
from datetime import UTC, date, datetime, timedelta

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00782_analysis as analysis
import e00782_cells as cells
import e00782_common as paths
import e00782_solar_fit as fit
import numpy as np
import polars as pl


def check_calendar() -> str:
    """Check the calendar pair and its permuted placebo."""
    times = pl.Series(
        [datetime(2026, 1, 1, 0, 30, tzinfo=UTC), datetime(2026, 7, 1, 12, 0, tzinfo=UTC)]
    )
    sin, cos = paths.calendar_columns(valid_time=times, permuted=False)
    again_sin, again_cos = paths.calendar_columns(valid_time=times.clone(), permuted=False)
    assert np.array_equal(sin, again_sin)
    assert np.array_equal(cos, again_cos)
    assert np.allclose(sin**2 + cos**2, 1.0)
    year = pl.Series([datetime(2026, 1, 1, 12, tzinfo=UTC) + timedelta(days=k) for k in range(365)])
    s_all, _c_all = paths.calendar_columns(valid_time=year, permuted=False)
    assert len({round(float(a), 9) for a in s_all}) > 300
    p_sin, p_cos = paths.calendar_columns(valid_time=year, permuted=True)
    pairs = {(round(float(a), 9), round(float(b), 9)) for a, b in zip(p_sin, p_cos, strict=True)}
    assert len(pairs) == 365, "the permutation must map the 365 days to distinct days"
    assert not np.allclose(p_sin, s_all), "the permuted pair must differ from the true pair"
    corr = float(np.corrcoef(p_sin, s_all)[0, 1])
    assert abs(corr) < 0.3, f"the permuted pair follows the season (correlation {corr:.2f})"
    return f"calendar pair ok (permuted pair's correlation with the true sine {corr:.2f})"


def check_bookkeeping() -> str:
    """Check the refit dates, ages, and quarterly serving."""
    if paths.SMOKE:
        return "bookkeeping skipped in a smoke test"
    assert paths.REFITS[0] == datetime(2025, 9, 1, tzinfo=UTC)
    assert paths.REFITS[-1] == datetime(2026, 10, 1, tzinfo=UTC)
    assert len(paths.REFITS) == 14
    refit_months = {r.date() for r in paths.REFITS}
    for month in paths.ORIGIN_MONTHS:
        for age in paths.AGES:
            assert paths.month_add(start=month, months=-age) in refit_months
    expected = {
        date(2025, 11, 1): 0,
        date(2025, 12, 1): 1,
        date(2026, 1, 1): 2,
        date(2026, 2, 1): 0,
        date(2026, 10, 1): 2,
    }
    for month, age in expected.items():
        assert cells.quarterly_age(month=month) == age, (month, age)
    return "refit and age bookkeeping ok"


def check_bootstrap() -> str:
    """Check SB and its resampling on a synthetic table with known answers."""
    n_months = 4
    truth = np.array([4.0, -3.0, 0.5, -1.0])
    rng = np.random.default_rng(0)
    counts = np.full((n_months, analysis.N_BLOCKS), 100.0)
    sums = truth[:, None] * counts
    valid = np.ones((n_months, analysis.N_BLOCKS), dtype=bool)
    valid[3, 3] = False
    idx = analysis.draws(valid=valid, resamples=500)
    flat = analysis.monthly_error(sums=sums, counts=counts, idx=idx)
    assert np.allclose(flat, truth[None, :]), "equal blocks must give the known monthly error"
    sb = analysis.seasonal_bias(error=flat, columns=list(range(n_months)))
    assert np.allclose(sb, np.abs(truth).mean())
    lo, hi = analysis.interval(values=sb, level=99.0)
    assert hi - lo < 1e-9, "equal blocks must give a zero-width interval"
    shifted = (truth + 1.5)[:, None] * counts
    sb_shift = analysis.seasonal_bias(
        error=analysis.monthly_error(sums=shifted, counts=counts, idx=idx), columns=[0, 1, 2, 3]
    )
    assert np.allclose(sb_shift - sb, np.abs(truth + 1.5).mean() - np.abs(truth).mean())
    noisy = sums + rng.normal(0.0, 30.0, size=sums.shape)
    resampled = analysis.resum(table=noisy, idx=idx)
    for month in range(n_months):
        own = {round(float(b), 6) for b in noisy[month]}
        for r in range(50):
            drawn = [noisy[month, k] for k in idx[r, month] if k >= 0]
            assert len(drawn) == valid[month].sum(), "a month draws as many blocks as it holds"
            assert {round(float(d), 6) for d in drawn} <= own
            assert all(valid[month, k] for k in idx[r, month] if k >= 0), "no empty block drawn"
        assert resampled.shape == (500, n_months)
    if not paths.SMOKE:
        june = analysis.calendar_layout(months=(date(2026, 6, 1),), part="dev")
        assert june.tolist() == [[True, True, True, False]], (
            "June origins stop on 16 June: 3 blocks"
        )
    return "bootstrap known answers ok"


def check_lookahead() -> str:
    """Check that no training row sees the refit's future, and that the assertion catches one."""
    refit = datetime(2026, 1, 1, tzinfo=UTC)
    hour = timedelta(hours=1)
    cutoff = refit - timedelta(days=paths.REFIT_GAP_DAYS)
    times = [cutoff - 2 * hour, cutoff - hour, cutoff, cutoff + hour, refit + hour]
    inits = [refit - 2 * hour, refit - hour, refit - hour, refit - hour, refit + hour]
    frame = pl.DataFrame({"time": times, "init_time": inits, "actual": [1.0] * 5}).with_columns(
        pl.col("time").dt.cast_time_unit("us").dt.replace_time_zone("UTC"),
        pl.col("init_time").dt.cast_time_unit("us").dt.replace_time_zone("UTC"),
    )
    train = fit.training_rows(frame=frame, refit=refit)
    assert train.height == 2, f"only half-hours before the cut may train, got {train.height}"
    assert fit.assert_training_cut(train=train, refit=refit) == cutoff - hour
    late_time = frame.filter(pl.col("time") == cutoff)
    late_run = frame.filter(pl.col("init_time") >= refit)
    for bad in (late_time, late_run):
        try:
            fit.assert_training_cut(train=bad, refit=refit)
        except AssertionError:
            continue
        msg = "assert_training_cut accepted a row from the refit's future"
        raise AssertionError(msg)
    nan_row = frame.head(1).with_columns(actual=pl.lit(float("nan")))
    assert fit.training_rows(frame=nan_row, refit=refit).height == 0, "a NaN target never trains"
    return "look-ahead check ok"


def check_blocks() -> str:
    """Check the development, gap, and confirmatory split of origin dates."""
    if paths.SMOKE:
        return "block split skipped in a smoke test"
    frame = pl.DataFrame(
        {
            "init_time": [
                datetime(2026, 6, 16, tzinfo=UTC),
                datetime(2026, 6, 17, tzinfo=UTC),
                datetime(2026, 6, 30, tzinfo=UTC),
                datetime(2026, 7, 1, tzinfo=UTC),
                datetime(2025, 11, 1, tzinfo=UTC),
            ]
        }
    ).with_columns(part=cells.part_expr())
    assert frame["part"].to_list() == ["dev", "gap", "gap", "conf", "dev"]
    return "block split ok"


def main() -> None:
    """Run every check and write `checks.json`."""
    results = {
        name: fn()
        for name, fn in (
            ("calendar", check_calendar),
            ("bookkeeping", check_bookkeeping),
            ("bootstrap", check_bootstrap),
            ("blocks", check_blocks),
            ("lookahead", check_lookahead),
        )
    }
    for line in results.values():
        print(line, flush=True)
    paths.DATA_DIR.mkdir(parents=True, exist_ok=True)
    (paths.DATA_DIR / "checks.json").write_text(json.dumps(results, indent=2))


if __name__ == "__main__":
    paths.guarded_main(main)
