"""Experiment 739: search every NGED metered series for a reversed sign or an MVA level shift.

Reads the raw power table and the metadata table under `data/NGED/` and writes private summary
tables to the experiment's data folder. Nothing under `data/NGED/` is written.

The tests are defined in the experiment's `result.md`: monthly reference tests whose expected sign
is fixed by data other than the series itself, a step detector that looks for the instant a series
becomes its own mirror image, a power check that injects flips into copies of each series, and a
level-shift check on the MVA series.
"""

import datetime as dt
import secrets
import warnings
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Final, Literal

import numpy as np
import polars as pl
from studies.solar import zenith
from studies.sources import ML_EXPERIMENTS_DATA_DIR, REPO_DATA_DIR
from studies.trial_area import load_trial_area_box

EXPERIMENT_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00739-sign-flip-audit-of-nged-metered-series"
)
"""Where this experiment's private tables are written."""

POWER_PATH: Final[Path] = REPO_DATA_DIR / "NGED" / "power_time_series.delta"
METADATA_PATH: Final[Path] = REPO_DATA_DIR / "NGED" / "metadata.parquet"

KNOWN_FLIP_SERIES: Final[int] = 28
KNOWN_FLIP_INSTANT: Final[dt.datetime] = dt.datetime(2026, 11, 25, 8, 30, tzinfo=dt.UTC)
"""The first half-hour stamp of series 28 that carries the correct sign."""

BOSTON_BSP: Final[int] = 1
SKEGNESS_BSP: Final[int] = 2
WALPOLE_GSP: Final[int] = 27
BICKER_FEN_GSP: Final[int] = 28
BOSTON_MW_PRIMARIES: Final[tuple[int, ...]] = (12, 13, 16, 17, 18)
SKEGNESS_MW_PRIMARIES: Final[tuple[int, ...]] = (7, 8, 10)
BOSTON_MVA_PRIMARIES: Final[tuple[int, ...]] = (3, 14, 15, 26)
SKEGNESS_MVA_PRIMARIES: Final[tuple[int, ...]] = (9, 11, 24, 25)
MVA_PRIMARIES: Final[tuple[int, ...]] = BOSTON_MVA_PRIMARIES + SKEGNESS_MVA_PRIMARIES
MW_WIND: Final[int] = 4
MVA_WIND: Final[tuple[int, ...]] = (5, 6)
SOLAR_FARMS: Final[tuple[int, ...]] = (21, 22, 23, 29, 30, 31)
EXPORT_GENERATORS: Final[tuple[int, ...]] = (19, 33)
BATTERY: Final[int] = 20
SINGLE_READING_SERIES: Final[int] = 32
"""Series 32 has one stored reading and is left out of every test."""

SUBSTATIONS_MW: Final[tuple[int, ...]] = (
    BOSTON_BSP,
    SKEGNESS_BSP,
    WALPOLE_GSP,
    BICKER_FEN_GSP,
    *SKEGNESS_MW_PRIMARIES,
    *BOSTON_MW_PRIMARIES,
)
CUSTOMERS_MW: Final[tuple[int, ...]] = (MW_WIND, *EXPORT_GENERATORS, BATTERY, *SOLAR_FARMS)
MW_SERIES: Final[tuple[int, ...]] = SUBSTATIONS_MW + CUSTOMERS_MW
MVA_SERIES: Final[tuple[int, ...]] = MVA_PRIMARIES + MVA_WIND
GENERATORS_WITH_DATA: Final[tuple[int, ...]] = tuple(sorted((*CUSTOMERS_MW, *MVA_WIND)))
"""The 12 customer meters with more than one reading, which figures and pages show anonymised."""

GENERATOR_LABELS_PATH: Final[Path] = EXPERIMENT_DIR / "generator_labels.parquet"
"""The private mapping of customer meters to labels, drawn once from an unseeded generator so that
nothing in the repository can reproduce it."""

BOSTON_GROUP: Final[frozenset[int]] = frozenset({BOSTON_BSP, WALPOLE_GSP, *BOSTON_MW_PRIMARIES})
PARENT: Final[dict[int, int]] = {
    **dict.fromkeys(BOSTON_MW_PRIMARIES, BOSTON_BSP),
    **dict.fromkeys(SKEGNESS_MW_PRIMARIES, SKEGNESS_BSP),
    BOSTON_BSP: WALPOLE_GSP,
    SKEGNESS_BSP: BICKER_FEN_GSP,
    WALPOLE_GSP: BOSTON_BSP,
    BICKER_FEN_GSP: SKEGNESS_BSP,
}
"""The substation each MW substation is correlated with in test H (a grid supply point takes its
one bulk supply point, as its child)."""

TestName = Literal["D", "H", "H_sister", "S", "W", "P1", "P2", "G", "B1", "B2"]
EXPECTED_SIGN: Final[dict[TestName, int]] = {
    "D": 1,
    "H": 1,
    "H_sister": 1,
    "S": -1,
    "W": 1,
    "P1": 1,
    "P2": 1,
    "G": 1,
    "B1": -1,
    "B2": 1,
}
HIERARCHY_TESTS: Final[frozenset[TestName]] = frozenset({"H", "H_sister"})
"""Tests that cannot tell a flip of both members of a pair from no flip, so never vote."""
CORRELATION_TESTS: Final[frozenset[TestName]] = frozenset({"D", "H", "H_sister", "S", "W", "P2"})
CORRELATION_VOTE_FLOOR: Final[float] = 0.2
LEVEL_VOTE_FLOOR_SHARE: Final[float] = 0.05
"""A test that is not a correlation votes when its statistic is at least this share of the
series' 99th percentile of absolute value."""

WINTER_MONTHS: Final[frozenset[int]] = frozenset({11, 12, 1, 2})
SUMMER_MONTHS: Final[frozenset[int]] = frozenset({4, 5, 6, 7, 8, 9})
MIN_DAYS_PER_MONTH: Final[int] = 10
DAYLIGHT_ZENITH_DEG: Final[float] = 80.0
NIGHT_ZENITH_DEG: Final[float] = 95.0
SOLAR_DAYLIGHT_SHARE: Final[float] = 0.05
"""A row counts as daylight for test S where the mean normalised solar output exceeds this."""
BATTERY_EVENING_HOURS: Final[tuple[int, int]] = (16, 19)

WINDOW_DAYS: Final[int] = 7
MIN_WINDOW_DAYS: Final[int] = 5
NEGATION_RATIO_FLAG: Final[float] = 2.0
PROFILE_SIZE_FLOOR: Final[float] = 0.5
"""A week's profile must have a root-mean-square of at least this share of the series' median
absolute reading for its day to be flagged."""
EVENT_GAP_DAYS: Final[int] = 2

INJECTIONS_PER_SERIES: Final[int] = 8
INJECTION_MARGIN_DAYS: Final[int] = 30
INJECTION_TIME_OF_DAY: Final[dt.timedelta] = dt.timedelta(hours=8, minutes=30)

LEVEL_WINDOW_DAYS: Final[int] = 28
LEVEL_SHIFT_FACTOR: Final[float] = 1.5
PERSISTENCE_WINDOW_DAYS: Final[int] = 90
PERSISTENCE_FACTOR: Final[float] = 1.25
MIN_PERSISTENCE_WINDOW_DAYS: Final[int] = 60
FIRST_WEEK_LEVEL_FACTOR: Final[float] = 2.0
FIRST_WEEK_COMPARISON_DAYS: Final[int] = 28
MIN_LEVEL_WINDOW_DAYS: Final[int] = 20

HALF_HOURS_PER_DAY: Final[int] = 48
MIN_READINGS_FIRST_DAY: Final[int] = 40


def as_datetime(value: object) -> dt.datetime:
    """Narrow a Polars scalar to a datetime.

    Args:
        value: The scalar, such as the result of `Series.min()` on a datetime column.

    Returns:
        The same value, typed as a datetime.

    Raises:
        TypeError: If the value is not a datetime.
    """
    if not isinstance(value, dt.datetime):
        msg = f"expected a datetime, got {type(value).__name__}"
        raise TypeError(msg)
    return value


def col(series_id: int) -> str:
    """Return the wide frame's column name for a series.

    Args:
        series_id: The `time_series_id`.

    Returns:
        The column name.
    """
    return f"s{series_id}"


def load_wide() -> pl.DataFrame:
    """Read the raw power table into one row per half-hour and one column per series.

    Returns:
        A frame with `time` (UTC, every half-hour from the first to the last stamp) and one
        `s<id>` column per series, null where the series has no reading.
    """
    long = (
        pl.scan_delta(str(POWER_PATH))
        .select("time_series_id", "time", "power")
        .collect()
        .cast({"power": pl.Float64})
    )
    duplicates = long.group_by("time_series_id", "time").len().filter(pl.col("len") > 1)
    if duplicates.height:
        msg = f"{duplicates.height} duplicate (series, time) keys in the raw power table"
        raise ValueError(msg)
    wide = long.pivot(on="time_series_id", index="time", values="power")
    wide = wide.rename({c: f"s{c}" for c in wide.columns if c != "time"})
    grid = pl.datetime_range(
        start=as_datetime(long["time"].min()),
        end=as_datetime(long["time"].max()),
        interval="30m",
        time_unit="us",
        time_zone="UTC",
        eager=True,
    ).to_frame("time")
    return grid.join(wide, on="time", how="left").sort("time")


def add_references(*, wide: pl.DataFrame) -> pl.DataFrame:
    """Add the reference columns and the calendar columns the tests read.

    Args:
        wide: The output of `load_wide`.

    Returns:
        The frame with `month`, `day`, `half_hour`, `zenith_deg`, the two MVA demand sums, the
        MVA wind sum, the mean normalised solar output, and one leave-one-out solar mean per farm.
    """
    box = load_trial_area_box()
    centre_zenith = zenith(
        stamps=wide["time"],
        latitude=(box.lat_min + box.lat_max) / 2,
        longitude=(box.lon_min + box.lon_max) / 2,
    )
    normalised = {
        farm: pl.col(col(farm)) / wide[col(farm)].abs().quantile(0.99) for farm in SOLAR_FARMS
    }
    frame = wide.with_columns(
        month=pl.col("time").dt.truncate("1mo"),
        day=pl.col("time").dt.truncate("1d"),
        half_hour=pl.col("time").dt.hour() * 2 + pl.col("time").dt.minute() // 30,
        zenith_deg=pl.Series(values=centre_zenith),
        mva_boston=pl.sum_horizontal(
            [pl.col(col(s)) for s in BOSTON_MVA_PRIMARIES], ignore_nulls=False
        ),
        mva_skegness=pl.sum_horizontal(
            [pl.col(col(s)) for s in SKEGNESS_MVA_PRIMARIES], ignore_nulls=False
        ),
        wind_mva=pl.sum_horizontal([pl.col(col(s)) for s in MVA_WIND], ignore_nulls=False),
        solar_mean=pl.mean_horizontal(list(normalised.values())),
        boston_mw_primaries=pl.sum_horizontal(
            [pl.col(col(s)) for s in BOSTON_MW_PRIMARIES], ignore_nulls=False
        ),
        skegness_mw_primaries=pl.sum_horizontal(
            [pl.col(col(s)) for s in SKEGNESS_MW_PRIMARIES], ignore_nulls=False
        ),
    )
    return frame.with_columns(
        **{
            f"solar_others_{farm}": pl.mean_horizontal(
                [expr for other, expr in normalised.items() if other != farm]
            )
            for farm in SOLAR_FARMS
        }
    )


@dataclass(frozen=True)
class ReferenceTest:
    """One reference test for one series.

    Attributes:
        name: The test's name in the plan.
        series_id: The series tested.
        statistic: Builds the statistic from a frame already restricted to the rows the test reads;
            the frame holds `x` (the series) and `ref` (the reference, where the test has one).
        reference: The reference column, or None for a test on the series alone.
        rows: A filter on the rows the test reads.
        months: The calendar months the test is used in.
        anomaly: Whether `x` and `ref` are replaced by their departure from the month's mean for
            the same half-hour of the day before the statistic is computed.
    """

    name: TestName
    series_id: int
    statistic: Callable[[pl.DataFrame], float | None]
    reference: str | None
    rows: pl.Expr
    months: frozenset[int]
    anomaly: bool = False


ALL_MONTHS: Final[frozenset[int]] = frozenset(range(1, 13))


def _correlation(frame: pl.DataFrame) -> float | None:
    if frame.height < 3 or frame["x"].std() == 0 or frame["ref"].std() == 0:
        return None
    return float(np.corrcoef(frame["x"].to_numpy(), frame["ref"].to_numpy())[0, 1])


def _daylight_minus_night(frame: pl.DataFrame) -> float | None:
    day = frame.filter(pl.col("zenith_deg") < DAYLIGHT_ZENITH_DEG)["x"]
    night = frame.filter(pl.col("zenith_deg") > NIGHT_ZENITH_DEG)["x"]
    if day.len() == 0 or night.len() == 0:
        return None
    return float(day.mean()) - float(night.mean())  # ty: ignore[invalid-argument-type]


def _median_of_non_zero(frame: pl.DataFrame) -> float | None:
    non_zero = frame.filter(pl.col("x") != 0)["x"]
    return None if non_zero.len() == 0 else float(non_zero.median())  # ty: ignore[invalid-argument-type]


def _mean(frame: pl.DataFrame) -> float | None:
    return None if frame.height == 0 else float(frame["x"].mean())  # ty: ignore[invalid-argument-type]


def _evening_minus_rest(frame: pl.DataFrame) -> float | None:
    start, end = BATTERY_EVENING_HOURS
    is_evening = pl.col("time").dt.hour().is_between(start, end, closed="left")
    evening = frame.filter(is_evening)["x"]
    rest = frame.filter(~is_evening)["x"]
    if evening.len() == 0 or rest.len() == 0:
        return None
    return float(evening.mean()) - float(rest.mean())  # ty: ignore[invalid-argument-type]


def _test(
    name: TestName,
    series_id: int,
    statistic: Callable[[pl.DataFrame], float | None],
    *,
    reference: str | None = None,
    rows: pl.Expr | None = None,
    months: frozenset[int] = ALL_MONTHS,
    anomaly: bool = False,
) -> ReferenceTest:
    return ReferenceTest(
        name=name,
        series_id=series_id,
        statistic=statistic,
        reference=reference,
        rows=pl.lit(value=True) if rows is None else rows,
        months=months,
        anomaly=anomaly,
    )


def reference_tests() -> list[ReferenceTest]:
    """Return every reference test the plan names, one per (series, test).

    Returns:
        The tests.
    """
    daylight = pl.col("solar_mean") > SOLAR_DAYLIGHT_SHARE
    tests: list[ReferenceTest] = []
    for series in SUBSTATIONS_MW:
        demand = "mva_boston" if series in BOSTON_GROUP else "mva_skegness"
        tests += [
            _test("D", series, _correlation, reference=demand, months=WINTER_MONTHS),
            _test("H", series, _correlation, reference=col(PARENT[series])),
            _test(
                "S",
                series,
                _correlation,
                reference="solar_mean",
                rows=daylight,
                months=SUMMER_MONTHS,
                anomaly=True,
            ),
        ]
    tests += [
        _test("H_sister", 12, _correlation, reference=col(13)),
        _test("H_sister", 13, _correlation, reference=col(12)),
        _test("W", MW_WIND, _correlation, reference="wind_mva"),
    ]
    for farm in SOLAR_FARMS:
        tests += [
            _test("P1", farm, _daylight_minus_night),
            _test("P2", farm, _correlation, reference=f"solar_others_{farm}"),
        ]
    tests += [_test("G", generator, _median_of_non_zero) for generator in EXPORT_GENERATORS]
    tests += [
        _test("B1", BATTERY, _mean),
        _test("B2", BATTERY, _evening_minus_rest),
    ]
    return tests


def _test_rows(*, frame: pl.DataFrame, test: ReferenceTest, sign: float = 1.0) -> pl.DataFrame:
    columns = [
        pl.col("time"),
        pl.col("month"),
        pl.col("day"),
        pl.col("half_hour"),
        pl.col("zenith_deg"),
        (pl.col(col(test.series_id)) * sign).alias("x"),
    ]
    if test.reference is not None:
        columns.append(pl.col(test.reference).alias("ref"))
    rows = frame.filter(test.rows).select(columns).drop_nulls()
    if test.anomaly:
        rows = rows.with_columns(
            (pl.col(name) - pl.col(name).mean().over("month", "half_hour")) for name in ("x", "ref")
        )
    return rows


def series_scales(*, frame: pl.DataFrame) -> dict[int, float]:
    """Return each MW series' 99th percentile of absolute value, the floor's scale for level tests.

    Args:
        frame: The wide frame.

    Returns:
        The scale of each MW series.
    """
    return {s: float(frame[col(s)].abs().quantile(0.99)) for s in MW_SERIES}  # ty: ignore[invalid-argument-type]


def vote(*, test: TestName, statistic: float, scale: float) -> int:
    """Return a test's vote: +1 for the expected sign, -1 for the wrong sign, 0 to abstain.

    A hierarchy test never votes. A correlation votes when its size is at least
    `CORRELATION_VOTE_FLOOR`, any other statistic when its size is at least
    `LEVEL_VOTE_FLOOR_SHARE` of the series' scale.

    Args:
        test: The test's name.
        statistic: The test's statistic.
        scale: The series' 99th percentile of absolute value.

    Returns:
        The vote.
    """
    if test in HIERARCHY_TESTS:
        return 0
    floor = CORRELATION_VOTE_FLOOR if test in CORRELATION_TESTS else LEVEL_VOTE_FLOOR_SHARE * scale
    if abs(statistic) < floor:
        return 0
    return 1 if np.sign(statistic) == EXPECTED_SIGN[test] else -1


def monthly_reference_tests(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Compute every reference test per calendar month.

    Args:
        frame: The output of `add_references`.

    Returns:
        One row per (series, test, month) with at least `MIN_DAYS_PER_MONTH` days of rows:
        `series_id`, `test`, `month`, `n_days`, `statistic`, `expected_sign`, `agrees` (whether
        the statistic's sign is the expected sign), and `vote` (see `vote`).
    """
    scales = series_scales(frame=frame)
    records: list[dict[str, object]] = []
    for test in reference_tests():
        rows = _test_rows(frame=frame, test=test)
        for (month,), group in rows.group_by("month", maintain_order=True):
            if month.month not in test.months:  # ty: ignore[unresolved-attribute]
                continue
            n_days = group["day"].n_unique()
            if n_days < MIN_DAYS_PER_MONTH:
                continue
            statistic = test.statistic(group)
            if statistic is None or statistic == 0:
                continue
            records.append(
                {
                    "series_id": test.series_id,
                    "test": test.name,
                    "month": month,
                    "n_days": n_days,
                    "statistic": statistic,
                    "expected_sign": EXPECTED_SIGN[test.name],
                    "agrees": bool(np.sign(statistic) == EXPECTED_SIGN[test.name]),
                    "vote": vote(test=test.name, statistic=statistic, scale=scales[test.series_id]),
                }
            )
    return pl.DataFrame(records).sort("series_id", "test", "month")


def window_reference_tests(
    *,
    frame: pl.DataFrame,
    series_id: int,
    start: dt.datetime,
    end: dt.datetime,
    scale: float,
    month: int,
) -> pl.DataFrame:
    """Compute every reference test of one series over one window, ignoring the test's months.

    Args:
        frame: The output of `add_references`.
        series_id: The series.
        start: The window's first stamp (inclusive).
        end: The window's end (exclusive).
        scale: The series' 99th percentile of absolute value, for `vote`.
        month: The calendar month whose tests apply (a test outside its months is skipped), the
            month of the event's pivot for both of its windows.

    Returns:
        One row per test with at least `MIN_WINDOW_DAYS` days of rows in the window: `test`,
        `n_days`, `statistic`, `agrees`, and `vote`.
    """
    window = frame.filter(pl.col("time").is_between(start, end, closed="left"))
    records: list[dict[str, object]] = []
    for test in reference_tests():
        if test.series_id != series_id or month not in test.months:
            continue
        rows = _test_rows(frame=window, test=test)
        n_days = rows["day"].n_unique()
        if n_days < MIN_WINDOW_DAYS:
            continue
        statistic = test.statistic(rows)
        if statistic is None or statistic == 0:
            continue
        records.append(
            {
                "test": test.name,
                "n_days": n_days,
                "statistic": statistic,
                "agrees": bool(np.sign(statistic) == EXPECTED_SIGN[test.name]),
                "vote": vote(test=test.name, statistic=statistic, scale=scale),
            }
        )
    schema = {
        "test": pl.String,
        "n_days": pl.Int64,
        "statistic": pl.Float64,
        "agrees": pl.Boolean,
        "vote": pl.Int64,
    }
    return pl.DataFrame(records, schema=schema)


def daily_profiles(*, values: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Arrange one series into a day-by-half-hour matrix.

    Args:
        values: `time` and `x` for one series, on the full half-hour grid.

    Returns:
        The day start of each row, and a (days, 48) array with NaN where there is no reading.
    """
    days = values["time"].dt.truncate("1d")
    first_day = as_datetime(days.min())
    day_index = ((days - first_day).dt.total_days()).to_numpy()  # ty: ignore[unsupported-operator]
    half_hour = (values["time"].dt.hour() * 2 + values["time"].dt.minute() // 30).to_numpy()
    n_days = int(day_index.max()) + 1
    matrix = np.full((n_days, HALF_HOURS_PER_DAY), np.nan)
    x = values["x"].to_numpy().astype(np.float64)
    matrix[day_index, half_hour] = x
    day_starts = np.array(
        [first_day + dt.timedelta(days=i) for i in range(n_days)],
        dtype=object,  # ty: ignore[unsupported-operator]
    )
    return day_starts, matrix


def _window_profiles(*, matrix: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return, for each day d, the mean profile of the `WINDOW_DAYS` days before d and from d.

    A day with no reading at all does not count towards the window; a profile is NaN where fewer
    than `MIN_WINDOW_DAYS` days have a reading at that half-hour.

    Args:
        matrix: The (days, 48) array from `daily_profiles`.

    Returns:
        Two (days, 48) arrays: the profile before and the profile after.
    """
    present = ~np.isnan(matrix)
    filled = np.where(present, matrix, 0.0)
    zero_row = np.zeros((1, HALF_HOURS_PER_DAY))
    sums = np.vstack([zero_row, np.cumsum(filled, axis=0)])
    counts = np.vstack([zero_row, np.cumsum(present, axis=0)])
    n = matrix.shape[0]
    index = np.arange(n)
    lo = np.clip(index - WINDOW_DAYS, 0, n)
    hi = np.clip(index + WINDOW_DAYS, 0, n)
    before_sum = sums[index] - sums[lo]
    before_count = counts[index] - counts[lo]
    after_sum = sums[hi] - sums[index]
    after_count = counts[hi] - counts[index]
    with np.errstate(invalid="ignore", divide="ignore"):
        before = np.where(before_count >= MIN_WINDOW_DAYS, before_sum / before_count, np.nan)
        after = np.where(after_count >= MIN_WINDOW_DAYS, after_sum / after_count, np.nan)
    return before, after


def _rms(array: np.ndarray) -> np.ndarray:
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # an all-NaN row gives NaN
        return np.sqrt(np.nanmean(array**2, axis=1))


def size_floor_of(*, values: pl.DataFrame) -> float:
    """Return the step detector's size floor for one series, from its whole history.

    Args:
        values: `time` and `x` for one series.

    Returns:
        `PROFILE_SIZE_FLOOR` times the series' median absolute reading.
    """
    median = values["x"].abs().median()
    return 0.0 if median is None else PROFILE_SIZE_FLOOR * float(median)  # ty: ignore[invalid-argument-type]


def negation_ratios(*, values: pl.DataFrame, size_floor: float) -> pl.DataFrame:
    """Compute the step detector's negation ratio for every day boundary of one series.

    Args:
        values: `time` and `x` for one series, on the full half-hour grid.
        size_floor: The series' floor from `size_floor_of` over its whole history.

    Returns:
        One row per day with both windows usable: `day`, `ratio`, `rms_before`, `rms_after`,
        `size_floor`, and `flagged`.
    """
    day_starts, matrix = daily_profiles(values=values)
    before, after = _window_profiles(matrix=matrix)
    usable = ~np.isnan(before) & ~np.isnan(after)
    complete = usable.sum(axis=1) == HALF_HOURS_PER_DAY
    before = np.where(usable, before, np.nan)
    after = np.where(usable, after, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        ratio = _rms(after - before) / _rms(after + before)
    rms_before = _rms(before)
    rms_after = _rms(after)
    frame = pl.DataFrame(
        {
            "day": pl.Series(values=list(day_starts), dtype=pl.Datetime("us", "UTC")),
            "ratio": ratio,
            "rms_before": rms_before,
            "rms_after": rms_after,
        }
    ).filter(pl.Series(values=complete))
    return frame.with_columns(
        size_floor=pl.lit(size_floor),
        flagged=pl.col("ratio").is_finite()
        & (pl.col("ratio") >= NEGATION_RATIO_FLAG)
        & (pl.col("rms_before") >= size_floor)
        & (pl.col("rms_after") >= size_floor),
    )


def flagged_events(*, ratios: pl.DataFrame) -> pl.DataFrame:
    """Group flagged days at most `EVENT_GAP_DAYS` apart into events.

    Args:
        ratios: The output of `negation_ratios`.

    Returns:
        One row per event: `first_day`, `last_day`, `peak_day` (the day of largest ratio), and
        `peak_ratio`.
    """
    flagged = ratios.filter("flagged").sort("day")
    if flagged.height == 0:
        return pl.DataFrame(
            schema={
                "first_day": pl.Datetime("us", "UTC"),
                "last_day": pl.Datetime("us", "UTC"),
                "peak_day": pl.Datetime("us", "UTC"),
                "peak_ratio": pl.Float64,
            }
        )
    gap = pl.col("day").diff() > pl.duration(days=EVENT_GAP_DAYS)
    return (
        flagged.with_columns(event=gap.fill_null(value=False).cum_sum())
        .group_by("event", maintain_order=True)
        .agg(
            first_day=pl.col("day").min(),
            last_day=pl.col("day").max(),
            peak_day=pl.col("day").sort_by("ratio").last(),
            peak_ratio=pl.col("ratio").max(),
        )
        .drop("event")
    )


def place_instant(*, values: pl.DataFrame, peak_day: dt.datetime) -> dict[str, object]:
    """Place a flagged event's instant by the best single change from the old sign to the new.

    The reference profile P is the mean by half-hour of the day over the `WINDOW_DAYS` days ending
    at the start of the day before `peak_day`, so it carries the sign the series had before the
    event. Every half-hour t from the day before `peak_day` to the end of the day after it is a
    candidate. The instant is the t that minimises the squared misfit of the readings before t to
    +P and of the readings from t to -P, over the same search window.

    Args:
        values: `time` and `x` for one series, on the full half-hour grid.
        peak_day: The event's day of largest negation ratio.

    Returns:
        `instant` (the stamp of the first reading with the new sign), `reading_before` (the last
        reading before it), and `reading_after` (the reading at it), each None when fewer than
        `MIN_WINDOW_DAYS` days build the profile or no reading falls in the search window.
    """
    empty: dict[str, object] = {"instant": None, "reading_before": None, "reading_after": None}
    reference_end = peak_day - dt.timedelta(days=1)
    reference = values.filter(
        pl.col("time").is_between(
            reference_end - dt.timedelta(days=WINDOW_DAYS), reference_end, closed="left"
        )
    ).with_columns(half_hour=pl.col("time").dt.hour() * 2 + pl.col("time").dt.minute() // 30)
    if reference.drop_nulls("x")["time"].dt.truncate("1d").n_unique() < MIN_WINDOW_DAYS:
        return empty
    profile = reference.group_by("half_hour").agg(profile=pl.col("x").mean())
    search = (
        values.filter(
            pl.col("time").is_between(reference_end, peak_day + dt.timedelta(days=2), closed="left")
        )
        .with_columns(half_hour=pl.col("time").dt.hour() * 2 + pl.col("time").dt.minute() // 30)
        .join(profile, on="half_hour", how="left", maintain_order="left")
        .sort("time")
        .drop_nulls(["x", "profile"])
    )
    if search.height == 0:
        return empty
    x = search["x"].to_numpy()
    reference_profile = search["profile"].to_numpy()
    old_sign_misfit = np.concatenate([[0.0], np.cumsum((x - reference_profile) ** 2)])
    new_sign_misfit = np.concatenate([[0.0], np.cumsum((x + reference_profile) ** 2)])
    # Split k puts readings 0..k-1 on the old sign and k..n-1 on the new sign.
    cost = old_sign_misfit + (new_sign_misfit[-1] - new_sign_misfit)
    k = int(np.argmin(cost[1:-1])) + 1 if search.height > 1 else 0
    return {
        "instant": search["time"][k],
        "reading_before": float(x[k - 1]) if k > 0 else None,
        "reading_after": float(x[k]),
    }


def series_values(*, frame: pl.DataFrame, series_id: int) -> pl.DataFrame:
    """Return `time` and `x` for one series, trimmed to its first and last reading.

    Args:
        frame: The wide frame.
        series_id: The series.

    Returns:
        The trimmed two-column frame on the full half-hour grid.
    """
    values = frame.select("time", x=pl.col(col(series_id)))
    present = values.filter(pl.col("x").is_not_null())["time"]
    return values.filter(pl.col("time").is_between(present.min(), present.max()))


EventOutcomeType = Literal["confirmed", "rejected", "unconfirmed"]


def judge_event(
    *, before: pl.DataFrame, after: pl.DataFrame
) -> tuple[EventOutcomeType, str | None]:
    """Judge a flagged event by the voting reference tests over the windows either side.

    Args:
        before: `window_reference_tests` over the 7 days before the pivot.
        after: `window_reference_tests` over the 7 days from the pivot.

    Returns:
        The outcome, and for a confirmed event the side ("before" or "after") on which the
        changing tests vote the wrong sign, or "mixed" when they disagree about the side. An event
        is confirmed when at least one test votes on both sides and every such test changes its
        vote, rejected when at least one votes on both sides and none changes, and unconfirmed
        otherwise (no test votes on both sides, or the tests conflict).
    """
    both = before.join(after, on="test", suffix="_after").filter(
        (pl.col("vote") != 0) & (pl.col("vote_after") != 0)
    )
    changed = both.filter(pl.col("vote") != pl.col("vote_after"))
    unchanged = both.height - changed.height
    if changed.height > 0 and unchanged == 0:
        wrong_before = (changed["vote"] < 0).all()
        wrong_after = (changed["vote_after"] < 0).all()
        side = "before" if wrong_before else "after" if wrong_after else "mixed"
        return "confirmed", side
    if unchanged > 0 and changed.height == 0:
        return "rejected", None
    return "unconfirmed", None


def judge_instant(
    *, frame: pl.DataFrame, series_id: int, pivot: dt.datetime, scale: float
) -> tuple[pl.DataFrame, EventOutcomeType, str | None]:
    """Compute the reference tests either side of a pivot and judge the event.

    Args:
        frame: The output of `add_references`, possibly with the series replaced by a copy.
        series_id: The series.
        pivot: The placed instant, or the flagged day where no instant could be placed.
        scale: The series' 99th percentile of absolute value, for `vote`.

    Returns:
        The tests either side (one row per test, `_after` columns for the window from the pivot),
        the outcome, and the wrong side.
    """
    window = dt.timedelta(days=WINDOW_DAYS)
    before = window_reference_tests(
        frame=frame,
        series_id=series_id,
        start=pivot - window,
        end=pivot,
        scale=scale,
        month=pivot.month,
    )
    after = window_reference_tests(
        frame=frame,
        series_id=series_id,
        start=pivot,
        end=pivot + window,
        scale=scale,
        month=pivot.month,
    )
    outcome, side = judge_event(before=before, after=after)
    tests = before.join(after, on="test", how="full", suffix="_after").with_columns(
        test=pl.coalesce("test", "test_after")
    )
    return tests, outcome, side


def step_detector(*, frame: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Run the step detector on every MW series and judge each flagged event.

    Args:
        frame: The output of `add_references`.

    Returns:
        The per-day ratios of every series, and one row per flagged event with its placed instant,
        the readings either side, the reference tests either side, and the outcome.
    """
    scales = series_scales(frame=frame)
    all_ratios: list[pl.DataFrame] = []
    events: list[dict[str, object]] = []
    for series in MW_SERIES:
        values = series_values(frame=frame, series_id=series)
        ratios = negation_ratios(values=values, size_floor=size_floor_of(values=values))
        all_ratios.append(ratios.with_columns(series_id=pl.lit(series, dtype=pl.Int32)))
        for event in flagged_events(ratios=ratios).iter_rows(named=True):
            placed = place_instant(values=values, peak_day=event["peak_day"])
            pivot = placed["instant"] or event["peak_day"]
            tests, outcome, side = judge_instant(
                frame=frame,
                series_id=series,
                pivot=pivot,  # ty: ignore[invalid-argument-type]
                scale=scales[series],
            )
            events.append(
                {
                    "series_id": series,
                    **event,
                    **placed,
                    "pivot": pivot,
                    "tests_either_side": tests.select(
                        "test", "statistic", "vote", "statistic_after", "vote_after"
                    ).to_dicts(),
                    "outcome": outcome,
                    "wrong_side": side,
                }
            )
    return pl.concat(all_ratios), pl.DataFrame(events)


def first_full_day(*, frame: pl.DataFrame, series_id: int) -> dt.datetime:
    """Return the start of a series' first day with at least `MIN_READINGS_FIRST_DAY` readings.

    Several series begin with one isolated reading followed by a gap of weeks, so the first stamp
    is not where the series' history really starts.

    Args:
        frame: The wide frame.
        series_id: The series.

    Returns:
        The day's first instant (UTC midnight).
    """
    counts = (
        frame.filter(pl.col(col(series_id)).is_not_null())
        .group_by("day")
        .len()
        .filter(pl.col("len") >= MIN_READINGS_FIRST_DAY)
    )
    return as_datetime(counts["day"].min())


def edge_window_tests(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Test each MW series' first week, and the weeks either side of the cut-over.

    The step detector cannot see a flip in a series' first week, so the first week (from the first
    day with at least `MIN_READINGS_FIRST_DAY` readings) is tested
    against its references directly, and its mean absolute reading is compared with that of the
    next `FIRST_WEEK_COMPARISON_DAYS` days. The cut-over between NGED's two queries is the known
    flip instant of series 28.

    Args:
        frame: The output of `add_references`.

    Returns:
        One row per (series, window, test), with `level_ratio` (the first week's mean absolute
        reading over the next four weeks', null for the other windows).
    """
    scales = series_scales(frame=frame)
    week = dt.timedelta(days=WINDOW_DAYS)
    parts: list[pl.DataFrame] = []
    for series in MW_SERIES:
        first = first_full_day(frame=frame, series_id=series)
        first_week = frame.filter(pl.col("time").is_between(first, first + week, closed="left"))
        next_weeks = frame.filter(
            pl.col("time").is_between(
                first + week,
                first + week + dt.timedelta(days=FIRST_WEEK_COMPARISON_DAYS),
                closed="left",
            )
        )
        first_level = first_week[col(series)].abs().mean()
        next_level = next_weeks[col(series)].abs().mean()
        level_ratio = (
            None
            if first_level is None or not next_level
            else float(first_level) / float(next_level)  # ty: ignore[invalid-argument-type]
        )
        windows = {
            "first_week": (first, first + week, level_ratio),
            "before_cut_over": (KNOWN_FLIP_INSTANT - week, KNOWN_FLIP_INSTANT, None),
            "after_cut_over": (KNOWN_FLIP_INSTANT, KNOWN_FLIP_INSTANT + week, None),
        }
        for window, (start, end, ratio) in windows.items():
            tests = window_reference_tests(
                frame=frame,
                series_id=series,
                start=start,
                end=end,
                scale=scales[series],
                month=start.month if window == "first_week" else KNOWN_FLIP_INSTANT.month,
            )
            parts.append(
                tests.with_columns(
                    series_id=pl.lit(series, dtype=pl.Int32),
                    window=pl.lit(window),
                    window_start=pl.lit(start, dtype=pl.Datetime("us", "UTC")),
                    level_ratio=pl.lit(ratio, dtype=pl.Float64),
                )
            )
    return pl.concat(parts)


def _injection_instants(*, values: pl.DataFrame) -> list[dt.datetime]:
    start: dt.datetime = values["time"].min() + dt.timedelta(days=INJECTION_MARGIN_DAYS)  # ty: ignore[unsupported-operator]
    end: dt.datetime = values["time"].max() - dt.timedelta(days=INJECTION_MARGIN_DAYS)  # ty: ignore[unsupported-operator]
    span_days = (end - start).days
    instants = []
    for k in range(INJECTIONS_PER_SERIES):
        day = start + dt.timedelta(days=round(span_days * (k + 0.5) / INJECTIONS_PER_SERIES))
        instants.append(
            day.replace(hour=0, minute=0, second=0, microsecond=0) + INJECTION_TIME_OF_DAY
        )
    return instants


def injection_check(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Inject flips into copies of every MW series and run the whole rule on each copy.

    Each copy negates every reading before one injected instant. The stored series 28 is first
    negated before its known flip, so its own flip does not count. Only the weeks around the
    instant are copied, which is all the detector and the confirmation read.

    Args:
        frame: The output of `add_references`.

    Returns:
        One row per (series, injected instant): `series_id`, `instant`, `flagged` (a flagged day
        within one day of the instant), `peak_ratio_near`, `outcome` of the confirmation, and
        `found` (flagged and confirmed with the wrong side before the instant).
    """
    scales = series_scales(frame=frame)
    margin = dt.timedelta(days=2 * WINDOW_DAYS + 3)
    records: list[dict[str, object]] = []
    for series in MW_SERIES:
        name = col(series)
        corrected = frame
        if series == KNOWN_FLIP_SERIES:
            corrected = frame.with_columns(
                pl.when(pl.col("time") < KNOWN_FLIP_INSTANT)
                .then(-pl.col(name))
                .otherwise(name)
                .alias(name)
            )
        values = series_values(frame=corrected, series_id=series)
        size_floor = size_floor_of(values=values)
        for instant in _injection_instants(values=values):
            copy = corrected.filter(
                pl.col("time").is_between(instant - margin, instant + margin)
            ).with_columns(
                pl.when(pl.col("time") < instant).then(-pl.col(name)).otherwise(name).alias(name)
            )
            copy_values = copy.select("time", x=pl.col(name))
            if copy_values["x"].count() == 0:
                records.append(
                    {
                        "series_id": series,
                        "instant": instant,
                        "flagged": False,
                        "peak_ratio_near": None,
                        "outcome": None,
                        "placed_instant": None,
                        "found": False,
                    }
                )
                continue
            ratios = negation_ratios(values=copy_values, size_floor=size_floor)
            day = instant.replace(hour=0, minute=0)
            near = ratios.filter(
                pl.col("day").is_between(day - dt.timedelta(days=1), day + dt.timedelta(days=1))
            )
            flagged = bool(near["flagged"].any())
            outcome: EventOutcomeType | None = None
            side: str | None = None
            placed_instant: object = None
            if flagged:
                peak_day = near.filter("flagged").sort("ratio")["day"][-1]
                placed = place_instant(values=copy_values, peak_day=peak_day)
                placed_instant = placed["instant"]
                pivot = placed["instant"] or peak_day
                _, outcome, side = judge_instant(
                    frame=copy,
                    series_id=series,
                    pivot=pivot,  # ty: ignore[invalid-argument-type]
                    scale=scales[series],
                )
            records.append(
                {
                    "series_id": series,
                    "instant": instant,
                    "flagged": flagged,
                    "peak_ratio_near": near["ratio"].max(),
                    "outcome": outcome,
                    "placed_instant": placed_instant,
                    "found": flagged and outcome == "confirmed" and side == "before",
                }
            )
    return pl.DataFrame(records)


def _rolling_ratio(*, days: int, min_samples: int) -> list[pl.Expr]:
    def before(name: str) -> pl.Expr:
        return pl.col(name).rolling_sum(days, min_samples=min_samples).shift(1)

    def after(name: str) -> pl.Expr:
        return pl.col(name).reverse().rolling_sum(days, min_samples=min_samples).reverse()

    return [
        (before("x") / before("ref")).alias(f"ratio_before_{days}"),
        (after("x") / after("ref")).alias(f"ratio_after_{days}"),
        before("valid").alias(f"n_before_{days}"),
        after("valid").alias(f"n_after_{days}"),
    ]


def _cut_over_shift(
    *, daily: pl.DataFrame, series_id: int, complete: dict[int, pl.Expr]
) -> float | None:
    """Return the ratio-to-reference over the week from the cut-over over the week before it.

    Args:
        daily: The daily means built in `mva_level_shifts`.
        series_id: The MVA series.
        complete: Per series, whether a day has all 48 readings.

    Returns:
        The shift, or None where either week has fewer than `MIN_WINDOW_DAYS` complete days.
    """
    if series_id in MVA_PRIMARIES:
        others = [s for s in MVA_PRIMARIES if s != series_id]
        reference = pl.sum_horizontal([pl.col(col(s)) for s in others])
        ok = pl.all_horizontal([complete[s] for s in (series_id, *others)])
    else:
        reference = pl.col(col(MW_WIND))
        ok = complete[series_id] & complete[MW_WIND]
    cut_over_day = KNOWN_FLIP_INSTANT.replace(hour=0, minute=0)
    week = dt.timedelta(days=WINDOW_DAYS)
    ratios = []
    for start in (cut_over_day - week, cut_over_day):
        days = daily.filter(pl.col("day").is_between(start, start + week, closed="left") & ok)
        if days.height < MIN_WINDOW_DAYS:
            return None
        ratios.append(
            float(days[col(series_id)].sum()) / float(days.select(reference).sum().item())
        )
    return ratios[1] / ratios[0]


def mva_level_shifts(*, frame: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Look for a persistent level shift in each MVA series relative to a reference.

    A Primary's reference is the sum of the other seven MVA Primaries; a wind farm's is the
    absolute output of the MW wind farm. The ratio of the series' sum to the reference's sum is
    taken over the `LEVEL_WINDOW_DAYS` days before and from each day, and again over
    `PERSISTENCE_WINDOW_DAYS` days.

    Args:
        frame: The output of `add_references`.

    Returns:
        The per-day ratios (`series_id`, `day`, the two short and two long ratios, `shift`,
        `long_shift`, `flagged`, and `persistent`), and one row per MVA series with its count of
        negative readings.
    """
    daily = (
        frame.group_by("day")
        .agg(
            *(pl.col(col(s)).mean() for s in MVA_SERIES),
            pl.col(col(MW_WIND)).abs().mean(),
            *(pl.col(col(s)).count().alias(f"n_{s}") for s in (*MVA_SERIES, MW_WIND)),
        )
        .sort("day")
    )
    complete = {s: pl.col(f"n_{s}") == HALF_HOURS_PER_DAY for s in (*MVA_SERIES, MW_WIND)}
    short, long = LEVEL_WINDOW_DAYS, PERSISTENCE_WINDOW_DAYS
    parts: list[pl.DataFrame] = []
    for series in MVA_SERIES:
        if series in MVA_PRIMARIES:
            others = [s for s in MVA_PRIMARIES if s != series]
            reference = pl.sum_horizontal([pl.col(col(s)) for s in others])
            ok = pl.all_horizontal([complete[s] for s in (series, *others)])
        else:
            reference = pl.col(col(MW_WIND))
            ok = complete[series] & complete[MW_WIND]
        base = daily.select(
            "day",
            x=pl.when(ok).then(pl.col(col(series))).fill_null(0.0),
            ref=pl.when(ok).then(reference).fill_null(0.0),
            valid=ok.cast(pl.Int64),
        )
        rolled = base.with_columns(
            *_rolling_ratio(days=short, min_samples=short),
            *_rolling_ratio(days=long, min_samples=MIN_PERSISTENCE_WINDOW_DAYS),
        ).filter(
            (pl.col(f"n_before_{short}") >= MIN_LEVEL_WINDOW_DAYS)
            & (pl.col(f"n_after_{short}") >= MIN_LEVEL_WINDOW_DAYS)
        )
        shift = pl.col(f"ratio_after_{short}") / pl.col(f"ratio_before_{short}")
        long_shift = pl.col(f"ratio_after_{long}") / pl.col(f"ratio_before_{long}")
        long_complete = (pl.col(f"n_before_{long}") >= MIN_PERSISTENCE_WINDOW_DAYS) & (
            pl.col(f"n_after_{long}") >= MIN_PERSISTENCE_WINDOW_DAYS
        )
        up = (pl.col("shift") > LEVEL_SHIFT_FACTOR) & (pl.col("long_shift") > PERSISTENCE_FACTOR)
        down = (pl.col("shift") < 1 / LEVEL_SHIFT_FACTOR) & (
            pl.col("long_shift") < 1 / PERSISTENCE_FACTOR
        )
        parts.append(
            rolled.select(
                "day",
                pl.col(f"ratio_before_{short}").alias("ratio_before"),
                pl.col(f"ratio_after_{short}").alias("ratio_after"),
                series_id=pl.lit(series, dtype=pl.Int32),
                shift=shift,
                long_shift=pl.when(long_complete).then(long_shift),
            ).with_columns(
                flagged=(pl.col("shift") > LEVEL_SHIFT_FACTOR)
                | (pl.col("shift") < 1 / LEVEL_SHIFT_FACTOR),
                persistent=(up | down).fill_null(value=False),
            )
        )
    negatives = pl.DataFrame(
        [
            {
                "series_id": s,
                "n_readings": frame[col(s)].count(),
                "n_negative": int((frame[col(s)] < 0).sum()),
                "min_reading": frame[col(s)].min(),
                "cut_over_shift": _cut_over_shift(daily=daily, series_id=s, complete=complete),
            }
            for s in MVA_SERIES
        ]
    )
    return pl.concat(parts), negatives


def generator_labels() -> pl.DataFrame:
    """Return the anonymised label of each customer meter with data.

    The labels are read from the private data folder. Where no labels exist yet, they are drawn
    once from the operating system's random source and written there, so the repository holds no
    seed from which the mapping could be rebuilt.

    Returns:
        `series_id` and `label` (G1 to G12), private: the mapping is never published.
    """
    if GENERATOR_LABELS_PATH.exists():
        return pl.read_parquet(GENERATOR_LABELS_PATH)
    order = secrets.SystemRandom().sample(
        range(len(GENERATORS_WITH_DATA)), k=len(GENERATORS_WITH_DATA)
    )
    labels = pl.DataFrame(
        {
            "series_id": [GENERATORS_WITH_DATA[i] for i in order],
            "label": [f"G{k + 1}" for k in range(len(order))],
        }
    ).sort("series_id")
    GENERATOR_LABELS_PATH.parent.mkdir(parents=True, exist_ok=True)
    labels.write_parquet(GENERATOR_LABELS_PATH)
    return labels


def main() -> None:
    """Run every test and write the private tables."""
    EXPERIMENT_DIR.mkdir(parents=True, exist_ok=True)
    frame = add_references(wide=load_wide())
    tables: dict[str, pl.DataFrame] = {"generator_labels": generator_labels()}
    tables["monthly_tests"] = monthly_reference_tests(frame=frame)
    tables["step_ratios"], tables["step_events"] = step_detector(frame=frame)
    tables["edge_windows"] = edge_window_tests(frame=frame)
    tables["injections"] = injection_check(frame=frame)
    tables["mva_shifts"], tables["mva_negatives"] = mva_level_shifts(frame=frame)
    for name, table in tables.items():
        path = EXPERIMENT_DIR / f"{name}.parquet"
        temporary = path.with_suffix(".tmp")
        table.write_parquet(temporary)
        temporary.replace(path)
        print(f"wrote {path.name}: {table.height} rows")


if __name__ == "__main__":
    main()
