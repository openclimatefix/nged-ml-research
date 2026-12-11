"""Experiment 778: everything specific to France, in one settings object, `FRANCE`.

The table builder, the look-ahead test, the GAM, the filter, the benchmarks, and the scorer take a
`CountrySettings` and contain no literal that names France, a French data source, or a French date.
A settings object for Great Britain supplies its own `CountrySettings` with its own
`CountryAdapters`, the functions that read one country's files into the frames described below.

Every time in every frame is a timezone-naive UTC `Datetime("us")`, and an hourly row is labelled by
the start of its hour. A "local date" is the calendar date in `CountrySettings.time_zone`.

The France adapters copy six small rules from the France study (`studies/france_dec_2026_misses/`)
rather than importing them, because the study's modules import `xgboost` and the study's own data
paths at import time, and its folder is not on `ty`'s search path. The copies are:

- `_entsoe_gui_hourly`, from the study's `entsoe_check.utc_times` and
  `build_demand_inputs._read_entsoe_file`: an ENTSO-E GUI file labelled `MTU (CET/CEST)` repeats
  the fall-back hour, so its rows are placed from the UTC stamp in the file name, and an hour that
  lacks any of its intervals is null.
- `ENTSOE_LOAD_ONE_HOUR_LATE`, from `build_demand_inputs`: ENTSO-E's actual load from 1 February to
  30 March 2024 is stamped one hour late, and 31 March 2024 is set to null. The constant adds a
  second window, in 2023, that this experiment found.
- `CONSOLIDATED_STAMP_SHIFT`, from `france_demand_shared.CONS_DEF_STAMP_SHIFT`: the measured
  columns of éCO2mix's consolidated files are labelled 30 minutes late.
- `_public_holidays` and `_day_calendar`, from `build_demand_inputs.public_holidays` and
  `calendar_columns`: the 11 public holidays, and a bridge day is a Friday after a Thursday holiday
  or a Monday before a Tuesday holiday.
- `_missing_forecast_days`, from `france_demand_shared.missing_rte_load_days`: a day whose RTE
  forecast is null or zero at every midday hour (10:00 to 14:00 UTC) is dropped from scoring.
- `_school_zone_flags`, from `build_demand_inputs.school_holiday_share`: a zone is on holiday from
  the date of `start_date` up to, but not including, the date of `end_date`, both read in Paris
  time.
"""

import json
import re
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Final, Literal

import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR, PER_STUDY_DIR

OriginNameType = Literal["08utc", "09utc"]
"""The two forecast origins of the series: 08:00 and 09:00 UTC on the day before the target."""

DayTypeSetType = Literal["calendar", "weekday_only"]
"""`calendar` adds public holidays and bridge days to the 7 weekdays; `weekday_only` does not."""
EnsInterpolationType = Literal["pchip_at_stamp", "short_wave_window", "pchip_at_window_midpoint"]
"""How an ENS variable is interpolated in time, member by member, to half-hours.

- `pchip_at_stamp`: the value is at the stamp (temperatures, wind components); a piecewise cubic
  Hermite interpolating polynomial (PCHIP) through the stamps.
- `short_wave_window`: the value is the mean over the step ending at the stamp; production's
  `_resample_radiation`, which keeps each window's mean and follows the sun inside the window.
- `pchip_at_window_midpoint`: the value is the mean over the step ending at the stamp (long-wave,
  precipitation); a PCHIP through the window midpoints, held at the end anchors.
"""


@dataclass(frozen=True)
class SourcePaths:
    """Where the inputs of one country live.

    Attributes:
        experiment_dir: The experiment's data folder, which holds `inputs/` and the outputs.
        source_study_dir: The data folder of the study whose downloads cover the recent years.
    """

    experiment_dir: Path
    source_study_dir: Path


@dataclass(frozen=True)
class Origin:
    """One forecast origin.

    Attributes:
        name: The origin's name, used in file names and columns.
        hour_utc: The origin's hour on the day before the target day, UTC.
        ens_run_days_before: The newest permitted 00:00 UTC ENS run is this many days before the
            target day.
        row_set_id: The id of the scored row set at this origin.
    """

    name: OriginNameType
    hour_utc: int
    ens_run_days_before: int
    row_set_id: str


@dataclass(frozen=True)
class PositiveControl:
    """The published paper's setting that the positive control reproduces.

    Attributes:
        train_start: The first training day (the paper's 2012 start is not on disk).
        train_end: The last training day.
        test_start: The first test day.
        test_end: The last test day.
        paper_mape_gam_pct: The paper's MAPE of the GAM without the filter, percent.
        paper_mape_kalman_pct: The paper's MAPE of the GAM with the dynamic filter, percent.
        tolerance_pct: The prediction P0's tolerance, percentage points.
        invalid_miss_pct: A miss larger than this voids the verdict until explained.
        row_set_id: The id of the control's scored row set.
    """

    train_start: date
    train_end: date
    test_start: date
    test_end: date
    paper_mape_gam_pct: float
    paper_mape_kalman_pct: float
    tolerance_pct: float
    invalid_miss_pct: float
    row_set_id: str


@dataclass(frozen=True)
class CountryAdapters:
    """The functions that read one country's files into the shared frame layouts.

    Attributes:
        load_national: Returns `time`, `actual_mw`, `actual_filled`, `forecast_mw` (the system
            operator's day-ahead forecast), `forecast_filled`, and `source` (String), one row per
            hour of a continuous grid, with every known time-stamp correction applied.
        load_operator_national: Returns `time`, `consumption_mw`, and `vintage` (`consolidated` or
            `real_time`): the system operator's own national consumption series, hourly, labels
            corrected, at most one row per time and vintage.
        load_regional: Returns `series_id`, `time`, `consumption_mw`, and `vintage`, hourly, labels
            corrected, clock-change duplicates removed, at most one row per series and time.
        iter_station_years: Returns, for one year of `station_years`, `station_id`, `time` (the
            file's label), `series_id` (the station's region), `weight` (the station's share of
            its region), `temperature_c`, `humidity_pct`, and `radiation_w_m2` (mean over the hour
            ending at the label).
        station_years: The years `iter_station_years` covers.
        communes: Returns `area_code`, `series_id`, `population`, `latitude`, and `longitude`, one
            row per populated place, restricted to the regional series.
        day_calendar: Takes local dates and returns `local_date`, `public_holiday`, and
            `bridge_day` (Booleans).
        school_holidays: Returns `local_date`, `zone`, and `on_holiday`, one row per date and zone.
        area_zone: Maps an `area_code` to its school-holiday zone, or None.
        tariff_days: Returns `local_date`, `colour` (Int8: 0 blue, 1 white, 2 red), and `season`
            (String), or None where the country has no such tariff.
        missing_forecast_days: Takes `local_date`, `time`, and `forecast_mw` and returns the dates
            whose system-operator forecast was not published.
    """

    load_national: Callable[[SourcePaths], pl.DataFrame]
    load_operator_national: Callable[[SourcePaths], pl.DataFrame]
    load_regional: Callable[[SourcePaths], pl.DataFrame]
    iter_station_years: Callable[[SourcePaths, int], pl.DataFrame]
    station_years: tuple[int, ...]
    communes: Callable[[SourcePaths], pl.DataFrame]
    day_calendar: Callable[[list[date]], pl.DataFrame]
    school_holidays: Callable[[SourcePaths], pl.DataFrame]
    area_zone: Callable[[str], str | None]
    tariff_days: Callable[[SourcePaths], pl.DataFrame] | None
    missing_forecast_days: Callable[[pl.DataFrame], list[date]]


@dataclass(frozen=True)
class CountrySettings:
    """Everything the experiment's code needs to know about one country.

    Attributes:
        country: A lower-case name used in messages.
        experiment_slug: The experiment's data folder name under `ml-experiments/`.
        experiment_id: The experiment's id.
        source_study_name: The study whose data folder holds the recent downloads.
        time_zone: The IANA time zone of the local calendar day.
        national_series_id: The id of the national series.
        regional_series: Region id mapped to its name.
        derived_region: The region rebuilt as national minus the others where missing, or None.
        origins: The forecast origins.
        measured_lag_hours: Measured values must end this many hours before the origin.
        lookback_days: The width of every trailing window (debiasing, correction, rescaling).
        lookback_gap_days: The debiasing and correction windows end this many days before the
            target day.
        min_lookback_values: A trailing mean needs at least this many values per hour of the day.
        lag_fallback_hours: A day lag falls back to an earlier hour at most this far back.
        ens_variables: The ENS variables of the download.
        ens_interpolation: Each ENS variable mapped to its time-interpolation rule.
        ens_clipped_at_zero: Variables clipped at zero after interpolation (precipitation).
        wind_components: The eastward and northward 10 m wind components; the hourly table
            derives `wind_speed_10m` from them per member after interpolation.
        ens_step_hours: The step between the downloaded leads.
        ens_max_lead_hours: The largest downloaded lead.
        ens_corrected: ENS variable mapped to the station column it is corrected to.
        precipitation_variable: The precipitation variable, converted from mm/s to mm/h.
        lockdowns: Inclusive date ranges dropped from every training set.
        training_start: The first training day of every fold.
        embargo_days: Days between the end of training and the fold's first day.
        dev_months: The development months, `YYYY-MM`.
        screen_months: The screen months, reported first as interim.
        sealed_from_month: The first sealed month, `YYYY-MM`; a script refuses this month and
            every later month unless it is given `--sealed`.
        ens_publication_delay_hours: An ENS run is treated as published this many hours after
            its initialisation time; the look-ahead test checks it is published by the origin.
        positive_control: The published setting the positive control reproduces.
        cold_day_threshold_c: A target day is cold below this national mean temperature.
        evening_peak_local_hour: The local hour reported as the evening peak.
        winter_months: The months of the winter slice.
        figure_weeks: Label and first day of each week drawn in the forecast figure.
        tariff_red_days_per_season: Red days in a tariff season, or None.
        tariff_announcement_local: Local time on the day before at which a tariff colour is fixed.
        history_variable: The ENS variable the temperature-history columns are built from.
        history_short_wave_variable: The ENS variable of the trailing short-wave mean.
        history_half_lives_hours: Half-lives of the exponentially smoothed temperatures.
        heating_threshold_c: Heating degree-hours count the degrees below this temperature.
        cooling_threshold_c: Cooling degree-hours count the degrees above this temperature.
        degree_hour_windows_hours: The degree-hours are summed over these many hours before the
            target hour.
        short_wave_history_hours: The short-wave mean covers this many hours before the target.
        history_warm_up_days: The smoothing starts this many days before the origin's run, on the
            first hours of each earlier day's run.
        adapters: The functions that read this country's files.
    """

    country: str
    experiment_slug: str
    experiment_id: int
    source_study_name: str
    time_zone: str
    national_series_id: str
    regional_series: Mapping[str, str]
    derived_region: str | None
    origins: tuple[Origin, ...]
    measured_lag_hours: int
    lookback_days: int
    lookback_gap_days: int
    min_lookback_values: int
    lag_fallback_hours: int
    ens_variables: tuple[str, ...]
    ens_interpolation: Mapping[str, EnsInterpolationType]
    ens_clipped_at_zero: frozenset[str]
    wind_components: tuple[str, str]
    ens_step_hours: int
    ens_max_lead_hours: int
    ens_corrected: Mapping[str, str]
    precipitation_variable: str
    lockdowns: tuple[tuple[date, date], ...]
    training_start: date
    embargo_days: int
    dev_months: tuple[str, ...]
    screen_months: tuple[str, ...]
    sealed_from_month: str
    ens_publication_delay_hours: int
    positive_control: PositiveControl
    cold_day_threshold_c: float
    evening_peak_local_hour: int
    winter_months: tuple[int, ...]
    figure_weeks: tuple[tuple[str, date], ...]
    tariff_red_days_per_season: int | None
    tariff_announcement_local: timedelta | None
    history_variable: str
    history_short_wave_variable: str
    history_half_lives_hours: tuple[int, ...]
    heating_threshold_c: float
    cooling_threshold_c: float
    degree_hour_windows_hours: tuple[int, ...]
    short_wave_history_hours: int
    history_warm_up_days: int
    adapters: CountryAdapters

    @property
    def series_ids(self) -> tuple[str, ...]:
        """The national series first, then the regions in their declared order."""
        return (self.national_series_id, *self.regional_series)

    def origin(self, *, name: str) -> Origin:
        """Return the origin called `name`.

        Args:
            name: An origin name such as `08utc`.

        Returns:
            The origin.

        Raises:
            KeyError: If no origin has that name.
        """
        for origin in self.origins:
            if origin.name == name:
                return origin
        msg = f"no origin called {name!r}; the origins are {[o.name for o in self.origins]}"
        raise KeyError(msg)

    def source_paths(self, *, source_study_dir: Path | None) -> SourcePaths:
        """Return the input folders, with the source study's folder overridable.

        Args:
            source_study_dir: The source study's data folder, or None for the default under
                `DATA_PATH_INTERNAL`.

        Returns:
            The folders.

        Raises:
            FileNotFoundError: If either folder is missing.
        """
        paths = SourcePaths(
            experiment_dir=ML_EXPERIMENTS_DATA_DIR / self.experiment_slug,
            source_study_dir=source_study_dir or PER_STUDY_DIR / self.source_study_name,
        )
        for folder in (paths.experiment_dir, paths.source_study_dir):
            if not folder.is_dir():
                msg = f"{folder} is missing; pass --source-study-dir or set DATA_PATH_INTERNAL"
                raise FileNotFoundError(msg)
        return paths


# ---------------------------------------------------------------------------------------------
# France: national load and RTE's forecast
# ---------------------------------------------------------------------------------------------

ENTSOE_BACKFILL: Final[str] = "inputs/backfill/entsoe/entsoe_load_hourly.parquet"
"""ENTSO-E's actual load and RTE's forecast, 2015 to 2022, from the experiment's backfill."""
ENTSOE_GUI_GLOB: Final[str] = "inputs/entsoe/GUI_TOTAL_LOAD_DAYAHEAD_*.csv"
"""The source study's ENTSO-E GUI files, 2023 onwards."""
ENTSOE_LOAD_ONE_HOUR_LATE: Final[tuple[tuple[date, date, tuple[date, ...]], ...]] = (
    (date(2023, 7, 21), date(2023, 10, 31), (date(2023, 7, 20), date(2023, 10, 31))),
    (date(2024, 2, 1), date(2024, 3, 31), (date(2024, 3, 31),)),
)
"""Windows of ENTSO-E's actual load stamped one hour late: (first day, day the window ends on, edge
days set to null). Inside `[first day, end day)` the value at `t` is the load of `t - 1` and is
moved one hour earlier. The 2024 window is the France study's data problem 1. The 2023 window was
found by this experiment's lag survey (`e00778_tables.lag_survey`): from 21 July to 31 October 2023
the hourly changes of ENTSO-E's load match éCO2mix's consolidated consumption 4 to 5 times better
one hour later (mean absolute difference about 250 MW against 1,000 to 1,500 MW). The load changes
its stamping during 20 July 2023, and the hour before the window's end has no value of its own, so
both edge days are null."""
GW: Final[float] = 1000.0


def _entsoe_gui_times(*, frame: pl.DataFrame, path: Path) -> tuple[pl.Series, timedelta]:
    """Return the UTC start of every row of an ENTSO-E GUI file, and the file's cadence.

    A file whose first column names UTC is parsed from its labels. A file labelled in local time
    repeats the fall-back hour, so its rows are placed from the UTC stamp in the file name.

    Args:
        frame: The file's rows, every column a string.
        path: The file, named `..._<start>-<end>.csv` with 12-digit UTC stamps.

    Returns:
        One naive UTC `Datetime` per row, and the interval length.

    Raises:
        ValueError: If the name holds no stamps or the rows do not fill the stamp range.
    """
    column = frame.columns[0]
    starts = pl.col(column).str.split(" - ").list.get(0)
    if "UTC" in column:
        times = frame.select(
            starts.str.to_datetime("%d/%m/%Y %H:%M:%S", strict=False)
            .fill_null(starts.str.to_datetime("%d/%m/%Y %H:%M", strict=False))
            .alias("time")
        )["time"]
        return times, times[1] - times[0]
    start_text, end_text = frame[column][0].split(" - ")
    fmt = "%d/%m/%Y %H:%M:%S" if start_text.count(":") == 2 else "%d/%m/%Y %H:%M"
    step = datetime.strptime(end_text, fmt) - datetime.strptime(start_text, fmt)  # noqa: DTZ007
    stamps = re.search(r"_(\d{12})-(\d{12})\.csv$", path.name)
    if stamps is None:
        msg = f"no start and end stamps in the name of {path.name}"
        raise ValueError(msg)
    first = datetime.strptime(stamps.group(1), "%Y%m%d%H%M")  # noqa: DTZ007
    last = datetime.strptime(stamps.group(2), "%Y%m%d%H%M")  # noqa: DTZ007
    if first + step * frame.height != last:
        msg = f"{path.name}: {frame.height} rows do not fill the file's stamp range"
        raise ValueError(msg)
    times = pl.Series("time", [first + step * i for i in range(frame.height)], dtype=pl.Datetime)
    return times, step


def _entsoe_gui_hourly(*, path: Path) -> pl.DataFrame:
    """Read one ENTSO-E GUI load file as hourly megawatts; an incomplete hour is null.

    Args:
        path: A `GUI_TOTAL_LOAD_DAYAHEAD_<start>-<end>.csv` file.

    Returns:
        Columns `time`, `actual_mw`, and `forecast_mw`.
    """
    frame = pl.read_csv(path, infer_schema_length=0)
    times, step = _entsoe_gui_times(frame=frame, path=path)
    per_hour = 3600 // int(step.total_seconds())
    return (
        frame.select(
            times.alias("time"),
            pl.col("Actual Total Load (MW)").cast(pl.Float64, strict=False).alias("actual"),
            pl.col("Day-ahead Total Load Forecast (MW)")
            .cast(pl.Float64, strict=False)
            .alias("forecast"),
        )
        .group_by(pl.col("time").dt.truncate("1h"))
        .agg(
            actual_mw=pl.col("actual").mean(),
            forecast_mw=pl.col("forecast").mean(),
            n_actual=pl.col("actual").count(),
            n_forecast=pl.col("forecast").count(),
        )
        .with_columns(
            actual_mw=pl.when(pl.col("n_actual") == per_hour).then(pl.col("actual_mw")),
            forecast_mw=pl.when(pl.col("n_forecast") == per_hour).then(pl.col("forecast_mw")),
        )
        .drop("n_actual", "n_forecast")
    )


def _france_national(paths: SourcePaths) -> pl.DataFrame:
    """Read ENTSO-E's actual load and RTE's day-ahead forecast for France, 2015 onwards.

    The backfill (2015 to 2022) carries the API's fill flags; the GUI files from 2023 carry none,
    so their `_filled` flags are false. Where both cover an hour, the backfill wins. The actual load
    inside each window of `ENTSOE_LOAD_ONE_HOUR_LATE` is moved one hour earlier on a continuous
    hourly grid, and its edge days are null.

    Args:
        paths: The input folders.

    Returns:
        The `CountryAdapters.load_national` layout.
    """
    backfill = pl.read_parquet(paths.experiment_dir / ENTSOE_BACKFILL).select(
        time=pl.col("time").dt.replace_time_zone(None).cast(pl.Datetime("us")),
        actual_mw="actual_mw",
        actual_filled="actual_filled",
        forecast_mw="day_ahead_mw",
        forecast_filled="day_ahead_filled",
        source=pl.lit("entsoe_api"),
        priority=pl.lit(0),
    )
    gui_paths = sorted(paths.source_study_dir.glob(ENTSOE_GUI_GLOB))
    if not gui_paths:
        msg = f"no ENTSO-E GUI load file under {paths.source_study_dir}"
        raise FileNotFoundError(msg)
    gui = pl.concat([_entsoe_gui_hourly(path=path) for path in gui_paths]).select(
        time=pl.col("time").cast(pl.Datetime("us")),
        actual_mw="actual_mw",
        actual_filled=pl.lit(value=False),
        forecast_mw="forecast_mw",
        forecast_filled=pl.lit(value=False),
        source=pl.lit("entsoe_gui"),
        priority=pl.lit(1),
    )
    combined = (
        pl.concat([backfill, gui])
        .sort("time", "priority")
        .unique(subset=["time"], keep="first", maintain_order=True)
        .drop("priority")
    )
    first_time, last_time = combined["time"].min(), combined["time"].max()
    if not isinstance(first_time, datetime) or not isinstance(last_time, datetime):
        msg = "the national load has no hours"
        raise TypeError(msg)
    grid = pl.DataFrame(
        {"time": pl.datetime_range(first_time, last_time, interval="1h", eager=True)}
    ).cast({"time": pl.Datetime("us")})
    frame = grid.join(combined, on="time", how="left", maintain_order="left")
    late = pl.lit(value=False)
    edge = pl.lit(value=False)
    for first, end, edges in ENTSOE_LOAD_ONE_HOUR_LATE:
        late = late | pl.col("time").dt.date().is_between(first, end, closed="left")
        edge = edge | pl.col("time").dt.date().is_in(edges)
    return frame.with_columns(
        actual_mw=pl.when(late)
        .then(pl.col("actual_mw").shift(-1))
        .when(edge)
        .then(None)
        .otherwise(pl.col("actual_mw")),
        actual_filled=pl.when(late)
        .then(pl.col("actual_filled").shift(-1))
        .otherwise(pl.col("actual_filled"))
        .fill_null(value=False),
        forecast_filled=pl.col("forecast_filled").fill_null(value=False),
        source=pl.col("source").fill_null("missing"),
    )


# ---------------------------------------------------------------------------------------------
# France: éCO2mix national and regional consumption
# ---------------------------------------------------------------------------------------------

ECO2MIX_NATIONAL_BACKFILL: Final[str] = "inputs/backfill/eco2mix/eco2mix_national_cons_def.parquet"
ECO2MIX_REGIONAL_BACKFILL: Final[str] = "inputs/backfill/eco2mix/eco2mix_regional_cons_def.parquet"
ECO2MIX_STUDY_GLOB: Final[str] = "inputs/eco2mix/eco2mix-{level}-*_{level}_*.parquet"
CONSOLIDATED_STAMP_SHIFT: Final[timedelta] = timedelta(minutes=30)
"""éCO2mix's consolidated (`cons-def`) files label the measured columns, such as `consommation`,
30 minutes late. RTE's forecast columns in the same files (`prevision_j1`, `prevision_j`) are on
time and are not read here. The real-time (`tr`) files are on time."""
MIN_STAMPS_PER_HOUR: Final[int] = 2
"""An hourly mean of éCO2mix consumption needs at least two stamps, as in the France study."""


def _eco2mix_study_files(*, paths: SourcePaths, level: str) -> pl.DataFrame:
    """Read the source study's éCO2mix files of one level, measured consumption only.

    Within one vintage, a stamp that appears twice (the spring clock change repeats one UTC hour,
    the first copy holding the previous hour's values) keeps its last copy in file order.

    Args:
        paths: The input folders.
        level: `national` or `regional`.

    Returns:
        Columns `time` (the corrected stamp), `series_id` (null for national), `consumption_mw`,
        and `vintage`.
    """
    frames = []
    pattern = ECO2MIX_STUDY_GLOB.format(level=level)
    for path in sorted(paths.source_study_dir.glob(pattern)):
        frame = pl.read_parquet(path)
        if not frame.height or "consommation" not in frame.columns:
            continue
        consolidated = "cons-def" in path.name
        stamp = (
            pl.col("date_heure")
            .cast(pl.String)
            .str.to_datetime(time_zone="UTC")
            .dt.replace_time_zone(None)
            .cast(pl.Datetime("us"))
        )
        frames.append(
            frame.with_row_index("file_row").select(
                # Only the measured consumption is shifted; see `CONSOLIDATED_STAMP_SHIFT`.
                time=stamp - CONSOLIDATED_STAMP_SHIFT if consolidated else stamp,
                series_id=(
                    pl.col("code_insee_region").cast(pl.String)
                    if level == "regional"
                    else pl.lit(None, dtype=pl.String)
                ),
                # The regional files hold the string "-" for a missing value.
                consumption_mw=pl.col("consommation").cast(pl.Float64, strict=False),
                vintage=pl.lit("consolidated" if consolidated else "real_time"),
                file_order=pl.lit(path.name) + pl.col("file_row").cast(pl.String).str.zfill(8),
            )
        )
    stacked = pl.concat(frames).filter(pl.col("consumption_mw").is_not_null())
    return (
        stacked.sort("file_order")
        .unique(subset=["time", "series_id", "vintage"], keep="last", maintain_order=True)
        .drop("file_order")
    )


def _hourly_consumption(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Average stamps to hours labelled by their start, keeping hours with two or more stamps.

    Args:
        frame: Columns `time`, `series_id`, `consumption_mw`, and `vintage`.

    Returns:
        The same columns, one row per hour, series, and vintage.
    """
    return (
        frame.group_by(pl.col("time").dt.truncate("1h"), "series_id", "vintage")
        .agg(pl.col("consumption_mw").mean(), n=pl.col("consumption_mw").count())
        .filter(pl.col("n") >= MIN_STAMPS_PER_HOUR)
        .drop("n")
    )


def _france_operator_national(paths: SourcePaths) -> pl.DataFrame:
    """Read éCO2mix's national consumption: the 2015 to 2023 backfill and the study's files.

    Args:
        paths: The input folders.

    Returns:
        The `CountryAdapters.load_operator_national` layout.
    """
    backfill = (
        pl.read_parquet(paths.experiment_dir / ECO2MIX_NATIONAL_BACKFILL)
        .filter(pl.col("consommation").is_not_null())
        .select(
            # Only the measured consumption is shifted; see `CONSOLIDATED_STAMP_SHIFT`.
            time=pl.col("time").dt.replace_time_zone(None).cast(pl.Datetime("us"))
            - CONSOLIDATED_STAMP_SHIFT,
            series_id=pl.lit(None, dtype=pl.String),
            consumption_mw="consommation",
            vintage=pl.lit("consolidated"),
        )
    )
    study = _eco2mix_study_files(paths=paths, level="national")
    hourly = _hourly_consumption(frame=pl.concat([backfill, study]))
    return (
        hourly.sort("time", "vintage")
        .unique(subset=["time", "vintage"], keep="first", maintain_order=True)
        .select("time", "consumption_mw", "vintage")
        .sort("time", "vintage")
    )


def _france_regional(paths: SourcePaths) -> pl.DataFrame:
    """Read éCO2mix's regional consumption, 2013 onwards, preferring the consolidated vintage.

    The backfill's clock-change duplicates were removed by its download script; the study's files
    keep the last copy of a repeated stamp.

    Args:
        paths: The input folders.

    Returns:
        The `CountryAdapters.load_regional` layout.
    """
    backfill = pl.read_parquet(paths.experiment_dir / ECO2MIX_REGIONAL_BACKFILL).select(
        time=pl.col("time").dt.replace_time_zone(None).cast(pl.Datetime("us"))
        - CONSOLIDATED_STAMP_SHIFT,
        series_id="code_insee_region",
        consumption_mw="consommation",
        vintage=pl.lit("consolidated"),
    )
    study = _eco2mix_study_files(paths=paths, level="regional")
    hourly = _hourly_consumption(frame=pl.concat([backfill, study]))
    return (
        hourly.filter(pl.col("series_id").is_in(list(FRANCE_REGIONS)))
        .with_columns(rank=(pl.col("vintage") != "consolidated").cast(pl.Int8))
        .sort("series_id", "time", "rank")
        .unique(subset=["series_id", "time"], keep="first", maintain_order=True)
        .drop("rank")
    )


# ---------------------------------------------------------------------------------------------
# France: stations, communes, and calendars
# ---------------------------------------------------------------------------------------------

STATION_BACKFILL: Final[str] = "inputs/backfill/stations/station_temperature_2015_2023.parquet"
STATION_STUDY: Final[str] = "inputs/station_temperature_history.parquet"
STATION_BACKFILL_LAST_YEAR: Final[int] = 2023
COMMUNES: Final[str] = "inputs/communes.parquet"
SCHOOL_BACKFILL: Final[str] = (
    "inputs/calendars/school_holidays/school_holidays_daily_2014_2024.parquet"
)
SCHOOL_STUDY: Final[str] = "inputs/school_holidays/fr_en_calendrier_scolaire.csv"
SCHOOL_STUDY_FIRST: Final[date] = date(2024, 9, 1)
"""The backfill's daily table ends on 31 August 2024; the study's ministry file covers the rest."""
TEMPO_BACKFILL: Final[str] = "inputs/calendars/tempo/tempo_calendar_2015_2024.json"
TEMPO_STUDY: Final[str] = "inputs/tempo_calendar.json"
TEMPO_STUDY_FIRST: Final[date] = date(2024, 9, 1)
"""The backfill holds seasons to 2023-24; the study's file from 2023-24 on, so its 2023-24 copy is
dropped."""
TEMPO_COLOURS: Final[dict[int, int]] = {1: 0, 2: 1, 3: 2}
"""RTE's `codeJour` (1 blue, 2 white, 3 red) mapped to 0 blue, 1 white, 2 red; 0 (not yet
announced) maps to null."""


def _france_station_year(paths: SourcePaths, year: int) -> pl.DataFrame:
    """Read one year of the 240 Météo-France stations, from the backfill or the study's file.

    Args:
        paths: The input folders.
        year: The UTC year of the labels.

    Returns:
        The `CountryAdapters.iter_station_years` layout.
    """
    if year <= STATION_BACKFILL_LAST_YEAR:
        path = paths.experiment_dir / STATION_BACKFILL
        time = pl.col("time").dt.replace_time_zone(None).cast(pl.Datetime("us"))
    else:
        path = paths.source_study_dir / STATION_STUDY
        time = pl.col("time").cast(pl.Datetime("us"))
    return (
        pl.scan_parquet(path)
        .select(
            "station_id",
            time=time,
            series_id="region",
            weight="weight",
            temperature_c="T",
            humidity_pct="U",
            radiation_w_m2="GLO_w_m2",
        )
        .filter(pl.col("time").dt.year() == year)
        .collect()
    )


def _france_communes(paths: SourcePaths) -> pl.DataFrame:
    """Read the study's commune table, mainland regions only.

    Args:
        paths: The input folders.

    Returns:
        The `CountryAdapters.communes` layout; `area_code` is the département (the first two
        characters of the commune's INSEE code).
    """
    return (
        pl.read_parquet(paths.source_study_dir / COMMUNES)
        .filter(pl.col("region").is_in(list(FRANCE_REGIONS)))
        .select(
            area_code=pl.col("commune").str.slice(0, 2),
            series_id="region",
            population=pl.col("population").cast(pl.Float64),
            latitude="lat",
            longitude="lon",
        )
    )


def _public_holidays(*, year: int) -> set[date]:
    """Return France's 11 public holidays of `year`."""
    a = year % 19
    b, c = divmod(year, 100)
    d, e = divmod(b, 4)
    f = (b + 8) // 25
    g = (b - f + 1) // 3
    h = (19 * a + b - d - g + 15) % 30
    i, k = divmod(c, 4)
    ell = (32 + 2 * e + 2 * i - h - k) % 7
    m = (a + 11 * h + 22 * ell) // 451
    month, day = divmod(h + ell - 7 * m + 114, 31)
    easter = date(year, month, day + 1)
    return {
        date(year, 1, 1),
        easter + timedelta(days=1),
        date(year, 5, 1),
        date(year, 5, 8),
        easter + timedelta(days=39),
        easter + timedelta(days=50),
        date(year, 7, 14),
        date(year, 8, 15),
        date(year, 11, 1),
        date(year, 11, 11),
        date(year, 12, 25),
    }


def _france_day_calendar(dates: list[date]) -> pl.DataFrame:
    """Flag public holidays and bridge days.

    Args:
        dates: Local dates.

    Returns:
        Columns `local_date`, `public_holiday`, and `bridge_day`.
    """
    holidays: set[date] = set()
    for year in range(min(dates).year - 1, max(dates).year + 2):
        holidays |= _public_holidays(year=year)
    friday, monday = 4, 0
    one_day = timedelta(days=1)
    return pl.DataFrame(
        {
            "local_date": dates,
            "public_holiday": [day in holidays for day in dates],
            "bridge_day": [
                day not in holidays
                and (
                    (day.weekday() == friday and day - one_day in holidays)
                    or (day.weekday() == monday and day + one_day in holidays)
                )
                for day in dates
            ],
        },
        schema={"local_date": pl.Date, "public_holiday": pl.Boolean, "bridge_day": pl.Boolean},
    )


def _school_zone_flags(*, path: Path, first: date, last: date) -> pl.DataFrame:
    """Flag each zone's school holidays from the ministry's calendar file.

    Args:
        path: The ministry's `;`-separated calendar.
        first: The first date returned.
        last: The last date returned.

    Returns:
        Columns `local_date`, `zone` (`A`, `B`, `C`), and `on_holiday`.
    """
    spans = (
        pl.read_csv(path, separator=";", encoding="utf8-lossy")
        .filter(
            pl.col("zones").is_in(["Zone A", "Zone B", "Zone C"])
            & pl.col("description").str.contains("Vacances|Pont")
        )
        .select(
            zone=pl.col("zones").str.slice(5, 1),
            start=pl.col("start_date")
            .str.to_datetime("%Y-%m-%dT%H:%M:%S%z")
            .dt.convert_time_zone("Europe/Paris")
            .dt.date(),
            end=pl.col("end_date")
            .str.to_datetime("%Y-%m-%dT%H:%M:%S%z")
            .dt.convert_time_zone("Europe/Paris")
            .dt.date(),
        )
        .unique()
    )
    days = pl.DataFrame({"local_date": pl.date_range(first, last, interval="1d", eager=True)}).join(
        pl.DataFrame({"zone": ["A", "B", "C"]}), how="cross"
    )
    covered = (
        days.join(spans, on="zone", how="inner")
        .filter((pl.col("local_date") >= pl.col("start")) & (pl.col("local_date") < pl.col("end")))
        .select("local_date", "zone")
        .unique()
        .with_columns(on_holiday=pl.lit(value=True))
    )
    return days.join(covered, on=["local_date", "zone"], how="left").with_columns(
        pl.col("on_holiday").fill_null(value=False)
    )


def _france_school_holidays(paths: SourcePaths) -> pl.DataFrame:
    """Return each zone's school-holiday flag per date, from September 2014 to August 2027.

    Args:
        paths: The input folders.

    Returns:
        The `CountryAdapters.school_holidays` layout.
    """
    backfill = (
        pl.read_parquet(paths.experiment_dir / SCHOOL_BACKFILL)
        .filter(pl.col("paris_date") < SCHOOL_STUDY_FIRST)
        .unpivot(
            on=["zone_a", "zone_b", "zone_c"],
            index="paris_date",
            variable_name="zone",
            value_name="on_holiday",
        )
        .select(
            local_date="paris_date",
            zone=pl.col("zone").str.slice(5, 1).str.to_uppercase(),
            on_holiday="on_holiday",
        )
    )
    recent = _school_zone_flags(
        path=paths.source_study_dir / SCHOOL_STUDY, first=SCHOOL_STUDY_FIRST, last=date(2027, 8, 31)
    )
    return pl.concat([backfill, recent]).sort("local_date", "zone")


FRANCE_SCHOOL_ZONES: Final[dict[str, tuple[str, ...]]] = {
    # Académies of Besançon, Bordeaux, Clermont-Ferrand, Dijon, Grenoble, Limoges, Lyon, Poitiers.
    "A": (
        *("25", "39", "70", "90", "24", "33", "40", "47", "64", "03", "15", "43", "63"),
        *("21", "58", "71", "89", "07", "26", "38", "73", "74", "19", "23", "87"),
        *("01", "42", "69", "16", "17", "79", "86"),
    ),
    # Aix-Marseille, Amiens, Lille, Nancy-Metz, Nantes, Nice, Normandie, Orléans-Tours, Reims,
    # Rennes, Strasbourg.
    "B": (
        *("04", "05", "13", "84", "02", "60", "80", "59", "62", "54", "55", "57", "88"),
        *("44", "49", "53", "72", "85", "06", "83", "14", "27", "50", "61", "76"),
        *("18", "28", "36", "37", "41", "45", "08", "10", "51", "52", "22", "29", "35", "56"),
        *("67", "68"),
    ),
    # Créteil, Montpellier, Paris, Toulouse, Versailles.
    "C": (
        *("77", "93", "94", "11", "30", "34", "48", "66", "75"),
        *("09", "12", "31", "32", "46", "65", "81", "82", "78", "91", "92", "95"),
    ),
}
"""School-holiday zone of each mainland département, by the académies of each zone since January
2016. Before 2016 the zones covered different académies, and this mapping is applied regardless."""
_DEPARTEMENT_ZONE: Final[dict[str, str]] = {
    departement: zone
    for zone, departements in FRANCE_SCHOOL_ZONES.items()
    for departement in departements
}


def _france_area_zone(area_code: str) -> str | None:
    """Return the school-holiday zone of a département, or None for one outside the zones."""
    return _DEPARTEMENT_ZONE.get(area_code)


def _france_tempo(paths: SourcePaths) -> pl.DataFrame:
    """Read the Tempo colours of the backfill (to August 2024) and the study (from September 2024).

    Args:
        paths: The input folders.

    Returns:
        Columns `local_date`, `colour`, and `season`.
    """
    records = json.loads((paths.experiment_dir / TEMPO_BACKFILL).read_text())
    recent = json.loads((paths.source_study_dir / TEMPO_STUDY).read_text())
    rows = [row for row in records if date.fromisoformat(row["dateJour"]) < TEMPO_STUDY_FIRST]
    rows += [row for row in recent if date.fromisoformat(row["dateJour"]) >= TEMPO_STUDY_FIRST]
    return pl.DataFrame(
        {
            "local_date": [date.fromisoformat(row["dateJour"]) for row in rows],
            "colour": [TEMPO_COLOURS.get(int(row["codeJour"])) for row in rows],
            "season": [str(row["periode"]) for row in rows],
        },
        schema={"local_date": pl.Date, "colour": pl.Int8, "season": pl.String},
    ).sort("local_date")


MIDDAY_HOURS_UTC: Final[tuple[int, int]] = (10, 14)


def _france_missing_forecast_days(frame: pl.DataFrame) -> list[date]:
    """Return the dates whose RTE forecast is null or zero at every midday hour, and print them.

    Args:
        frame: Columns `local_date`, `time`, and `forecast_mw`.

    Returns:
        The dates to drop from scoring.
    """
    daily = (
        frame.filter(pl.col("time").dt.hour().is_between(*MIDDAY_HOURS_UTC))
        .group_by("local_date")
        .agg(largest=pl.col("forecast_mw").fill_nan(None).fill_null(0.0).abs().max())
    )
    dropped = sorted(daily.filter(pl.col("largest") <= 0.0)["local_date"].to_list())
    print(f"Days dropped from scoring (RTE's forecast missing at midday): {dropped}", flush=True)
    return dropped


FRANCE_STATION_YEARS: Final[tuple[int, ...]] = tuple(range(2015, 2027))
FRANCE_REGIONS: Final[dict[str, str]] = {
    "11": "Île-de-France",
    "24": "Centre-Val de Loire",
    "27": "Bourgogne-Franche-Comté",
    "28": "Normandie",
    "32": "Hauts-de-France",
    "44": "Grand Est",
    "52": "Pays de la Loire",
    "53": "Bretagne",
    "75": "Nouvelle-Aquitaine",
    "76": "Occitanie",
    "84": "Auvergne-Rhône-Alpes",
    "93": "Provence-Alpes-Côte d'Azur",
}
"""The 12 mainland regions, by INSEE code; Corsica is not among them."""

FRANCE: Final[CountrySettings] = CountrySettings(
    country="france",
    experiment_slug="00778-national-demand-france-part-1-data-benchmarks-and-gam",
    experiment_id=778,
    source_study_name="france_dec_2026_misses",
    time_zone="Europe/Paris",
    national_series_id="FR",
    regional_series=FRANCE_REGIONS,
    derived_region="24",
    origins=(
        Origin(
            name="08utc",
            hour_utc=8,
            ens_run_days_before=2,
            row_set_id="france_national_d1_08utc_hourly_2024_07_to_2026_06",
        ),
        Origin(
            name="09utc",
            hour_utc=9,
            ens_run_days_before=1,
            row_set_id="france_national_d1_09utc_hourly_2024_07_to_2026_06",
        ),
    ),
    measured_lag_hours=2,
    lookback_days=28,
    lookback_gap_days=2,
    min_lookback_values=14,
    lag_fallback_hours=6,
    ens_variables=(
        "temperature_2m",
        "dew_point_temperature_2m",
        "downward_short_wave_radiation_flux_surface",
        "downward_long_wave_radiation_flux_surface",
        "wind_u_10m",
        "wind_v_10m",
        "precipitation_surface",
        "temperature_925hpa",
    ),
    ens_interpolation={
        "temperature_2m": "pchip_at_stamp",
        "dew_point_temperature_2m": "pchip_at_stamp",
        "downward_short_wave_radiation_flux_surface": "short_wave_window",
        "downward_long_wave_radiation_flux_surface": "pchip_at_window_midpoint",
        "wind_u_10m": "pchip_at_stamp",
        "wind_v_10m": "pchip_at_stamp",
        "precipitation_surface": "pchip_at_window_midpoint",
        "temperature_925hpa": "pchip_at_stamp",
    },
    ens_clipped_at_zero=frozenset({"precipitation_surface"}),
    wind_components=("wind_u_10m", "wind_v_10m"),
    ens_step_hours=3,
    ens_max_lead_hours=72,
    ens_corrected={
        "temperature_2m": "temperature_c",
        "dew_point_temperature_2m": "dew_point_c",
        "downward_short_wave_radiation_flux_surface": "radiation_w_m2",
    },
    precipitation_variable="precipitation_surface",
    lockdowns=(
        (date(2020, 3, 17), date(2020, 5, 10)),
        (date(2020, 10, 30), date(2020, 12, 14)),
        (date(2021, 4, 3), date(2021, 5, 2)),
    ),
    training_start=date(2015, 1, 1),
    embargo_days=3,
    dev_months=tuple(
        f"{year}-{month:02d}"
        for year, month in [(2024, m) for m in range(7, 13)]
        + [(2025, m) for m in range(1, 13)]
        + [(2026, m) for m in range(1, 7)]
    ),
    screen_months=("2025-07", "2025-10", "2026-01", "2026-04"),
    sealed_from_month="2026-07",
    ens_publication_delay_hours=9,
    positive_control=PositiveControl(
        train_start=date(2015, 1, 8),
        train_end=date(2019, 8, 31),
        test_start=date(2019, 9, 1),
        test_end=date(2020, 3, 15),
        paper_mape_gam_pct=1.39,
        paper_mape_kalman_pct=1.26,
        tolerance_pct=0.15,
        invalid_miss_pct=0.3,
        row_set_id="france_national_positive_control_2019_09_to_2020_03_hourly",
    ),
    cold_day_threshold_c=3.0,
    evening_peak_local_hour=19,
    winter_months=(12, 1, 2),
    figure_weeks=(("winter", date(2026, 1, 12)), ("summer", date(2025, 7, 7))),
    tariff_red_days_per_season=22,
    tariff_announcement_local=timedelta(hours=10, minutes=30),
    history_variable="temperature_2m",
    history_short_wave_variable="downward_short_wave_radiation_flux_surface",
    history_half_lives_hours=(12, 36, 96),
    heating_threshold_c=15.0,
    cooling_threshold_c=22.0,
    degree_hour_windows_hours=(24, 72),
    short_wave_history_hours=24,
    history_warm_up_days=14,
    adapters=CountryAdapters(
        load_national=_france_national,
        load_operator_national=_france_operator_national,
        load_regional=_france_regional,
        iter_station_years=_france_station_year,
        station_years=FRANCE_STATION_YEARS,
        communes=_france_communes,
        day_calendar=_france_day_calendar,
        school_holidays=_france_school_holidays,
        area_zone=_france_area_zone,
        tariff_days=_france_tempo,
        missing_forecast_days=_france_missing_forecast_days,
    ),
)
"""France's settings: ENTSO-E's load, éCO2mix's 12 regions, 240 Météo-France stations, the ECMWF
ENS box over the mainland, French public holidays, bridge days, school zones, and EDF's Tempo."""

SETTINGS_BY_NAME: Final[dict[str, CountrySettings]] = {"france": FRANCE}
"""The settings a script's `--country` argument may name."""
