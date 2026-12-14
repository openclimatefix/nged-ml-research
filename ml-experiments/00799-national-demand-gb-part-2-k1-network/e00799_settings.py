"""Experiment 799: the arms, the recipe, the folds, the stages, and the stop lines, as data.

Great Britain's `CountrySettings` is built here, in experiment 778's layout, so that experiment
778's helpers that take a country (the local calendar columns, the temperature-history columns)
run unchanged on British data. The values are those of experiment 793's `GB` object, copied
because experiment 793's folder is not on this branch; the adapters of experiment 778 are empty
functions, because experiment 799 reads experiment 793's built tables and not the raw files that
the adapters read. Importing this module reads no file.

The recipe is experiment 710's arm `FTh90d`: step 1 trains every weight from scratch on every ENS
row with flat weights, and step 2 fine-tunes every weight on the last 730 days with a 90-day
half-life, experiment 677's 7-day embargo, and half weight on the next 7 days. Step 1 runs up to
100 epochs, because 210 of the 214 first-step chains of experiment 779 ran all 60.

The pre-trained arms (`K1-P`, `K1-P01`, `K1-S`) are not defined here yet: their data are not
validated, and stages D1 and D2 of the plan are listed in `STAGES` with `ready=False`.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from datetime import date, timedelta
from typing import Final, Literal

import polars as pl
from e00778_settings import FRANCE, CountryAdapters, CountrySettings, Origin, SourcePaths

ArmKindType = Literal["main", "twin", "control"]
StageType = Literal[
    "A",
    "B",
    "E",
    "D1smoke",
    "D1ctl",
    "D1rerun",
    "D1a",
    "D1b",
    "D1c",
    "D1d",
    "D1e",
    "D1pw",
    "D1pwb",
    "D1pwe",
    "D1ns",
    "D1nsb",
]
StepNameType = Literal["ens", "finetune"]
RowsType = Literal["ens_all", "ens_recent"]
LagSourceType = Literal["vintage", "live"]
OriginNameType = Literal["09utc", "12utc"]

EXPERIMENT_ID: Final[int] = 799
EXPERIMENT_SLUG: Final[str] = "00799-national-demand-gb-part-2-k1-network"
INPUT_SLUG: Final[str] = "00793-national-demand-gb-part-1-data-benchmarks-and-gam"
"""The data folder of experiment 793, whose `tables/`, `benchmarks/`, `fits/`, and `inputs/` this
experiment reads and never writes."""
BENCHMARK_EXPERIMENT_ID: Final[int] = 793

GB_REGIONS: Final[dict[str, str]] = {
    "_A": "Eastern England",
    "_B": "East Midlands",
    "_C": "London",
    "_D": "Merseyside and North Wales",
    "_E": "West Midlands",
    "_F": "North East England",
    "_G": "North West England",
    "_H": "Southern England",
    "_J": "South East England",
    "_K": "South Wales",
    "_L": "South West England",
    "_M": "Yorkshire",
    "_N": "South and Central Scotland",
    "_P": "North Scotland",
}
"""The 14 GSP groups, by Elexon's letter (`_I` and `_O` do not exist)."""
SCOTTISH_GROUPS: Final[frozenset[str]] = frozenset({"_N", "_P"})
"""The groups whose bank holidays and school holidays are Scotland's."""
NATIONAL_SERIES_ID: Final[str] = "GB"
SCOTLAND_POPULATION_SHARE: Final[float] = 0.082
"""Scotland's share of the population of Great Britain, which weights the national series'
bank-holiday and school-holiday columns (the national series reads England and Wales's bank
holidays, as experiment 793 does, and a population-weighted school-holiday share)."""

ENS_VARIABLES: Final[tuple[str, ...]] = (
    "temperature_2m",
    "dew_point_temperature_2m",
    "downward_short_wave_radiation_flux_surface",
    "downward_long_wave_radiation_flux_surface",
    "wind_u_10m",
    "wind_v_10m",
    "wind_u_100m",
    "wind_v_100m",
    "precipitation_surface",
    "total_cloud_cover_atmosphere",
)
"""The ENS variables of experiment 793's hourly table, without the 925 hPa temperature."""
LAYOUT_ENS_VARIABLES: Final[tuple[str, ...]] = tuple(
    variable for variable in ENS_VARIABLES if variable != "total_cloud_cover_atmosphere"
)
"""The ENS variables the layout reads: `ENS_VARIABLES` without total cloud cover. Experiment
793's table has no total cloud cover for the runs of 1 April 2024 to 20 November 2025 (599 runs,
which cover every screen month), so the column is NaN in 27% of its hourly rows and the layout
leaves it out."""
UPPER_AIR_VARIABLE: Final[str] = "temperature_925hpa"

DEV_MONTHS: Final[tuple[str, ...]] = tuple(
    f"{year}-{month:02d}"
    for year, month in [(2023, m) for m in range(1, 13)]
    + [(2024, m) for m in range(1, 13)]
    + [(2025, m) for m in range(1, 13)]
    + [(2026, m) for m in range(1, 6)]
)
"""The 41 development months, January 2023 to May 2026."""
SCREEN_MONTHS: Final[tuple[str, ...]] = ("2025-01", "2025-04", "2025-07", "2025-10")
"""The screen months of stage A, one per season."""
DECEMBER_2022: Final[str] = "2022-12"
"""The fold that supplies January 2023's window to `K1-L`; stage B runs it for `K1` only."""
EARLIER_MONTHS: Final[tuple[str, ...]] = tuple(f"2022-{month:02d}" for month in range(1, 12))
"""The other 11 months of 2022, which stage E runs for `K1` only."""
SEALED_FROM_MONTH: Final[str] = "2026-06"
"""The first sealed month; every script refuses it and every later month without `--sealed`."""
TARGET_CUTOFF_DAYS: Final[int] = 3
"""A fold's training targets end at 00:00 UTC this many days before the fold's first day."""


def _no_frame(paths: SourcePaths) -> pl.DataFrame:
    """Return an empty frame: experiment 799 reads experiment 793's built tables.

    Args:
        paths: The input folders (unused).

    Returns:
        A frame with no rows.
    """
    del paths
    return pl.DataFrame()


def _no_station_year(paths: SourcePaths, year: int) -> pl.DataFrame:
    """Return an empty frame: the K1 arms read no station weather.

    Args:
        paths: The input folders (unused).
        year: The year (unused).

    Returns:
        A frame with no rows.
    """
    del paths, year
    return pl.DataFrame()


def _no_calendar(dates: list[date]) -> pl.DataFrame:
    """Return an empty calendar: `e00799_world` builds the British calendar from GOV.UK's file.

    Args:
        dates: Local dates (unused).

    Returns:
        A frame with no rows.
    """
    del dates
    return pl.DataFrame()


def _no_zone(area_code: str) -> str | None:
    """Return no school-holiday zone.

    Args:
        area_code: An area code (unused).

    Returns:
        None.
    """
    del area_code
    return None


def _no_missing_days(frame: pl.DataFrame) -> list[date]:
    """Return no dropped days: experiment 793 checks NESO's forecast per origin.

    Args:
        frame: Columns `local_date`, `time`, and `forecast_mw` (unused).

    Returns:
        An empty list.
    """
    del frame
    return []


GB: Final[CountrySettings] = CountrySettings(
    country="great_britain",
    experiment_slug=EXPERIMENT_SLUG,
    experiment_id=EXPERIMENT_ID,
    source_study_name="neso_dec_2026_alerts",
    time_zone="Europe/London",
    national_series_id=NATIONAL_SERIES_ID,
    regional_series=GB_REGIONS,
    derived_region=None,
    origins=(
        Origin(
            name="09utc",
            hour_utc=9,
            ens_run_days_before=1,
            row_set_id="gb_national_d1_09utc_hourly_2023_01_to_2026_05",
        ),
        Origin(
            name="08utc",
            hour_utc=8,
            ens_run_days_before=2,
            row_set_id="gb_national_d1_08utc_hourly_2023_01_to_2026_05",
        ),
    ),
    measured_lag_hours=1,
    lookback_days=28,
    lookback_gap_days=2,
    min_lookback_values=14,
    lag_fallback_hours=6,
    ens_variables=ENS_VARIABLES,
    ens_interpolation={},
    ens_clipped_at_zero=frozenset({"precipitation_surface", "total_cloud_cover_atmosphere"}),
    wind_components=("wind_u_10m", "wind_v_10m"),
    ens_step_hours=3,
    ens_max_lead_hours=72,
    ens_corrected={},
    precipitation_variable="precipitation_surface",
    lockdowns=(
        (date(2020, 3, 23), date(2020, 7, 4)),
        (date(2020, 11, 5), date(2020, 12, 2)),
        (date(2021, 1, 6), date(2021, 4, 12)),
    ),
    training_start=date(2016, 4, 1),
    embargo_days=3,
    dev_months=DEV_MONTHS,
    screen_months=SCREEN_MONTHS,
    sealed_from_month=SEALED_FROM_MONTH,
    ens_publication_delay_hours=9,
    positive_control=FRANCE.positive_control,
    cold_day_threshold_c=0.0,
    evening_peak_local_hour=17,
    winter_months=(12, 1, 2),
    figure_weeks=(("winter", date(2026, 1, 12)), ("summer", date(2025, 7, 7))),
    tariff_red_days_per_season=None,
    tariff_announcement_local=None,
    history_variable="temperature_2m",
    history_short_wave_variable="downward_short_wave_radiation_flux_surface",
    history_half_lives_hours=(12, 36, 96),
    heating_threshold_c=15.5,
    cooling_threshold_c=22.0,
    degree_hour_windows_hours=(24, 72),
    short_wave_history_hours=24,
    history_warm_up_days=14,
    adapters=CountryAdapters(
        load_national=_no_frame,
        load_operator_national=_no_frame,
        load_regional=_no_frame,
        iter_station_years=_no_station_year,
        station_years=(),
        communes=_no_frame,
        day_calendar=_no_calendar,
        school_holidays=_no_frame,
        area_zone=_no_zone,
        tariff_days=None,
        missing_forecast_days=_no_missing_days,
    ),
)
"""Great Britain in experiment 778's layout; the values of experiment 793's `GB`."""


@dataclass(frozen=True)
class GbOrigin:
    """One forecast origin.

    Attributes:
        name: The origin's name, used in file names and columns.
        hour_utc: The origin's hour on the UTC day before the target day.
        ens_run_days_before: The newest permitted 00:00 UTC ENS run is this many days before the
            target day.
        row_set_id: The id of the scored row set at this origin.
    """

    name: OriginNameType
    hour_utc: int
    ens_run_days_before: int
    row_set_id: str


ORIGINS: Final[tuple[GbOrigin, ...]] = (
    GbOrigin(
        name="09utc",
        hour_utc=9,
        ens_run_days_before=1,
        row_set_id="gb_national_d1_09utc_hourly_2023_01_to_2026_05",
    ),
    GbOrigin(
        name="12utc",
        hour_utc=12,
        ens_run_days_before=1,
        row_set_id="gb_national_d1_12utc_hourly_2023_01_to_2026_05",
    ),
)
"""The headline origin and its twin, as experiment 793 fixed them."""


@dataclass(frozen=True)
class Step:
    """One training step of a chain.

    Attributes:
        name: `ens` (every ENS row) or `finetune`.
        rows: Which rows the step trains on.
        lr: The learning rate of every trainable weight not in a fresh mixer.
        fresh_mixer_lr: The rate of a fresh mixer, or None when the mixer is not fresh.
        frozen_encoders: Whether the weather and date-time encoders are frozen.
        max_epochs: The most epochs.
        patience: Epochs without improvement that stop the step.
        half_life_days: The recency half-life of the row weights, or None for flat weights.
        embargo_days: Rows whose target day is fewer than this many days before the fold's first
            day are dropped.
        down_weight_days: Rows in this many days after the embargo get `down_weight`.
        down_weight: The weight factor of those rows.
        window_days: The step trains on the target days at most this many days before the fold's
            first day, or None for every row from the first ENS day.
    """

    name: StepNameType
    rows: RowsType
    lr: float
    fresh_mixer_lr: float | None = None
    frozen_encoders: bool = False
    max_epochs: int = 100
    patience: int = 6
    half_life_days: float | None = None
    embargo_days: int = 3
    down_weight_days: int = 0
    down_weight: float = 1.0
    window_days: int | None = None


QUANTILE_LEVELS: Final[tuple[float, ...]] = (
    0.01,
    0.05,
    0.1,
    0.25,
    0.4,
    0.5,
    0.6,
    0.75,
    0.9,
    0.95,
    0.99,
)
"""K1's 11 quantile levels (experiment 397's `LEVELS`; `e00799_model` checks they agree)."""
TAIL_LEVELS: Final[tuple[float, ...]] = (0.01, 0.05, 0.95, 0.99)
"""The levels whose coverage and pinball loss the scorer reports."""
BASE_LR: Final[float] = 5e-4
FINE_TUNE_LR: Final[float] = 2e-4
BATCH: Final[int] = 16_384
WEIGHT_DECAY: Final[float] = 1e-3
GRAD_CLIP: Final[float] = 1.0
MIN_IMPROVEMENT: Final[float] = 1e-5
RECENT_DAYS: Final[int] = 730
HELD_WEEK_PERIOD: Final[int] = 12
"""One week in 12 is held out for early stopping, as in experiment 707."""
HELD_WEEK_ANCHOR: Final[date] = date(2020, 10, 12)
FIRST_STEP_MAX_EPOCHS: Final[int] = 100

STEP_ENS: Final[Step] = Step(
    name="ens", rows="ens_all", lr=BASE_LR, max_epochs=FIRST_STEP_MAX_EPOCHS, patience=6
)
"""Step 1 of `FTh90d`: every weight from scratch, flat weights, up to 100 epochs."""
STEP_FINETUNE: Final[Step] = Step(
    name="finetune",
    rows="ens_recent",
    lr=FINE_TUNE_LR,
    max_epochs=40,
    patience=6,
    half_life_days=90.0,
    embargo_days=7,
    down_weight_days=7,
    down_weight=0.5,
    window_days=RECENT_DAYS,
)
"""Step 2 of `FTh90d`, with experiment 677's embargo and half weight."""

# Column names that arms add, drop, or read.
UPPER_AIR_COLUMNS: Final[tuple[str, ...]] = (
    "temperature_925hpa_mean",
    "t925_minus_t2m_mean",
    "temperature_925hpa_spread",
)
DAY_OF_YEAR_COLUMNS: Final[tuple[str, ...]] = ("doy_sin", "doy_cos")
CAPACITY_COLUMNS: Final[tuple[str, ...]] = (
    "solar_capacity_gw",
    "wind_capacity_gw",
    "solar_times_capacity",
    "wind_times_capacity",
)
"""The embedded-capacity columns: NESO's solar and wind capacity as known at the origin, and the
short-wave radiation and 100 m wind speed multiplied by them."""
EMBEDDED_FORECAST_COLUMNS: Final[tuple[str, ...]] = (
    "embedded_solar_forecast_gw",
    "embedded_wind_forecast_gw",
)
"""NESO's embedded solar and wind forecasts for the target hour, from the newest issue at or
before the origin."""
NO_HISTORY_ARM: Final[str] = "no-history"


@dataclass(frozen=True)
class Arm:
    """One arm: its origin, the columns it changes, and its lag source.

    Attributes:
        name: The arm's name in folder and prediction-set names.
        label: The arm's name on the plan page.
        origin: The forecast origin.
        kind: `main` (K1), `twin` (the 12:00 UTC arm), or `control`.
        drop: Input columns the arm removes from K1's layout.
        add_weather: Columns the arm adds to the weather encoder's inputs.
        lag_source: `vintage` (the newest settlement run published by the origin) or `live` (the
            counterfactual: final settlement values ending at the measured cutoff).
    """

    name: str
    label: str
    origin: OriginNameType
    kind: ArmKindType
    drop: tuple[str, ...] = ()
    add_weather: tuple[str, ...] = ()
    lag_source: LagSourceType = "vintage"

    @property
    def steps(self) -> tuple[Step, ...]:
        """Return the arm's steps in order."""
        return (STEP_ENS, STEP_FINETUNE)


ARMS: Final[tuple[Arm, ...]] = (
    Arm(name="k1", label="K1", origin="09utc", kind="main"),
    Arm(name="k1-12", label="K1-12", origin="12utc", kind="twin"),
    Arm(
        name="no-doy",
        label="no day-of-year columns",
        origin="09utc",
        kind="control",
        drop=DAY_OF_YEAR_COLUMNS,
    ),
    Arm(
        name="no-925hpa",
        label="no 925 hPa columns",
        origin="09utc",
        kind="control",
        drop=UPPER_AIR_COLUMNS,
    ),
    Arm(
        name=NO_HISTORY_ARM,
        label="no temperature-history columns",
        origin="09utc",
        kind="control",
    ),
    Arm(
        name="no-capacity",
        label="no embedded-capacity columns",
        origin="09utc",
        kind="control",
        drop=CAPACITY_COLUMNS,
    ),
    Arm(
        name="neso-embedded",
        label="NESO's embedded forecasts added",
        origin="09utc",
        kind="control",
        add_weather=EMBEDDED_FORECAST_COLUMNS,
    ),
    Arm(
        name="live-gsp-lags",
        label="counterfactual live GSP lags",
        origin="09utc",
        kind="control",
        lag_source="live",
    ),
)
"""The arms of stages A to E. `K1-L` is not an arm: it is computed from K1's stored forecasts."""
CONTROL_ARMS: Final[tuple[str, ...]] = tuple(arm.name for arm in ARMS if arm.kind == "control")
LEVEL_FOLLOWING_ARM: Final[str] = "k1-l"
"""The name of the scored arm that is K1 minus its trailing mean error at each local hour."""
LEVEL_WINDOW_DAYS: Final[int] = 28
LEVEL_GAP_DAYS: Final[int] = 2
"""`K1-L` subtracts the mean error over the 28 days ending 2 days before the target day."""

BENCHMARKS: Final[dict[str, str]] = {
    "gk": "gam_kalman",
    "g": "gam",
    "neso": "neso",
    "neso_debiased": "neso_debiased",
    "last_week": "last_week",
    "climatology": "climatology",
}
"""Benchmark system name mapped to its column in experiment 793's stored forecasts: `gk` and `g`
in `fits/gam_<origin>.parquet`, the others in `benchmarks/national_<origin>.parquet`. The values
are documentation; `e00799_score.BENCHMARK_COLUMNS` holds the column names."""

CONTRAST_COUNT: Final[int] = 7
CONTRAST_LEVEL: Final[float] = round(100 * (1 - 0.05 / CONTRAST_COUNT), 2)
"""The coverage of each planned contrast: Bonferroni across 7, 99.29%."""
SECONDARY_LEVEL: Final[float] = 95.0
N_RESAMPLES: Final[int] = 20_000
C1_FACTOR: Final[float] = 0.98
SCREEN_FAILED_CHAIN_SHARE: Final[float] = 0.05
"""Stage A's futility gate stops the part when more than this share of chains fail."""
SCREEN_GK_MAE_MW: Final[float] = 986.0
"""`GK`'s mean MAE over the four screen months, read from experiment 793's stored forecasts when
the plan was written; the scorer recomputes it and prints both."""


@dataclass(frozen=True)
class Stage:
    """One stage of the plan.

    Attributes:
        name: `A`, `B`, `C`, `D1`, `D2`, or `E`.
        content: What the stage runs.
        chains: The number of chains.
        estimate_gpu_hours: The plan's estimate, in GPU-process-hours. Stage A's 2.2 includes the
            12 `K1-S` chains at 0.06 that wait for MIDAS and are not among its 48 chains.
        estimate_gpu_hours_per_chain: The plan's estimate of one chain, in GPU-process-hours, which
            the launcher compares with the first chain of the stage.
        stop_line_gpu_hours: The stage's stop line.
        starts_when: The condition the plan states.
        ready: Whether this code can run the stage.
    """

    name: str
    content: str
    chains: int
    estimate_gpu_hours: float
    estimate_gpu_hours_per_chain: float
    stop_line_gpu_hours: float
    starts_when: str
    ready: bool


STAGES: Final[tuple[Stage, ...]] = (
    Stage(
        name="A",
        content="K1 and K1-12 on the 4 screen months with 3 seeds; the six controls with 1 seed",
        chains=48,
        estimate_gpu_hours=2.2,
        estimate_gpu_hours_per_chain=0.03,
        stop_line_gpu_hours=3.0,
        starts_when="plan reviewed, code reviewed, smoke test passed",
        ready=True,
    ),
    Stage(
        name="B",
        content="K1 and K1-12 on the other 37 months, and K1 on December 2022",
        chains=225,
        estimate_gpu_hours=6.8,
        estimate_gpu_hours_per_chain=0.03,
        stop_line_gpu_hours=9.0,
        starts_when="stage A passes its futility gate",
        ready=True,
    ),
    Stage(
        name="C",
        content="K1-L from stage B's forecasts (no fit)",
        chains=0,
        estimate_gpu_hours=0.0,
        estimate_gpu_hours_per_chain=0.0,
        stop_line_gpu_hours=0.0,
        starts_when="stage B finishes",
        ready=True,
    ),
    Stage(
        name="D1",
        content="K1-P, 41 folds",
        chains=123,
        estimate_gpu_hours=7.4,
        estimate_gpu_hours_per_chain=0.06,
        stop_line_gpu_hours=10.0,
        starts_when="experiment 789's GB tables validated; verdict of experiment 798 read",
        ready=False,
    ),
    Stage(
        name="D2",
        content="K1-P01, 41 folds",
        chains=123,
        estimate_gpu_hours=14.8,
        estimate_gpu_hours_per_chain=0.12,
        stop_line_gpu_hours=20.0,
        starts_when="D1 finishes; the 2001 ERA5 and NESO capacity tables validated",
        ready=False,
    ),
    Stage(
        name="E",
        content="K1 on the other 11 months of 2022",
        chains=33,
        estimate_gpu_hours=1.0,
        estimate_gpu_hours_per_chain=0.03,
        stop_line_gpu_hours=2.0,
        starts_when="last; only if GB part 4 is revisited",
        ready=True,
    ),
)
PART_STOP_LINE_GPU_HOURS: Final[float] = 42.0
"""The whole part stops at this many GPU-process-hours, whatever the stages' lines sum to."""


@dataclass(frozen=True)
class RunSettings:
    """Everything experiment 799's code needs besides the country's `CountrySettings`.

    Attributes:
        country: Great Britain in experiment 778's layout.
        origins: The two origins, the headline first.
        experiment_id: This experiment's id.
        experiment_slug: This experiment's data folder name.
        input_slug: The data folder of experiment 793.
        ens_first_day: The first local day of ENS training rows.
        knot_start: The first monthly offset knot.
        seeds: The seeds of K1 and K1-12.
        control_seeds: The seeds of the six controls.
        stop_line_gpu_hours: The part's stop line, in GPU-process-hours.
        chain_gpu_gb: The default GPU memory cap of one chain, in GB.
        arms: Every arm of the experiment.
    """

    country: CountrySettings
    origins: tuple[GbOrigin, ...]
    experiment_id: int
    experiment_slug: str
    input_slug: str
    ens_first_day: date
    knot_start: date
    seeds: tuple[int, ...] = (0, 1, 2)
    control_seeds: tuple[int, ...] = (0,)
    stop_line_gpu_hours: float = PART_STOP_LINE_GPU_HOURS
    chain_gpu_gb: float = 3.0
    arms: tuple[Arm, ...] = field(default=ARMS)

    def arm(self, *, name: str) -> Arm:
        """Return the arm called `name`.

        Args:
            name: An arm name such as `k1`.

        Returns:
            The arm.

        Raises:
            KeyError: If no arm has that name.
        """
        for arm in self.arms:
            if arm.name == name:
                return arm
        msg = f"no arm called {name!r}; the arms are {[arm.name for arm in self.arms]}"
        raise KeyError(msg)

    def origin(self, *, name: str) -> GbOrigin:
        """Return the origin called `name`.

        Args:
            name: An origin name such as `09utc`.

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


GB_799: Final[RunSettings] = RunSettings(
    country=GB,
    origins=ORIGINS,
    experiment_id=EXPERIMENT_ID,
    experiment_slug=EXPERIMENT_SLUG,
    input_slug=INPUT_SLUG,
    ens_first_day=date(2020, 10, 15),
    knot_start=date(2020, 10, 1),
)
"""Great Britain's run settings."""

SETTINGS_BY_NAME: Final[Mapping[str, RunSettings]] = {"gb": GB_799}
"""The settings a script's `--country` argument may name."""


@dataclass(frozen=True)
class Job:
    """One chain: one arm, fold, and seed.

    Attributes:
        phase: The stage the chain belongs to.
        arm: The arm's name.
        month: The fold's test month, `YYYY-MM`.
        seed: The seed.
    """

    phase: StageType
    arm: str
    month: str
    seed: int


def fold_first_day(*, month: str) -> date:
    """Return the first day of a fold's test month.

    Args:
        month: The month, `YYYY-MM`.

    Returns:
        The first local date of the month.
    """
    year, number = (int(part) for part in month.split("-"))
    return date(year, number, 1)


def training_cutoff(*, month: str) -> date:
    """Return the date at 00:00 UTC of which a fold's training targets end.

    Args:
        month: The fold's test month, `YYYY-MM`.

    Returns:
        The fold's first day minus `TARGET_CUTOFF_DAYS` days.
    """
    return fold_first_day(month=month) - timedelta(days=TARGET_CUTOFF_DAYS)


def plan_jobs(*, settings: RunSettings, phase: StageType) -> list[Job]:
    """Return the chains of one stage, in the order the launcher starts them.

    Args:
        settings: The run settings.
        phase: `A` (K1 and K1-12 on the screen months with every seed, then the six controls with
            the control seeds), `B` (K1 and K1-12 on the other development months with every
            seed, then K1 on December 2022), or `E` (K1 on the other 11 months of 2022).

    Returns:
        The jobs. K1 comes first, so that the first chain measures the stage's cost.
    """
    country = settings.country
    jobs: list[Job] = []
    if phase == "A":
        for month in country.screen_months:
            for seed in settings.seeds:
                jobs += [
                    Job(phase=phase, arm=arm, month=month, seed=seed) for arm in ("k1", "k1-12")
                ]
        for arm in settings.arms:
            if arm.kind == "control":
                jobs += [
                    Job(phase=phase, arm=arm.name, month=month, seed=seed)
                    for month in country.screen_months
                    for seed in settings.control_seeds
                ]
    elif phase == "B":
        months = [month for month in country.dev_months if month not in country.screen_months]
        for month in months:
            for seed in settings.seeds:
                jobs += [
                    Job(phase=phase, arm=arm, month=month, seed=seed) for arm in ("k1", "k1-12")
                ]
        jobs += [
            Job(phase=phase, arm="k1", month=DECEMBER_2022, seed=seed) for seed in settings.seeds
        ]
    else:
        jobs = [
            Job(phase=phase, arm="k1", month=month, seed=seed)
            for month in EARLIER_MONTHS
            for seed in settings.seeds
        ]
    return jobs
