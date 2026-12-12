"""Experiment 793: everything specific to Great Britain, as data.

Two objects hold the settings. `GB` is experiment 778's `CountrySettings` for Great Britain, so the
helpers of experiments 778 and 779 that take a country (the local calendar columns, the week-lag
re-keying, the ENS interpolation rules) run unchanged on British data. `GB_793` is this
experiment's `GbSettings`, which wraps `GB` and adds what experiment 778's settings have no field
for: a third origin at 12:00 UTC, the settlement-run rules of Elexon's regional data, the separate
cutoffs for ERA5, the GAM's terms, and the paths of the British inputs. Importing this module reads
no file.

Every time in every frame is a timezone-naive UTC `Datetime("us")`, and an hourly row is labelled by
the start of its hour, as in experiment 778. A "local date" is the calendar date in
`Europe/London`, which is also the settlement day of Elexon's data.

The GB `CountrySettings` carries the two origins whose names experiment 778's `OriginNameType`
allows (`09utc` and `08utc`); the 12:00 UTC origin exists only in `GbSettings.origins`, because
experiment 778's files are published and are not edited. GB has no published positive control of
its own: prediction P0 re-runs experiment 778's control with experiment 778's settings, so the GB
`CountrySettings` carries France's `PositiveControl` only because the field is required.
"""

import os
from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date
from pathlib import Path
from typing import Final, Literal

import polars as pl
from e00778_settings import FRANCE, CountryAdapters, CountrySettings, Origin, SourcePaths
from studies.sources import ML_EXPERIMENTS_DATA_DIR, REPO_DATA_DIR

GbOriginNameType = Literal["09utc", "12utc", "08utc"]
"""The three origins of GB part 1: 09:00 (the headline), 12:00, and 08:00 UTC on the day before."""
SettlementRunType = Literal["II", "SF", "R1", "R2", "R3", "RF", "DF"]
"""Elexon's settlement runs, earliest first."""
GamTermType = Literal[
    "daytype_dls", "daytype_load1d", "load1w", "f1", "f2", "f3", "f4", "f5", "f6", "f7"
]
"""The GAM's effects: the parametric blocks of experiment 778, its smooths `f1` to `f6`, and the
British solar smooth `f7`."""

EXPERIMENT_ID: Final[int] = 793
EXPERIMENT_SLUG: Final[str] = "00793-national-demand-gb-part-1-data-benchmarks-and-gam"
EXPERIMENT_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / EXPERIMENT_SLUG
"""The experiment's private data folder: `inputs/`, `tables/`, `fits/`, `scores/`, `review/`."""
INPUTS_DIR: Final[Path] = EXPERIMENT_DIR / "inputs"
PRODUCTION_ENS_TABLE: Final[Path] = REPO_DATA_DIR / "NWP"
"""The production `nwp` Delta table, whose partitions hold the ECMWF ENS 00:00 UTC runs on H3
cells of resolution 5."""
PRODUCTION_ENS_MODEL_ID: Final[str] = "ECMWF_ENS_0_25_degree"
BULK_DATA_DIR: Final[Path] = Path(
    os.environ.get("NGED_BULK_DATA_DIR", "/mnt/data/nged-ml-research")
)
"""The large-disk folder for the 925 hPa download, set by `NGED_BULK_DATA_DIR` where it differs."""
T925_DIR: Final[Path] = BULK_DATA_DIR / EXPERIMENT_SLUG / "ens_t925"
"""One Zarr store per ENS run of the 925 hPa temperature over the Great Britain box."""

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
"""The groups whose calendar is Scotland's."""
NATIONAL_SERIES_ID: Final[str] = "GB"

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
"""The production table's variables that the hourly ENS table reduces; the 925 hPa temperature is
added from this experiment's own download when its store holds the run."""
T925_VARIABLE: Final[str] = "temperature_925hpa"


@dataclass(frozen=True)
class GbOrigin:
    """One forecast origin of GB part 1.

    Attributes:
        name: The origin's name, used in file names and columns.
        hour_utc: The origin's hour on the day before the target day, UTC.
        ens_run_days_before: The newest permitted 00:00 UTC ENS run is this many days before the
            target day.
        row_set_id: The id of the scored row set at this origin.
        gam_only: Whether only the GAM and the benchmarks run at this origin, with no scored
            contrast (the 08:00 UTC origin, kept for comparison with France).
        months_of_year: The calendar months of the development window whose folds run at this
            origin, or None for every month. The 08:00 UTC origin runs April to September only,
            to keep the fits within the CPU line.
    """

    name: GbOriginNameType
    hour_utc: int
    ens_run_days_before: int
    row_set_id: str
    gam_only: bool = False
    months_of_year: tuple[int, ...] | None = None

    def fold_months(self, *, months: Sequence[str]) -> list[str]:
        """Return the months (`YYYY-MM`) of `months` whose folds run at this origin."""
        if self.months_of_year is None:
            return list(months)
        return [month for month in months if int(month[5:7]) in self.months_of_year]


@dataclass(frozen=True)
class GbPaths:
    """Where each British input lives, relative to nothing: every field is an absolute path.

    Attributes:
        indo: Elexon's demand outturn (INDO and ITSDO), with each half-hour's `publish_time`.
        ndf: Every issue of NESO's National Demand Forecast, with its `publish_time`.
        agv: Every settlement run of Elexon's AGV, as written by `e00793_fetch.py`.
        historic_demand: NESO's historic demand data, every year, as one parquet of strings.
        embedded: NESO's archive of embedded solar and wind forecasts, every issue, as strings.
        licence_areas: NESO's GeoJSON of the 14 distribution licence areas, EPSG:27700.
        oa_england_wales: Census 2021 output areas of England and Wales: code, population, and
            population-weighted centroid.
        oa_scotland: Census 2022 output areas of Scotland: code and centroid.
        bank_holidays: GOV.UK's bank-holiday JSON.
        gsp_estimates: Experiment 773's per-GSP half-hours, with each GSP's group and estimate flag.
        era5: The population-weighted hourly ERA5 table, written by the ERA5 download session with
            this experiment's ERA5 weights: `series_id`, `time`, `t2m_k`, `ssrd_w_m2`.
        pv_live: PV_Live's solar estimate per GSP group region, with installed capacity.
    """

    indo: Path
    ndf: Path
    agv: Path
    historic_demand: Path
    embedded: Path
    licence_areas: Path
    oa_england_wales: Path
    oa_scotland: Path
    bank_holidays: Path
    gsp_estimates: Path
    era5: Path
    pv_live: Path


GB_PATHS: Final[GbPaths] = GbPaths(
    indo=INPUTS_DIR / "elexon_demand_outturn" / "elexon_demand_outturn.parquet",
    ndf=INPUTS_DIR / "elexon_ndf" / "elexon_ndf.parquet",
    agv=INPUTS_DIR / "elexon_agv_all_runs" / "elexon_agv_all_runs.parquet",
    historic_demand=INPUTS_DIR / "neso_historic_demand" / "neso_historic_demand.parquet",
    embedded=INPUTS_DIR / "neso_embedded" / "neso_embedded.parquet",
    licence_areas=INPUTS_DIR / "geography" / "dno_licence_areas.geojson",
    oa_england_wales=INPUTS_DIR / "geography" / "oa_england_wales_2021.parquet",
    oa_scotland=INPUTS_DIR / "geography" / "oa_scotland_2022.parquet",
    bank_holidays=INPUTS_DIR / "calendar" / "bank_holidays.json",
    gsp_estimates=ML_EXPERIMENTS_DATA_DIR
    / "00773-gsp-elexon-estimate-survey"
    / "half_hours.parquet",
    era5=INPUTS_DIR / "era5" / "era5_population_weighted.parquet",
    pv_live=INPUTS_DIR / "pv_live_gsp_group" / "pv_live_gsp_group.parquet",
)


@dataclass(frozen=True)
class GbSettings:
    """Everything GB part 1 needs besides experiment 778's `CountrySettings`.

    Attributes:
        country: Experiment 778's settings object for Great Britain.
        paths: The British inputs.
        origins: The three origins, the headline first.
        sensitivity_minutes: The 09:00 UTC forecasts are also scored against NESO's newest issue
            published this many minutes after the origin.
        measured_lag_hours: A measured national value must end this many hours before the origin;
            its own `publish_time` must also be at or before the origin.
        target_cutoff_days: A fold's training targets end at 00:00 UTC this many days before the
            fold's first day.
        era5_training_gap_days: Every row fed by ERA5 is valid at least this many days before the
            fold's first day.
        era5_correction_gap_days: Every ERA5 value in the ENS correction is valid at least this many
            days before the target day.
        debias_gap_days: NESO's debiasing window ends this many days before the target day.
        lookback_days: The width of every trailing window (debiasing, ENS correction, regional
            ratio).
        min_lookback_values: A trailing mean needs at least this many values per hour of the day.
        lag_fallback_hours: A day lag falls back to an earlier hour at most this far back.
        agv_publication_delay_days: A settlement run is published at 00:00 UTC this many days
            after its `flow_run_date`.
        agv_scoring_run: The settlement run every regional score reads.
        agv_runs: The settlement runs, earliest first.
        ens_publication_delay_hours: A run with no commit time in Dynamical's history is treated as
            published this many hours after its initialisation (production's
            `NWP_PUBLICATION_DELAY_HOURS`).
        ens_max_lead_hours: The longest lead the hourly ENS table keeps (3-hourly leads only).
        gam_training_start: The first local day of every GAM training set.
        gam_terms: The GAM's effects, in the order the filter reads them.
        solar_capacity_scale_mw: The solar smooth's input is short-wave radiation in W/m² times
            NESO's embedded solar capacity divided by this.
        gate_factor: C1 compares `GK` with this multiple of NESO's error.
        contrast_level: The coverage of the planned contrasts' intervals, percent.
        resolution_level: The coverage of the printed interval half-widths, percent.
        n_resamples: Bootstrap resamples of whole months.
        pv_live_share_date: The date of PV_Live's capacity shares, held fixed for every row.
        live_capture_window_utc: The first and last minute of the NDF live capture, `HH:MM`.
        era5_check_months: The development months (`YYYY-MM`) of the `GK-era5` check at the
            headline origin: 12 consecutive months, to keep the fits within the CPU line.
        max_weather_fill_share: A fold refuses to fit when more than this share of its training,
            update, and test rows had a missing temperature or short-wave value forward-filled.
    """

    country: CountrySettings
    paths: GbPaths
    origins: tuple[GbOrigin, ...]
    sensitivity_minutes: int
    measured_lag_hours: int
    target_cutoff_days: int
    era5_training_gap_days: int
    era5_correction_gap_days: int
    debias_gap_days: int
    lookback_days: int
    min_lookback_values: int
    lag_fallback_hours: int
    agv_publication_delay_days: int
    agv_scoring_run: SettlementRunType
    agv_runs: tuple[SettlementRunType, ...]
    ens_publication_delay_hours: int
    ens_max_lead_hours: int
    gam_training_start: date
    gam_terms: tuple[GamTermType, ...]
    solar_capacity_scale_mw: float
    gate_factor: float
    contrast_level: float
    resolution_level: float
    n_resamples: int
    pv_live_share_date: date
    live_capture_window_utc: tuple[str, str]
    era5_check_months: tuple[str, ...]
    max_weather_fill_share: float

    @property
    def headline(self) -> GbOrigin:
        """The headline origin, the first in `origins`."""
        return self.origins[0]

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


def _no_frame(paths: SourcePaths) -> pl.DataFrame:
    """Return an empty frame: GB part 1 reads its own inputs through `e00793_sources`.

    Args:
        paths: The input folders (unused).

    Returns:
        A frame with no rows.
    """
    del paths
    return pl.DataFrame()


def _no_station_year(paths: SourcePaths, year: int) -> pl.DataFrame:
    """Return an empty frame: GB part 1 reads no station weather (the GAM trains on ERA5).

    Args:
        paths: The input folders (unused).
        year: The year (unused).

    Returns:
        A frame with no rows.
    """
    del paths, year
    return pl.DataFrame()


def _gb_day_calendar(dates: list[date]) -> pl.DataFrame:
    """Flag the bank holidays of England and Wales; Great Britain has no bridge days.

    Args:
        dates: Local dates.

    Returns:
        Columns `local_date`, `public_holiday`, and `bridge_day` (always false).
    """
    from e00793_sources import bank_holidays

    holidays = bank_holidays(path=GB_PATHS.bank_holidays, nation="england-and-wales")
    return pl.DataFrame(
        {
            "local_date": dates,
            "public_holiday": [day in holidays for day in dates],
            "bridge_day": [False] * len(dates),
        },
        schema={"local_date": pl.Date, "public_holiday": pl.Boolean, "bridge_day": pl.Boolean},
    )


def _no_zone(area_code: str) -> str | None:
    """Return no school-holiday zone: Great Britain's school holidays are a GB part 2 input.

    Args:
        area_code: An area code (unused).

    Returns:
        None.
    """
    del area_code
    return None


def _no_missing_days(frame: pl.DataFrame) -> list[date]:
    """Return no dropped days: NESO's forecast is checked per origin by `e00793_tables`.

    Args:
        frame: Columns `local_date`, `time`, and `forecast_mw` (unused).

    Returns:
        An empty list.
    """
    del frame
    return []


DEV_MONTHS: Final[tuple[str, ...]] = tuple(
    f"{year}-{month:02d}"
    for year, month in [(2023, m) for m in range(1, 13)]
    + [(2024, m) for m in range(1, 13)]
    + [(2025, m) for m in range(1, 13)]
    + [(2026, m) for m in range(1, 6)]
)
"""The 41 development months, January 2023 to May 2026."""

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
    ens_interpolation={
        "temperature_2m": "pchip_at_stamp",
        "dew_point_temperature_2m": "pchip_at_stamp",
        "downward_short_wave_radiation_flux_surface": "short_wave_window",
        "downward_long_wave_radiation_flux_surface": "pchip_at_window_midpoint",
        "wind_u_10m": "pchip_at_stamp",
        "wind_v_10m": "pchip_at_stamp",
        "wind_u_100m": "pchip_at_stamp",
        "wind_v_100m": "pchip_at_stamp",
        "precipitation_surface": "pchip_at_window_midpoint",
        "total_cloud_cover_atmosphere": "pchip_at_stamp",
        "temperature_925hpa": "pchip_at_stamp",
    },
    ens_clipped_at_zero=frozenset({"precipitation_surface", "total_cloud_cover_atmosphere"}),
    wind_components=("wind_u_10m", "wind_v_10m"),
    ens_step_hours=3,
    ens_max_lead_hours=72,
    ens_corrected={
        "temperature_2m": "t2m_c",
        "downward_short_wave_radiation_flux_surface": "ssrd_w_m2",
    },
    precipitation_variable="precipitation_surface",
    lockdowns=(
        (date(2020, 3, 23), date(2020, 7, 4)),
        (date(2020, 11, 5), date(2020, 12, 2)),
        (date(2021, 1, 6), date(2021, 4, 12)),
    ),
    training_start=date(2016, 4, 1),
    embargo_days=3,
    dev_months=DEV_MONTHS,
    screen_months=("2025-01", "2025-04", "2025-07", "2025-10"),
    sealed_from_month="2026-06",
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
        day_calendar=_gb_day_calendar,
        school_holidays=_no_frame,
        area_zone=_no_zone,
        tariff_days=None,
        missing_forecast_days=_no_missing_days,
    ),
)
"""Great Britain's settings in experiment 778's layout. The national and regional adapters return
empty frames because GB part 1 builds its tables from `e00793_sources`; the calendar adapter is
real, so experiment 778's calendar helpers can be pointed at Great Britain."""

GB_793: Final[GbSettings] = GbSettings(
    country=GB,
    paths=GB_PATHS,
    origins=(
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
        GbOrigin(
            name="08utc",
            hour_utc=8,
            ens_run_days_before=2,
            row_set_id="gb_national_d1_08utc_hourly_2023_01_to_2026_05",
            gam_only=True,
            months_of_year=(4, 5, 6, 7, 8, 9),
        ),
    ),
    sensitivity_minutes=30,
    measured_lag_hours=1,
    target_cutoff_days=3,
    era5_training_gap_days=7,
    era5_correction_gap_days=8,
    debias_gap_days=2,
    lookback_days=28,
    min_lookback_values=14,
    lag_fallback_hours=6,
    agv_publication_delay_days=2,
    agv_scoring_run="SF",
    agv_runs=("II", "SF", "R1", "R2", "R3", "RF", "DF"),
    ens_publication_delay_hours=9,
    ens_max_lead_hours=72,
    gam_training_start=date(2016, 4, 1),
    gam_terms=(
        "daytype_dls",
        "daytype_load1d",
        "load1w",
        "f1",
        "f2",
        "f3",
        "f4",
        "f5",
        "f6",
        "f7",
    ),
    solar_capacity_scale_mw=1000.0,
    gate_factor=1.25,
    contrast_level=97.5,
    resolution_level=95.0,
    n_resamples=20_000,
    pv_live_share_date=date(2020, 1, 1),
    live_capture_window_utc=("08:50", "09:05"),
    era5_check_months=tuple(f"2025-{month:02d}" for month in range(1, 13)),
    max_weather_fill_share=0.001,
)
"""Great Britain's run settings for GB part 1."""
