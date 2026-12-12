"""Experiment 779: the arms, the recipe, the folds, the phases, and the stop line, as data.

Everything specific to one country comes from experiment 778's `CountrySettings`, which a
`RunSettings` wraps, so a settings file for Great Britain drives 779's code by supplying its own
`CountrySettings` and its own column names here. Importing this module reads no file.

The recipe is experiment 710's arm `FTh90d` (`e00710_arms.S_ENS` then `e00710_arms._ft`): step 1
trains every weight from scratch on every ENS row with flat weights, and step 2 fine-tunes every
weight on the last 730 days with a 90-day half-life. Two values follow the 779 plan where it
differs from experiment 710: step 1 runs up to 60 epochs (710: 40), and step 2 has experiment 677's
7-day embargo with half weight on the next 7 days (710: no embargo beyond the fold's). The plan
drops the synthetic load shifts. The station control runs K1's three steps (experiment 702):
pre-training on station weather, an ENS step with the weather and date-time encoders frozen and a
fresh mixer, and the same fine-tune.
"""

from dataclasses import dataclass, field
from datetime import date
from typing import Final, Literal

from e00778_settings import FRANCE, CountrySettings, OriginNameType

ArmKindType = Literal["main", "twin", "control", "ablation"]
PhaseType = Literal["screen", "main", "ablation", "extension"]
StepNameType = Literal["pretrain", "ens", "finetune"]
RowsType = Literal["station", "ens_all", "ens_recent"]


@dataclass(frozen=True)
class Step:
    """One training step of a chain.

    Attributes:
        name: `pretrain` (station weather), `ens` (every ENS row), or `finetune`.
        rows: Which rows the step trains on.
        lr: The learning rate of every trainable weight not in a fresh mixer.
        fresh_mixer_lr: The rate of a fresh mixer, or None when the mixer is not fresh.
        frozen_encoders: Whether the weather and date-time encoders are frozen.
        max_epochs: The most epochs.
        patience: Epochs without improvement that stop the step.
        half_life_days: The recency half-life of the row weights, or None for flat weights.
        embargo_days: Rows whose target day is fewer than this many days before the fold's first
            day are dropped.
        down_weight_days: Rows in the this-many days after the embargo get `down_weight`.
        down_weight: The weight factor of those rows.
        window_days: The step trains on the target days at most this many days before the fold's
            first day, or None for every row from the first ENS day.
    """

    name: StepNameType
    rows: RowsType
    lr: float
    fresh_mixer_lr: float | None = None
    frozen_encoders: bool = False
    max_epochs: int = 60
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
"""K1's 11 quantile levels (experiment 397's `LEVELS`; `e00779_model` checks they agree)."""
TAIL_LEVELS: Final[tuple[float, ...]] = (0.01, 0.05, 0.95, 0.99)
"""The levels whose coverage and pinball loss the scorer reports."""
BASE_LR: Final[float] = 5e-4
"""Experiment 710's `BASE_LR`, K1's pre-training rate."""
FINE_TUNE_LR: Final[float] = 2e-4
"""Experiment 710's `FINE_TUNE_LR`."""
BATCH: Final[int] = 16_384
"""Experiment 707's `BATCH`, which experiment 710 uses."""
WEIGHT_DECAY: Final[float] = 1e-3
GRAD_CLIP: Final[float] = 1.0
MIN_IMPROVEMENT: Final[float] = 1e-5
"""Experiment 710's `MIN_IMPROVEMENT`: a validation loss counts as better only by this much."""
RECENT_DAYS: Final[int] = 730
"""Experiment 710's `RECENT_DAYS`: the fine-tune window."""
HELD_WEEK_PERIOD: Final[int] = 12
"""One week in 12 is held out for early stopping, as in experiment 707."""
HELD_WEEK_ANCHOR: Final[date] = date(2020, 10, 12)
"""The Monday from which held weeks are counted; the week index is the days since it over 7."""

STEP_ENS: Final[Step] = Step(name="ens", rows="ens_all", lr=BASE_LR, max_epochs=60, patience=6)
"""Step 1 of `FTh90d`: every weight from scratch, flat weights, a 3-day embargo."""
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
"""Step 2 of `FTh90d`, with experiment 677's embargo and half weight (the E3 refit rule)."""
STEP_STATION_PRETRAIN: Final[Step] = Step(
    name="pretrain", rows="station", lr=BASE_LR, max_epochs=60, patience=8
)
"""K1's pre-training (experiment 702's step 1: rate 0.0005, up to 60 epochs, patience 8)."""
STEP_STATION_ENS: Final[Step] = Step(
    name="ens",
    rows="ens_all",
    lr=FINE_TUNE_LR,
    fresh_mixer_lr=BASE_LR,
    frozen_encoders=True,
    max_epochs=60,
    patience=8,
)
"""K1's step 2: a fresh mixer at 0.0005, frozen weather and date-time encoders, the rest at
0.0002, up to 60 epochs with patience 8 (`e00510_common.MAX_EPOCHS` and `PATIENCE`)."""
STEP_STATION_FINETUNE: Final[Step] = Step(
    name="finetune",
    rows="ens_recent",
    lr=FINE_TUNE_LR,
    frozen_encoders=True,
    max_epochs=60,
    patience=8,
    half_life_days=90.0,
    embargo_days=7,
    down_weight_days=7,
    down_weight=0.5,
    window_days=RECENT_DAYS,
)
"""K1's step 3, with the encoders still frozen: up to 60 epochs with patience 8, the 90-day
half-life, and the 730-day window of `e00510_common.select_rows` (`WINDOW_DAYS`)."""


@dataclass(frozen=True)
class Arm:
    """One arm: its origin, its input columns, and its steps.

    Attributes:
        name: The arm's name in folder and prediction-set names.
        label: The arm's name on the plan page.
        origin: The forecast origin.
        kind: `main` (K1), `twin` (the 09:00 UTC twin), `control`, or `ablation`.
        drop: Input columns the arm removes from K1's layout.
        add_history: Columns the arm adds to the weather encoder's temperature-history block.
        station_pretraining: Whether the arm pre-trains on station weather (three steps).
    """

    name: str
    label: str
    origin: OriginNameType
    kind: ArmKindType
    drop: tuple[str, ...] = ()
    add_history: tuple[str, ...] = ()
    station_pretraining: bool = False

    @property
    def steps(self) -> tuple[Step, ...]:
        """Return the arm's steps in order."""
        if self.station_pretraining:
            return (STEP_STATION_PRETRAIN, STEP_STATION_ENS, STEP_STATION_FINETUNE)
        return (STEP_ENS, STEP_FINETUNE)


@dataclass(frozen=True)
class RunSettings:
    """Everything 779's code needs besides the country's `CountrySettings`.

    Attributes:
        country: Experiment 778's settings of the country.
        experiment_id: This experiment's id.
        experiment_slug: This experiment's data folder name.
        input_slug: The data folder of the experiment whose `tables/` this one reads.
        benchmark_experiment_id: The experiment whose stored forecasts are the benchmarks.
        benchmarks: Benchmark name mapped to the stored set's name before `-<origin>`.
        ens_first_day: The first local day of ENS training rows.
        knot_start: The first monthly offset knot.
        upper_air_columns: The columns the 925 hPa control removes.
        day_of_year_columns: The columns the calendar control removes.
        station_columns: The station weather columns of the station pre-training.
        station_first_day: The first local day of station pre-training rows.
        extension_months: The folds run after the verdict for experiment 781, never scored.
        ablation_months: The winter months of the daily temperature ablation.
        seeds: The seeds of K1, the twin, and the ablation.
        control_seeds: The seeds of the four controls.
        stop_line_gpu_hours: The plan's stop line, in GPU-process-hours.
        screen_ratio_limit: K1 advances unless its screen MAE exceeds this times `GK`'s.
        chain_gpu_gb: The default GPU memory cap of one chain, in GB.
        midday_hours_utc: The midday slice holds the UTC hours from the first, inclusive, to the
            second, exclusive: 10:00, 11:00, 12:00, and 13:00.
        festive_days: The first and last (month, day) of the festive period excluded from the
            ordinary winter weekdays.
        arms: Every arm of the experiment.
    """

    country: CountrySettings
    experiment_id: int
    experiment_slug: str
    input_slug: str
    benchmark_experiment_id: int
    benchmarks: dict[str, str]
    ens_first_day: date
    knot_start: date
    upper_air_columns: tuple[str, ...]
    day_of_year_columns: tuple[str, ...]
    station_columns: tuple[str, ...]
    station_first_day: date
    extension_months: tuple[str, ...]
    ablation_months: tuple[str, ...]
    seeds: tuple[int, ...] = (0, 1, 2)
    control_seeds: tuple[int, ...] = (0,)
    stop_line_gpu_hours: float = 28.0
    screen_ratio_limit: float = 1.20
    chain_gpu_gb: float = 3.0
    midday_hours_utc: tuple[int, int] = (10, 14)
    festive_days: tuple[tuple[int, int], tuple[int, int]] = ((12, 20), (1, 5))
    arms: tuple[Arm, ...] = field(default=())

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


HISTORY_DAY_MIN: Final[str] = "day_min_temperature"
HISTORY_DAY_MAX: Final[str] = "day_max_temperature"
HISTORY_DAY_MEAN: Final[str] = "day_mean_temperature"
"""The target day's forecast mean temperature, which `e00779_world` adds for `T-mean`."""
FRANCE_UPPER_AIR: Final[tuple[str, ...]] = (
    "temperature_925hpa_mean",
    "t925_minus_t2m_mean",
    "temperature_925hpa_spread",
)
DAY_OF_YEAR: Final[tuple[str, ...]] = ("doy_sin", "doy_cos")

FRANCE_ARMS: Final[tuple[Arm, ...]] = (
    Arm(name="k1", label="K1", origin="08utc", kind="main"),
    Arm(name="k1-09utc", label="09:00 UTC twin", origin="09utc", kind="twin"),
    Arm(
        name="calendar", label="calendar control", origin="08utc", kind="control", drop=DAY_OF_YEAR
    ),
    Arm(
        name="no-925hpa",
        label="925 hPa control",
        origin="08utc",
        kind="control",
        drop=FRANCE_UPPER_AIR,
    ),
    Arm(name="no-history", label="temperature-history control", origin="08utc", kind="control"),
    Arm(
        name="station",
        label="station pre-training control",
        origin="08utc",
        kind="control",
        station_pretraining=True,
    ),
    Arm(name="t-max", label="T-max", origin="08utc", kind="ablation", drop=(HISTORY_DAY_MIN,)),
    Arm(name="t-min", label="T-min", origin="08utc", kind="ablation", drop=(HISTORY_DAY_MAX,)),
    Arm(
        name="t-mean",
        label="T-mean",
        origin="08utc",
        kind="ablation",
        drop=(HISTORY_DAY_MIN, HISTORY_DAY_MAX),
        add_history=(HISTORY_DAY_MEAN,),
    ),
)
"""The arms. `T-mm` is K1 itself, so the ablation reads K1's chains under that label. The
temperature-history control removes every history column; `e00779_world.layout_for` handles it."""
NO_HISTORY_ARM: Final[str] = "no-history"
ABLATION_REFERENCE: Final[str] = "t-mean"
ABLATION_ARMS: Final[dict[str, str]] = {"T-mm": "k1", "T-max": "t-max", "T-min": "t-min"}
"""Each ablation arm's label mapped to the arm whose chains it reads; each is compared with
`T-mean`."""

FRANCE_779: Final[RunSettings] = RunSettings(
    country=FRANCE,
    experiment_id=779,
    experiment_slug="00779-national-demand-france-part-2-k1-network",
    input_slug=FRANCE.experiment_slug,
    benchmark_experiment_id=FRANCE.experiment_id,
    benchmarks={
        "gk": "gk",
        "g": "g",
        "rte": "rte",
        "rte_debiased": "rte-debiased",
        "last_week": "last-week",
        "climatology": "climatology",
    },
    ens_first_day=date(2020, 10, 15),
    knot_start=date(2020, 10, 1),
    upper_air_columns=FRANCE_UPPER_AIR,
    day_of_year_columns=DAY_OF_YEAR,
    station_columns=("temperature_c", "dew_point_c"),
    station_first_day=date(2015, 1, 8),
    extension_months=tuple(
        f"{year}-{month:02d}"
        for year, month in [(2023, m) for m in range(7, 13)] + [(2024, m) for m in range(1, 7)]
    ),
    ablation_months=("2024-12", "2025-01", "2025-02", "2025-12", "2026-01", "2026-02"),
    arms=FRANCE_ARMS,
)
"""France's run settings."""

SETTINGS_BY_NAME: Final[dict[str, RunSettings]] = {"france": FRANCE_779}
"""The settings a script's `--country` argument may name."""


@dataclass(frozen=True)
class Job:
    """One chain: one arm, fold, and seed.

    Attributes:
        phase: The launcher phase the chain belongs to.
        arm: The arm's name.
        month: The fold's test month, `YYYY-MM`.
        seed: The seed.
    """

    phase: PhaseType
    arm: str
    month: str
    seed: int


def plan_jobs(*, settings: RunSettings, phase: PhaseType) -> list[Job]:
    """Return the chains of one phase, in the order the launcher starts them.

    Args:
        settings: The run settings.
        phase: `screen` (K1 and the twin on the screen months with every seed, and the four
            controls with the control seeds), `main` (K1 and the twin on the other development
            months), `ablation` (`T-max`, `T-min`, and `T-mean` on the ablation months), or
            `extension` (K1 on the extension months, after the verdict).

    Returns:
        The jobs.
    """
    country = settings.country
    jobs: list[Job] = []
    if phase == "screen":
        for month in country.screen_months:
            for seed in settings.seeds:
                jobs += [
                    Job(phase=phase, arm=arm, month=month, seed=seed) for arm in ("k1", "k1-09utc")
                ]
        for arm in settings.arms:
            if arm.kind == "control":
                jobs += [
                    Job(phase=phase, arm=arm.name, month=month, seed=seed)
                    for month in country.screen_months
                    for seed in settings.control_seeds
                ]
    elif phase == "main":
        months = [month for month in country.dev_months if month not in country.screen_months]
        for month in months:
            for seed in settings.seeds:
                jobs += [
                    Job(phase=phase, arm=arm, month=month, seed=seed) for arm in ("k1", "k1-09utc")
                ]
    elif phase == "ablation":
        for month in settings.ablation_months:
            for seed in settings.seeds:
                jobs += [
                    Job(phase=phase, arm=arm, month=month, seed=seed)
                    for arm in ("t-max", "t-min", "t-mean")
                ]
    else:
        jobs = [
            Job(phase=phase, arm="k1", month=month, seed=seed)
            for month in settings.extension_months
            for seed in settings.seeds
        ]
    return jobs
