"""Experiment 780: the arms, the grid, the recipe, the phases, and the stop line, as data.

Everything specific to one country comes from experiment 778's `CountrySettings`, through
experiment 779's `RunSettings`, which `MsaSettings.base` holds re-keyed to experiment 780: its
experiment id, data folder, stop line, and arms are 780's, and the rest (the benchmarks, the first
ENS day, the ablation months, the slices) is 779's. Every 779 helper that takes a `RunSettings`
therefore reads 780's folder and arms when it is given `base`. Importing this module reads no file.

The recipe is experiment 779's two steps (experiment 710's arm `FTh90d`, with 779's 60 epochs in
step 1 and experiment 677's embargo in step 2), imported unchanged as `STEP_ENS` and
`STEP_FINETUNE`. One sample is one series and one target day, the grid of 15 rows by 25 columns
that experiment 713's network reads, and a batch holds `batch_samples` samples (experiment 713's
256) instead of 779's 16,384 hourly rows.

The arms:

- `m`, the axial-attention network on the 14 days before the target day;
- `q`, the placebo: rows 1 and 7 (the day before and the week before) kept, the other 12 history
  rows drawn at random, without repeats, from the days 15 to 365 days before the origin (ages 16 to
  366 days before the target day), with a fixed seed per origin;
- `p`, the full placebo: all 14 history rows drawn the same way, on the screen months only;
- `k`, the read-out without attention: experiment 713's arm `K`, whose two blocks keep their
  transition layers and lose both attentions;
- `m-t-max`, `m-t-min`, and `m-t-mean`: `m` with experiment 779's daily temperature summary of
  `T-max`, `T-min`, or `T-mean`. Only one of the three runs: the one that experiment 779's
  ablation ranks best (lowest MAE averaged over its four scopes), or `m-t-mean` where 779's `T-mm`
  ranks best. `e00780_gate.ranked_ablation_arm` reads the ranking;
- `m-no-doy`, the calendar control: `m` without the day-of-year columns `doy_sin` and `doy_cos` in
  every row, on the screen months with seed 0 only, read as an interim control against `m`.
"""

from dataclasses import dataclass, replace
from typing import Final, Literal

from e00778_settings import CountrySettings, OriginNameType
from e00779_settings import (
    DAY_OF_YEAR,
    FRANCE_779,
    HISTORY_DAY_MAX,
    HISTORY_DAY_MEAN,
    HISTORY_DAY_MIN,
    STEP_ENS,
    STEP_FINETUNE,
    Arm,
    ArmKindType,
    Job,
    RunSettings,
    Step,
)

HistoryDrawType = Literal["recent", "placebo_keep_day_and_week", "placebo_all"]
SwitchesType = Literal["M", "K"]
MsaArmKindType = Literal["main", "placebo", "full_placebo", "readout", "ablation", "control"]
MsaPhaseType = Literal["screen", "main", "ablation"]

N_HISTORY: Final[int] = 14
"""History rows of the grid: the 14 French calendar days before the target day, newest first."""
N_COLUMNS: Final[int] = 25
"""Columns of the grid: one per hour of the French day; column 24 only on the autumn change."""
EXTRA_COLUMN: Final[int] = 24
"""The column of the repeated local hour on the day the clocks go back."""
KEPT_PLACEBO_AGES: Final[tuple[int, ...]] = (1, 7)
"""The ages (days before the target day) that the placebo `q` keeps: the day before and the week
before, which K1 also reads."""
CALENDAR_CONTROL: Final[str] = "m-no-doy"
"""The calendar control: `m` without the day-of-year columns."""
BATCH_SAMPLES: Final[int] = 256
"""Samples per batch, experiment 713's `BATCH`."""


@dataclass(frozen=True)
class MsaArm:
    """One arm: its origin, its network switches, its history rows, and its input columns.

    Attributes:
        name: The arm's name in folder and prediction-set names.
        label: The arm's name on the plan page.
        origin: The forecast origin.
        kind: `main` (`M`), `placebo` (`Q`), `full_placebo` (`P`), `readout` (`K`),
            `ablation`, or `control`.
        switches: The key of experiment 713's `ARM_SWITCHES`: `M` (both attentions) or `K` (none).
        draw: How the 14 history rows are chosen.
        drop: Input columns the arm removes from experiment 779's K1 layout.
        add_history: Columns the arm adds to the weather encoder's temperature-history block.
    """

    name: str
    label: str
    origin: OriginNameType
    kind: MsaArmKindType
    switches: SwitchesType = "M"
    draw: HistoryDrawType = "recent"
    drop: tuple[str, ...] = ()
    add_history: tuple[str, ...] = ()

    @property
    def steps(self) -> tuple[Step, ...]:
        """Return the arm's steps in order: experiment 779's two steps."""
        return (STEP_ENS, STEP_FINETUNE)

    def as_k1_arm(self) -> Arm:
        """Return the 779 `Arm` with the same name, origin, and columns, for 779's helpers.

        Returns:
            The arm; `e00779_world.layout_for` gives it 779's K1 layout less `drop`, plus
            `add_history`.
        """
        kind: ArmKindType = "control"
        if self.kind in ("main", "ablation"):
            kind = "main" if self.kind == "main" else "ablation"
        return Arm(
            name=self.name,
            label=self.label,
            origin=self.origin,
            kind=kind,
            drop=self.drop,
            add_history=self.add_history,
        )


@dataclass(frozen=True)
class MsaSettings:
    """Everything 780's code needs besides the country's `CountrySettings`.

    Attributes:
        base: Experiment 779's run settings re-keyed to experiment 780.
        arms: Every arm of the experiment.
        ablation_arms: The three candidate arms of the daily temperature ablation.
        reference_experiment_id: The experiment whose stored K1 forecasts are the reference.
        reference_names: Each origin mapped to the name of K1's stored prediction set.
        seeds: The seeds of every arm except the calendar control.
        control_seeds: The seeds of the calendar control.
        stop_line_gpu_hours: The plan's stop line, in GPU-process-hours.
        estimate_gpu_hours_per_chain: The plan's estimate of one chain, in GPU-process-hours.
        screen_ratio_limit: `m` advances unless its screen MAE exceeds this times K1's.
        chain_gpu_gb: The default GPU memory cap of one chain, in GB.
        batch_samples: Samples per batch.
        placebo_min_age: The youngest age, in days before the target day, a placebo row may take.
        placebo_max_age: The oldest such age.
        placebo_seed: The first entry of every placebo draw's seed; the target day's ordinal is
            the second.
        attention_seed: The seed whose chains store their national attention weights.
    """

    base: RunSettings
    arms: tuple[MsaArm, ...]
    ablation_arms: tuple[str, ...]
    reference_experiment_id: int = 779
    reference_names: tuple[tuple[str, str], ...] = (("08utc", "k1-08utc"), ("09utc", "k1-09utc"))
    seeds: tuple[int, ...] = (0, 1, 2)
    control_seeds: tuple[int, ...] = (0,)
    stop_line_gpu_hours: float = 75.0
    estimate_gpu_hours_per_chain: float = 0.24
    screen_ratio_limit: float = 1.20
    chain_gpu_gb: float = 3.0
    batch_samples: int = BATCH_SAMPLES
    placebo_min_age: int = 16
    placebo_max_age: int = 366
    placebo_seed: int = 780
    attention_seed: int = 0

    @property
    def country(self) -> CountrySettings:
        """Return experiment 778's settings of the country."""
        return self.base.country

    @property
    def experiment_id(self) -> int:
        """Return this experiment's id."""
        return self.base.experiment_id

    @property
    def experiment_slug(self) -> str:
        """Return this experiment's data folder name."""
        return self.base.experiment_slug

    @property
    def history_margin_days(self) -> int:
        """Return how many days before the first ENS day the grid starts, for every history row."""
        return self.placebo_max_age + N_HISTORY

    def arm(self, *, name: str) -> MsaArm:
        """Return the arm called `name`.

        Args:
            name: An arm name such as `m`.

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

    def reference_name(self, *, origin: str) -> str:
        """Return the name of K1's stored prediction set at one origin."""
        return dict(self.reference_names)[origin]


FRANCE_ARMS: Final[tuple[MsaArm, ...]] = (
    MsaArm(name="m", label="M", origin="08utc", kind="main"),
    MsaArm(name="q", label="Q", origin="08utc", kind="placebo", draw="placebo_keep_day_and_week"),
    MsaArm(name="p", label="P", origin="08utc", kind="full_placebo", draw="placebo_all"),
    MsaArm(name="k", label="K", origin="08utc", kind="readout", switches="K"),
    MsaArm(
        name="m-t-max",
        label="M with T-max",
        origin="08utc",
        kind="ablation",
        drop=(HISTORY_DAY_MIN,),
    ),
    MsaArm(
        name="m-t-min",
        label="M with T-min",
        origin="08utc",
        kind="ablation",
        drop=(HISTORY_DAY_MAX,),
    ),
    MsaArm(
        name="m-t-mean",
        label="M with T-mean",
        origin="08utc",
        kind="ablation",
        drop=(HISTORY_DAY_MIN, HISTORY_DAY_MAX),
        add_history=(HISTORY_DAY_MEAN,),
    ),
    MsaArm(
        name=CALENDAR_CONTROL,
        label="M without day of year",
        origin="08utc",
        kind="control",
        drop=DAY_OF_YEAR,
    ),
)
"""The arms. `m` reads experiment 779's K1 inputs, so `T-mm` is `m` itself."""
ABLATION_ARMS: Final[tuple[str, ...]] = ("m-t-max", "m-t-min", "m-t-mean")
PLANNED_ARMS: Final[tuple[str, ...]] = ("m", "q", "k")
"""The arms of every development month."""
SCREEN_ONLY_ARMS: Final[tuple[str, ...]] = ("p",)
"""The arms of the screen months only, every seed."""
CONTROL_ARMS: Final[tuple[str, ...]] = (CALENDAR_CONTROL,)
"""The controls, on the screen months with `control_seeds` only."""

FRANCE_780: Final[MsaSettings] = MsaSettings(
    base=replace(
        FRANCE_779,
        experiment_id=780,
        experiment_slug="00780-national-demand-france-part-3-msa-network",
        stop_line_gpu_hours=75.0,
        screen_ratio_limit=1.20,
        chain_gpu_gb=3.0,
        arms=tuple(arm.as_k1_arm() for arm in FRANCE_ARMS),
    ),
    arms=FRANCE_ARMS,
    ablation_arms=ABLATION_ARMS,
)
"""France's settings."""

SETTINGS_BY_NAME: Final[dict[str, MsaSettings]] = {"france": FRANCE_780}
"""The settings a script's `--country` argument may name."""


def plan_jobs(
    *, settings: MsaSettings, phase: MsaPhaseType, ablation_arm: str | None = None
) -> list[Job]:
    """Return the chains of one phase, in the order the launcher starts them.

    Args:
        settings: The run settings.
        phase: `screen` (`m`, `q`, `k`, and `p` on the four screen months, and the calendar
            control `m-no-doy` there with seed 0), `main` (`m`, `q`, and
            `k` on the other 20 development months), or `ablation` (the chosen ablation arm on the
            six winter months), every seed.
        ablation_arm: The ablation arm, which the `ablation` phase needs.

    Returns:
        The jobs.

    Raises:
        ValueError: If the ablation phase gets no ablation arm or one that is not a candidate.
    """
    country = settings.country
    jobs: list[Job] = []
    if phase == "screen":
        for month in country.screen_months:
            for seed in settings.seeds:
                jobs += [
                    Job(phase="screen", arm=arm, month=month, seed=seed)
                    for arm in (*PLANNED_ARMS, *SCREEN_ONLY_ARMS)
                ]
            for seed in settings.control_seeds:
                jobs += [
                    Job(phase="screen", arm=arm, month=month, seed=seed) for arm in CONTROL_ARMS
                ]
    elif phase == "main":
        months = [month for month in country.dev_months if month not in country.screen_months]
        for month in months:
            for seed in settings.seeds:
                jobs += [Job(phase="main", arm=arm, month=month, seed=seed) for arm in PLANNED_ARMS]
    else:
        if ablation_arm not in settings.ablation_arms:
            msg = f"the ablation phase needs one of {settings.ablation_arms}, not {ablation_arm!r}"
            raise ValueError(msg)
        jobs = [
            Job(phase="ablation", arm=ablation_arm, month=month, seed=seed)
            for month in settings.base.ablation_months
            for seed in settings.seeds
        ]
    return jobs
