"""Experiment 781: the arms, the recipe, the folds, the phases, and the stop line, as data.

Experiment 781 trains a small neural network on experiment 779's stored forecasts. Everything about
the country, the folds, the sealed months, and the benchmarks comes from experiment 779's
`RunSettings` (`FRANCE_779`), which a `SumSettings` wraps. Importing this module reads no file.

The three arms:

- `n`, the summation network: reads the 11 quantiles of K1's forecasts of France and of its 12
  regions, the hour of the French day, the day type, and the national ENS mean 2 m temperature;
- `f`, the France-only twin: `n` without the 12 regional forecasts;
- `s`, the scaled sum: the sum of the 12 regional medians, mapped to ENTSO-E's national load by a
  straight line fitted per hour of the French day (a closed form, no iterations).

A chain is one arm, one test month, and one seed. Seed `s` of every arm reads seed `s` of K1's
stored forecasts, and seeds the network's weights and batch order.
"""

from dataclasses import dataclass, field
from typing import Final, Literal

from e00779_settings import FRANCE_779, HELD_WEEK_PERIOD, Job, RunSettings

ArmKindType = Literal["network", "scaled_sum"]
SumPhaseType = Literal["screen", "main"]

HOURS_PER_DAY: Final[int] = 24
DAY_TYPES: Final[tuple[str, ...]] = (
    "weekday",
    "saturday",
    "sunday",
    "public_holiday",
    "bridge_day",
)
"""The one-hot day-type columns; a public holiday or bridge day overrides the day of the week."""
CONTRAST_LEVEL: Final[float] = 100.0 - 5.0 / 3.0
"""98.33%: a 95% family level split by Bonferroni across the three planned contrasts."""
N_RESAMPLES: Final[int] = 20_000
"""Whole-month resamples of each planned contrast."""


@dataclass(frozen=True)
class SumArm:
    """One arm of experiment 781.

    Attributes:
        name: The arm's name in folder and prediction-set names.
        label: The arm's name on the plan page.
        kind: `network` (trained by gradient descent) or `scaled_sum` (closed form).
        regions: Whether the arm reads the 12 regional forecasts.
    """

    name: str
    label: str
    kind: ArmKindType
    regions: bool


SUM_ARMS: Final[tuple[SumArm, ...]] = (
    SumArm(name="n", label="N", kind="network", regions=True),
    SumArm(name="f", label="F", kind="network", regions=False),
    SumArm(name="s", label="S", kind="scaled_sum", regions=True),
)
"""The arms, in the order the launcher starts them."""


@dataclass(frozen=True)
class SumSettings:
    """Everything 781's code needs besides experiment 779's `RunSettings`.

    Attributes:
        base: Experiment 779's run settings: the country, the folds, the benchmarks.
        experiment_id: This experiment's id.
        experiment_slug: This experiment's data folder name.
        source_arm: The experiment 779 arm whose stored forecasts the arms read.
        source_first_month: The first month of experiment 779's stored forecasts that any fold
            trains on.
        min_training_months: A fold refuses to fit on fewer stored months than this.
        seeds: The seeds; seed `s` reads seed `s` of experiment 779's forecasts.
        hidden_width: The width of each hidden layer of the network.
        hidden_layers: The number of hidden layers.
        learning_rate: AdamW's learning rate.
        weight_decay: AdamW's weight decay (experiment 779's `WEIGHT_DECAY`).
        batch_rows: Training rows per gradient step.
        max_epochs: The most epochs.
        patience: Epochs without improvement that stop a fit.
        min_improvement: A held-out loss counts as better only by more than this.
        grad_clip: The gradient norm clip.
        held_week_period: One week in this many is held out for early stopping.
        stop_line_process_hours: The plan's stop line in process-hours, on any device.
        screen_ratio_limit: `n` advances unless its screen MAE exceeds this times K1's.
        c1_factor: C1's factor on K1's per-row loss (`n` must beat K1 by 1%).
        chain_gpu_gb: The least GPU memory a chain may be given on CUDA, in GB.
        arms: Every arm.
    """

    base: RunSettings
    experiment_id: int
    experiment_slug: str
    source_arm: str
    source_first_month: str
    min_training_months: int = 12
    seeds: tuple[int, ...] = (0, 1, 2)
    hidden_width: int = 64
    hidden_layers: int = 2
    learning_rate: float = 1e-3
    weight_decay: float = 1e-3
    batch_rows: int = 1024
    max_epochs: int = 200
    patience: int = 20
    min_improvement: float = 1e-5
    grad_clip: float = 1.0
    held_week_period: int = HELD_WEEK_PERIOD
    stop_line_process_hours: float = 3.0
    screen_ratio_limit: float = 1.10
    c1_factor: float = 0.99
    chain_gpu_gb: float = 0.5
    arms: tuple[SumArm, ...] = field(default=SUM_ARMS)

    def arm(self, *, name: str) -> SumArm:
        """Return the arm called `name`.

        Args:
            name: An arm name such as `n`.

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

    def source_months(self, *, month: str) -> list[str]:
        """Return the stored months a fold trains on: `source_first_month` to the month before.

        Args:
            month: The fold's test month, `YYYY-MM`.

        Returns:
            The months, oldest first.
        """
        months = []
        year, number = (int(part) for part in self.source_first_month.split("-"))
        while f"{year}-{number:02d}" < month:
            months.append(f"{year}-{number:02d}")
            year, number = (year + 1, 1) if number == 12 else (year, number + 1)
        return months


FRANCE_781: Final[SumSettings] = SumSettings(
    base=FRANCE_779,
    experiment_id=781,
    experiment_slug="00781-national-demand-france-part-4-summation-network",
    source_arm="k1",
    source_first_month="2023-07",
)
"""France's run settings."""

SETTINGS_BY_NAME: Final[dict[str, SumSettings]] = {"france": FRANCE_781}
"""The settings a script's `--country` argument may name."""


def plan_jobs(*, settings: SumSettings, phase: SumPhaseType) -> list[Job]:
    """Return the chains of one phase, in the order the launcher starts them.

    Args:
        settings: The run settings.
        phase: `screen` (every arm and seed on the four screen months) or `main` (every arm and
            seed on the other 20 development months).

    Returns:
        The jobs.
    """
    country = settings.base.country
    if phase == "screen":
        months = list(country.screen_months)
    else:
        months = [month for month in country.dev_months if month not in country.screen_months]
    return [
        Job(phase=phase, arm=arm.name, month=month, seed=seed)
        for month in months
        for seed in settings.seeds
        for arm in settings.arms
    ]
