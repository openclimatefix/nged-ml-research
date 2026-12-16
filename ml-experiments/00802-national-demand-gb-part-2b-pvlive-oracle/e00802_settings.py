"""Experiment 802: the oracle arms, the stages, and the planned contrasts.

Experiment 802 reruns experiment 799's K1 network with one added input, so it reuses experiment
799's settings (`e00799_settings.GB_799`) and changes only the experiment's name, the arms, and the
stop line. The chains of K1, `K1-L`, and the benchmarks are read from experiment 799's folder.

The arms are:

- `k1-o`, the oracle: K1 plus PV_Live's generation and load factor for each row's own region in
  the target hour;
- `k1-ns`: K1 plus NESO's own embedded solar forecast for the target hour (the column experiment
  799's `neso-embedded` control added, without the wind column);
- `k1-op`, the placebo: `k1-o` with the PV_Live columns of each date replaced by those of another
  date of the same calendar month.
"""

from dataclasses import replace
from typing import Final

from e00799_settings import (
    GB_799,
    Arm,
    Job,
    RunSettings,
    Stage,
    StageType,
)

EXPERIMENT_ID: Final[int] = 802
EXPERIMENT_SLUG: Final[str] = "00802-national-demand-gb-part-2b-pvlive-oracle"
REFERENCE_SLUG: Final[str] = "00799-national-demand-gb-part-2-k1-network"
"""Experiment 799's data folder: its tables, and its K1 chains, which are the reference."""

PV_COLUMNS: Final[tuple[str, ...]] = ("pv_live_generation_mw", "pv_live_load_factor")
"""The oracle's two input columns: PV_Live's generation of the row's own region in the target hour,
and that generation divided by the region's capacity."""
NESO_SOLAR_COLUMNS: Final[tuple[str, ...]] = ("embedded_solar_forecast_gw",)
"""NESO's embedded solar forecast of the target hour, in the rows table of experiment 799."""

ORACLE_ARM: Final[str] = "k1-o"
NESO_SOLAR_ARM: Final[str] = "k1-ns"
PLACEBO_ARM: Final[str] = "k1-op"
REFERENCE_ARM: Final[str] = "k1"
PLACEBO_SEED: Final[int] = 802
"""Seeds the day permutation of the placebo."""

ARMS_802: Final[tuple[Arm, ...]] = (
    Arm(
        name=ORACLE_ARM,
        label="K1-O (oracle: PV_Live's actual generation)",
        origin="09utc",
        kind="main",
        add_weather=PV_COLUMNS,
    ),
    Arm(
        name=NESO_SOLAR_ARM,
        label="K1-Ns (NESO's embedded solar forecast)",
        origin="09utc",
        kind="main",
        add_weather=NESO_SOLAR_COLUMNS,
    ),
    Arm(
        name=PLACEBO_ARM,
        label="K1-Op (placebo: PV_Live of another day)",
        origin="09utc",
        kind="control",
        add_weather=PV_COLUMNS,
    ),
)
"""The arms experiment 802 fits. K1 is read from experiment 799."""

PART_STOP_LINE_GPU_HOURS: Final[float] = 5.0
"""The experiment stops at this many GPU-process-hours, whatever the stages' lines sum to."""
STAGES: Final[tuple[Stage, ...]] = (
    Stage(
        name="A",
        content="K1-O, K1-Ns, and the placebo K1-Op on the 4 screen months with 3 seeds",
        chains=36,
        estimate_gpu_hours=0.4,
        estimate_gpu_hours_per_chain=0.011,
        stop_line_gpu_hours=1.0,
        starts_when="plan reviewed, code reviewed, smoke test passed, PV_Live validated",
        ready=True,
    ),
    Stage(
        name="B",
        content="K1-O and K1-Ns on the other 37 months with 3 seeds",
        chains=222,
        estimate_gpu_hours=2.5,
        estimate_gpu_hours_per_chain=0.011,
        stop_line_gpu_hours=4.0,
        starts_when="stage A passes its gate",
        ready=True,
    ),
)

SETTINGS_802: Final[RunSettings] = replace(
    GB_799,
    experiment_id=EXPERIMENT_ID,
    experiment_slug=EXPERIMENT_SLUG,
    stop_line_gpu_hours=PART_STOP_LINE_GPU_HOURS,
    control_seeds=GB_799.seeds,
    arms=ARMS_802,
)
"""Experiment 802's run settings: experiment 799's, with 802's name, arms, and stop line."""
SETTINGS_BY_NAME: Final[dict[str, RunSettings]] = {"gb": SETTINGS_802}

# The planned contrasts and the pre-registered verdict lines.
CONTRAST_COUNT: Final[int] = 3
CONTRAST_LEVEL: Final[float] = round(100 * (1 - 0.05 / CONTRAST_COUNT), 2)
"""The coverage of the planned contrasts, in percent: Bonferroni across 3 (98.33)."""
GAP_MW: Final[float] = 102.0
"""K1's gap to NESO's 09:00 UTC forecast that experiment 799 measured, in MW (752 against 650)."""
SUPPORTED_BELOW_MW: Final[float] = -51.0
"""C1 is `supported` when its upper bound is below this (half of `GAP_MW`)."""
REFUTED_ABOVE_MW: Final[float] = -20.0
"""C1 is `refuted` when its lower bound is above this (one fifth of `GAP_MW`)."""
DAYLIGHT_UTC_HOURS: Final[tuple[int, ...]] = tuple(range(8, 18))
"""The UTC hours 08:00 to 17:59 that the daylight slice and the positive control read."""
POSITIVE_CONTROL_MONTHS: Final[tuple[str, ...]] = ("2025-04", "2025-07")
"""The screen months in which the oracle must beat K1 in daylight, one by one."""
PLACEBO_AUDIT_SHARE: Final[float] = 0.05
"""A placebo that moves K1's screen MAE by more than this share stops the run for an audit."""
FAILED_CHAIN_SHARE: Final[float] = 0.05
"""More than this share of stage A's chains failing stops the run."""
SUNNY_DAY_SHARE: Final[float] = 0.1
"""The sunniest days are the top tenth of each calendar month by PV_Live's daily energy."""
SCORE_SEEDS: Final[tuple[int, ...]] = GB_799.seeds


def plan_jobs(*, settings: RunSettings, phase: StageType) -> list[Job]:
    """Return the chains of one stage, in the order the launcher starts them.

    Args:
        settings: The run settings.
        phase: `A` (the oracle, the NESO-solar arm, and the placebo on the screen months, every
            seed) or `B` (the oracle and the NESO-solar arm on the other development months).

    Returns:
        The jobs. The oracle comes first, so that the first chain measures the stage's cost.

    Raises:
        ValueError: If the phase is not `A` or `B`.
    """
    country = settings.country
    if phase == "A":
        months = list(country.screen_months)
        arms = (ORACLE_ARM, NESO_SOLAR_ARM, PLACEBO_ARM)
    elif phase == "B":
        months = [month for month in country.dev_months if month not in country.screen_months]
        arms = (ORACLE_ARM, NESO_SOLAR_ARM)
    else:
        msg = f"experiment 802 has no stage {phase!r}"
        raise ValueError(msg)
    return [
        Job(phase=phase, arm=arm, month=month, seed=seed)
        for month in months
        for seed in settings.seeds
        for arm in arms
    ]
