"""Experiment 801: print the scored results as text tables, from the files the scorer wrote.

The report reads `scores/final.json`, `scores/verdict.json`, `scores/slices.parquet`,
`scores/temperature_deciles.parquet`, and `scores/regional.parquet` of the output folder, and
prints every number a write-up quotes: each system's MAE, MAPE, normalised MAE, mean error,
11-quantile score, and tail coverage; the planned contrasts with their bootstrap and t intervals;
the verdict; the nine slices the plan fixes (the whole window, summer, winter weekdays outside
bank holidays, bank holidays, 24 December to 1 January, the evening peak, the coldest tenth of days,
the sunniest tenth of summer middays, and days below 0 degrees Celsius); and the temperature-decile
table. It also prints how many chains of each arm finished and failed. It draws no chart.
"""

import argparse
import json
from pathlib import Path
from typing import Any, Final

import polars as pl
from e00799_gate import chain_dir, failure_path
from e00801_gate import add_common_arguments, gate_or_smoke
from e00801_settings import SETTINGS_BY_NAME, MsaSettings, PhaseType, plan_jobs

REPORTED_SLICES: Final[tuple[str, ...]] = (
    "all",
    "summer",
    "winter_weekdays",
    "bank_holidays",
    "christmas",
    "evening_peak",
    "coldest_tenth_of_days",
    "sunniest_tenth_of_summer_middays",
    "below_0c",
)
"""The slices the plan fixes, by experiment 799's names (`e00799_score.slice_masks`)."""
PHASES: Final[tuple[PhaseType, ...]] = ("screen", "main", "comparison")


def chain_counts(*, settings: MsaSettings, root: Path) -> dict[str, dict[str, int]]:
    """Return, per phase, how many planned chains finished, failed, or have not run.

    Args:
        settings: The run settings.
        root: The output folder.

    Returns:
        Phase mapped to `planned`, `finished`, and `failed`.
    """
    counts = {}
    for phase in PHASES:
        jobs = plan_jobs(settings=settings, phase=phase)
        finished = sum(
            (
                chain_dir(root=root, arm=job.arm, month=job.month, seed=job.seed) / "done.json"
            ).exists()
            for job in jobs
        )
        failed = sum(
            failure_path(root=root, arm=job.arm, month=job.month, seed=job.seed).exists()
            for job in jobs
        )
        counts[phase] = {"planned": len(jobs), "finished": finished, "failed": failed}
    return counts


def print_contrast_row(*, name: str, result: dict[str, Any]) -> None:
    """Print one contrast of `final.json` on one line, or say that it is pending."""
    if "pending" in result:
        print(f"{name}: pending, needs {result['pending']}")
        return
    print(
        f"{name}: {result['treatment']} - {result['reference_factor']:g} x {result['reference']} = "
        f"{result['estimate']:.1f} MW, {result['level_pct']}% bootstrap "
        f"[{result['bootstrap_lower']:.1f}, {result['bootstrap_upper']:.1f}], t "
        f"[{result['t_lower']:.1f}, {result['t_upper']:.1f}], {result['blocks']} months"
    )
    if "season_lower" in result:
        print(
            f"    sensitivities: months within season [{result['season_lower']:.1f}, "
            f"{result['season_upper']:.1f}], 3-month blocks [{result['block3_lower']:.1f}, "
            f"{result['block3_upper']:.1f}]"
        )


def reported_slices(*, slices: pl.DataFrame) -> pl.DataFrame:
    """Return the rows of the slice table that the report prints, ordered by slice and system.

    Args:
        slices: `slice_table`'s output.

    Returns:
        The rows of `REPORTED_SLICES`.

    Raises:
        ValueError: If a reported slice has no rows.
    """
    kept = slices.filter(pl.col("slice").is_in(REPORTED_SLICES))
    missing = sorted(set(REPORTED_SLICES) - set(kept["slice"].unique().to_list()))
    if missing:
        msg = f"the slice table has no rows for {missing}"
        raise ValueError(msg)
    return kept.sort("slice", "system")


def main() -> None:
    """Print the report of one output folder."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    scores = root / "scores"
    print("Chains:", json.dumps(chain_counts(settings=settings, root=root)))
    final = json.loads((scores / "final.json").read_text())
    verdict = json.loads((scores / "verdict.json").read_text())
    for name, result in final["contrasts"].items():
        print_contrast_row(name=name, result=result)
    print(
        f"Verdict: {verdict['verdict']}; attention credited by C3: {verdict['attention_credited']}"
    )
    print(f"MAEs: {json.dumps(final['maes'])}")
    slices = reported_slices(slices=pl.read_parquet(scores / "slices.parquet"))
    with pl.Config(tbl_rows=200, tbl_cols=30, tbl_width_chars=200):
        print(slices)
        print(pl.read_parquet(scores / "temperature_deciles.parquet"))
        print(pl.read_parquet(scores / "regional.parquet"))


if __name__ == "__main__":
    main()
