"""Experiment 799: score the two large controls again with seeds 0, 1, and 2 (interim).

The audit of experiment 799 found that K1's own seeds differ by up to 4.2% on the 4 screen months,
and the two controls that moved the MAE by more than 5% did so on one seed only. This script reads
the chains of K1 and of the no temperature-history and NESO embedded forecasts controls for the 4
screen months and seeds 0, 1, and 2, pairs each control seed with the same K1 seed, and prints
the MAE change of each seed, the mean change, the change by month, and the 3-seed contrast with a
95% interval from resampling ISO weeks. It imports the scoring functions of `e00799_score.py`
without editing them, and writes only to `scratch_controls_rerun/` in the experiment's data
folder, never to `scores/`.

Run with the 799 folder on `PYTHONPATH` (`e00799_paths.py` prints the whole path).
"""

import json
import os
from pathlib import Path
from typing import Final

import polars as pl
from e00799_score import contrast, gather
from e00799_settings import SECONDARY_LEVEL, SETTINGS_BY_NAME
from e00799_world import source_dir

FOLDER: Final[str] = "00799-national-demand-gb-part-2-k1-network"
SEEDS: Final[tuple[int, ...]] = (0, 1, 2)
CONTROLS: Final[tuple[str, ...]] = ("no-history", "neso-embedded")
ORIGIN: Final[str] = "09utc"
DAYLIGHT_FIRST_HOUR: Final[int] = 9
DAYLIGHT_LAST_HOUR: Final[int] = 16
"""The local hours counted as daylight: from 09:00 up to, not including, 16:00."""


def main() -> None:
    """Score the rerun and print every number the page quotes from it."""
    settings = SETTINGS_BY_NAME["gb"]
    root = Path(os.environ["DATA_PATH_INTERNAL"]) / "ml-experiments" / FOLDER
    months = list(settings.country.screen_months)
    national, _ = gather(
        settings=settings,
        root=root,
        arms_seeds={"k1": SEEDS} | dict.fromkeys(CONTROLS, SEEDS),
        months=months,
        source=source_dir(settings=settings),
        benchmark_systems=[],
    )
    out: dict[str, object] = {"months": months}
    per_seed = (
        national.group_by("system", "seed").agg(mae=pl.col("ae").mean()).sort("system", "seed")
    )
    print("MAE by arm and seed on the 4 screen months:")
    print(per_seed)
    k1 = dict(per_seed.filter(pl.col("system") == "k1").select("seed", "mae").iter_rows())
    print(f"K1 seed 2 minus seed 0: {k1[2] - k1[0]:+.1f} MW ({(k1[2] / k1[0] - 1) * 100:+.1f}%)")
    seed_noise_frame = pl.concat(
        [
            national.filter((pl.col("system") == "k1") & (pl.col("seed") == seed)).with_columns(
                system=pl.lit(name), seed=pl.lit(0)
            )
            for seed, name in ((0, "k1_seed0"), (2, "k1_seed2"))
        ]
    )
    noise = contrast(
        losses=seed_noise_frame,
        origin=ORIGIN,
        treatment="k1_seed2",
        reference="k1_seed0",
        level=SECONDARY_LEVEL,
        block="iso_week",
    )
    print(
        f"K1 seed 2 minus seed 0 (same rows): {noise['estimate']:+.1f} MW, 95% ISO-week bootstrap"
        f" {noise['bootstrap_lower']:+.1f} to {noise['bootstrap_upper']:+.1f}"
    )
    by_month = (
        national.filter(pl.col("system") == "k1")
        .group_by("month", "seed")
        .agg(mae=pl.col("ae").mean())
        .pivot(on="seed", index="month", values="mae")
        .sort("month")
    )
    print("K1 MAE by month and seed:")
    print(by_month)
    local_hour = (
        pl.col("time").dt.replace_time_zone("UTC").dt.convert_time_zone("Europe/London").dt.hour()
    )
    daylight = (local_hour >= DAYLIGHT_FIRST_HOUR) & (local_hour < DAYLIGHT_LAST_HOUR)
    for control in CONTROLS:
        mae = dict(per_seed.filter(pl.col("system") == control).select("seed", "mae").iter_rows())
        changes = {seed: mae[seed] - k1[seed] for seed in SEEDS}
        shares = {seed: mae[seed] / k1[seed] - 1 for seed in SEEDS}
        mean_change = sum(changes.values()) / len(SEEDS)
        mean_share = sum(shares.values()) / len(SEEDS)
        print(f"\n{control}:")
        for seed in SEEDS:
            print(
                f"  seed {seed}: control {mae[seed]:.1f}, K1 {k1[seed]:.1f},"
                f" change {changes[seed]:+.1f} MW ({100 * shares[seed]:+.1f}%)"
            )
        print(f"  mean over seeds: {mean_change:+.1f} MW ({100 * mean_share:+.1f}%)")
        result = contrast(
            losses=national,
            origin=ORIGIN,
            treatment=control,
            reference="k1",
            level=SECONDARY_LEVEL,
            block="iso_week",
        )
        print(
            f"  3-seed contrast {result['estimate']:+.1f} MW, 95% ISO-week bootstrap"
            f" {result['bootstrap_lower']:+.1f} to {result['bootstrap_upper']:+.1f},"
            f" t {result['t_lower']:+.1f} to {result['t_upper']:+.1f}"
        )
        monthly = (
            national.filter(pl.col("system").is_in([control, "k1"]))
            .group_by("month", "system", "seed")
            .agg(mae=pl.col("ae").mean())
            .pivot(on="system", index=["month", "seed"], values="mae")
            .with_columns(change=pl.col(control) - pl.col("k1"))
            .sort("month", "seed")
        )
        print("  change by month and seed (MW):")
        print(monthly.select("month", "seed", "change").pivot(on="seed", index="month"))
        part = (
            national.filter((pl.col("system").is_in([control, "k1"])) & (pl.col("seed") == 0))
            .with_columns(daylight=daylight)
            .group_by("month", "daylight", "system")
            .agg(mae=pl.col("ae").mean())
            .pivot(on="system", index=["month", "daylight"], values="mae")
            .with_columns(change=pl.col(control) - pl.col("k1"))
            .sort("month", "daylight")
        )
        print("  seed 0 change by month and by daylight (09:00 to 16:00 local) hours:")
        print(part.select("month", "daylight", "change"))
        out[control] = {
            "mae": mae,
            "changes_mw": changes,
            "shares": shares,
            "mean_change_mw": mean_change,
            "mean_share": mean_share,
            "contrast": result,
        }
    seconds = [
        json.loads(path.read_text())["seconds"]
        for control in CONTROLS
        for path in root.glob(f"chains/{control}/2025-*/s[12]/summary.json")
    ]
    print(f"\nrerun chains {len(seconds)}, chain time {sum(seconds) / 3600:.2f} hours")
    scratch = root / "scratch_controls_rerun"
    scratch.mkdir(exist_ok=True)
    (scratch / "controls_rerun.json").write_text(json.dumps(out, indent=1, default=str))
    print(f"\nWrote {scratch / 'controls_rerun.json'}.")


if __name__ == "__main__":
    main()
