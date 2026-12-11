"""Measure the window-edge steps of experiment 785's served solar forecasts.

The statistic is experiment 745's jump H (`e00745_kinks.knot_statistics`): a straight line through
the three half-hours before a knot, and another through the three after, evaluated at the knot;
H is the right line's value minus the left line's. The forecast is the served median: each seed's
quantiles are sorted, averaged over the seeds, and set to zero on the half-hours that the network
does not forecast (night). A knot is kept when the sun is above the horizon 90 minutes before and
after it, as experiment 745 does. The ECMWF ENS stamps are 3 hours apart up to 144 hours after the
00 UTC run and 6 hours apart after; a knot is an edge at clock times that are multiples of the
stamp spacing in its regime and a control at the clock times that are neither an edge, a window
midpoint, nor 30 minutes before one. The excess `R = sign(d) sqrt(|d|)`, where `d` is the mean of
`H^2` at edges minus the mean at controls, is in points of the refit's capacity scale.

    PYTHONPATH=<the experiments' folders> uv run --no-sync python e00785_steps.py --set release
"""

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00745_kinks as kinks  # ty: ignore[import-not-found]
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites
from studies.sources import ML_EXPERIMENTS_DATA_DIR

EXPERIMENT_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00785-solar-release-refit-2026-12"
RUN_DIR: Final[Path] = EXPERIMENT_DIR / "runs" / f"torch-{os.environ['E00785_TORCH']}"
"""The folder of the run made with one torch version: `repro`, `release`, and `charts`."""
OLD_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00745-ens-interpolation-fast-path-for-shipping-models"
)
SEEDS: Final[tuple[int, ...]] = tuple(range(100, 120))
SCORED_BEFORE: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
LEVELS: Final[tuple[str, ...]] = ("q05", "q50", "q95")
SETS: Final[dict[str, tuple[Path, Path, str]]] = {
    "release": (RUN_DIR / "release", RUN_DIR / "release", "2026-12-01"),
    "reproduction": (RUN_DIR / "repro", RUN_DIR / "repro", "2026-05-01"),
    "pm30_stored": (OLD_DIR, RUN_DIR / "repro", "2026-05-01"),
}
"""Set name to the data folder of its fits, the folder of the inputs, and the refit date."""


def served_frame(*, set_name: str) -> pl.DataFrame:
    """Return the served levels per farm, run, and half-hour, with night rows at zero.

    Args:
        set_name: A key of `SETS`.

    Returns:
        Rows with `time_series_id`, `init_time`, `valid_time`, `daylight`, and `new_mw`, and the
        three served levels in points of the capacity scale.
    """
    fits_root, inputs_root, refit_text = SETS[set_name]
    refit = datetime.fromisoformat(refit_text).replace(tzinfo=UTC)
    pieces = []
    for site in pv_sites()["site"].to_list():
        grid = (
            pl.scan_parquet(inputs_root / "solar_inputs" / "PM" / f"{site}.parquet")
            if (inputs_root / "solar_inputs" / "PM" / f"{site}.parquet").exists()
            else pl.scan_parquet(OLD_DIR / "solar_inputs" / "PM" / f"{site}.parquet")
        )
        grid = (
            grid.filter(pl.col("init_time") >= refit)
            .select("series", "time_series_id", "init_time", "time", "daylight")
            .collect()
        )
        fits = [
            pl.read_parquet(
                fits_root / "fits" / "PM30" / f"refit={refit:%Y-%m-%d}_seed={s}.parquet"
            )
            .filter(pl.col("series") == site)
            .sort("init_time", "time")
            for s in SEEDS
        ]
        keys = fits[0].select("init_time", "time", "new_mw")
        cube = np.stack([np.sort(f.select(common.QUANTILES).to_numpy(), axis=1) for f in fits])
        mean = cube.mean(axis=0)
        served = keys.with_columns(
            **{
                level: pl.Series(100.0 * mean[:, common.QUANTILES.index(level)] / keys["new_mw"])
                for level in LEVELS
            }
        )
        pieces.append(
            grid.join(served, on=["init_time", "time"], how="left").with_columns(
                pl.col(*LEVELS).fill_null(0.0)
            )
        )
    frame = pl.concat(pieces).rename({"time": "valid_time"})
    if set_name == "release":
        return frame
    return frame.filter(pl.col("valid_time") < SCORED_BEFORE)


def summarise(*, frame: pl.DataFrame, level: str) -> list[dict[str, object]]:
    """Return per regime the mean `|H|` at edges and controls and the excess R at edges."""
    knots = kinks.knot_statistics(
        frame=frame.select("time_series_id", "init_time", "valid_time", level),
        by=["time_series_id", "init_time"],
        values={level: ""},
    )
    knots = knots.filter(kinks.sun_up_both_sides(knots=knots))
    lead = (pl.col("valid_time") - pl.col("init_time")).dt.total_minutes()
    clock = pl.col("valid_time").dt.hour().cast(pl.Int32) * 60 + pl.col("valid_time").dt.minute()
    knots = knots.with_columns(
        regime=pl.when(lead + 90 <= 144 * 60)
        .then(pl.lit("3h"))
        .when(lead - 90 >= 144 * 60)
        .then(pl.lit("6h"))
        .otherwise(pl.lit("straddles")),
        clock=clock,
    ).filter(pl.col("regime") != "straddles")
    rows = []
    for regime in ("3h", "6h"):
        part = knots.filter(pl.col("regime") == regime).with_columns(
            klass=kinks.knot_class(minute=pl.col("clock"), step_minutes=kinks.step_of(regime))
        )
        edge = part.filter(pl.col("klass") == "edge")
        control = part.filter(pl.col("klass") == "control")
        d = float(edge["H2"].mean()) - float(control["H2"].mean())  # ty: ignore[invalid-argument-type]
        rows.append(
            {
                "level": level,
                "regime": regime,
                "edge_knots": edge.height,
                "control_knots": control.height,
                "mean_abs_H_edge": float(edge["Habs"].mean()),  # ty: ignore[invalid-argument-type]
                "mean_abs_H_control": float(control["Habs"].mean()),  # ty: ignore[invalid-argument-type]
                "R_edge_excess": float(np.sign(d) * np.sqrt(abs(d))),
            }
        )
    return rows


def main() -> None:
    """Print and store the step measurements of one set of fits."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=tuple(SETS), required=True)
    args = parser.parse_args()
    frame = served_frame(set_name=args.set)
    result = [row for level in LEVELS for row in summarise(frame=frame, level=level)]
    for row in result:
        print(json.dumps(row), flush=True)
    target = (SETS[args.set][1]) / f"steps_{args.set}.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.rename(target)


if __name__ == "__main__":
    main()
