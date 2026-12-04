"""Write one of experiment 745's arms as a served forecast, laid out as experiment 666's file.

A served forecast is the mean of the arm's seeds' quantiles, level by level, sorted within the row.
The layout is that of `e00666_export.py`: per series, the 365 daily origins from 2025-11-01 to
2026-10-31 and the 672 half-hours from 12:00 UTC on the origin day, with `time_series_id` (Int8),
`valid_time`, `nwp_init_time`, `power_fcst_init_time`, and the 11 quantiles as Float32 MW, sorted by
series, run, and valid time.

- **Solar arms** follow experiment 742's export (`e00742_export.py`): every quantile is zero where
  the sun is not above the horizon at the half-hour's midpoint (experiment 742's `night_mask`), and
  zero where the arm's own daylight column is False, because the network makes no forecast there.
  Arm C30's daylight column is experiment 666's window rule; arm PM30's is the sun at the
  half-hour's midpoint, so its rows equal the night rule's; arm PMw10's is the window rule.
- **Wind arms** follow experiment 666's wind file, with no clamp.

`served_solar` and `served_wind` take any list of fit files, so the scorer and the gate build
served forecasts of seed subsets with the same code. The export goes to
`export/<arm>/solar.parquet` or `wind.parquet` in experiment 745's folder, with a code-hash stamp of
this script and the fit files; a rerun refuses to overwrite an export whose stamp differs.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug> OMP_NUM_THREADS=1 \
        uv run --no-sync python ml-experiments/00745-*/e00745_export.py --arm PM30 [--partial]

`--partial` is for a smoke test: it keeps the series and runs that the fit files cover, and skips
the checks that need the full year.
"""

import argparse
import os
from datetime import timedelta
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00666_export as old
import e00742_export as e742  # ty: ignore[unresolved-import]
import e00745_common as paths
import e00745_fitting as fitting
import polars as pl
from studies.pv_dataset import pv_sites, wind_sites

paths.require_attributes(
    required={
        common: ("QUANTILES", "N_ORIGINS", "RUN_TO_PUBLICATION_HOURS"),
        old: ("grid", "finish", "KEY_COLUMNS"),
        e742: ("average_seeds", "night_mask", "partial_grid", "check", "ROW_GROUP_SIZE"),
    }
)

SOLAR_KEYS: Final[list[str]] = ["time_series_id", "init_time", "time"]
WIND_KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00745_common.py",
    Path(old.__file__),
    Path(e742.__file__),
)


def seed_count(files: list[Path]) -> tuple[int, int]:
    """Return the number of seeds and of refits named in the fit files."""
    seeds = {int(p.stem.split("seed=")[1]) for p in files}
    refits = {p.stem.split("_seed=")[0] for p in files}
    return len(seeds), len(refits)


def daylight_flags(*, folder: Path, column: str) -> pl.DataFrame:
    """Return every input row's keys and its daylight flag from one folder of solar inputs."""
    return pl.concat(
        [
            pl.read_parquet(folder / f"{s}.parquet").select(
                pl.col("time_series_id").cast(pl.Int32),
                nwp_init_time="init_time",
                valid_time="time",
                daylight=column,
            )
            for s in pv_sites()["site"].to_list()
            if (folder / f"{s}.parquet").exists()
        ]
    )


def served_solar(
    *, files: list[Path], flags: pl.DataFrame, full_year: bool, n_refits: int = 4
) -> pl.DataFrame:
    """Return the served solar forecast of the fit files, laid out as `solar.parquet`.

    Args:
        files: One fit file per refit and seed; every refit must have the same seeds.
        flags: The output of `daylight_flags` for the arm's inputs.
        full_year: Build the contract's full grid; otherwise the series and runs the files cover.
        n_refits: The refits expected when `full_year` is True.

    Returns:
        The contract's columns, quantiles zero at night and where the daylight flag is False.
    """
    n_seeds, found = seed_count(files)
    mean = e742.average_seeds(
        files=files, keys=SOLAR_KEYS, n_refits=n_refits if full_year else found, n_seeds=n_seeds
    ).rename({"init_time": "nwp_init_time", "time": "valid_time"})
    mean = mean.with_columns(pl.col("time_series_id").cast(pl.Int32))
    if full_year:
        grid = old.grid(ids=pv_sites()["time_series_id"].to_list())
    else:
        grid = e742.partial_grid(
            ids=mean["time_series_id"].unique().sort().to_list(),
            runs=mean["nwp_init_time"].unique().sort().to_list(),
        )
    on = ["time_series_id", "nwp_init_time", "valid_time"]
    joined = grid.join(flags, on=on, how="left").join(mean, on=on, how="left")
    if joined["daylight"].null_count():
        msg = "a half-hour of the contract has no row in the solar inputs"
        raise ValueError(msg)
    lost = joined.filter(pl.col("daylight") & pl.col("q50").is_null()).height
    if lost:
        msg = f"{lost} daylight half-hours have no forecast"
        raise ValueError(msg)
    night = pl.Series("night", e742.night_mask(frame=joined))
    zeroed = joined.with_columns(
        pl.when(pl.col("daylight") & ~night).then(pl.col(q)).otherwise(0.0).alias(q)
        for q in common.QUANTILES
    ).drop("daylight")
    return old.finish(frame=zeroed)


def served_wind(*, files: list[Path], full_year: bool) -> pl.DataFrame:
    """Return the served wind forecast of the fit files, laid out as 666's `wind.parquet`."""
    n_seeds, found = seed_count(files)
    mean = e742.average_seeds(
        files=files, keys=WIND_KEYS, n_refits=12 if full_year else found, n_seeds=n_seeds
    )
    wide = mean.with_columns(
        pl.col("time_series_id").cast(pl.Int32),
        nwp_init_time=pl.col("power_fcst_init_time")
        - timedelta(hours=common.RUN_TO_PUBLICATION_HOURS),
    ).drop("power_fcst_init_time")
    if full_year:
        grid = old.grid(ids=wind_sites()["time_series_id"].to_list())
    else:
        grid = e742.partial_grid(
            ids=wide["time_series_id"].unique().sort().to_list(),
            runs=wide["nwp_init_time"].unique().sort().to_list(),
        )
    joined = grid.join(wide, on=["time_series_id", "nwp_init_time", "valid_time"], how="left")
    lost = joined["q50"].null_count()
    if lost:
        msg = f"{lost} wind half-hours have no forecast"
        raise ValueError(msg)
    return old.finish(frame=joined)


def arm_frame(*, arm: str, partial: bool) -> pl.DataFrame:
    """Return the served forecast of one arm from its fit files."""
    files = sorted(paths.fit_dir(arm=arm).glob("refit=*_seed=*.parquet"))
    if not files:
        msg = f"arm {arm} has no fit files in {paths.fit_dir(arm=arm)}"
        raise ValueError(msg)
    if arm in paths.WIND_ARMS:
        if not partial and seed_count(files)[0] != len(paths.WIND_SEEDS):
            msg = f"arm {arm} lacks some of its {len(paths.WIND_SEEDS)} seeds"
            raise ValueError(msg)
        return served_wind(files=files, full_year=not partial)
    spec = paths.SOLAR_ARMS[arm]  # ty: ignore[invalid-argument-type]
    if not partial and seed_count(files)[0] != len(spec.seeds):
        msg = f"arm {arm} lacks some of its {len(spec.seeds)} seeds"
        raise ValueError(msg)
    flags = daylight_flags(folder=paths.solar_inputs_dir(inputs=spec.inputs), column=spec.daylight)
    return served_solar(files=files, flags=flags, full_year=not partial)


def main() -> None:
    """Build, check, and write one arm's served forecast."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=(*paths.SOLAR_ARMS, *paths.WIND_ARMS), required=True)
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    path = paths.export_path(arm=args.arm)
    files = sorted(paths.fit_dir(arm=args.arm).glob("refit=*_seed=*.parquet"))
    stamp = paths.code_stamp(
        scripts=SCRIPTS,
        options=f"arm={args.arm} partial={args.partial}" + fitting.files_digest(files=files),
    )
    if not paths.claim(path=path, stamp=stamp):
        print(f"{path} exists with a matching stamp", flush=True)
        return
    frame = arm_frame(arm=args.arm, partial=args.partial)
    n_series = frame["time_series_id"].n_unique()
    n_origins = frame["nwp_init_time"].n_unique() if args.partial else common.N_ORIGINS
    if args.arm in paths.SOLAR_ARMS:
        e742.check(frame=frame, n_series=n_series if args.partial else 6, n_origins=n_origins)
    elif not args.partial:
        old.check(frame=frame, n_series=3, name=args.arm)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    frame.write_parquet(tmp, compression="zstd", row_group_size=e742.ROW_GROUP_SIZE)
    tmp.rename(path)
    paths.write_stamp(path=path, stamp=stamp)
    print(f"wrote {path}: {frame.height:,} rows", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
