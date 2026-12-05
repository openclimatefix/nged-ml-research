"""Check experiment 765's SW-R and SW-P shortwave on real ENS runs, before any fit.

Three checks on one farm and a slice of 00 UTC runs, printed as numbers and never gating a fit:

1. **SW-P identity.** Experiment 744's `shortwave_production`, called through `e00765_sw_r`, is
   compared with the `ghi_mean` and `ghi_sd` that experiment 745's arm PM stored (production's
   `_resample_radiation`) on every daylight row of the slice. A difference above `TOLERANCE` (in
   W/m2) is reported, with the largest difference.
2. **SW-R keeps the window means.** For every daylight window (clear-sky mean at or above
   production's floor) and member, the mean of the half-hours is compared with the native mean.
   The script prints the share within 1e-3 relative, and the count and the energy of the windows
   that are not restored, with the reason (a zero current mean against a positive native mean, or
   the iteration cap).
3. **Origin-time test.** SW-R of one run, computed alone, equals SW-R of the same run computed
   among other runs whose native shortwave is multiplied by 1.7, so no input of a run reads
   another run.

    ```bash
    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=<the 00666, 00742, 00743, 00744, 00745, and 00765 folders, colon-separated> \
        .venv/bin/python ml-experiments/00765-*/e00765_input_check.py [--site F] \
        [--init-from 2025-07-01 --init-to 2025-07-14]
    ```
"""

import argparse
import os
from datetime import UTC, datetime
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00666_solar_inputs as old
import e00744_interp as interp  # ty: ignore[unresolved-import]
import e00745_solar_inputs as e745  # ty: ignore[unresolved-import]
import e00765_common as paths
import e00765_sw_r as sw
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

TOLERANCE: Final[float] = 1e-3
"""Largest W/m2 difference between SW-P rebuilt and production's shortwave that counts as equal."""
RESTORED: Final[float] = 1e-3
"""A window's mean is restored when within this fraction of the native mean."""


def native_of(*, site: str, init_from: datetime, init_to: datetime) -> tuple[pl.DataFrame, dict]:
    """Return one farm's native ENS rows of the slice and the farm's row of `pv_sites`."""
    row = pv_sites().filter(pl.col("site") == site).row(0, named=True)
    store_cells = (
        pl.scan_delta(old.NWP_URI)
        .filter(pl.col("init_time") == common.ENS_START)
        .select("h3_index")
        .unique()
        .collect()["h3_index"]
        .to_list()
    )
    cell = old.nearest_cell(latitude=row["latitude"], longitude=row["longitude"], cells=store_cells)
    native = e745.read_native(cell=cell).filter(
        (pl.col("init_time") >= init_from) & (pl.col("init_time") <= init_to)
    )
    return native, row


def ghi_of(native: pl.DataFrame) -> tuple[pl.DataFrame, np.ndarray]:
    """Return the native stamps with an `idx` column and their shortwave, shape (stamps, 51)."""
    stamps = native.select("init_time", "valid_time").unique(maintain_order=True)
    ghi = (
        native["downward_short_wave_radiation_flux_surface"]
        .cast(pl.Float64)
        .to_numpy()
        .reshape(-1, common.MEMBERS)
    )
    return stamps.with_row_index("idx"), ghi


def check_sw_p(
    *,
    site: str,
    keys: pl.DataFrame,
    ghi: np.ndarray,
    row: dict,
    init_from: datetime,
    init_to: datetime,
) -> None:
    """Compare SW-P rebuilt with arm PM's stored shortwave mean and spread."""
    out_keys, values = sw.resample_ghi(
        method="SW-P",
        ghi_p=ghi,
        keys=keys,
        time_series_id=row["time_series_id"],
        latitude=row["latitude"],
        longitude=row["longitude"],
    )
    rebuilt = out_keys.with_columns(
        ghi_mean_p=pl.Series(values.mean(axis=1)), ghi_sd_p=pl.Series(values.std(axis=1))
    )
    stored = (
        pl.read_parquet(
            paths.solar_inputs_dir(inputs="PM") / f"{site}.parquet",
            columns=["init_time", "time", "daylight", "ghi_mean", "ghi_sd"],
        )
        .filter(
            pl.col("daylight")
            & (pl.col("init_time") >= init_from)
            & (pl.col("init_time") <= init_to)
        )
        .join(rebuilt, on=["init_time", "time"], how="left", validate="1:1")
    )
    missing = stored["ghi_mean_p"].null_count()
    d_mean = float((stored["ghi_mean"] - stored["ghi_mean_p"]).abs().max())  # ty: ignore[invalid-argument-type]
    d_sd = float((stored["ghi_sd"] - stored["ghi_sd_p"]).abs().max())  # ty: ignore[invalid-argument-type]
    verdict = "PASS" if missing == 0 and d_mean <= TOLERANCE and d_sd <= TOLERANCE else "FAIL"
    print(
        f"check 1 (SW-P identity): {stored.height:,} daylight rows, {missing} without a rebuilt "
        f"value, largest difference {d_mean:.2e} W/m2 in ghi_mean and {d_sd:.2e} in ghi_sd "
        f"(tolerance {TOLERANCE:g}): {verdict}",
        flush=True,
    )


def check_sw_r(*, keys: pl.DataFrame, ghi: np.ndarray, row: dict) -> None:
    """Report how well SW-R keeps each daylight window's mean."""
    keys = keys.with_columns(
        lead=(pl.col("valid_time") - pl.col("init_time")).dt.total_hours()
    ).filter(pl.col("lead").is_in(list(sw.e743.WINDOW_WIDTH_HOURS)))
    first = keys["init_time"].min()
    last_end = keys["valid_time"].max()
    sky = sw.e743.clear_sky_grid(
        start=first,
        end=last_end,
        time_series_id=row["time_series_id"],
        latitude=row["latitude"],
        longitude=row["longitude"],
    )
    windows = daylight = bad = zero_current = capped = 0
    energy_lost = energy_total = 0.0
    for (run,), stamps in keys.sort("init_time", "valid_time").group_by(
        "init_time", maintain_order=True
    ):
        leads = stamps["lead"].to_numpy().astype(np.int64)
        grid = interp.grid_of(stamps=sw.run_stamps(leads=leads))
        base = round((run - first).total_seconds() / 1800)
        clear = sky[base + np.round(2 * grid.ends).astype(np.int64) - 1]
        native = ghi[stamps["idx"].to_numpy()]
        frame = interp.shortwave_frame(grid=grid, clear_sky=clear)
        values, iterations = interp.shortwave_smooth_rescale(grid=grid, frame=frame, native=native)
        mean = interp.window_means(grid=grid, half_hours=values)
        usable = frame.window_clear_sky >= interp.DAYLIGHT_FLOOR_W_M2
        target = np.where(usable[:, None], native, np.nan)
        with np.errstate(invalid="ignore", divide="ignore"):
            error = np.abs(mean / target - 1.0)
        positive = usable[:, None] & (native > 0)
        not_restored = positive & ~(error <= RESTORED)
        windows += native.size
        daylight += int(positive.sum())
        bad += int(not_restored.sum())
        zero_current += int((not_restored & (mean <= 0)).sum())
        capped += (
            int((not_restored & (mean > 0)).sum()) if iterations >= interp.RESCALE_ITERATIONS else 0
        )
        width = (grid.window_end - grid.window_start)[:, None]
        energy_lost += float((np.abs(mean - native) * width)[not_restored].sum())
        energy_total += float((native * width)[positive].sum())
    print(
        f"check 2 (SW-R keeps window means): {daylight:,} daylight (window, member) pairs with a "
        f"positive native mean; {bad:,} not within {RESTORED:g} "
        f"({100 * bad / max(daylight, 1):.3f}%): "
        f"{zero_current:,} with a zero current mean, {capped:,} left by the iteration cap in a run "
        f"that hit it; shortwave energy out by {energy_lost:.3e} W h/m2 against {energy_total:.3e} "
        f"in all those windows ({100 * energy_lost / max(energy_total, 1):.4f}%)",
        flush=True,
    )


def check_origin(*, keys: pl.DataFrame, ghi: np.ndarray, row: dict) -> None:
    """Show that perturbing the other runs' native shortwave leaves one run's SW-R unchanged."""
    runs = keys["init_time"].unique().sort().to_list()
    target = runs[len(runs) // 2]
    args: dict[str, Any] = {
        "method": "SW-R",
        "time_series_id": row["time_series_id"],
        "latitude": row["latitude"],
        "longitude": row["longitude"],
    }
    alone_keys, alone = sw.resample_ghi(
        ghi_p=ghi, keys=keys.filter(pl.col("init_time") == target), **args
    )
    perturbed = np.where((keys["init_time"] == target).to_numpy()[:, None], ghi, ghi * 1.7)
    among_keys, among = sw.resample_ghi(ghi_p=perturbed, keys=keys, **args)
    joined = alone_keys.join(
        among_keys.filter(pl.col("init_time") == target),
        on=["init_time", "time"],
        how="inner",
        suffix="_among",
    )
    difference = np.abs(alone[joined["gidx"].to_numpy()] - among[joined["gidx_among"].to_numpy()])
    print(
        f"check 3 (origin time): {joined.height:,} half-hours of one run, largest difference "
        f"{difference.max():.2e} W/m2 when the other {len(runs) - 1} runs are scaled by 1.7: "
        f"{'PASS' if joined.height == alone_keys.height and difference.max() == 0 else 'FAIL'}",
        flush=True,
    )


def main() -> None:
    """Run the three checks on one farm and a slice of runs."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--site", default="F")
    parser.add_argument("--init-from", default="2025-07-01")
    parser.add_argument("--init-to", default="2025-07-14")
    args = parser.parse_args()
    init_from = datetime.fromisoformat(args.init_from).replace(tzinfo=UTC)
    init_to = datetime.fromisoformat(args.init_to).replace(tzinfo=UTC)
    native, row = native_of(site=args.site, init_from=init_from, init_to=init_to)
    keys, ghi = ghi_of(native)
    print(f"farm {args.site}, runs {args.init_from} to {args.init_to}, {keys.height:,} stamps")
    check_sw_p(site=args.site, keys=keys, ghi=ghi, row=row, init_from=init_from, init_to=init_to)
    check_sw_r(keys=keys, ghi=ghi, row=row)
    check_origin(keys=keys, ghi=ghi, row=row)


if __name__ == "__main__":
    paths.guarded_main(main)
