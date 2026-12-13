r"""Build the recalibrated arms of experiment 796 from experiment 795's stored quantile tables.

- **A2W** puts E0's offsets from E0's median around A2's median, row by row.
- **A2S** (and **E0R** on E0) multiplies the offsets of q01 to q40 (q60 to q99) from q50 by
  `s_lo(R, d)` (`s_hi(R, d)`), found for run R and lead-day band d from the stored forecasts and
  observed power of the 27 whole 12:00-to-12:00 UTC days that end 1 day before R's origin (origin =
  R + 12 h). The pinball loss of a stored row at a grid value does not depend on the origin, so the
  loss is computed once per row and grid value, summed by (valid day, band), and cumulated over
  days.
- **A2W-B** is A2W multiplied by experiment 795's trailing bias ratio of A2.
- **A2Wa** and **A2Wb** are A2W built from seeds 310 to 314 and from seeds 315 to 319 (the null).

    PYTHONPATH=<folders of experiments 666, 745, 788, 791, 792, 795, and 796> \
        .venv/bin/python ml-experiments/00796-*/e00796_arms.py
"""

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import e00666_common as common
import e00788_decompose as e788
import e00795_common as p795
import e00795_score as e795
import e00796_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

KEYS: Final[list[str]] = ["time_series_id", "init_time", "time"]
LEVEL_OF: Final[dict[str, float]] = {q: int(q[1:]) / 100.0 for q in common.QUANTILES}
SECONDS_PER_DAY: Final[int] = 86_400
DERIVED: Final[tuple[str, ...]] = ("A2W", "A2S", "E0R", "A2WB", "A2Wa", "A2Wb")


@dataclass
class Cubes:
    """Summed pinball loss by (valid day, band, grid value) for each side, and the row counts."""

    first_day: int
    loss: dict[str, np.ndarray]
    count: np.ndarray


def elevation_table() -> pl.DataFrame:
    """Return the sun elevation of every farm's half-hours from experiment 792's input tables."""
    return pl.concat(
        [
            pl.read_parquet(
                p795.ens_input_path(site=site),
                columns=["time_series_id", "time", "elevation_deg"],
            )
            .with_columns(pl.col("time_series_id").cast(pl.Int8))
            .unique(subset=["time_series_id", "time"])
            for site in pv_sites()["site"].to_list()
        ]
    )


def lead_band(*, lead_minutes: pl.Expr) -> pl.Expr:
    """Return the lead-day band (0 is leads 12 to 35.5 hours) of a lead in whole minutes."""
    first = int(paths.FIRST_LEAD_HOURS * 60)
    width = int(paths.BAND_HOURS * 60)
    return ((lead_minutes - first) // width).cast(pl.Int64)


def days_since_epoch(*, column: str, shift_hours: int = 0) -> pl.Expr:
    """Return the whole days from 1970-01-01 00:00 UTC to `column` minus `shift_hours`."""
    return (
        (pl.col(column) - pl.duration(hours=shift_hours)).dt.epoch("s") // SECONDS_PER_DAY
    ).cast(pl.Int64)


def daylight_rows(*, tables: list[pl.DataFrame]) -> pl.DataFrame:
    """Return the stored forecast rows with the sun at least 5 degrees up and observed power.

    Args:
        tables: A family's seed-averaged tables for the refits.

    Returns:
        The rows with `cap_mw`, `y` (observed power in points of capacity), `band`, `valid_day`
        (the 12:00-to-12:00 UTC day bin of the valid time), and `init_day`.

    Raises:
        AssertionError: If a lead lies outside the 14 bands or an observation is not finite.
    """
    capacity = pv_sites().select(
        pl.col("time_series_id").cast(pl.Int8), cap_mw="effective_capacity_mw"
    )
    observed = e788.observed_power().rename({"valid_time": "time"})
    rows = (
        pl.concat(tables)
        .join(elevation_table(), on=["time_series_id", "time"], how="inner")
        .filter(pl.col("elevation_deg") >= paths.MIN_ELEVATION_DEG)
        .join(observed, on=["time_series_id", "time"], how="inner")
        .join(capacity, on="time_series_id")
        .with_columns(
            y=100.0 * pl.col("actual"),
            band=lead_band(lead_minutes=(pl.col("time") - pl.col("init_time")).dt.total_minutes()),
            valid_day=days_since_epoch(column="time", shift_hours=12),
            init_day=days_since_epoch(column="init_time"),
        )
    )
    bands = rows["band"].to_numpy()
    assert bands.min() >= 0, "a stored forecast has a lead under 12 hours"
    assert bands.max() < paths.N_BANDS, "a stored forecast has a lead of 348 hours or more"
    assert np.isfinite(rows["y"].to_numpy()).all(), "an observation is not finite"
    return rows


def side_loss(
    *,
    rows: pl.DataFrame,
    names: tuple[str, ...],
    scale: float,
) -> np.ndarray:
    """Return each row's summed pinball loss of the quantiles `names` scaled by `scale`.

    The scaled quantile is `q50 + scale * (q - q50)`, clipped to 0 and the row's new capacity, and
    the loss is in points of the farm's effective capacity.
    """
    q50 = rows["q50"].to_numpy()[:, None]
    offsets = rows.select(names).to_numpy() - q50
    new_mw = rows["new_mw"].to_numpy()[:, None]
    cap = rows["cap_mw"].to_numpy()[:, None]
    levels = np.array([LEVEL_OF[q] for q in names])
    forecast = 100.0 * np.clip(q50 + scale * offsets, 0.0, new_mw) / cap
    error = rows["y"].to_numpy()[:, None] - forecast
    return np.maximum(levels * error, (levels - 1.0) * error).sum(axis=1)


def loss_cubes(*, rows: pl.DataFrame) -> Cubes:
    """Sum every row's pinball loss at every grid value by (valid day, band) and side."""
    valid_day = rows["valid_day"].to_numpy()
    first = int(valid_day.min())
    n_days = int(valid_day.max()) - first + 1
    group = (valid_day - first) * paths.N_BANDS + rows["band"].to_numpy()
    size = n_days * paths.N_BANDS
    count = np.bincount(group, minlength=size).reshape(n_days, paths.N_BANDS)
    loss = {}
    for side, names in (("lo", paths.LOW_QUANTILES), ("hi", paths.HIGH_QUANTILES)):
        cube = np.zeros((n_days, paths.N_BANDS, len(paths.GRID)))
        for g, scale in enumerate(paths.GRID):
            per_row = side_loss(rows=rows, names=names, scale=scale)
            cube[:, :, g] = np.bincount(group, weights=per_row, minlength=size).reshape(
                n_days, paths.N_BANDS
            )
        loss[side] = cube
    return Cubes(first_day=first, loss=loss, count=count)


def window_slice(*, cubes: Cubes, run_day: int) -> tuple[int, int]:
    """Return the half-open range of day bins in a run's window, clamped to the cubes' days."""
    n_days = cubes.count.shape[0]
    low = run_day - paths.WINDOW_FIRST_DAYS_BEFORE - cubes.first_day
    high = run_day - paths.WINDOW_LAST_DAYS_BEFORE - cubes.first_day + 1
    return min(max(low, 0), n_days), min(max(high, 0), n_days)


def factors(*, cubes: Cubes, run_days: list[int]) -> pl.DataFrame:
    """Return `s_lo`, `s_hi`, and the window row count of every (run day, band).

    A band with fewer than `MIN_WINDOW_ROWS` rows in the window gets 1.0 on both sides, and ties on
    the grid go to the smaller factor.
    """
    grid = np.array(paths.GRID)
    out: dict[str, list] = {"init_day": [], "band": [], "s_lo": [], "s_hi": [], "window_rows": []}
    for run_day in run_days:
        low, high = window_slice(cubes=cubes, run_day=run_day)
        count = cubes.count[low:high].sum(axis=0)
        best = {
            side: grid[cubes.loss[side][low:high].sum(axis=0).argmin(axis=1)]
            for side in ("lo", "hi")
        }
        for band in range(paths.N_BANDS):
            enough = count[band] >= paths.MIN_WINDOW_ROWS
            out["init_day"].append(run_day)
            out["band"].append(band)
            out["s_lo"].append(float(best["lo"][band]) if enough else 1.0)
            out["s_hi"].append(float(best["hi"][band]) if enough else 1.0)
            out["window_rows"].append(int(count[band]))
    return pl.DataFrame(out, schema_overrides={"init_day": pl.Int64, "band": pl.Int64})


def rescale(*, table: pl.DataFrame, scales: pl.DataFrame) -> pl.DataFrame:
    """Return `table` with each run's and band's offsets from q50 multiplied by its factors.

    The median and the mixture mean are unchanged, the quantiles are clipped to 0 and the row's new
    capacity, and then sorted.

    Args:
        table: A family's seed-averaged table for one refit.
        scales: The factors `s_lo` and `s_hi` of every (run day, band).

    Returns:
        The table with rescaled quantiles, the same keys, capacity, and mixture mean.

    Raises:
        ValueError: If a row has no factor, or the median changed.
    """
    joined = table.with_columns(
        init_day=days_since_epoch(column="init_time"),
        band=lead_band(lead_minutes=(pl.col("time") - pl.col("init_time")).dt.total_minutes()),
    ).join(
        scales.select("init_day", "band", "s_lo", "s_hi"),
        on=["init_day", "band"],
        how="left",
        validate="m:1",
    )
    if joined["s_lo"].null_count():
        msg = "a stored run has no scaling factor"
        raise ValueError(msg)
    q50 = joined["q50"].to_numpy()
    new_mw = joined["new_mw"].to_numpy()
    values = np.empty((joined.height, len(common.QUANTILES)))
    for i, name in enumerate(common.QUANTILES):
        if name == "q50":
            values[:, i] = q50
            continue
        factor = joined["s_lo" if name in paths.LOW_QUANTILES else "s_hi"].to_numpy()
        values[:, i] = np.clip(q50 + factor * (joined[name].to_numpy() - q50), 0.0, new_mw)
    values = np.sort(values, axis=1)
    if not np.array_equal(values[:, common.QUANTILES.index("q50")], q50):
        msg = "the median changed during rescaling"
        raise ValueError(msg)
    return joined.select(*KEYS, "new_mw", "mean_mw").with_columns(
        **{q: pl.Series(values[:, i]) for i, q in enumerate(common.QUANTILES)}
    )


def band_swap(*, base: pl.DataFrame, donor: pl.DataFrame) -> pl.DataFrame:
    """Return A2W: `base`'s median with `donor`'s offsets from its own median, row by row.

    Args:
        base: The table that keeps its median (A2's).
        donor: The table that lends its offsets from its own median (E0's).

    Returns:
        The keys, the capacity of `base`, the mixture mean `q50(base) + (mean(donor) -
        q50(donor))`, and the 11 sorted quantiles clipped to 0 and the capacity.

    Raises:
        ValueError: If the tables hold different keys or capacities.
    """
    shape = donor.select(
        *KEYS,
        pl.col("new_mw").alias("new_mw_donor"),
        pl.col("mean_mw").alias("mean_donor"),
        *[pl.col(q).alias(f"{q}_donor") for q in common.QUANTILES],
    )
    joined = base.join(shape, on=KEYS, how="inner", validate="1:1")
    if joined.height != base.height or joined.height != donor.height:
        msg = "the base and donor tables hold different rows"
        raise ValueError(msg)
    if not np.array_equal(joined["new_mw"].to_numpy(), joined["new_mw_donor"].to_numpy()):
        msg = "the base and donor tables hold different capacities"
        raise ValueError(msg)
    q50 = joined["q50"].to_numpy()
    offsets = (
        joined.select([f"{q}_donor" for q in common.QUANTILES]).to_numpy()
        - joined["q50_donor"].to_numpy()[:, None]
    )
    values = np.clip(q50[:, None] + offsets, 0.0, joined["new_mw"].to_numpy()[:, None])
    values = np.sort(values, axis=1)
    mean = q50 + joined["mean_donor"].to_numpy() - joined["q50_donor"].to_numpy()
    return joined.select(*KEYS, "new_mw").with_columns(
        mean_mw=pl.Series(mean),
        **{q: pl.Series(values[:, i]) for i, q in enumerate(common.QUANTILES)},
    )


def code_stamp() -> str:
    """Return the SHA-256 of this experiment's scripts and the sizes of experiment 795's fits."""
    digest = hashlib.sha256()
    for path in sorted(paths.CODE_DIR.glob("*.py")):
        digest.update(path.name.encode())
        digest.update(path.read_bytes())
    for family in ("E0", "A2"):
        for path in sorted((p795.FIT_DIR / family).glob("*.parquet")):
            digest.update(f"{path.name}:{path.stat().st_size}".encode())
    return digest.hexdigest()


def arm_path(*, arm: str, refit: datetime) -> Path:
    """Return the file of one derived arm's table for one refit."""
    return paths.ARM_DIR / arm / f"refit={refit:%Y-%m-%d}.parquet"


def load_arm(*, arm: str, refit: datetime) -> pl.DataFrame:
    """Read one derived arm's table, refusing a stamp that does not match the current code."""
    stamp = json.loads((paths.ARM_DIR / "stamp.json").read_text())["sha256"]
    if stamp != code_stamp():
        msg = "arms/stamp.json does not match the current code and inputs; rebuild the arms"
        raise ValueError(msg)
    return pl.read_parquet(arm_path(arm=arm, refit=refit))


def build(*, seeds: list[int]) -> dict[str, dict[datetime, pl.DataFrame]]:
    """Build every derived arm for every refit, and write the factors of A2S and E0R."""
    source = e795.ArmSource(seeds=seeds, with_e0s=False)
    refits = list(p795.REFITS)
    scales = {}
    for family, name in (("A2", "A2S"), ("E0", "E0R")):
        rows = daylight_rows(tables=list(source.tables[family].values()))
        run_days = sorted(
            {
                int(d)
                for t in source.tables[family].values()
                for d in t.select(days_since_epoch(column="init_time").alias("d"))["d"]
                .unique()
                .to_list()
            }
        )
        scales[name] = factors(cubes=loss_cubes(rows=rows), run_days=run_days)
        scales[name].write_parquet(_ensure(paths.ARM_DIR / f"factors_{name}.parquet"))
        print(f"{name}: factors for {len(run_days)} runs", flush=True)
    tables: dict[str, dict[datetime, pl.DataFrame]] = {
        "A2W": {
            r: band_swap(base=source.tables["A2"][r], donor=source.tables["E0"][r]) for r in refits
        },
        "A2S": {r: rescale(table=source.tables["A2"][r], scales=scales["A2S"]) for r in refits},
        "E0R": {r: rescale(table=source.tables["E0"][r], scales=scales["E0R"]) for r in refits},
    }
    tables["A2WB"] = {
        r: e795.corrected(table=tables["A2W"][r], ratios=source.ratios["A2B"]) for r in refits
    }
    half = len(seeds) // 2
    for name, part in (("A2Wa", seeds[:half]), ("A2Wb", seeds[half : half * 2])):
        tables[name] = {
            r: band_swap(
                base=e795.served(family="A2", refit=r, seeds=part),
                donor=e795.served(family="E0", refit=r, seeds=part),
            )
            for r in refits
            if r.date() in e795.INDEX_OF
        }
    return tables


def _ensure(path: Path) -> Path:
    """Create the parent folder of `path` and return `path`."""
    path.parent.mkdir(parents=True, exist_ok=True)
    return path


def main() -> None:
    """Build the derived arms and write them with a stamp."""
    seeds = e795.finished_seeds(families=("E0", "A2"))
    tables = build(seeds=seeds)
    for arm, per_refit in tables.items():
        for refit, table in per_refit.items():
            table.write_parquet(_ensure(arm_path(arm=arm, refit=refit)))
    stamp = {"sha256": code_stamp(), "seeds": seeds, "built_utc": f"{datetime.now(tz=UTC)}"}
    (paths.ARM_DIR / "stamp.json").write_text(json.dumps(stamp, indent=2))
    print(f"wrote arms {list(tables)} for {len(next(iter(tables.values())))} refits", flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
