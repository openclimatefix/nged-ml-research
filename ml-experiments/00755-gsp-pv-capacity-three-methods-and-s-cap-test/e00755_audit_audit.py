"""Independent audit of experiment 755's headline contrasts from the raw stored predictions.

Reads, under `$DATA_PATH_INTERNAL/ml-experiments/`, the 10-seed prediction parquet files of the
control (experiment 753's arm S) and of arms SP, SL, and SQ, the observed series
`00755-*/S1/arm_R/inputs/observed.parquet`, and experiment 398's `flagged_keys.parquet`.

Writes `00755-*/audit/rows.parquet` (one row per forecast, with each arm's CRPS in points of
capacity) and `00755-*/audit/avgq.npz` (each arm's seed-averaged quantiles). The scripts
`e00755_audit_analyse.py` and `e00755_audit_bias.py` read those two files.
"""

import os
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl

DATA: Final = Path(os.environ["DATA_PATH_INTERNAL"]) / "ml-experiments"
E755 = DATA / "00755-gsp-pv-capacity-three-methods-and-s-cap-test"
E753 = DATA / "00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column"
DIRS = {
    "C": E753 / "S/arm_R/work/gsp/seed_preds13/K_LG35_B1",
    "SP": E755 / "SP/arm_R/work/gsp/seed_preds13/K_LG35_B1",
    "SL": E755 / "SL/arm_R/work/gsp/seed_preds13/K_LG35_B1",
    "SQ": E755 / "SQ/arm_R/work/gsp/seed_preds13/K_LG35_B1",
}
Q = ["q01", "q02", "q05", "q10", "q20", "q35", "q50", "q65", "q80", "q90", "q95", "q98", "q99"]
LEV = np.array([0.01, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.65, 0.8, 0.9, 0.95, 0.98, 0.99])
MONTHS = ["2025-11", "2025-12", "2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06"]
SEEDS = range(10)
CAP = {28: 170.94900512695312, 27: 384.2619934082031}
END = datetime(2026, 7, 1, tzinfo=UTC)
KEYS = ["time_series_id", "origin", "valid_time"]
AUDIT_DIR: Final[Path] = E755 / "audit"
ROWS_PATH: Final[Path] = AUDIT_DIR / "rows.parquet"
QUANTILES_PATH: Final[Path] = AUDIT_DIR / "avgq.npz"


def truth() -> pl.DataFrame:
    """Return the observed power of series 27 and 28 as a share of capacity, minus flagged rows."""
    obs = pl.read_parquet(E755 / "S1/arm_R/inputs/observed.parquet").filter(
        pl.col("time_series_id").is_in([27, 28])
    )
    flagged = pl.read_parquet(
        DATA / "00398-load-shift-event-rescore-without-flagged-zero-actuals/flagged_keys.parquet"
    ).select(
        pl.col("time_series_id").cast(pl.Int32), pl.col("valid_time").cast(obs["valid_time"].dtype)
    )
    obs = obs.join(flagged, on=["time_series_id", "valid_time"], how="anti")
    cap = pl.col("time_series_id").replace_strict(CAP, return_dtype=pl.Float64)
    return obs.filter(pl.col("power").is_not_nan()).select(
        "time_series_id", "valid_time", y=pl.col("power").cast(pl.Float64) / cap
    )


def read(arm: str, month: str, seed: int) -> pl.DataFrame:
    """Return one arm's quantiles for one refit month and seed, at leads of up to 5 days."""
    f = pl.read_parquet(DIRS[arm] / f"{month}_s{seed}.parquet")
    start = pl.col("power_fcst_init_time") + timedelta(hours=3)
    f = f.filter(
        pl.col("time_series_id").is_in([27, 28]),
        pl.col("valid_time") >= start,
        pl.col("valid_time") < start + timedelta(days=14),
        pl.col("valid_time") < END,
    ).select(
        pl.col("time_series_id").cast(pl.Int32),
        origin=start,
        valid_time=pl.col("valid_time"),
        **{q: pl.col(q).cast(pl.Float64) for q in Q},
    )
    lead = (pl.col("valid_time") - pl.col("origin")).dt.total_minutes()
    return f.filter(lead > 0, lead <= 5 * 1440)


def crps(q: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Return the mean pinball loss over the 13 levels, doubled, in points of capacity."""
    d = y[:, None] - q
    return 2 * np.maximum(LEV * d, (LEV - 1) * d).mean(axis=1) * 100


def main() -> None:
    """Score every arm, month, and seed, then write the rows and the averaged quantiles."""
    AUDIT_DIR.mkdir(parents=True, exist_ok=True)
    tr = truth()
    frames = []
    qacc: dict[str, list[np.ndarray]] = {}
    for month in MONTHS:
        base: pl.DataFrame | None = None
        per = {}
        for arm in DIRS:
            stack = []
            for seed in SEEDS:
                f = read(arm, month, seed)
                assert f.select(*KEYS).is_duplicated().sum() == 0
                f = f.join(tr, on=["time_series_id", "valid_time"], how="inner")
                if base is None:
                    base = f.select(*KEYS, "y").sort(KEYS)
                # align by join on keys, not by row order
                al = base.join(f.select(*KEYS, *Q), on=KEYS, how="left", maintain_order="left")
                assert al.height == base.height, (arm, month, seed)
                assert al[Q].null_count().sum_horizontal().item() == 0, (arm, month, seed)
                assert f.height == base.height, (arm, month, seed, f.height, base.height)
                stack.append(al.select(Q).to_numpy())
            per[arm] = np.stack(stack)
        assert base is not None
        y = base["y"].to_numpy()
        cols = {"month": [month] * base.height}
        for arm, st in per.items():
            avg = np.sort(st.mean(axis=0), axis=1)
            cols[f"{arm}_avg"] = crps(avg, y)
            cols[f"{arm}_q50"] = avg[:, 6]
            cols[f"{arm}_q05"] = avg[:, 2]
            cols[f"{arm}_q95"] = avg[:, 10]
            for s in SEEDS:
                cols[f"{arm}_s{s}"] = crps(np.sort(st[s], axis=1), y)
                rest = np.sort(np.delete(st, s, axis=0).mean(axis=0), axis=1)
                cols[f"{arm}_j{s}"] = crps(rest, y)
            qacc.setdefault(arm, []).append(avg)
        frames.append(pl.concat([base, pl.DataFrame(cols)], how="horizontal"))
        print(month, base.height, flush=True)
    df = pl.concat(frames)
    df.write_parquet(ROWS_PATH)
    # keep the averaged quantiles for the shift analysis
    qs = {arm: np.vstack(v) for arm, v in qacc.items()}
    np.savez(QUANTILES_PATH, **qs)  # ty: ignore[invalid-argument-type]


if __name__ == "__main__":
    main()
