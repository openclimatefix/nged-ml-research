"""Experiment 761: build the six arms from experiment 756's stored forecasts and score them (CPU).

Reads experiment 756's `seed_preds13/{M0,M1}` (5 seeds, 8 folds), `scores/losses` (the row keys of
its `M0_avg` rows) and `scores/truth.parquet` (cleaned readings). For each arm M0 and M1 it builds
the 5-seed average (the per-quantile mean over seeds, sorted) and three transforms of it: the
average itself, the seam-stitched average (`-st`), and the recalibrated average (`-rc`). The
calibrator of fold k is fitted on the plain averages and readings of earlier folds, using only rows
with a valid time before fold k's first origin. The same is done for each delete-one-seed average,
which feeds the seed jackknife.

Writes under `$DATA_PATH_INTERNAL/ml-experiments/00761-.../scores/`:

- `rows/<month>.parquet`: per-row scores of the full 5-seed arms, selection rows flagged.
- `jack/<month>.parquet`: per arm, series, and deleted seed, the sum of CRPS over selection rows.
- `calibrators.parquet`: the shift, spread factor, and row count per arm, series, and fold.
- `seam.parquet`: the seam excess per arm, series, and fold (sum over windows and window count).
- `gates.json`: the reproduction gate against experiment 756's stored scores.

Usage: `python e00761_run.py [--months 2025-11 ...]`.
"""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path
from typing import Any, Final

import e00761_core as core
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

NAME: Final[str] = "00761-gsp-msa-seam-stitching-and-recalibration"
SOURCE_NAME: Final[str] = "00756-gsp-msa-level-following-arms-part-1"
DATA_DIR: Final[Path] = Path(os.environ.get("E761_ROOT", str(ML_EXPERIMENTS_DATA_DIR / NAME)))
SOURCE_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / SOURCE_NAME
FOLDS: Final[tuple[str, ...]] = (
    "2025-11", "2025-12", "2026-01", "2026-02", "2026-03", "2026-04", "2026-05", "2026-06",
)  # fmt: skip
SERIES: Final[tuple[int, ...]] = (28, 27)
SEEDS: Final[tuple[int, ...]] = (0, 1, 2, 3, 4)
BASE_ARMS: Final[tuple[str, ...]] = ("M0", "M1")
VARIANTS: Final[tuple[str, ...]] = ("-st", "-rc")
ARMS: Final[tuple[str, ...]] = tuple(a + v for a in BASE_ARMS for v in ("", *VARIANTS))
KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
REPRODUCTION_TOLERANCE: Final[float] = 1e-4
"""The largest gap, in points of capacity, between a reproduced mean CRPS and experiment 756's."""
SEAM_TOLERANCE: Final[float] = 1e-3
ORIGIN_RELABEL: Final[timedelta] = timedelta(hours=3)
"""The shift from the stored 09:00 UTC origin to experiment 756's 12:00 UTC stamp."""
NO_DELETION: Final[int] = -1
"""The `del_seed` of the full 5-seed average."""


def read_seed_stack(*, arm: str, fold: str) -> tuple[pl.DataFrame, np.ndarray]:
    """Read one arm's 5 seeds of one fold, sorted by series, origin, and valid time.

    Args:
        arm: `M0` or `M1`.
        fold: The fold month.

    Returns:
        The row keys (sorted), and the quantiles of every seed, shape (5, rows, 13), float64.

    Raises:
        ValueError: If the seeds disagree on their keys, or a window does not hold 672 rows.
    """
    keys: pl.DataFrame | None = None
    stack = []
    for seed in SEEDS:
        frame = pl.read_parquet(SOURCE_DIR / "seed_preds13" / arm / f"{fold}_s{seed}.parquet")
        frame = frame.with_columns(
            pl.col("power_fcst_init_time") + ORIGIN_RELABEL, pl.col("time_series_id").cast(pl.Int32)
        ).sort(KEYS)
        if keys is None:
            keys = frame.select(KEYS)
        elif not keys.equals(frame.select(KEYS)):
            msg = f"{arm} {fold} seed {seed}: the keys differ from seed 0"
            raise ValueError(msg)
        stack.append(frame.select(list(core.COLUMNS)).to_numpy().astype(np.float64))
    if keys is None:
        msg = "no seed"
        raise ValueError(msg)
    counts = keys.group_by(["time_series_id", "power_fcst_init_time"]).len()["len"]
    if (counts != core.WINDOW).any():
        msg = f"{arm} {fold}: a window does not hold {core.WINDOW} rows"
        raise ValueError(msg)
    return keys, np.stack(stack)


def seed_average(*, stack: np.ndarray, deleted: int) -> np.ndarray:
    """Return the sorted per-quantile mean over the seeds, leaving out `deleted` (-1 for none)."""
    keep = [i for i, seed in enumerate(SEEDS) if seed != deleted]
    return np.sort(stack[keep].mean(axis=0), axis=1)


def windows_of(*, q: np.ndarray) -> np.ndarray:
    """Reshape sorted rows (windows x 672, 13) into (windows, 672, 13)."""
    return q.reshape(-1, core.WINDOW, q.shape[1])


def valid_minutes(*, keys: pl.DataFrame) -> np.ndarray:
    """Return the minute of the UTC day of each column of the first window."""
    first = keys.head(core.WINDOW)["valid_time"]
    return (
        first.dt.hour().cast(pl.Int64).to_numpy() * 60 + first.dt.minute().cast(pl.Int64).to_numpy()
    )


def fold_context(*, fold: str, keys: pl.DataFrame, truth: pl.DataFrame) -> dict[str, Any]:
    """Return the scored mask, the readings, and the selection flag of every row of a fold.

    The scored rows are the rows of experiment 756's `M0_avg` loss table for the fold, so that the
    row set is exactly experiment 756's.
    """
    losses = (
        pl.read_parquet(SOURCE_DIR / "scores" / "losses" / f"{fold}.parquet")
        .filter(pl.col("model") == "M0_avg")
        .select([*KEYS, "selection"])
    )
    joined = (
        keys.with_row_index("row")
        .join(losses, on=KEYS, how="left", validate="1:1")
        .join(truth, on=["time_series_id", "valid_time"], how="left", validate="m:1")
        .sort("row")
    )
    scored = joined["selection"].is_not_null().to_numpy()
    observed = joined["observed"].fill_null(float("nan")).to_numpy()
    if not scored.any() or not np.isfinite(observed[scored]).all():
        msg = f"{fold}: a scored row has no finite reading"
        raise ValueError(msg)
    return {
        "scored": scored,
        "y": observed,
        "selection": joined["selection"].fill_null(False).to_numpy(),
        "series": keys["time_series_id"].to_numpy(),
        "origin_us": keys["power_fcst_init_time"].dt.epoch("us").to_numpy(),
        "valid_us": keys["valid_time"].dt.epoch("us").to_numpy(),
    }


def calibration_rows(
    *, history: list[dict[str, Any]], series: int, cutoff_us: int
) -> tuple[np.ndarray, np.ndarray]:
    """Return the plain forecasts and readings of earlier folds that a calibrator may read.

    Args:
        history: One dict per earlier fold with `q` (rows, 13), `ctx` (see `fold_context`).
        series: The series.
        cutoff_us: The first origin of the fold being calibrated, microseconds since the epoch.

    Returns:
        The forecasts (rows, 13) and the readings, over scored rows of the series with a valid
        time before the cutoff.
    """
    qs, ys = [], []
    for past in history:
        ctx = past["ctx"]
        mask = ctx["scored"] & (ctx["series"] == series) & (ctx["valid_us"] < cutoff_us)
        qs.append(past["q"][mask])
        ys.append(ctx["y"][mask])
    if not qs:
        return np.zeros((0, len(core.COLUMNS))), np.zeros(0)
    return np.concatenate(qs), np.concatenate(ys)


def transforms(
    *,
    plain: np.ndarray,
    ctx: dict[str, Any],
    history: list[dict[str, Any]],
    cutoff_us: int,
) -> tuple[dict[str, np.ndarray], dict[int, core.Calibrator]]:
    """Return the plain, stitched, and recalibrated forecasts of one fold, and the calibrators.

    Args:
        plain: The sorted average, shape (rows, 13), all rows of the fold, ordered by key.
        ctx: The fold's context.
        history: The plain averages and contexts of earlier folds, for the calibrator.
        cutoff_us: The first origin of the fold.

    Returns:
        The three forecasts by suffix (`""`, `-st`, `-rc`), and the calibrator per series.
    """
    stitched = core.stitch(q=windows_of(q=plain)).reshape(plain.shape)
    recalibrated = plain.copy()
    calibrators: dict[int, core.Calibrator] = {}
    for series in SERIES:
        past_q, past_y = calibration_rows(history=history, series=series, cutoff_us=cutoff_us)
        calibrator = core.fit_calibrator(q=past_q, y=past_y)
        calibrators[series] = calibrator
        rows = ctx["series"] == series
        recalibrated[rows] = calibrator.apply(q=plain[rows])
    return {"": plain, "-st": stitched, "-rc": recalibrated}, calibrators


def score_arms(
    *,
    forecasts: dict[str, dict[str, np.ndarray]],
    ctx: dict[str, Any],
    keys: pl.DataFrame,
    fold: str,
) -> pl.DataFrame:
    """Return the per-row scores of every arm of a fold on its scored rows."""
    scored = ctx["scored"]
    y = ctx["y"][scored]
    sub = keys.filter(pl.Series(scored)).with_columns(
        month=pl.lit(fold), selection=pl.Series(ctx["selection"][scored])
    )
    columns: dict[str, np.ndarray] = {}
    for base, by_suffix in forecasts.items():
        for suffix, q in by_suffix.items():
            for name, values in core.row_scores(q=q[scored], y=y).items():
                columns[f"{name}__{base}{suffix}"] = values.astype(np.float32)
    columns["q50__M0"] = forecasts["M0"][""][scored, core.Q50].astype(np.float32)
    return sub.with_columns([pl.Series(name, values) for name, values in columns.items()])


def seam_rows(
    *,
    forecasts: dict[str, dict[str, np.ndarray]],
    ctx: dict[str, Any],
    minutes: np.ndarray,
    fold: str,
) -> list[dict[str, Any]]:
    """Return the seam excess (sum over windows and window count) per arm and series of a fold."""
    rows = []
    for base, by_suffix in forecasts.items():
        for suffix, q in by_suffix.items():
            for series in SERIES:
                mask = ctx["series"] == series
                median = windows_of(q=q[mask][:, core.Q50 : core.Q50 + 1])[:, :, 0] * 100
                windows = median.shape[0]
                value = core.seam_excess(median=median, valid_minute=minutes)
                rows.append(
                    {
                        "arm": f"{base}{suffix}", "time_series_id": series, "month": fold,
                        "seam_excess_sum": value * windows, "windows": windows,
                    }
                )  # fmt: skip
    return rows


def run(*, months: tuple[str, ...]) -> None:
    """Score every arm of the given folds and write the tables.

    Args:
        months: The folds to score; the calibrator reads every earlier fold of `FOLDS`.
    """
    truth = pl.read_parquet(SOURCE_DIR / "scores" / "truth.parquet")
    out = DATA_DIR / "scores"
    for sub in ("rows", "jack"):
        (out / sub).mkdir(parents=True, exist_ok=True)
    histories: dict[tuple[str, int], list[dict[str, Any]]] = {
        (arm, d): [] for arm in BASE_ARMS for d in (NO_DELETION, *SEEDS)
    }
    calibrator_rows: list[dict[str, Any]] = []
    seam: list[dict[str, Any]] = []
    for fold in FOLDS:
        stacks: dict[str, np.ndarray] = {}
        keys: pl.DataFrame | None = None
        for arm in BASE_ARMS:
            arm_keys, stacks[arm] = read_seed_stack(arm=arm, fold=fold)
            if keys is not None and not keys.equals(arm_keys):
                msg = f"{fold}: M0 and M1 have different keys"
                raise ValueError(msg)
            keys = arm_keys
        if keys is None:
            continue
        ctx = fold_context(fold=fold, keys=keys, truth=truth)
        cutoff_us = int(keys["power_fcst_init_time"].dt.epoch("us").to_numpy().min())
        minutes = valid_minutes(keys=keys)
        jack: list[dict[str, Any]] = []
        full: dict[str, dict[str, np.ndarray]] = {}
        for arm in BASE_ARMS:
            for deleted in (NO_DELETION, *SEEDS):
                plain = seed_average(stack=stacks[arm], deleted=deleted)
                by_suffix, calibrators = transforms(
                    plain=plain, ctx=ctx, history=histories[(arm, deleted)], cutoff_us=cutoff_us
                )
                histories[(arm, deleted)].append({"q": plain, "ctx": ctx})
                if deleted == NO_DELETION:
                    full[arm] = by_suffix
                    for series, cal in calibrators.items():
                        calibrator_rows.append(
                            {
                                "arm": arm, "time_series_id": series, "month": fold,
                                "shift": cal.shift, "spread": cal.spread, "rows": cal.rows,
                            }
                        )  # fmt: skip
                    continue
                for suffix, q in by_suffix.items():
                    for series in SERIES:
                        mask = ctx["scored"] & (ctx["series"] == series)
                        crps = core.crps13(q=q[mask], y=ctx["y"][mask])
                        chosen = ctx["selection"][mask]
                        jack.append(
                            {
                                "arm": f"{arm}{suffix}", "time_series_id": series, "month": fold,
                                "del_seed": deleted,
                                "selection_sum": float(crps[chosen].sum()),
                                "selection_rows": int(chosen.sum()),
                            }
                        )  # fmt: skip
        if fold in months:
            score_arms(forecasts=full, ctx=ctx, keys=keys, fold=fold).write_parquet(
                out / "rows" / f"{fold}.parquet", compression="zstd"
            )
            pl.DataFrame(jack).write_parquet(out / "jack" / f"{fold}.parquet")
            seam.extend(seam_rows(forecasts=full, ctx=ctx, minutes=minutes, fold=fold))
        print(f"{fold} done", flush=True)
    pl.DataFrame(calibrator_rows).write_parquet(out / "calibrators.parquet")
    pl.DataFrame(seam).write_parquet(out / "seam.parquet")


def reproduction_gate(*, months: tuple[str, ...]) -> dict[str, Any]:
    """Compare the reproduced M0 and M1 against experiment 756's stored scores.

    Args:
        months: The folds that were scored.

    Returns:
        The gaps in mean CRPS (points) and seam excess per arm and series, and whether both are
        within tolerance.
    """
    ours = pl.read_parquet(DATA_DIR / "scores" / "rows" / "*.parquet").filter(pl.col("selection"))
    theirs = (
        pl.read_parquet(SOURCE_DIR / "scores" / "losses" / "*.parquet")
        .filter(
            pl.col("model").is_in(["M0_avg", "M1_avg"]),
            pl.col("selection"),
            pl.col("month").is_in(list(months)),
        )
        .group_by(["model", "time_series_id"])
        .agg(crps=pl.col("crps13").mean(), rows=pl.len())
    )
    seam_theirs = (
        pl.concat(
            [pl.read_parquet(SOURCE_DIR / "scores" / "seam" / f"{m}.parquet") for m in months]
        )
        .filter(pl.col("model").is_in(["M0_avg", "M1_avg"]))
        .group_by(["model", "time_series_id"])
        .agg(seam=pl.col("seam_excess").mean())
    )
    seam_ours = (
        pl.read_parquet(DATA_DIR / "scores" / "seam.parquet")
        .filter(pl.col("arm").is_in(["M0", "M1"]))
        .group_by(["arm", "time_series_id"])
        .agg(seam=pl.col("seam_excess_sum").sum() / pl.col("windows").sum())
    )
    gaps: list[dict[str, Any]] = []
    for arm in BASE_ARMS:
        for series in SERIES:
            mine_rows = ours.filter(pl.col("time_series_id") == series)
            mine_crps = float(mine_rows[f"crps13__{arm}"].to_numpy().mean())
            ref = theirs.filter(pl.col("model") == f"{arm}_avg", pl.col("time_series_id") == series)
            ref_seam = seam_theirs.filter(
                pl.col("model") == f"{arm}_avg", pl.col("time_series_id") == series
            )["seam"][0]
            my_seam = seam_ours.filter(pl.col("arm") == arm, pl.col("time_series_id") == series)[
                "seam"
            ][0]
            gaps.append(
                {
                    "arm": arm, "series": series,
                    "crps_gap": mine_crps - float(ref["crps"][0]),
                    "rows_gap": mine_rows.height - int(ref["rows"][0]),
                    "seam_gap": float(my_seam) - float(ref_seam),
                }
            )  # fmt: skip
    ok = all(
        abs(g["crps_gap"]) < REPRODUCTION_TOLERANCE
        and g["rows_gap"] == 0
        and abs(g["seam_gap"]) < SEAM_TOLERANCE
        for g in gaps
    )
    return {"gaps": gaps, "passed": ok}


def main() -> None:
    """Run the scorer, then the reproduction gate."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", nargs="*", default=list(FOLDS))
    args = parser.parse_args()
    run(months=tuple(args.months))
    gate = reproduction_gate(months=tuple(args.months))
    (DATA_DIR / "scores" / "gates.json").write_text(json.dumps(gate, indent=1))
    print(json.dumps(gate, indent=1))
    if not gate["passed"]:
        raise SystemExit(5)


if __name__ == "__main__":
    main()
