"""Experiment 761, post hoc: why the recalibration of M0 scored worse than M0 (CPU).

Written after the pre-registered scores were read, so every number it prints is post hoc. For each
fold and series it scores M0 and M1 five ways on the selection rows: unchanged, shift only (the
calibrator's shift without its spread factor), spread only (a spread factor fitted without a
shift), both (the pre-registered `-rc` arm), and the fold's own mean error removed (a hindsight
bound, never a forecast). It writes `scores/posthoc.parquet`.
"""

from typing import Any

import e00761_core as core
import e00761_run as run
import numpy as np
import polars as pl


def spread_only(*, q: np.ndarray, y: np.ndarray) -> float:
    """Return the spread factor that gives the 90% band the target coverage with no shift."""
    low, high = core.SPREAD_BOUNDS
    for _ in range(50):
        mid = 0.5 * (low + high)
        if core.band_coverage(q=q, y=y, spread=mid) < core.TARGET_COVERAGE:
            low = mid
        else:
            high = mid
    return 0.5 * (low + high)


def main() -> None:
    """Score the five variants of each arm per fold and series, and write the table."""
    truth = pl.read_parquet(run.SOURCE_DIR / "scores" / "truth.parquet")
    history: dict[str, list[dict[str, Any]]] = {arm: [] for arm in run.BASE_ARMS}
    records: list[dict[str, Any]] = []
    for fold in run.FOLDS:
        keys: pl.DataFrame | None = None
        for arm in run.BASE_ARMS:
            keys, stack = run.read_seed_stack(arm=arm, fold=fold)
            ctx = run.fold_context(fold=fold, keys=keys, truth=truth)
            cutoff_us = int(keys["power_fcst_init_time"].dt.epoch("us").to_numpy().min())
            plain = run.seed_average(stack=stack, deleted=run.NO_DELETION)
            for series in run.SERIES:
                mask = ctx["scored"] & (ctx["series"] == series)
                y, q = ctx["y"][mask], plain[mask]
                past_q, past_y = run.calibration_rows(
                    history=history[arm], series=series, cutoff_us=cutoff_us
                )
                full = core.fit_calibrator(q=past_q, y=past_y)
                variants = {
                    "unchanged": q,
                    "shift only": core.Calibrator(shift=full.shift, spread=1.0, rows=0).apply(q=q),
                    "both": full.apply(q=q),
                }
                if len(past_y):
                    wide = spread_only(q=past_q, y=past_y)
                    variants["spread only"] = core.Calibrator(shift=0.0, spread=wide, rows=0).apply(
                        q=q
                    )
                chosen = ctx["selection"][mask]
                bias = float(np.mean(q[chosen, core.Q50] - y[chosen]))
                variants["own mean error removed"] = q - bias
                records.extend(
                    {
                        "arm": arm, "series": series, "fold": fold, "variant": name,
                        "crps": float(core.crps13(q=v, y=y)[chosen].mean()),
                        "rows": int(chosen.sum()),
                        "mean_error": float(np.mean(v[chosen, core.Q50] - y[chosen]) * 100),
                    }
                    for name, v in variants.items()
                )  # fmt: skip
            history[arm].append({"q": plain, "ctx": ctx})
    table = pl.DataFrame(records)
    table.write_parquet(run.DATA_DIR / "scores" / "posthoc.parquet")
    pooled = (
        table.filter(pl.col("fold") != run.FOLDS[0])
        .group_by(["arm", "series", "variant"])
        .agg(
            crps=(pl.col("crps") * pl.col("rows")).sum() / pl.col("rows").sum(),
            mean_error=(pl.col("mean_error") * pl.col("rows")).sum() / pl.col("rows").sum(),
        )
        .sort(["series", "arm", "variant"])
    )
    print("row-weighted over folds 2025-12 to 2026-06 (2025-11 has no calibrator)")
    pl.Config.set_tbl_rows(40)
    print(pooled)
    for arm in run.BASE_ARMS:
        wide = (
            table.filter(pl.col("arm") == arm, pl.col("series") == run.SERIES[0])
            .pivot(on="variant", index="fold", values="mean_error")
            .sort("fold")
        )
        print(f"mean error of the median, {arm}, series 28, by fold (points of capacity)")
        print(wide)


if __name__ == "__main__":
    main()
