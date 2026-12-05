"""Experiment 761: the counted contrasts K1 and K2, the reported readings, and the verdict (CPU).

Reads `scores/` (written by `e00761_run.py`) and prints the report; writes `scores/verdict.json`.

A contrast is the mean CRPS of an arm minus a control's, over experiment 756's selection rows of a
series, with the interval of experiment 756: the point plus or minus `Z_COUNTED` times the square
root of the fold-block bootstrap data variance (8 fold blocks) plus the delete-one-seed jackknife
variance. K1 (M1 minus M0-rc) compares different fits, so the jackknife variances of the two sides
add. K2 (M0-st minus M0) compares transforms of the same fits, so the jackknife is taken on the
difference.
"""

import json
import math
from pathlib import Path
from typing import Any, Final

import e00761_run as run
import numpy as np
import polars as pl

Z_COUNTED: Final[float] = 2.2414
"""The normal quantile of a 97.5% two-sided interval (a Bonferroni correction over 2 contrasts)."""
N_BOOT: Final[int] = 20_000
BOOTSTRAP_SEED: Final[int] = 20261205
K1_CALIBRATION_FLOOR: Final[float] = -0.05
K2_MARGIN: Final[float] = 0.05
SEAM_TARGET: Final[float] = 0.2
FIRST_FOLD: Final[str] = run.FOLDS[0]
SERIES_28: Final[int] = 28


def scores_dir() -> Path:
    """Return the folder of the scorer's output."""
    return run.DATA_DIR / "scores"


def read_rows() -> pl.DataFrame:
    """Return the selection rows of every fold, one column per score and arm."""
    return pl.read_parquet(scores_dir() / "rows" / "*.parquet").filter(pl.col("selection"))


def read_jack() -> pl.DataFrame:
    """Return the jackknife sums of every fold."""
    return pl.read_parquet(scores_dir() / "jack" / "*.parquet")


def jackknife_variance(*, thetas: np.ndarray) -> float:
    """Return the delete-one jackknife variance of a statistic from its leave-one-out values."""
    n = len(thetas)
    return float((n - 1) / n * ((thetas - thetas.mean()) ** 2).sum())


def seed_thetas(*, jack: pl.DataFrame, arm: str, series: int, folds: list[str]) -> np.ndarray:
    """Return the mean CRPS of an arm with each seed deleted, over the given folds."""
    frame = (
        jack.filter(
            pl.col("arm") == arm, pl.col("time_series_id") == series, pl.col("month").is_in(folds)
        )
        .group_by("del_seed")
        .agg(pl.col("selection_sum").sum(), pl.col("selection_rows").sum())
        .sort("del_seed")
    )
    return (frame["selection_sum"] / frame["selection_rows"]).to_numpy()


def block_se(*, totals: np.ndarray, counts: np.ndarray) -> float:
    """Return the fold-block bootstrap standard error of the mean per row."""
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    drawn = generator.integers(0, len(counts), size=(N_BOOT, len(counts)))
    return float((totals[drawn].sum(axis=1) / counts[drawn].sum(axis=1)).std(ddof=1))


def contrast(
    *,
    rows: pl.DataFrame,
    jack: pl.DataFrame,
    arm: str,
    control: str,
    series: int,
    paired: bool,
    skip_first_fold: bool = False,
) -> dict[str, Any]:
    """Return the contrast of an arm against a control, with its interval.

    Args:
        rows: The selection rows.
        jack: The jackknife sums.
        arm: The arm, for example `M1`.
        control: The control, for example `M0-rc`.
        series: The series.
        paired: Whether the two arms are transforms of the same fits (K2).
        skip_first_fold: Drop fold 2025-11, which has no calibrator.

    Returns:
        The point, the standard errors, and the 97.5% interval.
    """
    folds = [f for f in run.FOLDS if not (skip_first_fold and f == FIRST_FOLD)]
    sub = rows.filter(pl.col("time_series_id") == series, pl.col("month").is_in(folds))
    per_row = sub.select(
        month=pl.col("month"),
        diff=pl.col(f"crps13__{arm}").cast(pl.Float64)
        - pl.col(f"crps13__{control}").cast(pl.Float64),
    )
    blocks = per_row.group_by("month").agg(total=pl.col("diff").sum(), count=pl.len()).sort("month")
    totals, counts = blocks["total"].to_numpy(), blocks["count"].to_numpy()
    point = float(totals.sum() / counts.sum())
    se_data = block_se(totals=totals, counts=counts)
    a = seed_thetas(jack=jack, arm=arm, series=series, folds=folds)
    b = seed_thetas(jack=jack, arm=control, series=series, folds=folds)
    seed_variance = (
        jackknife_variance(thetas=a - b)
        if paired
        else (jackknife_variance(thetas=a) + jackknife_variance(thetas=b))
    )
    half = Z_COUNTED * math.sqrt(se_data**2 + seed_variance)
    return {
        "arm": arm, "control": control, "series": series, "rows": int(counts.sum()),
        "n_blocks": len(counts), "point": point, "se_data": se_data,
        "se_seed": math.sqrt(seed_variance), "half_width": half,
        "lower": point - half, "upper": point + half,
        "by_fold": dict(zip(blocks["month"].to_list(), (totals / counts).tolist(), strict=True)),
    }  # fmt: skip


def k1_reading(*, k1: dict[str, Any]) -> str:
    """Return the plan's reading of K1."""
    if k1["lower"] <= 0 <= k1["upper"] and k1["point"] > K1_CALIBRATION_FLOOR:
        return "M1's gain is calibration"
    if k1["upper"] < 0:
        return "M1 keeps a gain"
    return "not decided"


def verdict_row(
    *, gates_ok: bool, k1: dict[str, Any], k2: dict[str, Any], seam_ok: bool
) -> tuple[int, str, dict[str, bool]]:
    """Return the verdict row and word of the plan, first match.

    Args:
        gates_ok: Whether the reproduction gate and the leakage tests passed.
        k1: The contrast K1 at series 28.
        k2: The contrast K2 at series 28.
        seam_ok: Whether the stitched seam excess of M0-st and M1-st is below the target at both
            series.

    Returns:
        The row, its word, and the two claims.
    """
    claim_a = k2["upper"] < K2_MARGIN and seam_ok
    claim_b = k1_reading(k1=k1) == "M1's gain is calibration"
    claims = {
        "a_stitching_costs_nothing_and_removes_the_seam": claim_a,
        "b_gain_is_calibration": claim_b,
    }
    if not gates_ok:
        return 1, "invalid", claims
    if claim_a and claim_b:
        return 2, "supported", claims
    if claim_a or claim_b:
        return 3, "partly supported", claims
    if k1_reading(k1=k1) == "M1 keeps a gain" or (k2["lower"] > 0 and k2["upper"] >= K2_MARGIN):
        return 4, "not supported", claims
    return 5, "inconclusive", claims


def arm_table(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return the per-arm, per-series means of the scores (selection rows)."""
    parts = []
    for arm in run.ARMS:
        parts.append(  # noqa: PERF401
            rows.group_by("time_series_id")
            .agg(
                crps=pl.col(f"crps13__{arm}").mean(),
                mae=pl.col(f"abs_err__{arm}").mean(),
                mean_err=pl.col(f"err__{arm}").mean(),
                in90=pl.col(f"in90__{arm}").mean(),
                below_q01=pl.col(f"below_q01__{arm}").mean(),
                below_q05=pl.col(f"below_q05__{arm}").mean(),
                above_q95=pl.col(f"above_q95__{arm}").mean(),
                above_q99=pl.col(f"above_q99__{arm}").mean(),
                pinball_q01=pl.col(f"pinball_q01__{arm}").mean(),
                pinball_q05=pl.col(f"pinball_q05__{arm}").mean(),
                pinball_q95=pl.col(f"pinball_q95__{arm}").mean(),
                pinball_q99=pl.col(f"pinball_q99__{arm}").mean(),
            )
            .with_columns(arm=pl.lit(arm))
        )
    return pl.concat(parts).sort(["time_series_id", "arm"])


def seam_table() -> pl.DataFrame:
    """Return the seam excess per arm and series, averaged over all windows of all folds."""
    return (
        pl.read_parquet(scores_dir() / "seam.parquet")
        .group_by(["arm", "time_series_id"])
        .agg(seam_excess=pl.col("seam_excess_sum").sum() / pl.col("windows").sum())
        .sort(["time_series_id", "arm"])
    )


def loss_gap_table() -> pl.DataFrame:
    """Return experiment 756's training minus validation loss at the best pass per arm and stage."""
    records = []
    for arm in run.BASE_ARMS:
        for path in sorted((run.SOURCE_DIR / "loss_history" / arm).glob("*.json")):
            data = json.loads(path.read_text())
            best = data["best_pass"] - 1
            if not data["val_history"] or not 0 <= best < len(data["train_history"]):
                continue
            records.append(
                {
                    "arm": arm, "stage": data["stage"],
                    "train": data["train_history"][best], "val": data["val_history"][best],
                }
            )  # fmt: skip
    return (
        pl.DataFrame(records)
        .with_columns(gap=pl.col("train") - pl.col("val"))
        .group_by(["arm", "stage"])
        .agg(
            fits=pl.len(),
            train=pl.col("train").mean(),
            val=pl.col("val").mean(),
            gap=pl.col("gap").mean(),
        )
        .sort(["arm", "stage"])
    )


def report() -> int:
    """Print every reading and write `verdict.json`; return the exit code."""
    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(-1)
    pl.Config.set_tbl_width_chars(250)
    rows, jack = read_rows(), read_jack()
    gates = json.loads((scores_dir() / "gates.json").read_text())
    seam = seam_table()
    seam_ok = bool(
        np.abs(seam.filter(pl.col("arm").is_in(["M0-st", "M1-st"]))["seam_excess"].to_numpy()).max()
        < SEAM_TARGET
    )
    pairs = {
        "K1": ("M1", "M0-rc", False),
        "K2": ("M0-st", "M0", True),
        "M1rc_minus_M0rc": ("M1-rc", "M0-rc", False),
        "M1st_minus_M1": ("M1-st", "M1", True),
        "M1_minus_M0": ("M1", "M0", False),
    }
    results: dict[str, dict[str, Any]] = {}
    for name, (arm, control, paired) in pairs.items():
        for series in run.SERIES:
            for skip in (False, True):
                key = f"{name}_{series}" + ("_no_first_fold" if skip else "")
                results[key] = contrast(
                    rows=rows, jack=jack, arm=arm, control=control, series=series,
                    paired=paired, skip_first_fold=skip,
                )  # fmt: skip
    k1, k2 = results[f"K1_{SERIES_28}"], results[f"K2_{SERIES_28}"]
    row, word, claims = verdict_row(gates_ok=gates["passed"], k1=k1, k2=k2, seam_ok=seam_ok)
    print(json.dumps(results, indent=1))
    print(seam)
    print(arm_table(rows=rows))
    print(loss_gap_table())
    print(f"K1 reading: {k1_reading(k1=k1)}")
    print(f"verdict row {row}: {word}; claims {claims}")
    verdict = {
        "row": row, "verdict": word, "claims": claims, "contrasts": results,
        "k1_reading": k1_reading(k1=k1), "seam_ok": seam_ok,
        "e15_runs_m1_arms": k1["point"] < K1_CALIBRATION_FLOOR,
    }  # fmt: skip
    (scores_dir() / "verdict.json").write_text(json.dumps(verdict, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(report())
