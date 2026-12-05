"""Experiment 756: write-up readings printed from the stored outputs (CPU, read-only).

The printed report omits several numbers that the write-up quotes. This script prints them, every
one labelled, from the files under `scores/`, `readouts/`, and `loss_history/` and from the stored
forecasts. It fits nothing and writes nothing. Usage: `python e00756_prints.py`.

The readings:

1. The seam excess (per model, series, and fold) and the window-edge excess (per edge position).
2. The follow share of persistent steps by step age and of temporary moves, for M0 and M1.
3. The pass on which each stage stored its best state, and the cap hits, of every fit.
4. Climatology and the heuristic baseline on every level-shift slice, beside the arms.
5. The oracle gain of arm R and of each arm against the 748 reference and the 0.25 threshold.
6. The median absolute change of each arm's q50 forecast against M0, in points of capacity.
7. The per-month C0 to C3 differences and the leave-one-month-out ranges.
"""

import json
from pathlib import Path
from typing import Any, Final

import e00756_common as mine
import e00756_report as report
import e00756_score as score
import e00756_stored as stored
import numpy as np
import polars as pl

BASELINE_MODELS: Final[tuple[str, ...]] = ("climatology", "manual_heuristic")
SHOWN_MODELS: Final[tuple[str, ...]] = (
    *BASELINE_MODELS, "R_avg", *(f"{arm}_avg" for arm in mine.ARMS),
)  # fmt: skip
FOLLOW_ARMS: Final[tuple[str, ...]] = ("M0", "M1")
STAGES: Final[tuple[int, ...]] = (1, 2, 3)
Q50_INDEX: Final[int] = mine.DELIVERY_COLUMNS.index("q50")


def show(*, label: str, frame: pl.DataFrame | None) -> None:
    """Print a label and a frame, or say that the frame is missing."""
    print(f"\n== {label} ==")
    print("MISSING: no stored file found" if frame is None or frame.is_empty() else frame)


def seam_by_model(*, seam: pl.DataFrame) -> pl.DataFrame:
    """Return the mean seam excess (points of capacity) per series and model, and per fold."""
    return (
        seam.group_by("time_series_id", "model")
        .agg(origins=pl.len(), mean_seam_excess=pl.col("seam_excess").mean())
        .sort("time_series_id", "model")
    )


def seam_by_month(*, seam: pl.DataFrame) -> pl.DataFrame:
    """Return the mean seam excess per series, model, and calendar month of the origin."""
    return (
        seam.with_columns(month=pl.from_epoch("origin_us", time_unit="us").dt.strftime("%Y-%m"))
        .group_by("time_series_id", "model", "month")
        .agg(mean_seam_excess=pl.col("seam_excess").mean())
        .sort("time_series_id", "model", "month")
    )


def edge_by_position(*, edge: pl.DataFrame) -> pl.DataFrame:
    """Return the mean edge, neighbour change, and excess per series, model, and edge position.

    Args:
        edge: The selection rows of `scores/edge`, with `edge_end` the position of the edge in
            minutes from the origin.

    Returns:
        The means in points of capacity, and the number of rows.
    """
    return (
        edge.filter(pl.col("selection"))
        .group_by("time_series_id", "model", "edge_end")
        .agg(
            rows=pl.len(),
            mean_edge=pl.col("edge").mean(),
            mean_neighbours=pl.col("neighbours").mean(),
            mean_excess=pl.col("excess").mean(),
        )
        .sort("time_series_id", "model", "edge_end")
    )


def follow_tables(*, follow: pl.DataFrame) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the follow share of persistent steps by step age and of temporary moves.

    Args:
        follow: `readouts/follow.parquet`.

    Returns:
        The persistent table (mean over folds, seeds, and signs, per arm, series, step age, and lead
        day) and the temporary table (the same per arm, series, and lead day). Each holds the mean
        `follow_share` and the `ideal` (1 for a persistent step, 0 for a temporary move).
    """
    keep = follow.filter(pl.col("arm").is_in(FOLLOW_ARMS))
    keys = ["arm", "time_series_id", "onset_age_days", "lead_day"]
    persistent = (
        keep.filter(pl.col("kind") == "persistent")
        .group_by(keys)
        .agg(mean_follow_share=pl.col("follow_share").mean(), ideal=pl.col("ideal").first())
        .sort(keys)
    )
    temporary = (
        keep.filter(pl.col("kind") == "temporary")
        .group_by("arm", "time_series_id", "lead_day")
        .agg(mean_follow_share=pl.col("follow_share").mean(), ideal=pl.col("ideal").first())
        .sort("arm", "time_series_id", "lead_day")
    )
    return persistent, temporary


def follow_wide(*, persistent: pl.DataFrame) -> pl.DataFrame:
    """Return the persistent table with one column per step age and one row per lead day."""
    return persistent.pivot(
        on="onset_age_days",
        index=["arm", "time_series_id", "lead_day"],
        values="mean_follow_share",
    ).sort("arm", "time_series_id", "lead_day")


def read_fit_records(*, root: Path) -> pl.DataFrame:
    """Return one row per stored fit stage: arm, fold, seed, stage, passes, best pass, cap hit.

    Args:
        root: The `loss_history` folder, with one subfolder per arm.

    Returns:
        The records without the per-pass histories.
    """
    keep = ("arm", "fold", "seed", "stage", "passes", "best_pass", "cap_hit")
    rows: list[dict[str, Any]] = []
    for path in sorted(root.glob("*/*.json")):
        record = json.loads(path.read_text())
        rows.append({name: record[name] for name in keep})
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def best_pass_summary(*, records: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Return the early-stopping summaries of the fits.

    Args:
        records: The output of `read_fit_records`.

    Returns:
        `per_fit` (one row per arm, fold, and seed with the best pass of each stage), `per_stage`
        (per arm and stage: the fit count, the minimum, median, and maximum best pass, the number
        of fits that stored pass 1, and the number that hit the pass cap), and `stage3_first` (per
        arm: the fits with stage count, and how many stored pass 1 in stage 3).
    """
    per_fit = (
        records.pivot(on="stage", index=["arm", "fold", "seed"], values="best_pass")
        .rename({str(s): f"best_pass_stage{s}" for s in STAGES}, strict=False)
        .sort("arm", "fold", "seed")
    )
    per_stage = (
        records.group_by("arm", "stage")
        .agg(
            fits=pl.len(),
            min_best_pass=pl.col("best_pass").min(),
            median_best_pass=pl.col("best_pass").median(),
            max_best_pass=pl.col("best_pass").max(),
            stored_first_pass=(pl.col("best_pass") == 1).sum(),
            cap_hits=pl.col("cap_hit").sum(),
        )
        .sort("arm", "stage")
    )
    stage3 = (
        records.filter(pl.col("stage") == STAGES[-1])
        .group_by("arm")
        .agg(
            stage3_fits=pl.len(),
            stage3_stored_first_pass=(pl.col("best_pass") == 1).sum(),
            any_cap_hit_in_stage3=pl.col("cap_hit").any(),
        )
        .sort("arm")
    )
    return {"per_fit": per_fit, "per_stage": per_stage, "stage3_first": stage3}


def slice_tables(*, frame: pl.DataFrame) -> dict[str, pl.DataFrame]:
    """Return the report's table (per series and model) on each of the report's slices.

    Args:
        frame: The selection rows of the loss tables.

    Returns:
        One table per slice name of `e00756_report.SLICE_NAMES`, restricted to climatology, the
        heuristic baseline, arm R's average, and the arms' averages.
    """
    shown = frame.filter(pl.col("model").is_in(list(SHOWN_MODELS)))
    out: dict[str, pl.DataFrame] = {}
    for name, key in report.SLICE_NAMES.items():
        sub = shown if key == "all" else shown.filter(pl.col("slice") == key)
        out[name] = report.table(frame=sub, by=[])
    return out


def oracle_lines(*, oracle: pl.DataFrame) -> list[str]:
    """Return one labelled line per series and model for the oracle gain.

    Args:
        oracle: The stored `oracle` tables of every fold (all selection rows, not per slice).

    Returns:
        The lines, with the 748 reference and the 0.25 threshold in each.
    """
    lines: list[str] = []
    for series in mine.SERIES:
        reading = stored.oracle_by_model(oracle=oracle, series=series)
        for model, v in reading.items():
            lines.append(
                f"oracle gain, series {series}, {model}: {v['oracle_gain']:.4f} points"
                f" (CRPS {v['crps']:.4f}, oracle CRPS {v['oracle_crps']:.4f});"
                f" experiment 748 reference {mine.ORACLE_HEADROOM};"
                f" threshold {mine.ORACLE_SHRINK_BELOW}"
            )
    return lines


def median_abs_change(*, arm_q50: np.ndarray, control_q50: np.ndarray) -> dict[str, float]:
    """Return the median, mean, and 90th percentile of |arm - control| in points of capacity.

    Args:
        arm_q50: The arm's q50 forecast, share of capacity.
        control_q50: The control's q50 forecast on the same rows, share of capacity.

    Returns:
        The three summaries and the row count.
    """
    change = np.abs(arm_q50 - control_q50) * 100
    return {
        "rows": float(len(change)),
        "median_abs_change": float(np.median(change)),
        "mean_abs_change": float(change.mean()),
        "p90_abs_change": float(np.quantile(change, 0.9)),
    }


def q50_changes_against_m0() -> pl.DataFrame:
    """Return, per series and arm, the change of the seed-averaged q50 against M0, folds pooled.

    Returns:
        One row per series and arm M1 to M3 with `median_abs_change` and companions (points of
        capacity), on the selection rows of every fold that the scorer aligns.
    """
    truth, _capacity = score.truth_and_capacity()
    pooled: dict[tuple[int, str], list[tuple[np.ndarray, np.ndarray]]] = {}
    for month in mine.FOLDS:
        keys, quantiles, _baselines, observed, _dropped = score.load_fold(month=month, truth=truth)
        selection = (keys["valid_time"] < score.SELECTION_END_UTC).to_numpy()
        for series in mine.SERIES:
            take = (keys["time_series_id"] == series).to_numpy() & np.isfinite(observed) & selection
            base = np.sort(quantiles["M0"].mean(axis=0)[take], axis=1)[:, Q50_INDEX]
            for arm in mine.ARMS[1:]:
                other = np.sort(quantiles[arm].mean(axis=0)[take], axis=1)[:, Q50_INDEX]
                pooled.setdefault((series, arm), []).append((other, base))
    rows = []
    for (series, arm), parts in sorted(pooled.items()):
        reading = median_abs_change(
            arm_q50=np.concatenate([a for a, _ in parts]),
            control_q50=np.concatenate([b for _, b in parts]),
        )
        rows.append({"time_series_id": series, "arm": arm, **reading})
    return pl.DataFrame(rows, schema_overrides={"time_series_id": pl.Int32})


def month_differences(*, frame: pl.DataFrame, series: int) -> pl.DataFrame:
    """Return per counted contrast the per-month difference and the leave-one-month-out range.

    Each contrast is the M arm's 5-seed average minus arm R's, in points of CRPS per row.

    Args:
        frame: The selection rows of the loss tables.
        series: The series.

    Returns:
        One row per contrast (C0 to C3) and month: the month's mean difference, and that
        contrast's all-month point and the point with this month left out. Each contrast's
        `lomo_min` and `lomo_max` repeat on its rows.
    """
    rows: list[dict[str, Any]] = []
    for k, arm in enumerate(mine.ARMS):
        if not frame.filter(pl.col("model") == f"{arm}_avg").height:
            continue
        blocks = report.paired_blocks(frame=frame, a=f"{arm}_avg", b="R_avg", series=series)
        totals, counts = blocks["totals"], blocks["counts"]
        if not len(counts):
            continue
        point = float(totals.sum() / counts.sum())
        left_out = (totals.sum() - totals) / (counts.sum() - counts)
        for i, month in enumerate(blocks["months"]):
            rows.append(
                {
                    "contrast": f"C{k}", "series": series, "month": month,
                    "month_difference": float(totals[i] / counts[i]),
                    "all_months_point": point, "point_without_month": float(left_out[i]),
                    "lomo_min": float(left_out.min()), "lomo_max": float(left_out.max()),
                }
            )  # fmt: skip
    return pl.DataFrame(rows) if rows else pl.DataFrame()


def read_dir(*, folder: Path) -> pl.DataFrame | None:
    """Return the concatenation of the parquet files of a folder, or None when there are none."""
    paths = sorted(folder.glob("*.parquet"))
    return pl.concat([pl.read_parquet(p) for p in paths], how="diagonal") if paths else None


def main() -> None:  # noqa: PLR0912, PLR0915
    """Print every reading, one labelled block each."""
    pl.Config.set_tbl_rows(500)
    pl.Config.set_tbl_cols(40)
    pl.Config.set_tbl_width_chars(220)
    pl.Config.set_float_precision(4)
    root = mine.DATA_DIR
    print(f"data root: {root}")

    print("\n##### 1. seam and window-edge excess (points of capacity) #####")
    print(
        "NOTE: scores/seam holds one value per model, series, and origin, with no lead-day axis;"
        " the per-lead-day seam values are not stored."
    )
    seam = read_dir(folder=root / "scores" / "seam")
    show(
        label="1a. mean seam excess per series and model",
        frame=None if seam is None else seam_by_model(seam=seam),
    )
    show(
        label="1b. mean seam excess per series, model, and month",
        frame=None if seam is None else seam_by_month(seam=seam),
    )
    edge = read_dir(folder=root / "scores" / "edge")
    show(
        label="1c. window-edge excess per edge position (minutes from the origin), selection rows",
        frame=None if edge is None else edge_by_position(edge=edge),
    )

    print("\n##### 2. follow share (folds with a stored read-out only) #####")
    follow_path = root / "readouts" / "follow.parquet"
    if follow_path.exists():
        follow = pl.read_parquet(follow_path)
        print(
            f"folds: {sorted(follow['fold'].unique().to_list())};"
            f" seeds: {sorted(follow['seed'].unique().to_list())}"
        )
        persistent, temporary = follow_tables(follow=follow)
        show(
            label="2a. persistent steps: mean follow share, columns are step age in days (ideal 1)",
            frame=follow_wide(persistent=persistent),
        )
        show(label="2b. temporary moves: mean follow share by lead day (ideal 0)", frame=temporary)
    else:
        print("MISSING: readouts/follow.parquet")

    print("\n##### 3. early stopping #####")
    records = read_fit_records(root=root / "loss_history")
    if records.is_empty():
        print("MISSING: no loss_history files")
    else:
        print(f"MAX_PASSES (the cap): {mine.MAX_PASSES}; stored stage files: {records.height}")
        summary = best_pass_summary(records=records)
        show(
            label="3a. per arm and stage: best-pass range, fits that stored pass 1, cap hits",
            frame=summary["per_stage"],
        )
        show(
            label="3b. stage 3: fits and how many stored the first pass",
            frame=summary["stage3_first"],
        )
        print(f"total cap hits over every stage file: {int(records['cap_hit'].sum())}")
        show(label="3c. best pass of each stage, every fit", frame=summary["per_fit"])

    losses = read_dir(folder=root / "scores" / "losses")
    selected = None if losses is None else report.selection_rows(frame=losses)
    print("\n##### 4. level-shift slices: 13-level CRPS and companions (points of capacity) #####")
    if selected is None:
        print("MISSING: scores/losses")
    else:
        for name, table in slice_tables(frame=selected).items():
            show(label=f"4. slice {name}", frame=table)

    print("\n##### 5. oracle gain (all selection rows; a per-slice oracle is not stored) #####")
    oracle = stored.read_stored(kind="oracle")
    if oracle is None:
        print("MISSING: scores/stored/oracle")
    else:
        print("\n".join(oracle_lines(oracle=oracle)))

    print("\n##### 6. median absolute change of q50 against M0 (points of capacity) #####")
    try:
        show(
            label="6. |arm q50 - M0 q50| on the seed averages, all folds pooled",
            frame=q50_changes_against_m0(),
        )
    except (FileNotFoundError, score.ScoringError) as error:
        print(f"MISSING: a stored forecast could not be read: {error}")

    print("\n##### 7. per-month contrasts (M arm minus arm R, CRPS points) #####")
    if selected is None:
        print("MISSING: scores/losses")
    else:
        for series in mine.SERIES:
            show(
                label=f"7. series {series}", frame=month_differences(frame=selected, series=series)
            )


if __name__ == "__main__":
    main()
