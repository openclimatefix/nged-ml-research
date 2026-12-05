"""POST HOC analysis of experiment 755 from stored files only (series 28, primary rows).

Everything here was chosen after the results were seen, so none of it is a pre-registered test.
Run with `PYTHONPATH` holding every experiment folder (`source ml-experiments/00524*/env.sh`).

Three readouts, each on series 28 (Bicker Fen 132kV), primary rows (leads above 0 and up to 120
hours):

1. For each arm SP, SL, and SQ and each refit month, the mean of the capacity ratio `r` over that
   refit's training rows against the refit month's contrast (arm minus control, in points of
   capacity, on the 10-seed quantile average CRPS). The training origins are not stored, so they
   are approximated by one origin per day over the 730 days before the refit (the fold builder's
   window); `r` depends only on the origin's month, so the approximation moves each mean by little.
   The contrast is given on rows whose valid time is before 2026-07-01 (folds to 2026-06, the
   decision rows) and on all primary rows of all 12 folds.
2. The contrast and the mean error of the median (MW) by decile of PV_Live's load factor (PV_Live
   generation over PV_Live capacity at the valid time, taken over daylight rows) and for night rows.
3. The fitted `k_g` per arm, from each arm's `kg_log.json`.

Outputs: `<755 data>/posthoc/*.csv` and `<755 data>/posthoc/summary.txt`.
"""

import json
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import e00755_scap_common as mine
import numpy as np
import polars as pl

SERIES: Final[int] = 28
ARMS: Final[tuple[str, ...]] = ("SP", "SL", "SQ")
TRAIN_DAYS: Final[int] = 730
SELECTION_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
OUT_DIR: Final[Path] = mine.DATA_DIR / "posthoc"
N_DECILES: Final[int] = 10
Q50: Final[int] = mine.DELIVERY_COLUMNS.index("q50")
STAGES: Final[tuple[str, ...]] = ("pretrain", "step2", "finetune")
LINES: list[str] = []


def emit(*, text: str) -> None:
    """Print a line and keep it for the summary file."""
    print(text, flush=True)
    LINES.append(text)


def spearman(*, x: np.ndarray, y: np.ndarray) -> float:
    """Return the Spearman correlation (Pearson on ranks; no ties expected in these means)."""
    rx = np.argsort(np.argsort(x)).astype(float)
    ry = np.argsort(np.argsort(y)).astype(float)
    return float(np.corrcoef(rx, ry)[0, 1])


def mean_ratio(*, path: str, month: str) -> float:
    """Return the mean `r` over the approximated training origins of one refit, on series 28."""
    index = mine.SERIES_OF_PRIMARY.index(SERIES)
    knots, values = mine.load_path(name=path, series=SERIES)
    refit = datetime.fromisoformat(f"{month}-01").replace(tzinfo=UTC)
    first = refit - timedelta(days=TRAIN_DAYS)
    days = np.arange(int(first.timestamp()), int(refit.timestamp()), 86_400) * 1_000_000
    month_us = mine.month_start_us(us=days)
    numerator = mine.capacity_at(knots=knots, values=values, us=month_us)
    denominator = mine.capacity_at(knots=knots, values=values, us=np.array([refit_us(month)]))[0]
    assert index in (0, 1)
    return float((numerator / denominator).mean())


def refit_us(month: str) -> int:
    """Return the refit time of a fold in microseconds."""
    return int(datetime.fromisoformat(f"{month}-01").replace(tzinfo=UTC).timestamp()) * 1_000_000


def load_rows() -> pl.DataFrame:
    """Return the series-28 primary rows: one row per forecast, one CRPS and error per model."""
    frames = []
    for month in mine.MONTHS:
        frame = pl.read_parquet(mine.DATA_DIR / "scores" / "losses" / f"{month}.parquet").filter(
            (pl.col("time_series_id") == SERIES)
            & pl.col("primary")
            & pl.col("model").is_in(["C_avg", *(f"{a}_avg" for a in ARMS)])
        )
        frames.append(
            frame.select("power_fcst_init_time", "valid_time", "month", "model", "crps13", "err")
        )
    long = pl.concat(frames)
    keys = ["power_fcst_init_time", "valid_time", "month"]
    wide = long.pivot(on="model", index=keys, values=["crps13", "err"], aggregate_function="first")
    assert wide.null_count().sum_horizontal().item() == 0, "models hold different rows"
    return wide


def add_load_factor(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Add PV_Live's load factor and a night flag from the GSP frame, at the valid time."""
    frame = (
        pl.read_parquet(mine.inputs_dir() / "gsp_frame.parquet")
        .filter(pl.col("time_series_id") == SERIES)
        .select(
            valid_time="time",
            load_factor=pl.col("pv_generation_mw") / pl.col("pv_capacity_mwp"),
            night=pl.col("zenith_deg") >= 90,
        )
    )
    joined = rows.join(frame, on="valid_time", how="left", validate="m:1")
    missing = joined["load_factor"].is_null().sum()
    emit(text=f"rows without a PV_Live load factor (not in deciles): {missing} of {joined.height}")
    return joined


def refit_table(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return, per arm and refit month, the mean `r` and the contrast on two row sets."""
    out = []
    for arm in ARMS:
        path = mine.PATH_OF_ARM[arm]
        assert path is not None
        diff = pl.col(f"crps13_{arm}_avg") - pl.col("crps13_C_avg")
        for month in mine.MONTHS:
            part = rows.filter(pl.col("month") == month)
            selected = part.filter(pl.col("valid_time") < SELECTION_END)
            out.append(
                {
                    "arm": arm,
                    "month": month,
                    "mean_r": mean_ratio(path=path, month=month),
                    "contrast_decision_rows": selected.select(diff.mean()).item()
                    if selected.height
                    else None,
                    "rows_decision": selected.height,
                    "contrast_all_rows": part.select(diff.mean()).item(),
                    "rows_all": part.height,
                }
            )
    return pl.DataFrame(out)


def report_correlations(*, table: pl.DataFrame) -> list[dict]:
    """Print and return the Pearson and Spearman correlations per arm and row set."""
    emit(text="\n=== (i) mean r over training rows against the refit month's contrast ===")
    emit(text="mean r uses one origin per day over the 730 days before the refit (approximation).")
    results = []
    for arm in ARMS:
        for column, label in (
            ("contrast_decision_rows", "decision rows (valid < 2026-07-01; 8 folds)"),
            ("contrast_all_rows", "all primary rows (12 folds)"),
        ):
            part = table.filter((pl.col("arm") == arm) & pl.col(column).is_not_null())
            x, y = part["mean_r"].to_numpy(), part[column].to_numpy()
            pearson = float(np.corrcoef(x, y)[0, 1])
            rho = spearman(x=x, y=y)
            emit(text=f"{arm}, {label}: n {len(x)}, Pearson {pearson:+.2f}, Spearman {rho:+.2f}")
            results.append(
                {"arm": arm, "rows": label, "n": len(x), "pearson": pearson, "spearman": rho}
            )
    emit(text="\nper arm and refit month (mean r; contrast on decision rows; contrast on all rows)")
    for row in table.iter_rows(named=True):
        dec = row["contrast_decision_rows"]
        dec_text = "      n/a" if dec is None else f"{dec:+8.4f}"
        emit(
            text=f"  {row['arm']} {row['month']}: mean r {row['mean_r']:.4f}  "
            f"{dec_text}  {row['contrast_all_rows']:+8.4f}"
        )
    return results


def decile_table(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return the contrast and the mean median error (MW) by load-factor decile and night."""
    capacity = float(
        json.loads((mine.DATA_DIR / "scores" / "meta.json").read_text())["capacity_mw"][str(SERIES)]
    )
    rows = rows.filter((pl.col("valid_time") < SELECTION_END) & pl.col("load_factor").is_not_null())
    day = rows.filter(~pl.col("night"))
    edges = np.quantile(day["load_factor"].to_numpy(), np.linspace(0, 1, N_DECILES + 1))
    index = np.clip(
        np.searchsorted(edges, day["load_factor"].to_numpy(), side="right") - 1, 0, N_DECILES - 1
    )
    day = day.with_columns(group=pl.Series(index + 1).cast(pl.Int32))
    night = rows.filter(pl.col("night")).with_columns(group=pl.lit(0, dtype=pl.Int32))
    both = pl.concat([night, day.select(night.columns)])
    out = []
    for (group,), part in both.group_by("group", maintain_order=False):
        record = {
            "group": group,
            "label": "night" if group == 0 else f"day decile {group}",
            "rows": part.height,
            "load_factor_mean": part["load_factor"].mean(),
            "crps_C": part["crps13_C_avg"].mean(),
            "err_mw_C": part.select(pl.col("err_C_avg").mean()).item() / 100 * capacity,
        }
        for arm in ARMS:
            record[f"contrast_{arm}"] = (part[f"crps13_{arm}_avg"] - part["crps13_C_avg"]).mean()
            record[f"err_mw_{arm}"] = (
                part.select(pl.col(f"err_{arm}_avg").mean()).item() / 100 * capacity
            )
        out.append(record)
    return pl.DataFrame(out).sort("group")


def report_deciles(*, table: pl.DataFrame) -> None:
    """Print the decile table."""
    emit(text="\n=== (ii) contrast (points) and mean median error (MW, forecast minus reading) ===")
    emit(
        text="decision rows (valid < 2026-07-01), series 28; day deciles are of PV_Live load factor"
    )
    emit(
        text="group           rows  lf_mean | contrast SP   SL    SQ | err MW: C    SP    SL    SQ"
    )
    for r in table.iter_rows(named=True):
        emit(
            text=f"{r['label']:<14}{r['rows']:>6}  {r['load_factor_mean']:.3f}  | "
            f"{r['contrast_SP']:+7.3f}{r['contrast_SL']:+7.3f}{r['contrast_SQ']:+7.3f} | "
            f"{r['err_mw_C']:+7.2f}{r['err_mw_SP']:+7.2f}{r['err_mw_SL']:+7.2f}{r['err_mw_SQ']:+7.2f}"
        )


def kg_table() -> pl.DataFrame:
    """Return the fitted `k_g` of series 28 per arm, stage, and fit, from the kg logs."""
    index = mine.SERIES_OF_PRIMARY.index(SERIES)
    out = []
    control = mine.top_root().parent / "00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column"
    for arm in ("C", *ARMS):
        path = (
            control / "S" / "checks" / "kg_log.json"
            if arm == "C"
            else mine.arm_dir(arm=arm) / "checks" / "kg_log.json"
        )
        out.extend(
            {
                "arm": arm,
                "stage": item["stage"],
                "month": item["month"],
                "seed": item["seed"],
                "k_g": item["k_g"][index],
            }
            for item in json.loads(path.read_text())["k_g"]
        )
    return pl.DataFrame(out)


def report_kg(*, table: pl.DataFrame) -> None:
    """Print the median, minimum, and maximum `k_g` per arm and stage."""
    emit(text="\n=== (iii) fitted k_g at series 28 (C is experiment 753's arm S) ===")
    for arm in ("C", *ARMS):
        for stage in STAGES:
            part = table.filter((pl.col("arm") == arm) & (pl.col("stage") == stage))
            if part.is_empty():
                continue
            v = part["k_g"]
            emit(
                text=f"{arm} {stage}: median {v.median():.3f}, min {v.min():.3f}, "
                f"max {v.max():.3f}, n {v.len()}"
            )


def main() -> None:
    """Run the three readouts and write the tables and the summary."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    emit(text="POST HOC analysis of experiment 755, stored files only (series 28, primary rows)")
    rows = add_load_factor(rows=load_rows())
    table = refit_table(rows=rows)
    table.write_csv(OUT_DIR / "refit_ratio_vs_contrast.csv")
    pl.DataFrame(report_correlations(table=table)).write_csv(OUT_DIR / "refit_correlations.csv")
    deciles = decile_table(rows=rows)
    deciles.write_csv(OUT_DIR / "load_factor_deciles.csv")
    report_deciles(table=deciles)
    kg = kg_table()
    kg.write_csv(OUT_DIR / "kg_by_fit.csv")
    report_kg(table=kg)
    (OUT_DIR / "summary.txt").write_text("\n".join(LINES) + "\n")


if __name__ == "__main__":
    main()
