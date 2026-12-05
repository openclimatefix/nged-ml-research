"""Experiment 756: the counted contrasts, nested readings, screen rule, and verdict (CPU).

Reads `scores/` (written by `e00756_score.py`) and prints the report. Subcommands:

- `report` (the default): prints `logs/report.txt` and writes `scores/verdict.json`.
- `screen`: reads only the four screen folds, prints the interim numbers, and exits with code 4 when
  the futility rule or the climatology bug rule fires.

The counted contrasts C0 to C3 are each the 13-level CRPS of an M arm's 5-seed quantile average
minus arm R's 10-seed average, at series 28, on valid times before 2026-07-01, with the interval of
experiment 753: the point plus or minus `Z_COUNTED` times the square root of the month-block data
variance plus the delete-one-seed jackknife variances of the two averages. The nested readings D1
to D3 are Mk minus M0 with the 97.5% quantile. Every counted reading and the screen read rows
through `selection_rows`, which raises when a row has a valid time on or after 2026-07-01. The fold
2026-10 appears only in the "report-only" section.

The verdict row comes from the pure function `verdict_row`.
"""

import argparse
import json
import math
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import e00756_common as mine
import e00756_stored as stored
import numpy as np
import polars as pl

SELECTION_END_UTC: Final[datetime] = datetime.fromisoformat(mine.SELECTION_END).replace(tzinfo=UTC)
ROW_KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time", "month"]
BOOTSTRAP_SEED: Final[int] = 20261205
MIN_SEEDS_PER_FOLD: Final[int] = 4
PAIRS_NEEDED: Final[int] = 4
SLICE_NAMES: Final[dict[str, str]] = {
    "all rows": "all",
    "outside (outside and at least 7 days after)": "outside",
    "inside (0 to 14 days after an onset)": "inside",
    "7 days after the event (14 to 21 days after an onset)": "after",
}
STOP_NO_VERDICT: Final[tuple[str, ...]] = ("timing_gate", "gpu_hours", "bug_audit")


class SelectionError(ValueError):
    """A row with a valid time on or after 2026-07-01 reached a counted reading."""


def scores_dir() -> Path:
    """Return the folder of the scorer's output."""
    return mine.DATA_DIR / "scores"


def selection_rows(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Return the rows of a loss table that may reach a counted reading.

    Args:
        frame: A per-row loss table with `valid_time` and `selection`.

    Returns:
        The rows with `selection` set.

    Raises:
        SelectionError: If a selected row has a valid time on or after 2026-07-01.
    """
    chosen = frame.filter(pl.col("selection"))
    late = chosen.filter(pl.col("valid_time") >= SELECTION_END_UTC).height
    if late:
        msg = f"{late} selected rows have a valid time on or after {mine.SELECTION_END}"
        raise SelectionError(msg)
    return chosen


def read_losses(*, months: list[str] | None = None) -> pl.DataFrame:
    """Return the selection rows of the loss tables of the given folds (default every fold)."""
    paths = sorted((scores_dir() / "losses").glob("*.parquet"))
    if months is not None:
        paths = [p for p in paths if p.stem in months]
    return selection_rows(frame=pl.concat([pl.read_parquet(p) for p in paths], how="diagonal"))


def paired_blocks(*, frame: pl.DataFrame, a: str, b: str, series: int) -> dict[str, Any]:
    """Return the per-month sums of `crps13(a) - crps13(b)` and the rows per month.

    Args:
        frame: The selection rows.
        a: The model that is subtracted from.
        b: The model that is subtracted.
        series: The series.

    Returns:
        The months, the per-month sums of the per-row difference, and the rows per month.

    Raises:
        ValueError: If the two models do not hold the same rows.
    """
    wide = (
        frame.filter(pl.col("time_series_id") == series, pl.col("model").is_in([a, b]))
        .select(*ROW_KEYS, "model", "crps13")
        .pivot(on="model", index=ROW_KEYS, values="crps13")
    )
    if wide.is_empty():
        return {"months": [], "totals": np.zeros(0), "counts": np.zeros(0)}
    if wide.select(pl.col(a).is_null().sum() + pl.col(b).is_null().sum()).item():
        msg = f"{a} and {b} hold different rows at series {series}"
        raise ValueError(msg)
    blocks = (
        wide.with_columns(difference=pl.col(a) - pl.col(b))
        .group_by("month")
        .agg(total=pl.col("difference").sum(), rows=pl.len())
        .sort("month")
    )
    return {
        "months": blocks["month"].to_list(),
        "totals": blocks["total"].to_numpy(),
        "counts": blocks["rows"].to_numpy().astype(np.float64),
    }


def block_se(*, totals: np.ndarray, counts: np.ndarray, n_resamples: int) -> float:
    """Return the month-block bootstrap standard error of the mean per row."""
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    drawn = generator.integers(0, len(counts), size=(n_resamples, len(counts)))
    resampled = totals[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    return float(resampled.std(ddof=1))


def jackknife_variance(*, model: str, series: int) -> float:
    """Return the delete-one-seed jackknife variance of a model's average CRPS (selection rows)."""
    frame = (
        pl.read_parquet(scores_dir() / "jack" / "*.parquet")
        .filter(pl.col("model") == model, pl.col("time_series_id") == series)
        .group_by("del_seed")
        .agg(pl.col("selection_sum").sum(), pl.col("selection_rows").sum())
        .sort("del_seed")
    )
    thetas = (frame["selection_sum"] / frame["selection_rows"]).to_numpy()
    n = len(thetas)
    return float((n - 1) / n * ((thetas - thetas.mean()) ** 2).sum())


def contrast(
    *, frame: pl.DataFrame, arm: str, control: str, series: int, z: float, n_boot: int
) -> dict[str, Any]:
    """Return the contrast of an arm's seed average against a control's, with its interval.

    Args:
        frame: The selection rows.
        arm: The arm (`M0` to `M3`).
        control: The control (`R` for the counted contrasts, `M0` for the nested readings).
        series: The series.
        z: The normal quantile of the interval.
        n_boot: Bootstrap resamples.

    Returns:
        The point, the standard errors, the interval, and the seed pairs below zero (seeds 0 to 4
        of the arm against the control's same-numbered seed).
    """
    blocks = paired_blocks(frame=frame, a=f"{arm}_avg", b=f"{control}_avg", series=series)
    total = float(blocks["counts"].sum())
    point = float(blocks["totals"].sum() / total)
    se_data = block_se(totals=blocks["totals"], counts=blocks["counts"], n_resamples=n_boot)
    seed_variance = jackknife_variance(model=arm, series=series) + jackknife_variance(
        model=control, series=series
    )
    half = z * math.sqrt(se_data**2 + seed_variance)
    pairs = []
    for seed in mine.SEEDS:
        pair = paired_blocks(
            frame=frame, a=f"{arm}_seed_{seed}", b=f"{control}_seed_{seed}", series=series
        )
        pairs.append(float(pair["totals"].sum() / pair["counts"].sum()))
    return {
        "arm": arm,
        "control": control,
        "series": series,
        "rows": int(total),
        "n_blocks": len(blocks["months"]),
        "point": point,
        "se_data": se_data,
        "se_seed": math.sqrt(seed_variance),
        "z": z,
        "half_width": half,
        "lower": point - half,
        "upper": point + half,
        "seed_pairs": pairs,
        "pairs_below_zero": sum(p < 0 for p in pairs),
    }


def verdict_row(  # noqa: PLR0911
    *,
    stop: str | None,
    invalid: bool,
    min_seeds: int,
    futility: bool,
    c: dict[int, dict[str, float]] | None,
    d_points: dict[int, float] | None,
) -> tuple[int, str]:
    """Return the verdict row (0 to 8) and its word, by the plan's table, first match.

    Args:
        stop: `None`, or the stop rule that fired (`timing_gate`, `gpu_hours`, or `bug_audit`).
        invalid: Whether a leakage, poison, or origin-time test failed on a scored run.
        min_seeds: The fewest seeds that any arm has on any of the 8 folds.
        futility: Whether the screen's futility rule fired.
        c: For k in 0 to 3, `lower`, `upper`, `point`, and `pairs_below_zero` of Ck (`None` when
            the contrasts were not computed).
        d_points: For k in 1 to 3, Dk's point.

    Returns:
        The row number and its word.
    """
    if stop in STOP_NO_VERDICT:
        return 0, "stopped (no verdict; the manager decides)"
    if invalid:
        return 1, "invalid"
    if min_seeds < MIN_SEEDS_PER_FOLD:
        return 2, "failed"
    if c is not None and d_points is not None:
        ks = (1, 2, 3)
        supported = any(
            c[k]["upper"] < 0
            and c[k]["point"] <= -mine.G
            and c[k]["pairs_below_zero"] >= PAIRS_NEEDED
            and d_points[k] < 0
            for k in ks
        )
        if supported:
            return 3, "supported"
        if any(c[k]["upper"] < 0 and d_points[k] < 0 for k in ks):
            return 4, "small gain"
        if c[0]["upper"] < 0 or any(c[k]["upper"] < 0 and d_points[k] >= 0 for k in ks):
            return 5, "partly supported"
        if all(c[k]["lower"] > -mine.G for k in ks):
            return 6, "refuted"
    if futility:
        return 7, "not supported"
    return 8, "inconclusive"


def screen_readings(*, frame: pl.DataFrame) -> dict[str, Any]:
    """Return the interim screen numbers at series 28 on the screen folds' selection rows."""
    sub = frame.filter(pl.col("time_series_id") == mine.SERIES[0])
    means = sub.group_by("model").agg(crps=pl.col("crps13").mean()).to_dicts()
    crps = {row["model"]: row["crps"] for row in means}
    gap = {arm: crps[f"{arm}_avg"] - crps["R_avg"] for arm in mine.ARMS}
    return {
        "crps": crps,
        "gap_to_R": gap,
        "futility": all(g >= mine.FUTILITY_MARGIN for g in gap.values()),
        "worse_than_climatology": [
            arm for arm in mine.ARMS if crps[f"{arm}_avg"] > crps["climatology"]
        ],
    }


def screen() -> int:
    """Print the screen readings and return the exit code (4 on futility or a bug audit)."""
    reading = screen_readings(frame=read_losses(months=list(mine.SCREEN_FOLDS)))
    print(json.dumps(reading, indent=1))
    if reading["worse_than_climatology"]:
        print("bug audit: an M arm scores worse than climatology; stop with no verdict")
        return mine.EXIT_CHECK_FAILED
    if reading["futility"]:
        print("futility: every M arm is at least 0.40 points above arm R; row 7")
        return mine.EXIT_CHECK_FAILED
    return mine.EXIT_DONE


def table(*, frame: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Return the mean CRPS, normalised-MAE numerator, and mean error per model and group."""
    return (
        frame.group_by(["time_series_id", "model", *by])
        .agg(
            rows=pl.len(),
            crps=pl.col("crps13").mean(),
            mae_points=pl.col("abs_err").mean(),
            mean_err_points=pl.col("err").mean(),
            below_median=(pl.col("err") > 0).mean(),
            in90=pl.col("in90").mean(),
        )
        .sort(["time_series_id", *by, "model"])
    )


def seed_sd(*, frame: pl.DataFrame, series: int) -> dict[str, float]:
    """Return the standard deviation over seeds of the per-seed CRPS, per model."""
    sub = frame.filter(pl.col("time_series_id") == series, pl.col("model").str.contains("_seed_"))
    per = sub.group_by("model").agg(crps=pl.col("crps13").mean())
    out: dict[str, float] = {}
    for name in ("R", *mine.ARMS):
        values = per.filter(pl.col("model").str.starts_with(f"{name}_seed_"))["crps"].to_numpy()
        out[name] = float(values.std(ddof=1)) if len(values) > 1 else float("nan")
    return out


def min_seeds_per_fold() -> int:
    """Return the fewest seeds that any arm holds on any counted fold, from the loss tables.

    The report-only fold (`REPORT_FOLD`) holds `REPORT_SEEDS` seeds by design, so it is excluded.
    """
    fewest = len(mine.SEEDS)
    for path in sorted((scores_dir() / "losses").glob("*.parquet")):
        if path.stem == mine.REPORT_FOLD:
            continue
        models = pl.read_parquet(path, columns=["model"])["model"].unique().to_list()
        for arm in mine.ARMS:
            fewest = min(fewest, sum(m.startswith(f"{arm}_seed_") for m in models))
    return fewest


def median_error_lines(*, frame: pl.DataFrame, series: int) -> list[str]:
    """Return, beside each counted contrast, the normalised MAE and mean error of the median.

    Args:
        frame: The selection rows.
        series: The series.

    Returns:
        One line per arm: the arm's and arm R's mean absolute error of the median and mean error of
        the median (points of capacity), and the arm's share of readings below its median.
    """
    avg = frame.filter(pl.col("time_series_id") == series, pl.col("model").str.ends_with("_avg"))
    by_model = {row["model"]: row for row in table(frame=avg, by=[]).iter_rows(named=True)}
    lines = []
    for arm in mine.ARMS:
        a, r = by_model[f"{arm}_avg"], by_model["R_avg"]
        lines.append(
            f"C{arm[1]} series {series}: MAE of the median {a['mae_points']:.3f} against arm R's"
            f" {r['mae_points']:.3f}; mean error of the median {a['mean_err_points']:+.3f} against"
            f" {r['mean_err_points']:+.3f}; share of readings below the median"
            f" {a['below_median']:.3f} against {r['below_median']:.3f} (points of capacity)"
        )
    return lines


def stored_lines() -> list[str]:
    """Return the report lines that read the stored forecasts: oracle, level swing, mean gap, tails.

    A reading whose stored table does not exist prints a line saying so, so that a missing step of
    the chain is visible in the report.
    """
    lines: list[str] = []
    oracle = stored.read_stored(kind="oracle")
    if oracle is None:
        lines.append("level-swing oracle: scores/stored/oracle is missing; run e00756_stored.py")
    else:
        for series in mine.SERIES:
            reading = stored.oracle_by_model(oracle=oracle, series=series)
            if "R_avg" not in reading:
                continue
            lines.append(
                f"level swing, series {series} (oracle: each fold's own mean median error removed):"
            )
            for model, v in reading.items():
                word = ""
                if series == mine.SERIES[0] and model != "R_avg" and model.startswith("M"):
                    shrinks = stored.shrinks_level_swing(
                        reading=reading, model=model, control="R_avg"
                    )
                    word = (
                        "; shrinks the level swing"
                        if shrinks
                        else "; does not shrink the level swing"
                    )
                lines.append(
                    f"  {model}: CRPS {v['crps']:.4f}, oracle CRPS {v['oracle_crps']:.4f},"
                    f" oracle gain {v['oracle_gain']:.4f} (arm R's 748 reference"
                    f" {mine.ORACLE_HEADROOM}), standard deviation of the fold mean errors"
                    f" {v['monthly_mean_err_sd']:.3f} over"
                    f" {int(v['folds'])} folds{word}"
                )
    gap = stored.read_stored(kind="gap")
    lines.append(
        "mean forecast minus median forecast (points of capacity):\n"
        + (
            str(stored.mean_gap_by_model(gap=gap))
            if gap is not None
            else "scores/stored/gap is missing"
        )
    )
    tails = stored.read_stored(kind="tails")
    lines.append(
        "tails (lowest and highest 5% of readings, cold winter nights):\n"
        + (
            str(stored.tail_table(tails=tails))
            if tails is not None
            else "scores/stored/tails is missing"
        )
    )
    zero = stored.read_stored(kind="camszero")
    lines.append(
        "CAMS-zero read-out (13-level CRPS, points of capacity):\n"
        + (
            str(stored.camszero_by_model(camszero=zero))
            if zero is not None
            else "no CAMS-zero forecast stored; run phase P8R"
        )
    )
    return lines


def report_only_section() -> list[str]:
    """Return the lines of the report-only section for fold 2026-10 (no counted reading)."""
    path = scores_dir() / "losses" / f"{mine.REPORT_FOLD}.parquet"
    if not path.exists():
        return ["fold 2026-10: not scored"]
    frame = pl.read_parquet(path)
    return [
        str(
            frame.group_by(["time_series_id", "model"])
            .agg(rows=pl.len(), crps=pl.col("crps13").mean())
            .sort(["time_series_id", "model"])
        )
    ]


def run(*, n_boot: int) -> int:
    """Compute every counted and nested reading, print the report, and write `verdict.json`."""
    if mine.is_smoke():
        smoke = read_losses()
        print(table(frame=smoke.filter(pl.col("model").str.ends_with("_avg")), by=[]))
        return mine.EXIT_DONE
    frame = read_losses(months=[m for m in mine.FOLDS if m != mine.REPORT_FOLD])
    lines: list[str] = []
    counted = {
        k: contrast(
            frame=frame, arm=f"M{k}", control="R", series=28, z=mine.Z_COUNTED, n_boot=n_boot
        )
        for k in range(4)
    }
    nested = {
        (s, k, scope): contrast(
            frame=sub, arm=f"M{k}", control="M0", series=s, z=mine.Z_SECONDARY, n_boot=n_boot
        )
        for s in mine.SERIES
        for scope, sub in (
            ("all", frame),
            ("inside", frame.filter(pl.col("slice") == "inside")),
        )
        for k in (1, 2, 3)
        if not sub.filter(pl.col("time_series_id") == s).is_empty()
    }
    series27 = {
        k: contrast(
            frame=frame, arm=f"M{k}", control="R", series=27, z=mine.Z_COUNTED, n_boot=n_boot
        )
        for k in range(4)
    }
    screen_reading = screen_readings(frame=read_losses(months=list(mine.SCREEN_FOLDS)))
    row, word = verdict_row(
        stop=("gpu_hours" if mine.gpu_process_hours() >= mine.GPU_HOURS_STOP else None),
        invalid=False,
        min_seeds=min_seeds_per_fold(),
        futility=screen_reading["futility"],
        c=counted,
        d_points={k: nested[(28, k, "all")]["point"] for k in (1, 2, 3)},
    )
    lines.append(f"VERDICT ROW {row}: {word}")
    for k, c in counted.items():
        lines.append(
            f"C{k} (M{k} minus R, series 28): {c['point']:+.4f}"
            f" [{c['lower']:+.4f}, {c['upper']:+.4f}]"
            f" data se {c['se_data']:.4f}, seed se {c['se_seed']:.4f}, pairs below zero"
            f" {c['pairs_below_zero']} of {len(c['seed_pairs'])}"
        )
    for (s, k, scope), d in nested.items():
        lines.append(
            f"D{k} series {s} {scope}: {d['point']:+.4f} [{d['lower']:+.4f}, {d['upper']:+.4f}]"
        )
    for k, c in series27.items():
        lines.append(f"C{k} series 27: {c['point']:+.4f} [{c['lower']:+.4f}, {c['upper']:+.4f}]")
    lines.append(
        f"seed standard deviation of per-seed CRPS, series 28: {seed_sd(frame=frame, series=28)}"
    )
    lines.append(
        "power: counted half-widths "
        f"{[round(c['half_width'], 3) for c in counted.values()]} "
        f"against the oracle headroom {mine.ORACLE_HEADROOM}"
    )
    lines.append(
        "by month:\n"
        + str(table(frame=frame.filter(pl.col("model").str.ends_with("_avg")), by=["month"]))
    )
    lines.append(
        "by lead band:\n"
        + str(table(frame=frame.filter(pl.col("model").str.ends_with("_avg")), by=["lead_band"]))
    )
    for name, key in SLICE_NAMES.items():
        sub = frame if key == "all" else frame.filter(pl.col("slice") == key)
        lines.append(
            f"slice {name}:\n"
            + str(table(frame=sub.filter(pl.col("model").str.ends_with("_avg")), by=[]))
        )
    for series in mine.SERIES:
        lines.extend(median_error_lines(frame=frame, series=series))
    lines.extend(stored_lines())
    lines.append(f"GPU-process-hours: {mine.gpu_process_hours():.3f}")
    lines.append("report-only (decides nothing), fold 2026-10:")
    lines.extend(report_only_section())
    text = "\n".join(lines)
    print(text)
    (mine.DATA_DIR / "logs").mkdir(parents=True, exist_ok=True)
    mine.write_text_atomic(path=mine.DATA_DIR / "logs" / "report.txt", text=text)
    record = {
        "verdict_row": row, "verdict": word, "counted": counted,
        "nested": {f"{s}_{k}_{scope}": v for (s, k, scope), v in nested.items()},
        "series_27": series27, "screen": screen_reading,
    }  # fmt: skip
    mine.write_text_atomic(
        path=scores_dir() / "verdict.json", text=json.dumps(record, indent=1, default=str)
    )
    return mine.EXIT_DONE


def main() -> None:
    """Parse the arguments and run the report or the screen under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", nargs="?", choices=["report", "screen"], default="report")
    parser.add_argument("--n-boot", type=int, default=mine.N_BOOT)
    args = parser.parse_args()
    if args.command == "screen":
        raise SystemExit(mine.run_guarded(phase="screen", arm="-", main=_screen_main))
    raise SystemExit(
        mine.run_guarded(phase="report", arm="-", main=lambda: _report_main(n_boot=args.n_boot))
    )


def _report_main(*, n_boot: int) -> None:
    """Run the report and raise `CheckFailedError` when it returns a non-zero exit code."""
    if run(n_boot=n_boot) != mine.EXIT_DONE:
        msg = "the report failed"
        raise mine.CheckFailedError(msg)


def _screen_main() -> None:
    """Run the screen and raise `CheckFailedError` when it returns exit 4."""
    if screen() != mine.EXIT_DONE:
        msg = "the screen rule stopped the run"
        raise mine.CheckFailedError(msg)


if __name__ == "__main__":
    main()
