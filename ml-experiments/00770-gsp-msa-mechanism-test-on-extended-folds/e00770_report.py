# ruff: noqa: E501
"""Experiment 770: the counted contrasts, reported readings, screen rule, and verdict (CPU).

Reads `scores/` (written by `e00770_score.py`) and prints the report. Subcommands:

- `report` (the default): prints `logs/report.txt` and writes `scores/verdict.json`.
- `screen`: reads only the four screen folds, prints the interim numbers, and exits with code 4
  when the futility rule fires.

The counted contrasts are at series 28, all leads, valid times before 2026-07-01, as the 13-level
CRPS of the first model's seed average minus the second's (points of capacity, negative is better):
N1 (M1 minus M1P), N2 (M1 minus MH), and N3 (M0f minus arm R). Each interval is the point plus or
minus `Z_COUNTED` times the square root of the month-block bootstrap variance of the per-row
contrast plus the delete-one-seed jackknife variances of the two averages, summed. N1 and N2 are
paired by seed (the same fold and seed fits M0's stage 1); N3 is unpaired. Every counted reading
reads rows through `selection_rows`, which raises when a row has a valid time on or after
2026-07-01. The verdict row comes from the pure function `verdict_row`.
"""

import argparse
import json
import math
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import e00770_common as mine
import numpy as np
import polars as pl

ROW_KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time", "month"]
BOOTSTRAP_SEED: Final[int] = 20261205
MIN_SEEDS_PER_FOLD: Final[int] = 4
COUNTED: Final[dict[str, tuple[str, str, bool]]] = {
    "N1": ("M1", "M1P", True),
    "N2": ("M1", "MH", True),
    "N3": ("M0f", "R", False),
}
"""Each counted contrast: the first model, the second model, and whether the pair is paired by seed."""
REPORTED: Final[dict[str, tuple[str, str]]] = {
    "M1 minus M0": ("M1", "M0"),
    "M1P minus M0": ("M1P", "M0"),
    "MH minus M0": ("MH", "M0"),
    "M0 minus R": ("M0", "R"),
    "M1 minus R": ("M1", "R"),
    "M1P minus R": ("M1P", "R"),
    "MH minus R": ("MH", "R"),
    "M0f minus M0": ("M0f", "M0"),
    "M0g minus M0": ("M0g", "M0"),
    "M0g minus R": ("M0g", "R"),
}
"""The reported, uncounted contrasts: each arm against M0 and against arm R."""
STOP_NO_VERDICT: Final[tuple[str, ...]] = ("timing_gate", "gpu_hours")
COUNTED_ARMS: Final[tuple[str, ...]] = ("M0", "M1", "M1P", "MH", "M0f")


class SelectionError(ValueError):
    """A row with a valid time on or after 2026-07-01 reached a counted reading."""


def scores_dir() -> Path:
    """Return the folder of the development scorer's output."""
    return mine.DATA_DIR / "scores"


def selection_rows(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Return the rows of a loss table that may reach a counted reading.

    Args:
        frame: The loss table.

    Returns:
        The rows whose `selection` flag is set.

    Raises:
        SelectionError: If a selected row has a valid time on or after 2026-07-01.
    """
    chosen = frame.filter(pl.col("selection"))
    late = chosen.filter(pl.col("valid_time") >= mine.SELECTION_END_UTC).height
    if late:
        msg = f"{late} selected rows have a valid time on or after {mine.SELECTION_END}"
        raise SelectionError(msg)
    return chosen


def read_losses(*, months: list[str] | None = None, root: Path | None = None) -> pl.DataFrame:
    """Return the selection rows of the loss tables of the given folds (default every dev fold)."""
    paths = sorted(((root or scores_dir()) / "losses").glob("*.parquet"))
    paths = [p for p in paths if p.stem in (months or mine.DEV_FOLDS)]
    return selection_rows(frame=pl.concat([pl.read_parquet(p) for p in paths], how="diagonal"))


def paired_blocks(*, frame: pl.DataFrame, a: str, b: str, series: int) -> dict[str, Any]:
    """Return the per-month sums of `crps13(a) - crps13(b)` and the rows per month.

    Args:
        frame: The loss table.
        a: The first model.
        b: The second model.
        series: The series.

    Returns:
        The months, the per-month sums of the difference, and the rows per month.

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


def jackknife_variance(*, model: str, series: int, root: Path | None = None) -> float | None:
    """Return the delete-one-seed jackknife variance of a model's average CRPS (selection rows).

    A fold with 4 seeds has no row for the deletion of its missing seed. Only the deleted seeds
    that have a row on every fold enter the variance, so that every delete-one value averages the
    same folds. The fold with 4 seeds then loses one seed in the other deletions, so its term is a
    mean of 3 seeds where the other folds' terms are means of 4.

    Args:
        model: The model.
        series: The series.
        root: The scores folder, or None for the experiment's own.

    Returns:
        The variance, or None where fewer than 2 seeds were scored.
    """
    sums = pl.read_parquet((root or scores_dir()) / "jack" / "*.parquet").filter(
        pl.col("model") == model, pl.col("time_series_id") == series
    )
    folds_of = sums.group_by("del_seed").agg(folds=pl.col("month").n_unique())
    if folds_of.is_empty():
        return None
    complete = folds_of.filter(pl.col("folds") == folds_of["folds"].max())["del_seed"].to_list()
    frame = (
        sums.filter(pl.col("del_seed").is_in(complete))
        .group_by("del_seed")
        .agg(pl.col("selection_sum").sum(), pl.col("selection_rows").sum())
        .sort("del_seed")
    )
    thetas = (frame["selection_sum"] / frame["selection_rows"]).to_numpy()
    n = len(thetas)
    if n < 2:
        return None
    return float((n - 1) / n * ((thetas - thetas.mean()) ** 2).sum())


def contrast(
    *, frame: pl.DataFrame, first: str, second: str, series: int, z: float, n_boot: int,
    paired: bool, root: Path | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Return the contrast of `first`'s seed average minus `second`'s, with its interval.

    Args:
        frame: The selection rows.
        first: The model subtracted from (`M1`, `M0f`, ...).
        second: The model subtracted (an arm, or `R` for arm R).
        series: The series.
        z: The normal quantile of the interval.
        n_boot: Bootstrap resamples.
        paired: Whether the two models hold the same seeds (then the seed pairs are listed).
        root: The scores folder (the sealed scorer's, or the default).

    Returns:
        The point, the standard errors, the interval, and the seed pairs below zero.
    """
    blocks = paired_blocks(frame=frame, a=f"{first}_avg", b=f"{second}_avg", series=series)
    total = float(blocks["counts"].sum())
    point = float(blocks["totals"].sum() / total)
    se_data = block_se(totals=blocks["totals"], counts=blocks["counts"], n_resamples=n_boot)
    variances = [
        jackknife_variance(model=first, series=series, root=root),
        jackknife_variance(model=second, series=series, root=root),
    ]
    seed_variance = None if None in variances else sum(v for v in variances if v is not None)
    half = z * math.sqrt(se_data**2 + (seed_variance or 0.0))
    pairs: list[float] = []
    if paired:
        for seed in mine.SEEDS:
            pair = paired_blocks(
                frame=frame, a=f"{first}_seed_{seed}", b=f"{second}_seed_{seed}", series=series
            )
            if len(pair["counts"]):
                pairs.append(float(pair["totals"].sum() / pair["counts"].sum()))
    paired_jackknife = None
    if len(pairs) >= 2:
        n_pairs = len(pairs)
        values = np.array(pairs)
        leave_out = (values.sum() - values) / (n_pairs - 1)
        paired_jackknife = float(
            (n_pairs - 1) / n_pairs * ((leave_out - leave_out.mean()) ** 2).sum()
        )
    return {
        "se_seed_paired": None if paired_jackknife is None else math.sqrt(paired_jackknife),
        "half_width_paired": None
        if paired_jackknife is None
        else z * math.sqrt(se_data**2 + paired_jackknife),
        "first": first, "second": second, "series": series, "paired": paired, "rows": int(total),
        "n_blocks": len(blocks["months"]), "point": point, "se_data": se_data,
        "se_seed": None if seed_variance is None else math.sqrt(seed_variance), "z": z,
        "half_width": half, "lower": point - half, "upper": point + half, "seed_pairs": pairs,
        "pairs_below_zero": sum(p < 0 for p in pairs),
    }  # fmt: skip


def touches_gap(*, init_times: pl.Series) -> pl.Series:
    """Return, per origin, whether its history window holds a day for which series 28's ENS rows are missing.

    The window runs from 15 days before the contract origin (3 hours after `power_fcst_init_time`)
    up to the contract origin, which is the union of the ages 1 to 15 that the arms read, so every
    arm drops the same origins.

    The 3-hour offset may look wrong, but the gap days are whole days, so the offset changes no
    dropped origin.
    """
    window = pl.DataFrame({"contract": init_times.dt.offset_by("3h")}).with_columns(
        start=pl.col("contract").dt.offset_by(f"-{mine.SENSITIVITY_HISTORY_DAYS}d")
    )
    touched = pl.lit(False)
    for first, last in mine.ENS_GAP_DAYS:
        gap_start = datetime.fromisoformat(first).replace(tzinfo=UTC)
        gap_end = datetime.fromisoformat(last).replace(tzinfo=UTC) + timedelta(days=1)
        touched = touched | ((pl.col("contract") > gap_start) & (pl.col("start") < gap_end))
    return window.select(touched.alias("touched"))["touched"]


def drop_gap_origins(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Return the rows of the origins whose history window touches no ENS gap day (every arm, arm R included)."""
    if frame.is_empty():
        return frame
    gap = touches_gap(init_times=frame["power_fcst_init_time"])
    return frame.filter(~gap)


def sensitivity_reading(*, frame: pl.DataFrame, n_boot: int) -> dict[str, Any]:
    """Return N1 to N3 and the screen again on the origins that touch no ENS gap day.

    No row is masked: the origins that touch a gap day are dropped from every model. The seed term
    of each interval is the primary reading's jackknife variance, because the delete-one-seed sums
    are kept per fold and not per origin.
    """
    kept = drop_gap_origins(frame=frame)
    out: dict[str, Any] = {
        "origins_dropped_rows": frame.height - kept.height, "rows_kept": kept.height,
        "seed_term": "the primary reading's jackknife variance (not recomputed on the kept origins)",
    }  # fmt: skip
    out["counted"] = {
        name: contrast(
            frame=kept, first=a, second=b, series=mine.SERIES[0], z=mine.Z_COUNTED, n_boot=n_boot,
            paired=paired,
        )
        for name, (a, b, paired) in COUNTED.items()
    }  # fmt: skip
    screen_frame = kept.filter(pl.col("month").is_in(list(mine.SCREEN_FOLDS)))
    out["screen"] = screen_readings(frame=screen_frame)
    return out


def safe_sensitivity(*, frame: pl.DataFrame, n_boot: int) -> dict[str, Any]:
    """Return `sensitivity_reading`, or its error text, so that the sensitivity reading cannot stop the verdict."""
    try:
        return sensitivity_reading(frame=frame, n_boot=n_boot)
    except Exception as err:  # noqa: BLE001
        return {"error": f"{type(err).__name__}: {err}"}


def sensitivity_lines(*, reading: dict[str, Any]) -> list[str]:
    """Return the report lines of the sensitivity reading, printed beside the primary reading."""
    if "error" in reading:
        return [f"SENSITIVITY READING failed and is omitted: {reading['error']}"]
    lines = [
        (
            "SENSITIVITY READING (not counted): origins whose 15-day history window touches an ENS"
            f" gap day are dropped for every model; {reading['origins_dropped_rows']:,} rows"
            f" dropped, {reading['rows_kept']:,} kept; seed term: {reading['seed_term']}"
        )
    ]
    for name, c in reading["counted"].items():
        lines.append(
            f"  {name} ({c['first']} minus {c['second']}, series 28): {c['point']:+.4f}"
            f" [{c['lower']:+.4f}, {c['upper']:+.4f}] on {c['rows']:,} rows"
        )
    lines.append(f"  screen gap to R: {reading['screen'].get('gap_to_R')}")
    return lines


def verdict_row(  # noqa: PLR0911
    *, stop: str | None, invalid: bool, min_seeds: int, futility: bool,
    n: dict[str, dict[str, float]] | None,
) -> tuple[int, str]:  # fmt: skip
    """Return the verdict row (0 to 6) and its word, by the plan's table, first match.

    Args:
        stop: `None`, or the stop rule that fired (`timing_gate` or `gpu_hours`).
        invalid: Whether a leakage, poison, or origin-time test failed on a scored run.
        min_seeds: The fewest seeds that any counted arm has on any development fold.
        futility: Whether the screen's futility rule fired.
        n: For `N1`, `N2`, `N3`: `point` and `upper` (`None` when not computed).

    Returns:
        The row number and its word.
    """
    if stop in STOP_NO_VERDICT:
        return 0, "stopped (no verdict; the manager decides)"
    if invalid:
        return 1, "invalid"
    if futility:
        return 5, "not supported"
    if min_seeds < MIN_SEEDS_PER_FOLD:
        return 2, "failed"
    if n is not None:
        both = n["N1"]["upper"] < 0 and n["N2"]["upper"] < 0
        if both:
            return 3, "supported"
        one = (n["N1"]["upper"] < 0) != (n["N2"]["upper"] < 0)
        if one or n["N3"]["upper"] < 0:
            return 4, "partly supported"
    if n is not None and n["N1"]["point"] > 0 and n["N2"]["point"] > 0:
        return 5, "not supported"
    return 6, "inconclusive"


def screen_readings(*, frame: pl.DataFrame) -> dict[str, Any]:
    """Return the interim screen numbers at series 28 on the screen folds' selection rows."""
    sub = frame.filter(pl.col("time_series_id") == mine.SERIES[0])
    crps = {
        r["model"]: r["crps"]
        for r in sub.group_by("model").agg(crps=pl.col("crps13").mean()).to_dicts()
    }
    if "R_avg" not in crps:
        return {"crps": crps, "gap_to_R": {}, "futility": False}
    arms = [a for a in mine.ARMS if f"{a}_avg" in crps]
    gap = {arm: crps[f"{arm}_avg"] - crps["R_avg"] for arm in arms}
    return {
        "crps": crps, "gap_to_R": gap,
        "futility": bool(gap) and all(g >= mine.FUTILITY_MARGIN for g in gap.values()),
    }  # fmt: skip


def screen() -> int:
    """Print the screen readings and return the exit code (4 on futility)."""
    reading = screen_readings(frame=read_losses(months=list(mine.SCREEN_FOLDS)))
    print(json.dumps(reading, indent=1))
    if reading["futility"]:
        print("futility: every arm is at least 0.40 points above arm R; row 5, stop")
        return mine.EXIT_CHECK_FAILED
    return mine.EXIT_DONE


def table(*, frame: pl.DataFrame, by: list[str]) -> pl.DataFrame:
    """Return the CRPS, median error, coverage, and tail readings per model and group."""
    return (
        frame.group_by(["time_series_id", "model", *by])
        .agg(
            rows=pl.len(),
            crps=pl.col("crps13").mean(),
            mae_points=pl.col("abs_err").mean(),
            mean_err_points=pl.col("err").mean(),
            in90=pl.col("in90").mean(),
            below_q01=pl.col("below_q01").mean(),
            below_q05=pl.col("below_q05").mean(),
            above_q95=pl.col("above_q95").mean(),
            above_q99=pl.col("above_q99").mean(),
            pinball_q01=pl.col("pinball_q01").mean(),
            pinball_q99=pl.col("pinball_q99").mean(),
        )
        .sort(["time_series_id", *by, "model"])
    )


def scored_folds(*, root: Path | None = None) -> list[str]:
    """Return the development folds that have a loss table, in fold order."""
    folder = (root or scores_dir()) / "losses"
    return [f for f in mine.DEV_FOLDS if (folder / f"{f}.parquet").exists()]


def min_seeds_per_fold(*, root: Path | None = None) -> int:
    """Return the fewest seeds that any counted arm holds on any development fold (0 for a fold not scored)."""
    folder = (root or scores_dir()) / "losses"
    fewest = len(mine.SEEDS)
    for fold in mine.DEV_FOLDS:
        path = folder / f"{fold}.parquet"
        if not path.exists():
            return 0
        models = pl.read_parquet(path, columns=["model"])["model"].unique().to_list()
        for arm in COUNTED_ARMS:
            fewest = min(fewest, sum(m.startswith(f"{arm}_seed_") for m in models))
    return fewest


def seam_lines() -> list[str]:
    """Return the seam excess and smoothness before and after stitching, per MSA arm and series."""
    frame = pl.concat(
        [pl.read_parquet(p) for p in sorted((scores_dir() / "seam").glob("*.parquet"))]
    )
    out = (
        frame.group_by("model", "time_series_id")
        .agg(seam_excess=pl.col("seam_excess").mean(), smoothness=pl.col("smoothness").mean())
        .sort("time_series_id", "model")
    )
    return [
        "seam excess and smoothness (points of capacity; `_unstitched` is before stitching):",
        str(out),
    ]


def dropped_lines() -> list[str]:
    """Return the per-fold counts of rows dropped for a missing truth and of keys some model lacks."""
    truth = pl.read_parquet(scores_dir() / "dropped_truth.parquet").sort("month", "time_series_id")
    keys = pl.read_parquet(scores_dir() / "dropped.parquet")
    per_fold = keys.group_by("month").len().sort("month") if keys.height else keys
    return [
        "flagged half-hours dropped from every model, rows per fold and series:",
        str(truth),
        "keys that some model lacks, per fold:",
        str(per_fold),
    ]


def fallback_lines() -> list[str]:
    """Return the per-fold count of history cells that fall back to analysis weather.

    The counts cover the training windows and the scored origins.
    """
    lines = [
        (
            "history cells that fall back to analysis weather, per fold"
            f" (the limit of {mine.MAX_FALLBACK_SHARE:.0%}, pooled and for each series alone, gates the"
            " training rows only; the scored-origin rows are reported without a gate):"
        )
    ]
    folder = mine.DATA_DIR / "checks"
    for path in sorted(folder.glob("ens_fallback_*.json")):
        d = json.loads(path.read_text())
        if "fold" not in d:
            continue
        for label, part in (("training", d), ("scored origins", d.get("scored"))):
            if part is None or "per_series" not in part:
                continue
            per_series = {k: f"{v['share']:.3%}" for k, v in part["per_series"].items()}
            lines.append(
                f"  {d['fold']}{' (fresh)' if d['fresh'] else ''} {label}: {part['fallback_cells']:,} of"
                f" {part['wanted_cells']:,} ({part['share']:.3%}; by series {per_series})"
            )
    lines.append("live-source counters in each fit log (arm M0, seed 0):")
    for fold in mine.FOLDS_ALL:
        log = mine.fit_log_path(arm="M0", fold=fold, seed=0)
        if log.exists():
            lines.append(f"  {fold}: {json.loads(log.read_text()).get('live_source_counters')}")
    return lines


def follow_lines() -> list[str]:
    """Return the follow share of the injected-step bank, from `readouts/follow.parquet`."""
    path = mine.DATA_DIR / "readouts" / "follow.parquet"
    if not path.exists():
        return ["follow share: readouts/follow.parquet is missing; run phase P7"]
    frame = pl.read_parquet(path)
    cols = [c for c in ("arm", "kind", "lead_day", "follow") if c in frame.columns]
    out = (
        frame.group_by([c for c in cols if c != "follow"])
        .agg(pl.col("follow").mean())
        .sort(cols[:-1])
    )
    return ["follow share on the injected-step bank (ideal 1 persistent, 0 temporary):", str(out)]


def loss_gap_lines() -> list[str]:
    """Return the mean training-minus-validation loss gap at the best pass, per arm and stage."""
    rows: list[dict[str, Any]] = []
    for arm in mine.active_arms():
        for unit, _ in mine.units_of(arm=arm):
            folder = mine.DATA_DIR / "loss_history" / unit
            for path in sorted(folder.glob("*_stage*.json")):
                d = json.loads(path.read_text())
                best = int(d["best_pass"]) - 1
                if d["train_history"] and d["val_history"]:
                    gap = d["train_history"][best] - d["val_history"][best]
                    rows.append({"arm": arm, "stage": path.stem.rsplit("stage", 1)[1], "gap": gap})
    if not rows:
        return ["loss gaps: no loss history found"]
    out = (
        pl.DataFrame(rows)
        .group_by("arm", "stage")
        .agg(gap=pl.col("gap").mean())
        .sort("arm", "stage")
    )
    return ["training minus validation loss at the best pass (standardised units):", str(out)]


def run(*, n_boot: int) -> int:
    """Compute every counted and reported reading, print the report, and write `verdict.json`.

    The stop rules (the timing gate's stop record and the GPU-process-hours line), the invalid check,
    and the futility rule are decided first. A fired futility rule is a stop (row 5) whatever folds
    were fitted. A stop, a futility stop, or a missing fold or arm writes the verdict row without
    computing the contrasts (the counted contrasts need every development fold and every counted
    arm).
    """
    folds = scored_folds()
    frame = read_losses(months=folds) if folds else pl.DataFrame()
    lines: list[str] = []
    invalid_reasons = mine.check_problems(newer_than_marker=False)
    screen_done = all(f in folds for f in mine.SCREEN_FOLDS)
    screen_reading = (
        screen_readings(frame=read_losses(months=list(mine.SCREEN_FOLDS)))
        if screen_done
        else {"futility": False, "note": "the screen folds are not all scored"}
    )
    stop = (
        "timing_gate"
        if mine.timing_gate_stopped()
        else "gpu_hours"
        if mine.gpu_process_hours() >= mine.GPU_HOURS_STOP
        else None
    )
    models = set(frame["model"].unique().to_list()) if folds else set()
    needed = {f"{m}_avg" for a, b, _ in COUNTED.values() for m in (a, b)}
    complete = len(folds) == len(mine.DEV_FOLDS) and needed <= models
    min_seeds = min_seeds_per_fold()
    compute = (
        complete
        and min_seeds >= MIN_SEEDS_PER_FOLD
        and stop is None
        and not screen_reading["futility"]
    )
    counted: dict[str, dict[str, Any]] | None = None
    reported: dict[tuple[str, int], dict[str, Any]] = {}
    sensitivity: dict[str, Any] | None = None
    if compute:
        counted = {
            name: contrast(
                frame=frame, first=a, second=b, series=mine.SERIES[0], z=mine.Z_COUNTED,
                n_boot=n_boot, paired=paired,
            )
            for name, (a, b, paired) in COUNTED.items()
        }  # fmt: skip
        sensitivity = safe_sensitivity(frame=frame, n_boot=n_boot)
        reported = {
            (label, s): contrast(
                frame=frame, first=a, second=b, series=s, z=mine.Z_COUNTED, n_boot=n_boot,
                paired=a in mine.WARM_ARMS and b == "M0",
            )
            for label, (a, b) in REPORTED.items()
            for s in mine.SERIES
            if {f"{a}_avg", f"{b}_avg"} <= models
        }  # fmt: skip
    row, word = verdict_row(
        stop=stop, invalid=bool(invalid_reasons), min_seeds=min_seeds,
        futility=screen_reading["futility"], n=counted,
    )  # fmt: skip
    lines.append(f"VERDICT ROW {row}: {word}")
    if not compute:
        lines.append(
            f"counted contrasts not computed: folds scored {len(folds)} of {len(mine.DEV_FOLDS)}, "
            f"fewest seeds {min_seeds}, stop {stop}, futility {screen_reading['futility']}, counted models present {needed <= models}"
        )
    lines.extend(f"INVALID: {reason}" for reason in invalid_reasons)
    for name, c in (counted or {}).items():
        lines.append(
            f"{name} ({c['first']} minus {c['second']}, series 28): {c['point']:+.4f}"
            f" [{c['lower']:+.4f}, {c['upper']:+.4f}] data se {c['se_data']:.4f}, seed se"
            f" {'n/a' if c['se_seed'] is None else format(c['se_seed'], '.4f')}, pairs below zero"
            f" {c['pairs_below_zero']} of {len(c['seed_pairs'])}"
            + (
                ""
                if c["se_seed_paired"] is None
                else f"; paired-seed jackknife se {c['se_seed_paired']:.4f}, half-width {c['half_width_paired']:.4f} (not the counted interval)"
            )
        )
    if counted is not None:
        n3 = counted["N3"]["upper"]
        lines.append(
            f"port reading (the plan's smallest gain worth porting is {mine.G}): N3 upper bound"
            f" {n3:+.4f}, {'below' if n3 < -mine.G else 'not below'} {-mine.G:+.2f}"
        )
    if sensitivity is not None:
        lines.extend(sensitivity_lines(reading=sensitivity))
    for (label, s), c in reported.items():
        lines.append(
            f"{label}, series {s}: {c['point']:+.4f} [{c['lower']:+.4f}, {c['upper']:+.4f}]"
        )
    if folds:
        avg = frame.filter(pl.col("model").str.ends_with("_avg"))
        lines.append(
            "by model, all leads (tails: coverage and pinball at q01, q05, q95, q99):\n"
            + str(table(frame=avg, by=[]))
        )
        lines.append("by month:\n" + str(table(frame=avg, by=["month"])))
        lines.extend(seam_lines())
        lines.extend(dropped_lines())
    lines.extend(fallback_lines())
    lines.extend(follow_lines())
    lines.extend(loss_gap_lines())
    lines.append(f"GPU-process-hours: {mine.gpu_process_hours():.3f}")
    text = "\n".join(lines)
    print(text)
    (mine.DATA_DIR / "logs").mkdir(parents=True, exist_ok=True)
    mine.write_text_atomic(path=mine.DATA_DIR / "logs" / "report.txt", text=text)
    record = {
        "verdict_row": row, "verdict": word, "invalid_reasons": invalid_reasons, "counted": counted,
        "reported": {f"{label}_{s}": v for (label, s), v in reported.items()},
        "screen": screen_reading, "sensitivity_drop_ens_gap_origins": sensitivity,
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
