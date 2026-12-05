"""Experiment 763: the interim scoring of RL, Ca, Ta, and Ca-cut on the development folds (CPU).

Run with `PYTHONPATH` holding every experiment folder (`source ml-experiments/00524*/env.sh`) and
with `E00740_ROOT` set to `<763 data>/Ca0` (the scorer installs experiment 740's cleaned readings
through that root). Every number the scorer writes is **interim**: phase A scores only the 8
development folds 2025-11 to 2026-06, and phase A changes no arm, threshold, or trigger of phase B.

**What is scored.** The scorer reuses experiment 753's window cut, row metrics, and truth loader.
Models are RL (experiment 751's arm R3L, read in place, the control), Ca, Ta, and Ca-cut (Ca's
networks read out with the test capacity held at the cut-off value), each with 10 seeds, plus
`climatology` and `manual_heuristic` from experiment 740's stored baselines as context (read
aligned on the keys, with no seeds; a smoke run skips them). RL, Ca, and Ta are required, as is
Ca-cut once its readout folder exists; a missing model raises. A model's forecast is the sorted
average of its seeds' 13 quantiles. The scorer asserts that RL's all-leads CRPS equals experiment
751's `headline.json` (arm R3L, `scope.selection`, overall and per month) to 1e-6, which proves that
the rows and the scoring match experiment 751's; a run that does not read all 10 seeds skips the
assertion. The climatology rule stops the chain (exit 4) if any model's seed-average CRPS over all
development rows of a series is worse than climatology's on the same rows. The 13-level CRPS is
2 times the mean pinball loss over NGED's 13 delivery levels, in points of effective capacity
(series 27 384.3 MW, series 28 170.9 MW). Counted rows have a lead above 0 and up to 120 hours from
the 12:00 UTC origin and a valid time before 2026-07-01.

**Threshold-weighted CRPS.** `twcrps` is the pre-registered score and covers the UPPER (demand)
tail: the 13-level CRPS of the forecast quantiles and the reading, each clipped below at the
series' 90th percentile of cleaned readings (share of capacity) in the 12 months before
2025-11-01, which every fold trained on (the stand-in of experiments 319 and 620). `twcrps_lower`
covers the LOWER tail: the same score with each value clipped above (`np.minimum`) at the series'
10th percentile over the same readings. The lower-tail score is reported, not counted. Both
thresholds are in `meta.json`.

**Strata.** Every stratum is a top decile, per series, over the counted rows of every development
fold, with thresholds shared by all models. The two strata defined by the forecast are the ENS-mean
short-wave of the run issued for the origin, and the clear-sky index (that short-wave over the
clear-sky short-wave `GHI_cs`, where `GHI_cs` is at least 200 W/m2). The outcome stratum, the top
decile of PV_Live's load factor at the valid time, is always reported beside them. For each model,
series, and stratum, `metrics.parquet` holds `median_err`, the median over rows of the signed
error of the median forecast (points of capacity), as context. The retirement rule is applied to
RL alone, once per series and forecast stratum, and written to `meta.json` as
`retire_outcome_stratum`: the OUTCOME stratum is the one retired if the absolute `median_err` in
the forecast stratum is under 0.5 times the absolute `median_err` in the outcome stratum.

**Contrasts.** A contrast's point estimate is the difference in mean CRPS of two models. Its
interval is the point plus or minus `Z_FAMILY` (2.2414) times the square root of the month-block
bootstrap variance (20,000 resamples of whole origin months) plus the delete-one-seed jackknife
variance, paired by seed (`e00751_stats.contrast`). Q1 is Ca minus Ta; G(Ca) is Ca minus RL; both
are also computed with Ca-cut in place of Ca.

Output under `<763 root>/scores/`: `metrics.parquet` (per model, series, and stratum),
`contrasts.json`, `per_fold.parquet`, `blocks.json` (keyed `model|series|stratum`), and
`meta.json`.

Usage: python e00763_score.py [--months ...] [--seeds ...]  (a smoke run passes --months 2026-03
--seeds 0)
"""

import argparse
import json
import os
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00740_score as k740score  # ty: ignore[unresolved-import]
import e00751_common as k751  # ty: ignore[unresolved-import]
import e00751_stats as stats751  # ty: ignore[unresolved-import]
import e00753_columns as columns753  # ty: ignore[unresolved-import]
import e00753_score as s753  # ty: ignore[unresolved-import]
import e00763_common as common
import numpy as np
import polars as pl

REQUIRED_MODELS: Final[tuple[str, ...]] = (common.CONTROL, "Ca", "Ta")
"""Models whose forecasts must exist; the scorer raises rather than drop one."""
MODELS: Final[tuple[str, ...]] = (*REQUIRED_MODELS, common.CUT_MODEL)
BASELINES: Final[tuple[str, ...]] = tuple(s753.BASELINES)
FORECAST_STRATA: Final[tuple[str, ...]] = ("sunny_sw", "sunny_csi")
STRATA: Final[tuple[str, ...]] = ("all", "sunny_sw", "sunny_csi", "outcome")
KEYS: Final[list[str]] = list(s753.KEYS)
LEVELS_COLUMNS: Final[tuple[str, ...]] = tuple(k740.DELIVERY_COLUMNS)
LEAD_12_36: Final[tuple[int, int]] = (12 * 60, 36 * 60)
"""The lead band in minutes whose normalised MAE of the median is reported beside all leads."""
SUM_COLUMNS: Final[tuple[str, ...]] = (
    "crps13", "twcrps", "twcrps_lower", "abs_err", "in90", "below_q01", "below_q05", "above_q95",
    "above_q99", "pinball_q01", "pinball_q05", "pinball_q95", "pinball_q99",
)  # fmt: skip
E753_DATA_NAME: Final[str] = "00753-gsp-pvlive-auxiliary-target-and-clipped-solar-column"


def assert_development_only(*, valid_time: pl.Series) -> None:
    """Raise if any scored valid time is on or after 2026-07-01 (the sealed block).

    Args:
        valid_time: The valid times of the rows about to be scored.

    Raises:
        IsolationError: If a valid time is on or after `common.SELECTION_END`.
    """
    late = int((valid_time >= common.SELECTION_END).sum())
    if late:
        msg = f"{late} rows to score have a valid time on or after {common.SELECTION_END:%Y-%m-%d}"
        raise k740.IsolationError(msg)


def assert_scored_fold(*, month: str) -> None:
    """Raise unless the fold is a development fold.

    Args:
        month: The fold.

    Raises:
        IsolationError: If the fold is after 2026-06, whose forecasts the sealed block would read.
    """
    if month > common.LAST_SCORED_FOLD:
        msg = f"fold {month} is after {common.LAST_SCORED_FOLD}; phase A does not score it"
        raise k740.IsolationError(msg)


def check_roots() -> None:
    """Refuse to run unless `E00740_ROOT` is arm Ca0's root, whose folder holds the links.

    Raises:
        IsolationError: If `E00740_ROOT` is unset or names another folder.
    """
    if k740.experiment_root().resolve() != common.arm_dir(arm="Ca0").resolve():
        msg = f"E00740_ROOT is {k740.experiment_root()}, not {common.arm_dir(arm='Ca0')}"
        raise k740.IsolationError(msg)


def read_model(*, model: str, month: str, seed: int) -> pl.DataFrame:
    """Return one seed's forecast of a model for a fold, cut to the scored window.

    The columns are the keys, the 13 quantiles, and the mixture `mean` where the file has one.
    """
    path = common.model_dir(model=model) / f"{month}_s{seed}.parquet"
    if not path.exists():
        msg = f"{path} is missing"
        raise k740.IsolationError(msg)
    frame = k740score.scored_window(frame=pl.read_parquet(path))
    extra = ["mean"] if "mean" in frame.columns else []
    return frame.select(*KEYS, *LEVELS_COLUMNS, *extra).sort(KEYS)


def read_stack(
    *, model: str, month: str, seeds: tuple[int, ...], reference: pl.DataFrame
) -> tuple[np.ndarray, np.ndarray | None]:
    """Read a model's seeds one at a time into a stack of quantiles on the reference rows.

    Args:
        model: The model.
        month: The fold.
        seeds: The seeds to read.
        reference: The fold's reference rows (RL's first seed), sorted by the keys.

    Returns:
        The quantiles, shape (seeds, rows, 13), as a share of capacity, and the seed-mean mixture
        mean per row (None if the files hold none).

    Raises:
        IsolationError: If a seed holds other rows than the reference or a non-finite quantile.
    """
    stack = np.empty((len(seeds), reference.height, len(LEVELS_COLUMNS)), dtype=np.float64)
    means = np.zeros(reference.height)
    have_mean = True
    for i, seed in enumerate(seeds):
        frame = read_model(model=model, month=month, seed=seed)
        s753.assert_same_rows(reference=reference, other=frame, what=f"{month} {model} s{seed}")
        values = frame.select(LEVELS_COLUMNS).to_numpy()
        if not np.isfinite(values).all():
            msg = f"{month} {model} s{seed}: a quantile is missing or not finite"
            raise k740.IsolationError(msg)
        stack[i] = values
        if "mean" in frame.columns:
            means += frame["mean"].to_numpy() / len(seeds)
        else:
            have_mean = False
    return stack, (means if have_mean else None)


def pvlive_load_factor(*, series: int) -> pl.DataFrame:
    """Return PV_Live's load factor of a series at each valid time (the end of the half-hour)."""
    frame = (
        pl.read_parquet(common.PVLIVE_PATH)
        .filter(pl.col("gsp_id") == common.PVLIVE_GSP_OF_SERIES[series])
        .filter(pl.col(common.PVLIVE_CAPACITY_COLUMN) > 0)
        .select(
            valid_time=pl.col("time") + pl.duration(minutes=30),
            load_factor=pl.col("generation_mw") / pl.col(common.PVLIVE_CAPACITY_COLUMN),
        )
    )
    return frame.with_columns(time_series_id=pl.lit(series, dtype=pl.Int32))


def ens_shortwave(*, keys: pl.DataFrame) -> np.ndarray:
    """Return the ENS-mean short-wave forecast of the run issued for each row's origin.

    The origin of a scored row is relabelled to 12:00 UTC; the run is the summary file of that
    day, whose native origin is 09:00 UTC.

    Args:
        keys: The rows' keys.

    Returns:
        The short-wave (W/m2) per row, NaN where the summary has no row.
    """
    days = keys["power_fcst_init_time"].dt.date().unique().sort().to_list()
    parts = []
    for day in days:
        path = k751.SUMMARY_DIR / f"init={day:%Y-%m-%d}.parquet"
        parts.append(
            pl.read_parquet(
                path, columns=["time_series_id", "valid_time", "mean_shortwave"]
            ).with_columns(pl.col("time_series_id").cast(pl.Int32), origin_day=pl.lit(day))
        )
    table = pl.concat(parts)
    joined = keys.with_columns(origin_day=pl.col("power_fcst_init_time").dt.date()).join(
        table, on=["time_series_id", "valid_time", "origin_day"], how="left", validate="m:1"
    )
    return joined["mean_shortwave"].to_numpy().astype(np.float64)


def row_strata(*, keys: pl.DataFrame) -> dict[str, np.ndarray]:
    """Return, per row, the values the strata threshold: short-wave, clear-sky index, load factor.

    Args:
        keys: The fold's rows.

    Returns:
        `sw` (ENS-mean short-wave), `csi` (short-wave over `GHI_cs`, NaN where `GHI_cs` is under
        200 W/m2), and `lf` (PV_Live's load factor at the valid time, NaN where missing).
    """
    sw = ens_shortwave(keys=keys)
    grid = columns753.load_solar_grid()
    primary = np.where(keys["time_series_id"].to_numpy() == common.PRIMARY_SERIES[0], 0, 1)
    index = columns753.grid_index_of(times=keys["valid_time"])
    ghi = grid["ghi_cs"][primary, index].astype(np.float64)
    csi = np.where(ghi >= common.CSI_MIN_GHI, sw / np.where(ghi > 0, ghi, 1.0), np.nan)
    lf_parts = [pvlive_load_factor(series=s) for s in common.SERIES]
    lf = keys.join(pl.concat(lf_parts), on=["time_series_id", "valid_time"], how="left")
    return {"sw": sw, "csi": csi, "lf": lf["load_factor"].to_numpy().astype(np.float64)}


def fold_context(
    *, month: str, seeds: tuple[int, ...], truth: pl.DataFrame
) -> tuple[pl.DataFrame, pl.DataFrame, np.ndarray, np.ndarray]:
    """Return a fold's reference rows, its keys, the observed share, and the counted-row flag.

    Args:
        month: The fold.
        seeds: The seeds (the first seed's RL file is the reference).
        truth: The cleaned observed share of capacity.

    Returns:
        The reference frame, the keys, the observed share per row (NaN without a reading), and a
        flag that is True on rows with a lead above 0 and up to 120 hours, a valid time before
        2026-07-01, and a reading.
    """
    assert_scored_fold(month=month)
    reference = s753.read_window(
        path=common.model_dir(model=common.CONTROL) / f"{month}_s{seeds[0]}.parquet"
    )
    keys = reference.select(KEYS)
    wrong = keys.filter(pl.col("power_fcst_init_time").dt.strftime("%Y-%m") != month).height
    if wrong:
        msg = f"{month}: {wrong} rows have an origin outside the fold's month"
        raise k740.IsolationError(msg)
    joined = keys.with_row_index("row").join(
        truth, on=["time_series_id", "valid_time"], how="left", validate="m:1"
    )
    observed = joined.sort("row")["observed"].fill_null(float("nan")).to_numpy()
    lead = (keys["valid_time"] - keys["power_fcst_init_time"]).dt.total_minutes().to_numpy()
    counted = (
        (lead > 0)
        & (lead <= common.PRIMARY_MAX_DAYS * 1440)
        & (keys["valid_time"] < common.SELECTION_END).to_numpy()
        & np.isfinite(observed)
    )
    assert_development_only(valid_time=keys.filter(pl.Series(counted))["valid_time"])
    return reference, keys, observed, counted


def thresholds(*, pooled: dict[int, dict[str, list[np.ndarray]]]) -> dict[int, dict[str, float]]:
    """Return each series' top-decile thresholds of the three stratum variables.

    Args:
        pooled: Per series, the values of `sw`, `csi`, and `lf` over the counted rows of every
            development fold.

    Returns:
        Per series, the 0.9 quantile of each variable, over its finite values.
    """
    out: dict[int, dict[str, float]] = {}
    for series, variables in pooled.items():
        out[series] = {
            name: float(np.nanquantile(np.concatenate(parts), common.TOP_DECILE))
            for name, parts in variables.items()
        }
    return out


def strata_masks(
    *, values: dict[str, np.ndarray], limit: dict[str, float]
) -> dict[str, np.ndarray]:
    """Return the four row masks: all, sunny by short-wave, sunny by clear-sky index, outcome."""
    with np.errstate(invalid="ignore"):
        return {
            "all": np.ones(len(values["sw"]), dtype=bool),
            "sunny_sw": values["sw"] >= limit["sw"],
            "sunny_csi": values["csi"] >= limit["csi"],
            "outcome": values["lf"] >= limit["lf"],
        }


def block_sums(
    *, q: np.ndarray, y: np.ndarray, mask: dict[str, np.ndarray]
) -> dict[str, dict[str, Any]]:
    """Return, per stratum, the CRPS sums of the seed average, each leave-one-out, and each seed.

    Args:
        q: The model's quantiles over one series' counted rows, shape (seeds, rows, 13).
        y: The observed share per row.
        mask: The stratum masks over the same rows.

    Returns:
        Per stratum: `count`, `full`, `leave_out` (per seed), and `single` (per seed).
    """
    full = s753.crps_of(q=np.sort(q.mean(axis=0), axis=1), y=y)
    leave = [
        s753.crps_of(q=np.sort(np.delete(q, i, axis=0).mean(axis=0), axis=1), y=y)
        for i in range(len(q))
    ]
    single = [s753.crps_of(q=np.sort(q[i], axis=1), y=y) for i in range(len(q))]
    out: dict[str, dict[str, Any]] = {}
    for name, rows in mask.items():
        out[name] = {
            "count": int(rows.sum()),
            "full": float(full[rows].sum()),
            "leave_out": [float(v[rows].sum()) for v in leave],
            "single": [float(v[rows].sum()) for v in single],
        }
    return out


def twcrps_of(*, q: np.ndarray, y: np.ndarray, threshold: float, tail: str = "upper") -> np.ndarray:
    """Return each row's threshold-weighted 13-level CRPS in points of capacity.

    The score is the CRPS of the quantiles and the reading, each clipped at the threshold: below it
    (`np.maximum`) for the upper tail, above it (`np.minimum`) for the lower tail.

    Args:
        q: The 13 quantiles per row, shape (rows, 13), sorted, share of capacity.
        y: The observed share of capacity per row.
        threshold: The series' threshold, a share of capacity.
        tail: `upper` (clip below, the pre-registered score) or `lower` (clip above).

    Returns:
        The score per row.

    Raises:
        ValueError: If the tail is neither `upper` nor `lower`.
    """
    if tail not in {"upper", "lower"}:
        msg = f"tail must be upper or lower, not {tail!r}"
        raise ValueError(msg)
    clip = np.maximum if tail == "upper" else np.minimum
    diff = clip(y, threshold)[:, None] - clip(q, threshold)
    loss = np.maximum(s753.LEVELS * diff, (s753.LEVELS - 1) * diff)
    return 2 * loss.mean(axis=1) * 100


def training_thresholds(*, truth: pl.DataFrame) -> dict[str, dict[int, float]]:
    """Return each series' twCRPS thresholds: the 90th and 10th percentiles of its readings.

    The readings are those from 2024-11-01 up to 2025-11-01.

    Args:
        truth: The cleaned observed share of capacity, with `time_series_id` and `valid_time`.

    Returns:
        `upper` (90th percentile, the counted upper tail) and `lower` (10th percentile, the
        reported lower tail), each per series, a share of capacity.
    """
    out: dict[str, dict[int, float]] = {"upper": {}, "lower": {}}
    for series in common.SERIES:
        readings = truth.filter(
            (pl.col("time_series_id") == series)
            & (pl.col("valid_time") >= common.TWCRPS_TRAIN_START)
            & (pl.col("valid_time") < common.TWCRPS_TRAIN_END)
        )["observed"].to_numpy()
        out["upper"][series] = float(np.nanquantile(readings, common.TOP_DECILE))
        out["lower"][series] = float(np.nanquantile(readings, common.LOWER_DECILE))
    return out


def retirement_flags(*, median_err: dict[str, float]) -> dict[str, bool]:
    """Return, per forecast stratum, whether the rule retires the OUTCOME stratum.

    The rule: the absolute median error in the forecast stratum is under `RETIREMENT_RATIO` times
    the absolute median error in the outcome stratum. The error is the median over rows of the
    signed error of the median forecast.

    Args:
        median_err: The median signed error of the median forecast per stratum.

    Returns:
        A mapping from each forecast stratum to the flag `retire_outcome_stratum`.
    """
    reference = abs(median_err["outcome"])
    return {
        name: bool(abs(median_err[name]) < common.RETIREMENT_RATIO * reference)
        for name in FORECAST_STRATA
    }


def metric_sums(
    *,
    q: np.ndarray,
    y: np.ndarray,
    lead: np.ndarray,
    mask: dict[str, np.ndarray],
    threshold: dict[str, float],
) -> dict[str, dict[str, float]]:
    """Return, per stratum, the sums of the row metrics of one forecast (and the 12 to 36 h MAE)."""
    metrics = s753.row_metrics(q=np.sort(q, axis=1), y=y)
    sorted_q = np.sort(q, axis=1)
    metrics["twcrps"] = twcrps_of(q=sorted_q, y=y, threshold=threshold["upper"], tail="upper")
    metrics["twcrps_lower"] = twcrps_of(q=sorted_q, y=y, threshold=threshold["lower"], tail="lower")
    band = (lead >= LEAD_12_36[0]) & (lead <= LEAD_12_36[1])
    out: dict[str, dict[str, float]] = {}
    for name, rows in mask.items():
        entry = {c: float(metrics[c][rows].sum()) for c in SUM_COLUMNS}
        entry["n"] = float(rows.sum())
        entry["abs_err_12_36"] = float(metrics["abs_err"][rows & band].sum())
        entry["n_12_36"] = float((rows & band).sum())
        out[name] = entry
    return out


def blocks_of(*, parts: dict[str, dict[str, Any]], months: list[str]) -> stats751.ArmBlocks:
    """Return the `ArmBlocks` of one model, series, and stratum from the per-fold sums.

    Args:
        parts: The per-fold sums, keyed by month.
        months: The folds, in order.

    Returns:
        The blocks, with seeds `0..n-1`.
    """
    seeds = len(parts[months[0]]["single"])
    return stats751.ArmBlocks(
        months=list(months),
        counts=np.array([parts[m]["count"] for m in months], dtype=np.float64),
        full=np.array([parts[m]["full"] for m in months]),
        leave_out=np.array([parts[m]["leave_out"] for m in months]).T,
        single=np.array([parts[m]["single"] for m in months]).T,
        seeds=list(range(seeds)),
    )


def contrast_status(
    *, interval: dict[str, Any], single_a: np.ndarray, single_b: np.ndarray
) -> dict:
    """Return whether a counted contrast is supported or refuted under the pre-registered rule.

    Supported: the upper bound is below 0 and at least 7 of the 10 seed pairs are below 0.
    Refuted: the lower bound is at or above 0.

    Args:
        interval: The output of `e00751_stats.contrast`.
        single_a: Arm A's per-seed block sums, shape (seeds, blocks).
        single_b: Arm B's per-seed block sums.

    Returns:
        The number of seed pairs below 0 and the two flags.
    """
    pairs_below = int(((single_a - single_b).sum(axis=1) < 0).sum())
    return {
        "pairs_below_zero": pairs_below,
        "supported": bool(interval["upper"] < 0 and pairs_below >= common.PAIRS_NEEDED),
        "refuted": bool(interval["lower"] >= 0),
    }


def improvement(*, q1: dict[str, Any], gap: dict[str, Any]) -> bool:
    """Return whether a cheat arm shows an improvement: Q1 supported and G(A) at or below -0.05."""
    return bool(q1["supported"] and gap["point"] <= common.IMPROVEMENT_POINTS)


def contrasts(*, blocks: dict[tuple[str, int, str], stats751.ArmBlocks]) -> dict[str, Any]:
    """Return every contrast of interest, per series and stratum.

    Args:
        blocks: The blocks of each (model, series, stratum).

    Returns:
        A mapping from `name|series|stratum` to the interval, the status (Q1 only), and the model
        pair; contrasts whose models were not scored are left out.
    """
    pairs = {
        "Q1": ("Ca", "Ta"),
        "G_Ca": ("Ca", common.CONTROL),
        "Q1_cut": (common.CUT_MODEL, "Ta"),
        "G_Ca_cut": (common.CUT_MODEL, common.CONTROL),
        "Ta_minus_RL": ("Ta", common.CONTROL),
        "Ca_minus_Ca_cut": ("Ca", common.CUT_MODEL),
    }
    out: dict[str, Any] = {}
    for name, (a, b) in pairs.items():
        for series in common.SERIES:
            for stratum in STRATA:
                if (a, series, stratum) not in blocks or (b, series, stratum) not in blocks:
                    continue
                x, y = blocks[(a, series, stratum)], blocks[(b, series, stratum)]
                interval = stats751.contrast(
                    a=x, b=y, seed_variance="paired", t=common.Z_FAMILY,
                    resamples=common.RESAMPLES,
                )  # fmt: skip
                interval["status"] = contrast_status(
                    interval=interval, single_a=x.single, single_b=y.single
                )
                interval["models"] = [a, b]
                out[f"{name}|{series}|{stratum}"] = interval
    return out


def read_baseline(*, name: str, month: str, keys: pl.DataFrame) -> np.ndarray:
    """Return a stored baseline's 13 quantiles on a fold's rows, NaN where it has no row.

    Args:
        name: `climatology` or `manual_heuristic`.
        month: The fold.
        keys: The fold's rows, in the order of the reference forecast.

    Returns:
        The quantiles, shape (rows, 13), share of capacity.
    """
    base = s753.read_window(path=s753.mine.E740_BASELINES / name / f"{month}.parquet")
    aligned = keys.with_row_index("row").join(base, on=KEYS, how="left", validate="1:1")
    return aligned.sort("row").select(LEVELS_COLUMNS).to_numpy().astype(np.float64)


def require_models(*, require_cut: bool) -> list[str]:
    """Return the models to score, raising if a required one has no forecast folder.

    Args:
        require_cut: Whether Ca-cut is required (every run but a smoke run).

    Returns:
        RL, Ca, Ta, and Ca-cut where its folder exists.

    Raises:
        IsolationError: If the folder of RL, Ca, or Ta is missing, or Ca-cut's is missing when
            required.
    """
    needed = (*REQUIRED_MODELS, *((common.CUT_MODEL,) if require_cut else ()))
    missing = [m for m in needed if not common.model_dir(model=m).is_dir()]
    if missing:
        msg = f"required models have no forecast folder: {missing}"
        raise k740.IsolationError(msg)
    cut = common.model_dir(model=common.CUT_MODEL)
    return [*REQUIRED_MODELS, *([common.CUT_MODEL] if cut.is_dir() else [])]


def expected_control(*, path: Path) -> dict[str, Any]:
    """Return experiment 751's headline CRPS and row counts of arm R3L, overall and per month.

    Args:
        path: Experiment 751's `scores/headline.json`.

    Returns:
        `overall` and `months`: per series (and month), a tuple of the CRPS and the row count, from
        the `selection` scope.

    Raises:
        IsolationError: If the file lacks a row of arm R3L.
    """
    scope = json.loads(path.read_text())["scope"]["selection"]
    overall = {
        int(r["time_series_id"]): (float(r["crps13"]), int(r["rows"]))
        for r in scope["overall"]
        if r["model"] == "R3L"
    }
    months = {
        (int(r["time_series_id"]), r["month"]): (float(r["crps13"]), int(r["rows"]))
        for r in scope["by_month"]
        if r["model"] == "R3L"
    }
    if set(overall) != set(common.SERIES):
        msg = f"{path} has no overall row of arm R3L for every series"
        raise k740.IsolationError(msg)
    return {"overall": overall, "months": months}


def assert_control_matches(
    *,
    expected: dict[str, Any],
    got: dict[tuple[int, str], tuple[float, int]],
    months: tuple[str, ...],
    tolerance: float = common.HEADLINE_TOLERANCE,
) -> dict[str, float]:
    """Raise unless RL's all-leads CRPS equals experiment 751's headline, overall and per month.

    Args:
        expected: The output of `expected_control`.
        got: Per (series, month), the sum of RL's CRPS over its all-leads rows and the row count.
        months: The scored folds; the overall value is compared only if these are the 8
            development months.
        tolerance: The largest allowed difference, in points of capacity.

    Returns:
        The largest absolute difference per comparison, to go into `meta.json`.

    Raises:
        IsolationError: If a row count differs or a CRPS differs by more than the tolerance.
    """
    out: dict[str, float] = {}
    for series in common.SERIES:
        for month in months:
            total, rows = got[(series, month)]
            want_crps, want_rows = expected["months"][(series, month)]
            if rows != want_rows or abs(total / rows - want_crps) > tolerance:
                msg = (
                    f"RL series {series} {month}: CRPS {total / rows} over {rows} rows, but "
                    f"experiment 751's headline has {want_crps} over {want_rows} rows"
                )
                raise k740.IsolationError(msg)
            out[f"{series}|{month}"] = abs(total / rows - want_crps)
        if set(months) == set(common.DEVELOPMENT_MONTHS):
            total = sum(got[(series, m)][0] for m in months)
            rows = sum(got[(series, m)][1] for m in months)
            want_crps, want_rows = expected["overall"][series]
            if rows != want_rows or abs(total / rows - want_crps) > tolerance:
                msg = (
                    f"RL series {series} overall: CRPS {total / rows} over {rows} rows, but "
                    f"experiment 751's headline has {want_crps} over {want_rows} rows"
                )
                raise k740.IsolationError(msg)
            out[f"{series}|overall"] = abs(total / rows - want_crps)
    return out


def climatology_offenders(*, accumulated: dict[tuple[str, int], list[float]]) -> list[str]:
    """Return the models whose CRPS over a series' development rows is worse than climatology's.

    Args:
        accumulated: Per (model, series), the model's CRPS sum, climatology's CRPS sum on the same
            rows, and the row count.

    Returns:
        A label `model|series` for each model that is worse (a larger sum) than climatology.
    """
    return sorted(
        f"{model}|{series}"
        for (model, series), (own, clim, _rows) in accumulated.items()
        if own > clim
    )


def blocks_json(*, parts: dict[tuple[str, int, str], dict[str, dict[str, Any]]]) -> str:
    """Return the per-fold block sums as JSON, keyed `model|series|stratum`."""
    keyed = {f"{m}|{s}|{st}": v for (m, s, st), v in parts.items()}
    return json.dumps(keyed, indent=1, default=float)


def series_rows(*, keys: pl.DataFrame, counted: np.ndarray, series: int) -> np.ndarray:
    """Return the mask of a fold's counted rows of one series."""
    return counted & (keys["time_series_id"] == series).to_numpy()


def score(*, months: tuple[str, ...], seeds: tuple[int, ...]) -> None:  # noqa: PLR0912, PLR0915
    """Score every development fold, model by model, and write the interim tables.

    Args:
        months: The development folds to score.
        seeds: The seeds to read for every model.

    Raises:
        IsolationError: If a required model is missing, RL differs from experiment 751's headline,
            or a fold is not a development fold.
    """
    smoke = common.is_smoke()
    os.environ["E753_ROOT"] = str(common.DATA_DIR.parent / E753_DATA_NAME)
    check_roots()
    k740.observed_path = lambda *, arm: k751.E740_OBSERVED
    for month in months:
        assert_scored_fold(month=month)
    truth, capacity = s753.truth_and_capacity()
    tw_threshold = training_thresholds(truth=truth)  # {tail: {series: threshold}}
    models = require_models(require_cut=not smoke)
    baselines = () if smoke else BASELINES
    check_control = tuple(seeds) == common.SEEDS and not smoke
    contexts = {m: fold_context(month=m, seeds=seeds, truth=truth) for m in months}
    pooled: dict[int, dict[str, list[np.ndarray]]] = {
        s: {"sw": [], "csi": [], "lf": []} for s in common.SERIES
    }
    values: dict[str, dict[str, np.ndarray]] = {}
    for month, (_ref, keys, _obs, counted) in contexts.items():
        values[month] = row_strata(keys=keys)
        for series in common.SERIES:
            rows = series_rows(keys=keys, counted=counted, series=series)
            for name, array in values[month].items():
                pooled[series][name].append(array[rows])
    limit = thresholds(pooled=pooled)
    parts: dict[tuple[str, int, str], dict[str, dict[str, Any]]] = {}
    sums: dict[tuple[str, int, str], dict[str, dict[str, float]]] = {}
    errors: dict[tuple[str, int, str], list[np.ndarray]] = {}
    centres: dict[str, dict[str, float]] = {}
    control_got: dict[tuple[int, str], tuple[float, int]] = {}
    clim_acc: dict[tuple[str, int], list[float]] = {}
    median_col = LEVELS_COLUMNS.index("q50")
    for month, (reference, keys, observed, counted) in contexts.items():
        lead = (keys["valid_time"] - keys["power_fcst_init_time"]).dt.total_minutes().to_numpy()
        selected = (keys["valid_time"] < common.SELECTION_END).to_numpy() & np.isfinite(observed)
        base_q = {n: read_baseline(name=n, month=month, keys=keys) for n in baselines}
        clim_ok = (
            np.isfinite(base_q["climatology"]).all(axis=1)
            if "climatology" in base_q
            else np.zeros(len(keys), dtype=bool)
        )
        for model in models:
            stack, mixture = read_stack(model=model, month=month, seeds=seeds, reference=reference)
            average = np.sort(stack.mean(axis=0), axis=1)
            for series in common.SERIES:
                rows = series_rows(keys=keys, counted=counted, series=series)
                mask = strata_masks(
                    values={n: v[rows] for n, v in values[month].items()}, limit=limit[series]
                )
                q = stack[:, rows, :]
                y = observed[rows]
                for stratum, entry in block_sums(q=q, y=y, mask=mask).items():
                    parts.setdefault((model, series, stratum), {})[month] = entry
                for stratum, entry in metric_sums(
                    q=q.mean(axis=0), y=y, lead=lead[rows], mask=mask,
                    threshold={t: v[series] for t, v in tw_threshold.items()},
                ).items():  # fmt: skip
                    sums.setdefault((model, series, stratum), {})[month] = entry
                error = (average[rows, median_col] - y) * 100
                for stratum, flag in mask.items():
                    errors.setdefault((model, series, stratum), []).append(error[flag])
                if mixture is not None:
                    median = average[rows, median_col]
                    gap = float(np.mean(median - mixture[rows]) * 100)
                    centres.setdefault(model, {})[f"{series}|{month}"] = gap
                if model == common.CONTROL:
                    every = series_rows(keys=keys, counted=selected, series=series)
                    crps = s753.crps_of(q=average[every], y=observed[every])
                    total, n = control_got.get((series, month), (0.0, 0))
                    control_got[(series, month)] = (total + float(crps.sum()), n + int(every.sum()))
                if "climatology" in base_q:
                    shared = rows & clim_ok
                    own = float(s753.crps_of(q=average[shared], y=observed[shared]).sum())
                    clim = float(
                        s753.crps_of(q=np.sort(base_q["climatology"][shared], axis=1),
                                     y=observed[shared]).sum()
                    )  # fmt: skip
                    entry = clim_acc.setdefault((model, series), [0.0, 0.0, 0.0])
                    entry[0] += own
                    entry[1] += clim
                    entry[2] += float(shared.sum())
            del stack, average
        for name, quantiles in base_q.items():
            for series in common.SERIES:
                rows = series_rows(keys=keys, counted=counted, series=series)
                rows &= np.isfinite(quantiles).all(axis=1)
                mask = strata_masks(
                    values={n: v[rows] for n, v in values[month].items()}, limit=limit[series]
                )
                y = observed[rows]
                sorted_q = np.sort(quantiles[rows], axis=1)
                for stratum, entry in metric_sums(
                    q=sorted_q,
                    y=y,
                    lead=lead[rows],
                    mask=mask,
                    threshold={t: v[series] for t, v in tw_threshold.items()},
                ).items():
                    sums.setdefault((name, series, stratum), {})[month] = entry
                error = (sorted_q[:, median_col] - y) * 100
                for stratum, flag in mask.items():
                    errors.setdefault((name, series, stratum), []).append(error[flag])
        print(f"{month}: scored {len(models)} models of {len(seeds)} seeds", flush=True)
    control_diff: dict[str, float] = {}
    if check_control:
        expected = expected_control(path=common.E751_DATA / "scores" / "headline.json")
        control_diff = assert_control_matches(expected=expected, got=control_got, months=months)
        print(f"RL equals experiment 751's headline: {control_diff}", flush=True)
    offenders = climatology_offenders(accumulated=clim_acc)
    blocks = {k: blocks_of(parts=v, months=list(months)) for k, v in parts.items()}
    result = contrasts(blocks=blocks)
    out = common.top_root() / "scores"
    out.mkdir(parents=True, exist_ok=True)
    median_err = {
        key: float(np.median(np.concatenate(arrays))) if arrays else float("nan")
        for key, arrays in errors.items()
    }
    rows_out = []
    for (model, series, stratum), by_month in sums.items():
        total = {
            c: sum(by_month[m][c] for m in months if m in by_month)
            for c in (*SUM_COLUMNS, "n", "n_12_36", "abs_err_12_36")
        }
        n = total["n"]
        rows_out.append(
            {
                "model": model, "series": series, "stratum": stratum, "rows": int(n),
                **{c: total[c] / n if n else None for c in SUM_COLUMNS},
                "mae_median_12_36": total["abs_err_12_36"] / total["n_12_36"]
                if total["n_12_36"]
                else None,
                "median_err": median_err[(model, series, stratum)],
            }
        )  # fmt: skip
    metrics = pl.DataFrame(rows_out).rename({"crps13": "crps", "abs_err": "mae_median"})
    metrics.write_parquet(out / "metrics.parquet")
    per_fold = pl.DataFrame(
        [
            {"model": m, "series": s, "month": month,
             "crps": by_month[month]["crps13"] / by_month[month]["n"]}
            for (m, s, st), by_month in sums.items()
            if st == "all"
            for month in months
            if month in by_month and by_month[month]["n"]
        ]
    )  # fmt: skip
    per_fold.write_parquet(out / "per_fold.parquet")
    (out / "contrasts.json").write_text(json.dumps(result, indent=1, default=float))
    (out / "blocks.json").write_text(blocks_json(parts=parts))
    retire_outcome_stratum = {
        str(series): retirement_flags(
            median_err={
                st: median_err[(common.CONTROL, series, st)] for st in (*FORECAST_STRATA, "outcome")
            }
        )
        for series in common.SERIES
    }
    meta = {
        "interim": True, "smoke": common.is_smoke(), "row_set_id": common.ROW_SET_ID_A,
        "months": list(months),
        "seeds": list(seeds), "models": [*models, *baselines], "capacity_mw": capacity,
        "thresholds": {str(s): v for s, v in limit.items()},
        "twcrps_thresholds": {
            tail: {str(s): v for s, v in by_series.items()}
            for tail, by_series in tw_threshold.items()
        },
        "twcrps_tails": {
            "twcrps": "upper (demand) tail: values clipped below at the 90th percentile; counted",
            "twcrps_lower": "lower tail: values clipped above at the 10th percentile; not counted",
        },
        "retire_outcome_stratum": retire_outcome_stratum,
        "retire_outcome_stratum_basis": "RL only; |median_err| forecast stratum < 0.5 x outcome",
        "median_minus_mean_points": centres, "z_family": common.Z_FAMILY,
        "selection_end": str(common.SELECTION_END), "written_utc": datetime.now(tz=UTC).isoformat(),
        "control_matches_headline": {"checked": check_control, "largest_differences": control_diff},
        "climatology_rule": {"checked": bool(clim_acc), "worse_than_climatology": offenders},
        "improvement_ca": bool(
            "Q1|28|all" in result
            and "G_Ca|28|all" in result
            and improvement(q1=result["Q1|28|all"]["status"], gap=result["G_Ca|28|all"])
        ),
    }  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"wrote {out}", flush=True)
    if offenders:
        print(f"CLIMATOLOGY STOP: worse than climatology: {offenders}", file=sys.stderr, flush=True)
        raise SystemExit(common.GATE_FAILED_EXIT)


def main() -> None:
    """Parse the arguments and run the scorer under experiment 740's failure guard.

    A missing or stale review marker exits 5 (checked inside the guard), a stop of the climatology
    rule exits 4.
    """
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=list(common.DEVELOPMENT_MONTHS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(common.SEEDS))
    args = parser.parse_args()

    def work() -> None:
        try:
            common.gate_command(
                command="score", smoke=common.is_smoke(), script=Path(__file__).name
            )
        except common.GateError as error:
            print(f"REFUSED: {error}", file=sys.stderr, flush=True)
            raise SystemExit(common.MISSING_MARKER_EXIT) from error
        score(months=tuple(args.months), seeds=tuple(args.seeds))

    raise SystemExit(k740.run_guarded(phase="score 763", arm="Ca0", main=work))


if __name__ == "__main__":
    main()
