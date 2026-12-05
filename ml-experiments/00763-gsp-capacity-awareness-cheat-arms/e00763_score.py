"""Experiment 763: the interim scoring of RL, Ca, Ta, and Ca-cut on the development folds (CPU).

Run with `PYTHONPATH` holding every experiment folder (`source ml-experiments/00524*/env.sh`) and
with `E00740_ROOT` set to `<763 data>/Ca0` (the scorer installs experiment 740's cleaned readings
through that root). Every number the scorer writes is **interim**: phase A scores only the 8
development folds 2025-11 to 2026-06, and phase A changes no arm, threshold, or trigger of phase B.

**What is scored.** The scorer reuses experiment 753's window cut, row metrics, and truth loader.
Models are RL (experiment 751's arm R3L, read in place, the control), Ca, Ta, and Ca-cut (Ca's
networks read out with the test capacity held at the cut-off value), each with 10 seeds, plus
`climatology` and `manual_heuristic` from experiment 740's stored baselines as context. A model's
forecast is the sorted average of its seeds' 13 quantiles. The 13-level CRPS is 2 times the mean
pinball loss over NGED's 13 delivery levels, in points of effective capacity (series 27 384.3 MW,
series 28 170.9 MW). Counted rows have a lead above 0 and up to 120 hours from the 12:00 UTC origin
and a valid time before 2026-07-01.

**Strata.** Every stratum is a top decile, per series, over the counted rows of every development
fold, with thresholds shared by all models. The two strata defined by the forecast are the ENS-mean
short-wave of the run issued for the origin, and the clear-sky index (that short-wave over the
clear-sky short-wave `GHI_cs`, where `GHI_cs` is at least 200 W/m2). The outcome stratum, the top
decile of PV_Live's load factor at the valid time, is always reported beside them.

**Contrasts.** A contrast's point estimate is the difference in mean CRPS of two models. Its
interval is the point plus or minus `Z_FAMILY` (2.2414) times the square root of the month-block
bootstrap variance (20,000 resamples of whole origin months) plus the delete-one-seed jackknife
variance, paired by seed (`e00751_stats.contrast`). Q1 is Ca minus Ta; G(Ca) is Ca minus RL; both
are also computed with Ca-cut in place of Ca.

Output under `<763 root>/scores/`: `metrics.parquet` (per model, series, and stratum),
`contrasts.json`, `per_fold.parquet`, `blocks.json`, and `meta.json`.

Usage: python e00763_score.py [--months ...] [--seeds ...]
"""

import argparse
import json
import os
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

MODELS: Final[tuple[str, ...]] = (common.CONTROL, "Ca", "Ta", common.CUT_MODEL)
STRATA: Final[tuple[str, ...]] = ("all", "sunny_sw", "sunny_csi", "outcome")
KEYS: Final[list[str]] = list(s753.KEYS)
LEVELS_COLUMNS: Final[tuple[str, ...]] = tuple(k740.DELIVERY_COLUMNS)
LEAD_12_36: Final[tuple[int, int]] = (12 * 60, 36 * 60)
"""The lead band in minutes whose normalised MAE of the median is reported beside all leads."""
SUM_COLUMNS: Final[tuple[str, ...]] = (
    "crps13", "abs_err", "in90", "below_q01", "below_q05", "above_q95", "above_q99",
    "pinball_q01", "pinball_q05", "pinball_q95", "pinball_q99",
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


def metric_sums(
    *, q: np.ndarray, y: np.ndarray, lead: np.ndarray, mask: dict[str, np.ndarray]
) -> dict[str, dict[str, float]]:
    """Return, per stratum, the sums of the row metrics of one forecast (and the 12 to 36 h MAE)."""
    metrics = s753.row_metrics(q=np.sort(q, axis=1), y=y)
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


def score(*, months: tuple[str, ...], seeds: tuple[int, ...]) -> None:
    """Score every development fold, model by model, and write the interim tables."""
    os.environ["E753_ROOT"] = str(common.DATA_DIR.parent / E753_DATA_NAME)
    check_roots()
    k740.observed_path = lambda *, arm: k751.E740_OBSERVED
    for month in months:
        assert_scored_fold(month=month)
    truth, capacity = s753.truth_and_capacity()
    models = [m for m in MODELS if (common.model_dir(model=m)).is_dir()]
    contexts = {m: fold_context(month=m, seeds=seeds, truth=truth) for m in months}
    pooled: dict[int, dict[str, list[np.ndarray]]] = {
        s: {"sw": [], "csi": [], "lf": []} for s in common.SERIES
    }
    values: dict[str, dict[str, np.ndarray]] = {}
    for month, (_ref, keys, _obs, counted) in contexts.items():
        values[month] = row_strata(keys=keys)
        for series in common.SERIES:
            rows = counted & (keys["time_series_id"] == series).to_numpy()
            for name, array in values[month].items():
                pooled[series][name].append(array[rows])
    limit = thresholds(pooled=pooled)
    parts: dict[tuple[str, int, str], dict[str, dict[str, Any]]] = {}
    sums: dict[tuple[str, int, str], dict[str, dict[str, float]]] = {}
    centres: dict[str, dict[str, float]] = {}
    for month, (reference, keys, observed, counted) in contexts.items():
        lead = (keys["valid_time"] - keys["power_fcst_init_time"]).dt.total_minutes().to_numpy()
        for model in models:
            stack, mixture = read_stack(model=model, month=month, seeds=seeds, reference=reference)
            for series in common.SERIES:
                rows = counted & (keys["time_series_id"] == series).to_numpy()
                mask = strata_masks(
                    values={n: v[rows] for n, v in values[month].items()}, limit=limit[series]
                )
                q = stack[:, rows, :]
                y = observed[rows]
                for stratum, entry in block_sums(q=q, y=y, mask=mask).items():
                    parts.setdefault((model, series, stratum), {})[month] = entry
                for stratum, entry in metric_sums(
                    q=q.mean(axis=0), y=y, lead=lead[rows], mask=mask
                ).items():
                    sums.setdefault((model, series, stratum), {})[month] = entry
                if mixture is not None:
                    median = np.sort(q.mean(axis=0), axis=1)[:, LEVELS_COLUMNS.index("q50")]
                    gap = float(np.mean(median - mixture[rows]) * 100)
                    centres.setdefault(model, {})[f"{series}|{month}"] = gap
            del stack
        print(f"{month}: scored {len(models)} models of {len(seeds)} seeds", flush=True)
    blocks = {k: blocks_of(parts=v, months=list(months)) for k, v in parts.items()}
    result = contrasts(blocks=blocks)
    out = common.top_root() / "scores"
    out.mkdir(parents=True, exist_ok=True)
    rows_out = []
    for (model, series, stratum), by_month in sums.items():
        total = {
            c: sum(by_month[m][c] for m in months)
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
        ]
    )  # fmt: skip
    per_fold.write_parquet(out / "per_fold.parquet")
    (out / "contrasts.json").write_text(json.dumps(result, indent=1, default=float))
    (out / "blocks.json").write_text(json.dumps(parts, indent=1, default=float))
    meta = {
        "interim": True, "row_set_id": common.ROW_SET_ID_A, "months": list(months),
        "seeds": list(seeds), "models": models, "capacity_mw": capacity,
        "thresholds": {str(s): v for s, v in limit.items()},
        "median_minus_mean_points": centres, "z_family": common.Z_FAMILY,
        "selection_end": str(common.SELECTION_END), "written_utc": datetime.now(tz=UTC).isoformat(),
        "improvement_ca": bool(
            "Q1|28|all" in result
            and "G_Ca|28|all" in result
            and improvement(q1=result["Q1|28|all"]["status"], gap=result["G_Ca|28|all"])
        ),
    }  # fmt: skip
    (out / "meta.json").write_text(json.dumps(meta, indent=1, default=str))
    print(f"wrote {out}", flush=True)


def main() -> None:
    """Parse the arguments and run the scorer under experiment 740's failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=list(common.DEVELOPMENT_MONTHS))
    parser.add_argument("--seeds", nargs="+", type=int, default=list(common.SEEDS))
    args = parser.parse_args()
    common.gate_command(command="score", smoke=common.is_smoke(), script=Path(__file__).name)
    raise SystemExit(
        k740.run_guarded(
            phase="score 763",
            arm="Ca0",
            main=lambda: score(months=tuple(args.months), seeds=tuple(args.seeds)),
        )
    )


if __name__ == "__main__":
    main()
