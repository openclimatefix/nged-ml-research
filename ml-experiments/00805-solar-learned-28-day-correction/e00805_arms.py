"""Build the feature table and fit the combiners of experiment 805, fold by fold.

- **Tables.** E0's seed-averaged quantile tables of 24 monthly refits: the 8 extra refits
  (2024-12 to 2025-07, written by experiment 795's fit script into this experiment's folder) and
  experiment 795's 16 refits (2025-08 to 2026-11).
- **Features.** `e00805_features` builds the past-error features of every (farm, run) and the 25
  features of every scored or training row, cached in `features/rows.parquet`.
- **Folds.** Fold f is origin month f (2025-09 to 2026-11). Its combiner trains on rows from runs
  before f whose valid time is at most the cutoff of f's first run (the run time minus 12 hours),
  and the ridge penalty is chosen by two blocked validations on the last 2 whole months before f.
- **Arms.** `L` (all 25 features, 3 factors), `Lbias` (the multiplier only), `Lnocal` (without the
  month sine and cosine), and `Llate` (trained on runs from 2025-09-01 on, for folds from 2026-03;
  earlier folds repeat `L`). A row whose 28-day window is too short is served as E0 unchanged.

    PYTHONPATH=<folders of experiments 666, 742, 744, 745, 782, 788, 791, 792, 795, and 805> \
        .venv/bin/python ml-experiments/00805-*/e00805_arms.py --part features|arms
"""

import argparse
import hashlib
import json
import time
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import e00666_common as common
import e00792_score as e792
import e00795_common as p795
import e00795_score as e795
import e00805_combiner as combiner
import e00805_common as paths
import e00805_features as features
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

KEYS: Final[list[str]] = features.KEYS
SERVED_COLUMNS: Final[tuple[str, ...]] = (*KEYS, "new_mw", "mean_mw", *common.QUANTILES)
ROWS_PATH: Final[Path] = paths.FEATURE_DIR / "rows.parquet"
RUNS_PATH: Final[Path] = paths.FEATURE_DIR / "runs.parquet"
STAMP_PATH: Final[Path] = paths.FEATURE_DIR / "stamp.json"
QUALITY_PATH: Final[Path] = paths.FEATURE_DIR / "extra_refit_quality.json"
SCRIPTS: Final[tuple[str, ...]] = (
    "e00805_common.py",
    "e00805_features.py",
    "e00805_combiner.py",
    "e00805_arms.py",
)


def code_hash() -> str:
    """Return the SHA-256 of this experiment's feature and combiner code."""
    digest = hashlib.sha256()
    for name in SCRIPTS:
        digest.update((paths.CODE_DIR / name).read_bytes())
    return digest.hexdigest()


def fit_root(*, refit: datetime) -> Path:
    """Return the fits folder that holds E0's tables of `refit`."""
    return paths.EXTRA_FIT_DIR if refit in paths.EXTRA_REFITS else p795.FIT_DIR


def e0_tables(*, seeds: list[int] | None = None) -> dict[datetime, pl.DataFrame]:
    """Return E0's seed-averaged table of every refit (24), each for its own month of runs."""
    use = list(paths.SEEDS_795) if seeds is None else seeds
    return {
        refit: e795.served(family="E0", refit=refit, seeds=use, root=fit_root(refit=refit))
        for refit in paths.ALL_REFITS
    }


def sites() -> list[str]:
    """Return the six farms' site identifiers."""
    return pv_sites()["site"].to_list()


def months_with_rows() -> list[date]:
    """Return the origin months whose rows are built: 2025-01 to 2026-11."""
    first = paths.FIRST_TRAIN_MONTH
    out = [first]
    while out[-1] < paths.LAST_ROW_MONTH:
        out.append(p795.month_add(start=out[-1], months=1))
    return out


def monthly_crps(*, frame: pl.DataFrame, tables: dict[datetime, pl.DataFrame]) -> dict[str, float]:
    """Return E0's mean daylight CRPS in points of capacity for every month of `frame`."""
    out: dict[str, float] = {}
    for month in sorted(frame["month_start"].unique().to_list()):
        rows = frame.filter(pl.col("month_start") == month)
        stats = e792.arm_statistics(rows=rows, served=tables[paths.month_start(month=month)])
        out[f"{month:%Y-%m}"] = float(stats.select(pl.col("crps").mean()).item())
    return out


def extra_refit_quality(*, crps: dict[str, float]) -> dict[str, Any]:
    """Flag and drop extra-refit months whose E0 CRPS is far above the median over block Y."""
    scored = [f"{m:%Y-%m}" for m in paths.Y_MONTHS if f"{m:%Y-%m}" in crps]
    median = float(np.median([crps[m] for m in scored]))
    extra_months = [f"{r:%Y-%m}" for r in paths.EXTRA_REFITS[1:]]
    # The first extra refit only feeds windows, and its month holds no training rows.
    flagged = [m for m in extra_months if crps[m] > paths.EXTRA_REFIT_FLAG_FACTOR * median]
    dropped = [m for m in extra_months if crps[m] > paths.EXTRA_REFIT_DROP_FACTOR * median]
    return {
        "median_crps_Y": median,
        "monthly_crps": crps,
        "flagged": flagged,
        "dropped": dropped,
    }


def build_features() -> None:
    """Build and cache the run features and the row features of every month with rows."""
    tables = e0_tables()
    runs = features.run_features(tables=list(tables.values()))
    months = months_with_rows()
    refits = [paths.month_start(month=m) for m in months]
    base = e792.base_rows(refits=refits, sites=sites())
    served = pl.concat([tables[r] for r in refits])
    frame = features.row_features(rows=base, runs=runs, served=served)
    quality = extra_refit_quality(crps=monthly_crps(frame=base, tables=tables))
    paths.FEATURE_DIR.mkdir(parents=True, exist_ok=True)
    runs.write_parquet(RUNS_PATH)
    frame.write_parquet(ROWS_PATH)
    QUALITY_PATH.write_text(json.dumps(quality, indent=2))
    STAMP_PATH.write_text(json.dumps({"code_hash": code_hash(), "rows": frame.height}))
    print(f"features: {frame.height:,} rows, {runs.height:,} runs; {quality}", flush=True)


def load_rows() -> pl.DataFrame:
    """Return the cached feature table, refusing one built by other code."""
    stamp = json.loads(STAMP_PATH.read_text())
    if stamp["code_hash"] != code_hash():
        msg = "the feature table was built by other code; rerun --part features"
        raise RuntimeError(msg)
    return pl.read_parquet(ROWS_PATH)


def arrays(*, frame: pl.DataFrame, names: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Return the model arrays of rows: features, E0 quantiles, outcome, and cap, in points."""
    cap = frame["cap_mw"].to_numpy()
    return {
        "x": frame.select(list(names)).to_numpy(),
        "q": frame.select(list(common.QUANTILES)).to_numpy() / cap[:, None] * 100.0,
        "y": frame["actual"].to_numpy() * 100.0,
        "ub": frame["new_mw"].to_numpy() / cap * 100.0,
    }


def arm_spec(*, arm: str) -> tuple[tuple[str, ...], int]:
    """Return the feature names and the output count of an arm."""
    if arm == "Lnocal":
        return paths.FEATURES_NOCAL, 3
    if arm == "Lbias":
        return paths.FEATURES, 1
    return paths.FEATURES, 3


def train_mask(*, frame: pl.DataFrame, first_run: datetime, late: bool, dropped: list[str]) -> Any:
    """Return the mask of rows a combiner may train on before the run `first_run`.

    A row trains only if its run is before `first_run`, its valid time is at most the cutoff of
    `first_run` (the run time minus 12 hours), its 28-day window is long enough, and its month is
    not a dropped extra-refit month.
    """
    cutoff = first_run - timedelta(hours=paths.RUN_TO_ORIGIN_HOURS)
    mask = (
        (pl.col("init_time") < first_run) & (pl.col("time") <= cutoff) & pl.col("valid28")
    ) & ~pl.col("month_start").is_in([date.fromisoformat(f"{m}-01") for m in dropped])
    if late:
        mask &= pl.col("init_time") >= paths.LATE_TRAIN_START
    return mask


def choose_lambda(
    *, frame: pl.DataFrame, fold: date, arm: str, late: bool, dropped: list[str]
) -> tuple[float, dict[str, Any]]:
    """Return the λ with the smallest blocked validation loss, and the grid of losses."""
    names, outputs = arm_spec(arm=arm)
    first_run = paths.month_start(month=fold)
    cutoff = first_run - timedelta(hours=paths.RUN_TO_ORIGIN_HOURS)
    blocks = [p795.month_add(start=fold, months=-k) for k in range(paths.VALIDATION_BLOCKS, 0, -1)]
    grid: dict[float, list[float]] = {lam: [] for lam in paths.LAMBDAS}
    shrinkage: dict[float, list[tuple[int, float]]] = {lam: [] for lam in paths.LAMBDAS}
    history: dict[float, dict[str, Any]] = {}
    for block in blocks:
        start = paths.month_start(month=block)
        train = frame.filter(train_mask(frame=frame, first_run=start, late=late, dropped=dropped))
        val = frame.filter(
            (pl.col("month_start") == block) & (pl.col("time") <= cutoff) & pl.col("valid28")
        )
        if train.height == 0 or val.height == 0:
            continue
        a_train, a_val = arrays(frame=train, names=names), arrays(frame=val, names=names)
        for lam in paths.LAMBDAS:
            model = combiner.fit(
                x=a_train["x"],
                q=a_train["q"],
                y=a_train["y"],
                upper_bound=a_train["ub"],
                lam=lam,
                outputs=outputs,
                validation=a_val,
            )
            history[lam] = {
                "block": f"{block:%Y-%m}",
                "step_every": paths.HISTORY_EVERY,
                "train": model.record["train_loss_history"],
                "validation": model.record["validation_loss_history"],
            }
            shrinkage[lam].append(
                (int((np.abs(model.weights) > 0.05).sum()), float(np.abs(model.weights).max()))
            )
            grid[lam].append(
                combiner.validation_loss(
                    model=model,
                    x=a_val["x"],
                    q=a_val["q"],
                    y=a_val["y"],
                    upper_bound=a_val["ub"],
                )
            )
    scored = {lam: float(np.mean(v)) for lam, v in grid.items() if v}
    if not scored:
        msg = f"fold {fold:%Y-%m} arm {arm}: no validation block had rows"
        raise ValueError(msg)
    best = min(scored, key=lambda lam: scored[lam])
    return best, {
        f"{lam}": {
            "validation_loss": v,
            "weights_above_0.05_by_block": [n for n, _ in shrinkage[lam]],
            "max_abs_weight_by_block": [m for _, m in shrinkage[lam]],
            "loss_history_last_block": history.get(lam),
        }
        for lam, v in scored.items()
    }


def serve(*, model: combiner.Fit, frame: pl.DataFrame, names: tuple[str, ...]) -> pl.DataFrame:
    """Return the served-format table of a fold's rows under a fitted combiner.

    A row with `valid28` false keeps E0's quantiles and mean unchanged.
    """
    a = arrays(frame=frame, names=names)
    out = combiner.predict(model=model, x=a["x"], q=a["q"], upper_bound=a["ub"])
    cap = frame["cap_mw"].to_numpy()
    mw = np.sort(out * cap[:, None] / 100.0, axis=1)
    original = frame.select(list(common.QUANTILES)).to_numpy()
    valid = frame["valid28"].to_numpy()
    mw = np.where(valid[:, None], mw, original)
    median_old = original[:, combiner.Q50]
    ratio = np.where(
        valid & (median_old > 0),
        mw[:, combiner.Q50] / np.where(median_old > 0, median_old, 1.0),
        1.0,
    )
    return (
        frame.select(*KEYS, "new_mw")
        .with_columns(
            mean_mw=frame["mean_mw"] * pl.Series(ratio),
            **{q: pl.Series(mw[:, i]) for i, q in enumerate(common.QUANTILES)},
        )
        .select(*SERVED_COLUMNS)
    )


def write_arm(*, arm: str, fold: date, table: pl.DataFrame) -> None:
    """Write one arm's served table of one fold atomically."""
    path = paths.ARM_DIR / arm / f"refit={fold:%Y-%m-%d}.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    table.write_parquet(tmp)
    tmp.replace(path)


def counts(*, frame: pl.DataFrame) -> dict[str, int]:
    """Return a training set's rows, origin-days, and farm-days."""
    return {
        "rows": frame.height,
        "origin_days": frame["init_time"].n_unique(),
        "farm_days": frame.select("time_series_id", "init_time").unique().height,
    }


def fit_folds(*, folds: list[date], arms: tuple[str, ...]) -> None:
    """Fit every arm at every fold, write its served table, and record weights and counts."""
    frame = load_rows()
    quality = json.loads(QUALITY_PATH.read_text())
    dropped: list[str] = quality["dropped"]
    for fold in folds:
        first_run = paths.month_start(month=fold)
        target = frame.filter(pl.col("month_start") == fold)
        for arm in arms:
            late = arm == "Llate"
            if late and fold < paths.LATE_FOLDS_FROM:
                continue
            started = time.time()
            names, outputs = arm_spec(arm=arm)
            lam, grid = choose_lambda(frame=frame, fold=fold, arm=arm, late=late, dropped=dropped)
            train = frame.filter(
                train_mask(frame=frame, first_run=first_run, late=late, dropped=dropped)
            )
            a = arrays(frame=train, names=names)
            model = combiner.fit(
                x=a["x"], q=a["q"], y=a["y"], upper_bound=a["ub"], lam=lam, outputs=outputs
            )
            write_arm(arm=arm, fold=fold, table=serve(model=model, frame=target, names=names))
            weights = model.weights * 1.0
            record = {
                "arm": arm,
                "fold": f"{fold:%Y-%m}",
                "features": list(names),
                "lambda": lam,
                "validation_loss_by_lambda": grid,
                "training": counts(frame=train),
                "scored_rows": target.height,
                "rows_served_as_E0": int((~target["valid28"]).sum()),
                "max_abs_weight": float(np.abs(weights).max()),
                "weights_scaled": weights.tolist(),
                "intercept": model.intercept.tolist(),
                "scale": model.scale.tolist(),
                "weights_above_0.05": int((np.abs(weights) > 0.05).sum()),
                "fit": model.record,
                "seconds": time.time() - started,
            }
            out = paths.COMBINER_DIR / arm / f"fold={fold:%Y-%m}.json"
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_text(json.dumps(record, indent=2))
            print(
                f"{arm} fold {fold:%Y-%m}: λ {lam}, {record['training']}, "
                f"{record['weights_above_0.05']} weights above 0.05, "
                f"converged {model.record['converged']}, {record['seconds']:.0f} s",
                flush=True,
            )
    # `Llate` repeats `L` before its first fold so that every scored month has a table.
    if "Llate" in arms:
        for fold in folds:
            if fold < paths.LATE_FOLDS_FROM:
                source = paths.ARM_DIR / "L" / f"refit={fold:%Y-%m-%d}.parquet"
                write_arm(arm="Llate", fold=fold, table=pl.read_parquet(source))


def main() -> None:
    """Build the features or fit the arms."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("features", "arms"), required=True)
    parser.add_argument("--folds", nargs="+", default=None, help="Fold months, YYYY-MM.")
    parser.add_argument(
        "--arms", nargs="+", choices=paths.ARMS_FITTED, default=list(paths.ARMS_FITTED)
    )
    args = parser.parse_args()
    if args.part == "features":
        build_features()
        return
    folds = (
        [date.fromisoformat(f"{m}-01") for m in args.folds]
        if args.folds
        else list(paths.FOLD_MONTHS)
    )
    fit_folds(folds=folds, arms=tuple(args.arms))


if __name__ == "__main__":
    paths.guarded_main(main)
