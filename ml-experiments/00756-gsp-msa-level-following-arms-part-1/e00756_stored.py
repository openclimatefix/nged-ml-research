# ruff: noqa: E501
"""Experiment 756: readings that the loss tables cannot hold, computed from the stored forecasts (CPU).

The per-row loss tables of `e00756_score.py` hold one number per row and model, so they cannot give
three readings of the report. This script computes them from the stored forecasts, one fold at a
time, on the same aligned rows as the scorer, and writes `scores/stored/<kind>/<month>.parquet`:

- `oracle`: the level-swing oracle of experiment 748. Per model, series, and fold, the mean error of
  the median (the median forecast minus the reading), and the 13-level CRPS before and after every
  quantile of the fold is shifted by minus that mean error. The oracle gain is the difference. The
  shift reads the fold's own readings, so it is a hindsight bound and never a forecast.
- `gap`: the mean forecast minus the median forecast, in points of capacity.
- `camszero`: for each arm that has a CAMS-zero forecast of every seed, the 13-level CRPS of the
  seed average with the CAMS columns zeroed and as fitted, on the same rows.
- `tails`: the loss in the tails of the readings, and in cold winter nights. The groups are the
  lowest and the highest `TAIL_QUANTILE` of each series' readings in the selection months, and the
  night half-hours of December to February whose ERA5 2 m temperature is in the coldest
  `COLD_NIGHT_QUANTILE` of such half-hours.

It also writes `scores/truth.parquet` (the cleaned readings as a share of capacity), so that the
figures read stored files only.

Only rows with a valid time before `SELECTION_END` reach these tables. Usage:
`python e00756_stored.py [--months ...]`.
"""

import argparse
from pathlib import Path
from typing import Any, Final

import e00740_score as k740score  # ty: ignore[unresolved-import]
import e00753_score as s753  # ty: ignore[unresolved-import]
import e00756_common as mine
import e00756_level as level
import e00756_score as score
import numpy as np
import polars as pl

GRID_START_US: Final[int] = 1_567_296_000_000_000
"""2019-09-01 00:00 UTC, experiment 422's grid start."""
STEP_US: Final[int] = 1_800_000_000
TAIL_GROUPS: Final[tuple[str, ...]] = (
    "lowest 5% of readings",
    "highest 5% of readings",
    "cold winter nights",
)
Q50: Final[int] = mine.DELIVERY_COLUMNS.index("q50")
Q01: Final[int] = mine.DELIVERY_COLUMNS.index("q01")
Q99: Final[int] = mine.DELIVERY_COLUMNS.index("q99")


def stored_dir() -> Path:
    """Return the folder of the stored readings."""
    return mine.DATA_DIR / "scores" / "stored"


def oracle_reading(*, q: np.ndarray, y: np.ndarray) -> dict[str, float]:
    """Return the level-swing oracle of one model, series, and fold.

    Args:
        q: The 13 quantiles per row, shape (rows, 13), share of capacity, sorted.
        y: The reading per row, share of capacity.

    Returns:
        The row count, the mean error of the median in points of capacity, and the sums of the
        13-level CRPS (points) of the forecast and of the forecast shifted by minus that mean error.
    """
    shift = float(np.mean(q[:, Q50] - y))
    return {
        "rows": float(len(y)),
        "mean_err_points": shift * 100,
        "crps_sum": float(s753.crps_of(q=q, y=y).sum()),
        "crps_shifted_sum": float(s753.crps_of(q=q - shift, y=y).sum()),
    }


def tail_masks(
    *, y: np.ndarray, night_winter_temperature: np.ndarray, low: float, high: float, cold: float
) -> dict[str, np.ndarray]:
    """Return the three tail groups as row masks.

    Args:
        y: The readings (share of capacity).
        night_winter_temperature: Each row's ERA5 temperature where the row is a winter night
            half-hour, else NaN.
        low: The reading below which a row is in the lowest tail.
        high: The reading above which a row is in the highest tail.
        cold: The temperature at or below which a winter night half-hour is cold.

    Returns:
        A mask per name of `TAIL_GROUPS`.
    """
    return {
        TAIL_GROUPS[0]: y <= low,
        TAIL_GROUPS[1]: y >= high,
        TAIL_GROUPS[2]: np.isfinite(night_winter_temperature) & (night_winter_temperature <= cold),
    }


def tail_reading(*, q: np.ndarray, y: np.ndarray, mask: np.ndarray) -> dict[str, float]:
    """Return the sums of a model's losses over one tail group of rows."""
    if not mask.any():
        return {
            "rows": 0.0, "crps_sum": 0.0, "err_sum": 0.0, "abs_err_sum": 0.0,
            "below_q01": 0.0, "above_q99": 0.0,
        }  # fmt: skip
    qm, ym = q[mask], y[mask]
    error = (qm[:, Q50] - ym) * 100
    return {
        "rows": float(mask.sum()),
        "crps_sum": float(s753.crps_of(q=qm, y=ym).sum()),
        "err_sum": float(error.sum()),
        "abs_err_sum": float(np.abs(error).sum()),
        "below_q01": float((ym < qm[:, Q01]).sum()),
        "above_q99": float((ym > qm[:, Q99]).sum()),
    }


def read_means(*, month: str, keys: pl.DataFrame, models: tuple[str, ...]) -> dict[str, np.ndarray]:
    """Return each model's seed-averaged mixture mean on the rows `keys`, share of capacity.

    Args:
        month: The fold.
        keys: The aligned rows of `score.load_fold`.
        models: The models whose forecast files hold a `mean` column (the arms and arm R).

    Returns:
        The mean per row of each model, averaged over its seeds.

    Raises:
        score.ScoringError: If a file lacks a key of `keys` or a mean.
    """
    indexed = keys.with_row_index("row")
    out: dict[str, np.ndarray] = {}
    for model in models:
        total = np.zeros(keys.height)
        for seed in score.MODEL_SEEDS[model]:
            frame = k740score.scored_window(
                frame=pl.read_parquet(score.model_path(model=model, month=month, seed=seed))
            ).select(*score.KEYS, "mean")
            aligned = indexed.join(frame, on=score.KEYS, how="left", validate="1:1").sort("row")
            values = aligned["mean"].to_numpy().astype(np.float64)
            if not np.isfinite(values).all():
                msg = f"{month} {model} s{seed}: a mean is missing for a key of the intersection"
                raise score.ScoringError(msg)
            total += values
        out[model] = total / len(score.MODEL_SEEDS[model])
    return out


def winter_night_temperature(*, valid_us: np.ndarray, series_row: int) -> np.ndarray:
    """Return the ERA5 temperature at winter-night valid times and NaN elsewhere.

    The temperature comes from the dense raw weather array that the adapter built under the data
    root. Where that array is absent (a smoke run before the adapter ran) every value is NaN and the
    cold-night group is empty.
    """
    path = mine.DATA_DIR / "cache" / "dense_raw.npy"
    out = np.full(len(valid_us), np.nan)
    if not path.exists():
        return out
    raw = np.load(path, mmap_mode="r")
    month = valid_us.astype("datetime64[us]").astype("datetime64[M]").astype(int) % 12 + 1
    is_night = np.asarray(level.night_mask(token_end_us=valid_us))
    winter = np.isin(month, mine.WINTER_MONTHS) & is_night
    index = (valid_us - GRID_START_US) // STEP_US
    ok = winter & (index >= 0) & (index < raw.shape[1])
    out[ok] = np.asarray(raw[series_row])[index[ok], mine.TEMPERATURE_COLUMN]
    return out


def cold_threshold(*, series_row: int, selection_us: np.ndarray) -> float:
    """Return the temperature of the coldest `COLD_NIGHT_QUANTILE` of winter-night half-hours."""
    values = winter_night_temperature(valid_us=selection_us, series_row=series_row)
    finite = values[np.isfinite(values)]
    return float(np.quantile(finite, mine.COLD_NIGHT_QUANTILE)) if len(finite) else float("nan")


def tail_thresholds(*, truth: pl.DataFrame) -> dict[int, dict[str, float]]:
    """Return, per series, the reading thresholds of the two tails and the cold-night temperature.

    The thresholds read every cleaned reading of the selection months (valid times from 2025-11-01
    to before `SELECTION_END`) so that they do not depend on which folds a call scores.
    """
    out: dict[int, dict[str, float]] = {}
    selection_end = pl.lit(mine.SELECTION_END).str.to_datetime(time_zone="UTC", time_unit="us")
    for row, series in enumerate(mine.SERIES):
        sub = truth.filter(
            pl.col("time_series_id") == series,
            pl.col("valid_time")
            >= pl.lit("2025-11-01").str.to_datetime(time_zone="UTC", time_unit="us"),
            pl.col("valid_time") < selection_end,
        )
        y = sub["observed"].to_numpy()
        valid_us = sub["valid_time"].dt.epoch("us").to_numpy()
        out[series] = {
            "low": float(np.quantile(y, mine.TAIL_QUANTILE)),
            "high": float(np.quantile(y, 1 - mine.TAIL_QUANTILE)),
            "cold": cold_threshold(series_row=row, selection_us=valid_us),
        }
    return out


def camszero_reading(
    *, month: str, keys: pl.DataFrame, take: dict[int, np.ndarray], y: dict[int, np.ndarray],
    quantiles: dict[str, np.ndarray],
) -> list[dict[str, Any]]:  # fmt: skip
    """Return the CRPS sums of each arm's seed average as fitted and with the CAMS columns zeroed.

    Args:
        month: The fold.
        keys: The aligned rows.
        take: Per series, the mask of the scored selection rows.
        y: Per series, the readings on those rows.
        quantiles: The fitted forecasts per model, shape (seeds, rows, 13).

    Returns:
        One row per arm with a CAMS-zero file for every seed and per series. An arm without such
        files gives no row.
    """
    indexed = keys.with_row_index("row")
    rows: list[dict[str, Any]] = []
    for arm in mine.ARMS:
        paths = [
            mine.forecast_path(arm=arm, fold=month, seed=seed, variant="camszero")
            for seed in mine.SEEDS
        ]
        if arm not in quantiles or not all(p.exists() for p in paths):
            continue
        zeroed = np.zeros_like(quantiles[arm])
        for i, path in enumerate(paths):
            frame = s753.read_window(path=path)
            aligned = indexed.join(frame, on=score.KEYS, how="left", validate="1:1").sort("row")
            zeroed[i] = aligned.select(mine.DELIVERY_COLUMNS).to_numpy().astype(np.float64)
        if not np.isfinite(zeroed).all():
            msg = f"{month} {arm}: the CAMS-zero forecasts lack a key of the intersection"
            raise score.ScoringError(msg)
        for series in mine.SERIES:
            mask = take[series]
            base = np.sort(quantiles[arm].mean(axis=0)[mask], axis=1)
            zero = np.sort(zeroed.mean(axis=0)[mask], axis=1)
            rows.append(
                {
                    "model": f"{arm}_avg", "time_series_id": series, "month": month,
                    "rows": float(mask.sum()),
                    "crps_sum": float(s753.crps_of(q=base, y=y[series]).sum()),
                    "crps_zero_sum": float(s753.crps_of(q=zero, y=y[series]).sum()),
                }
            )  # fmt: skip
    return rows


def fold_tables(
    *, month: str, truth: pl.DataFrame, thresholds: dict[int, dict[str, float]]
) -> dict[str, pl.DataFrame]:
    """Return the oracle, gap, and tail tables of one fold, on its selection rows."""
    keys, quantiles, _baselines, observed, _dropped = score.load_fold(month=month, truth=truth)
    models = tuple(quantiles)
    means = read_means(month=month, keys=keys, models=models)
    selection = (keys["valid_time"] < score.SELECTION_END_UTC).to_numpy()
    valid_us = keys["valid_time"].dt.epoch("us").to_numpy()
    oracle: list[dict[str, Any]] = []
    gap: list[dict[str, Any]] = []
    tails: list[dict[str, Any]] = []
    take_by_series: dict[int, np.ndarray] = {}
    y_by_series: dict[int, np.ndarray] = {}
    for row, series in enumerate(mine.SERIES):
        take = (keys["time_series_id"] == series).to_numpy() & np.isfinite(observed) & selection
        if not take.any():
            continue
        y = observed[take]
        take_by_series[series], y_by_series[series] = take, y
        masks = tail_masks(
            y=y,
            night_winter_temperature=winter_night_temperature(valid_us=valid_us[take], series_row=row),
            low=thresholds[series]["low"], high=thresholds[series]["high"],
            cold=thresholds[series]["cold"],
        )  # fmt: skip
        for model in models:
            q = np.sort(quantiles[model].mean(axis=0)[take], axis=1)
            base = {"model": f"{model}_avg", "time_series_id": series, "month": month}
            oracle.append({**base, **oracle_reading(q=q, y=y)})
            gap.append(
                {
                    **base,
                    "rows": float(len(y)),
                    "mean_minus_median_sum": float(((means[model][take] - q[:, Q50]) * 100).sum()),
                }
            )
            tails.extend(
                {**base, "group": name, **tail_reading(q=q, y=y, mask=mask)}
                for name, mask in masks.items()
            )
    zero = camszero_reading(
        month=month, keys=keys, take=take_by_series, y=y_by_series, quantiles=quantiles
    )
    schema = {"time_series_id": pl.Int32}
    return {
        "camszero": pl.DataFrame(zero, schema_overrides=schema),
        "oracle": pl.DataFrame(oracle, schema_overrides=schema),
        "gap": pl.DataFrame(gap, schema_overrides=schema),
        "tails": pl.DataFrame(tails, schema_overrides=schema),
    }


def read_stored(*, kind: str) -> pl.DataFrame | None:
    """Return every fold's stored table of one kind, or None when none was written."""
    paths = sorted((stored_dir() / kind).glob("*.parquet"))
    frames = [pl.read_parquet(p) for p in paths]
    frames = [f for f in frames if f.width]
    return pl.concat(frames, how="diagonal") if frames else None


def oracle_by_model(*, oracle: pl.DataFrame, series: int) -> dict[str, dict[str, float]]:
    """Return per model the oracle gain, the CRPS, and the spread of the monthly mean error.

    Args:
        oracle: The stored `oracle` tables of every fold.
        series: The series.

    Returns:
        Per model: `crps` (points), `oracle_crps` (CRPS after the monthly shifts), `oracle_gain`,
        `monthly_mean_err_sd` (the standard deviation over folds of the mean error of the median,
        points), and the number of folds.
    """
    out: dict[str, dict[str, float]] = {}
    sub = oracle.filter(pl.col("time_series_id") == series)
    for model in sorted(sub["model"].unique().to_list()):
        part = sub.filter(pl.col("model") == model)
        rows = float(part["rows"].sum())
        crps = float(part["crps_sum"].sum()) / rows
        shifted = float(part["crps_shifted_sum"].sum()) / rows
        errors = part["mean_err_points"].to_numpy()
        out[model] = {
            "crps": crps,
            "oracle_crps": shifted,
            "oracle_gain": crps - shifted,
            "monthly_mean_err_sd": float(errors.std(ddof=1)) if len(errors) > 1 else float("nan"),
            "folds": float(len(errors)),
        }
    return out


def shrinks_level_swing(*, reading: dict[str, dict[str, float]], model: str, control: str) -> bool:
    """Return whether a model shrinks the level swing.

    The model shrinks it if its oracle gain is under 0.25 and its CRPS is not above the control's.
    """
    return (
        reading[model]["oracle_gain"] < mine.ORACLE_SHRINK_BELOW
        and reading[model]["crps"] <= reading[control]["crps"]
    )


def mean_gap_by_model(*, gap: pl.DataFrame) -> pl.DataFrame:
    """Return the mean forecast minus the median forecast per model and series, in points of capacity."""
    return (
        gap.group_by("time_series_id", "model")
        .agg(rows=pl.col("rows").sum(), total=pl.col("mean_minus_median_sum").sum())
        .with_columns(mean_minus_median=pl.col("total") / pl.col("rows"))
        .select("time_series_id", "model", "rows", "mean_minus_median")
        .sort("time_series_id", "model")
    )


def tail_table(*, tails: pl.DataFrame) -> pl.DataFrame:
    """Return per series, group, and model the CRPS, the mean error, and the q01 and q99 miss shares."""
    return (
        tails.group_by("time_series_id", "group", "model")
        .agg(pl.col("rows", "crps_sum", "err_sum", "abs_err_sum", "below_q01", "above_q99").sum())
        .filter(pl.col("rows") > 0)
        .select(
            "time_series_id", "group", "model", "rows",
            crps=pl.col("crps_sum") / pl.col("rows"),
            mean_err_points=pl.col("err_sum") / pl.col("rows"),
            mae_points=pl.col("abs_err_sum") / pl.col("rows"),
            below_q01=pl.col("below_q01") / pl.col("rows"),
            above_q99=pl.col("above_q99") / pl.col("rows"),
        )
        .sort("time_series_id", "group", "model")
    )  # fmt: skip


def camszero_by_model(*, camszero: pl.DataFrame) -> pl.DataFrame:
    """Return per arm and series the CRPS as fitted, with the CAMS columns zeroed, and their difference."""
    return (
        camszero.group_by("time_series_id", "model")
        .agg(pl.col("rows", "crps_sum", "crps_zero_sum").sum())
        .select(
            "time_series_id", "model",
            crps=pl.col("crps_sum") / pl.col("rows"),
            crps_zero=pl.col("crps_zero_sum") / pl.col("rows"),
            zero_minus_fitted=(pl.col("crps_zero_sum") - pl.col("crps_sum")) / pl.col("rows"),
        )
        .sort("time_series_id", "model")
    )  # fmt: skip


def write_all(*, months: list[str]) -> None:
    """Write the truth and the three tables of every fold."""
    truth, _capacity = score.truth_and_capacity()
    out = mine.DATA_DIR / "scores"
    score.write_atomic(frame=truth, target=out / "truth.parquet")
    thresholds = tail_thresholds(truth=truth)
    print(f"tail thresholds: {thresholds}", flush=True)
    for month in months:
        for kind, frame in fold_tables(month=month, truth=truth, thresholds=thresholds).items():
            score.write_atomic(frame=frame, target=stored_dir() / kind / f"{month}.parquet")
        print(f"{month}: stored readings written", flush=True)


def main() -> None:
    """Parse the arguments and write the stored readings under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--months", nargs="+", default=None)
    args = parser.parse_args()
    months = args.months or ([mine.SMOKE_FOLD] if mine.is_smoke() else list(mine.FOLDS))
    raise SystemExit(
        mine.run_guarded(phase="stored", arm="-", main=lambda: write_all(months=months))
    )


if __name__ == "__main__":
    main()
