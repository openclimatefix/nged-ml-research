# ruff: noqa: E501
"""Experiment 757: where each arm moves the median, and how much of the gain a shift reproduces (CPU).

Run with `PYTHONPATH` holding every experiment folder (`source ml-experiments/00524*/env.sh`) and
with `E755_ROOT` set to this experiment's root and `E00740_ROOT` set to `<757 data>/K` (`gpu.sh`
does, with `E757_ARM=K`). The analyses are descriptive and planned in advance; none of them enters
the verdict. They read the seed-mean forecasts of `S1` (experiment 753's stored arm S, the
control), `SP` (experiment 755's stored arm), and `K`, one model at a time, on the primary rows
(valid within 5 days of the origin) of the selection months, for series 27 and 28 separately.

1. The mean error of the median (forecast minus observed, in MW) in solar hours (09:00 to 15:30
   UTC valid time) and in all other hours, per model, and the difference of each of `SP` and `K`
   from `S1` in the same two sets of hours.
2. The share of each CRPS contrast (K minus S1, SP minus S1, K minus SP) carried by solar-hours
   rows.
3. A reconstruction: the control's 13 quantiles, all moved by one amount per half-hour of the day
   (the mean difference between the arm's median and the control's median at that half-hour), and
   separately by one global amount. The share of the arm's CRPS gain that each shifted control
   reproduces is printed. The shifts are fitted on the same rows they are scored on, so the share
   is an upper bound on what a shift chosen in advance would reproduce.
4. The night rows and 10 equal-count deciles of PV_Live's load factor on daylight rows: the mean
   error of the median and the CRPS contrasts.
5. The Pearson correlation, over origins, between K's CRPS gain over the control and K's mean
   daytime shift of the median.

Output: CSVs under `<757 root>/shift/` and the text in `<757 root>/logs/shift.txt`. In smoke mode
(`E757_SMOKE=1`) the analyses run once on the validation forecasts of fold 2026-03 and seed 0;
every number is smoke-only.

Usage: python e00757_shift.py
"""

import math
from typing import Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00753_columns as columns  # ty: ignore[unresolved-import]
import e00753_common as k753  # ty: ignore[unresolved-import]
import e00753_score as s753  # ty: ignore[unresolved-import]
import e00757_common as mine
import e00757_score as score
import numpy as np
import polars as pl

PRIMARY_OF_SERIES: Final[dict[int, int]] = {28: 0, 27: 1}
"""The network primary of each series, as in experiment 753's checks."""
SOLAR_START_MINUTE: Final[int] = 9 * 60
SOLAR_END_MINUTE: Final[int] = 15 * 60 + 30
CONTRASTS: Final[tuple[tuple[str, str], ...]] = (("K", "S1"), ("SP", "S1"), ("K", "SP"))
ARMS: Final[tuple[str, ...]] = ("SP", "K")
DECILES: Final[int] = 10
LINES: list[str] = []
"""The printed lines, collected for the log."""


def emit(text: str) -> None:
    """Print a line and keep it for the log."""
    print(text, flush=True)
    LINES.append(text)


def fold_rows(
    *,
    month: str,
    seeds: tuple[int, ...],
    truth: pl.DataFrame,
    capacity: dict[int, float],
    labels: np.ndarray,
    grid: dict[str, np.ndarray],
) -> tuple[pl.DataFrame, np.ndarray]:
    """Return one fold's primary selection rows with each model's CRPS and median, and the control's quantiles.

    Args:
        month: The fold.
        seeds: The seeds to average.
        truth: The cleaned observed share of capacity.
        capacity: Each series' capacity in MW.
        labels: PV_Live's scaled load factor of each primary on the grid.
        grid: The solar grid.

    Returns:
        The rows (series, origin, month, minute of the day, load factor, daylight flag, observed
        share, and per model `crps_<m>` and `med_<m>` in points of capacity) and the control's
        quantiles of those rows, shape (rows, 13), share of capacity.
    """
    fold = score.mean_fold(month=month, seeds=seeds, truth=truth, arms=ARMS)
    keys = fold.keys
    lead_days = (
        keys["valid_time"] - keys["power_fcst_init_time"]
    ).dt.total_seconds().to_numpy() / 86400
    keep = (
        np.isfinite(fold.observed)
        & (lead_days <= s753.PRIMARY_MAX_DAYS)
        & (keys["valid_time"] < s753.SELECTION_END_UTC).to_numpy()
    )
    valid = keys["valid_time"].dt.epoch("us").to_numpy()
    index = (valid - int(columns.GRID_START.timestamp() * 1e6)) // 1_800_000_000
    series_of = keys["time_series_id"].to_numpy()
    load_factor = np.full(len(keys), np.nan)
    daylight = np.zeros(len(keys), dtype=bool)
    for series, primary in PRIMARY_OF_SERIES.items():
        rows = (series_of == series) & (index >= 0) & (index < labels.shape[1])
        load_factor[rows] = (
            labels[primary, index[rows]] * k753.LOAD_FACTOR_SCALE[1] + k753.LOAD_FACTOR_SCALE[0]
        )
        daylight[rows] = grid["ghi_cs"][primary, index[rows]] >= k753.DAYLIGHT_FLOOR_W_M2
    y = fold.observed
    columns_out: dict[str, np.ndarray] = {}
    median_at = list(mine.DELIVERY_COLUMNS).index("q50")
    quantiles = {m: np.sort(fold.quantiles[m][0], axis=1) for m in score.MODELS}
    for m, q in quantiles.items():
        crps = np.full(len(keys), np.nan)
        crps[keep] = s753.crps_of(q=q[keep], y=y[keep])
        columns_out[f"crps_{m}"] = crps
        columns_out[f"med_{m}"] = q[:, median_at] * 100
    frame = pl.DataFrame(
        {
            "time_series_id": series_of,
            "origin": keys["power_fcst_init_time"],
            "month": [month] * len(keys),
            "minute": ((valid // 60_000_000) % 1440).astype(np.int64),
            "load_factor": load_factor,
            "daylight": daylight,
            "observed": y * 100,
            **columns_out,
        }
    ).filter(pl.Series(keep))
    return frame, quantiles[score.CONTROL][keep]


def pearson(*, a: np.ndarray, b: np.ndarray) -> float:
    """Return the Pearson correlation of two arrays, NaN if either is constant or has under 3 values."""
    if len(a) < 3 or a.std() == 0 or b.std() == 0:
        return math.nan
    return float(np.corrcoef(a, b)[0, 1])


def error_section(*, rows: pl.DataFrame, capacity: dict[int, float]) -> pl.DataFrame:
    """Return analysis 1: the mean error of the median in solar hours and in other hours, in MW."""
    solar = pl.col("minute").is_between(SOLAR_START_MINUTE, SOLAR_END_MINUTE)
    out = []
    emit("\n=== Analysis 1: mean error of the median (forecast minus observed), MW ===")
    for series in mine.SERIES:
        sub = rows.filter(pl.col("time_series_id") == series)
        for m in score.MODELS:
            error = (pl.col(f"med_{m}") - pl.col("observed")) * capacity[series] / 100
            both = sub.select(
                solar_mw=error.filter(solar).mean(), other_mw=error.filter(~solar).mean()
            ).row(0)
            out.append(
                {"series": series, "model": m, "solar_hours_mw": both[0], "other_mw": both[1]}
            )
            emit(f"series {series}, {m}: solar hours {both[0]:+.3f}; other hours {both[1]:+.3f}")
        by_model = {row["model"]: row for row in out if row["series"] == series}
        for arm in ARMS:
            solar_shift = (
                by_model[arm]["solar_hours_mw"] - by_model[score.CONTROL]["solar_hours_mw"]
            )
            other_shift = by_model[arm]["other_mw"] - by_model[score.CONTROL]["other_mw"]
            out.append(
                {
                    "series": series,
                    "model": f"{arm} minus {score.CONTROL}",
                    "solar_hours_mw": solar_shift,
                    "other_mw": other_shift,
                }
            )
            emit(
                f"series {series}, {arm} minus {score.CONTROL}: solar hours {solar_shift:+.3f}; "
                f"other hours {other_shift:+.3f}"
            )
    return pl.DataFrame(out)


def carried_section(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return analysis 2: the share of each CRPS contrast carried by solar-hours rows."""
    solar = pl.col("minute").is_between(SOLAR_START_MINUTE, SOLAR_END_MINUTE)
    out = []
    emit("\n=== Analysis 2: share of each CRPS contrast carried by solar-hours rows ===")
    for series in mine.SERIES:
        sub = rows.filter(pl.col("time_series_id") == series)
        for a, b in CONTRASTS:
            diff = pl.col(f"crps_{a}") - pl.col(f"crps_{b}")
            total, in_solar, mean = sub.select(
                diff.sum().alias("total"),
                diff.filter(solar).sum().alias("in_solar"),
                diff.mean().alias("mean"),
            ).row(0)
            share = in_solar / total if total else math.nan
            out.append(
                {"series": series, "contrast": f"{a}-{b}", "mean": mean, "solar_share": share}
            )
            emit(
                f"series {series}, {a} minus {b}: mean {mean:+.4f}; solar-hours rows carry "
                f"{share:.2f} of the sum"
            )
    return pl.DataFrame(out)


def reconstruction_section(*, rows: pl.DataFrame, control_q: np.ndarray) -> pl.DataFrame:
    """Return analysis 3: the control's quantiles moved by a per-half-hour shift and by one global shift."""
    out = []
    emit(
        "\n=== Analysis 3: the control shifted by the arm's mean median shift (fitted in sample) ==="
    )
    series_of = rows["time_series_id"].to_numpy()
    y = rows["observed"].to_numpy() / 100
    minute = rows["minute"].to_numpy()
    for series in mine.SERIES:
        mask = series_of == series
        base = control_q[mask]
        for arm in ARMS:
            gain = float(
                (
                    rows[f"crps_{score.CONTROL}"].filter(pl.Series(mask))
                    - rows[f"crps_{arm}"].filter(pl.Series(mask))
                ).mean()  # ty: ignore[invalid-argument-type]
            )
            delta = (
                rows[f"med_{arm}"].to_numpy()[mask] - rows[f"med_{score.CONTROL}"].to_numpy()[mask]
            ) / 100
            shifts: dict[str, np.ndarray] = {"global": np.full(mask.sum(), delta.mean())}
            per_slot = np.zeros(1440)
            for slot in np.unique(minute[mask]):
                per_slot[slot] = delta[minute[mask] == slot].mean()
            shifts["per_half_hour"] = per_slot[minute[mask]]
            for name, shift in shifts.items():
                shifted = s753.crps_of(q=base + shift[:, None], y=y[mask])
                original = s753.crps_of(q=base, y=y[mask])
                reproduced = float((original - shifted).mean())
                share = reproduced / gain if gain else math.nan
                out.append(
                    {
                        "series": series,
                        "arm": arm,
                        "shift": name,
                        "arm_gain": gain,
                        "reproduced_gain": reproduced,
                        "share_reproduced": share,
                    }
                )
                emit(
                    f"series {series}, {arm}: gain over {score.CONTROL} {gain:+.4f}; "
                    f"{name} shift reproduces {reproduced:+.4f} ({share:.2f})"
                )
    return pl.DataFrame(out)


def decile_section(*, rows: pl.DataFrame, capacity: dict[int, float]) -> pl.DataFrame:
    """Return analysis 4: night rows and deciles of PV_Live's load factor on daylight rows."""
    out = []
    emit("\n=== Analysis 4: night rows and deciles of PV_Live's load factor (daylight rows) ===")
    for series in mine.SERIES:
        sub = rows.filter(pl.col("time_series_id") == series)
        known = sub.filter(pl.col("daylight") & pl.col("load_factor").is_finite())
        edges = np.quantile(known["load_factor"].to_numpy(), np.linspace(0, 1, DECILES + 1)[1:-1])
        bins = np.searchsorted(edges, sub["load_factor"].fill_nan(0).to_numpy(), side="right")
        usable = (sub["daylight"] & sub["load_factor"].is_finite()).to_numpy()
        group = np.where(usable, bins + 1, 0)
        sub = sub.with_columns(group=pl.Series(group))
        for g, part in sorted(sub.group_by("group"), key=lambda kv: kv[0][0]):  # ty: ignore[invalid-argument-type]
            label = "night" if g[0] == 0 else f"decile {g[0]}"
            row: dict[str, float | int | str] = {
                "series": series,
                "group": label,
                "rows": part.height,
            }
            text = f"series {series}, {label} ({part.height:,} rows):"
            for m in score.MODELS:
                err = float(((part[f"med_{m}"] - part["observed"]).mean()) * capacity[series] / 100)  # ty: ignore[unsupported-operator]
                row[f"error_mw_{m}"] = err
                text += f" {m} {err:+.3f} MW;"
            for a, b in CONTRASTS:
                c = float((part[f"crps_{a}"] - part[f"crps_{b}"]).mean())  # ty: ignore[invalid-argument-type]
                row[f"crps_{a}_minus_{b}"] = c
                text += f" {a}-{b} {c:+.4f};"
            out.append(row)
            emit(text)
    return pl.DataFrame(out)


def origin_section(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return analysis 5: the correlation over origins of K's CRPS gain with its daytime median shift."""
    out = []
    emit("\n=== Analysis 5: per-origin link between K's CRPS gain and its daytime median shift ===")
    solar = pl.col("minute").is_between(SOLAR_START_MINUTE, SOLAR_END_MINUTE)
    for series in mine.SERIES:
        per_origin = (
            rows.filter(pl.col("time_series_id") == series)
            .group_by("origin")
            .agg(
                gain=(pl.col(f"crps_{score.CONTROL}") - pl.col("crps_K")).mean(),
                shift=(pl.col("med_K") - pl.col(f"med_{score.CONTROL}")).filter(solar).mean(),
            )
            .drop_nulls()
        )
        r = pearson(a=per_origin["gain"].to_numpy(), b=per_origin["shift"].to_numpy())
        out.append({"series": series, "origins": per_origin.height, "pearson": r})
        emit(f"series {series}: Pearson correlation {r:+.3f} over {per_origin.height:,} origins")
    return pl.DataFrame(out)


def run() -> None:
    """Read every fold, run the five analyses, and write the CSVs and the log."""
    mine.bind_root(arm="K")
    score.check_roots()
    seeds = score.active_seeds()
    before = k740.shared_listing()
    with mine.listing_guard():
        truth, capacity = s753.truth_and_capacity()
        labels = columns.pvlive_labels()
        grid = columns.load_solar_grid()
        parts: list[pl.DataFrame] = []
        control: list[np.ndarray] = []
        for month in score.active_months():
            frame, q = fold_rows(
                month=month, seeds=seeds, truth=truth, capacity=capacity, labels=labels, grid=grid
            )
            parts.append(frame)
            control.append(q)
            print(f"read {month}: {frame.height:,} primary selection rows", flush=True)
        rows = pl.concat(parts)
        control_q = np.concatenate(control)
        emit(f"{rows.height:,} primary selection rows over {len(parts)} folds")
        tables = {
            "median_error": error_section(rows=rows, capacity=capacity),
            "contrast_solar_share": carried_section(rows=rows),
            "reconstruction": reconstruction_section(rows=rows, control_q=control_q),
            "load_factor_deciles": decile_section(rows=rows, capacity=capacity),
            "origin_correlation": origin_section(rows=rows),
        }
        target = mine.shift_dir()
        target.mkdir(parents=True, exist_ok=True)
        for name, table in tables.items():
            mine.write_text_atomic(target=target / f"{name}.csv", text=table.write_csv())
        mine.write_text_atomic(target=mine.logs_dir() / "shift.txt", text="\n".join(LINES) + "\n")
    k740.assert_shared_unchanged(before=before)


def main() -> None:
    """Run the analyses under experiment 740's failure guard."""
    raise SystemExit(k740.run_guarded(phase="shift 757", arm="K", main=run))


if __name__ == "__main__":
    main()
