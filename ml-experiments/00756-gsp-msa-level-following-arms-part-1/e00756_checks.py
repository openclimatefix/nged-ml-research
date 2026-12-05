# ruff: noqa: E501, PLR0915
"""Experiment 756: the checks that run before and between the fits.

Usage: python e00756_checks.py SUBCOMMAND [--fold FOLD] [--device cpu|cuda]

Each subcommand writes `checks/<name>.json` under the data root and exits 4 on failure.

CPU only, no closure: `delta-reach`, `pvlive-coverage`, `storage`.
CPU, with experiment 740's cleaned truth: `inputs`, `detector`.
CPU, one fold per process (the closure installs once per process): `adapter`, `origin`,
`ens-fallback`, `synthetic`, `poison`, `hidden-power`.
After two fits: `hidden-compare`.

The three checks of the plan's "Pre-fit checks" are `delta-reach` (M2's reach), `pvlive-coverage`,
and `ens-fallback`.
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00740_score as k740score  # ty: ignore[unresolved-import]
import e00756_common as mine
import e00756_level as level
import numpy as np
import polars as pl
from studies.sources import ML_EXPERIMENTS_DATA_DIR

STEP_US = 1_800_000_000
GRID_START_US = 1_567_296_000_000_000
"""2019-09-01 00:00 UTC, experiment 422's grid start (the adapter asserts it equals `lay.GRID_START_US`)."""
DAY_STEPS = 48
NATIVE_OFFSET = 6
NEWEST_BEFORE_CONTRACT = 54
MIDDAY_MINUTES = (9 * 60, 15 * 60 + 30)
PRETRAIN_ROWS_DIR = (
    ML_EXPERIMENTS_DATA_DIR / "00564-pooled-primary-bsp-gsp-m2-reduced" / "work" / "raw_pretrain"
)
"""Experiment 564's pre-training matrices: one `<site>.npz` per series, raw 46-column rows."""
SITE_OF_ROW = ("D1", "D6")
"""The site of each row of the 2-series pool (series 28 is D1, series 27 is D6)."""
DENSE_SAMPLE_KEYS = 50
ENS_SAMPLE_KEYS = 200
WEATHER_COLUMNS = 7
"""The first 7 columns of a 46-column row are the weather means; columns 7 to 13 are their spreads."""
DENSE_ATOL = 1e-4
ENS_ATOL = 6e-3
"""Float16 resolution of a standardised value of magnitude 5 is 4e-3, so the ensemble table may differ by one step."""
INPUT_CLIP_SD = 5.0


def checks_dir() -> Path:
    """Return the folder of the check records."""
    return mine.DATA_DIR / "checks"


def write_check(*, name: str, record: dict[str, Any]) -> None:
    """Write `checks/<name>.json`."""
    text = json.dumps(record, indent=1, default=str)
    mine.write_text_atomic(path=checks_dir() / f"{name}.json", text=text)
    print(text, flush=True)


def fail(*, message: str) -> None:
    """Raise the exception that ends the process with exit code 4."""
    raise mine.CheckFailedError(message)


# --- shared data ------------------------------------------------------------------------------


def truth_arrays() -> tuple[dict[str, np.ndarray], dict[int, float]]:
    """Install arm R under the chain root and return the cleaned truth per site and the capacities."""
    os.environ["E00740_ROOT"] = str(mine.DATA_DIR / "chain")
    os.environ["E00669_HIDE"] = "0"
    k740.install_arm(arm="R")
    clean, capacity, _ = k740.cleaned_truth()
    return clean, capacity


def control_medians(*, fold: str) -> pl.DataFrame:
    """Return arm R's 10-seed average median per series, origin, and valid time, for one fold."""
    frames = []
    for seed in mine.CONTROL_SEEDS:
        frame = k740score.scored_window(
            frame=pl.read_parquet(mine.E750_SEED_PREDS13 / f"{fold}_s{seed}.parquet")
        )
        frames.append(frame.select("time_series_id", "power_fcst_init_time", "valid_time", "q50"))
    stacked = (
        pl.concat(frames)
        .group_by("time_series_id", "power_fcst_init_time", "valid_time")
        .agg(pl.col("q50").mean())
    )
    return stacked.sort("time_series_id", "power_fcst_init_time", "valid_time")


# --- the three pre-fit checks -------------------------------------------------------------------


def delta_reach() -> None:
    """Correlate M2's origin-known `Δ` with arm R's median shortfall over the next 14 days (series 28).

    The shortfall is the observed share of capacity minus the 10-seed average median, so that a
    recent rise of the night level (`Δ` above 0) and a forecast that is too low (shortfall above 0)
    correlate positively. The correlation is taken across origins, separately for the night
    half-hours (period ending 22:30 to 03:00 UTC) and the midday half-hours (09:00 to 15:30 UTC) of
    each origin's 672-half-hour window. `add_midday_delta` is true only if the midday correlation
    exceeds the night correlation; the correlations of the absolute values are printed beside them.
    """
    import torch  # ty: ignore[unresolved-import]

    clean, capacity = truth_arrays()
    cap28 = capacity[mine.SERIES_28]
    series28 = clean["D1"]
    finite = series28[np.isfinite(series28)]
    mean, std = float(finite.mean()), float(finite.std())
    n_grid = len(series28)
    truth = pl.DataFrame(
        {
            "valid_time": pl.Series(
                GRID_START_US + np.arange(n_grid, dtype=np.int64) * STEP_US
            ).cast(pl.Datetime("us", "UTC")),
            "observed": series28,
        }
    ).filter(pl.col("observed").is_not_nan())
    rows = []
    for fold in mine.FOLDS:
        med = control_medians(fold=fold).filter(pl.col("time_series_id") == mine.SERIES_28)
        joined = med.join(truth, on="valid_time", how="inner").with_columns(
            shortfall=(pl.col("observed") - pl.col("q50")) * 100,
            minute=pl.col("valid_time").dt.hour().cast(pl.Int32) * 60
            + pl.col("valid_time").dt.minute(),
        )
        rows.append(
            joined.filter(
                pl.col("valid_time")
                < pl.lit(mine.SELECTION_END).str.to_datetime(time_zone="UTC", time_unit="us")
            )
        )
    table = pl.concat(rows)
    night_minutes = [int(t[:2]) * 60 + int(t[3:]) for t in mine.NIGHT_END_TIMES]
    table = table.with_columns(
        night=pl.col("minute").is_in(night_minutes),
        midday=pl.col("minute").is_between(*MIDDAY_MINUTES),
    )
    per_origin = (
        table.group_by("power_fcst_init_time")
        .agg(
            night_shortfall=pl.col("shortfall").filter(pl.col("night")).mean(),
            midday_shortfall=pl.col("shortfall").filter(pl.col("midday")).mean(),
            n_night=pl.col("night").sum(),
            n_midday=pl.col("midday").sum(),
        )
        .sort("power_fcst_init_time")
    )
    origins = per_origin["power_fcst_init_time"].dt.epoch("us").to_numpy()
    # `scored_window` has relabelled the origin to 12:00 UTC, which is the contract origin
    c_idx = (origins - GRID_START_US) // STEP_US
    ages = np.arange(2, 16)
    idx = (
        c_idx[:, None, None] - DAY_STEPS * ages[None, :, None] + np.arange(DAY_STEPS)[None, None, :]
    )
    values = np.where((idx >= 0) & (idx < n_grid), series28[np.clip(idx, 0, n_grid - 1)], np.nan)
    visible = (idx <= (c_idx - NEWEST_BEFORE_CONTRACT)[:, None, None]) & np.isfinite(values)
    z = np.where(visible, (values - mean) / std, 0.0)
    stamp = GRID_START_US + idx.astype(np.int64) * STEP_US
    night = level.night_mask(token_end_us=stamp)
    delta, flag = level.delta_input(
        hist_power=torch.from_numpy(z.astype(np.float32)),
        hist_visible=torch.from_numpy(visible),
        night=torch.from_numpy(night),
    )
    delta_np, flag_np = delta.numpy(), flag.numpy()
    use = (
        (flag_np == 0)
        & np.isfinite(per_origin["night_shortfall"].to_numpy())
        & np.isfinite(per_origin["midday_shortfall"].to_numpy())
    )
    out: dict[str, Any] = {
        "origins": len(origins),
        "origins_used": int(use.sum()),
        "flagged_origins": int(flag_np.sum()),
        "capacity_mw": cap28,
    }
    for name in ("night", "midday"):
        y = per_origin[f"{name}_shortfall"].to_numpy()
        out[f"{name}_correlation"] = float(np.corrcoef(delta_np[use], y[use])[0, 1])
        out[f"{name}_correlation_of_absolute_values"] = float(
            np.corrcoef(np.abs(delta_np[use]), np.abs(y[use]))[0, 1]
        )
    out["add_midday_delta"] = bool(out["midday_correlation"] > out["night_correlation"])
    out["note"] = (
        "shortfall = observed minus the 10-seed average median, in points of capacity; origins "
        "from folds 2025-11 to 2026-06 with a night level (no flag) and both windows non-empty"
    )
    write_check(name="delta_reach", record=out)


def pvlive_coverage() -> None:
    """Assert that PV_Live has no gap at gsp_id 24 and 298 over each fold's stage 2 window."""
    frame = pl.read_parquet(mine.PVLIVE_MARKET, columns=["time", "gsp_id", "generation_mw"])
    out: dict[str, Any] = {"folds": {}}
    failed = []
    for fold in (*mine.FOLDS, mine.REPORT_FOLD):
        cut = datetime.fromisoformat(f"{fold}-01").replace(tzinfo=UTC)
        lo = cut - timedelta(days=mine.STAGE2_WINDOW_DAYS)
        expected = int((cut - lo).total_seconds() // 1800)
        per_gsp = {}
        for series, gsp in mine.PVLIVE_GSP_OF_SERIES.items():
            own = frame.filter(
                pl.col("gsp_id") == gsp,
                pl.col("time") >= lo,
                pl.col("time") < cut,
                pl.col("generation_mw").is_not_null(),
            )
            have = own.select(pl.col("time").n_unique()).item()
            missing_share = 1 - have / expected
            per_gsp[f"series {series} (gsp_id {gsp})"] = {
                "expected": expected, "present": int(have), "missing_share": missing_share,
            }  # fmt: skip
            if missing_share > mine.PV_MAX_MISSING_SHARE:
                failed.append((fold, gsp, missing_share))
        out["folds"][fold] = per_gsp
        print(
            f"{fold}: "
            + ", ".join(f"{k} missing {v['missing_share']:.5f}" for k, v in per_gsp.items()),
            flush=True,
        )
    latest = datetime.fromisoformat(str(frame["time"].max())).replace(tzinfo=UTC)
    out["latest_time"] = str(latest)
    out["report_fold_note"] = (
        f"PV_Live ends {latest:%Y-%m-%d %H:%M} UTC, so origins of fold {mine.REPORT_FOLD} from "
        f"{latest + timedelta(hours=mine.PV_MIN_AGE_HOURS):%Y-%m-%d} read no recent PV_Live"
    )
    print(out["report_fold_note"], flush=True)
    out["strictly_gap_free"] = all(
        v["missing_share"] == 0 for fold in out["folds"].values() for v in fold.values()
    )
    out["tolerance_missing_share"] = mine.PV_MAX_MISSING_SHARE
    out["gaps_over_tolerance"] = [
        {"fold": f, "gsp_id": g, "missing_share": s} for f, g, s in failed
    ]
    write_check(name="pvlive_coverage", record=out)
    if failed:
        fail(message=f"PV_Live has gaps in a stage 2 window: {failed}")


def storage() -> None:
    """Print the size of the data root; warn above 3 GB and fail above 5 GB."""
    total = (
        sum(p.stat().st_size for p in mine.DATA_DIR.rglob("*") if p.is_file())
        if mine.DATA_DIR.exists()
        else 0
    )
    gb = total / 1e9
    write_check(
        name="storage",
        record={"gb": gb, "warn_gb": mine.STORAGE_WARN_GB, "stop_gb": mine.STORAGE_STOP_GB},
    )
    if gb > mine.STORAGE_WARN_GB:
        print(f"WARNING: the data root holds {gb:.2f} GB", flush=True)
    if gb > mine.STORAGE_STOP_GB:
        fail(message=f"the data root holds {gb:.2f} GB, over {mine.STORAGE_STOP_GB} GB")


# --- the inputs and the detector ------------------------------------------------------------------


def inputs_check() -> None:
    """Build arm R's power file under the chain root, link its read-only inputs, and check it.

    The chain root is `<data root>/chain`, so the smoke run (whose data root is under
    `.claude/scratch/`) builds a chain of its own. The checks are experiment 740's `check` and the
    flag counts, the capacities, and the sign of series 28.
    """
    root = mine.DATA_DIR / "chain"
    env = {**os.environ, "E00740_ROOT": str(root)}
    run740 = mine.CODE_DIR / "e00756_run740.py"
    script = next(k740.CODE_DIR.glob("e00740_inputs.py"))
    for command in ("build", "check"):
        result = subprocess.run(
            [sys.executable, str(run740), str(script), command], env=env, check=False
        )
        if result.returncode:
            fail(message=f"experiment 740's inputs {command} exited with {result.returncode}")
    mine.link_chain(root=root)
    report = json.loads((root / "checks" / "inputs.json").read_text())
    counts = {int(k): int(v) for k, v in report["flags"]["counts"].items()}
    if counts != mine.FLAG_COUNTS:
        fail(message=f"flag counts {counts}, expected {mine.FLAG_COUNTS}")
    clean, capacity = truth_arrays()
    sign = float(np.nanmean(clean["D1"]))
    for series, value in mine.CAPACITY_MW.items():
        if abs(capacity[series] - value) > 0.05:
            fail(message=f"series {series}: capacity {capacity[series]}, plan {value}")
    if sign <= 0:
        fail(message=f"series 28's mean cleaned reading is {sign}")
    write_check(
        name="inputs",
        record={"flag_counts": counts, "series_28_mean_share": sign, "capacity_mw": capacity},
    )


def detector() -> None:
    """Run the hindsight detector on the cleaned truth and write `checks/onsets.parquet`."""
    clean, capacity = truth_arrays()
    sites = {"D1": mine.SERIES_28, "D6": mine.SERIES_27}
    windows = [("2025-10-01", "2026-07-14"), ("2026-09-15", "2026-11-06")]
    rows: list[dict[str, Any]] = []
    for site, series in sites.items():
        values = clean[site] * capacity[series]
        for lo_text, hi_text in windows:
            lo = datetime.fromisoformat(lo_text).replace(tzinfo=UTC)
            hi = datetime.fromisoformat(hi_text).replace(tzinfo=UTC)
            first = int((lo.timestamp() * 1e6 - GRID_START_US) // STEP_US)
            last = int((hi.timestamp() * 1e6 - GRID_START_US) // STEP_US)
            window = values[first:last]
            if not np.isfinite(window).any():
                continue
            first_end = GRID_START_US + first * STEP_US
            for onset in level.detect_shifts(
                readings=window, first_end_us=first_end, capacity=capacity[series]
            ):
                rows.append(  # noqa: PERF401
                    {
                        "time_series_id": series, "window": f"{lo_text}..{hi_text}", "onset_day": onset.day,
                        "onset_date": datetime.fromtimestamp(onset.day * 86400, tz=UTC).date(),
                        "sign": onset.sign, "size_share_of_capacity": onset.size,
                    }
                )  # fmt: skip
    frame = (
        pl.DataFrame(rows, schema_overrides={"time_series_id": pl.Int32})
        if rows
        else pl.DataFrame()
    )
    path = checks_dir() / "onsets.parquet"
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    frame.write_parquet(temporary)
    temporary.replace(path)
    selection = (
        frame.filter(
            pl.col("onset_date") >= datetime(2025, 11, 1, tzinfo=UTC).date(),
            pl.col("onset_date") < datetime(2026, 7, 1, tzinfo=UTC).date(),
        )
        if frame.height
        else frame
    )
    counts = (
        {int(s): int(n) for s, n in selection.group_by("time_series_id").len().iter_rows()}
        if frame.height
        else {}
    )
    print(frame, flush=True)
    write_check(
        name="detector", record={"onsets": frame.height, "selection_months_per_series": counts}
    )


# --- checks that need the closure (one fold per process) -------------------------------------------


def with_fold(
    *, fold: str, phase: str, device: str, with_pv: bool = True, hidden: bool = False,
    keep_rows: bool = False,
) -> Any:  # fmt: skip
    """Install the closure for one fold and return the fold data."""
    import e00756_inputs as inputs

    pipe = inputs.load_closure(month=fold, phase=phase, hidden=hidden)
    data = inputs.build_fold_data(
        pipe=pipe, device=device, with_pv=with_pv, hidden=hidden, keep_rows=keep_rows
    )
    return pipe, data


def ens_fallback(*, fold: str, device: str) -> None:
    """Count the training history cells that fall back from ENS to analysis weather, for one fold."""
    import e00713_layout as lay  # ty: ignore[unresolved-import]
    import e00725_rule as rule  # ty: ignore[unresolved-import]

    _pipe, data = with_fold(fold=fold, phase="train", device=device, with_pv=False)
    found = data.ens_found
    wanted = rule.ens_mask(rule="L")  # (14, 48, 19) bool
    per_token = wanted.sum(axis=-1)  # ENS features wanted at each token slot
    cut = data.cutoff_idx
    lo = cut - mine.STAGE2_WINDOW_DAYS * lay.STEPS_PER_DAY
    c_all = np.arange(lo // 48 * 48 + 24, cut + 1, 48)
    c_all = c_all[c_all >= lo]
    ages = np.arange(2, 16)
    idx = c_all[:, None, None] - 48 * ages[None, :, None] + np.arange(48)[None, None, :]
    out: dict[str, Any] = {
        "fold": fold,
        "origins": len(c_all),
        "cells_per_origin": int(wanted.sum()),
    }
    wanted_total = fallback = 0
    per_series = {}
    for row, series in enumerate(mine.SERIES):
        miss = ~found[row][idx]  # (N, 14, 48)
        w_series = int(len(c_all) * wanted.sum())
        f_series = int((miss * per_token[None]).sum())
        per_series[str(series)] = {
            "wanted": w_series,
            "fallback": f_series,
            "share": f_series / w_series,
        }
        wanted_total += w_series
        fallback += f_series
    out.update(
        per_series=per_series,
        wanted_cells=wanted_total,
        fallback_cells=fallback,
        share=fallback / wanted_total,
    )
    print(
        f"{fold}: {fallback:,} of {wanted_total:,} training history cells fall back ({fallback / wanted_total:.4%})",
        flush=True,
    )
    write_check(name=f"ens_fallback_{fold}", record=out)


def dense_vs_pretrain_matrix(*, dense_raw: np.ndarray, n_keys: int, seed: int) -> dict[str, Any]:
    """Compare the dense raw weather array with experiment 564's pre-training matrices.

    For each series, `n_keys` random rows of the series' matrix (raw ERA5 and CAMS weather means at a
    valid time) are looked up in the dense array at the same site and valid time. The two are built
    by different code, so equal values show that the dense array holds the right site's weather at
    the right time. A NaN in the matrix is a 0 in the dense array.

    Args:
        dense_raw: The raw dense array, shape (series, grid, 28), unstandardised.
        n_keys: Rows to sample per series.
        seed: The sampling seed.

    Returns:
        The largest absolute difference per weather column and series, and the temperature's.

    Raises:
        CheckFailedError: If a matrix is missing, holds no row on the grid, or a difference is over
            `DENSE_ATOL`.
    """
    rng = np.random.default_rng(seed)
    worst: dict[str, list[float]] = {}
    for row, site in enumerate(SITE_OF_ROW):
        path = PRETRAIN_ROWS_DIR / f"{site}.npz"
        if not path.exists():
            fail(message=f"{path} is missing")
        matrix = np.load(path)
        index = (matrix["valid"] - GRID_START_US) // STEP_US
        on_grid = np.flatnonzero((index >= 0) & (index < dense_raw.shape[1]))
        if len(on_grid) < n_keys:
            fail(message=f"{site}: only {len(on_grid)} pre-training rows lie on the grid")
        pick = rng.choice(on_grid, size=n_keys, replace=False)
        ours = np.asarray(dense_raw[row])[index[pick], :WEATHER_COLUMNS]
        theirs = np.nan_to_num(matrix["x"][pick, :WEATHER_COLUMNS], nan=0.0)
        diff = np.abs(ours - theirs).max(axis=0)
        worst[site] = [float(d) for d in diff]
        if diff.max() > DENSE_ATOL:
            fail(message=f"{site}: dense weather differs from experiment 564's matrix by {diff}")
    return {"keys_per_series": n_keys, "max_abs_difference_per_weather_column": worst}


def ens_table_vs_summaries(
    *,
    ens: Any,
    mean: np.ndarray,
    std: np.ndarray,
    scored_origin_idx: np.ndarray,
    n_keys: int,
    seed: int,
) -> dict[str, Any]:
    """Compare the ensemble target-row table with experiment 669's test-row summaries.

    For each series, `n_keys` random rows of `arm_R/inputs/raw_test/summary/<site>.npz` (the stored
    ensemble summary of each target half-hour of each scored origin) are standardised with the fold's
    statistics, clipped at 5 standard deviations, and compared with the table's weather and spread
    at the same series, origin day, and position of the 14-day window.

    Args:
        ens: The fold's `EnsTensors`.
        mean: The fold's mean of each of the 46 raw columns.
        std: The fold's standard deviation of each of the 46 raw columns.
        scored_origin_idx: The native origin indices of the scored origins.
        n_keys: Rows to sample per series.
        seed: The sampling seed.

    Returns:
        The largest absolute difference of the weather and of the spread, and the keys compared.

    Raises:
        CheckFailedError: If a summary file is missing, a sampled key has no table row, or a
            difference is over `ENS_ATOL`.
    """
    rng = np.random.default_rng(seed)
    scored = {int(i) for i in scored_origin_idx}
    out: dict[str, Any] = {"keys_per_series": n_keys}
    for row, site in enumerate(SITE_OF_ROW):
        path = mine.DATA_DIR / "chain" / "arm_R" / "inputs" / "raw_test" / "summary" / f"{site}.npz"
        if not path.exists():
            fail(message=f"{path} is missing")
        summary = np.load(path)
        origin_idx = (summary["origin"] - GRID_START_US) // STEP_US
        target_idx = (summary["valid"] - GRID_START_US) // STEP_US
        c_idx = origin_idx + NATIVE_OFFSET
        rel = target_idx - c_idx
        day = c_idx // DAY_STEPS - ens.first_day
        usable = (
            np.isin(origin_idx, list(scored)) & (rel >= 0) & (rel < ens.weather.shape[2])
            & (day >= 0) & (day < ens.weather.shape[1])
        )  # fmt: skip
        pool = np.flatnonzero(usable)
        if len(pool) < n_keys:
            fail(message=f"{site}: only {len(pool)} summary rows belong to scored origins")
        pick = rng.choice(pool, size=n_keys, replace=False)
        cols = slice(0, WEATHER_COLUMNS)
        spread_cols = slice(WEATHER_COLUMNS, 2 * WEATHER_COLUMNS)
        raw = summary["x"][pick]

        def standardised(values: np.ndarray, columns: slice) -> np.ndarray:
            z = np.clip((values - mean[columns]) / std[columns], -INPUT_CLIP_SD, INPUT_CLIP_SD)
            return np.nan_to_num(z, nan=0.0)

        d, r = day[pick], rel[pick]
        filled = ens.filled[row, d, r].cpu().numpy()
        if not filled.all():
            fail(message=f"{site}: {int((~filled).sum())} sampled summary rows have no table row")
        table_weather = ens.weather[row, d, r][:, :WEATHER_COLUMNS].float().cpu().numpy()
        table_spread = ens.spread[row, d, r].float().cpu().numpy()
        weather_diff = float(np.abs(table_weather - standardised(raw[:, cols], cols)).max())
        spread_diff = float(
            np.abs(table_spread - standardised(raw[:, spread_cols], spread_cols)).max()
        )
        out[site] = {
            "max_abs_weather_difference": weather_diff,
            "max_abs_spread_difference": spread_diff,
        }
        if max(weather_diff, spread_diff) > ENS_ATOL:
            fail(message=f"{site}: ensemble table differs from the 669 summaries: {out[site]}")
    return out


def adapter(*, fold: str, device: str) -> None:
    """Check the adapter on one fold: finite arrays, arm R's encoders, experiment 581's generator."""
    import e00713_layout as lay  # ty: ignore[unresolved-import]
    import e00713_train as tr  # ty: ignore[unresolved-import]
    import e00756_model as model_module
    import torch  # ty: ignore[unresolved-import]

    _pipe, data = with_fold(fold=fold, phase="predict", device=device, keep_rows=True)
    mr, _test = data.rows
    record: dict[str, Any] = {"fold": fold, "fingerprint": data.fingerprint}
    inner = data.source.inner
    if lay.GRID_START_US != GRID_START_US:
        fail(message="the grid start differs from experiment 422's")
    dense = inner.dense_weather
    for name, array in (("dense_weather", dense), ("dense_datetime", inner.dense_datetime)):
        # finite over every history token and stage 1 target token of every scored origin
        bad = 0
        for c in data.test_origin_idx + lay.NATIVE_OFFSET_STEPS:
            lo, hi = int(c) - 48 * lay.MAX_AGE, int(c) + 48 * lay.N_LEAD_DAYS
            bad += int((~torch.isfinite(array[:, lo:hi].float())).sum())
        record[f"{name}_non_finite_around_scored_origins"] = bad
        if bad:
            fail(message=f"{name} holds {bad} non-finite values around scored origins")
    # arm R's encoder file loads, and the MSA's encoder output equals arm R's encoders on a batch
    net = model_module.GspMsaNet(arm="M0", seed=0)
    path = mine.E750_PRETRAINED / f"{fold}_s0.pt"
    net.load_encoders_from_arm_r(path=path)
    state = torch.load(path, map_location="cpu")
    b = data.source.assemble(
        primary=torch.tensor([0, 1], device=device),
        c_idx=torch.tensor(data.test_origin_idx[:2] + lay.NATIVE_OFFSET_STEPS, device=device),
        lead_day=torch.tensor([0, 0], device=device), ensemble=True,
    )  # fmt: skip
    net = net.to(device).eval()
    emb = net.embedding(b.inputs.primary)
    w_in = torch.cat(
        [
            b.inputs.top_weather[..., :7],
            emb[:, None, :].expand(-1, 48, -1),
            b.inputs.top_weather[..., 7:],
        ],
        dim=-1,
    )
    ours = net.weather(w_in)
    # arm R's encoder computed from the file's tensors with plain functional calls
    w0, b0, w3, b3 = (
        state[k].to(device)
        for k in ("weather.0.weight", "weather.0.bias", "weather.3.weight", "weather.3.bias")
    )
    ref_emb = state["embedding.weight"].to(device)[b.inputs.primary]
    ref_in = torch.cat(
        [
            b.inputs.top_weather[..., :7],
            ref_emb[:, None, :].expand(-1, 48, -1),
            b.inputs.top_weather[..., 7:],
        ],
        dim=-1,
    )
    ref = torch.nn.functional.linear(
        torch.nn.functional.gelu(torch.nn.functional.linear(ref_in, w0, b0)), w3, b3
    )
    diff = float((ours - ref).abs().max())
    record["encoder_output_max_difference"] = diff
    if diff > 1e-6:
        fail(message=f"the encoder output differs from arm R's by {diff}")
    # experiment 581's generator at 2 series shifts both
    import e00581_bank as bank  # ty: ignore[unresolved-import]

    cutoff = data.cutoff_idx
    first, last = cutoff - 60 * 48, cutoff - 7
    fixed, _ = bank.synthetic_clean(
        clean=data.clean, first=first, last=last, seed=int(fold.replace("-", ""))
    )
    changed = [
        int(
            (
                np.isfinite(fixed[r, first:last])
                & (np.nan_to_num(fixed[r, first:last]) != np.nan_to_num(data.clean[r, first:last]))
            ).sum()
        )
        for r in range(2)
    ]
    record["shift_generator_changed_half_hours_per_series"] = changed
    if min(changed) == 0:
        fail(message=f"experiment 581's generator shifted nothing at a series: {changed}")
    # the control's origins all have an ensemble row at lead day 1, and the run is 9 h before the native origin
    run = inner.ens.run_us.cpu().numpy()
    native_us = GRID_START_US + data.test_origin_idx * STEP_US
    day = (data.test_origin_idx + NATIVE_OFFSET) // 48 - inner.ens.first_day
    ok = all(
        int(run[p, d]) == int(n - 9 * 3_600_000_000)
        for p in range(2)
        for d, n in zip(day, native_us, strict=True)
    )
    record["ens_run_is_native_origin_minus_9h_for_every_scored_origin"] = ok
    if not ok:
        fail(message="an ensemble run is not the native origin minus 9 hours")
    record["dense_weather_against_experiment_564_matrix"] = dense_vs_pretrain_matrix(
        dense_raw=np.load(mine.DATA_DIR / "cache" / "dense_raw.npy", mmap_mode="r"),
        n_keys=DENSE_SAMPLE_KEYS, seed=int(fold.replace("-", "")),
    )  # fmt: skip
    statistics = mr.base.standardiser
    record["ens_table_against_experiment_669_summaries"] = ens_table_vs_summaries(
        ens=inner.ens, mean=np.asarray(statistics.mean), std=np.asarray(statistics.std),
        scored_origin_idx=data.test_origin_idx, n_keys=ENS_SAMPLE_KEYS, seed=int(fold.replace("-", "")),
    )  # fmt: skip
    _ = tr
    write_check(name=f"adapter_{fold}", record=record)


def origin(*, fold: str, device: str) -> None:
    """Run the four origin-time tests of the plan over every scored origin of one fold."""
    import e00713_layout as lay  # ty: ignore[unresolved-import]
    import e00725_rule as rule  # ty: ignore[unresolved-import]
    import torch  # ty: ignore[unresolved-import]

    _pipe, data = with_fold(fold=fold, phase="predict", device=device)
    inner = data.source.inner
    hour = 3_600_000_000
    native_idx = data.test_origin_idx
    contract_idx = native_idx + lay.NATIVE_OFFSET_STEPS
    record: dict[str, Any] = {"fold": fold, "scored_origins": len(native_idx)}
    # 1. target-row weather run time
    run = inner.ens.run_us.cpu().numpy()
    day = contract_idx // 48 - inner.ens.first_day
    native_us = GRID_START_US + native_idx * STEP_US
    for p in range(2):
        if not np.array_equal(run[p, day], native_us - 9 * hour):
            fail(message=f"series row {p}: an ensemble run is not the native origin minus 9 hours")
    record["target_weather"] = (
        f"example: native origin {datetime.fromtimestamp(native_us[0] / 1e6, tz=UTC)} reads the run issued {datetime.fromtimestamp(run[0, day[0]] / 1e6, tz=UTC)}"
    )
    # 2. history weather sources against the datetime reference, and the run of every ENS cell
    table = rule.cell_sources(rule="L")
    for c in contract_idx:
        contract = datetime.fromtimestamp((GRID_START_US + int(c) * STEP_US) / 1e6, tz=UTC)
        if not np.array_equal(rule.reference_table(contract=contract, rule="L"), table):
            fail(
                message=f"the history weather table differs from the datetime reference at {contract}"
            )
    # assemble every scored origin at lead day 1 (the live source asserts every cell's availability)
    for p in range(2):
        for start in range(0, len(contract_idx), 64):
            c_t = torch.from_numpy(contract_idx[start : start + 64]).to(device)
            b = data.source.assemble(
                primary=torch.full_like(c_t, p),
                c_idx=c_t,
                lead_day=torch.zeros_like(c_t),
                ensemble=True,
            )
            # 3. PV_Live mask against datetime arithmetic
            native = (c_t - lay.NATIVE_OFFSET_STEPS).cpu().numpy()
            idx = b.hist_idx.cpu().numpy()
            end_us = GRID_START_US + idx * STEP_US
            expect = end_us <= (GRID_START_US + native * STEP_US - 48 * hour)[:, None, None]
            ok = b.inputs.hist_pv_ok.cpu().numpy()  # ty: ignore[unresolved-attribute]
            if bool((ok & ~expect).any()):
                fail(message="a PV_Live value is visible although it is younger than 48 hours")
            # 4. history power ends at the newest history token, 24 h before the native origin
            vis = b.inputs.hist_visible.cpu().numpy()
            newest = np.where(vis, idx, -1).max(axis=(1, 2))
            limit = native - 48
            if bool((newest > limit).any()):
                fail(message="history power newer than the native origin minus 24 hours")
    record["pv_live"] = (
        "mask checked against datetime arithmetic at every history token of every scored origin"
    )
    record["history_power"] = (
        "newest visible token is at most the native origin minus 24 h (48 steps) for every scored origin"
    )
    write_check(name=f"origin_{fold}", record=record)


def poison(*, fold: str, device: str) -> None:
    """Poison test of the prediction path: younger readings change no input and no forecast.

    Each of 3 origins is poisoned alone: every power reading and PV_Live value younger than the
    origin's limit is set to 1e6, and no input of the batch and no forecast of any arm may change.
    The forecasts come from the states of the smoke run (`smoke_state_path`), which are trained
    for one pass per stage, so that the networks are not at their initial weights. The negative
    control moves the poison one half-hour earlier, onto the newest visible reading, and every
    arm's forecast must then change.
    """
    import e00713_layout as lay  # ty: ignore[unresolved-import]
    import e00756_model as model_module
    import torch  # ty: ignore[unresolved-import]

    _pipe, data = with_fold(fold=fold, phase="predict", device=device)
    c_all = data.test_origin_idx + lay.NATIVE_OFFSET_STEPS
    pick = c_all[np.linspace(0, len(c_all) - 1, 3).astype(int)]
    differences = dict.fromkeys(mine.ARMS, 0.0)
    control_differences = dict.fromkeys(mine.ARMS, 0.0)
    nets = {}
    for arm in mine.ARMS:
        path = mine.smoke_state_path(arm=arm, fold=fold, seed=0, stage=3)
        if not path.exists():
            fail(message=f"{path} is missing; run the smoke run (run_phases.sh P1) first")
        net = model_module.GspMsaNet(arm=arm, seed=0)
        net.load_stage(state=torch.load(path, map_location="cpu"))
        nets[arm] = net.to(device).eval()
    for c in pick:
        c_t = torch.full((2,), int(c), device=device)
        p_t = torch.tensor([0, 1], device=device)
        lead = torch.zeros_like(c_t)
        before = data.source.assemble(primary=p_t, c_idx=c_t, lead_day=lead, ensemble=True)
        native = int(c) - lay.NATIVE_OFFSET_STEPS
        # the first reading after the newest visible one (native - 48), and PV_Live younger than 48 h
        poisoned = poisoned_source(source=data.source, power_from=native - 47, pv_from=native - 95)
        after = poisoned.assemble(primary=p_t, c_idx=c_t, lead_day=lead, ensemble=True)
        for name, value in before.inputs.__dict__.items():
            if not torch.equal(value, after.inputs.__dict__[name]):
                fail(message=f"poisoned readings changed the input {name} at origin {int(c)}")
        # negative control: one step earlier, the poison must reach the inputs and every forecast
        loose = poisoned_source(source=data.source, power_from=native - 48, pv_from=native - 96)
        reached = loose.assemble(primary=p_t, c_idx=c_t, lead_day=lead, ensemble=True)
        if torch.equal(reached.inputs.hist_power, before.inputs.hist_power) or torch.equal(
            reached.inputs.hist_pv, before.inputs.hist_pv
        ):
            fail(message="the negative control of the poison test did not change the inputs")
        for arm, net in nets.items():
            with torch.no_grad():
                a = net(before.inputs).out
                b = net(after.inputs).out
                control = net(reached.inputs).out
            differences[arm] = max(differences[arm], float((a - b).abs().max()))
            control_differences[arm] = max(
                control_differences[arm], float((a - control).abs().max())
            )
            if not torch.equal(a, b):
                fail(message=f"arm {arm}: forecasts changed under poison ({differences[arm]})")
    silent = [arm for arm, d in control_differences.items() if d == 0.0]
    if silent:
        fail(message=f"the negative control changed no forecast of arm {silent}")
    write_check(
        name=f"poison_predict_{fold}",
        record={
            "fold": fold,
            "origins": len(pick),
            "states": "the smoke run's stage 3 states, seed 0",
            "forecast_max_difference_per_arm": differences,
            "negative_control_max_difference_per_arm": control_differences,
        },
    )


POISON_VALUE = 1e6


def poisoned_source(*, source: Any, power_from: int, pv_from: int | None = None) -> Any:
    """Return a copy of a source whose power from `power_from` and PV_Live from `pv_from` are 1e6.

    Args:
        source: A `GspSource`.
        power_from: The first grid index whose power (standardised and raw) is poisoned.
        pv_from: The first grid index whose PV_Live value is poisoned, or None for none.

    Returns:
        A `GspSource` over copies of the arrays; the original is unchanged.
    """
    import e00756_inputs as inputs

    inner = source.inner
    power_in = inner.power_in.clone()
    power_in[:, power_from:] = POISON_VALUE
    bad = inner.with_power_in(power_in=power_in)
    bad.power_z = inner.power_z.clone()
    bad.power_z[:, power_from:] = POISON_VALUE
    pv = source.pv
    if pv is not None and pv_from is not None:
        pv = pv.clone()
        pv[:, pv_from:] = POISON_VALUE
    return inputs.GspSource(inner=bad, pv=pv)


def batch_difference(*, a: Any, b: Any) -> str | None:
    """Return the name of the first input or target that differs between two batches, or None."""
    import torch  # ty: ignore[unresolved-import]

    for name, value in a.inputs.__dict__.items():
        other = b.inputs.__dict__[name]
        if not torch.equal(torch.nan_to_num(value.float()), torch.nan_to_num(other.float())):
            return name
    if not torch.equal(torch.nan_to_num(a.target), torch.nan_to_num(b.target)) or not torch.equal(
        torch.isnan(a.target), torch.isnan(b.target)
    ):
        return "target"
    return None


def poison_train(*, fold: str, device: str) -> None:
    """Training poison for one fold: power from the cutoff set to 1e6 leaves every batch identical.

    The poison covers the standardised and raw power of the source, PV_Live, and `data.clean` (which
    the sample selection and stage 3's synthetic shifts read). Stage 1 reads the stage 1 source,
    and stage 3 reads experiment 713's `synthetic_source`, as `train_stage` does. The sample set
    must also be identical. The negative control poisons from 4 days before the stage's target
    limit and must change at least one batch.
    """
    import e00713_layout as lay  # ty: ignore[unresolved-import]
    import e00713_train as tr  # ty: ignore[unresolved-import]
    import e00756_inputs as inputs

    _pipe, data = with_fold(fold=fold, phase="train", device=device)
    cutoff = data.cutoff_idx
    stages_checked: dict[int, int] = {}
    control_changed: dict[int, bool] = {}

    def world_of(*, source: Any, clean: np.ndarray) -> Any:
        return tr.World(
            source=source, cutoff_idx=cutoff, clean=clean, target_mean=data.target_mean,
            target_std=data.target_std, month=fold,
        )  # fmt: skip

    def stage_source(*, stage: int, source: Any, clean: np.ndarray, samples: Any) -> Any:
        if stage == 1:
            return inputs.stage_one_source(source=source)
        if stage == 3:
            return tr.synthetic_source(world=world_of(source=source, clean=clean), samples=samples)
        return source

    for stage in (1, 2, 3):
        good_world = world_of(
            source=inputs.stage_one_source(source=data.source) if stage == 1 else data.source,
            clean=data.clean,
        )
        samples = tr.make_samples(world=good_world, stage=stage, placebo=False)
        cut = tr.target_end(world=good_world, stage=stage)
        good_src = stage_source(stage=stage, source=data.source, clean=data.clean, samples=samples)
        for start, expect_change in ((cutoff, False), (cut - 4 * lay.STEPS_PER_DAY, True)):
            bad_source = poisoned_source(source=data.source, power_from=start, pv_from=start)
            bad_clean = data.clean.copy()
            bad_clean[:, start:] = POISON_VALUE
            bad_world = world_of(
                source=inputs.stage_one_source(source=bad_source) if stage == 1 else bad_source,
                clean=bad_clean,
            )
            bad_samples = tr.make_samples(world=bad_world, stage=stage, placebo=False)
            same_samples = all(
                np.array_equal(getattr(samples, f), getattr(bad_samples, f))
                for f in ("primary", "c_idx", "is_val")
            )
            if not expect_change and not same_samples:
                fail(message=f"stage {stage}: the sample set changed under poison")
            bad_src = stage_source(
                stage=stage, source=bad_source, clean=bad_clean, samples=bad_samples
            )
            order = np.arange(len(samples))
            if expect_change:
                order = order[np.argsort(samples.c_idx)[-512:]]  # the origins nearest the limit
            changed = False
            n = 0
            for lead_day in (0, 6, 13):
                for first in range(0, len(order), 512):
                    sel = order[first : first + 512]
                    kwargs = {
                        "samples": samples,
                        "index": sel,
                        "lead": np.full(len(sel), lead_day),
                        "ensemble": stage >= 2,
                        "cut": cut,
                        "dropout": None,
                    }
                    a = tr.batch_for(source=good_src, **kwargs)
                    b = tr.batch_for(source=bad_src, **kwargs)
                    name = batch_difference(a=a, b=b)
                    if name is not None:
                        changed = True
                        if not expect_change:
                            fail(message=f"stage {stage}: the batch's {name} changed under poison")
                    n += len(sel)
            if expect_change:
                control_changed[stage] = changed
                if not (changed or not same_samples):
                    fail(message=f"stage {stage}: the negative control changed no batch")
            else:
                stages_checked[stage] = n
    write_check(
        name=f"poison_train_{fold}",
        record={
            "fold": fold,
            "samples_compared_per_stage": stages_checked,
            "negative_control_changed_a_batch": control_changed,
        },
    )


def synthetic(*, fold: str, device: str) -> None:
    """Check M1's injected steps in the real stream of one fold (seed 0, stage 2, pass 0)."""
    import e00713_layout as lay  # ty: ignore[unresolved-import]
    import e00713_train as tr  # ty: ignore[unresolved-import]
    import torch  # ty: ignore[unresolved-import]

    _pipe, data = with_fold(fold=fold, phase="train", device=device, with_pv=False)
    world = tr.World(
        source=data.source,
        cutoff_idx=data.cutoff_idx,
        clean=data.clean,
        target_mean=data.target_mean,
        target_std=data.target_std,
        month=fold,
    )
    samples = tr.make_samples(world=world, stage=2, placebo=False)
    cut = tr.target_end(world=world, stage=2)
    rng = np.random.default_rng([0, 2, 0])
    step_rng = np.random.default_rng([0, 2, 0, 756])
    order = rng.permutation(np.nonzero(~samples.is_val)[0])
    lead_all = rng.integers(0, lay.N_LEAD_DAYS, size=len(order))
    injected = total = 0
    signs: set[int] = set()
    depths = []
    for start in range(0, len(order), tr.BATCH):
        sel = order[start : start + tr.BATCH]
        b = tr.batch_for(
            source=data.source,
            samples=samples,
            index=sel,
            lead=lead_all[start : start + tr.BATCH],
            ensemble=True,
            cut=cut,
            dropout=None,
        )
        draw = level.draw_steps(
            rng=step_rng,
            hist_visible=b.inputs.hist_visible.cpu().numpy(),
            target_std=data.target_std[b.inputs.primary.cpu().numpy()],
        )
        power, target = level.apply_steps(
            hist_power=b.inputs.hist_power,
            hist_visible=b.inputs.hist_visible,
            target=b.target,
            draw=draw,
        )
        diff = (power - b.inputs.hist_power).cpu().numpy()
        vis = b.inputs.hist_visible.cpu().numpy()
        pos = level.time_position()
        for i in np.nonzero(draw.inject)[0]:
            before = diff[i][vis[i] & (pos < draw.onset[i])]
            after = diff[i][vis[i] & (pos >= draw.onset[i])]
            if before.size and np.abs(before).max() > 0:
                fail(message="a step is nonzero before its onset")
            if after.size and (np.abs(after) < 1e-6).any() and abs(draw.depth[i]) < 4.9:
                fail(message="a step is zero at or after its onset")
            tgt_ok = torch.isfinite(b.target[i])
            if not torch.allclose(
                (target[i] - b.target[i])[tgt_ok],
                torch.full_like(b.target[i][tgt_ok], float(draw.depth[i])),
            ):
                fail(message="a target does not carry the step")
            signs.add(int(np.sign(draw.share[i])))
            depths.append(abs(float(draw.share[i])))
        injected += int(draw.inject.sum())
        total += len(sel)
    share = injected / total
    lo, hi = mine.STEP_DEPTH_RANGE
    record = {
        "fold": fold,
        "samples": total,
        "injected_share": share,
        "signs": sorted(signs),
        "depth_min": min(depths),
        "depth_max": max(depths),
    }
    if (
        abs(share - mine.STEP_PROB) > 0.03
        or signs != {-1, 1}
        or min(depths) < lo - 1e-6
        or max(depths) > hi + 1e-6
    ):
        fail(message=f"the injected stream is off: {record}")
    write_check(name=f"synthetic_{fold}", record=record)


def hidden_power(*, device: str) -> None:
    """Build the hidden chain: arm R's power file with every reading from the cutoff set to null.

    Only the fit reads this chain (`e00756_fit.py --hidden`); the forecasts read the normal chain.
    The check then builds the timing fold's training data from the hidden chain, so that a broken
    hidden closure fails here, in minutes, and not in the P3H fit.

    Args:
        device: The torch device that the fold data is built on.
    """
    root = mine.DATA_DIR / "chain" / "arm_R" / "inputs" / "observed.parquet"
    fold = mine.TIMING_FOLD
    cut = datetime.fromisoformat(f"{fold}-01").replace(tzinfo=UTC)
    frame = pl.read_parquet(root)
    power = [c for c in frame.columns if c.startswith("power")]
    hidden = frame.with_columns(
        [
            pl.when(pl.col("valid_time") >= cut).then(None).otherwise(pl.col(c)).alias(c)
            for c in power
        ]
    )
    hidden_root = mine.DATA_DIR / "hidden" / "chain"
    target = hidden_root / "arm_R" / "inputs" / "observed.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    hidden.write_parquet(temporary)
    temporary.replace(target)
    mine.link_chain(root=hidden_root)
    with_fold(fold=fold, phase="train", device=device, with_pv=False, hidden=True)
    write_check(
        name="hidden_power",
        record={
            "fold": fold,
            "rows": hidden.height,
            "hidden_from": str(cut),
            "power_columns": power,
        },
    )


def hidden_compare() -> None:
    """Compare the hidden and normal forecasts of M0 and M1 on the timing fold, seed 0."""
    out: dict[str, Any] = {}
    for arm in ("M0", "M1"):
        a = pl.read_parquet(mine.forecast_path(arm=arm, fold=mine.TIMING_FOLD, seed=0))
        b = pl.read_parquet(mine.forecast_path(arm=arm, fold=mine.TIMING_FOLD, seed=0, hidden=True))
        keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
        joined = a.join(b, on=keys, how="inner", suffix="_hidden")
        if joined.height != a.height or joined.height != b.height:
            fail(message=f"{arm}: the hidden and normal forecasts hold different keys")
        diff = max(
            float((joined[c] - joined[f"{c}_hidden"]).abs().max())  # ty: ignore[invalid-argument-type]
            for c in (*mine.DELIVERY_COLUMNS, "mean")
        )
        out[arm] = diff
        if diff > 1e-3:
            fail(message=f"{arm}: hidden and normal forecasts differ by {diff} of capacity")
    write_check(name="hidden_compare", record={"max_absolute_difference_share_of_capacity": out})


def main() -> None:
    """Parse the subcommand and run it under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "inputs", "adapter", "origin", "poison", "poison-train", "hidden-power", "hidden-compare",
            "synthetic", "detector", "delta-reach", "pvlive-coverage", "ens-fallback", "storage",
        ),
    )  # fmt: skip
    parser.add_argument("--fold", default=mine.TIMING_FOLD)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()
    table = {
        "inputs": inputs_check, "detector": detector, "delta-reach": delta_reach,
        "pvlive-coverage": pvlive_coverage, "storage": storage, "hidden-power": lambda: hidden_power(device=args.device),
        "hidden-compare": hidden_compare,
        "adapter": lambda: adapter(fold=args.fold, device=args.device),
        "origin": lambda: origin(fold=args.fold, device=args.device),
        "poison": lambda: poison(fold=args.fold, device=args.device),
        "poison-train": lambda: poison_train(fold=args.fold, device=args.device),
        "synthetic": lambda: synthetic(fold=args.fold, device=args.device),
        "ens-fallback": lambda: ens_fallback(fold=args.fold, device=args.device),
    }  # fmt: skip
    sys.exit(mine.run_guarded(phase=f"checks {args.command}", arm="-", main=table[args.command]))


if __name__ == "__main__":
    main()
