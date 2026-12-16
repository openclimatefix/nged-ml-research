# ruff: noqa: E402
"""Choose arm Z's widening constant on the development refits, then score the held-out block once.

- `--stage gates`: gate G3 (the read-out: experiment 784's stored arm Z network, refit 2026-06-01,
  seed 100, read at k = 1 and cap 1.0, against its stored table to 1e-4 MW), G4 (arm R's read-out
  reproduces experiment 811's pooled held-out numbers, which reads only arm R), and G5 (leakage).
  G1 and G2 are `e00816_fit.py --phase gate` and `--phase empty-mask`.
- `--stage power-check`: the matched contrast on the development refits, written once before the
  held-out block opens, with the half-width that the verdict map reads.
- `--stage choose-k`: reads the eight development refits' 20-seed means of arm Z at every k on
  experiment 811's grid and writes `k_choice_z.json` with `k_interpolated`, which decides, and
  `k`, the smallest grid k that reaches 91.5% of readings clipped at 0 inside the band and at most
  0.8% above q99, reported only. Written once.
- `--stage held-out`: scores the five held-out refits once, for arm R (experiment 811's networks)
  at k = 1.00 and 1.20, and for arm Z at k = 1.00, 1.20, and its own k, against four targets:
  RAW (the reading over `new_mw`, unclipped), CLIPPED (RAW clipped at 0, experiment 811's verdict
  target), and CLEANED-ZERO (experiment 784's target: flagged half-hours at or below the farm's
  idle-band 95% value set to 0, `outage_suspected` half-hours dropped, rows up to M_final's last
  ERA5 hour), and RAW_NONNEG (RAW on the rows whose reading is at least 0). Writes
  `held_out_report.json`, the rows, and the forecasts.
- `--stage smoke`: scores one development refit from smoke fits, validation rows only.
"""

import argparse
import json
import os
import sys
from datetime import datetime
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00784_score as score784  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00811_calibration as calibration  # ty: ignore[import-not-found]
import e00811_common as common_811  # ty: ignore[import-not-found]
import e00811_data as data  # ty: ignore[import-not-found]
import e00811_readout as readout  # ty: ignore[import-not-found]
import e00811_report as report_811  # ty: ignore[import-not-found]
import e00811_scoring as scoring  # ty: ignore[import-not-found]
import e00816_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import wind_sites

R_REPRODUCTION_TOLERANCE: Final[float] = 1e-4
"""Arm R's shares and score must match experiment 811's stored values to this much (shares are
fractions, the score is in points of capacity); the rows must match exactly."""
TARGETS: Final[tuple[str, ...]] = ("raw", "clipped", "cleaned_zero")
N_RESAMPLES: Final[int] = 2000


def load_states_z(*, refit: datetime, seeds: tuple[int, ...]) -> list[readout.SavedState]:
    """Return arm Z's stored networks at a refit, one per seed."""
    return [readout.load_state(path=paths.state_path(refit=refit, seed=s)) for s in seeds]


def load_states(*, arm: str, refit: datetime, seeds: tuple[int, ...]) -> list[readout.SavedState]:
    """Return arm R's (experiment 811's) or arm Z's networks at a refit."""
    if arm == "Z":
        return load_states_z(refit=refit, seeds=seeds)
    return calibration.load_states(arm="WS", refit=refit, seeds=seeds)


def forecast(
    *,
    arm: str,
    rows: pl.DataFrame,
    refit: datetime,
    sites: list[str],
    k: float,
    seeds: tuple[int, ...],
) -> np.ndarray:
    """Return an arm's seed-mean quantile fractions of `new_mw` for `rows`, at widening `k`.

    Args:
        arm: `R` (experiment 811's networks) or `Z` (this experiment's and experiment 784's).
        rows: The scored rows of one refit.
        refit: The refit time.
        sites: The farm names, in the network's one-hot order.
        k: The widening constant.
        seeds: The seeds whose quantiles are averaged.

    Returns:
        The quantiles as fractions of `new_mw`, shape (rows, 13).
    """
    return calibration.forecast_rows(
        rows=rows,
        cap={},
        states=load_states(arm=arm, refit=refit, seeds=seeds),
        k=k,
        cap_multiple=common_811.CAP,
        sites=sites,
    )


def readout_gate() -> float:
    """Read experiment 784's stored arm Z network at k = 1; raise above 1e-4 MW from its table."""
    refit = paths.GATE_REFIT
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    frame = data.load_cases(sites=sites_frame, folder=common_811.features_dir(inputs="WS"))
    _, target, cap = data.refit_frames(frame=frame, sites=sites_frame, refit=refit)
    stored = pl.read_parquet(
        paths.EXP784_DIR / "fits" / "Z" / f"refit={refit:%Y-%m-%d}_seed=100.parquet"
    )
    saved = readout.load_state(path=paths.state_path(refit=refit, seed=100))
    x = readout.design(frame=target, sites=sites)
    fractions = readout.clamp_and_sort(
        quantiles=saved["constant"]
        + readout.offsets(saved=saved, x=x, levels=calibration.SHARED_LEVELS, k=1.0),
        cap=1.0,
    )
    new_mw = calibration.new_mw_of(rows=target, cap=cap)
    names = dict(zip(calibration.common.LEVELS, calibration.common.QUANTILES, strict=True))
    keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
    worst = 0.0
    for column, level in enumerate(calibration.SHARED_LEVELS):
        table = target.select(*keys).with_columns(mine_mw=pl.Series(fractions[:, column] * new_mw))
        table = table.join(stored.select(*keys, names[level]), on=keys, how="inner")
        if table.height != stored.height:
            msg = f"level {level}: {table.height} of {stored.height} stored rows matched"
            raise AssertionError(msg)
        worst = max(
            worst,
            float(table.select((pl.col("mine_mw") - pl.col(names[level])).abs().max()).item()),
        )
    if worst > calibration.READOUT_TOLERANCE_MW:
        msg = f"the read-out gate failed: largest difference {worst:.2e} MW"
        raise AssertionError(msg)
    return worst


def leakage() -> dict[str, dict[str, object]]:
    """Return, per refit, the latest training dates and the last flag of arm Z's as-of mask."""
    sites_frame = wind_sites().sort("site")
    frame = data.load_cases(sites=sites_frame, folder=common_811.features_dir(inputs="WS"))
    found: dict[str, dict[str, object]] = {}
    for refit in (*paths.DEV_REFITS, *paths.HELD_OUT_REFITS):
        train, _, _ = data.refit_frames(frame=frame, sites=sites_frame, refit=refit)
        last_valid = train.select(pl.col("valid_time").max()).item()
        last_stamp = train.select(pl.col("power_fcst_init_time").max()).item()
        last_flag = (
            pl.read_parquet(paths.mask_path(refit=refit)).select(pl.col("valid_time").max()).item()
        )
        found[f"{refit:%Y-%m-%d}"] = {
            "latest_training_valid_time": str(last_valid),
            "latest_training_run_stamp": str(last_stamp),
            "last_mask_flag": str(last_flag),
            "ok": bool(last_valid < refit and last_stamp < refit and last_flag < refit),
        }
    return found


def interpolated_k(*, development: dict[str, dict[str, float]]) -> float:
    """Return the k at which the development shares meet experiment 811's two targets exactly.

    The coverage target (at least 91.5% of clipped readings inside the band) and the q99 target (at
    most 0.8% above q99) are each met at the k where the straight line between the two grid points
    that bracket the target crosses it. The result is the larger of the two, so both hold.

    Args:
        development: The development shares at each grid k, keyed by the k's two-decimal string
            (`inside` and `above_q99` for each).

    Returns:
        The interpolated k, between the first and last grid points.
    """
    grid = sorted(float(k) for k in development)
    inside = np.array([development[f"{k:.2f}"]["inside"] for k in grid])
    above = np.array([development[f"{k:.2f}"]["above_q99"] for k in grid])
    if not (np.diff(inside) >= 0).all() or not (np.diff(above) <= 0).all():
        msg = "the development shares are not monotonic in k; ask the manager"
        raise AssertionError(msg)
    if inside[-1] < common_811.K_TARGET_COVERAGE or above[-1] > common_811.K_TARGET_ABOVE_Q99:
        msg = "a target is not met at the top of the k grid; ask the manager"
        raise AssertionError(msg)
    k_cov = float(np.interp(common_811.K_TARGET_COVERAGE, inside, grid))
    k_q99 = float(np.interp(common_811.K_TARGET_ABOVE_Q99, above[::-1], grid[::-1]))
    return round(max(k_cov, k_q99), 4)


def r_interpolated_k() -> float:
    """Return arm R's interpolated k from experiment 811's development table."""
    choice = json.loads((paths.EXP811_DIR / "k_choice.json").read_text())
    return interpolated_k(development=choice["development"])


def choose_k_z() -> dict[str, object]:
    """Read arm Z's development refits at every k, and return the choice and the table behind it."""
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    frame = data.load_cases(sites=sites_frame, folder=common_811.features_dir(inputs="WS"))
    counts = {k: np.zeros(5) for k in common_811.K_GRID}
    for refit in paths.DEV_REFITS:
        rows, cap = calibration.refit_rows(
            frame=frame, sites=sites_frame, refit=refit, end=paths.DEV_END, dev=True
        )
        states = load_states_z(refit=refit, seeds=paths.SEEDS)
        actual = rows["power"].to_numpy() / calibration.new_mw_of(rows=rows, cap=cap)
        for k in common_811.K_GRID:
            fcst = calibration.forecast_rows(
                rows=rows,
                cap=cap,
                states=states,
                k=k,
                cap_multiple=common_811.CAP,
                sites=sites,
            )
            m = scoring.misses(actual=actual, forecast=fcst)
            counts[k] += np.array(
                [
                    m.count,
                    m.inside * m.count,
                    m.below_q05 * m.count,
                    m.above_q95 * m.count,
                    m.above_q99 * m.count,
                ]
            )
        print(f"development refit {refit:%Y-%m-%d}: {rows.height:,} rows read", flush=True)
    by_k = {
        k: scoring.Misses(
            inside=c[1] / c[0],
            below_q05=c[2] / c[0],
            above_q95=c[3] / c[0],
            above_q99=c[4] / c[0],
            count=int(c[0]),
        )
        for k, c in counts.items()
    }
    for k, m in by_k.items():
        print(
            f"k {k:.2f}: inside {m.inside:.2%}, below q05 {m.below_q05:.2%}, "
            f"above q95 {m.above_q95:.2%}, above q99 {m.above_q99:.2%}",
            flush=True,
        )
    chosen = scoring.choose_k(by_k=by_k)
    if chosen is None:
        msg = "no k reaches 91.5% inside the band and at most 0.8% above q99; ask the manager"
        raise RuntimeError(msg)
    development = {f"{k:.2f}": vars(m) for k, m in by_k.items()}
    return {
        "k": chosen,
        "k_interpolated": interpolated_k(development=development),
        "k_interpolated_arm_r": r_interpolated_k(),
        "development": development,
        "basis": "20-seed mean, cap 1.025, readings clipped at 0, 8 development refits",
    }


def summarise(
    *, actual: np.ndarray, fcst: np.ndarray, select: np.ndarray, clip: bool
) -> dict[str, Any]:
    """Return the shares, quantile score (13 levels), and median error on the selected rows."""
    a, f = actual[select], fcst[select]
    m = scoring.misses(actual=a, forecast=f, clip_actual=clip)
    y = np.maximum(a, 0.0) if clip else a
    return {
        "rows": m.count,
        "inside": m.inside,
        "below_q05": m.below_q05,
        "above_q95": m.above_q95,
        "above_q99": m.above_q99,
        "quantile_score": float(scoring.pinball(actual=y, forecast=f).mean()) if m.count else None,
        "median_mae": float(scoring.median_error(actual=y, forecast=f).mean()) if m.count else None,
    }


def distance_contrast(
    *, inside_r: np.ndarray, inside_z: np.ndarray, blocks: np.ndarray, seed: int = 816
) -> list[float]:
    """Return arm Z's distance of the share inside from 90%, minus arm R's, with a 95% interval.

    Both arms are resampled together, in whole blocks. Negative means arm Z is closer to 90%.

    Args:
        inside_r: Whether each reading is inside arm R's band.
        inside_z: Whether each reading is inside arm Z's band.
        blocks: The week block of each row.
        seed: The seed of the resampling.

    Returns:
        The difference of distances from 90% as `[point, low, high]`, in shares of rows.
    """
    ids, inverse = np.unique(blocks, return_inverse=True)
    n = np.bincount(inverse).astype(float)
    sums = {
        "r": np.bincount(inverse, weights=inside_r.astype(float)),
        "z": np.bincount(inverse, weights=inside_z.astype(float)),
    }
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(N_RESAMPLES, len(ids)))
    total = n[draws].sum(axis=1)
    share_r = sums["r"][draws].sum(axis=1) / total
    share_z = sums["z"][draws].sum(axis=1) / total
    stat = np.abs(share_z - paths.NOMINAL_INSIDE) - np.abs(share_r - paths.NOMINAL_INSIDE)
    point_r = inside_r.mean()
    point_z = inside_z.mean()
    point = abs(point_z - paths.NOMINAL_INSIDE) - abs(point_r - paths.NOMINAL_INSIDE)
    return [float(point), float(np.percentile(stat, 2.5)), float(np.percentile(stat, 97.5))]


def verdict(  # noqa: PLR0911 - one return per line of the pre-registered map
    *,
    contrast: list[float],
    r_distance_points: float,
    guards_hold: bool,
    gates_passed: bool,
    half_width_points: float,
) -> tuple[str, str]:
    """Return the pre-registered verdict word and the line of the map that gave it.

    Args:
        contrast: The deciding contrast `[point, low, high]`: arm Z's distance of the share of raw
            readings inside the band from 90%, minus arm R's, in shares of rows.
        r_distance_points: Arm R's own distance from 90% at the deciding setting, in points.
        guards_hold: Whether guards (a) to (d) hold for arm Z at its own k.
        gates_passed: Whether gates G1 to G5 passed.
        half_width_points: The development power check's half-width, in points.

    Returns:
        The verdict word and a short reason. A half-width above the threshold means that a
        difference of that size is not resolvable, so `supported` and `refuted` then need an
        interval wholly beyond the threshold on its side of zero.
    """
    if not gates_passed:
        return "invalid", "a gate failed"
    point, low, high = (100.0 * c for c in contrast)
    limit = paths.PRIMARY_THRESHOLD_POINTS
    if r_distance_points < limit:
        return "inconclusive", "no headroom: arm R is already within 0.5 points of 90%"
    resolvable = half_width_points <= limit
    if point >= limit and low > (0.0 if resolvable else limit):
        return "refuted", "arm Z is further from 90% by at least 0.5 points"
    if not guards_hold:
        return "not supported", "a guard failed"
    if low > 0.0 and point < limit:
        return "not supported", "arm Z is further from 90%, by less than 0.5 points"
    if point <= -limit and high < (0.0 if resolvable else -limit):
        return "supported", "arm Z is closer to 90% by at least 0.5 points"
    if high < 0.0 and -limit < point < 0.0:
        return "small gain", "arm Z is closer to 90% by less than 0.5 points"
    return "inconclusive", "the interval includes zero"


def block_upper_bound(*, values: np.ndarray, blocks: np.ndarray, seed: int = 816) -> float:
    """Return the one-sided 95% upper bound of the mean of `values`, resampling whole blocks."""
    ids, inverse = np.unique(blocks, return_inverse=True)
    sums = np.bincount(inverse, weights=values)
    counts = np.bincount(inverse).astype(float)
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(N_RESAMPLES, len(ids)))
    means = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)
    return float(np.percentile(means, 95))


def pinball_q99(*, actual: np.ndarray, forecast: np.ndarray) -> np.ndarray:
    """Return each row's pinball loss at q99, in points of capacity."""
    diff = actual - forecast[:, scoring.Q99]
    return 100.0 * np.maximum(0.99 * diff, -0.01 * diff)


def m_final_flags(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return `rows` with `flagged`, `outage`, and `cleaned` (MW) from experiment 784's M_final."""
    mask, idle = score784.m_final()
    actuals = score784.actuals(mask=mask, idle=idle).select(
        "time_series_id", "valid_time", "flagged", "outage", "cleaned"
    )
    typed = rows.with_columns(pl.col("time_series_id").cast(pl.Int32))
    joined = typed.join(actuals, on=["time_series_id", "valid_time"], how="left", validate="m:1")
    return joined.with_columns(pl.col("time_series_id").cast(rows["time_series_id"].dtype))


def collect(
    *, refits: tuple[datetime, ...], dev: bool, wanted: dict[str, tuple[str, float]]
) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
    """Return the scored rows with the three targets and each wanted forecast's (rows, 13) array.

    Args:
        refits: The refits to score.
        dev: Whether the rows are development rows (valid times before 2026-07-01) or held-out.
        wanted: Forecast name to (arm, k), where the arm is `R` or `Z`.

    Returns:
        The rows, with `raw` and `cleaned_zero` as fractions of `new_mw`, and the forecasts.
    """
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    frame = data.load_cases(sites=sites_frame, folder=common_811.features_dir(inputs="WS"))
    pieces: list[pl.DataFrame] = []
    forecasts: dict[str, list[np.ndarray]] = {}
    for refit in refits:
        rows, cap = calibration.refit_rows(
            frame=frame,
            sites=sites_frame,
            refit=refit,
            end=paths.DEV_END if dev else paths.HELD_OUT_END,
            dev=dev,
        )
        new_mw = calibration.new_mw_of(rows=rows, cap=cap)
        for name, (arm, k) in wanted.items():
            seeds = paths.SEEDS if "E00816_DATA_DIR" not in os.environ else smoke_seeds(refit=refit)
            values = forecast(
                arm=arm,
                rows=rows,
                refit=refit,
                sites=sites,
                k=k,
                seeds=common_811.SEEDS if arm == "R" else seeds,
            )
            forecasts.setdefault(name, []).append(values)
        flagged = m_final_flags(rows=rows)
        pieces.append(
            flagged.select(
                "site",
                "valid_time",
                "band",
                "lead_run_hours",
                "flagged",
                "outage",
                refit=pl.lit(refit),
                month=pl.lit(f"{refit:%Y-%m}"),
                raw=pl.Series(rows["power"].to_numpy() / new_mw),
                cleaned_zero=pl.Series(flagged["cleaned"].to_numpy() / new_mw),
            )
        )
        print(f"refit {refit:%Y-%m-%d}: {rows.height:,} rows scored", flush=True)
    return pl.concat(pieces), {name: np.concatenate(parts) for name, parts in forecasts.items()}


def smoke_seeds(*, refit: datetime) -> tuple[int, ...]:
    """Return the seeds that a smoke run fitted at a refit (arm Z, scratch folder)."""
    return tuple(
        sorted(
            int(p.stem.split("seed")[1])
            for p in paths.model_dir().glob(f"wind_S_Z_{refit:%Y-%m-%d}_seed*.pt")
        )
    )


def gate_fit_ran(*, empty: bool, phase: str) -> bool:
    """Return whether the gate phase itself wrote seed 100 at the gate refit."""
    path = paths.fit_dir(empty=empty) / f"refit={paths.GATE_REFIT:%Y-%m-%d}_seed=100.json"
    return path.exists() and json.loads(path.read_text()).get("phase") == phase


def check_rows_equal_811(*, rows: pl.DataFrame) -> None:
    """Raise unless the scored rows are experiment 811's 289,569 held-out rows, in order."""
    stored = pl.read_parquet(paths.EXP811_DIR / "scored" / "rows.parquet")
    columns = ["site", "valid_time", "refit", "band", "lead_run_hours"]
    mine = rows.select(columns)
    theirs = stored.select(columns).with_columns(pl.col("refit").cast(mine["refit"].dtype))
    if not mine.equals(theirs) or not np.array_equal(
        rows["raw"].to_numpy(), stored["actual"].to_numpy()
    ):
        msg = f"the scored rows differ from experiment 811's {stored.height:,} rows"
        raise AssertionError(msg)


def inside_of(*, actual: np.ndarray, fcst: np.ndarray) -> np.ndarray:
    """Return whether each reading is inside the 5-95% band."""
    return ~((actual < fcst[:, scoring.Q05]) | (actual > fcst[:, scoring.Q95]))


def week_blocks_of(*, rows: pl.DataFrame) -> np.ndarray:
    """Return each row's week block of valid time."""
    return scoring.week_blocks(
        valid_days=rows["valid_time"].dt.epoch("d").to_numpy().astype(np.int64)
    )


def r_reproduction() -> dict[str, object]:
    """Gate G4: arm R reproduces experiment 811's pooled held-out numbers at k 1.2 and 1.0."""
    stored = json.loads((paths.EXP811_DIR / "held_out_report.json").read_text())["arms"]
    rows, forecasts = collect(
        refits=paths.HELD_OUT_REFITS,
        dev=False,
        wanted={"R_k1": ("R", 1.0), "R_k120": ("R", paths.R_K)},
    )
    check_rows_equal_811(rows=rows)
    found: dict[str, object] = {}
    worst = 0.0
    for name, key in (("R_k120", "widened"), ("R_k1", "unwidened")):
        raw = rows["raw"].to_numpy()
        mine = summarise(
            actual=raw, fcst=forecasts[name], select=np.ones(rows.height, dtype=bool), clip=True
        )
        mine_raw = summarise(
            actual=raw, fcst=forecasts[name], select=np.ones(rows.height, dtype=bool), clip=False
        )
        theirs = stored[key]["pooled"]
        diffs = {
            "rows": abs(mine["rows"] - theirs["rows"]),
            "inside": abs(mine["inside"] - theirs["inside"]),
            "above_q99": abs(mine["above_q99"] - theirs["above_q99"]),
            "inside_raw": abs(mine_raw["inside"] - theirs["inside_raw_reading"]),
            "quantile_score": abs(mine_raw["quantile_score"] - theirs["quantile_score"]),
        }
        worst = max(worst, *diffs.values())
        found[name] = {"mine": mine, "mine_raw": mine_raw, "differences": diffs}
    found["largest_difference"] = worst
    found["passed"] = worst <= R_REPRODUCTION_TOLERANCE
    return found


def power_check() -> dict[str, object]:
    """Return the deciding contrast on the development refits, before the held-out block opens."""
    choice = json.loads((paths.DATA_DIR / "k_choice_z.json").read_text())
    rows, forecasts = collect(
        refits=paths.DEV_REFITS,
        dev=True,
        wanted={
            "R_kown": ("R", float(choice["k_interpolated_arm_r"])),
            "Z_kown": ("Z", float(choice["k_interpolated"])),
            "R_k1": ("R", 1.0),
            "Z_k1": ("Z", 1.0),
        },
    )
    raw = rows["raw"].to_numpy()
    blocks = week_blocks_of(rows=rows)
    out: dict[str, object] = {"rows": rows.height}
    for label in ("kown", "k1"):
        contrast = distance_contrast(
            inside_r=inside_of(actual=raw, fcst=forecasts[f"R_{label}"]),
            inside_z=inside_of(actual=raw, fcst=forecasts[f"Z_{label}"]),
            blocks=blocks,
        )
        if label == "kown":
            first = contrast
        out[label] = {
            "z_minus_r_distance_from_90": contrast,
            "half_width_points": 100.0 * (contrast[2] - contrast[1]) / 2.0,
        }
    half_width = 100.0 * (first[2] - first[1]) / 2.0
    out["half_width_points"] = half_width
    out["resolvable"] = half_width <= paths.PRIMARY_THRESHOLD_POINTS
    return out


def held_out() -> None:  # noqa: PLR0915 - one linear report
    """Score the held-out block once and write `held_out_report.json`."""
    out = paths.DATA_DIR / "held_out_report.json"
    if out.exists():
        msg = f"{out} exists; the held-out block is scored once"
        raise FileExistsError(msg)
    choice = json.loads((paths.DATA_DIR / "k_choice_z.json").read_text())
    k_z = float(choice["k_interpolated"])
    k_r = float(choice["k_interpolated_arm_r"])
    gate = json.loads((paths.DATA_DIR / "gates.json").read_text())
    power = json.loads((paths.DATA_DIR / "power_check.json").read_text())
    if not gate["passed"]:
        msg = "gates.json says a gate failed; the held-out block stays closed"
        raise RuntimeError(msg)
    sites_frame = wind_sites().sort("site")
    labels = report_811.farm_labels(sites_frame=sites_frame)
    rows, forecasts = collect(
        refits=paths.HELD_OUT_REFITS,
        dev=False,
        wanted={
            "R_k1": ("R", 1.0),
            "R_k120": ("R", paths.R_K),
            "R_kown": ("R", k_r),
            "Z_k1": ("Z", 1.0),
            "Z_k120": ("Z", paths.R_K),
            "Z_kown": ("Z", k_z),
        },
    )
    check_rows_equal_811(rows=rows)
    raw = rows["raw"].to_numpy()
    covered = (rows["valid_time"] <= paths.M_FINAL_END).to_numpy()
    outage = rows["outage"].fill_null(value=False).to_numpy()
    keep = {
        "raw": np.ones(rows.height, dtype=bool),
        "clipped": np.ones(rows.height, dtype=bool),
        "raw_nonneg": raw >= 0.0,
        "cleaned_zero": covered & ~outage,
    }
    actual_of = {
        "raw": raw,
        "clipped": raw,
        "raw_nonneg": raw,
        "cleaned_zero": rows["cleaned_zero"].to_numpy(),
    }
    clip_of = {"raw": False, "clipped": True, "raw_nonneg": False, "cleaned_zero": False}
    if not np.isfinite(actual_of["cleaned_zero"][keep["cleaned_zero"]]).all():
        msg = "the cleaned-zero target has a null on a covered row"
        raise AssertionError(msg)
    print(
        f"rows after M_final's last ERA5 hour: {int((~covered).sum()):,}; outage rows dropped: "
        f"{int((covered & outage).sum()):,}; "
        f"cleaned-zero rows: {int(keep['cleaned_zero'].sum()):,}",
        flush=True,
    )
    blocks = week_blocks_of(rows=rows)
    bands = rows["band"].to_numpy()
    flagged = rows["flagged"].fill_null(value=False).to_numpy()
    slices: dict[str, np.ndarray] = {"pooled": np.ones(rows.height, dtype=bool)}
    for b in range(4):
        slices[f"band_{b}"] = bands == b
    for month in sorted(rows["month"].unique().to_list()):
        slices[f"month_{month}"] = (rows["month"] == month).to_numpy()
    for site, label in labels.items():
        slices[f"farm_{label}"] = (rows["site"] == site).to_numpy()
    slices["flagged_m_final"] = flagged & covered
    slices["unflagged_m_final"] = ~flagged & covered
    report: dict[str, Any] = {
        "k_z": k_z,
        "k_r": k_r,
        "gates": gate,
        "power_check": power,
        "rows": rows.height,
        "rows_cleaned_zero_target": int(keep["cleaned_zero"].sum()),
        "rows_after_m_final_end": int((~covered).sum()),
        "rows_outage_dropped": int((covered & outage).sum()),
        "negative_readings": {
            "pooled": float((raw < 0).mean()),
            **{
                f"farm_{label}": float((raw[(rows["site"] == site).to_numpy()] < 0).mean())
                for site, label in labels.items()
            },
        },
        "forecasts": {},
    }
    for name, fcst in forecasts.items():
        report["forecasts"][name] = {
            target: {
                label: summarise(
                    actual=actual_of[target],
                    fcst=fcst,
                    select=sel & keep[target],
                    clip=clip_of[target],
                )
                for label, sel in slices.items()
            }
            for target in keep
        }
    inside = {name: inside_of(actual=raw, fcst=fcst) for name, fcst in forecasts.items()}
    contrasts = {
        "own_interpolated_k_deciding": distance_contrast(
            inside_r=inside["R_kown"], inside_z=inside["Z_kown"], blocks=blocks
        ),
        "matched_k1": distance_contrast(
            inside_r=inside["R_k1"], inside_z=inside["Z_k1"], blocks=blocks
        ),
        "matched_k120": distance_contrast(
            inside_r=inside["R_k120"], inside_z=inside["Z_k120"], blocks=blocks
        ),
    }
    report["contrasts_distance_from_90_z_minus_r"] = contrasts
    zk = report["forecasts"]["Z_kown"]
    score_gap = (
        zk["raw"]["pooled"]["quantile_score"]
        - report["forecasts"]["R_kown"]["raw"]["pooled"]["quantile_score"]
    )
    harm = pinball_q99(actual=raw, forecast=forecasts["Z_kown"]) - pinball_q99(
        actual=raw, forecast=forecasts["R_kown"]
    )
    harm_bound = block_upper_bound(values=harm, blocks=blocks)
    guards = {
        "a_above_q99_clipped_at_most_1pct": zk["clipped"]["pooled"]["above_q99"]
        <= paths.GUARD_ABOVE_Q99,
        "b_every_band_inside_clipped_at_least_88pct": all(
            zk["clipped"][f"band_{b}"]["inside"] >= paths.GUARD_BAND_INSIDE for b in range(4)
        ),
        "c_raw_score_gap_points": score_gap,
        "c_holds": score_gap <= paths.GUARD_SCORE_POINTS,
        "d_q99_pinball_harm_raw_mean_points": float(harm.mean()),
        "d_q99_pinball_harm_raw_upper_bound_points": harm_bound,
        "d_holds": harm_bound <= paths.GUARD_Q99_PINBALL_POINTS,
    }
    report["guards"] = guards
    guards_hold = bool(
        guards["a_above_q99_clipped_at_most_1pct"]
        and guards["b_every_band_inside_clipped_at_least_88pct"]
        and guards["c_holds"]
        and guards["d_holds"]
    )
    r_inside = report["forecasts"]["R_kown"]["raw"]["pooled"]["inside"]
    word, reason = verdict(
        contrast=contrasts["own_interpolated_k_deciding"],
        r_distance_points=100.0 * abs(r_inside - paths.NOMINAL_INSIDE),
        guards_hold=guards_hold,
        gates_passed=bool(gate["passed"]),
        half_width_points=float(power["half_width_points"]),
    )
    report["verdict"] = word
    report["verdict_reason"] = reason
    out.write_text(json.dumps(report, indent=2, default=float))
    scored = paths.DATA_DIR / "scored"
    scored.mkdir(parents=True, exist_ok=True)
    rows.write_parquet(scored / "rows.parquet")
    for name, values in forecasts.items():
        np.save(scored / f"{name}.npy", values)
    print(f"contrasts (Z minus R, distance of raw share inside from 90%): {contrasts}")
    print(f"guards: {guards}\nverdict: {word} ({reason})", flush=True)


def smoke() -> None:
    """Score one development refit from smoke fits: the whole scoring path, validation rows only."""
    if "E00816_DATA_DIR" not in os.environ:
        msg = "the smoke stage needs E00816_DATA_DIR set"
        raise RuntimeError(msg)
    refit = paths.DEV_REFITS[4]
    rows, forecasts = collect(
        refits=(refit,), dev=True, wanted={"Z_k1": ("Z", 1.0), "Z_k120": ("Z", paths.R_K)}
    )
    raw = rows["raw"].to_numpy()
    blocks = week_blocks_of(rows=rows)
    contrast = distance_contrast(
        inside_r=inside_of(actual=raw, fcst=forecasts["Z_k1"]),
        inside_z=inside_of(actual=raw, fcst=forecasts["Z_k120"]),
        blocks=blocks,
    )
    print("smoke contrast (a path test only):", contrast)
    print(
        "smoke verdict map:",
        verdict(
            contrast=contrast,
            r_distance_points=3.0,
            guards_hold=True,
            gates_passed=True,
            half_width_points=0.1,
        ),
    )
    harm = pinball_q99(actual=raw, forecast=forecasts["Z_k120"]) - pinball_q99(
        actual=raw, forecast=forecasts["Z_k1"]
    )
    print("smoke q99 harm upper bound:", block_upper_bound(values=harm, blocks=blocks))
    outage = rows["outage"].fill_null(value=False).to_numpy()
    for name, fcst in forecasts.items():
        for target, act, clip, sel in (
            ("raw", raw, False, np.ones(rows.height, dtype=bool)),
            ("clipped", raw, True, np.ones(rows.height, dtype=bool)),
            ("cleaned_zero", rows["cleaned_zero"].to_numpy(), False, ~outage),
        ):
            print(name, target, summarise(actual=act, fcst=fcst, select=sel, clip=clip))
        if not (np.diff(fcst, axis=1) >= 0).all() or not np.isfinite(fcst).all():
            msg = "a smoke forecast is unsorted or not finite"
            raise AssertionError(msg)


def main() -> None:
    """Run the chosen stage."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=("gates", "choose-k", "power-check", "held-out", "smoke"), required=True
    )
    args = parser.parse_args()
    paths.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "gates":
        worst = readout_gate()
        found = leakage()
        reproduction = r_reproduction()
        fit_gates = {
            "G1_refit_gate_fit_exists": gate_fit_ran(empty=False, phase="gate"),
            "G2_empty_mask_fit_exists": gate_fit_ran(empty=True, phase="empty-mask"),
        }
        passed = bool(
            all(entry["ok"] for entry in found.values())
            and all(fit_gates.values())
            and reproduction["passed"]
        )
        (paths.DATA_DIR / "gates.json").write_text(
            json.dumps(
                {
                    "G3_readout_largest_difference_mw": worst,
                    "G4_r_reproduction": reproduction,
                    "G5_leakage": found,
                    **fit_gates,
                    "passed": passed,
                },
                indent=2,
                default=float,
            )
        )
        if not passed:
            print("A GATE FAILED", flush=True)
        print(
            f"gates: read-out {worst:.2e} MW; R reproduction "
            f"{reproduction['passed']}; passed {passed}",
            flush=True,
        )
        if not passed:
            sys.exit(1)
    elif args.stage == "smoke":
        smoke()
    elif args.stage == "choose-k":
        out = paths.DATA_DIR / "k_choice_z.json"
        if out.exists():
            msg = f"{out} exists; k is chosen once"
            raise FileExistsError(msg)
        choice = choose_k_z()
        out.write_text(json.dumps(choice, indent=2))
        print(f"chosen k = {choice['k']}", flush=True)
    elif args.stage == "power-check":
        out = paths.DATA_DIR / "power_check.json"
        if out.exists():
            msg = f"{out} exists; the power check runs once"
            raise FileExistsError(msg)
        result = power_check()
        out.write_text(json.dumps(result, indent=2, default=float))
        print(f"power check: {result}", flush=True)
    else:
        held_out()


if __name__ == "__main__":
    paths.guarded_main(main)
