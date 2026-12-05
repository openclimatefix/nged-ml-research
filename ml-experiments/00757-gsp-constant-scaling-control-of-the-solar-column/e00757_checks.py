# ruff: noqa: E501
"""Experiment 757: experiment 753's checks, run on arms S1, SP, and K (CPU).

Run with `PYTHONPATH` holding every experiment folder (`source ml-experiments/00524*/env.sh`) and
with `E755_ROOT` set to this experiment's root and `E00740_ROOT` set to `<757 data>/K` (`gpu.sh`
does, with `E757_ARM=K`).

The readouts are experiment 753's (`e00753_checks.py`), run on this experiment's models `S1`
(experiment 753's stored arm S, the control), `SP` (experiment 755's stored surrogate-probe arm),
and `K`. Before running them this script points experiment 753's modules at this experiment's
root and model names: `E753_ROOT` becomes `<757 root>` (through `bind_root`), the model folders are
this experiment's, and the model list holds the three models. Experiment 753's top-decile and
contrast readouts name the control `C`, so this script has its own copies of those two, with the
control `S1`. The checks are:

1. the top decile of PV_Live's load factor: each model's reading minus median, MAE, and CRPS, and
   each of K minus S1, SP minus S1, and K minus SP with a month-block 95% interval;
2. the fitted clip level `k_g` after fine-tuning: arm K's from this experiment's `kg-log`, beside
   arm SP's and experiment 753's arm S (both read only);
3. the smoothness of the median beside the readings (the mean absolute second difference);
4. the median minus the mean forecast;
5. the window-edge step statistic;
6. the origin-known error slope on the short-wave anomaly;
7. the error of the median beside each CRPS contrast;
8. the tails: coverage of the q05 to q95 interval, the share of readings below q01 and q05 and
   above q95 and q99, and the pinball loss at those levels.

The checks read one model and seed at a time (each model's seeds are averaged as they are read).
Output: `<757 root>/scores/checks.json` and `<757 root>/logs/checks.txt`. In smoke mode
(`E757_SMOKE=1`) the readouts run once on the validation forecasts of fold 2026-03 and seed 0,
without baselines; every number is smoke-only.

Usage: python e00757_checks.py [--resamples 20000]
"""

import argparse
import json
import resource
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00753_checks as c753  # ty: ignore[unresolved-import]
import e00753_columns as columns  # ty: ignore[unresolved-import]
import e00753_common as k753  # ty: ignore[unresolved-import]
import e00753_report as r753  # ty: ignore[unresolved-import]
import e00753_score as s753  # ty: ignore[unresolved-import]
import e00757_common as mine
import e00757_score as score
import numpy as np
import polars as pl

SITES: tuple[str, ...] = columns.GRID_SITES
CONTROL: str = score.CONTROL
ARMS: tuple[str, ...] = ("SP", "K")
"""The models whose contrasts with the control are read (K minus SP is added where a contrast needs it)."""


def bind_753_modules() -> None:
    """Point experiment 753's score, report, and checks modules at this experiment."""
    mine.bind_root(arm="K")
    s753.model_dir = score.model_dir  # ty: ignore[invalid-assignment]
    s753.active_baselines = lambda: () if mine.is_smoke() else s753.BASELINES  # ty: ignore[invalid-assignment]
    c753.MODEL_NAMES = score.MODELS
    r753.ARMS = ARMS


def kg_of(*, path: Path) -> dict[str, Any] | None:
    """Return a `kg-log` record's fine-tuned `k_g` summary per grid supply point, or None if the file is missing."""
    if not path.exists():
        return None
    body = json.loads(path.read_text())
    rows = [r for r in body["k_g"] if r["stage"] == "finetune"]
    if not rows:
        return None
    values = np.array([r["k_g"] for r in rows])
    out: dict[str, Any] = {"networks": len(rows)}
    for j, site in enumerate(SITES):
        v = values[:, j]
        out[site] = {
            "median": float(np.median(v)),
            "min": float(v.min()),
            "max": float(v.max()),
            "implied_dc_ac_median": float(1 / np.median(v)),
        }
    shares = list(body["clip_active_share"].values())
    for site in SITES:
        taken = [s[site] for s in shares if s.get(site) is not None]
        if taken:
            out[site]["clip_active_share_median"] = float(np.median(taken))
    return out


def kg_section() -> dict[str, Any]:
    """Return check 2: arm K's fitted `k_g` after fine-tuning, beside arm SP's and experiment 753's arm S."""
    c753.emit("\n=== Check 2: fitted clip level k_g after fine-tuning ===")
    sources = {
        "K": mine.arm_dir(arm="K") / "checks" / "kg_log.json",
        "SP": mine.E755_SP_KG,
        "S1": mine.E753_S_KG,
    }
    out: dict[str, Any] = {}
    for model, path in sources.items():
        body = kg_of(path=path)
        if body is None:
            c753.emit(f"  {model}: missing {path}")
            continue
        out[model] = body
        for site in SITES:
            s = body[site]
            share = s.get("clip_active_share_median")
            c753.emit(
                f"  {model}, {site}: median {s['median']:.3f} (min {s['min']:.3f}, max {s['max']:.3f}) "
                f"over {body['networks']} networks; implied DC:AC {s['implied_dc_ac_median']:.2f}"
                + (
                    f"; share of daylight test rows above k_g {share:.3f}"
                    if share is not None
                    else ""
                )
            )
    return out


def top_decile(*, capacity: dict[int, float], n_resamples: int) -> dict[str, Any]:
    """Return check 1: the errors of each model on the top decile of PV_Live's load factor.

    A copy of experiment 753's readout with the control named `S1` and the contrasts K minus S1,
    SP minus S1, and K minus SP.
    """
    labels = columns.pvlive_labels()
    grid = columns.load_solar_grid()
    start = int(columns.GRID_START.timestamp() * 1e6)
    out: dict[str, Any] = {}
    models = score.MODELS
    c753.emit(
        "\n=== Check 1: top decile of PV_Live's load factor (selection months, all leads) ==="
    )
    for series in mine.SERIES:
        primary = c753.PRIMARY_OF_SERIES[series]
        frame = (
            r753.losses()
            .filter(
                pl.col("time_series_id") == series,
                pl.col("selection"),
                pl.col("model").is_in([f"{m}_avg" for m in models]),
            )
            .select(*r753.ROW_KEYS, "model", "crps13", "abs_err", "err")
            .collect()
            .pivot(on="model", index=r753.ROW_KEYS, values=["crps13", "abs_err", "err"])
        )
        index = (frame["valid_time"].dt.epoch("us").to_numpy() - start) // 1_800_000_000
        load_factor = labels[primary, index] * k753.LOAD_FACTOR_SCALE[1] + k753.LOAD_FACTOR_SCALE[0]
        daylight = grid["ghi_cs"][primary, index] >= k753.DAYLIGHT_FLOOR_W_M2
        known = daylight & np.isfinite(load_factor)
        unique = np.unique(index[known])
        threshold = float(
            np.percentile(
                labels[primary, unique] * k753.LOAD_FACTOR_SCALE[1] + k753.LOAD_FACTOR_SCALE[0], 90
            )
        )
        top = known & (load_factor >= threshold)
        sub = frame.filter(pl.Series(top))
        cap = capacity[series]
        body: dict[str, Any] = {
            "threshold_load_factor": threshold,
            "rows": sub.height,
            "models": {},
        }
        c753.emit(
            f"{r753.SERIES_LABEL[series]}: load factor threshold {threshold:.3f}; {sub.height:,} rows"
        )
        for m in models:
            reading_minus_median = -sub[f"err_{m}_avg"].to_numpy()
            body["models"][m] = {
                "mean_reading_minus_median_points": float(reading_minus_median.mean()),
                "mean_reading_minus_median_mw": float(reading_minus_median.mean() * cap / 100),
                "mae_points": float(sub[f"abs_err_{m}_avg"].mean()),  # ty: ignore[invalid-argument-type]
                "mae_mw": float(sub[f"abs_err_{m}_avg"].mean() * cap / 100),  # ty: ignore[unsupported-operator]
                "crps": float(sub[f"crps13_{m}_avg"].mean()),  # ty: ignore[invalid-argument-type]
            }
            b = body["models"][m]
            c753.emit(
                f"  {m}: reading minus median {b['mean_reading_minus_median_points']:+.3f} points "
                f"({b['mean_reading_minus_median_mw']:+.3f} MW); MAE {b['mae_points']:.3f}; "
                f"CRPS {b['crps']:.3f}"
            )
        for a, b_name in (("K", CONTROL), ("SP", CONTROL), ("K", "SP")):
            for metric in ("crps13", "abs_err"):
                diff = sub[f"{metric}_{a}_avg"] - sub[f"{metric}_{b_name}_avg"]
                blocks = (
                    sub.with_columns(d=diff)
                    .group_by("month")
                    .agg(t=pl.col("d").sum(), n=pl.len())
                    .sort("month")
                )
                data = r753.block_bootstrap(
                    month_values=blocks["t"].to_numpy(),
                    counts=blocks["n"].to_numpy().astype(np.float64),
                    n_resamples=n_resamples,
                )
                point = float(diff.mean())  # ty: ignore[invalid-argument-type]
                body[f"{a}_minus_{b_name}_{metric}"] = {"point": point, **data}
                c753.emit(
                    f"  {a} minus {b_name}, {metric}: {point:+.4f} [{data['lower_95']:+.4f}, {data['upper_95']:+.4f}] (month-block 95%)"
                )
        out[str(series)] = body
    return out


def contrast_section(*, n_resamples: int) -> dict[str, Any]:
    """Return check 7: the error of the median beside each CRPS contrast (audit trigger 3)."""
    c753.emit("\n=== Check 7: error of the median beside each CRPS contrast (audit trigger 3) ===")
    out: dict[str, Any] = {}
    keep = r753.SLICES["primary rows, selection months"]
    for a, b in (("K", CONTROL), ("SP", CONTROL), ("K", "SP")):
        for series in mine.SERIES:
            frame = (
                r753.losses()
                .filter(
                    pl.col("time_series_id") == series,
                    keep,
                    pl.col("model").is_in([f"{a}_avg", f"{b}_avg"]),
                )
                .select(*r753.ROW_KEYS, "model", "abs_err")
                .collect()
                .pivot(on="model", index=r753.ROW_KEYS, values="abs_err")
            )
            diff = frame[f"{a}_avg"] - frame[f"{b}_avg"]
            blocks = (
                frame.with_columns(d=diff)
                .group_by("month")
                .agg(t=pl.col("d").sum(), n=pl.len())
                .sort("month")
            )
            data = r753.block_bootstrap(
                month_values=blocks["t"].to_numpy(),
                counts=blocks["n"].to_numpy().astype(np.float64),
                n_resamples=n_resamples,
            )
            crps = r753.paired_blocks(a=f"{a}_avg", b=f"{b}_avg", series=series, keep=keep)
            crps_point = float(crps["totals"].sum() / crps["counts"].sum())
            point = float(diff.mean())  # ty: ignore[invalid-argument-type]
            agrees = bool(np.sign(point) == np.sign(crps_point))
            out[f"{a}_minus_{b}_{series}"] = {
                "mae_point": point,
                **data,
                "crps_point": crps_point,
                "sign_agrees_with_crps": agrees,
            }
            c753.emit(
                f"{a} minus {b}, {r753.SERIES_LABEL[series]}: MAE of the median {point:+.4f} "
                f"[{data['lower_95']:+.4f}, {data['upper_95']:+.4f}] (month-block 95%, no seed variance); "
                f"CRPS contrast {crps_point:+.4f}; signs agree: {agrees}"
            )
    return out


def tail_section(*, capacity: dict[int, float]) -> dict[str, Any]:
    """Return check 8: the tail coverage and pinball loss of each model, selection months, all leads."""
    c753.emit(
        "\n=== Check 8: tails (selection months, all leads; coverage and tail shares in percent) ==="
    )
    table = r753.aggregate(
        keep=r753.SLICES["all leads, selection months"], by=[], capacity=capacity
    ).filter(pl.col("model").is_in([f"{m}_avg" for m in score.MODELS]))
    shown = table.select(
        "time_series_id",
        "model",
        "in90",
        "below_q01",
        "below_q05",
        "above_q95",
        "above_q99",
        "pinball_q01",
        "pinball_q05",
        "pinball_q95",
        "pinball_q99",
    )
    for row in shown.iter_rows(named=True):
        c753.emit(
            f"{r753.SERIES_LABEL[row['time_series_id']]}, {row['model']}: q05 to q95 coverage "
            f"{row['in90']:.2f}%; below q01 {row['below_q01']:.2f}%, below q05 {row['below_q05']:.2f}%, "
            f"above q95 {row['above_q95']:.2f}%, above q99 {row['above_q99']:.2f}%; pinball q01 "
            f"{row['pinball_q01']:.4f}, q05 {row['pinball_q05']:.4f}, q95 {row['pinball_q95']:.4f}, "
            f"q99 {row['pinball_q99']:.4f}"
        )
    return {"by_model": shown.to_dicts()}


def run(*, n_resamples: int) -> None:
    """Compute and print every readout, and write the JSON and the text log."""
    started = time.monotonic()
    bind_753_modules()
    score.check_roots()
    arms = tuple(m for m in score.MODELS if m != CONTROL)
    seeds = tuple(score.active_seeds())
    before = k740.shared_listing()
    with mine.listing_guard():
        truth, capacity = s753.truth_and_capacity()
        acc = c753.Accumulator()
        for month in score.active_months():
            fold = score.mean_fold(month=month, seeds=seeds, truth=truth, arms=arms)
            c753.fold_checks(month=month, fold=fold, seeds=seeds, acc=acc, capacity=capacity)
            print(f"read {month}", flush=True)
        results: dict[str, Any] = {"resamples": n_resamples}
        results["top_decile"] = top_decile(capacity=capacity, n_resamples=n_resamples)
        results["kg"] = kg_section()
        results.update(c753.print_accumulated(acc=acc))
        results["edge"] = c753.edge_section()
        results["slope"] = c753.slope_section(acc=acc, n_resamples=n_resamples)
        results["median_error_contrast"] = contrast_section(n_resamples=n_resamples)
        results["tails"] = tail_section(capacity=capacity)
    k740.assert_shared_unchanged(before=before)
    seconds = time.monotonic() - started
    peak_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    c753.emit(f"\nruntime {seconds:.0f} s; peak resident memory {peak_mb:.0f} MB")
    results.update(runtime_s=seconds, peak_rss_mb=peak_mb, written=datetime.now(tz=UTC).isoformat())
    mine.write_text_atomic(
        target=mine.scores_dir() / "checks.json", text=json.dumps(results, indent=1, default=float)
    )
    mine.write_text_atomic(target=mine.logs_dir() / "checks.txt", text="\n".join(c753.LINES) + "\n")


def main() -> None:
    """Parse the arguments and run the readouts under experiment 740's failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--resamples", type=int, default=mine.RESAMPLES)
    args = parser.parse_args()
    raise SystemExit(
        k740.run_guarded(phase="checks 757", arm="K", main=lambda: run(n_resamples=args.resamples))
    )


if __name__ == "__main__":
    main()
