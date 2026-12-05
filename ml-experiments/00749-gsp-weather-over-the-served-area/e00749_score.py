"""Experiment 749: per-month loss totals, the planned contrasts, and the verdict (CPU, streaming).

Reads each arm's 13-level forecasts (`arm_{A,P}/work/gsp/seed_preds13/K_LG35_B1/`), experiment
740's stored arm R forecasts (seeds 0 and 1) and its stored climatology and manual-heuristic losses,
and experiment 740's cleaned readings (`e00748_common.load_truth`, which drops the `substation_zero`
half-hours). One fold is held in memory at a time. Every forecast is cut to the scored window (the
672 half-hours from 12:00 UTC on the origin day, 3 hours after the native 09:00 origin, for 14 days)
and scored by experiment 748's `score`: CRPS as twice the mean pinball loss over NGED's 13 delivery
levels, the median's error, the share of readings below the median, q05 to q95 coverage, and the
tails at q01, q05, q95, and q99.

Each fold's rows are summed by arm, seed, series, midday (valid times 09:00 to 15:00 UTC
inclusive), lead day, and cold winter night (December to February, 18:00 to 06:00 Europe/London)
into `scores/{rows}/month_sums.parquet`. Because arms A and P hold the same rows (asserted per fold
and seed), a paired difference's month total is the difference of the arms' month totals, so every
contrast is read from those totals:

- C0: A minus P CRPS in points of capacity, the two GSPs weighted equally, all folds and leads,
  on the mean over the 10 seed pairs; 95% month-block bootstrap (`studies.bootstrap
  .bootstrap_month_totals`, one row per series weighted by the year's row count, so the full-sample
  value is the plain average of the two series' means);
- C1 (series 28, D1) and C2 (series 27, D6): the same per series at 97.5%;
- the seed rule: A beats P on C0 in at least 8 of the 10 seed pairs;
- the verdict map of the plan; the placebo check (P minus experiment 740's arm R, seeds 0 and 1,
  pooled as C0: its absolute point estimate must not exceed its own 95% half-width);
- outside the verdict: midday and lead-day contrasts, the share below the median and the midday
  mean error of the median (MW) at series 28, the tails, cold winter nights, the normalised MAE of
  the median, arm P's spread over seeds, the references, and the fit checks (both arms must hold
  the same training rows and the same standardiser per fold).

Usage: python e00749_score.py [--rows {test|validation}] [--months ...] [--seeds ...] [--smoke]
"""

import argparse
import json
import resource
import sys
from typing import Any, Final

import e00748_common as c748  # ty: ignore[unresolved-import]
import e00749_common as k
import numpy as np
import polars as pl

KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
TAG: Final[str] = "K_LG35_B1"
POINTS: Final[float] = 100.0
"""Shares of capacity to points of capacity."""
THRESHOLD: Final[float] = 0.10
"""The plan's minimum gain, points of CRPS."""
SEED_RULE: Final[int] = 8
FAMILY_LEVEL: Final[float] = 97.5
MIDDAY_MINUTES: Final[tuple[int, int]] = (9 * 60, 15 * 60)
WINTER_MONTHS: Final[tuple[int, ...]] = (12, 1, 2)
NIGHT_HOURS: Final[tuple[int, int]] = (18, 6)
REFERENCE_SEEDS: Final[tuple[int, ...]] = (0, 1)
METRICS: Final[tuple[str, ...]] = (
    "crps13",
    "err",
    "abs_err",
    "below50",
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
GROUPS: Final[list[str]] = [
    "arm",
    "seed",
    "time_series_id",
    "month",
    "midday",
    "lead_day",
    "winter_night",
]


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(k.SEEDS))
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.months is None:
        args.months = [k.SMOKE_MONTH] if args.smoke else list(k.MONTHS)
    return args


def window(*, frame: pl.DataFrame, seed: int) -> pl.DataFrame:
    """Cut a forecast to the scored window and relabel it to 12:00 UTC, as experiment 748 does."""
    start = pl.col("power_fcst_init_time") + c748.WINDOW_START
    frame = frame.filter(
        pl.col("valid_time") >= start, pl.col("valid_time") < start + c748.WINDOW_LENGTH
    ).with_columns(power_fcst_init_time=start)
    values = np.sort(frame.select(c748.COLUMNS).to_numpy().astype(np.float64), axis=1)
    return frame.select(
        pl.col("time_series_id").cast(pl.Int32),
        "power_fcst_init_time",
        "valid_time",
        *[pl.Series(c, values[:, i]) for i, c in enumerate(c748.COLUMNS)],
        seed=pl.lit(seed, dtype=pl.Int64),
    )


def arm_forecast(*, arm: k.ArmType, rows: str, month: str, seed: int) -> pl.DataFrame:
    """Return one arm's windowed forecast of one fold and seed."""
    suffix = "_val" if rows == "validation" else ""
    path = (
        k.arm_root(arm=arm)
        / "work"
        / "gsp"
        / f"seed_preds13{suffix}"
        / TAG
        / f"{month}_s{seed}.parquet"
    )
    return window(frame=pl.read_parquet(path), seed=seed)


def labelled(*, losses: pl.DataFrame, arm: str) -> pl.DataFrame:
    """Add the slice labels to per-row losses."""
    minutes = pl.col("valid_time").dt.hour().cast(pl.Int32) * 60 + pl.col("valid_time").dt.minute()
    local = pl.col("valid_time").dt.convert_time_zone("Europe/London")
    night = local.dt.month().is_in(WINTER_MONTHS) & (
        (local.dt.hour() >= NIGHT_HOURS[0]) | (local.dt.hour() < NIGHT_HOURS[1])
    )
    return losses.with_columns(
        arm=pl.lit(arm),
        month=pl.col("power_fcst_init_time").dt.strftime("%Y-%m"),
        midday=minutes.is_between(*MIDDAY_MINUTES),
        lead_day=pl.col("lead_days").floor().cast(pl.Int32),
        winter_night=night,
    )


def sums(*, losses: pl.DataFrame) -> pl.DataFrame:
    """Return the metric totals and row counts by `GROUPS`."""
    return losses.group_by(GROUPS).agg(*[pl.col(m).sum() for m in METRICS], n=pl.len())


def score_month(
    *, month: str, args: argparse.Namespace, truth: pl.DataFrame
) -> tuple[pl.DataFrame, dict]:
    """Return one fold's totals for every arm and seed, and the fold's row checks."""
    parts = []
    keys_of: dict[int, pl.DataFrame] = {}
    checks: dict[str, Any] = {}
    for arm in k.ARMS:
        for seed in args.seeds:
            forecast = arm_forecast(arm=arm, rows=args.rows, month=month, seed=seed)
            scored = forecast.join(
                truth, on=["time_series_id", "valid_time"], how="inner", validate="m:1"
            )
            keys = scored.select(KEYS).sort(KEYS)
            if seed in keys_of and not keys.equals(keys_of[seed]):
                msg = f"{month} s{seed}: arms A and P hold different scored rows"
                raise k.BuildError(msg)
            keys_of[seed] = keys
            checks[f"{arm}_s{seed}"] = {
                "window_rows": forecast.height,
                "scored_rows": scored.height,
                "dropped_without_reading": forecast.height - scored.height,
            }
            parts.append(sums(losses=labelled(losses=c748.score(frame=scored), arm=arm)))
    if args.rows == "test" and not args.smoke:
        for seed in REFERENCE_SEEDS:
            forecast = c748.load_forecasts(month=month, seed=seed).drop("native_init", "mean")
            scored = forecast.join(
                truth, on=["time_series_id", "valid_time"], how="inner", validate="m:1"
            )
            if not scored.select(KEYS).sort(KEYS).equals(keys_of[seed]):
                msg = f"{month} s{seed}: experiment 740's arm R holds different scored rows"
                raise k.BuildError(msg)
            parts.append(sums(losses=labelled(losses=c748.score(frame=scored), arm="R")))
        stored = pl.read_parquet(c748.LOSSES / f"{month}.parquet").filter(
            pl.col("model").is_in(["climatology", "manual_heuristic"]), pl.col("seed") == 0
        )
        for model in ("climatology", "manual_heuristic"):
            rows = stored.filter(pl.col("model") == model)
            checks[f"{model}_rows"] = rows.height
            parts.append(
                rows.group_by("time_series_id")
                .agg(pl.col("crps13").sum(), n=pl.len())
                .with_columns(arm=pl.lit(model), month=pl.lit(month))
            )
    return pl.concat(parts, how="diagonal_relaxed"), checks


def month_totals(
    *,
    table: pl.DataFrame,
    arm: str,
    seeds: list[int],
    series: int | None,
    months: list[str],
    where: pl.Expr | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return CRPS totals (points) per seed and month, and the row counts per month, for one arm.

    With `series` None the two series are pooled with equal weight: each series' rows carry the
    weight (all rows) / (2 x the series' rows over the year).
    """
    frame = table.filter(pl.col("arm") == arm)
    if where is not None:
        frame = frame.filter(where)
    ids = [series] if series is not None else list(k.SITE_OF_SERIES)
    year = (
        frame.filter(pl.col("seed") == seeds[0]).group_by("time_series_id").agg(pl.col("n").sum())
    )
    count = dict(year.rows())
    total = sum(count[s] for s in ids)
    weight = {s: (total / (len(ids) * count[s])) for s in ids}
    out = np.zeros((len(seeds), len(months)))
    n = np.zeros(len(months))
    for j, month in enumerate(months):
        for s in ids:
            part = frame.filter(pl.col("month") == month, pl.col("time_series_id") == s)
            for i, seed in enumerate(seeds):
                out[i, j] += (
                    weight[s] * float(part.filter(pl.col("seed") == seed)["crps13"].sum()) * POINTS
                )
            n[j] += float(part.filter(pl.col("seed") == seeds[0])["n"].sum())
    return out, n


def contrast(
    *,
    table: pl.DataFrame,
    treatment: str,
    reference: str,
    seeds: list[int],
    series: int | None,
    months: list[str],
    level: float,
    where: pl.Expr | None = None,
) -> dict[str, Any]:
    """Return a paired contrast on the mean over seed pairs, with its month-block interval."""
    from studies.bootstrap import bootstrap_month_totals

    a, n = month_totals(
        table=table, arm=treatment, seeds=seeds, series=series, months=months, where=where
    )
    b, n_b = month_totals(
        table=table, arm=reference, seeds=seeds, series=series, months=months, where=where
    )
    if not np.array_equal(n, n_b):
        msg = f"{treatment} and {reference} hold different row counts per month"
        raise k.BuildError(msg)
    keep = n > 0
    a, b, n = a[:, keep], b[:, keep], n[keep]
    diff = a - b
    mean_over_pairs = diff.mean(axis=0, keepdims=True)
    lower, upper = bootstrap_month_totals(month_sums=mean_over_pairs, month_counts=n, level=level)
    per_seed = {int(s): float(diff[i].sum() / n.sum()) for i, s in enumerate(seeds)}
    return {
        "difference": float(mean_over_pairs.sum() / n.sum()),
        "lower": lower,
        "upper": upper,
        "level": level,
        "per_seed": per_seed,
        "rows": int(n.sum()),
        "months": int(keep.sum()),
        "series": series if series is not None else "both, equal weight",
    }


def verdict(*, c0: dict[str, Any], c1: dict[str, Any], c2: dict[str, Any], seed_rule: bool) -> str:
    """Apply the plan's verdict map."""
    below = c0["upper"] < 0
    loss_at_one = c1["lower"] > 0 or c2["lower"] > 0
    if below and c0["difference"] <= -THRESHOLD and seed_rule:
        return "partly supported (audit)" if loss_at_one else "supported"
    if below and seed_rule:
        return "small gain"
    if c0["lower"] >= -THRESHOLD and c0["upper"] <= THRESHOLD:
        return "not supported"
    if c0["lower"] > 0:
        return "refuted"
    return "inconclusive"


def arm_summary(*, table: pl.DataFrame, where: pl.Expr | None = None) -> list[dict[str, Any]]:
    """Return each arm's metric means per series (seed-averaged and per seed), MW where useful."""
    frame = table.filter(pl.col("arm").is_in([*k.ARMS, "R"]))
    if where is not None:
        frame = frame.filter(where)
    cap = pl.col("time_series_id").replace_strict(k.CAPACITY_MW, return_dtype=pl.Float64)
    per_seed = frame.group_by("arm", "seed", "time_series_id").agg(
        *[pl.col(m).sum() for m in METRICS], n=pl.col("n").sum()
    )
    means = per_seed.with_columns(*[(pl.col(m) / pl.col("n")) for m in METRICS]).with_columns(
        crps13_points=pl.col("crps13") * POINTS,
        nmae_percent=pl.col("abs_err") * POINTS,
        mae_mw=pl.col("abs_err") * cap,
        mean_error_mw=pl.col("err") * cap,
    )
    return means.sort("arm", "time_series_id", "seed").to_dicts()


def seed_spread(*, table: pl.DataFrame, seeds: list[int]) -> dict[str, Any]:
    """Return arm P's spread of mean CRPS (points) over seeds, per series and pooled."""
    out: dict[str, Any] = {}
    for series in (*k.SITE_OF_SERIES, None):
        totals, n = month_totals(
            table=table,
            arm="P",
            seeds=seeds,
            series=series,
            months=sorted(table["month"].unique().drop_nulls().to_list()),
        )
        means = totals.sum(axis=1) / n.sum()
        pairs = [
            abs(means[i] - means[j]) for i in range(len(means)) for j in range(i + 1, len(means))
        ]
        out[str(series or "pooled")] = {
            "per_seed": means.tolist(),
            "standard_deviation": float(np.std(means, ddof=1)) if len(means) > 1 else None,
            "mean_absolute_pair_gap": float(np.mean(pairs)) if pairs else None,
        }
    return out


def fit_checks(*, months: list[str]) -> dict[str, Any]:
    """Compare the arms' fit checks: the same training rows and standardiser per fold."""
    found: dict[str, dict[str, Any]] = {}
    for arm in k.ARMS:
        for path in sorted((k.arm_root(arm=arm) / "checks").glob("fit_*.json")):
            found.setdefault(arm, {}).update(json.loads(path.read_text()).get("months", {}))
    result: dict[str, Any] = {}
    for month in months:
        a, p = found.get("A", {}).get(month), found.get("P", {}).get(month)
        if not a or not p or "train_rows" not in a or "train_rows" not in p:
            result[month] = "missing"
            continue
        result[month] = {
            "train_rows_equal": a["train_rows"] == p["train_rows"],
            "standardiser_identical": a["standardiser_sha256"] == p["standardiser_sha256"],
            "b1_scales_identical": a.get("b1_mean") == p.get("b1_mean"),
            "unusable_targets": [a.get("unusable_targets"), p.get("unusable_targets")],
        }
    return result


def run(*, args: argparse.Namespace) -> None:
    """Score every fold, then write the contrasts and the verdict."""
    out = k.experiment_root() / "scores" / args.rows
    truth = c748.load_truth()
    tables, checks = [], {}
    for month in args.months:
        table, month_checks = score_month(month=month, args=args, truth=truth)
        tables.append(table)
        checks[month] = month_checks
        print(f"{month}: scored", flush=True)
    table = pl.concat(tables, how="diagonal_relaxed")
    out.mkdir(parents=True, exist_ok=True)
    table.write_parquet(out / "month_sums.parquet")
    months, seeds = args.months, args.seeds
    level = 95.0
    c0 = contrast(
        table=table,
        treatment="A",
        reference="P",
        seeds=seeds,
        series=None,
        months=months,
        level=level,
    )
    c1 = contrast(
        table=table,
        treatment="A",
        reference="P",
        seeds=seeds,
        series=k.SERIES_28,
        months=months,
        level=FAMILY_LEVEL,
    )
    c2 = contrast(
        table=table,
        treatment="A",
        reference="P",
        seeds=seeds,
        series=k.SERIES_27,
        months=months,
        level=FAMILY_LEVEL,
    )
    wins = sum(v < 0 for v in c0["per_seed"].values())
    result: dict[str, Any] = {
        "rows": args.rows,
        "months": months,
        "seeds": seeds,
        "smoke": args.smoke,
        "C0": c0,
        "C1": c1,
        "C2": c2,
        "seed_rule": {"wins": wins, "needed": SEED_RULE, "holds": wins >= SEED_RULE},
    }
    result["verdict"] = verdict(c0=c0, c1=c1, c2=c2, seed_rule=wins >= SEED_RULE)
    midday = pl.col("midday")
    result["midday"] = {
        str(s): contrast(
            table=table,
            treatment="A",
            reference="P",
            seeds=seeds,
            series=s,
            months=months,
            level=level,
            where=midday,
        )
        for s in (k.SERIES_28, k.SERIES_27, None)
    }
    result["lead_day"] = {
        str(d): contrast(
            table=table,
            treatment="A",
            reference="P",
            seeds=seeds,
            series=None,
            months=months,
            level=level,
            where=pl.col("lead_day") == d,
        )
        for d in range(14)
    }
    result["winter_nights"] = (
        {
            str(s): contrast(
                table=table,
                treatment="A",
                reference="P",
                seeds=seeds,
                series=s,
                months=months,
                level=level,
                where=pl.col("winter_night"),
            )
            for s in (k.SERIES_28, k.SERIES_27)
        }
        if table.filter(pl.col("winter_night")).height
        else {}
    )
    result["summary_all"] = arm_summary(table=table)
    result["summary_midday"] = arm_summary(table=table, where=midday)
    result["summary_winter_nights"] = arm_summary(table=table, where=pl.col("winter_night"))
    result["arm_P_seed_spread"] = seed_spread(table=table, seeds=seeds)
    if (table["arm"] == "R").any():
        ref = list(REFERENCE_SEEDS)
        placebo = contrast(
            table=table,
            treatment="P",
            reference="R",
            seeds=ref,
            series=None,
            months=months,
            level=level,
        )
        half = (placebo["upper"] - placebo["lower"]) / 2
        placebo["half_width"] = half
        placebo["passed"] = abs(placebo["difference"]) <= half
        placebo["audit_trigger_5"] = not placebo["passed"]
        result["placebo_P_minus_R"] = placebo
        refs = table.filter(pl.col("arm").is_in(["climatology", "manual_heuristic"]))
        result["references_crps_points"] = (
            refs.group_by("arm", "time_series_id")
            .agg(
                (pl.col("crps13").sum() / pl.col("n").sum() * POINTS).alias("crps13_points"),
                pl.col("n").sum(),
            )
            .sort("arm", "time_series_id")
            .to_dicts()
        )
    if args.smoke or args.rows == "validation":
        result["note"] = "smoke or validation rows: every interval and verdict is informational"
    result["row_checks"] = checks
    result["fit_checks"] = fit_checks(months=months)
    result["peak_rss_mb"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    (out / "contrasts.json").write_text(json.dumps(result, indent=1, default=str))
    print(
        json.dumps(
            {a: result[a] for a in ("C0", "C1", "C2", "seed_rule", "verdict")},
            indent=1,
            default=str,
        )
    )


def main() -> None:
    """Parse the arguments, apply the review gate, and run under the failure guard."""
    args = parse_args()
    import e00740_common as k740  # ty: ignore[unresolved-import]

    k740.experiment_root = k.experiment_root
    k740.GateError = k.GateError

    def work() -> None:
        k.require_marker(marker="code_review" if args.smoke else "smoke_review")
        run(args=args)

    sys.exit(k740.run_guarded(phase=f"score {args.rows}", arm="-", main=work))


if __name__ == "__main__":
    main()
