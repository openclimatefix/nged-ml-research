"""Experiment 740: per-row losses, the reproduction gate, and the planned contrasts (CPU).

`losses --arm X` installs one arm, reads the arm's own forecasts (`arm_X/work/gsp/seed_preds*`,
never experiment 669's `SHARED` folder), and streams one fold and one seed at a time. Every
forecast is cut to the scored window (the 672 half-hours from 12:00 UTC on the origin day, 3
hours after the native 09:00 origin, for 14 days) and relabelled to the 12:00 origin. Arm W's
series 28 (site D1) is then put in arm R's sign convention: observed power negated, and quantiles
negated with the levels reversed (q01 swaps with q99), so that the mean error and the one-sided
tails compare like with like. The CRPS is unchanged by the swap, which the scorer asserts. Losses
are shares of effective capacity, written per fold under `arm_X/scores/{rows}/losses/`.

- **CRPS.** Twice the mean pinball loss over the 13 delivery levels (`crps13`, the verdict
  metric), and over experiment 669's 11 research levels (`crps11`).
- **Median.** Absolute error and error (forecast minus observed) of q50.
- **Coverage and tails.** q05 to q95 coverage, the share below q01 and q05 and above q95 and q99,
  and the pinball loss at q01, q05, q95, and q99.
- **Seeds.** Seed 0, seed 1, and seed -1 (the quantile average of the two seeds).

For arm W on the test rows, `losses` also runs the reproduction gate: every seed of every fold must
match experiment 669's stored forecast to at most 1e-3 of capacity on the 11 levels.

`contrasts` reads both arms' losses and writes `scores/{rows}/contrasts.json`: C1 and C2 (R minus
W, 13-level CRPS, series 28 and series 27) at 97.5% (Bonferroni over 2) with the per-seed
directions and the MAE versions, the seed-noise margin and reference, the verdict map, arm R against
both baselines, the CAMS-zero check, the cross-arm checks of the fit, and summary tables by lead
band, month, and cold winter nights. The CAMS-zero check passes when the upper bound of the paired
interval of CAMS-zero minus real-CAMS CRPS is at most `--cams-margin` times arm R's mean CRPS.

Usage:
    python e00740_score.py losses --arm {R|W} [--rows {test|validation}] [--months ...] [--smoke]
    python e00740_score.py contrasts --cams-margin M [--rows ...] [--months ...] [--smoke]
"""

import argparse
import json
import os
from datetime import timedelta
from pathlib import Path
from typing import Any, Final

import e00740_common as mine
import numpy as np
import polars as pl

KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]
WINDOW_START: Final[timedelta] = timedelta(hours=3)
WINDOW_LENGTH: Final[timedelta] = timedelta(days=14)
ROWS_PER_ORIGIN: Final[int] = 672
LEAD_BANDS_DAYS: Final[tuple[tuple[int, int], ...]] = ((0, 1), (1, 3), (3, 7), (7, 10), (10, 14))
WINTER_MONTHS: Final[tuple[int, ...]] = (12, 1, 2)
NIGHT_HOURS: Final[tuple[int, int]] = (18, 6)
"""Cold winter nights: December to February, 18:00 to 06:00 Europe/London (a judgement call)."""
FAMILY_LEVEL: Final[float] = 100 * (1 - 0.05 / 2)
N_RESAMPLES: Final[int] = 10_000
SHARED_LEVEL_MATCH: Final[float] = 1e-5
"""The largest allowed gap between the 13-level and 11-level files at the 7 levels they share."""
TAIL_LEVELS: Final[tuple[str, ...]] = ("q01", "q05", "q95", "q99")
METRICS: Final[tuple[str, ...]] = (
    "crps13", "crps11", "abs_err", "err", "in90", "below_q01", "below_q05", "above_q95",
    "above_q99", "pinball_q01", "pinball_q05", "pinball_q95", "pinball_q99",
)  # fmt: skip


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("losses", "contrasts"))
    parser.add_argument("--arm", choices=mine.ARMS)
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--cams-margin", type=float, default=None)
    args = parser.parse_args()
    if args.months is None:
        args.months = [mine.SMOKE_MONTH] if args.smoke else list(mine.MONTHS)
    if args.command == "losses" and args.arm is None:
        parser.error("losses needs --arm")
    if args.command == "contrasts" and args.cams_margin is None:
        parser.error("pass --cams-margin (0.01 is 1% of arm R's mean 13-level CRPS)")
    return args


def delivery_levels() -> tuple[float, ...]:
    """Return NGED's 13 delivery levels from the production contract, checked against `mine`."""
    from contracts.common import DELIVERY_QUANTILES  # ty: ignore[unresolved-import]

    levels = tuple(float(q) for q in DELIVERY_QUANTILES)
    if [f"q{round(q * 100):02d}" for q in levels] != list(mine.DELIVERY_COLUMNS):
        msg = f"the delivery levels are {levels}"
        raise mine.IsolationError(msg)
    return levels


def scored_window(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Keep the 672 scored half-hours of each native origin and relabel the origin to 12:00 UTC."""
    start = pl.col("power_fcst_init_time") + WINDOW_START
    return (
        frame.with_columns(pl.col("time_series_id").cast(pl.Int32))
        .filter(pl.col("valid_time") >= start, pl.col("valid_time") < start + WINDOW_LENGTH)
        .with_columns(power_fcst_init_time=start)
    )


def with_truth(*, frame: pl.DataFrame, truth: pl.DataFrame) -> pl.DataFrame:
    """Join the observed share of capacity, dropping rows with no cleaned reading."""
    return frame.join(truth, on=["time_series_id", "valid_time"], how="inner", validate="m:1")


def truth_frame() -> pl.DataFrame:
    """Return the installed arm's cleaned observed power (share of capacity), NaN dropped."""
    import e00422_prep as prep422  # ty: ignore[unresolved-import]

    clean, _, sites = mine.cleaned_truth()
    parts = []
    for series, site in sites.items():
        values = clean[site]
        times = prep422.GRID_START_US + np.arange(len(values), dtype=np.int64) * prep422.STEP_US
        keep = np.isfinite(values)
        parts.append(
            pl.DataFrame(
                {
                    "time_series_id": pl.Series([series] * int(keep.sum()), dtype=pl.Int32),
                    "valid_time": pl.Series(times[keep]).cast(pl.Datetime("us", "UTC")),
                    "observed": pl.Series(values[keep], dtype=pl.Float64),
                }
            )
        )
    return pl.concat(parts)


def to_r_convention(*, frame: pl.DataFrame) -> pl.DataFrame:
    """Negate series 28's observed power, mean, and quantiles, reversing the levels (arm W only)."""
    d1 = pl.col("time_series_id") == mine.SERIES_28
    changed: dict[str, pl.Expr] = {}
    for columns in (mine.DELIVERY_COLUMNS, mine.RESEARCH_COLUMNS):
        for name, mirror in zip(columns, reversed(columns), strict=True):
            changed[name] = pl.when(d1).then(-pl.col(mirror)).otherwise(pl.col(name))
    for name in ("observed", "mean"):
        if name in frame.columns:
            changed[name] = pl.when(d1).then(-pl.col(name)).otherwise(pl.col(name))
    return frame.with_columns(**changed)


def pinball(*, q: np.ndarray, y: np.ndarray, level: float) -> np.ndarray:
    """Return the pinball loss of quantile `q` at `level` for observations `y`."""
    diff = y - q
    return np.maximum(level * diff, (level - 1) * diff)


def crps_of(
    *, frame: pl.DataFrame, columns: tuple[str, ...], levels: tuple[float, ...]
) -> np.ndarray:
    """Return twice the mean pinball loss over the levels, per row."""
    y = frame["observed"].to_numpy()
    losses = [
        pinball(q=frame[c].to_numpy(), y=y, level=lv) for c, lv in zip(columns, levels, strict=True)
    ]
    return 2 * np.mean(losses, axis=0)


def row_losses(*, frame: pl.DataFrame, levels13: tuple[float, ...]) -> pl.DataFrame:
    """Return the per-row losses of a 13-level frame (and its 11 levels when present)."""
    y = frame["observed"].to_numpy()
    tails = {c: frame[c].to_numpy() for c in TAIL_LEVELS}
    levels = dict(zip(mine.DELIVERY_COLUMNS, levels13, strict=True))
    median = frame["q50"].to_numpy()
    out = frame.select(*KEYS, "seed", "observed").with_columns(
        crps13=pl.Series(crps_of(frame=frame, columns=mine.DELIVERY_COLUMNS, levels=levels13)),
        crps11=pl.Series(
            crps_of(frame=frame, columns=mine.RESEARCH_COLUMNS, levels=mine.RESEARCH_LEVELS)
        ),
        abs_err=pl.Series(np.abs(median - y)),
        err=pl.Series(median - y),
        in90=pl.Series(((y >= tails["q05"]) & (y <= tails["q95"])).astype(np.float64)),
        below_q01=pl.Series((y < tails["q01"]).astype(np.float64)),
        below_q05=pl.Series((y < tails["q05"]).astype(np.float64)),
        above_q95=pl.Series((y > tails["q95"]).astype(np.float64)),
        above_q99=pl.Series((y > tails["q99"]).astype(np.float64)),
        **{
            f"pinball_{c}": pl.Series(pinball(q=tails[c], y=y, level=levels[c]))
            for c in TAIL_LEVELS
        },
        median_minus_mean=pl.Series(
            median - frame["mean"].to_numpy()
            if "mean" in frame.columns
            else np.full(len(y), np.nan),
            dtype=pl.Float64,
        ),
    )
    return out.with_columns(
        lead_days=(pl.col("valid_time") - pl.col("power_fcst_init_time")).dt.total_minutes() / 1440
    )


def network_frame(*, work: Path, kind: str, month: str, seed: int) -> pl.DataFrame:
    """Return one seed's network forecast: 13 levels and mean joined to the 11 levels."""
    q13 = pl.read_parquet(work / f"seed_preds13{kind}" / mine.TAG / f"{month}_s{seed}.parquet")
    q11 = pl.read_parquet(work / f"seed_preds{kind}" / mine.TAG / f"{month}_s{seed}.parquet")
    q11 = q11.select(*KEYS, *mine.RESEARCH_COLUMNS).with_columns(
        pl.col("time_series_id").cast(pl.Int32)
    )
    q13 = q13.with_columns(pl.col("time_series_id").cast(pl.Int32))
    both = q13.join(q11, on=KEYS, how="inner", suffix="_11", validate="1:1")
    if both.height != q13.height or both.height != q11.height:
        msg = f"{kind} {month} s{seed}: the 13-level and 11-level files hold different rows"
        raise mine.IsolationError(msg)
    shared = [c for c in mine.RESEARCH_COLUMNS if c in mine.DELIVERY_COLUMNS]
    gap = both.select(*[(pl.col(c) - pl.col(f"{c}_11")).abs().max() for c in shared]).to_numpy()
    if float(np.max(gap)) > SHARED_LEVEL_MATCH:
        msg = f"{kind} {month} s{seed}: the files' shared levels differ by {float(np.max(gap))}"
        raise mine.IsolationError(msg)
    both = both.drop([f"{c}_11" for c in shared])
    return both.with_columns(seed=pl.lit(seed, dtype=pl.Int64))


def seed_mean(*, frames: list[pl.DataFrame]) -> pl.DataFrame:
    """Return the quantile average of the seeds' forecasts, labelled seed -1."""
    value_columns = [c for c in frames[0].columns if c not in {*KEYS, "seed"}]
    stacked = pl.concat([f.sort(KEYS) for f in frames], how="vertical")
    mean = stacked.group_by(KEYS, maintain_order=True).agg(pl.col(value_columns).mean())
    return mean.with_columns(seed=pl.lit(-1, dtype=pl.Int64))


def reproduction_gap(*, work: Path, month: str, seed: int) -> dict[str, Any]:
    """Return the largest 11-level gap of arm W's stored forecast from experiment 669's."""
    file = f"{month}_s{seed}.parquet"
    ours = pl.read_parquet(work / "seed_preds" / mine.TAG / file)
    theirs = pl.read_parquet(mine.E669_SEED_PREDS / file)
    cast = pl.col("time_series_id").cast(pl.Int32)
    joined = ours.with_columns(cast).join(
        theirs.with_columns(cast), on=KEYS, how="full", suffix="_669", validate="1:1"
    )
    unmatched = joined.filter(pl.col("q50").is_null() | pl.col("q50_669").is_null()).height
    gap = joined.select(
        *[(pl.col(q) - pl.col(f"{q}_669")).abs().max() for q in mine.RESEARCH_COLUMNS]
    ).to_numpy()
    return {"rows": ours.height, "rows_669": theirs.height, "unmatched": unmatched,
            "largest_gap": float(np.nanmax(gap))}  # fmt: skip


def losses(*, args: argparse.Namespace) -> None:
    """Write the arm's per-row losses per fold, the counts, and (arm W) the reproduction gate."""
    arm: mine.ArmType = args.arm
    out = mine.arm_root(arm=arm) / "scores" / args.rows
    mine.gate_phase(marker="smoke_review", smoke=args.smoke, writes=out)
    os.environ["E00669_HIDE"] = "0"
    mine.install_arm(arm=arm)
    before = mine.shared_listing()
    levels13 = delivery_levels()
    truth = truth_frame()
    work = mine.arm_root(arm=arm) / "work" / mine.GROUP
    val = "_val" if args.rows == "validation" else ""
    kinds = {"network": val}
    if arm == "R" and (work / f"seed_preds13_camszero{val}").exists():
        kinds["network_camszero"] = f"_camszero{val}"
    gate: dict[str, Any] = {}
    counts: dict[str, Any] = {}
    for month in args.months:
        pieces: list[pl.DataFrame] = []
        for model, kind in kinds.items():
            frames = []
            for seed in mine.SEEDS:
                if arm == "W" and args.rows == "test" and model == "network":
                    gate[f"{month}_s{seed}"] = reproduction_gap(work=work, month=month, seed=seed)
                frames.append(network_frame(work=work, kind=kind, month=month, seed=seed))
            pieces.extend(
                score_frame(frame=frame, truth=truth, arm=arm, model=model, levels13=levels13)
                for frame in (*frames, seed_mean(frames=frames))
            )
            del frames
        for name in ("climatology", "manual_heuristic"):
            base = pl.read_parquet(
                mine.arm_root(arm=arm) / "baselines" / args.rows / name / f"{month}.parquet"
            ).drop("members")
            for seed in (*mine.SEEDS, -1):
                frame = base.with_columns(seed=pl.lit(seed, dtype=pl.Int64))
                pieces.append(
                    score_frame(frame=frame, truth=truth, arm=arm, model=name, levels13=levels13)
                )
        table = pl.concat(pieces)
        target = out / "losses" / f"{month}.parquet"
        target.parent.mkdir(parents=True, exist_ok=True)
        table.write_parquet(target.with_suffix(".tmp"))
        target.with_suffix(".tmp").replace(target)
        counts[month] = count_rows(table=table.filter(pl.col("seed") == 0))
        print(f"arm {arm} {month}: {table.height:,} loss rows", flush=True)
    if gate:
        largest = max(g["largest_gap"] for g in gate.values())
        unmatched = sum(g["unmatched"] for g in gate.values())
        gate_body = {"per_fold_seed": gate, "largest_gap": largest, "unmatched_rows": unmatched,
                     "tolerance": mine.GATE_TOLERANCE,
                     "passed": largest <= mine.GATE_TOLERANCE and unmatched == 0}  # fmt: skip
        (out / "reproduction_gate.json").write_text(json.dumps(gate_body, indent=1))
        print("reproduction gate:", {a: v for a, v in gate_body.items() if a != "per_fold_seed"})
    (out / "counts.json").write_text(json.dumps(counts, indent=1))
    mine.assert_shared_unchanged(before=before)


def score_frame(
    *, frame: pl.DataFrame, truth: pl.DataFrame, arm: str, model: str, levels13: tuple[float, ...]
) -> pl.DataFrame:
    """Window, join the truth, convert arm W to R's convention, and return the per-row losses."""
    scored = with_truth(frame=scored_window(frame=frame), truth=truth)
    if arm == "W":
        before = crps_of(frame=scored, columns=mine.DELIVERY_COLUMNS, levels=levels13)
        scored = to_r_convention(frame=scored)
        after = crps_of(frame=scored, columns=mine.DELIVERY_COLUMNS, levels=levels13)
        if not np.allclose(before, after, rtol=0, atol=1e-9):
            msg = "the sign conversion changed a 13-level CRPS; the levels are not symmetric"
            raise mine.IsolationError(msg)
    return row_losses(frame=scored, levels13=levels13).with_columns(model=pl.lit(model))


def count_rows(*, table: pl.DataFrame) -> dict[str, Any]:
    """Return the scored rows, distinct held-out readings, and origin days per model and series."""
    grouped = table.group_by("model", "time_series_id").agg(
        rows=pl.len(),
        readings=pl.col("valid_time").n_unique(),
        origin_days=pl.col("power_fcst_init_time").n_unique(),
    )
    return {f"{r['model']}_{r['time_series_id']}": r for r in grouped.to_dicts()}


def read_losses(*, arm: mine.ArmType, rows: str, months: list[str]) -> pl.DataFrame:
    """Return the arm's per-row losses of the months."""
    folder = mine.arm_root(arm=arm) / "scores" / rows / "losses"
    return pl.concat([pl.read_parquet(folder / f"{m}.parquet") for m in months])


def interval(
    *, frames: dict[str, pl.DataFrame], series: int, metric: str, level: float
) -> dict[str, Any]:
    """Return the paired month-block bootstrap of the first arm minus the second on one series."""
    from studies.bootstrap import bootstrap_difference_at_level
    from studies.experiment_store import losses_for_bootstrap

    keep = [*KEYS, "seed", metric]
    arm_losses = {
        name: f.filter(pl.col("time_series_id") == series, pl.col("seed") >= 0).select(keep)
        for name, f in frames.items()
    }
    for name, frame in arm_losses.items():
        bad = int(frame[metric].is_null().sum()) + int(frame[metric].is_nan().sum())
        if bad:
            msg = f"{name}: {bad} rows of series {series} have no {metric}"
            raise mine.IsolationError(msg)
    treatment, reference = list(arm_losses)
    table = losses_for_bootstrap(arm_losses=arm_losses)
    lower, upper = bootstrap_difference_at_level(
        losses=table, treatment=treatment, reference=reference, metric=metric, level=level,
        n_resamples=N_RESAMPLES,
    )  # fmt: skip
    per_seed = {}
    for seed in sorted(arm_losses[treatment]["seed"].unique().to_list()):
        means = [f.filter(pl.col("seed") == seed)[metric].mean() for f in arm_losses.values()]
        per_seed[seed] = float(means[0]) - float(means[1])  # ty: ignore[invalid-argument-type]
    point = float(np.mean(list(per_seed.values())))
    return {"difference": point, "lower": lower, "upper": upper, "level": level,
            "per_seed": per_seed, "months": table["month"].n_unique()}  # fmt: skip


def verdict(*, contrast: dict[str, Any], margin: float) -> str:
    """Apply the pre-registered verdict map to a contrast of R minus W."""
    seeds_agree = all(v < 0 for v in contrast["per_seed"].values())
    if contrast["upper"] < 0 and seeds_agree:
        return "supported"
    if contrast["lower"] > 0:
        return "refuted"
    if (
        contrast["lower"] <= 0 <= contrast["upper"]
        and -margin <= contrast["lower"]
        and (contrast["upper"] <= margin)
    ):
        return "equivalent"
    return "inconclusive"


def network(*, table: pl.DataFrame, model: str = "network") -> pl.DataFrame:
    """Return one model's rows."""
    return table.filter(pl.col("model") == model)


def as_seed(*, frame: pl.DataFrame, seed: int) -> pl.DataFrame:
    """Return one seed's rows relabelled seed 0, for a seed-against-seed pairing."""
    return frame.filter(pl.col("seed") == seed).with_columns(seed=pl.lit(0, dtype=pl.Int64))


def summary_tables(
    *, tables: dict[mine.ArmType, pl.DataFrame], capacity: dict[int, float]
) -> list[dict]:
    """Return metric means by arm, model, series, seed, and slice (lead band, month, winter)."""
    cap = pl.col("time_series_id").replace_strict(capacity, return_dtype=pl.Float64)
    local = pl.col("valid_time").dt.convert_time_zone("Europe/London")
    band = pl.lit(None, dtype=pl.String)
    for lo, hi in LEAD_BANDS_DAYS:
        band = (
            pl.when((pl.col("lead_days") >= lo) & (pl.col("lead_days") < hi))
            .then(pl.lit(f"days {lo} to {hi}"))
            .otherwise(band)
        )
    night = local.dt.month().is_in(WINTER_MONTHS) & (
        (local.dt.hour() >= NIGHT_HOURS[0]) | (local.dt.hour() < NIGHT_HOURS[1])
    )
    out = []
    for arm, table in tables.items():
        frame = table.with_columns(
            arm=pl.lit(arm), lead_band=band, winter_night=night,
            month=pl.col("power_fcst_init_time").dt.strftime("%Y-%m"),
            abs_err_mw=pl.col("abs_err") * cap, err_mw=pl.col("err") * cap,
        )  # fmt: skip
        aggs = [
            *[pl.col(m).mean() for m in METRICS],
            pl.col("abs_err_mw").mean(), pl.col("err_mw").mean(),
            (pl.col("abs_err").mean() * 100).alias("nmae_points"),
            pl.col("median_minus_mean").mean(),
            pl.len().alias("rows"), pl.col("valid_time").n_unique().alias("readings"),
            pl.col("power_fcst_init_time").n_unique().alias("origin_days"),
        ]  # fmt: skip
        for slice_ in ("all", "lead_band", "month", "winter_night"):
            keys = ["arm", "model", "time_series_id", "seed"]
            source = frame.filter(pl.col("winter_night")) if slice_ == "winter_night" else frame
            if slice_ in {"lead_band", "month"}:
                keys.append(slice_)
            grouped = source.group_by(keys).agg(*aggs).with_columns(slice=pl.lit(slice_))
            out.extend(grouped.to_dicts())
    return out


def fit_checks(*, months: list[str]) -> dict[str, Any]:
    """Compare the arms' fit checks: D1's target mean must flip sign, D6's must not change."""
    result: dict[str, Any] = {}
    found: dict[str, dict[str, Any]] = {}
    for arm in mine.ARMS:
        for path in sorted((mine.arm_root(arm=arm) / "checks").glob("fit_*.json")):
            found.setdefault(arm, {}).update(json.loads(path.read_text()).get("months", {}))
    for month in months:
        r, w = found.get("R", {}).get(month), found.get("W", {}).get(month)
        if not r or not w or "target_mean" not in r or "target_mean" not in w:
            result[month] = "missing"
            continue
        result[month] = {
            "d1_target_mean_R_W": [r["target_mean"][0], w["target_mean"][0]],
            "d1_signs_opposite": r["target_mean"][0] > 0 > w["target_mean"][0],
            "d6_target_mean_equal": abs(r["target_mean"][1] - w["target_mean"][1]) < 1e-9,
            "standardiser_identical": r["standardiser_sha256"] == w["standardiser_sha256"],
            "share_d1_lags_clipped_R_W": [r["share_d1_lags_clipped"], w["share_d1_lags_clipped"]],
            "b1_scales_identical": r.get("b1_mean") == w.get("b1_mean")
            and r.get("b1_std") == w.get("b1_std"),
        }
    return result


def contrasts(*, args: argparse.Namespace) -> None:
    """Run C1, C2, the seed-noise reference, the baselines, the CAMS-zero check, and summaries."""
    out = mine.experiment_root() / "scores" / args.rows
    mine.gate_phase(marker="smoke_review", smoke=args.smoke, writes=out)
    tables = {arm: read_losses(arm=arm, rows=args.rows, months=args.months) for arm in mine.ARMS}
    gate_path = mine.arm_root(arm="W") / "scores" / args.rows / "reproduction_gate.json"
    gate = json.loads(gate_path.read_text()) if gate_path.exists() else {"passed": None}
    result: dict[str, Any] = {"rows": args.rows, "months": args.months, "smoke": args.smoke,
                              "reproduction_gate_passed": gate["passed"]}  # fmt: skip
    r_net, w_net = network(table=tables["R"]), network(table=tables["W"])
    for label, series in (("C1", mine.SERIES_28), ("C2", mine.SERIES_27)):
        noise = interval(frames={"R_s0": as_seed(frame=r_net, seed=0),
                                 "R_s1": as_seed(frame=r_net, seed=1)},
                         series=series, metric="crps13", level=95.0)  # fmt: skip
        margin = abs(noise["difference"])
        crps = interval(frames={"R": r_net, "W": w_net}, series=series, metric="crps13",
                        level=FAMILY_LEVEL)  # fmt: skip
        mae = interval(frames={"R": r_net, "W": w_net}, series=series, metric="abs_err",
                       level=FAMILY_LEVEL)  # fmt: skip
        result[label] = {"series": series, "crps13": crps, "mae_of_median": mae,
                         "seed_noise_reference": noise, "margin": margin,
                         "verdict": verdict(contrast=crps, margin=margin)}  # fmt: skip
        for name in ("climatology", "manual_heuristic"):
            result[label][f"R_minus_{name}"] = interval(
                frames={"R": r_net, name: network(table=tables["R"], model=name)},
                series=series, metric="crps13", level=95.0,
            )  # fmt: skip
        if (tables["R"]["model"] == "network_camszero").any():
            cams = interval(
                frames={"zero": network(table=tables["R"], model="network_camszero"), "R": r_net},
                series=series, metric="crps13", level=95.0,
            )  # fmt: skip
            r_rows = r_net.filter(pl.col("time_series_id") == series, pl.col("seed") >= 0)
            r_mean = float(np.mean(r_rows["crps13"].to_numpy()))
            cams["arm_R_mean_crps13"] = r_mean
            cams["allowed_upper"] = args.cams_margin * r_mean
            cams["passed"] = bool(cams["upper"] <= cams["allowed_upper"])
            result[label]["cams_zero_minus_R"] = cams
    if not (args.rows == "test" and gate["passed"] is True):
        for label in ("C1", "C2"):
            result[label]["verdict"] = "withheld"
        result["withheld_because"] = "the reproduction gate has not passed on the test rows"
    verdicts = [result["C1"]["verdict"], result["C2"]["verdict"]]
    result["hypothesis"] = (
        "withheld" if "withheld" in verdicts
        else "supported" if verdicts == ["supported", "supported"]
        else "partly supported" if "supported" in verdicts else "not supported"
    )  # fmt: skip
    if args.smoke or args.rows == "validation":
        result["note"] = "smoke or validation rows: every interval and verdict is informational"
    _, capacity, _ = _capacity()
    result["summary"] = summary_tables(tables=tables, capacity=capacity)
    result["fit_checks"] = fit_checks(months=args.months)
    out.mkdir(parents=True, exist_ok=True)
    (out / "contrasts.json").write_text(json.dumps(result, indent=1, default=str))
    print(json.dumps({a: result[a] for a in ("C1", "C2", "hypothesis")}, indent=1, default=str))


def _capacity() -> tuple[dict, dict[int, float], dict]:
    """Return arm R's truth tuple (for the capacities, which both arms share)."""
    os.environ["E00669_HIDE"] = "0"
    mine.install_arm(arm="R")
    return mine.cleaned_truth()


def main() -> None:
    """Parse the arguments and run the command under the failure guard."""
    args = parse_args()
    work = (
        (lambda: losses(args=args)) if args.command == "losses" else (lambda: contrasts(args=args))
    )
    raise SystemExit(
        mine.run_guarded(phase=f"score {args.command} {args.rows}", arm=args.arm or "-", main=work)
    )


if __name__ == "__main__":
    main()
