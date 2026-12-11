# ruff: noqa: E402
"""Score experiment 784's wind arms on the row sets and contrasts that the plan fixes.

Each seed's fit is scored on its own, and each row's loss is averaged over the arm's seeds, so the
contrasts estimate the mean score of one fit and not the score of the served 20-seed average. The
script streams one seed at a time. The score is the mean pinball loss over the 11 quantile levels,
in points of capacity (100 x loss / the farm's capacity at the refit), on the half-hours from
`--block dev` (refits 2025-11-01 to 2026-06-01, valid times before 2026-07-01) or `--block sealed`
(refits 2026-07-01 to 2026-10-01, valid times from 2026-07-01 to before 2026-11-15), and only on
true days 1 to 10: valid times 24 to 240 hours after the weather run's own 00 UTC start (the run
stamp is 09:00 UTC, 9 hours after the start), as the wind evaluation protocol defines them.

**Row sets.** M_final is rule R0 fitted on every half-hour that ERA5 covers
(`e00784_masks.build_mask(as_of=None)`). *Raw* rows score against the reading. *Flagged* and
*unflagged* rows are M_final's flagged half-hours and all others, scored against the reading.
*Cleaned-zero* rows score against the cleaned reading as experiment 432 defines it: a flagged
half-hour whose reading is at or below the farm's idle-band 95% value scores against 0, a flagged
`outage_suspected` half-hour is dropped, and every other half-hour keeps its reading.

**Intervals.** Blocks are weeks of valid time (Monday to Sunday, UTC). The resamples draw blocks
with replacement and keep the same blocks for every arm, so the contrasts are paired. Each of the
six decision contrasts reads at two-sided 99.17% (a Bonferroni level across six). The harm guard
reads one-sided 95%.

    PYTHONPATH=ml-experiments/00210-<slug>:ml-experiments/00666-<slug> OMP_NUM_THREADS=1 \
        systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 taskset -c 16-23 \
        uv run --no-sync python ml-experiments/00784-*/e00784_score.py --block dev --arms R Z D
"""

import argparse
import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00784_masks as masks
import numpy as np
import polars as pl
from studies.power import scan_power
from studies.pv_dataset import wind_sites

EXPERIMENT_DIR: Final[Path] = masks.EXPERIMENT_DIR
DEV_REFITS: Final[tuple[str, ...]] = tuple(
    f"{y}-{m:02d}-01" for y, m in [(2025, 11), (2025, 12), *[(2026, k) for k in range(1, 7)]]
)
SEALED_REFITS: Final[tuple[str, ...]] = ("2026-07-01", "2026-08-01", "2026-09-01", "2026-10-01")
DEV_END: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
SEALED_END: Final[datetime] = datetime(2026, 11, 15, tzinfo=UTC)
RUN_START_BEFORE_STAMP: Final[timedelta] = timedelta(hours=9)
"""A run's stamp is 09:00 UTC, 9 hours after the weather run's own 00 UTC start."""
LEAD_FROM: Final[timedelta] = timedelta(hours=24)
LEAD_TO: Final[timedelta] = timedelta(hours=240)
SEEDS_DEV: Final[tuple[int, ...]] = (100, 101, 102, 103, 104)
SEEDS_SEALED: Final[tuple[int, ...]] = tuple(range(100, 120))
REFERENCE_745: Final[str] = "WS20_745"
"""The arm name of experiment 745's stored WS20 fits (experiment 210's mask, read only)."""
RESAMPLES: Final[int] = 20_000
RANDOM_SEED: Final[int] = 784
CONTRAST_LEVEL: Final[float] = 0.9917
GUARD_LEVEL: Final[float] = 0.95
ROW_SETS: Final[tuple[str, ...]] = ("raw", "cleaned_zero", "flagged", "unflagged", "cz_flagged")
"""`cz_flagged` is the flagged, not-dropped half-hours scored against the cleaned reading: the
flagged part of the cleaned-zero gain, whose unflagged part is the `unflagged` row set."""
METRICS: Final[tuple[str, ...]] = (
    "score",
    "mae",
    "q01",
    "q05",
    "q95",
    "q99",
    "above_q99",
    "inside_q05_q95",
    "q05_near_zero",
)
CLEANED_SETS: Final[tuple[str, ...]] = ("cleaned_zero", "cz_flagged")
LEVELS: Final[np.ndarray] = np.asarray(common.LEVELS, dtype=np.float64)
NEAR_ZERO: Final[float] = 0.01
"""A forecast quantile at or below 1% of capacity counts as near zero."""
M_FINAL_DIR: Final[Path] = EXPERIMENT_DIR / "masks" / "m_final"


def m_final() -> tuple[pl.DataFrame, dict[int, float]]:
    """Return M_final and each farm's idle-band 95% value in MW, building and storing them once."""
    path, fit_path = M_FINAL_DIR / "mask.parquet", M_FINAL_DIR / "fit.json"
    if not path.exists():
        joined = masks.joined_power_and_wind(handover_path=masks.EXTENDED_HANDOVER, end=None)
        mask, fits = masks.build_mask(joined=joined, as_of=None)
        M_FINAL_DIR.mkdir(parents=True, exist_ok=True)
        mask.write_parquet(path)
        fit_path.write_text(json.dumps(fits, indent=2, default=str))
    sites = wind_sites()
    site_of = dict(zip(sites["site"].to_list(), sites["time_series_id"].to_list(), strict=True))
    fits = json.loads(fit_path.read_text())
    idle = {site_of[fit["site"]]: float(fit["idle_band_p95"]) for fit in fits}
    return pl.read_parquet(path), idle


def actuals(*, mask: pl.DataFrame, idle: dict[int, float]) -> pl.DataFrame:
    """Return each half-hour's reading, its M_final flag, and its cleaned-zero reading (MW)."""
    sites = wind_sites()
    power = (
        scan_power()
        .filter(pl.col("time_series_id").is_in(sites["time_series_id"].to_list()))
        .select("time_series_id", valid_time="time", power="power")
        .collect()
        .with_columns(pl.col("time_series_id").cast(pl.Int32))
    )
    flags = mask.select("time_series_id", "valid_time", "drop_reason").with_columns(
        pl.col("time_series_id").cast(pl.Int32)
    )
    idle_frame = pl.DataFrame(
        {"time_series_id": list(idle), "idle_p95": list(idle.values())},
        schema={"time_series_id": pl.Int32, "idle_p95": pl.Float64},
    )
    joined = power.join(flags, on=["time_series_id", "valid_time"], how="left", validate="m:1")
    joined = joined.join(idle_frame, on="time_series_id", validate="m:1")
    flagged = pl.col("drop_reason").is_not_null()
    outage = pl.col("drop_reason") == "outage_suspected"
    return joined.with_columns(
        flagged=flagged,
        outage=outage.fill_null(value=False),
        cleaned=pl.when(flagged & (pl.col("power") <= pl.col("idle_p95")))
        .then(0.0)
        .otherwise(pl.col("power")),
    ).drop("drop_reason")


def arm_folder(*, arm: str) -> Path:
    """Return the folder of an arm's fit tables."""
    if arm == REFERENCE_745:
        return masks.EXPERIMENT_DIR.parent / (
            "00745-ens-interpolation-fast-path-for-shipping-models/fits/WS20"
        )
    return EXPERIMENT_DIR / "fits" / arm


def fit_files(
    *, arm: str, refits: tuple[str, ...], seeds: tuple[int, ...]
) -> dict[int, list[Path]]:
    """Return the arm's fit tables for each seed, requiring every refit and seed of the block.

    Args:
        arm: The arm's name.
        refits: The block's refit dates.
        seeds: The seeds the block requires.

    Returns:
        A map from each seed to its fit tables, one per refit.

    Raises:
        FileNotFoundError: Naming every missing file.
    """
    folder = arm_folder(arm=arm)
    wanted = {s: [folder / f"refit={r}_seed={s}.parquet" for r in refits] for s in seeds}
    missing = [f.name for files in wanted.values() for f in files if not f.exists()]
    if missing:
        msg = f"arm {arm} lacks {len(missing)} fit files, e.g. {missing[:3]}"
        raise FileNotFoundError(msg)
    return wanted


def losses(*, frame: pl.DataFrame) -> dict[str, np.ndarray]:
    """Return per-row losses in points of capacity for one seed's rows."""
    cap = frame["new_mw"].to_numpy()
    q = np.stack([frame[name].to_numpy() / cap for name in common.QUANTILES], axis=1)
    out: dict[str, np.ndarray] = {}
    for kind in ("raw", "cleaned"):
        y = frame["power" if kind == "raw" else "cleaned"].to_numpy() / cap
        d = y[:, None] - q
        pin = np.maximum(LEVELS * d, (LEVELS - 1.0) * d)
        out[f"score_{kind}"] = 100.0 * pin.mean(axis=1)
        out[f"mae_{kind}"] = 100.0 * np.abs(d[:, 5])
        out[f"q01_{kind}"] = 100.0 * pin[:, 0]
        out[f"q05_{kind}"] = 100.0 * pin[:, 1]
        out[f"q95_{kind}"] = 100.0 * pin[:, 9]
        out[f"q99_{kind}"] = 100.0 * pin[:, 10]
        out[f"inside_q05_q95_{kind}"] = ((y >= q[:, 1]) & (y <= q[:, 9])).astype(np.float64)
        out[f"q05_near_zero_{kind}"] = (q[:, 1] <= NEAR_ZERO).astype(np.float64)
        out[f"above_q99_{kind}"] = (y > q[:, 10]).astype(np.float64)
    return out


def arm_losses(
    *, arm: str, refits: tuple[str, ...], seeds: tuple[int, ...], end: datetime, truth: pl.DataFrame
) -> tuple[pl.DataFrame, dict[str, np.ndarray], dict[int, dict[str, float]]]:
    """Return the scored rows, each metric's loss averaged over seeds, and each seed's means.

    Args:
        arm: The arm's name.
        refits: The block's refit dates.
        seeds: The seeds the block requires.
        end: Valid times from this time on are not scored.
        truth: The output of `actuals`.

    Returns:
        The rows (keys, flags, block) of the first seed, the seed-mean losses, and for each seed
        the pooled mean score on the raw, cleaned-zero, and unflagged row sets.

    Raises:
        ValueError: When two seeds are scored on different rows.
    """
    totals: dict[str, np.ndarray] = {}
    rows: pl.DataFrame | None = None
    per_seed: dict[int, dict[str, float]] = {}
    for seed, files in fit_files(arm=arm, refits=refits, seeds=seeds).items():
        frame = (
            pl.concat([pl.read_parquet(f) for f in files])
            .filter(pl.col("valid_time") < end)
            .with_columns(
                lead=pl.col("valid_time")
                - (pl.col("power_fcst_init_time") - RUN_START_BEFORE_STAMP)
            )
            .filter((pl.col("lead") >= LEAD_FROM) & (pl.col("lead") < LEAD_TO))
            .join(truth, on=["time_series_id", "valid_time"], how="inner", validate="m:1")
            .filter(pl.col("power").is_finite())
            .sort("time_series_id", "power_fcst_init_time", "valid_time")
        )
        this = frame.select(
            "time_series_id",
            "power_fcst_init_time",
            "valid_time",
            "flagged",
            "outage",
            block=(pl.col("valid_time").dt.truncate("1w").dt.timestamp("ms") // 604_800_000),
        )
        if rows is None:
            rows = this
        elif not this.equals(rows):
            msg = f"arm {arm} seed {seed} is scored on other rows than the arm's first seed"
            raise ValueError(msg)
        seed_losses = losses(frame=frame)
        for key, value in seed_losses.items():
            totals[key] = totals.get(key, 0.0) + value / len(seeds)
        per_seed[seed] = {
            name: float(
                seed_losses["score_cleaned" if name == "cleaned_zero" else "score_raw"][
                    row_set_mask(rows=this, name=name)
                ].mean()
            )
            for name in ("raw", "cleaned_zero", "unflagged")
        }
    if rows is None:
        msg = f"arm {arm} has no seeds"
        raise ValueError(msg)
    return rows, totals, per_seed


def row_set_mask(*, rows: pl.DataFrame, name: str) -> np.ndarray:
    """Return which rows belong to a row set."""
    flagged = rows["flagged"].to_numpy()
    outage = rows["outage"].to_numpy()
    return {
        "raw": np.ones(rows.height, dtype=bool),
        "cleaned_zero": ~outage,
        "cz_flagged": flagged & ~outage,
        "flagged": flagged,
        "unflagged": ~flagged,
    }[name]


def block_sums(
    *, rows: pl.DataFrame, losses_of: dict[str, np.ndarray], farm: int | None
) -> dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]:
    """Return the per-block sum and count of every metric on every row set.

    Args:
        rows: The scored rows of one arm.
        losses_of: The seed-mean losses of the arm.
        farm: One farm's `time_series_id`, or None for the three farms pooled.

    Returns:
        A map from (row set, metric) to the per-block sums and per-block counts.
    """
    block = rows["block"].to_numpy()
    codes = np.unique(block, return_inverse=True)[1]
    n = codes.max() + 1
    keep_farm = (
        np.ones(rows.height, dtype=bool)
        if farm is None
        else (rows["time_series_id"].to_numpy() == farm)
    )
    out = {}
    for name in ROW_SETS:
        member = row_set_mask(rows=rows, name=name) & keep_farm
        kind = "cleaned" if name in CLEANED_SETS else "raw"
        for metric in METRICS:
            values = losses_of[f"{metric}_{kind}"]
            out[(name, metric)] = (
                np.bincount(codes, weights=values * member, minlength=n),
                np.bincount(codes, weights=member.astype(np.float64), minlength=n),
            )
    return out


def interval(
    *,
    a: tuple[np.ndarray, np.ndarray],
    b: tuple[np.ndarray, np.ndarray],
    level: float,
    two_sided: bool,
) -> dict[str, float]:
    """Return a minus b (mean loss per row) with a block-bootstrap interval.

    Args:
        a: The first arm's per-block sums and counts.
        b: The second arm's per-block sums and counts.
        level: The interval's coverage (two-sided), or the one-sided upper bound's.
        two_sided: Whether the interval is two-sided.

    Returns:
        The point estimate, the lower and upper ends, and the number of blocks.
    """
    rng = np.random.default_rng(RANDOM_SEED)
    n = len(a[0])
    idx = rng.integers(0, n, size=(RESAMPLES, n))
    mean_a = a[0][idx].sum(axis=1) / np.maximum(a[1][idx].sum(axis=1), 1.0)
    mean_b = b[0][idx].sum(axis=1) / np.maximum(b[1][idx].sum(axis=1), 1.0)
    diff = mean_a - mean_b
    point = float(a[0].sum() / a[1].sum() - b[0].sum() / b[1].sum())
    if two_sided:
        tail = (1.0 - level) / 2.0
        low, high = np.quantile(diff, [tail, 1.0 - tail])
    else:
        low, high = -np.inf, float(np.quantile(diff, level))
    centre = float(diff.mean())
    return {
        "point": point,
        "low": float(low) - centre + point if np.isfinite(low) else float("-inf"),
        "high": float(high) - centre + point,
        "n_blocks": int(n),
    }


def main() -> None:  # noqa: PLR0912 - one linear report
    """Score the arms, print every number the decision rule needs, and write the report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--block", choices=("dev", "sealed"), required=True)
    parser.add_argument("--arms", nargs="+", default=["R", "Z", "D"])
    parser.add_argument("--control", default="R")
    parser.add_argument("--contrast-arms", nargs="+", default=["Z", "D"])
    args = parser.parse_args()
    refits, end = (DEV_REFITS, DEV_END) if args.block == "dev" else (SEALED_REFITS, SEALED_END)
    seeds = SEEDS_DEV if args.block == "dev" else SEEDS_SEALED
    mask, idle = m_final()
    truth = actuals(mask=mask, idle=idle)
    sites = wind_sites()
    farms = [None, *sites["time_series_id"].to_list()]
    per_arm: dict[str, dict[int | None, dict[tuple[str, str], tuple[np.ndarray, np.ndarray]]]] = {}
    counts: dict[str, int] = {}
    first_rows: pl.DataFrame | None = None
    seed_means: dict[str, dict[int, dict[str, float]]] = {}
    for arm in args.arms:
        rows, losses_of, seed_means[arm] = arm_losses(
            arm=arm, refits=refits, seeds=seeds, end=end, truth=truth
        )
        if first_rows is None:
            first_rows = rows
        elif not rows.equals(first_rows):
            msg = f"arm {arm} is scored on other rows than arm {args.arms[0]}"
            raise ValueError(msg)
        counts[arm] = rows.height
        per_arm[arm] = {f: block_sums(rows=rows, losses_of=losses_of, farm=f) for f in farms}
    print(f"block {args.block}: rows per arm {counts}")
    means: dict[str, float] = {}
    contrasts: dict[str, dict[str, float]] = {}
    for arm in args.arms:
        for farm in farms:
            for (name, metric), (sums, cnt) in per_arm[arm][farm].items():
                means[f"{arm}|{farm}|{name}|{metric}"] = float(sums.sum() / max(cnt.sum(), 1.0))
    for arm in args.contrast_arms:
        for farm in farms:
            for name in ROW_SETS:
                for metric in METRICS:
                    two = metric == "score"
                    key = f"{arm}-{args.control}|{farm}|{name}|{metric}"
                    contrasts[key] = interval(
                        a=per_arm[arm][farm][(name, metric)],
                        b=per_arm[args.control][farm][(name, metric)],
                        level=CONTRAST_LEVEL if two else GUARD_LEVEL,
                        two_sided=two,
                    )
    out = EXPERIMENT_DIR / "scores" / f"report_{args.block}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "block": args.block,
        "rows": counts,
        "seed_means": seed_means,
        "means": means,
        "contrasts": contrasts,
    }
    out.write_text(json.dumps(report, indent=2))
    for arm in args.contrast_arms:
        for name, metric in (
            ("cleaned_zero", "score"),
            ("unflagged", "score"),
            ("raw", "score"),
            ("raw", "q01"),
            ("raw", "q99"),
        ):
            c = contrasts[f"{arm}-{args.control}|None|{name}|{metric}"]
            print(
                f"{arm} - {args.control} on {name} {metric}: {c['point']:+.4f} "
                f"[{c['low']:+.4f}, {c['high']:+.4f}] over {c['n_blocks']:.0f} blocks"
            )
    for arm in args.contrast_arms:
        key = f"{arm}-{args.control}|None|"
        cz, un, raw = (contrasts[key + f"{n}|score"] for n in ("cleaned_zero", "unflagged", "raw"))
        guards = [contrasts[key + f"raw|{q}"]["high"] for q in ("q01", "q99")]
        print(
            f"decision checks for arm {arm}: (a) cleaned-zero upper end below zero and point at "
            f"most -0.03: {cz['high'] < 0 and cz['point'] <= -0.03}; (b) unflagged upper end at "
            f"most +0.02: {un['high'] <= 0.02}; (c) raw upper end at most +0.25: "
            f"{raw['high'] <= 0.25}; guard q01 and q99 upper bounds at most 0.05: "
            f"{[g <= 0.05 for g in guards]}; refuted-test (unflagged lower end above +0.02): "
            f"{un['low'] > 0.02}"
        )
        for seed, values in seed_means[arm].items():
            control = seed_means[args.control][seed]
            print(
                f"  seed {seed}: " + ", ".join(f"{n} {values[n] - control[n]:+.4f}" for n in values)
            )
    print(f"wrote {out}")


if __name__ == "__main__":
    sys.exit(main())
