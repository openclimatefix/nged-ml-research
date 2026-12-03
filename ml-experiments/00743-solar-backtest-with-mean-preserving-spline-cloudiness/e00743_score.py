"""Score arm S's `solar.parquet` against experiment 742's arm I, and print the report.

Every file is read as stored: arm S's export, and experiment 742's arm I, arm P (experiment 666's
inputs refitted), and experiment 666's stored file, none refitted. The truth, the capacity, the
loss, the daylight rows, the climatology, the lead bands, the window positions, and the 14-day
blocks of origins are experiment 742's (`e00742_score.py`, imported): observed power is the
cleaned power over the stored effective capacity, scores are in points of capacity, and the CRPS is
the mean pinball loss over the 11 levels times 100. Headline rows have a valid time before
2026-07-01; rows from origin months 2026-07 to 2026-10 are descriptive. Nothing is written to
experiment 742's folder.

The report holds, in order:

1. The window-edge excess of q50 (experiment 742's statistic: the absolute half-hour change in q50
   over the farm's stored effective capacity at the half-hours ending 09:30, 12:30, and 15:30 UTC,
   minus the mean change at the half-hours either side, leads up to 144 h) for observed power,
   experiment 666, arm I, arm S, and arm P; F, the fall of arm S's excess from arm I's, in percent;
   and the paired arm S minus arm I excess per forecast and edge, with its interval (a family
   contrast). F is also split, descriptively, into floor-boundary edges (one of the two windows
   either side has a clear-sky mean below production's 20 W/m2 floor at that farm, so both arms
   keep a constant index there and neither can remove the step) and spline edges (both windows
   pass the floor).
2. The same edge statistic on the inputs `ghi_mean` and `pl_mean` for experiment 666, arm I, and
   arm S, in units of each input's daylight standard deviation in experiment 666's inputs. A
   missing input file of any of the three sources raises.
3. The family of contrasts, arm S minus arm I: daylight CRPS and the normalised MAE of the median,
   each overall, by lead band (days 1, 2-3, 4-7, 8-14), and by window position (ends, shoulders,
   middle), plus the ends-minus-middle difference of each metric, and the edge-excess contrast of
   item 1: 19 contrasts, each interval at 100 x (1 - 0.05 / 19) = 99.737%, resampling whole 14-day
   blocks of origins. Resampling single origins and calendar months gives sensitivity rows for the
   overall CRPS change, outside the family.
4. Each seed's CRPS and normalised MAE on the headline rows, for arms S, I, P, and experiment 666,
   and each seed's paired arm S minus arm I CRPS change on the rows both cover; the seed check
   holds when every seed's change has the sign of the overall change.
5. The verdict, first match in the plan's ordered list.
6. Per lead band, each file's CRPS, normalised MAE, q05-q95 coverage, tail shares, the
   climatology's CRPS, and each file's skill score against the climatology; the descriptive
   months.

The script reads the stored files only; run it as follows.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-*:ml-experiments/00743-* \
        <python> e00743_score.py [--resamples N] [--workers 8] [--no-e666]
"""

import argparse
import dataclasses
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00666_solar_fit as solar_fit
import e00742_common as e742_paths  # ty: ignore[unresolved-import]
import e00742_export as e742_export  # ty: ignore[unresolved-import]
import e00742_score as e742  # ty: ignore[unresolved-import]
import e00743_common as paths
import e00743_solar_inputs as inputs
import numpy as np
import polars as pl
from ml_core.features._radiation import DAYLIGHT_FLOOR_W_M2
from studies.power import scan_power
from studies.pv_dataset import pv_sites

SCOPES: Final[tuple[str, ...]] = e742.SCOPE_NAMES
N_CONTRASTS: Final[int] = len(e742.METRICS) * (len(SCOPES) + 1) + 1
"""Two metrics times eight scopes, two ends-minus-middle tests, and the edge-excess contrast."""
LEVEL: Final[float] = 100.0 * (1.0 - 0.05 / N_CONTRASTS)
EDGE_RULE_FALL_PCT: Final[float] = 50.0
"""Arm S must remove at least half of the edge excess that arm I leaves."""
GUARD_POINTS: Final[float] = 0.02
"""Non-inferiority margin: an upper end at or above +0.02 points of capacity is `not supported`."""
PORT_GAIN_POINTS: Final[float] = -0.02
"""The smallest daylight CRPS gain worth porting on skill alone (upper end below -0.02)."""
EDGE_SEED: Final[int] = 743
"""The seed of the edge-excess contrast's block bootstrap."""
INPUT_COLUMNS: Final[tuple[str, ...]] = ("ghi_mean", "pl_mean")
WINDOW_HALF_HOURS: Final[int] = 6
"""Half-hours in a 3-hour window, the width of every window at the edges scored (leads to 144 h)."""


def block_bounds(
    *, values: np.ndarray, blocks: np.ndarray, level: float, resamples: int
) -> tuple[float, float]:
    """Return the interval of the mean of `values`, resampling whole blocks with replacement."""
    unique, index = np.unique(blocks, return_inverse=True)
    sums = np.bincount(index, weights=values, minlength=len(unique))
    counts = np.bincount(index, minlength=len(unique)).astype(float)
    drawn = np.random.default_rng(EDGE_SEED).integers(0, len(unique), size=(resamples, len(unique)))
    means = sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    tail = (100.0 - level) / 2.0
    return float(np.percentile(means, tail)), float(np.percentile(means, 100.0 - tail))


def floor_edges(*, excess: pl.DataFrame) -> pl.DataFrame:
    """Flag each farm, day, and edge whose neighbouring windows are not both above the floor.

    The windows either side of an edge are the 3-hour windows that end and start there; an edge
    is a floor-boundary edge when either window's mean of production's half-hour clear-sky curve
    at the farm is below `DAYLIGHT_FLOOR_W_M2`.

    Args:
        excess: Rows with `time_series_id`, `day`, and `edge_end` (the edge half-hour's end, in
            minutes after midnight UTC).

    Returns:
        One row per farm, day, and edge in `excess`, with the boolean `floor_edge`.
    """
    keys = excess.select("time_series_id", "day", "edge_end").unique()
    sites = pv_sites().select(
        pl.col("time_series_id").cast(keys.schema["time_series_id"]), "latitude", "longitude"
    )
    pieces = []
    for (series_id,), group in keys.join(sites, on="time_series_id").group_by("time_series_id"):
        first = group["day"].min()
        last = group["day"].max()
        assert isinstance(first, date)
        assert isinstance(last, date)
        start = datetime.combine(first, datetime.min.time(), tzinfo=UTC)
        sky = inputs.clear_sky_grid(
            start=start,
            end=datetime.combine(last, datetime.min.time(), tzinfo=UTC) + timedelta(days=1),
            time_series_id=int(series_id),
            latitude=float(group["latitude"][0]),
            longitude=float(group["longitude"][0]),
        )
        day_offset = np.array([(d - first).days for d in group["day"].to_list()])
        # Index of the half-hour ending at the edge (the first half-hour after the edge ends 30
        # minutes later, at edge_end).
        edge = day_offset * 48 + (group["edge_end"].to_numpy() - 30) // 30 - 1
        before = np.stack([sky[edge - k] for k in range(WINDOW_HALF_HOURS)]).mean(axis=0)
        after = np.stack([sky[edge + 1 + k] for k in range(WINDOW_HALF_HOURS)]).mean(axis=0)
        pieces.append(
            group.select("time_series_id", "day", "edge_end").with_columns(
                floor_edge=pl.Series(np.minimum(before, after) < DAYLIGHT_FLOOR_W_M2)
            )
        )
    return pl.concat(pieces)


def edge_report(*, forecasts: dict[str, pl.DataFrame], resamples: int) -> dict[str, float]:
    """Print the half-hour profile and the edge excess of each forecast and of observed power.

    Args:
        forecasts: Each file's rows by name; "I" and "S" are required.
        resamples: The block-bootstrap resamples of the edge-excess contrast.

    Returns:
        Each source's mean edge excess (points of capacity), and F with the bounds of the paired
        arm S minus arm I excess.
    """
    capacity = e742.capacity_frame()
    first = forecasts["I"]
    truth = (
        scan_power()
        .filter(
            pl.col("time_series_id").is_in(
                first["time_series_id"].unique().cast(pl.Int32).to_list()
            )
            & (pl.col("time") < e742.HEADLINE_END)
            & (pl.col("time") <= first["valid_time"].max())
            & (pl.col("time") >= first["valid_time"].min())
        )
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            valid_time="time",
            value=pl.col("power").cast(pl.Float64),
        )
        .filter(pl.col("value").is_finite())
        .collect()
        .with_columns(trajectory=pl.lit(0))
    )
    changes = {
        "observed": e742.edge_changes(
            frame=truth, by=["trajectory", "time_series_id"], capacity=capacity
        )
    }
    for name, frame in forecasts.items():
        scoped = frame.filter(
            (pl.col("valid_time") < e742.HEADLINE_END)
            & (
                (pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes()
                <= e742.THREE_HOUR_UNTIL_MINUTES
            )
        ).select(
            "time_series_id", "nwp_init_time", "valid_time", value=pl.col("q50").cast(pl.Float64)
        )
        changes[name] = e742.edge_changes(
            frame=scoped, by=["time_series_id", "nwp_init_time"], capacity=capacity
        )
    minute = e742.minute_of_day()
    profile = pl.concat(
        [
            frame.filter(minute.is_between(8 * 60 + 30, 16 * 60 + 30))
            .group_by(hhmm=minute)
            .agg(mean_change=pl.col("change").mean())
            .with_columns(source=pl.lit(name))
            for name, frame in changes.items()
        ]
    )
    wide = profile.pivot(on="source", index="hhmm", values="mean_change").sort("hhmm")
    print("\nMean |half-hour change in q50| in percent of the farm's capacity, leads to 144 h")
    print(wide.with_columns(pl.exclude("hhmm") * 100).select("hhmm", pl.exclude("hhmm").round(2)))
    excess = {
        name: e742.edge_excess(
            changes=frame,
            by=["trajectory", "time_series_id"]
            if name == "observed"
            else ["time_series_id", "nwp_init_time"],
        )
        for name, frame in changes.items()
    }
    table = pl.DataFrame(
        [{"source": name, **e742.summarise_excess(excess=frame)} for name, frame in excess.items()],
        infer_schema_length=None,
    )
    print("\nWindow-edge excess (percentage points of capacity), mean of 09:30, 12:30, 15:30")
    print(table.with_columns(pl.exclude("source").round(3)))
    means = dict(zip(table["source"], table["edge_excess_pct"], strict=True))
    fall = 100 * (1 - means["S"] / means["I"])
    paired = (
        excess["S"]
        .join(excess["I"], on=["time_series_id", "nwp_init_time", "day", "edge_end"], suffix="_i")
        .with_columns(
            difference=100 * (pl.col("excess") - pl.col("excess_i")),
            block=e742.block_of(kind="14-day block"),
        )
    )
    lower, upper = block_bounds(
        values=paired["difference"].to_numpy(),
        blocks=paired["block"].to_numpy(),
        level=LEVEL,
        resamples=resamples,
    )
    print(
        f"F (fall of arm S's edge excess from arm I's) {fall:.1f}%; paired arm S minus arm I "
        f"excess {e742.mean_of(paired['difference']):+.3f} [{lower:+.3f}, {upper:+.3f}] points "
        f"of capacity ({LEVEL:.3f}%, 14-day blocks, {paired['block'].n_unique()} blocks, "
        f"{paired.height:,} cases)  family",
        flush=True,
    )
    flags = floor_edges(excess=pl.concat([excess["I"], excess["S"]]))
    split = []
    for floor_edge in (True, False):
        cases: dict[str, int] = {}
        means_pct: dict[str, float] = {}
        for name in ("I", "S"):
            subset = (
                excess[name]
                .join(flags, on=["time_series_id", "day", "edge_end"])
                .filter(pl.col("floor_edge") == floor_edge)
            )
            cases[name] = subset.height
            means_pct[name] = (
                e742.summarise_excess(excess=subset)["edge_excess_pct"]
                if subset.height
                else float("nan")
            )
        split.append(
            {
                "edges": "floor boundary" if floor_edge else "spline",
                "cases_I": cases["I"],
                "cases_S": cases["S"],
                "excess_I_pct": means_pct["I"],
                "excess_S_pct": means_pct["S"],
                "fall_pct": 100 * (1 - means_pct["S"] / means_pct["I"]),
            }
        )
    split_table = pl.DataFrame(split)
    print(
        "\nDescriptive: F split into floor-boundary edges (a neighbouring window below the 20 W/m2 "
        "clear-sky floor; neither arm can remove the step there) and spline edges"
    )
    print(split_table.with_columns(pl.col(pl.Float64).round(3)))
    split_table.write_csv(paths.SCORE_DIR / "edge_excess_floor_split.csv")
    table.write_csv(paths.SCORE_DIR / "edge_excess.csv")
    wide.write_csv(paths.SCORE_DIR / "edge_profile.csv")
    return {**means, "fall": fall, "edge_lower": lower, "edge_upper": upper}


def input_edge_report(*, runs: list[datetime], sites: list[int]) -> None:
    """Print the edge excess of `ghi_mean` and `pl_mean` for experiment 666 and arms I and S."""
    sources: dict[str, Path] = {
        "e666": common.SOLAR_DIR,
        "I": e742_paths.inputs_dir(arm="I"),
        "S": paths.INPUTS_DIR,
    }
    names = pv_sites().filter(pl.col("time_series_id").is_in(sites))["site"].to_list()
    frames = {}
    for source, folder in sources.items():
        files = [folder / f"{s}.parquet" for s in names]
        lacking = [str(f) for f in files if not f.exists()]
        if lacking:
            msg = f"input edge statistic: {source} lacks inputs: {', '.join(lacking)}"
            raise FileNotFoundError(msg)
        frames[source] = (
            pl.scan_parquet(files)
            .filter(
                pl.col("daylight")
                & pl.col("init_time").is_in(runs)
                & (pl.col("time") < e742.HEADLINE_END)
                & (pl.col("lead_hours") <= common.THREE_HOURLY_UNTIL_HOURS)
            )
            .select(
                pl.col("time_series_id").cast(pl.Int8),
                *[pl.col(c).cast(pl.Float64) for c in INPUT_COLUMNS],
                nwp_init_time="init_time",
                valid_time="time",
            )
            .collect()
        )
    rows = []
    for column in INPUT_COLUMNS:
        scale = frames["e666"].group_by("time_series_id").agg(scale=pl.col(column).std())
        row: dict[str, object] = {"input": column}
        for source, frame in frames.items():
            changes = e742.edge_changes(
                frame=frame.select(
                    "time_series_id", "nwp_init_time", "valid_time", value=pl.col(column)
                ),
                by=["time_series_id", "nwp_init_time"],
                capacity=scale,
            )
            summary = e742.summarise_excess(
                excess=e742.edge_excess(changes=changes, by=["time_series_id", "nwp_init_time"])
            )
            row[f"excess_{source}"] = summary["edge_excess_pct"]
            row[f"edge_{source}"] = summary["edge_pct"]
            row[f"neighbours_{source}"] = summary["neighbours_pct"]
        rows.append(row)
    table = pl.DataFrame(rows)
    print("\nInput window-edge excess (percent of the input's daylight SD in experiment 666)")
    print(table.with_columns(pl.exclude("input").round(2)))
    table.write_csv(paths.SCORE_DIR / "input_edge_excess.csv")


def contrasts(*, rows: pl.DataFrame, resamples: int, workers: int) -> pl.DataFrame:
    """Print and return the paired changes, arm S minus arm I, with their intervals."""
    headline = rows.filter(pl.col("headline")).with_columns(
        row_id=pl.col("valid_time").dt.epoch("s") * 1_000_000
        + (pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes(),
    )
    tasks = []
    for metric in e742.METRICS:
        tasks.extend(
            e742.paired_task(
                headline=headline,
                arm="S",
                metric=metric,
                scope=scope,
                blocks_kind="14-day block",
                resamples=resamples,
            )
            for scope in SCOPES
        )
        tasks.append(
            e742.ratio_task(
                headline=headline,
                arm="S",
                metric=metric,
                blocks_kind="14-day block",
                resamples=resamples,
            )
        )
    tasks.extend(
        e742.paired_task(
            headline=headline,
            arm="S",
            metric="score",
            scope="all rows",
            blocks_kind=blocks_kind,
            resamples=resamples,
        )
        for blocks_kind in ("origin", "calendar month")
    )
    # Experiment 742's tasks carry its own Bonferroni level; this experiment's family sets LEVEL.
    tasks = [dataclasses.replace(task, level=LEVEL) for task in tasks]
    context = multiprocessing.get_context("spawn")
    with ProcessPoolExecutor(max_workers=workers, mp_context=context) as pool:
        out = list(pool.map(e742.interval_task, tasks))
    table = pl.DataFrame(out).with_columns(
        family=pl.col("blocks_kind") == "14-day block",
        excludes_zero=(pl.col("lower") > 0) | (pl.col("upper") < 0),
    )
    print(
        f"\nPaired change, arm S minus arm I (points of capacity; negative is better), headline "
        f"rows, each interval at {LEVEL:.3f}% (Bonferroni over {N_CONTRASTS} contrasts); rows "
        "resampled by origin or calendar month are sensitivity rows outside the family."
    )
    for row in table.iter_rows(named=True):
        print(
            f"{row['metric']:10s} {row['scope']:18s} {row['blocks_kind']:14s} "
            f"{row['rows']:>9,} rows  {row['change']:+.4f} [{row['lower']:+.4f}, "
            f"{row['upper']:+.4f}]{'  family' if row['family'] else ''}",
            flush=True,
        )
    table.write_csv(paths.SCORE_DIR / "contrasts.csv")
    return table


def seed_scores(*, rows: pl.DataFrame, fit_dirs: dict[str, Path]) -> pl.DataFrame:
    """Print each seed's daylight CRPS on the headline rows, and each seed's arm S minus arm I.

    The per-seed quantiles are sorted within the row and zeroed by the export's night rule, as in
    experiment 742's `seed_scores`, and scored on the headline rows that each seed covers. The
    paired change pairs arm S's seed k with arm I's seed k on the rows both cover.

    Args:
        rows: The scored rows, with `headline`, `actual`, and `capacity_mw`.
        fit_dirs: Each source's folder of per-refit, per-seed fit files; "I" and "S" are required.

    Returns:
        One row per seed with `seed`, `rows`, and `change`, arm S's CRPS minus arm I's.
    """
    headline = rows.filter(pl.col("headline")).select(*e742.KEYS, "actual", "capacity_mw")
    out = []
    per_row: dict[str, pl.DataFrame] = {}
    for name, folder in fit_dirs.items():
        files = sorted(folder.glob("refit=*_seed=*.parquet"))
        if not files:
            print(f"per-seed CRPS: {name} has no fit files in {folder}", flush=True)
            continue
        fits = pl.concat([pl.read_parquet(f) for f in files]).select(
            pl.col("time_series_id").cast(pl.Int8),
            valid_time="time",
            nwp_init_time="init_time",
            seed="seed",
            **{q: pl.col(q) for q in common.QUANTILES},
        )
        joined = headline.join(fits, on=e742.KEYS, how="inner")
        night = e742_export.night_mask(frame=joined)
        values = np.sort(joined.select(common.QUANTILES).to_numpy(), axis=1)
        values[night] = 0.0
        frame = joined.select(*e742.KEYS, "seed", "actual", "capacity_mw").with_columns(
            **{q: pl.Series(values[:, i]) for i, q in enumerate(common.QUANTILES)}
        )
        losses = e742.per_row_losses(frame=frame, suffix="").with_columns(
            frame.select(*e742.KEYS, "seed")
        )
        per_row[name] = losses.select(*e742.KEYS, "seed", "score")
        for seed, group in losses.group_by("seed", maintain_order=True):
            out.append(
                {
                    "source": name,
                    "seed": int(seed[0]),
                    "rows": group.height,
                    "crps": e742.mean_of(group["score"]),
                    "nmae": e742.mean_of(group["mae_median"]),
                }
            )
    table = pl.DataFrame(out).sort("source", "seed") if out else pl.DataFrame()
    print("\nEach seed's daylight CRPS and normalised MAE on the headline rows it covers")
    print(table)
    if out:
        table.write_csv(paths.SCORE_DIR / "seed_scores.csv")
    if "S" not in per_row or "I" not in per_row:
        msg = "per-seed fit files of arm S or arm I are missing"
        raise FileNotFoundError(msg)
    paired = (
        per_row["S"]
        .join(per_row["I"], on=[*e742.KEYS, "seed"], suffix="_i")
        .group_by("seed")
        .agg(rows=pl.len(), change=(pl.col("score") - pl.col("score_i")).mean())
        .sort("seed")
    )
    print("\nEach seed's paired daylight CRPS change, arm S minus arm I (points of capacity)")
    print(paired.with_columns(pl.col("change").round(4)))
    paired.write_csv(paths.SCORE_DIR / "seed_changes.csv")
    return paired


def verdict(*, fall: float, edge_upper: float, upper: float, seeds_agree: bool) -> str:
    """Return the pre-registered verdict: the first match in the plan's ordered list.

    Args:
        fall: F, the fall of arm S's edge excess from arm I's, in percent.
        edge_upper: The upper end of the paired arm S minus arm I edge-excess interval.
        upper: U, the upper end of the overall daylight CRPS change (arm S minus arm I).
        seeds_agree: Whether every seed's paired CRPS change has the sign of the overall change.

    Returns:
        One of `not supported`, `refuted`, `supported`, `small gain`, and `partly supported`.
    """
    edges_removed = fall >= EDGE_RULE_FALL_PCT and edge_upper < 0
    if upper >= GUARD_POINTS:
        return "not supported"
    if not edges_removed:
        return "refuted"
    if upper < PORT_GAIN_POINTS and seeds_agree:
        return "supported"
    if upper < 0 and seeds_agree:
        return "small gain"
    return "partly supported"


def decisions(*, table: pl.DataFrame, edge: dict[str, float], seeds: pl.DataFrame) -> None:
    """Print the seed check and the verdict."""
    overall = table.filter(
        (pl.col("metric") == "score")
        & (pl.col("scope") == "all rows")
        & (pl.col("blocks_kind") == "14-day block")
    ).row(0, named=True)
    change = overall["change"]
    signs = np.sign(seeds["change"].to_numpy())
    agree = bool(seeds.height > 0 and (signs == np.sign(change)).all())
    print(
        f"\nSeed check: overall arm S minus arm I {change:+.4f}; per seed "
        + ", ".join(f"{int(r['seed'])}: {r['change']:+.4f}" for r in seeds.iter_rows(named=True))
        + f"; every seed has the overall sign: {agree}"
    )
    label = verdict(
        fall=edge["fall"],
        edge_upper=edge["edge_upper"],
        upper=overall["upper"],
        seeds_agree=agree,
    )
    print(
        f"Verdict (first match wins): F {edge['fall']:.1f}% (rule {EDGE_RULE_FALL_PCT:.0f}%), "
        f"edge-excess upper {edge['edge_upper']:+.3f}, U {overall['upper']:+.4f} (guard "
        f"+{GUARD_POINTS}, porting gain {PORT_GAIN_POINTS}), seeds agree {agree}: {label}",
        flush=True,
    )
    if not agree:
        print("the skill change is not separable from seed noise; the skill claim is not made")


def absolute_tables(*, rows: pl.DataFrame, arms: list[str]) -> None:
    """Print each file's scores, the climatology's CRPS, and the skill scores, by lead band."""
    headline = rows.filter(pl.col("headline"))
    sources = ("ref", *arms, "clim")
    measures = {
        "crps": "score",
        "nmae": "mae_median",
        "cover": "inside",
        "above_q99": "above",
        "below_q01": "below",
    }
    print("\nHeadline rows (valid time before 2026-07-01), by lead band; ref is arm I")
    frames = []
    for band in (None, *e742.BAND_LABELS):
        selected = headline if band is None else headline.filter(pl.col("band") == band)
        values: dict[str, float] = {
            f"{label}_{source}": e742.mean_of(selected[f"{column}_{source}"])
            for source in sources
            for label, column in measures.items()
        }
        for source in ("ref", *arms):
            values[f"skill_{source}_pct"] = 100 * (
                1 - values[f"crps_{source}"] / values["crps_clim"]
            )
        values["skill_gain_S_points"] = values["skill_S_pct"] - values["skill_ref_pct"]
        frames.append({"band": band or "all", "rows": selected.height, **values})
    table = pl.DataFrame(frames)
    print(
        table.select("band", "rows", pl.exclude("band", "rows").round(4)).transpose(
            include_header=True, header_name="measure", column_names="band"
        )
    )
    table.write_csv(paths.SCORE_DIR / "absolute_by_band.csv")
    print("\nDescriptive: origin months from 2026-07, all lead bands, rows with truth")
    months = (
        rows.filter(pl.col("month") >= "2026-07")
        .group_by("month")
        .agg(
            rows=pl.len(),
            **{f"crps_{s}": pl.col(f"score_{s}").mean() for s in sources},
            **{f"nmae_{s}": pl.col(f"mae_median_{s}").mean() for s in ("ref", *arms)},
        )
        .sort("month")
    )
    print(months.with_columns(pl.exclude("month", "rows").round(4)))
    months.write_csv(paths.SCORE_DIR / "descriptive_months.csv")


def main() -> None:
    """Print the whole report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--e666", type=Path, default=common.OUTPUT_DIR / "solar.parquet")
    parser.add_argument(
        "--no-e666",
        action="store_true",
        help="Leave experiment 666's file out (a smoke test, whose origins it does not hold).",
    )
    parser.add_argument(
        "--refits",
        nargs="+",
        default=[f"{r:%Y-%m-%d}" for r in solar_fit.REFITS],
        help="Refit dates of the climatology (a smoke test passes its own).",
    )
    parser.add_argument("--resamples", type=int, default=40_000)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(40)
    pl.Config.set_tbl_width_chars(220)
    arm_s = pl.read_parquet(paths.EXPORT_PATH)
    origins = arm_s.select("time_series_id", "nwp_init_time").unique()
    files = {"I": e742_paths.export_path(arm="I"), "P": e742_paths.export_path(arm="P")}
    if not args.no_e666:
        files["e666"] = args.e666
    frames = {
        name: pl.read_parquet(path).join(
            origins, on=["time_series_id", "nwp_init_time"], how="semi"
        )
        for name, path in files.items()
    }
    for name, frame in frames.items():
        same = (
            frame.select(e742.KEYS).sort(e742.KEYS).equals(arm_s.select(e742.KEYS).sort(e742.KEYS))
        )
        assert same, f"{name} and arm S do not hold the same rows"
    flags_folder = e742_paths.inputs_dir(arm="P")
    flags = (
        pl.scan_parquet(
            [
                flags_folder / f"{s}.parquet"
                for s in pv_sites()
                .filter(pl.col("time_series_id").is_in(arm_s["time_series_id"].unique().to_list()))[
                    "site"
                ]
                .to_list()
            ]
        )
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            nwp_init_time="init_time",
            valid_time="time",
            daylight="daylight",
        )
        .join(origins.lazy(), on=["time_series_id", "nwp_init_time"], how="semi")
        .collect()
    )
    print(f"files: arm S {paths.EXPORT_PATH}; " + "; ".join(f"{k} {v}" for k, v in files.items()))
    print(f"data folder: {paths.DATA_DIR}; Bonferroni level {LEVEL:.3f}% over {N_CONTRASTS}")
    forecasts = {"I": frames["I"], "S": arm_s, "P": frames["P"]}
    if "e666" in frames:
        forecasts["e666"] = frames["e666"]
    edge = edge_report(forecasts=forecasts, resamples=args.resamples)
    input_edge_report(
        runs=arm_s["nwp_init_time"].unique().sort().to_list(),
        sites=arm_s["time_series_id"].unique().cast(pl.Int32).to_list(),
    )
    others = {"S": arm_s, "P": frames["P"]}
    if "e666" in frames:
        others["e666"] = frames["e666"]
    rows = e742.scored_rows(
        reference=frames["I"],
        arms=others,
        flags=flags,
        refits=[datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits],
    )
    print(
        f"\nscored daylight rows with truth: {rows.height:,}; "
        f"headline {int(rows['headline'].sum()):,}"
    )
    absolute_tables(rows=rows, arms=list(others))
    table = contrasts(rows=rows, resamples=args.resamples, workers=args.workers)
    seeds = seed_scores(
        rows=rows,
        fit_dirs={
            "I": e742_paths.fit_dir(arm="I"),
            "S": paths.FIT_DIR,
            "P": e742_paths.fit_dir(arm="P"),
            "e666": common.FIT_DIR / "solar",
        },
    )
    decisions(table=table, edge=edge, seeds=seeds)


if __name__ == "__main__":
    main()
