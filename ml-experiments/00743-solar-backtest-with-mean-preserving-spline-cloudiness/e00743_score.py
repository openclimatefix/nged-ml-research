"""Score arm S against arm I, both averaged over ten seeds, and print the report.

Arm S has seeds 0 to 9 (`fits/S`); arm I has experiment 742's stored seeds 0 to 2 and this
experiment's seeds 3 to 9 (`fits/I_extra`). The ten-seed exports of both arms (`export/S`,
`export/I10`) are built the same way. Experiment 742's three-seed arm I export (named I3 here, the
deliverable reference only), its arm P (experiment 666's inputs refitted), and experiment 666's
stored file are read as references. The truth, the capacity, the loss, the daylight rows, the
climatology, the lead bands, the window positions, and the 14-day blocks of origins are experiment
742's (`e00742_score.py`, imported): observed power is the cleaned power over the stored effective
capacity, scores are in points of capacity, and the CRPS is the mean pinball loss over the 11
levels times 100. Headline rows have a valid time before 2026-07-01; rows from origin months
2026-07 to 2026-10 are descriptive. Nothing is written to experiment 742's folder.

Every contrast pairs arm S's seed k with arm I's seed k on the same rows. Each seed's forecast is
sorted within the row and zeroed where the sun is not above the horizon, as the export does. A
contrast's change is the mean over the ten seeds and the rows of the paired per-seed change, and
its interval resamples 14-day blocks of origins and seeds jointly: each draw takes the blocks with
replacement and the seeds 0 to 9 with replacement, and averages the paired change over the drawn
blocks' rows and the drawn seeds. The interval therefore includes refit noise. The blocks-only
interval (all ten seeds in every draw) is a sensitivity row.

The report holds, in order:

1. The window-edge excess of q50 (experiment 742's statistic: the absolute half-hour change in q50
   over the farm's stored effective capacity at the half-hours ending 09:30, 12:30, and 15:30 UTC,
   minus the mean change at the half-hours either side, leads up to 144 h) for observed power,
   experiment 666, the ten-seed arms I and S, I3, and arm P; F, the fall of the ten-seed arm S's
   excess from the ten-seed arm I's, in percent; and the paired arm S minus arm I excess per
   forecast, edge, and seed (on each seed's daylight rows), with its joint interval (a family
   contrast). F is also split, descriptively, into floor-boundary edges (one of the two windows
   either side has a clear-sky mean below production's 20 W/m2 floor at that farm, so both arms
   keep a constant index there and neither can remove the step) and spline edges (both windows
   pass the floor).
2. The same edge statistic on the inputs `ghi_mean` and `pl_mean` for experiment 666, arm I, and
   arm S, in units of each input's daylight standard deviation in experiment 666's inputs. A
   missing input file of any of the three sources raises.
3. The family of contrasts, arm S minus arm I (U, the per-seed paired overall CRPS change, decides
   the verdict): daylight CRPS and the normalised MAE of the median,
   each overall, by lead band (days 1, 2-3, 4-7, 8-14), and by window position (ends, shoulders,
   middle), plus the ends-minus-middle difference of each metric, and the edge-excess contrast of
   item 1: 19 contrasts, each interval at 100 x (1 - 0.05 / 19) = 99.737%. Sensitivity rows for the
   overall CRPS change, outside the family: 14-day blocks with all seeds in every draw, and single
   origins and calendar months resampled jointly with seeds. Also outside the family, the
   export-level change of overall daylight CRPS and normalised MAE (the score of the ten-seed mean
   forecast S10 minus that of I10, after sorting and the night zero), with a 14-day-block interval;
   it is printed beside U, and a sign disagreement with U's point estimate is flagged for audit.
4. Each seed's CRPS and normalised MAE on the headline rows for arms S and I (asserting that each
   arm has exactly the planned seeds), for I3, arm P, and experiment 666, and each seed's paired
   arm S minus arm I CRPS change; the seed check holds when the overall change and at least 8 of
   the 10 per-seed changes share a sign.
5. The verdict, first match in the plan's ordered list.
6. Per lead band, each file's CRPS, normalised MAE, q05-q95 coverage, tail shares, the
   climatology's CRPS, and each file's skill score against the climatology, with the ten-seed arm
   I as the reference; the descriptive months.

The script reads the stored files only; run it as follows.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-*:ml-experiments/00743-* \
        <python> e00743_score.py [--resamples N] [--smoke --seeds 0 1 --no-e666]
"""

import argparse
import math
import os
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
EXPORT_SCOPE: Final[str] = "all rows, S10 - I10"
"""The export-level rows: the scores of the ten-seed means, arm S minus arm I; not in the family."""
BOOTSTRAP_SEED: Final[int] = 743
"""The seed of every joint resample of blocks and seeds."""
INPUT_COLUMNS: Final[tuple[str, ...]] = ("ghi_mean", "pl_mean")
WINDOW_HALF_HOURS: Final[int] = 6
"""Half-hours in a 3-hour window, the width of every window at the edges scored (leads to 144 h)."""


def block_sums(
    *, difference: np.ndarray, blocks: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the per-block, per-seed sums of a paired change over the masked rows.

    Args:
        difference: The paired change, shape (rows, seeds).
        blocks: Each row's block label.
        mask: The rows of the scope.

    Returns:
        The block labels, the sums (blocks, seeds), and the row counts per block.
    """
    unique, index = np.unique(blocks, return_inverse=True)
    sums = np.zeros((len(unique), difference.shape[1]))
    np.add.at(sums, index[mask], difference[mask])
    counts = np.bincount(index[mask], minlength=len(unique)).astype(np.float64)
    return unique, sums, counts


def draw_counts(*, generator: np.random.Generator, size: int, resamples: int) -> np.ndarray:
    """Return how often each of `size` items is drawn in each resample, shape (resamples, size)."""
    drawn = generator.integers(0, size, size=(resamples, size))
    counts = np.zeros((resamples, size))
    np.add.at(counts, (np.arange(resamples)[:, None], drawn), 1.0)
    return counts


def joint_bounds(
    *,
    parts: list[tuple[float, np.ndarray, np.ndarray]],
    level: float,
    resamples: int,
    resample_seeds: bool,
) -> tuple[float, float]:
    """Return the interval of a signed sum of scope means, resampling blocks and seeds jointly.

    Args:
        parts: For each scope, its sign and its per-block, per-seed sums and per-block counts
            from `block_sums` (all on the same blocks); one part gives a scope's mean change, two
            parts with signs +1 and -1 the ends-minus-middle difference.
        level: The interval's level in percent.
        resamples: The number of draws.
        resample_seeds: Whether the seeds are resampled too (False keeps all seeds in every draw).

    Returns:
        The lower and upper ends of the percentile interval.
    """
    generator = np.random.default_rng(BOOTSTRAP_SEED)
    n_blocks, n_seeds = parts[0][1].shape
    blocks = draw_counts(generator=generator, size=n_blocks, resamples=resamples)
    seeds = (
        draw_counts(generator=generator, size=n_seeds, resamples=resamples)
        if resample_seeds
        else np.ones((resamples, n_seeds))
    )
    values = np.zeros(resamples)
    for sign, sums, counts in parts:
        numerator = ((blocks @ sums) * seeds).sum(axis=1)
        denominator = (blocks @ counts) * seeds.sum(axis=1)
        values += sign * numerator / denominator
    tail = (100.0 - level) / 2.0
    return float(np.nanpercentile(values, tail)), float(np.nanpercentile(values, 100.0 - tail))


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


def seed_forecasts(*, files: list[Path], origins: pl.DataFrame) -> pl.DataFrame:
    """Return each seed's forecast as the export treats it, on the fit files' daylight rows.

    Each seed's quantiles are sorted within the row and zeroed where the sun is not above the
    horizon at the middle of the half-hour, on the origins in `origins` with a valid time before
    the headline end.

    Args:
        files: Every refit's fit file of every seed of one arm.
        origins: The (`time_series_id`, `nwp_init_time`) pairs to keep.

    Returns:
        One row per key and seed with the 11 quantiles in MW.
    """
    frame = (
        pl.concat([pl.read_parquet(f) for f in files])
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            valid_time="time",
            nwp_init_time="init_time",
            seed="seed",
            **{q: pl.col(q) for q in common.QUANTILES},
        )
        .filter(pl.col("valid_time") < e742.HEADLINE_END)
        .join(origins, on=["time_series_id", "nwp_init_time"], how="semi")
    )
    keys = frame.select(e742.KEYS).unique()
    night = keys.with_columns(night=pl.Series(e742_export.night_mask(frame=keys)))
    frame = frame.join(night, on=e742.KEYS)
    values = np.sort(frame.select(common.QUANTILES).to_numpy(), axis=1)
    values[frame["night"].to_numpy()] = 0.0
    return frame.select(*e742.KEYS, "seed").with_columns(
        **{q: pl.Series(values[:, i]) for i, q in enumerate(common.QUANTILES)}
    )


def check_seeds(*, frame: pl.DataFrame, name: str, seeds: list[int]) -> None:
    """Raise unless every key of `frame` has exactly the planned seeds, each once."""
    found = sorted(frame["seed"].unique().to_list())
    if found != sorted(seeds):
        msg = f"arm {name} has seeds {found}, not the planned {sorted(seeds)}"
        raise ValueError(msg)
    per_key = frame.group_by(e742.KEYS).agg(n=pl.len(), distinct=pl.col("seed").n_unique())
    if (per_key["n"] != len(seeds)).any() or (per_key["distinct"] != len(seeds)).any():
        msg = f"arm {name}: a row lacks a seed or has one twice"
        raise ValueError(msg)


def paired_matrix(
    *, treatment: pl.DataFrame, reference: pl.DataFrame, keys: list[str], column: str
) -> tuple[pl.DataFrame, np.ndarray, int]:
    """Return the keys and the (keys, seeds) matrix of treatment minus reference of `column`.

    Args:
        treatment: One row per key and seed, with `column`.
        reference: The same for the reference.
        keys: The columns that identify a case apart from the seed.
        column: The value to difference.

    Returns:
        The cases, sorted; the paired change of each case and seed, seeds in ascending order; and
        the number of cases dropped because a seed of either arm lacks them.
    """
    joined = treatment.select(*keys, "seed", column).join(
        reference.select(*keys, "seed", column),
        on=[*keys, "seed"],
        how="inner",
        suffix="_ref",
        validate="1:1",
    )
    n_seeds = joined["seed"].n_unique()
    per_case = joined.group_by(keys).agg(n=pl.len())
    complete = per_case.filter(pl.col("n") == n_seeds).select(keys)
    every_case = pl.concat([treatment.select(keys), reference.select(keys)]).unique()
    ordered = joined.join(complete, on=keys, how="semi").sort(*keys, "seed")
    difference = (ordered[column] - ordered[f"{column}_ref"]).to_numpy().reshape(-1, n_seeds)
    cases = ordered.select(keys).gather_every(n_seeds)
    return cases, difference, every_case.height - complete.height


def edge_report(
    *,
    forecasts: dict[str, pl.DataFrame],
    seed_frames: dict[str, pl.DataFrame],
    resamples: int,
    smoke: bool,
) -> dict[str, float]:
    """Print the half-hour profile and the edge excess of each forecast and of observed power.

    Args:
        forecasts: Each file's rows by name; "I" and "S" (the ten-seed exports) are required.
        seed_frames: Each seed's forecast of arms "S" and "I", from `seed_forecasts`.
        resamples: The resamples of the edge-excess contrast.
        smoke: Whether this is a smoke test, in which dropped edge cases are allowed.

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
    case_keys = ["time_series_id", "nwp_init_time", "day", "edge_end"]
    per_seed = {}
    for name in ("S", "I"):
        pieces = []
        for (seed,), frame in seed_frames[name].group_by("seed"):
            scoped = frame.filter(
                (pl.col("valid_time") - pl.col("nwp_init_time")).dt.total_minutes()
                <= e742.THREE_HOUR_UNTIL_MINUTES
            ).select(
                "time_series_id",
                "nwp_init_time",
                "valid_time",
                value=pl.col("q50").cast(pl.Float64),
            )
            seed_changes = e742.edge_changes(
                frame=scoped, by=["time_series_id", "nwp_init_time"], capacity=capacity
            )
            pieces.append(
                e742.edge_excess(
                    changes=seed_changes, by=["time_series_id", "nwp_init_time"]
                ).with_columns(seed=pl.lit(seed))
            )
        per_seed[name] = pl.concat(pieces).with_columns(excess=100 * pl.col("excess"))
    cases, difference, dropped = paired_matrix(
        treatment=per_seed["S"], reference=per_seed["I"], keys=case_keys, column="excess"
    )
    print(
        f"edge-excess contrast: {dropped:,} cases dropped because a seed of arm S or arm I lacks "
        "them",
        flush=True,
    )
    if dropped and not smoke:
        msg = f"{dropped} edge cases lack a seed of arm S or arm I"
        raise ValueError(msg)
    blocks = cases.select(block=e742.block_of(kind="14-day block"))["block"].to_numpy()
    _, sums, counts = block_sums(
        difference=difference, blocks=blocks, mask=np.ones(len(blocks), dtype=bool)
    )
    lower, upper = joint_bounds(
        parts=[(1.0, sums, counts)], level=LEVEL, resamples=resamples, resample_seeds=True
    )
    change = float(difference.mean())
    print(
        f"F (fall of the ten-seed arm S's edge excess from the ten-seed arm I's) {fall:.1f}%; "
        f"paired arm S minus arm I excess, seed by seed, {change:+.3f} [{lower:+.3f}, "
        f"{upper:+.3f}] points of capacity ({LEVEL:.3f}%, 14-day blocks and seeds, "
        f"{len(np.unique(blocks))} blocks, {difference.shape[1]} seeds, {len(cases):,} cases)  "
        "family",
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
    return {
        **means,
        "fall": fall,
        "edge_change": change,
        "edge_lower": lower,
        "edge_upper": upper,
    }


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


def contrasts(
    *, rows: pl.DataFrame, seed_losses: dict[str, pl.DataFrame], resamples: int
) -> pl.DataFrame:
    """Print and return the paired changes, arm S minus arm I seed by seed, with their intervals.

    Args:
        rows: The scored rows, with `headline`, the scope columns, and the block columns.
        seed_losses: Each seed's per-row `score` and `mae_median` of arms "S" and "I".
        resamples: The joint resamples of each interval.

    Returns:
        One row per contrast with the change, the interval, and whether it is in the family.
    """
    headline = rows.filter(pl.col("headline")).select(
        *e742.KEYS, "band", "position", "14-day block", "origin", "calendar month"
    )
    out = []
    for metric in e742.METRICS:
        cases, difference, _ = paired_matrix(
            treatment=seed_losses["S"],
            reference=seed_losses["I"],
            keys=e742.KEYS,
            column=metric,
        )
        frame = cases.join(headline, on=e742.KEYS, how="left", validate="1:1")
        if frame["band"].null_count():
            msg = "a per-seed row is not a headline row"
            raise ValueError(msg)
        missing = headline.join(cases, on=e742.KEYS, how="anti").height
        if missing:
            msg = f"{missing} headline rows lack a seed of arm S or arm I"
            raise ValueError(msg)

        def part(
            *,
            scope_mask: np.ndarray,
            blocks_kind: str,
            sign: float = 1.0,
            diff: np.ndarray = difference,
            source: pl.DataFrame = frame,
        ) -> tuple[float, np.ndarray, np.ndarray]:
            _, sums, counts = block_sums(
                difference=diff, blocks=source[blocks_kind].to_numpy(), mask=scope_mask
            )
            return sign, sums, counts

        def add(
            *,
            scope: str,
            blocks_kind: str,
            masks: list[tuple[float, np.ndarray]],
            resample_seeds: bool,
            family: bool,
            diff: np.ndarray = difference,
            metric_name: str = metric,
        ) -> None:
            parts = [part(scope_mask=m, blocks_kind=blocks_kind, sign=sign) for sign, m in masks]
            lower, upper = joint_bounds(
                parts=parts, level=LEVEL, resamples=resamples, resample_seeds=resample_seeds
            )
            change = sum(sign * float(diff[m].mean()) for sign, m in masks)
            out.append(
                {
                    "metric": metric_name,
                    "scope": scope,
                    "blocks_kind": blocks_kind,
                    "seeds_resampled": resample_seeds,
                    "rows": int(sum(m.sum() for _, m in masks)),
                    "change": change,
                    "lower": lower,
                    "upper": upper,
                    "family": family,
                }
            )

        for scope in SCOPES:
            mask = frame.with_columns(in_scope=e742.scope_condition(scope=scope))[
                "in_scope"
            ].to_numpy()
            add(
                scope=scope,
                blocks_kind="14-day block",
                masks=[(1.0, mask)],
                resample_seeds=True,
                family=True,
            )
        add(
            scope="ends minus middle",
            blocks_kind="14-day block",
            masks=[
                (1.0, (frame["position"] == "ends").to_numpy()),
                (-1.0, (frame["position"] == "middle").to_numpy()),
            ],
            resample_seeds=True,
            family=True,
        )
        if metric == "score":
            everything = np.ones(frame.height, dtype=bool)
            add(
                scope="all rows",
                blocks_kind="14-day block",
                masks=[(1.0, everything)],
                resample_seeds=False,
                family=False,
            )
            for blocks_kind in ("origin", "calendar month"):
                add(
                    scope="all rows",
                    blocks_kind=blocks_kind,
                    masks=[(1.0, everything)],
                    resample_seeds=True,
                    family=False,
                )
    exported = rows.filter(pl.col("headline"))
    blocks = exported["14-day block"].to_numpy()
    for metric in e742.METRICS:
        difference = (exported[f"{metric}_S"] - exported[f"{metric}_ref"]).to_numpy()[:, None]
        _, sums, counts = block_sums(
            difference=difference, blocks=blocks, mask=np.ones(len(blocks), dtype=bool)
        )
        lower, upper = joint_bounds(
            parts=[(1.0, sums, counts)], level=LEVEL, resamples=resamples, resample_seeds=False
        )
        out.append(
            {
                "metric": metric,
                "scope": EXPORT_SCOPE,
                "blocks_kind": "14-day block",
                "seeds_resampled": False,
                "rows": exported.height,
                "change": float(difference.mean()),
                "lower": lower,
                "upper": upper,
                "family": False,
            }
        )
    table = pl.DataFrame(out).with_columns(
        excludes_zero=(pl.col("lower") > 0) | (pl.col("upper") < 0),
    )
    print(
        f"\nPaired change, arm S minus arm I seed by seed (points of capacity; negative is "
        f"better), headline rows, each interval at {LEVEL:.3f}% (Bonferroni over {N_CONTRASTS} "
        "contrasts), resampling blocks and seeds jointly unless marked 'blocks only'; rows "
        "outside the family are sensitivity rows."
    )
    for row in table.iter_rows(named=True):
        print(
            f"{row['metric']:10s} {row['scope']:18s} {row['blocks_kind']:14s} "
            f"{'' if row['seeds_resampled'] else 'blocks only':11s} {row['rows']:>9,} rows  "
            f"{row['change']:+.4f} [{row['lower']:+.4f}, {row['upper']:+.4f}]"
            f"{'  family' if row['family'] else ''}",
            flush=True,
        )
    table.write_csv(paths.SCORE_DIR / "contrasts.csv")
    return table


def per_seed_losses(*, frame: pl.DataFrame, rows: pl.DataFrame) -> pl.DataFrame:
    """Return each seed's per-row `score` and `mae_median` on the headline rows it covers."""
    headline = rows.filter(pl.col("headline")).select(*e742.KEYS, "actual", "capacity_mw")
    joined = headline.join(frame, on=e742.KEYS, how="inner")
    losses = e742.per_row_losses(frame=joined, suffix="")
    return joined.select(*e742.KEYS, "seed").hstack(losses.select("score", "mae_median"))


def seed_scores(
    *, losses: dict[str, pl.DataFrame], reference_dirs: dict[str, Path], rows: pl.DataFrame
) -> pl.DataFrame:
    """Print each seed's daylight CRPS on the headline rows, and each seed's arm S minus arm I.

    Args:
        losses: Each seed's per-row losses of arms "S" and "I", already checked for the planned
            seeds.
        reference_dirs: Each reference's folder of per-seed fit files (I3, P, and experiment 666).
        rows: The scored rows, for the references' losses.

    Returns:
        One row per seed with `seed`, `rows`, and `change`, arm S's CRPS minus arm I's.
    """
    origins = rows.select("time_series_id", "nwp_init_time").unique()
    every = dict(losses)
    for name, folder in reference_dirs.items():
        files = sorted(folder.glob("refit=*_seed=*.parquet"))
        if not files:
            print(f"per-seed CRPS: {name} has no fit files in {folder}", flush=True)
            continue
        every[name] = per_seed_losses(frame=seed_forecasts(files=files, origins=origins), rows=rows)
    table = (
        pl.concat(
            [
                frame.group_by("seed")
                .agg(rows=pl.len(), crps=pl.col("score").mean(), nmae=pl.col("mae_median").mean())
                .with_columns(source=pl.lit(name))
                for name, frame in every.items()
            ]
        )
        .select("source", "seed", "rows", "crps", "nmae")
        .sort("source", "seed")
    )
    print("\nEach seed's daylight CRPS and normalised MAE on the headline rows it covers")
    print(table)
    table.write_csv(paths.SCORE_DIR / "seed_scores.csv")
    cases, difference, _ = paired_matrix(
        treatment=losses["S"], reference=losses["I"], keys=e742.KEYS, column="score"
    )
    seeds = sorted(losses["S"]["seed"].unique().to_list())
    paired = pl.DataFrame(
        {
            "seed": seeds,
            "rows": [len(cases)] * len(seeds),
            "change": difference.mean(axis=0).tolist(),
        }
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
        seeds_agree: Whether at least 8 of the 10 seeds' paired CRPS changes (80% of the seeds)
            share the sign of the overall change.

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
        (pl.col("metric") == "score") & (pl.col("scope") == "all rows") & pl.col("family")
    ).row(0, named=True)
    change = overall["change"]
    print("\nThe per-seed paired estimand (U decides the verdict) beside the export-level change")
    for metric in e742.METRICS:
        paired = table.filter(
            (pl.col("metric") == metric) & (pl.col("scope") == "all rows") & pl.col("family")
        ).row(0, named=True)
        exported = table.filter(
            (pl.col("metric") == metric) & (pl.col("scope") == EXPORT_SCOPE)
        ).row(0, named=True)
        disagree = np.sign(paired["change"]) != np.sign(exported["change"])
        print(
            f"{metric:10s} per-seed paired {paired['change']:+.4f} [{paired['lower']:+.4f}, "
            f"{paired['upper']:+.4f}]; export level S10 - I10 {exported['change']:+.4f} "
            f"[{exported['lower']:+.4f}, {exported['upper']:+.4f}] (14-day blocks)"
            + ("  SIGN DISAGREEMENT: audit before writing up" if disagree else ""),
            flush=True,
        )
    signs = np.sign(seeds["change"].to_numpy())
    needed = math.ceil(paths.SEED_AGREEMENT_SHARE * seeds.height)
    matching = int((signs == np.sign(change)).sum())
    agree = bool(seeds.height > 0 and change != 0 and matching >= needed)
    print(
        f"\nSeed check: overall arm S minus arm I {change:+.4f}; per seed "
        + ", ".join(f"{int(r['seed'])}: {r['change']:+.4f}" for r in seeds.iter_rows(named=True))
        + f"; {matching} of {seeds.height} seeds share the overall sign (needed {needed}): {agree}"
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
    print(
        "\nHeadline rows (valid time before 2026-07-01), by lead band; ref is the ten-seed arm I, "
        "I3 is experiment 742's three-seed arm I export"
    )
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
    parser.add_argument("--seeds", type=int, nargs="+", default=list(paths.SEEDS))
    parser.add_argument("--resamples", type=int, default=40_000)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="A smoke test: any seeds, and dropped edge cases are reported but allowed.",
    )
    args = parser.parse_args()
    if not args.smoke and sorted(args.seeds) != list(paths.SEEDS):
        parser.error(f"the full run scores seeds {paths.SEEDS}")
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    pl.Config.set_tbl_rows(100)
    pl.Config.set_tbl_cols(40)
    pl.Config.set_tbl_width_chars(220)
    arm_s = pl.read_parquet(paths.EXPORT_PATH)
    origins = arm_s.select("time_series_id", "nwp_init_time").unique()
    files = {
        "I": paths.I10_EXPORT_PATH,
        "I3": e742_paths.export_path(arm="I"),
        "P": e742_paths.export_path(arm="P"),
    }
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
    print(
        f"data folder: {paths.DATA_DIR}; seeds {args.seeds}; Bonferroni level {LEVEL:.3f}% over "
        f"{N_CONTRASTS}"
    )
    seed_frames = {
        "S": seed_forecasts(
            files=sorted(paths.FIT_DIR.glob("refit=*_seed=*.parquet")), origins=origins
        ),
        "I": seed_forecasts(files=paths.arm_i_fit_files(seeds=args.seeds), origins=origins),
    }
    for name, frame in seed_frames.items():
        check_seeds(frame=frame, name=name, seeds=args.seeds)
    forecasts = {"I": frames["I"], "S": arm_s, "I3": frames["I3"], "P": frames["P"]}
    if "e666" in frames:
        forecasts["e666"] = frames["e666"]
    edge = edge_report(
        forecasts=forecasts, seed_frames=seed_frames, resamples=args.resamples, smoke=args.smoke
    )
    input_edge_report(
        runs=arm_s["nwp_init_time"].unique().sort().to_list(),
        sites=arm_s["time_series_id"].unique().cast(pl.Int32).to_list(),
    )
    others = {"S": arm_s, "I3": frames["I3"], "P": frames["P"]}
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
    losses = {name: per_seed_losses(frame=frame, rows=rows) for name, frame in seed_frames.items()}
    del seed_frames
    table = contrasts(rows=rows, seed_losses=losses, resamples=args.resamples)
    seeds = seed_scores(
        losses=losses,
        reference_dirs={
            "I3": e742_paths.fit_dir(arm="I"),
            "P": e742_paths.fit_dir(arm="P"),
            "e666": common.FIT_DIR / "solar",
        },
        rows=rows,
    )
    decisions(table=table, edge=edge, seeds=seeds)


if __name__ == "__main__":
    main()
