# ruff: noqa: E501, PLR0912, PLR0915
"""Score arms P0, P1, P1P (and P1L, and the recalibrated P0-rc) on the development rows.

**Rows.** The scored rows are the 12:00 UTC contract rows of experiment 667's export of each seed's
native forecast (`e00667_export.contract_rows`) at the eight development refits, with valid times
before 2026-07-01 and observed (cleaned) power, in points of effective capacity. The truth, the
climatology, and the manual heuristic are those of experiment 704's scorer (`e00704_score`), with D15
and D18 before 2025-03-01 removed, and D15 and D18 never counted. The 14 scored Primaries split into
the six signed-MW and the eight MVA-only Primaries.

**Streaming.** One refit at a time: each arm's seeds are read, reduced to small sums per (Primary,
7-day block) cell (`ArmRefit`), pickled under `scores/summaries/`, and freed. Every statistic of
`e00759_stats` comes from those sums.

**Served forecasts.** A served forecast is the mean of the seeds' quantiles level by level, sorted
within the row.

**P0-rc.** For refit k, each Primary and seed has a shift and spread map fitted on P0's single-seed
forecasts and readings of earlier refits, using rows whose valid time is before refit k's cut-off
(`e00759_level.fit_map`). The first refit keeps P0's forecast.

    python e00759_score.py [--interim --refits R R | --smoke | --resamples N]

`--interim` prints the interim points of L1 and L2 of the named refits, labelled interim with no
interval, and exits with code 4 when both are above +0.05. `--smoke` reads the smoke folder and
prints row counts, finiteness, and key checks only, never a score.
"""

import argparse
import hashlib
import json
import pickle
import subprocess
import sys
import time
import traceback
from collections.abc import Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import e00667_export as x667  # ty: ignore[unresolved-import]
import e00668_score_lib as lib  # ty: ignore[unresolved-import]
import e00668_slices_primaries as s668  # ty: ignore[unresolved-import]
import e00704_score as sc  # ty: ignore[unresolved-import]
import e00759_common as paths
import e00759_level as level
import e00759_stats as st
import numpy as np
import polars as pl
from studies.eval_protocol import slices
from studies.sources import ML_EXPERIMENTS_DATA_DIR

N_PRIMARIES: Final[int] = 16
TAUS32: Final[np.ndarray] = lib.TAUS.astype(np.float32)
MIN_TRUTH_SHARE: Final[float] = 0.95
SCORED_PRIMARIES: Final[tuple[int, int]] = (6, 8)
"""The number of Primaries of the six and eight groups."""
SLICES: Final[tuple[str, ...]] = ("winter", "cold_nights", *sc.SCENARIOS)
LAST_DAY_HEADLINE: Final[float] = 10.0
"""The secondary reading covers leads up to 10 days."""
EVENTS_FIRST: Final[datetime] = datetime(2024, 11, 1, tzinfo=UTC)
TRANSFER_GRID_START: Final[datetime] = datetime(2019, 9, 1, tzinfo=UTC)
FIRST_ENS_ORIGIN: Final[datetime] = datetime(2024, 4, 1, tzinfo=UTC)
NOT_FIRST_REFIT: Final[str] = "2024-11"


def primary_labels() -> list[str]:
    """Return the 16 Primaries' labels in the fixed order that indexes every per-Primary array."""
    return sorted(sc.site_map()["label"].to_list())


def group_masks() -> dict[str, np.ndarray]:
    """Return a boolean mask over the 16 Primaries for each of `six`, `eight`, and `all`."""
    labels = primary_labels()
    six = np.array([label in paths.SIGNED_MW for label in labels])
    short = np.array([label in paths.SHORT_HISTORY for label in labels])
    eight = ~six & ~short
    assert (int(six.sum()), int(eight.sum())) == SCORED_PRIMARIES
    return {"six": six, "eight": eight, "all": six | eight}


@dataclass
class RefitRows:
    """The headline rows of one refit, and everything about them that every arm shares."""

    refit: str
    sealed: bool
    all_keys: pl.DataFrame
    """Every contract row of the refit (before the headline filter), for the alignment check."""
    keep: np.ndarray
    keys: pl.DataFrame
    y: np.ndarray
    scale: np.ndarray
    primary: np.ndarray
    """Index of each row's Primary into `primary_labels()`."""
    labels: np.ndarray
    block: np.ndarray
    n_blocks: int
    lead_days: np.ndarray
    vidx: np.ndarray
    valid_us: np.ndarray
    cutoff_us: int
    masks: dict[str, np.ndarray]
    counts: np.ndarray
    """(16, blocks): the headline rows of each cell."""
    clim: np.ndarray
    heur: np.ndarray
    n_all: int
    n_truth: int
    grid: np.ndarray
    """The cleaned power of the refit's series (MW) on the half-hourly grid of experiment 668."""
    grid_row: np.ndarray
    """Each headline row's series row in `grid`."""
    oidx: np.ndarray
    """Each headline row's origin on the grid."""
    n_short: int = 0
    dropped_half_hours: dict[str, int] = field(default_factory=dict)
    """Headline half-hours with no cleaned truth, by the backtest file's drop reason (unique series and valid time)."""


@dataclass
class ArmRefit:
    """Everything the report needs from one arm at one refit, as sums over the headline rows."""

    arm: str
    refit: str
    seeds: list[int]
    served_cell: np.ndarray
    """(16, blocks): the served forecast's CRPS summed over each cell."""
    jack_cell: np.ndarray
    """(seeds, 16, blocks): the same with each seed left out."""
    d10_served_cell: np.ndarray
    d10_jack_cell: np.ndarray
    d10_counts: np.ndarray
    counts: np.ndarray
    single_primary: np.ndarray
    """(seeds, 16): each seed's CRPS summed per Primary."""
    metrics: dict[str, np.ndarray]
    """Per `sc.row_metrics` measure, plus `bias`: the served forecast's sum per Primary, (16,)."""
    slice_crps: dict[str, np.ndarray]
    slice_rows: dict[str, np.ndarray]
    crossed_rows: int
    served_mw: pl.DataFrame | None = None
    extra: dict[str, Any] = field(default_factory=dict)


# ------------------------------------------------------------------------------ rows


def crps_rows(*, y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return each row's CRPS (twice the mean pinball loss over the 11 levels), float32."""
    d = y[:, None] - q
    return 2.0 * np.maximum(TAUS32 * d, (TAUS32 - 1.0) * d).mean(axis=1)


EARLY_REFITS: Final[tuple[str, ...]] = ("2024-11", "2024-12", "2025-01", "2025-03")
"""Refits at which the report-only Primaries D15 and D18 have no (or too few) training rows, so their
forecasts are absent or ragged. The scorer drops their rows there and nowhere else."""


KNOWN_GAPS: Final[dict[tuple[str, int], frozenset[datetime]]] = {
    ("2025-03", 16): frozenset({datetime(2025, 3, 5, 12, 30, tzinfo=UTC)}),
}
"""Valid times that P0's forecast file lacks for one scored Primary at one early refit, by `(refit,
time_series_id)`. Series 16 is D14. The forecast files of 2025-03 lack its half-hour at 2025-03-05
12:30 UTC, so the five runs from origins 2025-03-01 to 2025-03-05 hold 671 rows. Any other missing
half-hour raises."""


def assert_runs_complete(*, out: pl.DataFrame, refit: str) -> None:
    """Assert that every run holds `HALF_HOURS` rows, except for the half-hours in `KNOWN_GAPS`.

    Args:
        out: The contract rows of the refit.
        refit: The refit's month, such as `2025-03`.

    Raises:
        AssertionError: If a run lacks a half-hour that `KNOWN_GAPS` does not list for its Primary
            and refit.
    """
    per = out.group_by("time_series_id", "power_fcst_init_time").len()
    short = per.filter(pl.col("len") != x667.HALF_HOURS)
    for tid, origin in short.select("time_series_id", "power_fcst_init_time").iter_rows():
        have = set(
            out.filter(
                (pl.col("time_series_id") == tid) & (pl.col("power_fcst_init_time") == origin)
            )["valid_time"].to_list()
        )
        expected = {origin + timedelta(minutes=30 * k) for k in range(x667.HALF_HOURS)}
        missing = expected - have
        extra = have - expected
        allowed = KNOWN_GAPS.get((refit, int(tid)), frozenset())
        message = (
            f"a scored Primary's run is ragged: series {tid}, origin {origin}, missing "
            f"{sorted(missing)[:3]}, {len(missing)} in all"
        )
        assert not extra, message
        assert missing <= allowed, message


def contract_rows_scored(*, native: pl.DataFrame, refit: str) -> pl.DataFrame:
    """Return the contract rows of the 14 scored Primaries at an early refit.

    A copy of `e00667_export.contract_rows` (which asserts 16 series, each with 672 half-hours per
    run) that first drops the report-only Primaries D15 and D18, and then asserts that exactly the 14
    scored Primaries remain, each with 672 half-hours in every run.

    Args:
        native: The refit's native forecast rows.
        refit: The refit's month, which must be an early refit.

    Returns:
        The contract rows of the 14 scored Primaries.

    Raises:
        AssertionError: If `refit` is not an early refit, a scored Primary is missing, or a scored
            Primary's run does not hold 672 half-hours.
    """
    assert refit in EARLY_REFITS, f"D15 and D18 are dropped only at {EARLY_REFITS}, not at {refit}"
    site = sc.site_map()
    short_ids = site.filter(pl.col("label").is_in(paths.SHORT_HISTORY))["time_series_id"].to_list()
    assert len(short_ids) == len(paths.SHORT_HISTORY), short_ids
    scored_ids = sorted(set(site["time_series_id"].to_list()) - set(short_ids))
    kept = native.filter(~pl.col("time_series_id").cast(pl.Int64).is_in(short_ids))
    present = sorted(kept["time_series_id"].cast(pl.Int64).unique().to_list())
    assert present == scored_ids, f"scored Primaries present {present}, expected {scored_ids}"
    mean = kept
    assert (mean["power_fcst_init_time"].dt.hour() == x667.NETWORK_ORIGIN_HOUR).all()
    assert (mean["power_fcst_init_time"].dt.minute() == 0).all()
    origin = pl.col("power_fcst_init_time") + timedelta(
        hours=x667.CONTRACT_HOUR - x667.NETWORK_ORIGIN_HOUR
    )
    cap = x667.capacity_mw().select(pl.col("time_series_id").cast(pl.Int64), "capacity_mw")
    out = (
        mean.with_columns(
            contract_origin=origin, time_series_id=pl.col("time_series_id").cast(pl.Int64)
        )
        .filter(
            (pl.col("valid_time") >= pl.col("contract_origin"))
            & (pl.col("valid_time") < pl.col("contract_origin") + timedelta(days=14))
        )
        .join(cap, on="time_series_id", how="left")
        .with_columns(
            *[
                (pl.col(q).cast(pl.Float64) * pl.col("capacity_mw")).cast(pl.Float32)
                for q in x667.QCOLS
            ]
        )
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            pl.col("valid_time"),
            pl.col("contract_origin").dt.truncate("1d").alias("nwp_init_time"),
            pl.col("contract_origin").alias("power_fcst_init_time"),
            *x667.QCOLS,
        )
        .sort("time_series_id", "power_fcst_init_time", "valid_time")
    )
    assert out.schema == pl.Schema(x667.CONTRACT_SCHEMA), out.schema
    q = out.select(x667.QCOLS).to_numpy()
    assert np.isfinite(q).all(), "non-finite quantiles"
    assert (np.diff(q, axis=1) >= 0).all(), "quantiles cross"
    assert_runs_complete(out=out, refit=refit)
    keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
    assert out.height == out.unique(keys).height
    assert out["time_series_id"].n_unique() == len(scored_ids)
    return out


def contract_frame(*, native: pl.DataFrame, sealed: bool, refit: str | None = None) -> pl.DataFrame:
    """Return a seed's native forecast as contract rows in MW.

    Valid times from 2026-07-01 are dropped for a development refit. At an early refit (`refit` in
    `EARLY_REFITS`) the report-only Primaries D15 and D18 are dropped first, because their
    forecasts are absent or ragged there; every other call reads all 16 Primaries, as
    `e00667_export.contract_rows` requires.
    """
    if refit in EARLY_REFITS:
        frame = contract_rows_scored(native=native, refit=refit)
    else:
        frame = x667.contract_rows(mean=native)
    return frame if sealed else frame.filter(pl.col("valid_time") < paths.HOLDOUT)


def read_contract(*, arm: str, refit: str, seed: int) -> pl.DataFrame:
    """Read one arm's seed at a refit as contract rows in MW."""
    native = sc.read_native(path=paths.forecast_path(arm=arm, refit=refit, seed=seed))
    return contract_frame(native=native, sealed=refit in paths.SEALED_REFITS, refit=refit)


def refit_start(*, refit: str) -> datetime:
    """Return the first instant (UTC) of a refit's month."""
    year, month = (int(v) for v in refit.split("-"))
    return datetime(year, month, 1, tzinfo=UTC)


def extended_events(*, site: pl.DataFrame) -> pl.DataFrame:
    """Return experiment 704's logged and verified load-shift events, extended back to 2024-11-01.

    A copy of `e00704_score.events_all` with its first instant moved from 2025-11-01.
    """
    table = pl.read_parquet(next(s668.R.glob("00653-*/real_events_masked.parquet"))).filter(
        pl.col("start") >= s668.SCORED_FROM_653
    )
    if table["primary"].dtype == pl.String:
        label = pl.col("primary")
    else:
        label = pl.col("primary").replace_strict(
            dict(zip(site["primary"].to_list(), site["label"].to_list(), strict=True))
        )
    table = table.with_columns(
        label=label, start=pl.col("start") + s668.OFFSET_653, end=pl.col("end") + s668.OFFSET_653
    )
    first, last = s668.idx_of(EVENTS_FIRST), s668.idx_of(paths.HOLDOUT)
    logged = table.filter((pl.col("end") > first) & (pl.col("start") < last)).select(
        "label", "start", "end"
    )
    verified = pl.DataFrame(
        [
            {"label": k, "start": s668.idx_of(a), "end": s668.idx_of(b)}
            for k, (a, b) in s668.VERIFIED.items()
        ]
    )
    return pl.concat([logged, verified.cast(logged.schema)]).unique().sort("label", "start")


def dropped_by_reason(*, frame: pl.DataFrame, missing: np.ndarray) -> dict[str, int]:
    """Count the unique (series, valid time) half-hours without truth by the ground-truth file's reason.

    As `e00704_score.truth_checks` does: `substation_zero`, `absent_from_file` (no reason in the
    file), and `other_reason`.
    """
    gt = pl.read_parquet(lib.FOLDER / "ground_truth_primaries.parquet").select(
        pl.col("time_series_id").cast(pl.Int64), "valid_time", "drop_reason"
    )
    lost = (
        frame.select(pl.col("time_series_id").cast(pl.Int64), "valid_time")
        .filter(pl.Series(missing))
        .unique()
        .join(
            gt.unique(["time_series_id", "valid_time"]),
            on=["time_series_id", "valid_time"],
            how="left",
        )
    )
    reason = pl.col("drop_reason")
    counts = lost.select(
        substation_zero=(reason == "substation_zero").sum(),
        absent_from_file=reason.is_null().sum(),
        other_reason=(reason.is_not_null() & (reason != "substation_zero")).sum(),
    )
    return {k: int(v) for k, v in counts.row(0, named=True).items()}


def short_history_readout(*, refits: Sequence[str]) -> dict[str, dict[str, float]]:
    """Return the served CRPS of each arm at each report-only short-history Primary (D15 and D18).

    These Primaries are outside every contrast. Per Primary and arm, the value is the mean over the
    rows with a cleaned reading, pooled over the refits, of the CRPS of the arm's served forecast
    (points of capacity).
    """
    totals: dict[tuple[str, str], list[float]] = {}
    for refit in refits:
        frame = read_contract(arm="P0", refit=refit, seed=0)
        rows, _ = sc.build_rows(frame=frame, cut_short_history=refit not in EARLY_REFITS)
        short = np.isin(rows.label, paths.SHORT_HISTORY) & np.isfinite(rows.y)
        if not short.any():
            continue
        for arm in arms_at(refit=refit, with_p1l=False):
            seeds_q = []
            for seed in paths.seeds_of(refit=refit):
                other = read_contract(arm=arm, refit=refit, seed=seed)
                assert other.select(*x667.KEYS).equals(frame.select(*x667.KEYS)), (arm, refit, seed)
                seeds_q.append(
                    other.select(x667.QCOLS).to_numpy()[short].astype(np.float32)
                    * rows.scale[short][:, None]
                )
            q = np.stack(seeds_q)
            crps = crps_rows(y=rows.y[short].astype(np.float32), q=served_of(q=q))
            for label in sorted(set(rows.label[short].tolist())):
                use = rows.label[short] == label
                total = totals.setdefault((label, arm), [0.0, 0.0])
                total[0] += float(crps[use].sum())
                total[1] += float(use.sum())
    out: dict[str, dict[str, float]] = {}
    for (label, arm), (total, n) in sorted(totals.items()):
        out.setdefault(label, {})[arm] = total / n
    return out


def build_layout(*, refit: str) -> RefitRows:
    """Return the headline rows of one refit, from P0's seed-0 forecast and the truth."""
    sealed = refit in paths.SEALED_REFITS
    frame = read_contract(arm="P0", refit=refit, seed=0)
    rows, grid = sc.build_rows(frame=frame, cut_short_history=refit not in EARLY_REFITS)
    heuristic = sc.baseline_q(rows=rows, grid=grid)
    site = sc.site_map()
    index_of = {label: i for i, label in enumerate(primary_labels())}
    origin_day = frame["power_fcst_init_time"].dt.day().to_numpy()
    headline = np.array([label not in paths.SHORT_HISTORY for label in rows.label])
    truth = np.isfinite(rows.y) & headline
    keep = np.flatnonzero(truth)
    keys = frame.select("time_series_id", "nwp_init_time", "power_fcst_init_time", "valid_time")
    keys_h = keys[keep.tolist()]
    label = rows.label[keep]
    group = np.array([0 if lab in paths.SIGNED_MW else 1 for lab in label], dtype=np.int64)
    raw_block = (origin_day[keep] - 1) // paths.BLOCK_DAYS
    _, block = np.unique(raw_block, return_inverse=True)
    valid_local = keys_h["valid_time"].dt.convert_time_zone("Europe/London")
    winter = np.isin(valid_local.dt.month().to_numpy(), slices.WINTER_MONTHS)
    cold = sc.cold_night_mask(rows=SimpleNamespace(keys=keys_h))  # ty: ignore[invalid-argument-type]
    events = extended_events(site=site)
    scenario = sc.scenario_masks(
        rows=SimpleNamespace(label=label, vidx=rows.vidx[keep], row=rows.row[keep]),  # ty: ignore[invalid-argument-type]
        events=events,
    )
    n_blocks = int(block.max()) + 1
    primary = np.array([index_of[lab] for lab in label], dtype=np.int64)
    if not sealed:
        for g, expected in enumerate(SCORED_PRIMARIES):
            found = len(set(label[group == g].tolist()))
            assert found == expected, (refit, g, found, expected)
    counts = np.bincount(primary * n_blocks + block, minlength=N_PRIMARIES * n_blocks).reshape(
        N_PRIMARIES, n_blocks
    )
    n_short = int((~headline).sum())
    share = len(keep) / max(len(frame) - n_short, 1)
    print(
        f"rows {refit}: {len(frame):,} contract rows, {len(keep):,} with cleaned truth "
        f"({share:.1%}), {n_blocks} blocks of {paths.BLOCK_DAYS} origin days",
        flush=True,
    )
    if not sealed and refit == paths.HELD_OUT_754 and share < MIN_TRUTH_SHARE:
        msg = (
            f"the cleaned truth covers {share:.1%} of the {refit} rows, under {MIN_TRUTH_SHARE:.0%}"
        )
        raise ValueError(msg)
    missing = ~np.isfinite(rows.y) & headline
    dropped = int(missing.sum())
    reasons = dropped_by_reason(frame=frame, missing=missing)
    print(
        f"rows {refit}: {dropped:,} headline rows dropped for want of cleaned truth; unique half-hours "
        f"by drop reason {reasons}",
        flush=True,
    )
    valid_us = keys_h["valid_time"].dt.epoch("us").to_numpy().astype(np.int64)
    return RefitRows(
        refit=refit,
        sealed=sealed,
        all_keys=keys.select(*x667.KEYS),
        keep=keep,
        keys=keys_h,
        y=rows.y[keep].astype(np.float32),
        scale=rows.scale[keep].astype(np.float32),
        primary=primary,
        labels=label,
        block=block.astype(np.int64),
        n_blocks=n_blocks,
        lead_days=rows.lead_h[keep] / 24.0,
        vidx=rows.vidx[keep],
        valid_us=valid_us,
        cutoff_us=int(refit_start(refit=refit).timestamp() * 1e6),
        masks={"winter": winter, "cold_nights": cold, **scenario},
        counts=counts,
        clim=heuristic["climatology"][keep],
        heur=heuristic["heuristic"][keep],
        n_all=len(frame),
        n_truth=len(keep),
        grid=grid,
        grid_row=rows.row[keep],
        oidx=rows.oidx[keep],
        n_short=n_short,
        dropped_half_hours=reasons,
    )


def load_seeds(*, arm: str, info: RefitRows, seeds: Sequence[int]) -> tuple[np.ndarray, int]:
    """Return the arm's quantiles at the headline rows, (seeds, rows, 11) in points of capacity.

    Also returns the number of headline rows where a seed's quantiles cross by more than 1e-4
    points. Raises unless every seed's rows are exactly the layout's rows, in the same order.
    """
    out = np.empty((len(seeds), len(info.keep), 11), dtype=np.float32)
    crossed = 0
    for i, seed in enumerate(seeds):
        frame = read_contract(arm=arm, refit=info.refit, seed=seed)
        if not frame.select(*x667.KEYS).equals(info.all_keys):
            msg = f"arm {arm} seed {seed} at {info.refit}: rows differ from the layout's"
            raise ValueError(msg)
        q = frame.select(x667.QCOLS).to_numpy()[info.keep].astype(np.float32)
        q *= info.scale[:, None]
        if not np.isfinite(q).all():
            msg = f"arm {arm} seed {seed} at {info.refit}: non-finite quantiles"
            raise ValueError(msg)
        crossed += int((np.diff(q, axis=1) < -1e-4).any(axis=1).sum())
        out[i] = q
    return out, crossed


# ------------------------------------------------------------------------------ summaries


def served_of(*, q: np.ndarray) -> np.ndarray:
    """Return the mean of the seeds' quantiles, sorted within the row."""
    return np.sort(q.mean(axis=0, dtype=np.float32), axis=1)


def cell_sums(*, values: np.ndarray, info: RefitRows, mask: np.ndarray | None = None) -> np.ndarray:
    """Return the sum of `values` over the rows (in `mask`) of each (Primary, block) cell."""
    cell = info.primary * info.n_blocks + info.block
    if mask is not None:
        cell, values = cell[mask], values[mask]
    return np.bincount(cell, weights=values, minlength=N_PRIMARIES * info.n_blocks).reshape(
        N_PRIMARIES, info.n_blocks
    )


def primary_sums(
    *, values: np.ndarray, info: RefitRows, mask: np.ndarray | None = None
) -> np.ndarray:
    """Return the sum of `values` over the rows (in `mask`) of each Primary, shape (16,)."""
    primary = info.primary if mask is None else info.primary[mask]
    values = values if mask is None else values[mask]
    return np.bincount(primary, weights=values, minlength=N_PRIMARIES)


def summarise(
    *, arm: str, info: RefitRows, q: np.ndarray, seeds: Sequence[int], crossed: int
) -> ArmRefit:
    """Reduce one arm's seeds at one refit to small sums (see `ArmRefit`)."""
    n_seeds = q.shape[0]
    y = info.y
    within = info.lead_days <= LAST_DAY_HEADLINE
    served = served_of(q=q)
    served_crps = crps_rows(y=y, q=served).astype(np.float64)
    total = q.sum(axis=0, dtype=np.float32)
    jack_crps = [
        crps_rows(y=y, q=np.sort((total - q[s]) / (n_seeds - 1), axis=1)).astype(np.float64)
        for s in range(n_seeds)
    ]
    single = np.stack(
        [
            primary_sums(values=crps_rows(y=y, q=q[s]).astype(np.float64), info=info)
            for s in range(n_seeds)
        ]
    )
    measures = sc.row_metrics(y=y.astype(np.float64), q=served.astype(np.float64))
    metrics = {
        name: primary_sums(values=v.astype(np.float64), info=info) for name, v in measures.items()
    }
    metrics["bias"] = primary_sums(values=(served[:, 5] - y).astype(np.float64), info=info)
    served_mw = None
    signed = np.isin(info.labels, paths.SIGNED_MW)
    if signed.any():
        frame = info.keys.select("time_series_id", "power_fcst_init_time", "valid_time")[
            np.flatnonzero(signed).tolist()
        ]
        scale = info.scale[signed].astype(np.float64)
        served_mw = frame.with_columns(
            *[
                pl.Series(name, served[signed, i].astype(np.float64) / scale)
                for i, name in enumerate(x667.QCOLS)
            ]
        )
    return ArmRefit(
        arm=arm,
        refit=info.refit,
        seeds=list(seeds),
        served_cell=cell_sums(values=served_crps, info=info),
        jack_cell=np.stack([cell_sums(values=j, info=info) for j in jack_crps]),
        d10_served_cell=cell_sums(values=served_crps, info=info, mask=within),
        d10_jack_cell=np.stack([cell_sums(values=j, info=info, mask=within) for j in jack_crps]),
        d10_counts=cell_sums(values=np.ones(len(y)), info=info, mask=within),
        counts=info.counts.astype(np.float64),
        single_primary=single,
        metrics=metrics,
        slice_crps={
            name: primary_sums(values=served_crps, info=info, mask=info.masks[name])
            for name in SLICES
        },
        slice_rows={
            name: primary_sums(values=np.ones(len(y)), info=info, mask=info.masks[name])
            for name in SLICES
        },
        crossed_rows=crossed,
        served_mw=served_mw,
    )


def summary_path(*, arm: str, refit: str) -> Path:
    """Return where an arm-refit summary is pickled."""
    return paths.SUMMARY_DIR / f"{arm}_{refit}.pkl"


class _SummaryUnpickler(pickle.Unpickler):
    """Resolve classes pickled while this file ran as `__main__` to this module's classes."""

    def find_class(self, module: str, name: str) -> Any:
        """Return the class, mapping the `__main__` module to this module."""
        if module == "__main__":
            return getattr(sys.modules[__name__], name)
        return super().find_class(module, name)


def save_summary(*, part: ArmRefit) -> None:
    """Pickle an arm-refit summary atomically."""
    target = summary_path(arm=part.arm, refit=part.refit)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    with tmp.open("wb") as handle:
        pickle.dump(part, handle)
    tmp.rename(target)


def load_parts(*, arm: str, refits: Sequence[str]) -> list[ArmRefit]:
    """Load an arm's pickled summaries at the refits."""
    out = []
    for refit in refits:
        with summary_path(arm=arm, refit=refit).open("rb") as handle:
            out.append(_SummaryUnpickler(handle).load())
    return out


def reference_sums(*, info: RefitRows, which: str) -> dict[str, np.ndarray]:
    """Return a baseline's per-Primary sums of CRPS and absolute error of the median."""
    q = (info.clim if which == "climatology" else info.heur).astype(np.float64)
    good = np.isfinite(q).all(axis=1)
    measures = sc.row_metrics(y=info.y.astype(np.float64)[good], q=q[good])
    sub = SimpleNamespace(primary=info.primary[good])
    return {
        "rows": np.bincount(sub.primary, minlength=N_PRIMARIES).astype(np.float64),
        "crps": np.bincount(
            sub.primary, weights=measures["crps"].astype(np.float64), minlength=N_PRIMARIES
        ),
        "mae": np.bincount(
            sub.primary, weights=measures["mae"].astype(np.float64), minlength=N_PRIMARIES
        ),
    }


# ------------------------------------------------------------------------------ P0-rc


@dataclass
class RcTable:
    """P0's single-seed rows of one refit that the recalibration map of a later refit may read."""

    refit: str
    primary: np.ndarray
    valid_us: np.ndarray
    y: np.ndarray
    q: np.ndarray
    """(seeds, rows, 3): q05, q50, q95 in points."""


def rc_table(*, info: RefitRows, q: np.ndarray) -> RcTable:
    """Return the compact table of P0's single-seed forecasts at one refit."""
    return RcTable(
        refit=info.refit,
        primary=info.primary.astype(np.int8),
        valid_us=info.valid_us,
        y=info.y,
        q=q[:, :, [1, 5, 9]].copy(),
    )


def recalibrate(*, info: RefitRows, q: np.ndarray, history: list[RcTable]) -> np.ndarray:
    """Return P0's single-seed forecasts with the shift and spread map of earlier refits applied.

    With no earlier row the forecast is returned unchanged.
    """
    out = q.copy()
    if not history:
        return out
    for p in range(N_PRIMARIES):
        rows = np.flatnonzero(info.primary == p)
        if len(rows) == 0:
            continue
        for s in range(q.shape[0]):
            parts = []
            for table in history:
                use = (table.primary == p) & (table.valid_us < info.cutoff_us)
                parts.append((table.y[use], table.q[s][use]))
            y = np.concatenate([a for a, _ in parts])
            band = np.concatenate([b for _, b in parts]) if y.size else np.zeros((0, 3))
            shift, spread = level.fit_map(y=y, q05=band[:, 0], q50=band[:, 1], q95=band[:, 2])
            out[s, rows] = level.apply_map(q=q[s, rows], shift=shift, spread=spread)
    return out


# ------------------------------------------------------------------------------ streaming


def arms_at(*, refit: str, with_p1l: bool = True) -> list[str]:
    """Return the arms that are scored at a refit."""
    arms = ["P0", "P1", "P1P"]
    if with_p1l and refit in paths.REUSED_REFITS and _p1l_present(refit=refit):
        arms.append("P1L")
    return arms


def _p1l_present(*, refit: str) -> bool:
    return all(
        paths.fit_path(arm="P1L", refit=refit, seed=s).exists() for s in paths.seeds_of(refit=refit)
    )


def process_refit(*, refit: str, history: list[RcTable], rc: bool = True) -> RefitRows:
    """Summarise every arm at a refit, pickle the summaries, and extend the P0-rc history."""
    info = build_layout(refit=refit)
    seeds = list(paths.seeds_of(refit=refit))
    for arm in arms_at(refit=refit):
        q, crossed = load_seeds(arm=arm, info=info, seeds=seeds)
        save_summary(part=summarise(arm=arm, info=info, q=q, seeds=seeds, crossed=crossed))
        if arm == "P0" and rc:
            q_rc = recalibrate(info=info, q=q, history=history)
            save_summary(part=summarise(arm="P0rc", info=info, q=q_rc, seeds=seeds, crossed=0))
            history.append(rc_table(info=info, q=q))
        print(f"summarised {arm} at {refit}", flush=True)
    refs = {which: reference_sums(info=info, which=which) for which in ("climatology", "heuristic")}
    with (paths.SUMMARY_DIR / f"reference_{refit}.pkl").open("wb") as handle:
        pickle.dump(refs, handle)
    return info


# ------------------------------------------------------------------------------ contrasts


def contrast_input(
    *, a: list[ArmRefit], b: list[ArmRefit], mask: np.ndarray, d10: bool = False
) -> st.ContrastInput:
    """Return the `ContrastInput` of arm `a` minus arm `b` over the Primaries in `mask`."""
    totals, counts, jack, block_totals, block_counts = [], [], [], [], []
    for pa, pb in zip(a, b, strict=True):
        assert pa.refit == pb.refit, (pa.refit, pb.refit)
        served = (
            (pa.d10_served_cell - pb.d10_served_cell) if d10 else (pa.served_cell - pb.served_cell)
        )
        jacks = (pa.d10_jack_cell - pb.d10_jack_cell) if d10 else (pa.jack_cell - pb.jack_cell)
        cnt = pa.d10_counts if d10 else pa.counts
        totals.append(float(served[mask].sum()))
        counts.append(float(cnt[mask].sum()))
        jack.append(jacks[:, mask, :].sum(axis=(1, 2)))
        block_totals.append(served[mask].sum(axis=0))
        block_counts.append(cnt[mask].sum(axis=0))
    return st.ContrastInput(
        totals=np.array(totals),
        counts=np.array(counts),
        jack=np.stack(jack),
        block_totals=block_totals,
        block_counts=block_counts,
    )


def pooled_metric(*, parts: list[ArmRefit], name: str, mask: np.ndarray) -> float:
    """Return the mean over rows of a per-Primary metric sum, pooled over refits and the mask."""
    num = sum(float(p.metrics[name][mask].sum()) for p in parts)
    rows = sum(float(p.counts[mask].sum()) for p in parts)
    return num / rows


def served_crps(*, parts: list[ArmRefit], mask: np.ndarray) -> float:
    """Return the pooled served CRPS of an arm over the mask."""
    return sum(float(p.served_cell[mask].sum()) for p in parts) / sum(
        float(p.counts[mask].sum()) for p in parts
    )


def mean_width_of(*, parts: list[ArmRefit], mask: np.ndarray) -> float:
    """Return the arm's mean q05-to-q95 width over the mask (points of capacity)."""
    return pooled_metric(parts=parts, name="width", mask=mask)


def contrast_line(*, name: str, result: dict[str, float]) -> str:
    """Return one printed line of a counted or reported contrast."""
    line = (
        f"{name}: point {result['point']:+.4f}, 98.33% interval [{result['lower']:+.4f}, "
        f"{result['upper']:+.4f}] (half {result['half']:.4f}; se month {result['se_month']:.4f}, "
        f"seed variance {result['var_seed']:.2e})"
    )
    if "lower_block" in result:
        line += f"; 7-day blocks [{result['lower_block']:+.4f}, {result['upper_block']:+.4f}]"
    line += f"; non-deciding, inflated [{result['lower_inflated']:+.4f}, {result['upper_inflated']:+.4f}]"
    return line


def read_histories(*, arm: str, refits: Sequence[str]) -> dict[str, float]:
    """Return the mean training-minus-validation loss gap at the kept epoch, per stage."""
    out: dict[str, float] = {}
    for stage in ("step2", "ft"):
        gaps = []
        for refit in refits:
            for seed in paths.seeds_of(refit=refit):
                path = paths.history_path(arm=arm, stage=stage, refit=refit, seed=seed)
                if not path.exists():
                    continue
                body = json.loads(path.read_text())
                kept = next(r for r in body["records"] if r["kept"])
                gaps.append(kept["train_loss"] - kept["val_nll"])
        if gaps:
            out[stage] = float(np.mean(gaps))
    return out


def transfer_slice_rows(*, infos: Sequence[RefitRows]) -> int:
    """Return the scored rows inside experiment 101's 66 logged transfers, and assert it is 0.

    The transfers' onsets and ends are half-hour indices from 2019-09-01. Every scored valid time
    is on or after the first ENS origin, so a transfer that ends before it holds no scored row.
    """
    folder = next(ML_EXPERIMENTS_DATA_DIR.glob("00101-*"))
    table = pl.read_parquet(folder / "events_real.parquet")
    last_end = TRANSFER_GRID_START + timedelta(minutes=30 * int(table["end"].max()))  # ty: ignore[invalid-argument-type]
    assert last_end < FIRST_ENS_ORIGIN, (last_end, FIRST_ENS_ORIGIN)
    first_valid = min(int(i.valid_us.min()) for i in infos)
    assert first_valid >= int(FIRST_ENS_ORIGIN.timestamp() * 1e6), first_valid
    print(
        f"transfers: {table.height} logged, the last ends {last_end:%Y-%m-%d}, before the first "
        f"ENS origin {FIRST_ENS_ORIGIN:%Y-%m-%d}: 0 scored rows inside one",
        flush=True,
    )
    return 0


def curtailment(*, parts_by_arm: dict[str, list[ArmRefit]]) -> pl.DataFrame:
    """Return experiment 704's avoidable curtailment cost of each arm's served forecast at the six."""
    frames = {}
    for arm, parts in parts_by_arm.items():
        pieces = [p.served_mw for p in parts if p.served_mw is not None]
        frames[arm] = pl.concat(pieces)
    first = next(iter(frames.values()))
    site = sc.site_map()
    label_of = dict(zip(site["time_series_id"].to_list(), site["label"].to_list(), strict=True))
    labels = np.array([label_of[int(t)] for t in first["time_series_id"].to_list()], dtype=object)
    return sc.curtailment_costs(
        spec=None,  # ty: ignore[invalid-argument-type]
        frames=frames,
        rows=SimpleNamespace(label=labels),  # ty: ignore[invalid-argument-type]
        ok=np.ones(len(labels), dtype=bool),
    )


# ------------------------------------------------------------------------------ report


class Report:
    """Prints lines and keeps them for `report_dev.txt`; a smoke run suppresses the numbers."""

    def __init__(self, *, smoke: bool) -> None:
        """Create a report; with `smoke`, lines are not printed."""
        self.smoke = smoke
        self.lines: list[str] = []

    def line(self, text: str = "") -> None:
        """Print and keep one line."""
        if self.smoke:
            return
        print(text, flush=True)
        self.lines.append(text)


def development_report(
    *, refits: Sequence[str], infos: Sequence[RefitRows], resamples: int
) -> dict:
    """Print the development report and return the verdict record."""
    report = Report(smoke=False)
    groups = group_masks()
    labels = primary_labels()
    arms = {arm: load_parts(arm=arm, refits=refits) for arm in ("P0", "P1", "P1P", "P0rc")}
    reused = [r for r in refits if r in paths.REUSED_REFITS]
    p1l = (
        load_parts(arm="P1L", refits=reused)
        if reused and all(summary_path(arm="P1L", refit=r).exists() for r in reused)
        else None
    )
    draws = st.month_block_draws(n_refits=len(refits), resamples=resamples)
    report.line("Development report: experiment 759 (P0, P1, P1P on the eight development refits)")
    report.line(f"refits {list(refits)}; valid times before {paths.HOLDOUT:%Y-%m-%d}; seeds 0 to 9")
    dropped = {i.refit: i.n_all - i.n_short - i.n_truth for i in infos}
    report.line(f"contract rows without cleaned truth, per refit: {dropped}")
    report.line(
        "dropped headline half-hours by reason, per refit: "
        f"{ {i.refit: i.dropped_half_hours for i in infos} }"
    )
    report.line(
        "Drop-reason counts at refits before 2025-11 put every missing half-hour under "
        "absent_from_file, because ground_truth_primaries.parquet starts in 2025-11."
    )
    report.line()
    # counted contrasts
    counted = {
        "L1": ("P1", "P0", "six"),
        "L2": ("P1", "P0", "eight"),
        "L3": ("P1", "P1P", "all"),
    }
    results: dict[str, dict[str, float]] = {}
    report.line(
        "Counted contrasts (11-level CRPS, points of capacity; negative favours the first arm)"
    )
    for name, (a, b, group) in counted.items():
        inp = contrast_input(a=arms[a], b=arms[b], mask=groups[group])
        results[name] = st.paired_contrast(inp=inp, draws=draws)
        report.line(
            contrast_line(
                name=f"{name} ({a} minus {b}, {paths.GROUP_TITLES[group]})", result=results[name]
            )
        )
        d10 = st.paired_contrast(
            inp=contrast_input(a=arms[a], b=arms[b], mask=groups[group], d10=True),
            draws=draws,
            with_blocks=False,
        )
        report.line(
            f"    days 1 to 10 only: point {d10['point']:+.4f} [{d10['lower']:+.4f}, {d10['upper']:+.4f}]"
        )
    report.line()
    # per-Primary contrasts with Holm intervals
    scored = np.flatnonzero(groups["all"])
    per_points, per_se = [], []
    for p in scored:
        mask = np.zeros(N_PRIMARIES, dtype=bool)
        mask[p] = True
        r = st.paired_contrast(
            inp=contrast_input(a=arms["P1"], b=arms["P0"], mask=mask),
            draws=draws,
            with_blocks=False,
        )
        per_points.append(r["point"])
        per_se.append(float(np.sqrt(r["se_month"] ** 2 + r["var_seed"])))
    holm = st.holm_intervals(points=per_points, standard_errors=per_se)
    report.line("Per-Primary P1 minus P0, Holm-adjusted 95% intervals")
    for p, point, h in zip(scored, per_points, holm, strict=True):
        report.line(
            f"  {labels[p]}: {point:+.4f} [{h['lower']:+.4f}, {h['upper']:+.4f}], adjusted p {h['p_holm']:.3f}"
            + ("  (above the plan's +0.15)" if point > paths.PRIMARY_HARM else "")
            + ("  (above the protocol's +0.05)" if point > paths.PROTOCOL_PRIMARY_HARM else "")
        )
    max_point = float(max(per_points))
    report.line()
    # noise check
    all_mask = groups["all"]
    widths = {
        arm: mean_width_of(parts=arms[arm], mask=all_mask) for arm in ("P0", "P1", "P1P", "P0rc")
    }
    if p1l is not None:
        widths["P1L"] = mean_width_of(parts=p1l, mask=all_mask)
    noise = st.noise_check(width_p1p=widths["P1P"], width_p1=widths["P1"])
    report.line(
        "Noise check: mean q05-to-q95 width, "
        + ", ".join(f"{a} {w:.3f}" for a, w in widths.items())
        + f"; P1P minus P1 {noise['difference']:+.3f} (limit {paths.NOISE_WIDTH_LIMIT})"
    )
    if noise["confounded"]:
        report.line("L3 confounded by target noise")
    report.line()
    # reported contrasts
    reported = {}
    report.line("Reported contrasts (no verdict role)")
    for name, a, b, only in (
        ("P1 - P0rc", "P1", "P0rc", None),
        ("P0rc - P0", "P0rc", "P0", None),
        ("P1P - P0", "P1P", "P0", None),
    ):
        for trimmed in (False, True):
            use = [i for i, r in enumerate(refits) if not (trimmed and r == NOT_FIRST_REFIT)]
            sub_draws = st.month_block_draws(n_refits=len(use), resamples=resamples)
            for group in ("six", "eight"):
                inp = contrast_input(
                    a=[arms[a][i] for i in use], b=[arms[b][i] for i in use], mask=groups[group]
                )
                key = f"{name} {group}{' without 2024-11' if trimmed else ''}"
                reported[key] = st.paired_contrast(inp=inp, draws=sub_draws, with_blocks=False)
                report.line(contrast_line(name=key, result=reported[key]))
        _ = only
    if p1l is not None:
        sub_draws = st.month_block_draws(n_refits=len(reused), resamples=resamples)
        by_refit = {arm: [p for p in arms[arm] if p.refit in reused] for arm in ("P0", "P1")}
        for name, a, b in (("P1L - P0", p1l, by_refit["P0"]), ("P1 - P1L", by_refit["P1"], p1l)):
            for group in ("six", "eight"):
                key = f"{name} {group} (4 reused refits)"
                reported[key] = st.paired_contrast(
                    inp=contrast_input(a=a, b=b, mask=groups[group]),
                    draws=sub_draws,
                    with_blocks=False,
                )
                report.line(contrast_line(name=key, result=reported[key]))
    report.line()
    # descriptive readings of each arm
    report.line("Descriptive readings of the 10-seed served forecasts (pooled over refits)")
    readings: dict[str, dict[str, float]] = {}
    named = {**arms, **({"P1L": p1l} if p1l is not None else {})}
    for arm, parts in named.items():
        for group in ("six", "eight"):
            mask = groups[group]
            row = {
                "crps": served_crps(parts=parts, mask=mask),
                "nmae": pooled_metric(parts=parts, name="mae", mask=mask),
                "bias_of_median": pooled_metric(parts=parts, name="bias", mask=mask),
                "band_coverage_90": pooled_metric(parts=parts, name="band_cov", mask=mask),
                "width": pooled_metric(parts=parts, name="width", mask=mask),
                "median_minus_mean": pooled_metric(parts=parts, name="mmm", mask=mask),
            }
            for tail in sc.TAILS:
                row[f"pin_{tail}"] = pooled_metric(parts=parts, name=f"pin_{tail}", mask=mask)
                row[f"cov_{tail}"] = pooled_metric(parts=parts, name=f"cov_{tail}", mask=mask)
            for name in SLICES:
                rows = sum(float(p.slice_rows[name][mask].sum()) for p in parts)
                total = sum(float(p.slice_crps[name][mask].sum()) for p in parts)
                row[f"slice_{name}"] = total / rows if rows else float("nan")
            readings[f"{arm} {group}"] = row
            report.line(f"  {arm} {group}: " + ", ".join(f"{k} {v:.4f}" for k, v in row.items()))
    refs = {
        r: pickle.loads((paths.SUMMARY_DIR / f"reference_{r}.pkl").read_bytes()) for r in refits
    }
    for which in ("climatology", "heuristic"):
        for group in ("six", "eight"):
            mask = groups[group]
            crps = sum(float(refs[r][which]["crps"][mask].sum()) for r in refits)
            rows = sum(float(refs[r][which]["rows"][mask].sum()) for r in refits)
            report.line(f"  {which} {group}: CRPS {crps / rows:.4f} over {int(rows):,} rows")
    report.line()
    gaps = {arm: read_histories(arm=arm, refits=refits) for arm in ("P0", "P1", "P1P", "P1L")}
    report.line(f"Training minus validation loss at the kept epoch (mean over runs): {gaps}")
    primary_mmm = {labels[p]: float(arms["P0"][0].metrics["mmm"][p]) for p in scored}
    _ = primary_mmm
    transfer_slice_rows(infos=infos)
    short_history = short_history_readout(refits=refits)
    report.line(
        f"Report-only short-history Primaries, served CRPS by arm (outside every contrast): {short_history}"
    )
    try:
        costs = curtailment(parts_by_arm={a: arms[a] for a in ("P0", "P1", "P1P")})
        report.line(f"Avoidable curtailment cost at the six (served forecast):\n{costs}")
    except Exception as error:  # noqa: BLE001 - a missing cost input must not hide the verdict
        report.line(f"curtailment cost not computed: {type(error).__name__}: {error}")
    report.line()
    # verdict
    l1, l2, l3 = (
        st.Interval(results[k]["point"], results[k]["lower"], results[k]["upper"])
        for k in ("L1", "L2", "L3")
    )
    verdicts = {}
    gate_failed, futility = st.read_blockers()
    for s1 in (-1.0, 1.0):
        for s2 in (-1.0, 1.0):
            row, label = st.verdict_row(
                l1=l1, l2=l2, l3=l3, confounded=bool(noise["confounded"]), sealed_l1=s1,
                sealed_l2=s2, max_primary_point=max_point,
                gate_failed=gate_failed, futility=futility,
            )  # fmt: skip
            verdicts[
                f"sealed L1 {'below' if s1 < 0 else 'at or above'} 0, "
                f"sealed L2 {'below' if s2 < 0 else 'at or above'} 0"
            ] = {"row": row, "label": label}
    report.line(
        "Development verdict: rows 5 to 9 are pending the sealed block; the row that applies per sealed sign"
    )
    for key, value in verdicts.items():
        report.line(f"  {key}: row {value['row']}, {value['label']}")
    record = {
        "refits": list(refits),
        "counted": results,
        "per_primary": {
            labels[p]: {"point": pt, **h} for p, pt, h in zip(scored, per_points, holm, strict=True)
        },
        "max_primary_point": max_point,
        "noise_check": noise,
        "widths": widths,
        "reported": reported,
        "readings": readings,
        "short_history": short_history,
        "verdict_by_sealed_sign": verdicts,
        "code_sha256": paths.code_sha256(),
        "scorer_sha256": {
            name: hashlib.sha256((paths.HERE / name).read_bytes()).hexdigest()
            for name in ("e00759_score.py", "e00759_stats.py")
        },
        "gate_failed": gate_failed,
        "futility": futility,
    }
    refuse_overwrite()
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    for target, text in (
        (paths.DEV_VERDICT, json.dumps(record, indent=2, sort_keys=True)),
        (paths.DEV_REPORT, "\n".join(report.lines) + "\n"),
    ):
        tmp = target.with_suffix(target.suffix + ".tmp")
        tmp.write_text(text)
        tmp.rename(target)
    return record


def refuse_overwrite() -> None:
    """Exit with a message when the development verdict exists or the sealed marker has been written.

    The development verdict is committed before the sealed block is scored, so the scorer never
    rewrites it.
    """
    if paths.SEALED_MARKER.exists():
        print(
            f"development scorer refused: {paths.SEALED_MARKER} exists", file=sys.stderr, flush=True
        )
        sys.exit(paths.EXIT_SEALED)
    if paths.DEV_VERDICT.exists():
        print(
            f"development scorer refused: {paths.DEV_VERDICT} exists", file=sys.stderr, flush=True
        )
        sys.exit(paths.EXIT_FAILED)


def interim(*, refits: Sequence[str]) -> int:
    """Print the interim points of L1 and L2 at the named refits and return the futility exit code.

    The return value is `EXIT_FUTILITY` when both points are above `FUTILITY`, and 0 otherwise.
    """
    history: list[RcTable] = []
    for refit in refits:
        process_refit(refit=refit, history=history, rc=False)
    groups = group_masks()
    points = {}
    for name, group in (("L1", "six"), ("L2", "eight")):
        inp = contrast_input(
            a=load_parts(arm="P1", refits=refits),
            b=load_parts(arm="P0", refits=refits),
            mask=groups[group],
        )
        points[name] = float(inp.totals.sum() / inp.counts.sum())
        print(
            f"interim {name} (P1 minus P0, {paths.GROUP_TITLES[group]}): {points[name]:+.4f} (no interval)",
            flush=True,
        )
    fired = all(v > paths.FUTILITY for v in points.values())
    head = subprocess.run(
        ["git", "-C", str(paths.HERE), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    ).stdout.strip()
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    (paths.SCORE_DIR / "interim.json").write_text(
        json.dumps(
            {
                "refits": list(refits),
                "L1": points["L1"],
                "L2": points["L2"],
                "threshold": paths.FUTILITY,
                "fired": fired,
                "time_utc": paths.stamp(time.time()),
                "git_head": head,
            },
            indent=2,
        )
    )
    if fired:
        print(
            f"futility: both interim points are above +{paths.FUTILITY}; the verdict is `not supported`",
            flush=True,
        )
        return paths.EXIT_FUTILITY
    return 0


def smoke_check() -> None:
    """Read the smoke folder's forecast files and print row counts, finiteness, and key checks only."""
    seen = 0
    reference: dict[tuple[str, int], pl.DataFrame] = {}
    for arm in paths.ARMS:
        for refit in (*paths.DEV_REFITS, *paths.SEALED_REFITS):
            for seed in range(3):
                path = paths.fit_path(arm=arm, refit=refit, seed=seed)
                if not path.exists():
                    continue
                native = sc.read_native(path=path)
                finite = bool(np.isfinite(native.select(x667.QCOLS).to_numpy()).all())
                print(
                    f"smoke: {arm} {refit} s{seed}: {native.height:,} rows, finite {finite}",
                    flush=True,
                )
                assert finite, path
                keys = native.select(*x667.KEYS)
                other = reference.setdefault((refit, seed), keys)
                if not other.equals(keys):
                    msg = f"keys of {arm} at {refit} s{seed} differ from the first arm's"
                    raise AssertionError(msg)
                seen += 1
    assert seen > 0, "the smoke folder holds no forecast file"
    print(
        f"smoke: {seen} forecast files read; keys equal across arms; no score printed", flush=True
    )


def main() -> None:
    """Parse arguments and run the development scorer, the interim check, or the smoke check."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--interim", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--refits", nargs="+", default=list(paths.DEV_REFITS))
    parser.add_argument("--resamples", type=int, default=paths.RESAMPLES)
    args = parser.parse_args()
    paths.check_imports(attributes=paths.ATTRIBUTES_FROM_EARLIER_EXPERIMENTS)
    try:
        if args.smoke:
            smoke_check()
            return
        if args.interim:
            sys.exit(interim(refits=args.refits))
        refuse_overwrite()
        history: list[RcTable] = []
        infos = [process_refit(refit=r, history=history) for r in paths.DEV_REFITS]
        development_report(refits=paths.DEV_REFITS, infos=infos, resamples=args.resamples)
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        paths.record_failure(label="score", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)


if __name__ == "__main__":
    main()
