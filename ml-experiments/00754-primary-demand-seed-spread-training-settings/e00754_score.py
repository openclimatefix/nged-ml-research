"""Score arms C, CD, LQ (and descriptive arm PF), print the report, and apply the plan's rule.

**Rows.** The scored rows are the 12:00 UTC contract rows of experiment 667's export of each seed's
native forecast (`e00667_export.contract_rows`), at the four held-in refits 2025-11, 2026-02,
2026-04, and 2026-06 with valid times before 2026-07-01 and observed (cleaned) power, in points of
effective capacity, read separately for the six signed-MW and the eight MVA-only Primaries. The
2026-08 refit is a held-out readout: its valid times (2026-08-01 to 2026-09-14) are kept by this
script's own loader, because experiment 704's `load_arm` drops every valid time from 2026-07-01.
The truth, the climatology, and the manual heuristic are those of experiment 704's scorer
(`e00704_score.build_rows` and `baseline_q`).

**Streaming.** One arm and one refit at a time: the arm's seeds are read, summarised into small
per-block sums (`ArmRefit`), pickled under `scores/summaries/`, and freed. The decision statistics
then come from the sums alone (`e00754_stats`).

**Served forecasts.** A served forecast is the mean of its seeds' quantiles, level by level, sorted
within the row (the point estimates sort; the 1,000 resampled draws skip the sort, because the mean
of sorted vectors is sorted up to float32 rounding, which moves a pinball loss by under 1e-6).

**The decision statistics** (candidate arms CD and LQ against arm C, per group) are R, d, and D20,
defined in `e00754_stats`; intervals are bias-corrected and accelerated, two-sided at 98.75% on
the four held-in refits, and at 95% on the 2026-08 refit (held-out, deciding nothing).

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    . ml-experiments/00524*/env.sh
    python e00754_score.py [--smoke] [--refits ...] [--seeds N] [--resamples N]
"""

import argparse
import json
import pickle
import sys
import traceback
from collections.abc import Sequence
from dataclasses import dataclass, field
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Final

import e00667_export as x667  # ty: ignore[import-not-found]
import e00668_score_lib as lib  # ty: ignore[import-not-found]
import e00704_score as sc  # ty: ignore[import-not-found]
import e00754_common as paths
import e00754_stats as st
import e00754_steps as steps
import numpy as np
import polars as pl
from studies.eval_protocol import slices

IMPORTED_ATTRIBUTES: Final[tuple[tuple[str, str], ...]] = (
    ("e00667_export", "contract_rows"),
    ("e00667_export", "seed_mean"),
    ("e00667_export", "QCOLS"),
    ("e00667_export", "KEYS"),
    ("e00668_score_lib", "TAUS"),
    ("e00704_score", "build_rows"),
    ("e00704_score", "read_native"),
    ("e00704_score", "row_metrics"),
    ("e00704_score", "baseline_q"),
    ("e00704_score", "site_map"),
    ("e00704_score", "cold_night_mask"),
    ("e00704_score", "curtailment_costs"),
    ("e00704_score", "spec_of"),
    ("e00704_score", "SIGNED_MW"),
    ("e00754_steps", "knot_minute_sums"),
    ("e00754_steps", "pool_sums"),
    ("e00754_steps", "excess"),
)
SUMMARY_DIR: Final = paths.SCORE_DIR / "summaries"
BAND_EDGES_DAYS: Final[tuple[float, ...]] = (0.0, 1.0, 3.0, 7.0, 10.0, 14.0001)
BAND_NAMES: Final[tuple[str, ...]] = ("0-1 d", "1-3 d", "3-7 d", "7-10 d", "10-14 d")
EXPECTED_SUBSETS: Final[dict[int, int]] = {3: 200, 5: 200, 10: 50}
"""Random seed subsets per size for the expected CRPS of an n-seed served forecast."""
DRAW_CHUNK: Final[int] = 25
TAILS: Final[tuple[str, ...]] = ("q01", "q05", "q95", "q99")
TAUS32: Final[np.ndarray] = lib.TAUS.astype(np.float32)
MIN_TRUTH_SHARE: Final[float] = 0.95
HEADLINE_PRIMARIES: Final[tuple[int, int]] = (6, 8)
"""The number of Primaries in the six and eight groups of the headline rows."""
STEP_SEED_COLUMNS: Final[int] = 20
"""The most single seeds whose own step statistic is measured (the mean over single seeds)."""


# ------------------------------------------------------------------------------ data classes


@dataclass
class RefitRows:
    """The headline rows of one refit, and everything about them that every arm shares."""

    refit: str
    held_out: bool
    all_keys: pl.DataFrame
    """Every contract row of the refit (before the headline filter), for the alignment check."""
    keep: np.ndarray
    """Positions of the headline rows among the refit's contract rows."""
    keys: pl.DataFrame
    y: np.ndarray
    scale: np.ndarray
    group: np.ndarray
    """0 for the six signed-MW Primaries, 1 for the eight MVA-only Primaries."""
    primary: np.ndarray
    labels: np.ndarray
    block: np.ndarray
    n_blocks: int
    lead_days: np.ndarray
    masks: dict[str, np.ndarray]
    """Slice masks over the headline rows: `winter` and `cold_nights`."""
    n_all: int
    n_truth: int
    clim: np.ndarray
    heur: np.ndarray
    n_short: int = 0
    """Contract rows of D15 and D18, which are not headline rows."""
    counts: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))

    def cell(self) -> np.ndarray:
        """Return each row's index into a (blocks, 2) table flattened."""
        return self.block * 2 + self.group


@dataclass
class ArmRefit:
    """Everything the report needs from one arm at one refit, as sums over the headline rows."""

    arm: str
    refit: str
    seeds: list[int]
    counts: np.ndarray
    crps_block: np.ndarray
    """(seeds, blocks, 2): each seed's sum of CRPS."""
    mae_sum: np.ndarray
    """(seeds, 2): each seed's sum of the absolute error of q50."""
    served_block: np.ndarray
    """(blocks, 2): served forecast (all seeds), sum of CRPS."""
    served_jack: np.ndarray
    """(seeds, blocks, 2): the served forecast with one seed left out."""
    served_draw: np.ndarray
    """(draws, blocks, 2): the served forecast of each pre-drawn multiset of seed indices."""
    expected_sum: dict[int, np.ndarray]
    """Per subset size, the mean over random subsets of the served CRPS sum, shape (2,)."""
    stored3_sum: np.ndarray
    """(2,): CRPS sum of the served forecast of seeds 0 to 2 (the bundle production serves)."""
    served_metrics: dict[str, dict[str, np.ndarray]]
    """For `served3` and `served20`: per-group sums of each `sc.row_metrics` measure, (2,)."""
    q50_var_sum: np.ndarray
    """(2,): sum over headline rows of the across-seed variance (ddof 1) of q50."""
    slice_sum: dict[str, np.ndarray]
    """Per slice: (seeds, 2) CRPS sums; `served` rows are under `served_slice_sum`."""
    served_slice_sum: dict[str, np.ndarray]
    band_sum: np.ndarray
    """(seeds, bands, 2)."""
    served_band_sum: np.ndarray
    """(bands, 2)."""
    primary_sum: np.ndarray
    """(seeds, 16): each seed's sum of CRPS per Primary."""
    served_mmm_primary: np.ndarray
    """(16,): sum over headline rows of the served forecast's median minus its mean, per Primary."""
    steps: pl.DataFrame | None
    crossed_rows: int
    served3_mw: pl.DataFrame | None
    slice_rows: dict[str, np.ndarray] = field(default_factory=dict)
    """Per slice: the number of headline rows in each group, (2,)."""
    band_rows: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    """(bands, 2): the number of headline rows per lead band and group."""
    primary_rows: np.ndarray = field(default_factory=lambda: np.zeros(16))
    """(16,): the number of headline rows per Primary."""


# ------------------------------------------------------------------------------ rows


def crps_rows(*, y: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Return each row's CRPS (twice the mean pinball loss over the 11 levels), float32."""
    d = y[:, None] - q
    return 2.0 * np.maximum(TAUS32 * d, (TAUS32 - 1.0) * d).mean(axis=1)


def contract_frame(*, native: pl.DataFrame, held_out: bool) -> pl.DataFrame:
    """Return a seed's native forecast as contract rows in MW, dropping valid times from 2026-07-01.

    A held-out refit keeps every valid time (the scorer of experiment 704 drops them all).
    """
    frame = x667.contract_rows(mean=native)
    return frame if held_out else frame.filter(pl.col("valid_time") < paths.HOLDOUT_START)


def read_contract(*, arm: str, refit: str, seed: int) -> pl.DataFrame:
    """Read one arm's seed at a refit as contract rows in MW."""
    native = sc.read_native(path=paths.forecast_path(arm=arm, refit=refit, seed=seed))
    return contract_frame(native=native, held_out=refit == paths.HELD_OUT)


def build_layout(*, refits: Sequence[str], smoke: bool) -> list[RefitRows]:
    """Return the headline rows of every refit, from arm C's seed-0 forecast and the truth."""
    frames = [read_contract(arm=paths.CONTROL, refit=r, seed=0) for r in refits]
    sizes = [f.height for f in frames]
    whole = pl.concat(frames)
    rows, grid = sc.build_rows(frame=whole, cut_short_history=True)
    heuristic = sc.baseline_q(rows=rows, grid=grid)
    site = sc.site_map()
    primary_of = {t: i for i, t in enumerate(rows.ids)}
    signed = set(paths.SIGNED_MW)
    layout: list[RefitRows] = []
    start = 0
    for refit, frame, size in zip(refits, frames, sizes, strict=True):
        part = slice(start, start + size)
        start += size
        y = rows.y[part]
        origin_day = whole["power_fcst_init_time"].dt.day().to_numpy()[part]
        # D15 and D18 form a third group that no decision reads: not headline rows.
        headline = np.array([lab not in sc.SHORT_HISTORY for lab in rows.label[part]])
        truth = np.isfinite(y) & headline
        keep = np.flatnonzero(truth)
        keys = frame.select("time_series_id", "nwp_init_time", "power_fcst_init_time", "valid_time")
        keys_h = keys[keep.tolist()]
        label = rows.label[part][keep]
        group = np.array([0 if lab in signed else 1 for lab in label], dtype=np.int64)
        raw_block = (origin_day[keep] - 1) // paths.BLOCK_DAYS
        _, block = np.unique(raw_block, return_inverse=True)
        valid_local = keys_h["valid_time"].dt.convert_time_zone("Europe/London")
        winter = np.isin(valid_local.dt.month().to_numpy(), slices.WINTER_MONTHS)
        cold = sc.cold_night_mask(rows=SimpleNamespace(keys=keys_h))  # ty: ignore[invalid-argument-type]
        n_blocks = int(block.max()) + 1
        for g, expected in enumerate(HEADLINE_PRIMARIES):
            found = len(set(label[group == g].tolist()))
            assert found == expected, (refit, g, found, expected)
        info = RefitRows(
            refit=refit,
            held_out=refit == paths.HELD_OUT,
            all_keys=keys.select(*x667.KEYS),
            keep=keep,
            keys=keys_h,
            y=y[keep].astype(np.float32),
            scale=rows.scale[part][keep].astype(np.float32),
            group=group,
            primary=np.array([primary_of[int(t)] for t in keys_h["time_series_id"]]),
            labels=label,
            block=block.astype(np.int64),
            n_blocks=n_blocks,
            lead_days=rows.lead_h[part][keep] / 24.0,
            masks={"winter": winter, "cold_nights": cold},
            n_all=size,
            n_truth=len(keep),
            clim=heuristic["climatology"][part][keep],
            heur=heuristic["heuristic"][part][keep],
            n_short=int((~headline).sum()),
        )
        info.counts = np.bincount(info.cell(), minlength=2 * n_blocks).reshape(n_blocks, 2)
        share = info.n_truth / max(size - info.n_short, 1)
        print(
            f"rows {refit}: {size:,} contract rows, {info.n_truth:,} with cleaned truth "
            f"({share:.1%}), {n_blocks} blocks of {paths.BLOCK_DAYS} origin days",
            flush=True,
        )
        if info.held_out and share < MIN_TRUTH_SHARE:
            msg = (
                f"the cleaned truth covers {share:.1%} of the {refit} rows, under "
                f"{MIN_TRUTH_SHARE:.0%}: the held-out readout has no truth"
            )
            raise ValueError(msg)
        layout.append(info)
    _ = (smoke, site)
    return layout


def load_seeds(*, arm: str, info: RefitRows, seeds: list[int]) -> tuple[np.ndarray, int]:
    """Return the arm's quantiles at the headline rows, (seeds, rows, 11) in points of capacity.

    Also returns the number of headline rows where a seed's quantiles cross by more than 1e-4
    points. Raises unless every seed's rows are exactly the control's rows, in the same order.
    """
    out = np.empty((len(seeds), len(info.keep), 11), dtype=np.float32)
    crossed = 0
    for i, seed in enumerate(seeds):
        frame = read_contract(arm=arm, refit=info.refit, seed=seed)
        if not frame.select(*x667.KEYS).equals(info.all_keys):
            msg = f"arm {arm} seed {seed} at {info.refit}: rows differ from the control's"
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


def by_group(*, values: np.ndarray, info: RefitRows, mask: np.ndarray | None = None) -> np.ndarray:
    """Return the sum of `values` over the rows (in `mask`) of each group, shape (2,)."""
    keep = np.ones(len(values), dtype=bool) if mask is None else mask
    return np.bincount(info.group[keep], weights=values[keep], minlength=2)


def served_of(*, q: np.ndarray, index: list[int] | None = None) -> np.ndarray:
    """Return the mean of the seeds' quantiles (those in `index`), sorted within the row."""
    sub = q if index is None else q[index]
    return np.sort(sub.mean(axis=0, dtype=np.float32), axis=1)


def metric_sums(*, y: np.ndarray, q: np.ndarray, info: RefitRows) -> dict[str, np.ndarray]:
    """Return the per-group sums of every `row_metrics` measure of one forecast."""
    measures = sc.row_metrics(y=y.astype(np.float64), q=q.astype(np.float64))
    return {name: by_group(values=v.astype(np.float64), info=info) for name, v in measures.items()}


def summarise(  # noqa: PLR0915
    *,
    arm: str,
    info: RefitRows,
    q: np.ndarray,
    seeds: list[int],
    sets: np.ndarray,
    crossed: int,
    smoke: bool,
) -> ArmRefit:
    """Reduce one arm's seeds at one refit to small sums (see `ArmRefit`)."""
    n_seeds, n, _ = q.shape
    nb = info.n_blocks
    cell = info.cell()
    y = info.y
    group = info.group
    band = np.digitize(info.lead_days, BAND_EDGES_DAYS[1:-1])
    band_cell = band * 2 + group
    primary = info.primary
    slice_masks = dict(info.masks)
    crps_block = np.empty((n_seeds, nb, 2))
    mae_sum = np.empty((n_seeds, 2))
    slice_sum = {k: np.empty((n_seeds, 2)) for k in slice_masks}
    band_sum = np.empty((n_seeds, len(BAND_NAMES), 2))
    primary_sum = np.empty((n_seeds, 16))
    for s in range(n_seeds):
        crps = crps_rows(y=y, q=q[s])
        crps_block[s] = np.bincount(cell, weights=crps, minlength=2 * nb).reshape(nb, 2)
        mae_sum[s] = by_group(values=np.abs(y - q[s][:, 5]).astype(np.float64), info=info)
        for name, mask in slice_masks.items():
            slice_sum[name][s] = by_group(values=crps, info=info, mask=mask)
        band_sum[s] = np.bincount(band_cell, weights=crps, minlength=2 * len(BAND_NAMES)).reshape(
            len(BAND_NAMES), 2
        )
        primary_sum[s] = np.bincount(primary, weights=crps, minlength=16)
    total = q.sum(axis=0, dtype=np.float32)
    served = np.sort(total / n_seeds, axis=1)
    served_crps = crps_rows(y=y, q=served)
    served_block = np.bincount(cell, weights=served_crps, minlength=2 * nb).reshape(nb, 2)
    served_slice = {
        k: by_group(values=served_crps, info=info, mask=m) for k, m in slice_masks.items()
    }
    served_band = np.bincount(
        band_cell, weights=served_crps, minlength=2 * len(BAND_NAMES)
    ).reshape(len(BAND_NAMES), 2)
    served_jack = np.empty((n_seeds, nb, 2))
    for s in range(n_seeds):
        left_out = np.sort((total - q[s]) / (n_seeds - 1), axis=1)
        served_jack[s] = np.bincount(
            cell, weights=crps_rows(y=y, q=left_out), minlength=2 * nb
        ).reshape(nb, 2)
    draws = np.empty((len(sets), nb, 2))
    flat = q.reshape(n_seeds, -1)
    for start in range(0, len(sets), DRAW_CHUNK):
        chunk = sets[start : start + DRAW_CHUNK]
        weight = np.zeros((len(chunk), n_seeds), dtype=np.float32)
        np.add.at(weight, (np.arange(len(chunk))[:, None], chunk), 1.0 / chunk.shape[1])
        mixed = (weight @ flat).reshape(len(chunk), n, 11)
        for i in range(len(chunk)):
            draws[start + i] = np.bincount(
                cell, weights=crps_rows(y=y, q=mixed[i]), minlength=2 * nb
            ).reshape(nb, 2)
    generator = np.random.default_rng(paths.BOOTSTRAP_SEED + 1)
    expected: dict[int, np.ndarray] = {}
    for size, count in EXPECTED_SUBSETS.items():
        if size >= n_seeds:
            continue
        acc = np.zeros(2)
        for _ in range(count):
            index = sorted(generator.choice(n_seeds, size=size, replace=False).tolist())
            acc += by_group(values=crps_rows(y=y, q=served_of(q=q, index=index)), info=info)
        expected[size] = acc / count
    index3 = [i for i, s in enumerate(seeds) if s in paths.STORED_SEEDS]
    served3 = served_of(q=q, index=index3)
    metrics = {
        "served3": metric_sums(y=y, q=served3, info=info),
        "served20": metric_sums(y=y, q=served, info=info),
    }
    variance = q[:, :, 5].var(axis=0, ddof=1).astype(np.float64)
    mmm = sc.row_metrics(y=y.astype(np.float64), q=served.astype(np.float64))["mmm"]
    mmm_primary = np.bincount(primary, weights=mmm.astype(np.float64), minlength=16)
    columns = {"served": served[:, 5].astype(np.float64)}
    for s in range(min(n_seeds, STEP_SEED_COLUMNS)):
        columns[f"seed{s}"] = q[s, :, 5].astype(np.float64)
    group_names = np.where(group == 0, "six", "eight")
    step_sums = steps.knot_minute_sums(
        keys=info.keys, group=group_names, observed=y.astype(np.float64), columns=columns
    )
    step_sums = step_sums.with_columns(
        name=pl.when(pl.col("name").str.starts_with("seed"))
        .then(pl.lit("single"))
        .otherwise(pl.col("name"))
    )
    mw = None
    if not info.held_out:
        frame = info.keys.select("time_series_id", "power_fcst_init_time", "valid_time")
        mw = frame.with_columns(
            *[
                pl.Series(name, served3[:, i].astype(np.float64) / info.scale.astype(np.float64))
                for i, name in enumerate(x667.QCOLS)
            ]
        )
    _ = smoke
    return ArmRefit(
        arm=arm,
        refit=info.refit,
        seeds=seeds,
        counts=info.counts,
        crps_block=crps_block,
        mae_sum=mae_sum,
        served_block=served_block,
        served_jack=served_jack,
        served_draw=draws,
        expected_sum=expected,
        stored3_sum=by_group(values=crps_rows(y=y, q=served3), info=info),
        served_metrics=metrics,
        q50_var_sum=by_group(values=variance, info=info),
        slice_sum=slice_sum,
        served_slice_sum=served_slice,
        band_sum=band_sum,
        served_band_sum=served_band,
        primary_sum=primary_sum,
        served_mmm_primary=mmm_primary,
        steps=step_sums,
        crossed_rows=crossed,
        served3_mw=mw,
        slice_rows={
            k: by_group(values=np.ones(n), info=info, mask=m) for k, m in slice_masks.items()
        },
        band_rows=np.bincount(band_cell, minlength=2 * len(BAND_NAMES)).reshape(len(BAND_NAMES), 2),
        primary_rows=np.bincount(primary, minlength=16).astype(np.float64),
    )


def summary_path(*, arm: str, refit: str) -> Path:
    """Return where an arm-refit summary is pickled."""
    return SUMMARY_DIR / f"{arm}_{refit}.pkl"


def reference_sums(*, info: RefitRows, which: str) -> dict[str, np.ndarray]:
    """Return a baseline's per-group sums of CRPS and absolute error of the median."""
    q = (info.clim if which == "climatology" else info.heur).astype(np.float64)
    good = np.isfinite(q).all(axis=1)
    measures = sc.row_metrics(y=info.y.astype(np.float64)[good], q=q[good])
    sub = SimpleNamespace(group=info.group[good])
    return {
        "rows": np.bincount(sub.group, minlength=2).astype(np.float64),
        "crps": np.bincount(sub.group, weights=measures["crps"].astype(np.float64), minlength=2),
        "mae": np.bincount(sub.group, weights=measures["mae"].astype(np.float64), minlength=2),
    }


# ------------------------------------------------------------------------------ reading back


def group_data(*, parts: list[ArmRefit], g: int) -> st.GroupData:
    """Return one arm's `GroupData` of group `g` from its per-refit summaries."""
    return st.GroupData(
        crps_block=[p.crps_block[:, :, g] for p in parts],
        counts=[p.counts[:, g].astype(np.float64) for p in parts],
        served_block=[p.served_block[:, g] for p in parts],
        served_jack=[p.served_jack[:, :, g] for p in parts],
        served_draw=[p.served_draw[:, :, g] for p in parts],
    )


class _SummaryUnpickler(pickle.Unpickler):
    """Resolve classes pickled while this file ran as `__main__` to this module's classes."""

    def find_class(self, module: str, name: str) -> Any:
        """Return the class, mapping the `__main__` module to this module."""
        if module == "__main__":
            return getattr(sys.modules[__name__], name)
        return super().find_class(module, name)


def load_parts(*, arm: str, refits: Sequence[str]) -> list[ArmRefit]:
    """Load an arm's pickled summaries at the refits."""
    out = []
    for refit in refits:
        with summary_path(arm=arm, refit=refit).open("rb") as handle:
            out.append(_SummaryUnpickler(handle).load())
    return out


def resamples_for(*, parts: list[ArmRefit], n_resamples: int) -> st.Resamples:
    """Return the shared resamples of a list of refits."""
    return st.make_resamples(
        n_blocks=[p.counts.shape[0] for p in parts],
        n_seeds=[len(p.seeds) for p in parts],
        n_sets=[p.served_draw.shape[0] for p in parts],
        resamples=n_resamples,
        seed=paths.BOOTSTRAP_SEED,
    )


def decide(*, table: list[dict[str, object]]) -> str:
    """Return the plan's verdict: the first match of its ordered rule over the candidate arms.

    Each row of `table` is one candidate arm at one group, with the keys `arm`, `group`, `R`, `d`,
    and `D` (each with `_lower` and `_upper`) and `refit_d`.
    """
    margin = paths.MARGIN_POINTS
    low, high = paths.SPREAD_BAND
    per: dict[str, dict[str, dict[str, bool]]] = {}
    for row in table:
        arm, group = str(row["arm"]), str(row["group"])
        v = {k: float(x) for k, x in row.items() if isinstance(x, float)}
        refit_d = row["refit_d"]
        negative = sum(1 for x in refit_d if x < 0)  # ty: ignore[not-iterable]
        flags = {
            "shrinks": v["R_upper"] < 1.0,
            "not_worse": v["d_upper"] < margin and v["D_upper"] < margin,
            "improves": v["d_upper"] < 0 and v["D_upper"] < 0 and negative >= 3,
            "grows": v["R_lower"] > 1.0,
            "worse": v["d_lower"] > 0 or v["D_lower"] > 0,
            "flat": low <= v["R_lower"] and v["R_upper"] <= high
            and -margin <= v["d_lower"] and v["d_upper"] <= margin
            and -margin <= v["D_lower"] and v["D_upper"] <= margin,
        }  # fmt: skip
        per.setdefault(arm, {})[group] = flags
    arms = list(per)

    def every(arm: str, key: str) -> bool:
        return all(per[arm][g][key] for g in per[arm])

    def some(arm: str, key: str) -> bool:
        return any(per[arm][g][key] for g in per[arm])

    if any(every(a, "shrinks") and every(a, "not_worse") and some(a, "improves") for a in arms):
        return "supported"
    if any(
        (every(a, "not_worse") and (some(a, "shrinks") or some(a, "improves")))
        or (every(a, "shrinks") and not every(a, "not_worse"))
        for a in arms
    ):
        return "partly supported"
    if all(some(a, "grows") or some(a, "worse") for a in arms):
        return "refuted"
    if all(every(a, "flat") for a in arms):
        return "not supported"
    return "inconclusive"


# ------------------------------------------------------------------------------ report


class Report:
    """Prints lines and keeps them for `score_report.txt`; a smoke run suppresses the numbers."""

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


def pooled(*, parts: list[ArmRefit], field_name: str, g: int) -> float:
    """Return the mean over rows of a `(seeds, 2)`-shaped sum field pooled over seeds and refits."""
    num = sum(getattr(p, field_name)[:, g].sum() for p in parts)
    rows = sum(p.counts[:, g].sum() * len(p.seeds) for p in parts)
    return float(num / rows)


def seed_stats(*, parts: list[ArmRefit], g: int) -> dict[str, float]:
    """Return the mean single-seed CRPS and its seed standard deviations at group `g`."""
    within = []
    means = []
    for p in parts:
        rows = p.counts[:, g].sum()
        per_seed = p.crps_block[:, :, g].sum(axis=1) / rows
        within.append(float(per_seed.var(ddof=1)))
        means.append(float(per_seed.mean()))
    n_rows = [p.counts[:, g].sum() for p in parts]
    pooled_seed = None
    if len({len(p.seeds) for p in parts}) == 1:
        sums = sum(p.crps_block[:, :, g].sum(axis=1) for p in parts)
        pooled_seed = float((sums / sum(n_rows)).std(ddof=1))
    return {
        "mean_single_crps": float(np.average(means, weights=n_rows)),
        "within_refit_sd": float(np.sqrt(np.mean(within))),
        "pooled_seed_sd": float("nan") if pooled_seed is None else pooled_seed,
    }


def per_arm_rows(*, arm: str, parts: list[ArmRefit], scope: str) -> list[dict[str, object]]:
    """Return the long-format descriptive rows of one arm over a list of refits."""
    out: list[dict[str, object]] = []

    def add(group: str, metric: str, value: float) -> None:
        out.append({"arm": arm, "scope": scope, "group": group, "metric": metric, "value": value})

    for g, group in enumerate(paths.GROUPS):
        rows = sum(p.counts[:, g].sum() for p in parts)
        for key, value in seed_stats(parts=parts, g=g).items():
            add(group, key, value)
        add(group, "headline_rows", float(rows))
        add(
            group,
            "served_crps_all_seeds",
            float(sum(p.served_block[:, g].sum() for p in parts) / rows),
        )
        add(group, "served_crps_stored3", float(sum(p.stored3_sum[g] for p in parts) / rows))
        for size in (3, 5, 10):
            if all(size in p.expected_sum for p in parts):
                add(
                    group,
                    f"expected_served_crps_{size}_seeds",
                    float(sum(p.expected_sum[size][g] for p in parts) / rows),
                )
        add(group, "nmae_single_mean", pooled(parts=parts, field_name="mae_sum", g=g))
        per_seed_mae = [p.mae_sum[:, g] / p.counts[:, g].sum() for p in parts]
        add(
            group,
            "nmae_within_refit_sd",
            float(np.sqrt(np.mean([m.var(ddof=1) for m in per_seed_mae]))),
        )
        for which in ("served3", "served20"):
            for measure in (
                "mae",
                "crps",
                "band_cov",
                "width",
                *[f"cov_{t}" for t in TAILS],
                *[f"pin_{t}" for t in TAILS],
            ):
                total = sum(p.served_metrics[which][measure][g] for p in parts)
                add(group, f"{which}_{measure}", float(total / rows))
        add(group, "q50_rms_seed_sd", float(np.sqrt(sum(p.q50_var_sum[g] for p in parts) / rows)))
        for name in ("winter", "cold_nights"):
            n_rows = sum(p.slice_rows[name][g] for p in parts)
            n_slice = sum(p.slice_sum[name][:, g].sum() / len(p.seeds) for p in parts)
            add(group, f"{name}_rows", float(n_rows))
            add(group, f"{name}_single_crps", float(n_slice / n_rows))
            add(
                group,
                f"{name}_served_crps",
                float(sum(p.served_slice_sum[name][g] for p in parts) / n_rows),
            )
        for b, band in enumerate(BAND_NAMES):
            n_rows = sum(p.band_rows[b, g] for p in parts)
            band_sum = sum(p.band_sum[:, b, g].sum() / len(p.seeds) for p in parts)
            add(group, f"band_{band}_rows", float(n_rows))
            add(group, f"band_{band}_single_crps", float(band_sum / n_rows))
            add(
                group,
                f"band_{band}_served_crps",
                float(sum(p.served_band_sum[b, g] for p in parts) / n_rows),
            )
    pooled_steps = steps.pool_sums(parts=[p.steps for p in parts if p.steps is not None])
    out.extend(
        {
            "arm": arm,
            "scope": scope,
            "group": row["group"],
            "metric": f"step_excess_{row['name']}_{row['regime']}",
            "value": row["excess"],
        }
        for row in steps.excess(sums=pooled_steps).iter_rows(named=True)
    )
    return out


def held_out_seeds(*, arms: Sequence[str]) -> list[int]:
    """Return the held-out refit's seeds, those with a forecast file for every scored arm.

    The plan's cut order allows the 2026-08 refit to drop to seeds 0 to 4, so the seeds come from
    the files present. Raises unless every arm has the same seeds, and at least two.
    """
    found = {
        arm: [
            seed
            for seed in paths.HELD_OUT_SEEDS
            if paths.forecast_path(arm=arm, refit=paths.HELD_OUT, seed=seed).exists()
        ]
        for arm in arms
    }
    reference = found[arms[0]]
    if any(v != reference for v in found.values()) or len(reference) < 2:
        msg = f"the arms' seeds at {paths.HELD_OUT} differ or number under 2: {found}"
        raise ValueError(msg)
    return reference


def run_scoring(args: argparse.Namespace) -> None:
    """Stream the arms, write the summaries, and print the report."""
    paths.check_imports(attributes=IMPORTED_ATTRIBUTES)
    smoke = args.smoke
    refits = args.refits
    held_in = [r for r in refits if r != paths.HELD_OUT]
    layout = build_layout(refits=refits, smoke=smoke)
    infos = {info.refit: info for info in layout}
    SUMMARY_DIR.mkdir(parents=True, exist_ok=True)
    arms = [a for a in paths.SCORED_ARMS if not args.arms or a in args.arms]
    for arm in [*arms, *(["PF"] if args.pf else [])]:
        for refit in refits:
            if arm == "PF" and refit not in paths.PF_REFITS:
                continue
            info = infos[refit]
            if refit == paths.HELD_OUT and arm != "PF":
                seeds = held_out_seeds(arms=arms)
            else:
                seeds = list(paths.seeds_of(arm=arm, refit=refit))
            if args.seeds:
                seeds = seeds[: args.seeds]
            q, crossed = load_seeds(arm=arm, info=info, seeds=seeds)
            sets = st.served_sets(
                n_seeds=len(seeds),
                sets=args.draws,
                seed=paths.BOOTSTRAP_SEED + sum(map(ord, refit)),
            )
            part = summarise(
                arm=arm, info=info, q=q, seeds=seeds, sets=sets, crossed=crossed, smoke=smoke
            )
            del q
            with summary_path(arm=arm, refit=refit).open("wb") as handle:
                pickle.dump(part, handle)
            print(
                f"summarised arm {arm} at {refit}: {len(seeds)} seeds, {crossed} crossed rows",
                flush=True,
            )
    if smoke:
        smoke_checks(layout=layout, arms=arms, refits=refits, args=args)
        return
    report(infos=infos, arms=arms, held_in=held_in, args=args)


def check_held_out_coverage() -> None:
    """Raise unless each headline series has `MIN_TRUTH_SHARE` truth over 2026-08-01 to 09-14."""
    site = sc.site_map().filter(~pl.col("label").is_in(sc.SHORT_HISTORY))
    ids = sorted(site["time_series_id"].to_list())
    grid = lib.cleaned_grid(ids=ids)
    start, stop = lib.grid_index(
        times=pl.Series(
            [paths.HOLDOUT_START.replace(month=8), paths.HOLDOUT_START.replace(month=9, day=15)]
        )
    )
    expected = int(stop) - int(start)
    share = np.isfinite(grid[:, int(start) : int(stop)]).sum(axis=1) / expected
    print(f"held-out truth coverage: lowest series {share.min():.1%} of {expected} half-hours")
    if share.min() < MIN_TRUTH_SHARE:
        msg = f"cleaned truth covers {share.min():.1%} of 2026-08-01 to 2026-09-14 for a series"
        raise ValueError(msg)


def smoke_checks(
    *,
    layout: Sequence[RefitRows],
    arms: Sequence[str],
    refits: Sequence[str],
    args: argparse.Namespace,
) -> None:
    """Check keys, counts, finiteness, and uncrossed quantiles of a smoke run, printing no score."""
    report_json: dict[str, object] = {}
    for info in layout:
        assert info.n_truth > 0, info.refit
        assert info.counts.sum() == info.n_truth
        for arm in arms:
            part = load_parts(arm=arm, refits=[info.refit])[0]
            assert part.crossed_rows == 0, (arm, info.refit, part.crossed_rows)
            for name in ("crps_block", "served_block", "served_jack", "served_draw", "mae_sum"):
                assert np.isfinite(getattr(part, name)).all(), (arm, info.refit, name)
            assert part.steps is not None
            assert part.steps.height > 0
            report_json[f"{arm}_{info.refit}"] = {
                "seeds": part.seeds,
                "headline_rows": int(info.n_truth),
                "crossed_rows": part.crossed_rows,
                "finite": True,
            }
    check_held_out_coverage()
    # the decision machinery runs on the smoke sums (two seeds), its numbers not printed
    if len(arms) > 1 and refits:
        parts = {a: load_parts(arm=a, refits=refits) for a in arms}
        res = resamples_for(parts=parts[arms[0]], n_resamples=args.resamples)
        for a in arms[1:]:
            for g in range(2):
                out = st.contrast(
                    a=group_data(parts=parts[a], g=g),
                    c=group_data(parts=parts[arms[0]], g=g),
                    resamples=res,
                    level=paths.INTERVAL_LEVEL,
                    label=f"smoke {a} g{g}",
                    nonfinite_limit=1.0,
                )
                assert all(np.isfinite(v) for k, v in out.items() if k != "refit_d"), out
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    (paths.SCORE_DIR / "smoke_checks.json").write_text(json.dumps(report_json, indent=1))
    print(
        "smoke scoring checks passed: keys, row counts, finite sums, uncrossed quantiles",
        flush=True,
    )


def report(
    *,
    infos: dict[str, RefitRows],
    arms: Sequence[str],
    held_in: Sequence[str],
    args: argparse.Namespace,
) -> None:
    """Compute the decision statistics and write the report and tables."""
    out = Report(smoke=False)
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    held_out = [r for r in args.refits if r == paths.HELD_OUT]
    candidates = [a for a in paths.CANDIDATES if a in arms]
    primary_rows: list[dict[str, object]] = []
    per_arm: list[dict[str, object]] = []
    seed_rows: list[dict[str, object]] = []
    slice_rows: list[dict[str, object]] = []
    primary_table: list[dict[str, object]] = []
    for scope, refit_list, level in (
        ("held_in", held_in, paths.INTERVAL_LEVEL),
        ("held_out", held_out, paths.HELD_OUT_LEVEL),
    ):
        if not refit_list:
            continue
        parts = {a: load_parts(arm=a, refits=refit_list) for a in arms}
        control = parts[paths.CONTROL]
        resamples = resamples_for(parts=control, n_resamples=args.resamples)
        out.line(
            f"== {scope}: refits {refit_list}, level {level:.4f}, {args.resamples:,} resamples"
        )
        for arm in arms:
            per_arm.extend(per_arm_rows(arm=arm, parts=parts[arm], scope=scope))
            for p in parts[arm]:
                for g, group in enumerate(paths.GROUPS):
                    rows = p.counts[:, g].sum()
                    crps = p.crps_block[:, :, g].sum(axis=1) / rows
                    mae = p.mae_sum[:, g] / rows
                    seed_rows.extend(
                        {"arm": arm, "scope": scope, "refit": p.refit, "seed": s, "group": group,
                         "crps": float(crps[i]), "mae": float(mae[i]), "rows": float(rows)}
                        for i, s in enumerate(p.seeds)
                    )  # fmt: skip
        for refit in refit_list:
            for which in ("climatology", "heuristic"):
                sums = reference_sums(info=infos[refit], which=which)
                for g, group in enumerate(paths.GROUPS):
                    per_arm.append(
                        {"arm": which, "scope": scope, "group": group, "metric": f"crps_{refit}",
                         "value": float(sums["crps"][g] / max(sums["rows"][g], 1))}
                    )  # fmt: skip
        for arm in candidates:
            for g, group in enumerate(paths.GROUPS):
                result = st.contrast(
                    a=group_data(parts=parts[arm], g=g),
                    c=group_data(parts=control, g=g),
                    resamples=resamples,
                    level=level,
                    label=f"{scope} {arm} {group}",
                )
                row = {"arm": arm, "group": group, "scope": scope, "level": level, **result}
                primary_rows.append(row)
                if scope == "held_in":
                    primary_table.append(row)
                out.line(
                    f"{arm} vs C, {paths.GROUP_TITLES[group]}: "  # ty: ignore[invalid-typed-dict-key]
                    f"R {result['R']:.3f} [{result['R_lower']:.3f}, {result['R_upper']:.3f}], "
                    f"d {result['d']:+.4f} [{result['d_lower']:+.4f}, {result['d_upper']:+.4f}], "
                    f"D {result['D']:+.4f} [{result['D_lower']:+.4f}, {result['D_upper']:+.4f}] "
                    f"points of capacity; refit-level d {[round(x, 4) for x in result['refit_d']]}"  # ty: ignore[not-iterable]
                )
    verdict_text = decide(table=primary_table) if primary_table else "not computed"
    out.line(f"verdict (held-in refits, the plan's ordered rule): {verdict_text}")
    pl.DataFrame(
        [
            {k: (json.dumps(v) if isinstance(v, list) else v) for k, v in r.items()}
            for r in primary_rows
        ]
    ).write_csv(paths.SCORE_DIR / "primary.csv")
    pl.DataFrame(per_arm).write_csv(paths.SCORE_DIR / "per_arm.csv")
    pl.DataFrame(seed_rows).write_csv(paths.SCORE_DIR / "seed_scores.csv")
    write_slices_and_primaries(arms=arms, held_in=held_in, slice_rows=slice_rows)
    (paths.SCORE_DIR / "verdict.txt").write_text(verdict_text + "\n")
    (paths.SCORE_DIR / "score_report.txt").write_text("\n".join(out.lines) + "\n")
    curtailment(arms=arms, held_in=held_in, infos=infos, out=out)
    (paths.SCORE_DIR / "score_report.txt").write_text("\n".join(out.lines) + "\n")


def slice_means(*, parts: list[ArmRefit], g: int, name: str) -> tuple[float, float, float]:
    """Return a slice's or lead band's rows, mean single-seed CRPS, and served CRPS at group `g`.

    A name that starts with `band_` is a lead band; any other name is a slice.
    """
    if name.startswith("band_"):
        b = BAND_NAMES.index(name.removeprefix("band_"))
        rows = sum(p.band_rows[b, g] for p in parts)
        single = sum(p.band_sum[:, b, g].mean() for p in parts)
        served = sum(p.served_band_sum[b, g] for p in parts)
    else:
        rows = sum(p.slice_rows[name][g] for p in parts)
        single = sum(p.slice_sum[name][:, g].mean() for p in parts)
        served = sum(p.served_slice_sum[name][g] for p in parts)
    return float(rows), float(single / rows), float(served / rows)


def write_slices_and_primaries(
    *, arms: Sequence[str], held_in: Sequence[str], slice_rows: list[dict[str, object]]
) -> None:
    """Write `slices.csv` (winter, cold nights, lead bands) and `per_primary.csv`, held-in refits.

    Each row of `slices.csv` has the half-hour count, the mean single-seed CRPS, the served CRPS,
    and the change d of each against arm C. Each row of `per_primary.csv` has the Primary's
    half-hour count, its mean single-seed CRPS, its within-refit seed SD, d and R against arm C,
    and whether the Primary has the largest d of the arm's Primaries.
    """
    infos_parts = {a: load_parts(arm=a, refits=held_in) for a in arms}
    control = infos_parts[paths.CONTROL]
    primary_rows: list[dict[str, object]] = []
    names = ["winter", "cold_nights", *[f"band_{b}" for b in BAND_NAMES]]
    for arm, parts in infos_parts.items():
        for g, group in enumerate(paths.GROUPS):
            for name in names:
                rows, single, served = slice_means(parts=parts, g=g, name=name)
                _, single_c, served_c = slice_means(parts=control, g=g, name=name)
                slice_rows.append(
                    {
                        "arm": arm,
                        "group": group,
                        "slice": name,
                        "rows": rows,
                        "single_crps": single,
                        "served_crps": served,
                        "d_single_vs_c": single - single_c,
                        "d_served_vs_c": served - served_c,
                    }
                )
        table = []
        for i in range(16):
            rows = sum(p.primary_rows[i] for p in parts)
            if rows == 0 or any(p.primary_rows[i] == 0 for p in parts):
                continue  # D15 and D18 are not headline rows
            sds = [np.var(p.primary_sum[:, i] / p.primary_rows[i], ddof=1) for p in parts]
            sds_c = [np.var(c.primary_sum[:, i] / c.primary_rows[i], ddof=1) for c in control]
            mean = sum(p.primary_sum[:, i].mean() for p in parts) / rows
            mean_c = sum(c.primary_sum[:, i].mean() for c in control) / rows
            table.append(
                {
                    "arm": arm,
                    "primary_index": i,
                    "rows": float(rows),
                    "single_crps": float(mean),
                    "within_refit_sd": float(np.sqrt(np.mean(sds))),
                    "d_vs_c": float(mean - mean_c),
                    "R_vs_c": float(np.sqrt(np.mean(sds) / np.mean(sds_c))),
                }
            )
        worst = max(table, key=lambda r: r["d_vs_c"])
        primary_rows.extend({**r, "worst_d": r is worst} for r in table)
    pl.DataFrame(slice_rows).write_csv(paths.SCORE_DIR / "slices.csv")
    pl.DataFrame(primary_rows).write_csv(paths.SCORE_DIR / "per_primary.csv")


def curtailment(
    *, arms: Sequence[str], held_in: Sequence[str], infos: dict[str, RefitRows], out: Report
) -> None:
    """Write the avoidable curtailment cost of the 3-seed served forecast to a table."""
    try:
        frames, labels = {}, []
        for arm in arms:
            parts = load_parts(arm=arm, refits=held_in)
            frames[arm] = pl.concat([p.served3_mw for p in parts if p.served3_mw is not None])
        for refit in held_in:
            labels.extend(infos[refit].labels.tolist())
        rows = SimpleNamespace(label=np.array(labels, dtype=object))
        cost = sc.curtailment_costs(
            spec=sc.spec_of(key="704"),
            frames=frames,
            rows=rows,  # ty: ignore[invalid-argument-type]
            ok=np.ones(len(labels), dtype=bool),
        )
        cost.write_csv(paths.SCORE_DIR / "curtailment.csv")
        out.line("curtailment cost written to curtailment.csv")
    except Exception as error:  # noqa: BLE001 - descriptive only; the failure is printed and kept
        traceback.print_exception(error)
        out.line(f"curtailment cost FAILED and is missing from this report: {error!r}")


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="suppress scores; check only")
    parser.add_argument("--refits", nargs="+", default=[*paths.HELD_IN, paths.HELD_OUT])
    parser.add_argument("--arms", nargs="+", default=None)
    parser.add_argument(
        "--seeds", type=int, default=None, help="use the first N seeds of every arm"
    )
    parser.add_argument("--resamples", type=int, default=paths.RESAMPLES)
    parser.add_argument("--draws", type=int, default=paths.SERVED_DRAWS)
    parser.add_argument("--pf", action="store_true", help="also summarise descriptive arm PF")
    return parser.parse_args()


def main() -> None:
    """Run the scorer; record any failure."""
    args = parse_args()
    try:
        run_scoring(args)
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        paths.record_failure(label="score", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)


if __name__ == "__main__":
    main()
