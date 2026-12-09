# ruff: noqa: E402
"""Score experiment 777: the controls, the joint bootstrap, every contrast, and every verdict line.

Every score is of the served (seed-averaged) forecast on part 1's rows, in points of the stored
effective capacity, as the plan's "Rows, slices, and metrics" sets out:

- **CRPS**, the normalised **MAE** of the median, the **q01 pinball** loss, and the **share above
  q99** on part 1's 434,600 headline rows (`scores/base_rows.parquet`);
- **T**, the mean of the q95 and q99 pinball losses on the 11,138 headline rows that part 1 flags
  forecast-clear day-ahead (`clear`) and whose farm-day is one of the 477 eligible farm-days below,
  as the plan's `decision_rule` defines T (part 1's `clear` flag also marks 52 farm-days that fail
  the observation test, and T leaves their rows out);
- **B**, the believability share in percent: the share of part 1's 477 eligible forecast-clear
  day-ahead farm-days whose observed peak exceeds the largest q99 of the served forecast over the
  farm-day's day-ahead half-hours (lead 12 to 36 hours, night rows included), each farm-day placed
  in the block of its origin.

**The intervals follow experiment 745's two-stage joint bootstrap.** Stage 1 takes 2,000 seed
draws per seed set (the 30-seed set R2, TA, PA, and PB; the 20-seed set R2 and PA on seeds 100 to
119, C, D, E, F, PD, and PE; and K5's pair, R2 and experiment 745's stored PM30, drawn
independently), rebuilds each arm's served forecast from the drawn seeds as experiment 745's export
does, and stores each arm's per-block sums of every metric. A difference's block sums are the
difference of two arms' sums. Stage 2 runs `e00745_score.resample` (imported unedited; it draws
the blocks with `e00743_score.draw_counts`) with 40,000 resamples of the 18 blocks of 14 days of
origins per contrast, and `e00745_score.centred` reads each interval at 99.82% (the 0.0893rd and
99.9107th percentiles) and at 95%. Every metric is a ratio of block sums. K1-L resamples the 17
blocks left after it drops the block holding most of R2's failing farm-days. A resample whose
denominator is 0 (possible only for the real-loss metrics of K8) gives no value; the report prints
how many resamples of each interval were non-finite, and the interval reads the finite ones.

**The stage-1 draws run in spawned worker processes** (the parent has already run Polars, so a fork
is unsafe). The parent saves every cube, the zero mask, the row arrays, the scoring arrays, and the
drawn seed indices as `.npy` files in `scores/stage1_work/`, and each worker's initializer opens
them with `np.load(mmap_mode="r")`, so the workers share the cubes through the page cache. The
folder is deleted when stage 1 ends.

**The report** (`scores/score_report.txt`) gives, in order: the controls; K5; the 28 deciding
intervals; the harm guard of every arm; every verdict line, first match, as the plan's
`decision_rule` states; the outside contrasts (K1-L, K2 in B and T, K3 with the equivalence rule,
K4, KP, K6, K7, and K8 on the real-loss farm-months); the per-farm and per-band CRPS differences
flagged above 0.05 points; the tail table (coverage and pinball loss at q01, q05, q95, and q99 on
all and on forecast-clear rows); every metric by lead band, origin month, and farm, and on the
forecast-cloudy slice; B by farm and by month, the gap-of-2-points share, the clip-binding share,
part 1's bar, and the time-aligned exceedance share; the real-loss farm-months; and the learned
capacity parameters. Farms carry part 1's private labels; the report is private.

An arm whose tables are incomplete is reported as not fitted, and the family stays at 28 intervals.

Outputs, in `scores/`: `contrasts.parquet` (every interval), `slices.parquet`,
`farm_days.parquet` (each arm's farm-day peaks and failures), `measures.json` (the farm-day
measures), `capacity_parameters.parquet`, `real_loss_months.parquet`, `draws.npz` (the stage-1
sums), `verdict.json`, and `score_report.txt`, all claimed and stamped.

Peak memory is about 8 GB: the cubes of R2, TA, PA, PB, and PM30 at 30 seeds (0.6 GB each) and of
C, D, E, F, PD, and PE at 20 seeds (0.4 GB each), plus about 0.5 GB per spawned worker (its
imports and temporaries; the mapped cubes sit once in the page cache). The work folder takes about
5.5 GB of disk while stage 1 runs.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=<618, 666, 742, 743, 745, 775, and 777 folders>:<777 folder>/analysis \
        systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
        .venv/bin/python ml-experiments/00777-*/analysis/e00777_score.py [--workers 8] \
        [--check-dir <a scratch folder> --draws 20 --resamples 2000 --arms R2 TA]

`e00777_phases.sh` runs this script unchanged. `--check-dir` reads the exports from
`<folder>/served/` and writes the outputs to `<folder>/scores/` without the review marker, a claim,
a stamp, or a failure record; with fewer draws or resamples than the plan's it checks the code
path, and its numbers decide nothing.
"""

import argparse
import json
import math
import multiprocessing
import os
import shutil
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Final, Protocol

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00745_common as e745_paths
import e00745_score as e745_score
import e00777_analysis_common as analysis
import e00777_common as paths
import numpy as np
import polars as pl

e745_paths.require_attributes(
    required={
        e745_score: ("resample", "centred"),
        e745_paths: ("code_stamp",),
        paths: (
            "margins_of",
            "claim_outputs",
            "stamp_outputs",
            "inputs_digest",
            "require_marker",
            "write_json",
            "write_parquet",
            "FROZEN_TOLERANCES",
            "CHECKS_DIR",
            "CAPACITY_DIR",
            "IDENTIFIABILITY_DIR",
        ),
    }
)

DRAWS: Final[int] = 2_000
RESAMPLES: Final[int] = 40_000
RANDOM_SEED: Final[int] = 7770
FAMILY_SIZE: Final[int] = 28
FAMILY_LOW: Final[float] = 100.0 * 0.05 / FAMILY_SIZE / 2.0
"""0.0893: the lower percentile of a 99.82% interval (35 of 40,000 resamples a tail)."""
FAMILY_HIGH: Final[float] = 100.0 - FAMILY_LOW
LOW_95: Final[float] = 2.5
HIGH_95: Final[float] = 97.5
GUARD_CRPS: Final[float] = 0.02
GUARD_Q01: Final[float] = 0.05
GUARD_T_SHARE: Final[float] = 0.05
GUARD_ABOVE_Q99: Final[float] = 0.5
"""Percent of headline rows above q99 below which the guard fails."""
GUARD_FARM: Final[float] = 0.05
FLAG_CRPS: Final[float] = 0.05
F_B_LIMIT: Final[float] = 2.0
MIN_FAILING_BLOCKS: Final[int] = 6
N_BLOCKS: Final[int] = 18
GAP_POINTS: Final[float] = 2.0
CLIP_BIND_SHARE: Final[float] = 0.995
BAR_POOLED: Final[float] = 5.0
BAR_FARM: Final[float] = 10.0
BAR_FARM_MIN_DAYS: Final[int] = 10
CLEAR_K: Final[float] = 0.75
ALIGNED_LEADS: Final[tuple[float, float]] = (1.5, 7.5)
"""Leads of 2 to 7 days from the origin, in days, for the time-aligned exceedance share."""
BANDS: Final[tuple[str, ...]] = ("1 d", "2-3 d", "4-7 d", "8-14 d")
DESIGN_ARMS: Final[tuple[str, ...]] = ("TA", "C", "D", "E")
"""Arms judged by the hypothesis's mapping, each against R2 and PA."""
CAPACITY_CONTROL: Final[dict[str, str]] = {"D": "PD", "E": "PE"}
MARKER_FILES: Final[tuple[str, ...]] = (
    "analysis/e00777_score.py",
    "analysis/e00777_analysis_common.py",
)
DEFAULT_SMOKE_LOG: Final[Path] = (
    paths.CODE_DIR.parents[1] / ".claude" / "scratch" / "777-smoke" / "smoke_run.log"
)
"""The smoke run's phase log, whose margin-identity line is the margin known answer's record."""
OUTPUT_NAMES: Final[tuple[str, ...]] = (
    "contrasts.parquet",
    "slices.parquet",
    "farm_days.parquet",
    "measures.json",
    "capacity_parameters.parquet",
    "real_loss_months.parquet",
    "draws.npz",
    "verdict.json",
    "score_report.txt",
)


# ---------------------------------------------------------------------------------------------
# Metrics and block sums
# ---------------------------------------------------------------------------------------------


class RowArrays(Protocol):
    """The arrays a block sum reads: `analysis.RowSpace` in the parent, `WorkerRows` in a worker."""

    @property
    def zero(self) -> np.ndarray: ...  # noqa: D102 - see `analysis.RowSpace`
    @property
    def base_row(self) -> np.ndarray: ...  # noqa: D102
    @property
    def capacity(self) -> np.ndarray: ...  # noqa: D102
    @property
    def actual(self) -> np.ndarray: ...  # noqa: D102
    @property
    def day_row(self) -> np.ndarray: ...  # noqa: D102
    @property
    def day_index(self) -> np.ndarray: ...  # noqa: D102
    @property
    def obs_peak(self) -> np.ndarray: ...  # noqa: D102


ROW_ARRAYS: Final[tuple[str, ...]] = (
    "zero",
    "base_row",
    "capacity",
    "actual",
    "day_row",
    "day_index",
    "obs_peak",
)


@dataclass(frozen=True)
class WorkerRows:
    """The row arrays of a stage-1 worker, opened read-only from the work folder."""

    zero: np.ndarray
    base_row: np.ndarray
    capacity: np.ndarray
    actual: np.ndarray
    day_row: np.ndarray
    day_index: np.ndarray
    obs_peak: np.ndarray


@dataclass(frozen=True)
class Scoring:
    """Which rows or farm-days each metric sums, and in which block each one falls."""

    names: tuple[str, ...]
    row_loss: tuple[str, ...]
    """Per row metric, the loss it sums (`crps`, `mae`, `pin01`, `tail`, or `gt99`)."""
    row_masks: np.ndarray
    """(row metrics, headline rows)."""
    day_masks: np.ndarray
    """(farm-day metrics, farm-days): each sums the failure indicator, in percent."""
    row_block: np.ndarray
    day_block: np.ndarray
    counts: np.ndarray
    """(metrics, blocks): the denominator of each metric in each block."""


def scoring_of(
    *,
    space: analysis.RowSpace,
    loss_rows: np.ndarray,
    loss_days: np.ndarray,
    labels: dict[int, str],
) -> Scoring:
    """Return the metrics: the deciding ones, the per-band and per-farm CRPS, and K8's.

    Args:
        space: The row space.
        loss_rows: Headline rows in a real-loss farm-month.
        loss_days: Farm-days in a real-loss farm-month.
        labels: Part 1's farm labels.

    Returns:
        The scoring.
    """
    base = space.base
    everything = np.ones(base.height, dtype=bool)
    clear = space.t_rows
    band = base["band"].to_numpy()
    farm = base["time_series_id"].to_numpy()
    rows: list[tuple[str, str, np.ndarray]] = [
        ("crps", "crps", everything),
        ("mae", "mae", everything),
        ("pin01", "pin01", everything),
        ("T", "tail", clear),
        ("above_q99", "gt99", everything),
        *((f"crps {b}", "crps", band == b) for b in BANDS),
        *(
            (f"crps {name}", "crps", farm == ts_id)
            for ts_id, name in sorted(labels.items(), key=lambda kv: kv[1])
        ),
    ]
    day_block = space.days["block"].cast(pl.Int32).to_numpy()
    days: list[tuple[str, np.ndarray]] = [("B", np.ones(space.days.height, dtype=bool))]
    if loss_rows.any():
        rows += [("crps loss", "crps", loss_rows), ("T loss", "tail", clear & loss_rows)]
    if loss_days.any():
        days.append(("B loss", loss_days))
    row_block = base["block"].cast(pl.Int32).to_numpy()
    row_masks = np.stack([mask for _, _, mask in rows])
    day_masks = np.stack([mask for _, mask in days])
    counts = np.concatenate(
        [
            np.stack([np.bincount(row_block[m], minlength=N_BLOCKS) for m in row_masks]),
            np.stack([np.bincount(day_block[m], minlength=N_BLOCKS) for m in day_masks]),
        ]
    ).astype(np.float64)
    return Scoring(
        names=tuple(n for n, _, _ in rows) + tuple(n for n, _ in days),
        row_loss=tuple(loss for _, loss, _ in rows),
        row_masks=row_masks,
        day_masks=day_masks,
        row_block=row_block,
        day_block=day_block,
        counts=counts,
    )


def row_losses(*, served: np.ndarray, space: RowArrays) -> dict[str, np.ndarray]:
    """Return part 1's per-row losses of a served forecast (MW) on the headline rows, in points."""
    q = served[space.base_row] / space.capacity[:, None]
    d = space.actual[:, None] - q
    pinball = 100.0 * np.maximum(analysis.LEVELS * d, (analysis.LEVELS - 1.0) * d)
    return {
        "crps": pinball.mean(axis=1),
        "mae": 100.0 * np.abs(d[:, 5]),
        "pin01": pinball[:, 0],
        "pin05": pinball[:, 1],
        "pin95": pinball[:, 9],
        "pin99": pinball[:, 10],
        "tail": 0.5 * (pinball[:, 9] + pinball[:, 10]),
        "le01": 100.0 * (space.actual <= q[:, 0]),
        "le05": 100.0 * (space.actual <= q[:, 1]),
        "le95": 100.0 * (space.actual <= q[:, 9]),
        "le99": 100.0 * (space.actual <= q[:, 10]),
        "lt01": 100.0 * (space.actual < q[:, 0]),
        "gt99": 100.0 * (space.actual > q[:, 10]),
    }


def day_peaks(*, served: np.ndarray, space: RowArrays) -> np.ndarray:
    """Return each scored farm-day's largest day-ahead q99 in MW."""
    peak = np.full(space.obs_peak.size, -np.inf)
    np.maximum.at(peak, space.day_index, served[space.day_row, -1])
    return peak


def block_sums(*, served: np.ndarray, space: RowArrays, scoring: Scoring) -> np.ndarray:
    """Return the per-metric, per-block sums of a served forecast, shape (metrics, blocks)."""
    losses = row_losses(served=served, space=space)
    fail = 100.0 * (space.obs_peak > day_peaks(served=served, space=space))
    out = np.zeros((len(scoring.names), N_BLOCKS))
    for m, (loss, mask) in enumerate(zip(scoring.row_loss, scoring.row_masks, strict=True)):
        out[m] = np.bincount(
            scoring.row_block[mask], weights=losses[loss][mask], minlength=N_BLOCKS
        )
    offset = len(scoring.row_loss)
    for m, mask in enumerate(scoring.day_masks):
        out[offset + m] = np.bincount(
            scoring.day_block[mask], weights=fail[mask], minlength=N_BLOCKS
        )
    return out


# ---------------------------------------------------------------------------------------------
# Seed sets and stage 1
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class SeedSet:
    """Arms whose seed draws are taken together; the arms of one group share each draw's seeds."""

    name: str
    seeds: tuple[int, ...]
    groups: tuple[tuple[str, ...], ...]

    @property
    def arms(self) -> tuple[str, ...]:
        """Return every arm of the set."""
        return tuple(a for g in self.groups for a in g)


@dataclass
class Stage1:
    """The stage-1 sums: all seeds, and each seed draw, per seed set and arm."""

    full: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)
    draws: dict[str, dict[str, np.ndarray]] = field(default_factory=dict)


@dataclass(frozen=True)
class State:
    """What every stage-1 draw reads; a worker opens its copy read-only from the work folder."""

    cubes: dict[str, np.ndarray]
    """Each arm's (rows, levels, seeds) quantiles in MW."""
    cube_seeds: dict[str, tuple[int, ...]]
    space: RowArrays
    scoring: Scoring
    sets: tuple[SeedSet, ...]
    picks: dict[str, list[np.ndarray]]
    """Per set, one (draws, n) array of drawn seed indices per group."""


_STATE: list[State] = []
"""The one `State` of a worker process, set by `open_state`."""


def weights_of(
    *, cube_seeds: tuple[int, ...], seeds: tuple[int, ...], pick: np.ndarray
) -> np.ndarray:
    """Return a cube's seed weights of a draw: the drawn seeds' counts over the draw size."""
    weights = np.zeros(len(cube_seeds))
    columns = [cube_seeds.index(s) for s in seeds]
    weights[columns] = np.bincount(pick, minlength=len(seeds)) / len(seeds)
    return weights


def served_of(*, values: np.ndarray, weights: np.ndarray, zero: np.ndarray) -> np.ndarray:
    """Return the served forecast (rows, levels) in MW, as `analysis.served` builds it."""
    out = np.sort(values @ weights.astype(np.float32), axis=1).astype(np.float64)
    out[zero] = 0.0
    return out


def save_state(*, state: State, folder: Path) -> None:
    """Write every array of the state as an `.npy` file, and the rest as `meta.json`."""
    if folder.exists():
        shutil.rmtree(folder)
    folder.mkdir(parents=True)
    arrays: dict[str, np.ndarray] = {f"cube__{arm}": v for arm, v in state.cubes.items()}
    arrays |= {f"rows__{name}": getattr(state.space, name) for name in ROW_ARRAYS}
    arrays |= {
        "scoring__row_masks": state.scoring.row_masks,
        "scoring__day_masks": state.scoring.day_masks,
        "scoring__row_block": state.scoring.row_block,
        "scoring__day_block": state.scoring.day_block,
        "scoring__counts": state.scoring.counts,
    }
    arrays |= {
        f"picks__{name}__{g}": pick
        for name, picks in state.picks.items()
        for g, pick in enumerate(picks)
    }
    for name, values in arrays.items():
        np.save(folder / f"{name}.npy", np.ascontiguousarray(values), allow_pickle=False)
    meta = {
        "cube_seeds": {arm: list(seeds) for arm, seeds in state.cube_seeds.items()},
        "names": list(state.scoring.names),
        "row_loss": list(state.scoring.row_loss),
        "sets": [
            {"name": x.name, "seeds": list(x.seeds), "groups": [list(g) for g in x.groups]}
            for x in state.sets
        ],
        "picks": {name: len(picks) for name, picks in state.picks.items()},
    }
    (folder / "meta.json").write_text(json.dumps(meta))


def load_state(folder: Path) -> State:
    """Return the state saved by `save_state`, every array memory-mapped read-only."""
    meta = json.loads((folder / "meta.json").read_text())

    def opened(name: str) -> np.ndarray:
        return np.load(folder / f"{name}.npy", mmap_mode="r", allow_pickle=False)

    scoring = Scoring(
        names=tuple(meta["names"]),
        row_loss=tuple(meta["row_loss"]),
        row_masks=opened("scoring__row_masks"),
        day_masks=opened("scoring__day_masks"),
        row_block=opened("scoring__row_block"),
        day_block=opened("scoring__day_block"),
        counts=opened("scoring__counts"),
    )
    return State(
        cubes={arm: opened(f"cube__{arm}") for arm in meta["cube_seeds"]},
        cube_seeds={arm: tuple(seeds) for arm, seeds in meta["cube_seeds"].items()},
        space=WorkerRows(**{name: opened(f"rows__{name}") for name in ROW_ARRAYS}),
        scoring=scoring,
        sets=tuple(
            SeedSet(name=x["name"], seeds=tuple(x["seeds"]), groups=tuple(map(tuple, x["groups"])))
            for x in meta["sets"]
        ),
        picks={
            name: [opened(f"picks__{name}__{g}") for g in range(count)]
            for name, count in meta["picks"].items()
        },
    )


def open_state(folder: str) -> None:
    """Pool initializer: open the saved state in this worker."""
    _STATE.clear()
    _STATE.append(load_state(Path(folder)))


def draw_chunk(task: tuple[int, int]) -> dict[str, np.ndarray]:
    """Return the block sums of draws `start` to `stop` of every arm of every set."""
    start, stop = task
    state = _STATE[0]
    out: dict[str, np.ndarray] = {}
    for seed_set in state.sets:
        for g, group in enumerate(seed_set.groups):
            for arm in group:
                sums = np.zeros((stop - start, len(state.scoring.names), N_BLOCKS))
                for k in range(start, stop):
                    weights = weights_of(
                        cube_seeds=state.cube_seeds[arm],
                        seeds=seed_set.seeds,
                        pick=np.asarray(state.picks[seed_set.name][g][k]),
                    )
                    sums[k - start] = block_sums(
                        served=served_of(
                            values=state.cubes[arm], weights=weights, zero=state.space.zero
                        ),
                        space=state.space,
                        scoring=state.scoring,
                    )
                out[f"{seed_set.name}/{arm}"] = sums
    return out


def run_stage1(*, state: State, draws: int, workers: int, folder: Path) -> Stage1:
    """Return the all-seeds sums and the sums of every seed draw, per set and arm.

    With more than one worker, the state is saved to `folder` and each spawned worker maps it.
    """
    stage = Stage1()
    for seed_set in state.sets:
        stage.full[seed_set.name] = {}
        for arm in seed_set.arms:
            uniform = weights_of(
                cube_seeds=state.cube_seeds[arm],
                seeds=seed_set.seeds,
                pick=np.arange(len(seed_set.seeds)),
            )
            stage.full[seed_set.name][arm] = block_sums(
                served=served_of(values=state.cubes[arm], weights=uniform, zero=state.space.zero),
                space=state.space,
                scoring=state.scoring,
            )
    size = max(1, math.ceil(draws / (4 * max(1, workers))))
    tasks = [(k, min(draws, k + size)) for k in range(0, draws, size)]
    started = time.time()
    if workers > 1:
        save_state(state=state, folder=folder)
        try:
            with multiprocessing.get_context("spawn").Pool(
                workers, initializer=open_state, initargs=(str(folder),)
            ) as pool:
                chunks = pool.map(draw_chunk, tasks)
        finally:
            shutil.rmtree(folder, ignore_errors=True)
    else:
        _STATE[:] = [state]
        chunks = [draw_chunk(t) for t in tasks]
    print(f"stage 1: {draws} seed draws in {time.time() - started:.0f} s", flush=True)
    for seed_set in state.sets:
        stage.draws[seed_set.name] = {
            arm: np.concatenate([c[f"{seed_set.name}/{arm}"] for c in chunks])
            for arm in seed_set.arms
        }
    return stage


# ---------------------------------------------------------------------------------------------
# Stage 2: contrasts
# ---------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class Contrast:
    """One contrast: arm `a` minus arm `b` (or `a` alone when `b` is empty) in one seed set."""

    label: str
    a: str
    b: str
    seed_set: str
    family: tuple[str, ...] = ()
    """The metrics of this contrast that belong to the 28-interval family."""
    drop_block: int | None = None
    """A block left out of the point and of every resample (K1-L's), or None."""


def contrast_rows(
    *,
    contrast: Contrast,
    stage: Stage1,
    scoring: Scoring,
    n_seeds: int,
    resamples: int,
    index: int,
) -> list[dict[str, object]]:
    """Return one row per metric: the point, and the 99.82% and 95% intervals."""
    full = stage.full[contrast.seed_set][contrast.a]
    sums = stage.draws[contrast.seed_set][contrast.a]
    if contrast.b:
        full = full - stage.full[contrast.seed_set][contrast.b]
        sums = sums - stage.draws[contrast.seed_set][contrast.b]
    counts = scoring.counts
    if contrast.drop_block is not None:
        keep = np.arange(N_BLOCKS) != contrast.drop_block
        full, sums, counts = full[:, keep], sums[:, :, keep], counts[:, keep]
    with np.errstate(invalid="ignore", divide="ignore"):
        values = e745_score.resample(
            full=full,
            sums=sums,
            counts=counts,
            n_seeds=n_seeds,
            resamples=resamples,
            generator=np.random.default_rng(seed=[RANDOM_SEED, index]),
        )
        point = full.sum(axis=1) / counts.sum(axis=1)
    out = []
    for m, name in enumerate(scoring.names):
        finite = values[:, m][np.isfinite(values[:, m])]
        row: dict[str, object] = {
            "label": contrast.label,
            "a": contrast.a,
            "b": contrast.b,
            "seed_set": contrast.seed_set,
            "metric": name,
            "point": float(point[m]),
            "family": name in contrast.family,
            "blocks": int(full.shape[1]),
            "nonfinite_resamples": int(values.shape[0] - finite.size),
        }
        for tag, low, high in (("9982", FAMILY_LOW, FAMILY_HIGH), ("95", LOW_95, HIGH_95)):
            lo, hi = (
                e745_score.centred(point=float(point[m]), values=finite, low=low, high=high)
                if finite.size
                else (math.nan, math.nan)
            )
            row[f"lower_{tag}"] = lo
            row[f"upper_{tag}"] = hi
        out.append(row)
    return out


def planned_contrasts(*, sets: dict[str, SeedSet], leave_out: int) -> list[Contrast]:
    """Return every planned contrast whose arms are in a seed set, and each arm's own values.

    Args:
        sets: The seed sets.
        leave_out: The block K1-L drops (the block holding most of R2's failing farm-days).

    Returns:
        The planned contrasts, in plan order.
    """
    deciding = ("B", "crps", "pin01", "T")
    wanted = [
        Contrast("K1", "TA", "R2", "30", deciding),
        Contrast("K1-L", "TA", "R2", "30", drop_block=leave_out),
        Contrast("K2", "TA", "PA", "30", ("crps",)),
        Contrast("KB1", "PB", "R2", "30", deciding),
        Contrast("K3", "TA", "PB", "30"),
        Contrast("K4", "PA", "R2", "30"),
        Contrast("K5", "R2", "PM30", "K5"),
        *(
            c
            for arm in ("C", "D", "E")
            for c in (
                Contrast(f"K{arm}1", arm, "R2", "20", deciding),
                Contrast(f"K{arm}2", arm, "PA", "20", ("crps",)),
            )
        ),
        Contrast("KF1", "F", "R2", "20", deciding),
        Contrast("KP D-PD", "D", "PD", "20"),
        Contrast("KP PD-R2", "PD", "R2", "20"),
        Contrast("KP E-PE", "E", "PE", "20"),
        Contrast("KP PE-R2", "PE", "R2", "20"),
        Contrast("K6 D-C", "D", "C", "20"),
        Contrast("K6 E-D", "E", "D", "20"),
        Contrast("K7", "F", "C", "20"),
        *(
            Contrast(f"absolute {a} ({s.name})", a, "", s.name)
            for s in sets.values()
            for a in s.arms
        ),
    ]
    return [
        c
        for c in wanted
        if c.seed_set in sets
        and c.a in sets[c.seed_set].arms
        and (not c.b or c.b in sets[c.seed_set].arms)
    ]


def interval(table: pl.DataFrame, *, label: str, metric: str) -> dict[str, float] | None:
    """Return one interval row of the contrast table, or None when the contrast was not run."""
    match = table.filter((pl.col("label") == label) & (pl.col("metric") == metric))
    return match.row(0, named=True) if match.height else None


# ---------------------------------------------------------------------------------------------
# The harm guard and the verdicts
# ---------------------------------------------------------------------------------------------


def harm_guard(
    *, table: pl.DataFrame, arm: str, label: str, r2_t: float, above_q99: float
) -> dict[str, object]:
    """Return the five conditions of the harm guard of an arm against R2, and whether all hold."""
    crps = interval(table, label=label, metric="crps")
    q01 = interval(table, label=label, metric="pin01")
    tail = interval(table, label=label, metric="T")
    if crps is None or q01 is None or tail is None:
        return {"passes": False, "reason": f"{label} was not run"}
    farms = table.filter(
        (pl.col("label") == label) & pl.col("metric").str.starts_with("crps Solar farm")
    )
    harmed = farms.filter((pl.col("point") > GUARD_FARM) & (pl.col("lower_95") > 0.0))
    conditions = {
        "crps_upper_below_0.02": crps["upper_9982"] < GUARD_CRPS,
        "crps_lower_not_above_0": crps["lower_9982"] <= 0.0,
        "q01_upper_below_0.05": q01["upper_9982"] < GUARD_Q01,
        "t_upper_below_5pct_of_r2": tail["upper_9982"] < GUARD_T_SHARE * r2_t,
        "above_q99_at_least_0.5pct": above_q99 >= GUARD_ABOVE_Q99,
        "no_farm_harmed": harmed.height == 0,
    }
    return {
        "arm": arm,
        "conditions": conditions,
        "harmed_farms": harmed["metric"].str.strip_prefix("crps ").to_list(),
        "r2_t": r2_t,
        "above_q99_percent": above_q99,
        "passes": all(conditions.values()),
    }


def design_verdict(
    *, table: pl.DataFrame, arm: str, guard: dict[str, object], controls_pass: bool
) -> str:
    """Return the verdict of arm TA, C, D, or E by the hypothesis's mapping, first match."""
    first, second = ("K1", "K2") if arm == "TA" else (f"K{arm}1", f"K{arm}2")
    b = interval(table, label=first, metric="B")
    crps = interval(table, label=first, metric="crps")
    versus_pa = interval(table, label=second, metric="crps")
    if not controls_pass:
        return "inconclusive"
    if b is None or crps is None or versus_pa is None:
        return "not fitted"
    if b["lower_9982"] > 0.0 or crps["lower_9982"] > GUARD_CRPS:
        return "refuted"
    if b["upper_9982"] < 0.0 and guard["passes"] and versus_pa["upper_9982"] < 0.0:
        return "supported"
    if b["upper_9982"] < 0.0 and guard["passes"]:
        return "partly supported"
    return "not supported"


def pb_verdict(*, table: pl.DataFrame, guard: dict[str, object], controls_pass: bool) -> str:
    """Return arm PB's line, first match."""
    b = interval(table, label="KB1", metric="B")
    crps = interval(table, label="KB1", metric="crps")
    if not controls_pass:
        return "inconclusive"
    if b is None or crps is None:
        return "not fitted"
    if b["lower_9982"] > 0.0 or crps["lower_9982"] > GUARD_CRPS:
        return "refuted"
    if b["upper_9982"] < 0.0 and guard["passes"]:
        return "supported"
    return "not supported"


def f_verdict(  # noqa: PLR0911 - the plan's first-match list
    *, table: pl.DataFrame, guard: dict[str, object], gates: dict, controls_pass: bool
) -> str:
    """Return arm F's line, first match; a gain is noted, never required."""
    if not controls_pass:
        return "inconclusive"
    bars = gates.get("bars", {})
    if not all(bars.values()) or not gates.get("anchor_gate", {}).get("passes", False):
        return "inconclusive"
    if not gates.get("activity_gate", False):
        return "inconclusive (inactive)"
    b = interval(table, label="KF1", metric="B")
    crps = interval(table, label="KF1", metric="crps")
    if b is None or crps is None:
        return "not fitted"
    if b["lower_9982"] > 0.0 or crps["lower_9982"] > GUARD_CRPS:
        return "refuted"
    if guard["passes"] and b["upper_9982"] < F_B_LIMIT:
        gain = b["upper_9982"] < 0.0 or crps["upper_9982"] < 0.0
        return "supported (does no harm" + (", with a gain)" if gain else ")")
    return "not supported"


def f_gates_text(gates: dict) -> str:
    """Return arm F's bars, anchor gate, and activity gate as one clause for F's verdict line.

    A farm is active only if it passes bar 1, so a failed bar 1 implies a failed activity gate;
    the line names both.
    """
    bars = gates.get("bars", {})
    failed = [name for name, ok in bars.items() if not ok]
    anchor = gates.get("anchor_gate", {}).get("passes", False)
    active = len(gates.get("active_farms", []))
    away = float(gates.get("headline_share_away_from_fallback", math.nan))
    return (
        f"bars failed: {', '.join(failed) or 'none'}; anchor gate "
        f"{'passes' if anchor else 'fails'}; activity gate "
        f"{'passes' if gates.get('activity_gate', False) else 'fails'} ({active} active farms, "
        f"3 needed; {100.0 * away:.1f}% of headline rows away from the fallback, 20% needed)"
    )


def equivalence(*, table: pl.DataFrame, tolerances: dict) -> dict[str, object]:
    """Return the TA-against-PB reading, first match, with each 95% half-width beside its margin."""
    crps = interval(table, label="K3", metric="crps")
    b = interval(table, label="K3", metric="B")
    if crps is None or b is None:
        return {"reading": "not run"}
    margin_crps = float(tolerances["ta_pb_margin_crps"])
    margin_b = float(tolerances["ta_pb_margin_b_points"])
    inside = (
        -margin_crps < crps["lower_95"]
        and crps["upper_95"] < margin_crps
        and -margin_b < b["lower_95"]
        and b["upper_95"] < margin_b
    )
    excludes = (
        crps["lower_95"] > 0.0
        or crps["upper_95"] < 0.0
        or b["lower_95"] > 0.0
        or b["upper_95"] < 0.0
    )
    reading = "equivalent" if inside else ("different" if excludes else "undetermined")
    return {
        "reading": reading,
        "crps_half_width": 0.5 * (crps["upper_95"] - crps["lower_95"]),
        "crps_margin": margin_crps,
        "b_half_width": 0.5 * (b["upper_95"] - b["lower_95"]),
        "b_margin": margin_b,
    }


def scale_label(*, table: pl.DataFrame, arm: str, verdict: str) -> str:
    """Return arm D's or E's line with the per-farm-scale label where the plan requires it."""
    if verdict not in ("supported", "partly supported"):
        return verdict
    control = interval(table, label=f"KP {arm}-{CAPACITY_CONTROL[arm]}", metric="B")
    if control is not None and control["upper_9982"] < 0.0:
        return verdict
    return f"{verdict}, from the per-farm scale"


# ---------------------------------------------------------------------------------------------
# Controls
# ---------------------------------------------------------------------------------------------


def margin_identity_passed(log: Path) -> tuple[bool, str]:
    """Return whether the smoke run's margin-identity fit exited 0, and the log line read."""
    if not log.exists():
        return False, f"no smoke log at {log}"
    for line in log.read_text().splitlines():
        if "--check margin-identity" in line:
            part = line.split("--check margin-identity", 1)[1].split(";", 1)[0]
            return part.rstrip().endswith("exited 0"), line.strip()
    return False, "no margin-identity line in the smoke log"


def margins_pass() -> tuple[bool, str]:
    """Return whether part 1's margin is 1.025 at all three refits."""
    try:
        margins = paths.margins_of(refits=list(paths.REFITS))
    except AssertionError as error:
        return False, str(error)
    return True, ", ".join(f"{r:%Y-%m-%d} {m:.4f}" for r, m in margins.items())


def check_pa(*, r2: analysis.Cube, pa: analysis.Cube) -> float:
    """Return the largest gap of PA from 1.025 times R2, over R2's unit, asserting it is tiny."""
    margins = paths.margins_of(refits=list(paths.REFITS))
    factor = np.asarray([margins[r] for r in paths.REFITS])[r2.refit].astype(np.float32)
    worst = 0.0
    for column, seed in enumerate(pa.seeds):
        gap = np.abs(
            pa.values[:, :, column] - r2.values[:, :, r2.seeds.index(seed)] * factor[:, None]
        )
        worst = max(worst, float(np.max(gap / r2.unit[:, None])))
    if worst > 1e-6:
        msg = f"PA differs from 1.025 times R2 by {worst} of capacity"
        raise AssertionError(msg)
    return worst


def check_export(*, name: str, served: np.ndarray, space: analysis.RowSpace) -> str:
    """Return how the exported served forecast matches the cube's, raising on a gap."""
    path = analysis.FOLDERS.served / name / "solar.parquet"
    if not path.exists():
        return f"{name}: no export to compare"
    exported = (
        pl.read_parquet(path)
        .select(*analysis.KEYS, *common.QUANTILES)
        .join(space.keys, on=analysis.KEYS, how="inner")
        .sort("row")
    )
    if exported.height != space.keys.height:
        msg = f"{name}: the export covers {exported.height} of {space.keys.height} rows"
        raise AssertionError(msg)
    capacity = np.full(space.keys.height, np.nan)
    capacity[space.base_row] = space.capacity
    rows = np.isfinite(capacity)
    gap = np.abs(exported.select(common.QUANTILES).to_numpy()[rows] - served[rows])
    worst = float(np.max(gap / capacity[rows][:, None]))
    if worst > 1e-5:
        msg = f"{name}: the export differs from the cube's served forecast by {worst} of capacity"
        raise AssertionError(msg)
    return f"{name}: export matches the cube to {worst:.2e} of capacity"


# ---------------------------------------------------------------------------------------------
# Descriptive tables
# ---------------------------------------------------------------------------------------------


def slice_masks(*, space: analysis.RowSpace, labels: dict[int, str]) -> dict[str, np.ndarray]:
    """Return part 1's slices of the headline rows, and T's rows."""
    base = space.base
    masks: dict[str, np.ndarray] = {
        "all headline rows": np.ones(base.height, dtype=bool),
        "T's rows (forecast-clear day-ahead, eligible farm-days)": space.t_rows,
        "forecast-clear day-ahead (part 1's clear flag)": base["clear"].to_numpy(),
        "forecast-cloudy": base["cloudy"].fill_null(value=False).to_numpy(),
        "forecast-clear any lead": (base["kens"] >= CLEAR_K).fill_null(value=False).to_numpy(),
    }
    for band in BANDS:
        masks[f"lead {band}"] = (base["band"] == band).to_numpy()
    for month in sorted(base["month"].unique().to_list()):
        masks[f"origin month {month}"] = (base["month"] == month).to_numpy()
    for ts_id, name in sorted(labels.items(), key=lambda kv: kv[1]):
        masks[name] = (base["time_series_id"] == ts_id).to_numpy()
    return masks


def slice_rows(
    *, served: np.ndarray, space: analysis.RowSpace, arm: str, masks: dict[str, np.ndarray]
) -> list[dict[str, object]]:
    """Return every metric of one served forecast on every slice (the tail table included)."""
    losses = row_losses(served=served, space=space)
    return [
        {"arm": arm, "slice": name, "rows": int(mask.sum())}
        | {loss: float(values[mask].mean()) for loss, values in losses.items()}
        for name, mask in masks.items()
        if mask.any()
    ]


def cap_factors(*, arm: str) -> dict[tuple[int, int], float]:
    """Return arm D's or E's cap over `unit_mw` per farm and refit: the mean exp(lambda_f)."""
    if arm not in ("D", "E"):
        return {}
    ids = analysis.series_ids(arm=arm)
    collected: dict[tuple[int, int], list[float]] = {}
    for r, refit in enumerate(paths.REFITS):
        pattern = f"refit={refit:%Y-%m-%d}_seed=[0-9][0-9][0-9].json"
        for path in sorted(paths.fit_dir(arm=arm).glob(pattern)):
            history = json.loads(path.read_text())
            for farm, location in zip(
                history["farms"], history["parameters"]["location"], strict=True
            ):
                collected.setdefault((ids[farm], r), []).append(math.exp(location))
    return {key: float(np.mean(values)) for key, values in collected.items()}


def farm_day_measures(
    *,
    served: np.ndarray,
    space: analysis.RowSpace,
    cube: analysis.Cube,
    arm: str,
    labels: dict[int, str],
) -> tuple[dict[str, object], pl.DataFrame]:
    """Return B and the descriptive farm-day measures of one served forecast, and its farm-days.

    The clip-binding share is the share of farm-days whose largest day-ahead q99 is at least 99.5%
    of the arm's cap in MW: `unit_mw` (1.025 `capacity_before` for TA, PA, and PB; `capacity_before`
    for R2, C, F, PD, and PE), times the seeds' mean exp(lambda_f) for arms D and E. Arms C, D, and
    F have no hard cap, so their share is read against the centre of the capacity. Experiment 745's
    PM30 tables carry no unit, so PM30's share is NaN.
    """
    peak = day_peaks(served=served, space=space)
    factors = cap_factors(arm=arm)
    ids = space.keys["time_series_id"].to_numpy()
    factor = np.ones(space.keys.height)
    for (ts_id, r), value in factors.items():
        factor[(ids == ts_id) & (cube.refit == r)] = value
    cap = np.full(space.days.height, -np.inf)
    if np.isfinite(cube.unit).all():
        np.maximum.at(cap, space.day_index, (cube.unit * factor)[space.day_row])
    else:
        cap[:] = np.nan
    days = space.days.select(
        *analysis.FARM_DAY, "block", "capacity_mw", "obs_peak_mw"
    ).with_columns(
        arm=pl.lit(arm),
        q99_peak_mw=pl.Series(peak),
        cap_mw=pl.Series(cap),
        fails=pl.Series(space.obs_peak > peak),
    )
    days = days.with_columns(
        gap2=(pl.col("obs_peak_mw") - pl.col("q99_peak_mw")) / pl.col("capacity_mw") * 100.0
        > GAP_POINTS,
        binding=pl.when(pl.col("cap_mw").is_finite()).then(
            pl.col("q99_peak_mw") >= CLIP_BIND_SHARE * pl.col("cap_mw")
        ),
        month=pl.col("valid_date").dt.strftime("%Y-%m"),
        farm=pl.col("time_series_id").cast(pl.Int64).replace_strict(labels, return_dtype=pl.String),
    )
    by_farm = (
        days.group_by("farm").agg(n=pl.len(), share=100.0 * pl.col("fails").mean()).sort("farm")
    )
    by_month = (
        days.group_by("month").agg(n=pl.len(), share=100.0 * pl.col("fails").mean()).sort("month")
    )
    failing = days.filter(pl.col("fails"))
    pooled = percent(days["fails"])
    measures: dict[str, object] = {
        "n": days.height,
        "failing": failing.height,
        "B_percent": pooled,
        "gap2_percent": percent(days["gap2"]),
        "binding_percent": percent(days["binding"]),
        "binding_percent_failing": percent(failing["binding"]) if failing.height else None,
        "by_farm": by_farm.rows(named=True),
        "by_month": by_month.rows(named=True),
        "meets_part1_bar": pooled <= BAR_POOLED
        and all(
            r["share"] <= BAR_FARM for r in by_farm.rows(named=True) if r["n"] >= BAR_FARM_MIN_DAYS
        ),
        "failing_blocks": int(failing["block"].n_unique()),
    }
    measures |= time_aligned(served=served, space=space)
    return measures, days


def percent(values: pl.Series) -> float:
    """Return the share of True values in percent over the non-null values, or NaN if none."""
    array = values.drop_nulls().to_numpy().astype(np.float64)
    return 100.0 * float(array.mean()) if array.size else math.nan


def time_aligned(*, served: np.ndarray, space: analysis.RowSpace) -> dict[str, object]:
    """Return the share of forecast-clear farm-days with any half-hour above its own q99.

    Day-ahead reads T's rows (the `clear` rows of the 477 eligible farm-days); leads of 2 to 7
    days read the headline rows with K_ens at least 0.75 and a lead of 1.5 to 7.5 days from the
    origin.
    """
    q99 = served[space.base_row, -1] / space.capacity
    frame = space.base.select(*analysis.FARM_DAY, "kens", "valid_time").with_columns(
        above=pl.Series(space.actual > q99),
        lead=analysis.lead_days(),
        t_row=pl.Series(space.t_rows),
    )
    out: dict[str, object] = {}
    for name, keep in (
        ("aligned_day_ahead", pl.col("t_row")),
        (
            "aligned_2_to_7_days",
            (pl.col("kens") >= CLEAR_K).fill_null(value=False)
            & (pl.col("lead") >= ALIGNED_LEADS[0])
            & (pl.col("lead") < ALIGNED_LEADS[1]),
        ),
    ):
        grouped = frame.filter(keep).group_by(analysis.FARM_DAY).agg(any=pl.col("above").any())
        out[f"{name}_n"] = grouped.height
        out[f"{name}_percent"] = percent(grouped["any"])
    return out


def capacity_parameters(*, labels: dict[int, str]) -> pl.DataFrame:
    """Return every learned capacity parameter at the stored epoch and at the last epoch."""
    rows = []
    for arm in ("C", "D", "E", "F"):
        folder = paths.fit_dir(arm=arm)
        if not folder.exists():
            continue
        ids = analysis.series_ids(arm=arm) if any(folder.glob("*.parquet")) else {}
        for path in sorted(folder.glob("refit=*_seed=[0-9][0-9][0-9].json")):
            history = json.loads(path.read_text())
            stored = history.get("parameters") or {}
            last = (history.get("parameters_per_epoch") or [{}])[-1]
            refit, seed = path.stem.removeprefix("refit=").split("_seed=")
            for name, values in stored.items():
                for f, farm in enumerate(history.get("farms", [])):
                    value = float(values[f])
                    final = float(last.get(name, values)[f])
                    rows.append(
                        {
                            "arm": arm,
                            "refit": refit,
                            "seed": int(seed),
                            "farm": labels.get(ids.get(farm, -1), "unmapped"),
                            "parameter": name,
                            "stored": value,
                            "last_epoch": final,
                            "not_converged": abs(value - final) > paths.NOT_CONVERGED,
                            "at_bound": name == "location"
                            and abs(value) >= paths.LOCATION_BOUND - paths.LOCATION_BOUND_FLAG,
                            "best_epoch": int(history.get("best_epoch", 0)),
                        }
                    )
    return pl.DataFrame(rows)


def smallest_component_lines() -> list[str]:
    """Return the smallest fitted mixture component standard deviation per capacity arm.

    The fit's history records `smallest_component_sd` (over the target rows of one refit and
    seed) once the fit script carries the deliverable patch; a fit without it is counted.
    """
    lines = []
    for arm in ("C", "D", "E", "F"):
        found: list[float] = []
        missing = 0
        for path in sorted(paths.fit_dir(arm=arm).glob("refit=*_seed=[0-9][0-9][0-9].json")):
            value = json.loads(path.read_text()).get("smallest_component_sd")
            if value is None:
                missing += 1
            else:
                found.append(float(value))
        lines.append(
            f"arm {arm}: smallest fitted component standard deviation "
            + (f"{min(found):.5f} over {len(found)} fits" if found else "not recorded")
            + (f"; {missing} fits do not record it" if missing else "")
        )
    return lines


# ---------------------------------------------------------------------------------------------
# The report
# ---------------------------------------------------------------------------------------------


def shown(row: dict[str, float] | None, *, tag: str = "9982") -> str:
    """Return a point and its interval as text, or "not run"."""
    if row is None:
        return "not run"
    return f"{row['point']:+.4f} [{row[f'lower_{tag}']:+.4f}, {row[f'upper_{tag}']:+.4f}]"


def contrast_lines(
    *, table: pl.DataFrame, label: str, metrics: tuple[str, ...], tag: str
) -> list[str]:
    """Return one line per metric of a contrast, with the change in the median's MAE beside it."""
    mae = interval(table, label=label, metric="mae")
    lines = []
    for metric in metrics:
        row = interval(table, label=label, metric=metric)
        missing = int(row["nonfinite_resamples"]) if row is not None else 0
        lines.append(
            f"  {label} {metric} ({'99.82' if tag == '9982' else '95'}%): "
            f"{shown(row, tag=tag)}"
            + (f"   (MAE of the median {shown(mae, tag=tag)})" if metric == metrics[0] else "")
            + (
                f"   [{missing} resamples non-finite (a drawn set of blocks with no row); the "
                "interval reads the rest]"
                if missing
                else ""
            )
        )
    return lines


def frame_text(frame: pl.DataFrame) -> str:
    """Return a table as text with every row shown."""
    with pl.Config(tbl_rows=5000, tbl_cols=40, float_precision=4, tbl_width_chars=250):
        return str(frame)


@dataclass(frozen=True)
class Inputs:
    """The stored facts the scorer reads besides the arms' tables."""

    tolerances: dict
    reproduce: dict
    gates: dict
    identifiability: dict
    labels: dict[int, str]


def read_inputs() -> Inputs:
    """Return the frozen tolerances, the reproduction, the gates, the checks, and the labels."""
    return Inputs(
        tolerances=json.loads((paths.DATA_DIR / paths.FROZEN_TOLERANCES).read_text()),
        reproduce=json.loads((paths.CHECKS_DIR / "reproduce.json").read_text()),
        gates=json.loads((paths.CAPACITY_DIR / "gates.json").read_text()),
        identifiability=json.loads((paths.IDENTIFIABILITY_DIR / "verdict.json").read_text()),
        labels=analysis.labels(),
    )


def seed_sets(*, arms: tuple[str, ...]) -> tuple[dict[str, SeedSet], dict[str, tuple[int, ...]]]:
    """Return the seed sets of the arms with complete tables, and each arm's complete seeds.

    The plan's set rule: every arm of a set uses the same drawn seed indices, so a set's seeds
    are the seeds of its pool (100 to 129, or 100 to 119) complete at all three refits for every
    one of its arms, and the slowest arm sets the count for the whole set (`seed_set_lines` names
    it). An arm with fewer than two complete seeds is left out as not fitted.
    """
    complete = {
        arm: analysis.complete_seeds(arm=arm, seeds=analysis.CUBE_SEEDS[arm])
        for arm in (*arms, "PM30")
    }
    usable = {arm for arm, seeds in complete.items() if len(seeds) >= 2}
    sets: dict[str, SeedSet] = {}
    for name, members, pool in (
        ("30", analysis.SET_30, analysis.SEEDS_30),
        ("20", analysis.SET_20, analysis.SEEDS_20),
    ):
        present = tuple(a for a in members if a in usable and a in arms)
        if "R2" not in present or len(present) < 2:
            continue
        if name == "20" and not set(present) - {"R2", "PA"}:
            continue
        seeds = tuple(s for s in pool if all(s in complete[a] for a in present))
        sets[name] = SeedSet(name=name, seeds=seeds, groups=(present,))
    if {"R2", "PM30"} <= usable and "R2" in arms:
        seeds = tuple(s for s in analysis.SEEDS_30 if s in complete["R2"] and s in complete["PM30"])
        sets["K5"] = SeedSet(name="K5", seeds=seeds, groups=(("R2",), ("PM30",)))
    return sets, complete


def seed_set_lines(*, sets: dict[str, SeedSet], complete: dict[str, tuple[int, ...]]) -> list[str]:
    """Return, per set, its arms, the seeds every arm of it uses, and the arms that limit them."""
    lines = []
    for s in sets.values():
        pool = analysis.SEEDS_20 if s.name == "20" else analysis.SEEDS_30
        short = [
            f"{arm} ({sum(x in complete[arm] for x in pool)})"
            for arm in s.arms
            if not set(pool) <= set(complete[arm])
        ]
        lines.append(
            f"seed set {s.name}: arms {', '.join(s.arms)}; each uses the same {len(s.seeds)} of "
            f"the pool's {len(pool)} seeds ({', '.join(map(str, s.seeds))}); "
            + (
                "limited by the arms with fewer complete seeds: " + ", ".join(short)
                if short
                else "every arm complete"
            )
        )
    return lines


def draw_picks(*, sets: dict[str, SeedSet], draws: int) -> dict[str, list[np.ndarray]]:
    """Return, per set and group, the seed indices of every draw (with replacement)."""
    generator = np.random.default_rng(seed=RANDOM_SEED)
    return {
        name: [generator.integers(0, len(s.seeds), size=(draws, len(s.seeds))) for _ in s.groups]
        for name, s in sets.items()
    }


def control_section(
    *, space: analysis.RowSpace, r2: analysis.Cube, smoke_log: Path
) -> tuple[bool, list[str], int]:
    """Return whether the three stopping controls pass, their report lines, and K1-L's block."""
    margins_ok, margins_text = margins_pass()
    identity_ok, identity_text = margin_identity_passed(smoke_log)
    weights = np.full(len(r2.seeds), 1.0 / len(r2.seeds))
    served = analysis.served(cube=r2, weights=weights, zero=space.zero)
    fails = space.obs_peak > day_peaks(served=served, space=space)
    day_block = space.days["block"].cast(pl.Int32).to_numpy()
    per_block = np.bincount(day_block[fails], minlength=N_BLOCKS)
    failing_blocks = int((per_block > 0).sum())
    clear_blocks = np.bincount(
        space.base["block"].cast(pl.Int32).to_numpy()[space.t_rows], minlength=N_BLOCKS
    )
    t_days = space.base.filter(pl.Series(space.t_rows)).select(analysis.FARM_DAY).unique().height
    day_blocks = np.bincount(day_block, minlength=N_BLOCKS)
    blocks_ok = (
        failing_blocks >= MIN_FAILING_BLOCKS and (clear_blocks > 0).all() and (day_blocks > 0).all()
    )
    leave_out = int(np.argmax(per_block))
    lines = [
        "== Controls (the run stops at `inconclusive` if one fails)",
        f"margins: {'pass' if margins_ok else 'FAIL'} ({margins_text})",
        (
            f"margin known answer on the smoke test: {'pass' if identity_ok else 'FAIL'} "
            f"({identity_text})"
        ),
        (
            f"blocks: {'pass' if blocks_ok else 'FAIL'}: R2's failing farm-days fall in "
            f"{failing_blocks} of {N_BLOCKS} blocks (at least {MIN_FAILING_BLOCKS} needed); "
            f"blocks with a row of T {int((clear_blocks > 0).sum())}, "
            f"with a scored farm-day {int((day_blocks > 0).sum())}"
        ),
        (
            f"T reads {int(space.t_rows.sum())} headline rows on {t_days} eligible farm-days "
            f"(part 1's `clear` flag marks {int(space.base['clear'].sum())} rows); B reads "
            f"{space.days.height} farm-days"
        ),
        (
            f"K1-L leaves out block {leave_out} and resamples the other {N_BLOCKS - 1}; the "
            f"block holds {int(per_block[leave_out])} of R2's {int(fails.sum())} failing farm-days"
        ),
    ]
    return bool(margins_ok and identity_ok and blocks_ok), lines, leave_out


def loss_masks(*, space: analysis.RowSpace, months: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Return the headline rows and the farm-days that fall in a real-loss farm-month."""
    lost = months.filter(pl.col("loss")).select("time_series_id", "month").with_columns(lost=True)
    rows = (
        space.base.select(
            "time_series_id",
            month=(pl.col("valid_time") - pl.duration(minutes=15)).dt.strftime("%Y-%m"),
        )
        .join(lost, on=["time_series_id", "month"], how="left", maintain_order="left")["lost"]
        .fill_null(value=False)
        .to_numpy()
    )
    days = (
        space.days.select("time_series_id", month=pl.col("valid_date").dt.strftime("%Y-%m"))
        .join(lost, on=["time_series_id", "month"], how="left", maintain_order="left")["lost"]
        .fill_null(value=False)
        .to_numpy()
    )
    return rows, days


def verdict_section(
    *,
    table: pl.DataFrame,
    sets: dict[str, SeedSet],
    inputs: Inputs,
    controls_pass: bool,
) -> tuple[dict[str, object], list[str]]:
    """Return every arm's harm guard and verdict line, and their report lines."""
    guards: dict[str, dict[str, object]] = {}
    verdicts: dict[str, str] = {}
    for arm, label, set_name in (
        ("TA", "K1", "30"),
        ("PB", "KB1", "30"),
        ("C", "KC1", "20"),
        ("D", "KD1", "20"),
        ("E", "KE1", "20"),
        ("F", "KF1", "20"),
    ):
        r2_t = interval(table, label=f"absolute R2 ({set_name})", metric="T")
        above = interval(table, label=f"absolute {arm} ({set_name})", metric="above_q99")
        guards[arm] = (
            harm_guard(
                table=table,
                arm=arm,
                label=label,
                r2_t=float(r2_t["point"]),
                above_q99=float(above["point"]),
            )
            if r2_t is not None and above is not None
            else {"passes": False, "reason": "not fitted"}
        )
    for arm in DESIGN_ARMS:
        verdict = design_verdict(
            table=table, arm=arm, guard=guards[arm], controls_pass=controls_pass
        )
        if arm == "D" and not inputs.identifiability.get("d_fits", False):
            verdict = "inconclusive (scale check failed)"
        elif arm == "E" and not inputs.identifiability["arms"]["E"].get("passes", False):
            verdict = f"inconclusive (scale check failed); descriptive reading {verdict}"
        elif arm in CAPACITY_CONTROL:
            verdict = scale_label(table=table, arm=arm, verdict=verdict)
        verdicts[arm] = verdict
    verdicts["PB"] = pb_verdict(table=table, guard=guards["PB"], controls_pass=controls_pass)
    verdicts["F"] = f_verdict(
        table=table, guard=guards["F"], gates=inputs.gates, controls_pass=controls_pass
    )
    equivalent = equivalence(table=table, tolerances=inputs.tolerances)
    lines = ["== Harm guards (each arm against R2 of its seed set)"]
    for arm, guard in guards.items():
        lines.append(f"{arm}: {'passes' if guard['passes'] else 'fails'}; {json.dumps(guard)}")
    lines.append("== Verdict lines, first match")
    lines.append(f"hypothesis (arm TA): {verdicts['TA']}")
    lines += [f"arm {arm}: {verdicts[arm]}" for arm in ("PB", "C", "D", "E")]
    lines.append(f"arm F: {verdicts['F']} ({f_gates_text(inputs.gates)})")
    lines.append(f"TA against PB: {json.dumps(equivalent)}")
    if verdicts["TA"] in ("supported", "partly supported"):
        lines.append(
            "The reading rests on the farm-days part 1 already used; a port needs confirmation "
            "on valid times from 2026-07-01."
        )
    return {
        "guards": guards,
        "verdicts": verdicts,
        "f_gates": f_gates_text(inputs.gates),
        "ta_against_pb": equivalent,
    }, lines


def outside_lines(*, table: pl.DataFrame, inputs: Inputs, months: pl.DataFrame) -> list[str]:
    """Return the outside contrasts' lines, in the plan's order."""
    lines = ["== Outside the family"]
    lines += contrast_lines(table=table, label="K1-L", metrics=("B",), tag="9982")
    lines += contrast_lines(table=table, label="K2", metrics=("B", "T"), tag="9982")
    lines += contrast_lines(table=table, label="K3", metrics=("B", "crps", "T"), tag="95")
    lines += contrast_lines(table=table, label="K4", metrics=("B", "crps", "T"), tag="9982")
    lines += contrast_lines(table=table, label="K4", metrics=("B", "crps", "T"), tag="95")
    for label in ("KP D-PD", "KP PD-R2", "KP E-PE", "KP PE-R2", "K6 D-C", "K6 E-D", "K7"):
        lines += contrast_lines(table=table, label=label, metrics=("B", "crps", "T"), tag="9982")
    lost = months.filter(pl.col("loss"))
    lines.append(f"real-loss farm-months: {lost.height}")
    if lost.height:
        lines += contrast_lines(
            table=table, label="KF1", metrics=("crps loss", "B loss", "T loss"), tag="95"
        )
    return lines


def flag_lines(*, slices: pl.DataFrame, pairs: list[tuple[str, str]]) -> list[str]:
    """Return each arm's CRPS difference against R2 per farm and per lead band, flagged > 0.05."""
    lines = ["== CRPS minus R2's per farm and per lead band (flag: worse by more than 0.05)"]
    for arm, reference in pairs:
        joined = (
            slices.filter(pl.col("arm") == arm)
            .select("slice", crps="crps")
            .join(
                slices.filter(pl.col("arm") == reference).select("slice", reference="crps"),
                on="slice",
            )
            .filter(
                pl.col("slice").str.starts_with("Solar farm")
                | pl.col("slice").str.starts_with("lead ")
            )
            .with_columns(difference=pl.col("crps") - pl.col("reference"))
        )
        for row in joined.iter_rows(named=True):
            flag = "  FLAG" if row["difference"] > FLAG_CRPS else ""
            lines.append(f"{arm} - {reference} {row['slice']}: {row['difference']:+.4f}{flag}")
    return lines


def display_name(*, arm: str, set_name: str) -> str:
    """Return an arm's name in the descriptive tables: R2 and PA of the 20-seed set get "-20"."""
    return f"{arm}-20" if set_name == "20" and arm in ("R2", "PA") else arm


def stamp_of(*, sets: dict[str, SeedSet], args: argparse.Namespace) -> str:
    """Return the code stamp over the scripts, the options, every input file, and the smoke log.

    The smoke log enters as its margin-identity line, the record the margin known answer reads.
    """
    _, identity_line = margin_identity_passed(args.smoke_log)
    files = [
        path
        for s in sets.values()
        for arm in s.arms
        for path in analysis.table_files(arm=arm, seeds=s.seeds)
    ]
    files += [
        paths.E775_BASE_ROWS_PATH,
        paths.E775_FARM_DAYS_PATH,
        paths.E775_LABELS_PATH,
        paths.DATA_DIR / paths.FROZEN_TOLERANCES,
        paths.CHECKS_DIR / "reproduce.json",
        paths.CAPACITY_DIR / "gates.json",
        paths.IDENTIFIABILITY_DIR / "verdict.json",
    ]
    return e745_paths.code_stamp(
        scripts=[
            Path(__file__),
            analysis.ANALYSIS_DIR / "e00777_analysis_common.py",
            paths.CODE_DIR / "e00777_common.py",
            Path(e745_score.__file__),
            Path(common.__file__),
        ],
        options=f"draws={args.draws} resamples={args.resamples} random_seed={RANDOM_SEED} "
        f"sets={[(s.name, s.seeds, s.groups) for s in sets.values()]} "
        f"margin_identity={identity_line!r} inputs="
        + paths.inputs_digest(files=sorted(set(files))),
    )


def main() -> None:  # noqa: PLR0912, PLR0915 - one linear report
    """Score every arm with complete tables and write the report, or print it only."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--draws", type=int, default=DRAWS)
    parser.add_argument("--resamples", type=int, default=RESAMPLES)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument(
        "--arms", nargs="+", choices=list(analysis.ARMS), default=list(analysis.ARMS)
    )
    parser.add_argument("--smoke-log", type=Path, default=DEFAULT_SMOKE_LOG)
    parser.add_argument("--check-dir", type=Path, default=None)
    args = parser.parse_args()
    if paths.IS_SMOKE:
        parser.error("the analysis reads part 1's headline rows; run without E00777_DATA_DIR")
    if args.check_dir is not None:
        analysis.use_check_dir(args.check_dir)
    else:
        if (args.draws, args.resamples) != (DRAWS, RESAMPLES):
            parser.error("a written score uses the plan's 2,000 draws and 40,000 resamples")
        paths.require_marker(phase="score", data_files=MARKER_FILES)
    inputs = read_inputs()
    sets, complete = seed_sets(arms=tuple(args.arms))
    if "30" not in sets and "20" not in sets:
        parser.error("R2 and at least one other arm need complete tables")
    outputs = [analysis.FOLDERS.scores / name for name in OUTPUT_NAMES]
    stamp = ""
    if not analysis.FOLDERS.check:
        stamp = stamp_of(sets=sets, args=args)
        if not paths.claim_outputs(outputs=outputs, stamp=stamp):
            print("the scores exist with this stamp; kept", flush=True)
            return
    report = [
        f"experiment 777 score; draws {args.draws}, resamples {args.resamples}"
        + (
            "; CHECK RUN, decides nothing"
            if (args.draws, args.resamples) != (DRAWS, RESAMPLES)
            else ""
        ),
        "complete seeds per arm: " + ", ".join(f"{a} {len(s)}" for a, s in complete.items()),
        *seed_set_lines(sets=sets, complete=complete),
        "not fitted: "
        + ", ".join(a for a in analysis.ARMS if not any(a in s.arms for s in sets.values())),
    ]
    space = analysis.row_space(reference=paths.fit_dir(arm="R2"))
    cubes: dict[str, analysis.Cube] = {}
    for arm in {a for s in sets.values() for a in s.arms}:
        seeds = tuple(s for s in analysis.CUBE_SEEDS[arm] if s in complete[arm])
        cubes[arm] = analysis.arm_cube(arm=arm, seeds=seeds, space=space)
        print(f"cube {arm}: {len(seeds)} seeds", flush=True)
    controls_pass, lines, leave_out = control_section(
        space=space, r2=cubes["R2"], smoke_log=args.smoke_log
    )
    report += lines
    if "PA" in cubes:
        report.append(
            f"PA is 1.025 times R2 to {check_pa(r2=cubes['R2'], pa=cubes['PA']):.1e} of capacity"
        )
    months = analysis.real_loss_months()
    if not controls_pass:
        report.append("A control failed: every verdict is `inconclusive` and no arm is read.")
        verdict: dict[str, object] = {
            "controls_pass": False,
            "verdicts": dict.fromkeys(analysis.ARMS, "inconclusive"),
        }
        finish(report=report, verdict=verdict, tables={}, outputs=outputs, stamp=stamp, args=args)
        return
    loss_rows, loss_days = loss_masks(space=space, months=months)
    scoring = scoring_of(
        space=space,
        loss_rows=loss_rows,
        loss_days=loss_days,
        labels=inputs.labels,
    )
    state = State(
        cubes={arm: cube.values for arm, cube in cubes.items()},
        cube_seeds={arm: cube.seeds for arm, cube in cubes.items()},
        space=space,
        scoring=scoring,
        sets=tuple(sets.values()),
        picks=draw_picks(sets=sets, draws=args.draws),
    )
    stage = run_stage1(
        state=state,
        draws=args.draws,
        workers=args.workers,
        folder=analysis.FOLDERS.scores / "stage1_work",
    )
    if "K5" in sets:
        r2_crps = stage.full["K5"]["R2"][0].sum() / scoring.counts[0].sum()
        r2_b = (
            stage.full["K5"]["R2"][scoring.names.index("B")].sum()
            / scoring.counts[scoring.names.index("B")].sum()
        )
        report.append(
            f"R2's all-seeds CRPS and B match checks/reproduce.json: "
            f"{abs(r2_crps - inputs.reproduce['r2_crps']):.1e} and "
            f"{abs(r2_b - inputs.reproduce['r2_b_percent']):.1e}"
        )
        if abs(r2_crps - inputs.reproduce["r2_crps"]) > 1e-6:
            msg = "R2's all-seeds CRPS differs from the reproduce phase's"
            raise AssertionError(msg)
    started = time.time()
    rows: list[dict[str, object]] = []
    for index, contrast in enumerate(planned_contrasts(sets=sets, leave_out=leave_out)):
        rows += contrast_rows(
            contrast=contrast,
            stage=stage,
            scoring=scoring,
            n_seeds=len(sets[contrast.seed_set].seeds),
            resamples=args.resamples,
            index=index,
        )
    table = pl.DataFrame(rows)
    print(f"stage 2 in {time.time() - started:.0f} s", flush=True)
    family = table.filter(pl.col("family"))
    report.append(
        f"== The deciding family: {family.height} of {FAMILY_SIZE} intervals run, at 99.82%"
    )
    for label in ("K1", "K2", "KB1", "KC1", "KC2", "KD1", "KD2", "KE1", "KE2", "KF1"):
        metrics = tuple(family.filter(pl.col("label") == label)["metric"].to_list())
        report += (
            contrast_lines(table=table, label=label, metrics=metrics, tag="9982")
            if metrics
            else [f"  {label}: not fitted"]
        )
    k5 = interval(table, label="K5", metric="crps")
    report.append("== K5 (R2 minus stored PM30, 95%, seeds drawn independently)")
    report += contrast_lines(table=table, label="K5", metrics=("crps", "B"), tag="95")
    if k5 is not None and abs(k5["point"]) > float(
        inputs.tolerances["reproduction_tolerance_crps"]
    ):
        report.append("  R2 does not reproduce PM30")
    verdict, lines = verdict_section(
        table=table, sets=sets, inputs=inputs, controls_pass=controls_pass
    )
    report += lines
    report += outside_lines(table=table, inputs=inputs, months=months)
    masks = slice_masks(space=space, labels=inputs.labels)
    slice_list: list[dict[str, object]] = []
    measures: dict[str, object] = {}
    day_frames = []
    for s in sets.values():
        for arm in s.arms:
            name = display_name(arm=arm, set_name=s.name)
            if name in measures:
                continue
            cube = cubes[arm]
            weights = weights_of(cube_seeds=cube.seeds, seeds=s.seeds, pick=np.arange(len(s.seeds)))
            served = analysis.served(cube=cube, weights=weights, zero=space.zero)
            if arm != "PM30" and s.name != "K5":
                report.append(check_export(name=name, served=served, space=space))
            slice_list += slice_rows(served=served, space=space, arm=name, masks=masks)
            measures[name], days = farm_day_measures(
                served=served, space=space, cube=cube, arm=name, labels=inputs.labels
            )
            day_frames.append(days)
    slices = pl.DataFrame(slice_list)
    pairs = [
        (display_name(arm=a, set_name=s.name), display_name(arm="R2", set_name=s.name))
        for s in sets.values()
        if s.name != "K5"
        for a in s.arms
        if a != "R2"
    ]
    report += flag_lines(slices=slices, pairs=pairs)
    report.append("== Every metric by slice (points of capacity; coverage and shares in percent)")
    report.append(frame_text(slices))
    report.append(
        "== Farm-day measures: B, gap of 2 points, clip binding, part 1's bar, time-aligned"
    )
    for name, values in measures.items():
        report.append(f"{name}: {json.dumps(values, default=str)}")
    report.append("== Real-loss farm-months (exploratory)")
    report.append(
        frame_text(
            months.with_columns(
                farm=pl.col("time_series_id")
                .cast(pl.Int64)
                .replace_strict(inputs.labels, return_dtype=pl.String)
            ).drop("time_series_id")
        )
    )
    parameters = capacity_parameters(labels=inputs.labels)
    report.append("== Learned capacity parameters (stored epoch and last epoch)")
    report += smallest_component_lines()
    if parameters.height:
        report.append(
            frame_text(
                parameters.group_by("arm", "refit", "farm", "parameter")
                .agg(
                    stored_mean=pl.col("stored").mean(),
                    stored_min=pl.col("stored").min(),
                    stored_max=pl.col("stored").max(),
                    scale_mean=pl.col("stored").exp().mean(),
                    not_converged=pl.col("not_converged").sum(),
                    at_bound=pl.col("at_bound").sum(),
                    seeds=pl.len(),
                )
                .sort("arm", "refit", "farm", "parameter")
            )
        )
    report.append(
        "arm C's spread not identified at: "
        + ", ".join(str(f) for f in inputs.identifiability.get("c_not_identified", []))
        + " (fit-table series names; the farm column above maps them to part 1's labels)"
    )
    verdict |= {
        "controls_pass": True,
        "check_run": (args.draws, args.resamples) != (DRAWS, RESAMPLES),
    }
    finish(
        report=report,
        verdict=verdict,
        tables={
            "contrasts.parquet": table,
            "slices.parquet": slices,
            "farm_days.parquet": pl.concat(day_frames),
            "capacity_parameters.parquet": parameters,
            "real_loss_months.parquet": months,
        },
        outputs=outputs,
        stamp=stamp,
        args=args,
        measures=measures,
        stage=stage,
    )


def finish(
    *,
    report: list[str],
    verdict: dict[str, object],
    tables: dict[str, pl.DataFrame],
    outputs: list[Path],
    stamp: str,
    args: argparse.Namespace,
    measures: dict[str, object] | None = None,
    stage: Stage1 | None = None,
) -> None:
    """Print the report, write every output, and stamp them unless this is a check run."""
    text = "\n".join(report)
    print(text, flush=True)
    for name, frame in tables.items():
        paths.write_parquet(path=analysis.FOLDERS.scores / name, frame=frame)
    paths.write_json(path=analysis.FOLDERS.scores / "measures.json", payload=measures or {})
    arrays = {
        f"{set_name}__{arm}__{kind}": values
        for kind, store in (
            ("full", stage.full if stage else {}),
            ("draws", stage.draws if stage else {}),
        )
        for set_name, by_arm in store.items()
        for arm, values in by_arm.items()
    }
    analysis.FOLDERS.scores.mkdir(parents=True, exist_ok=True)
    temporary = analysis.FOLDERS.scores / "draws.tmp.npz"
    np.savez_compressed(temporary, allow_pickle=False, **arrays)
    temporary.replace(analysis.FOLDERS.scores / "draws.npz")
    paths.write_json(
        path=analysis.FOLDERS.scores / "verdict.json", payload=verdict | {"stamp": stamp}
    )
    report_path = analysis.FOLDERS.scores / "score_report.txt"
    temporary_report = report_path.with_suffix(".tmp")
    temporary_report.write_text(text + "\n")
    temporary_report.replace(report_path)
    if not analysis.FOLDERS.check:
        paths.stamp_outputs(outputs=[p for p in outputs if p.exists()], stamp=stamp)


if __name__ == "__main__":
    if "--check-dir" in sys.argv:
        main()
    else:
        paths.guarded_main(main)
