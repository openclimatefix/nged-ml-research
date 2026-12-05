# ruff: noqa: E402
"""Score experiment 745's solar or wind arms by the decision rule in the result's front matter.

The estimand is the served forecast: the mean of an arm's seeds' quantiles, level by level, sorted,
then for solar the night clamp. Every number here is printed in the order the decision rule
needs, and every number before this script's final run is interim.

**Rows.** Solar: the daylight half-hours of arm PM (sun above the horizon at the half-hour's
midpoint) with a valid time before 2026-07-01 that every arm and the climatology cover; arm C30
serves zero on the few of these rows its window rule leaves dark, as its export does. Wind: every
half-hour with a valid time before 2026-07-01, with experiment 210's idle mask, as experiment 666
scores wind. Lead bands are days 1, 2-3, 4-7, and 8-14 from the 12:00 UTC origin, and blocks are
14-day blocks of origins.

**Deciding contrast.** D = new minus control (PM30 - C30, or WS20 - WC20) in overall CRPS, points
of capacity. Its interval comes from 2,000 seed draws (n seed indices with replacement, the same
indices in both arms, n the arm's seed count), each draw's per-block CRPS sums stored, and 40,000
resamples each pairing a random stored draw with a draw of blocks with replacement. Each resample's
seed deviation (the drawn seeds' value minus all seeds' value on the same blocks) is inflated by
sqrt(n / (n - 1)). The interval is centred on D: U = D + (95th percentile - mean of the resamples)
and L = D - (mean - 5th percentile). The secondary contrasts (normalised MAE of the median overall,
CRPS in each lead band) use the same resamples at two-sided 99%, each against M scaled by the
control arm's ratio of that metric to its overall CRPS. The placebo compares the control arm's two
seed halves (solar 100-114 against 115-129; wind 100-109 against 110-119), drawing each half's
seeds independently, at two-sided 95%. Solar also reports PMw10 - C30 and PM30 - PMw10 at 95%
with each arm's seeds drawn independently.

**Verdict, first match:** (a) the step gate fails in a cell not attributed to production's
shortwave rescale by phase S2 (solar), or the corner gate or the one-sided step check fails (wind):
`refuted`; (b) the placebo interval excludes zero: `inconclusive`; (c) L >= M: `refuted`; (d) U >=
M: `inconclusive`; (e) U < M: `supported`, or `partly supported` when a secondary contrast's lower
end is at or above its scaled margin. The outcome that rule (c) to (e) alone would give, without
rule (b), is printed beside it.

**Gates.** Solar: the paired step gate is `e00745_gate.paired_gate`, PM30 against IX30, with the
seed terms from `e00745_gate.permutation_terms`: 200 random matched splits of the sixty seeds, each
mix holding fifteen PM30 and fifteen IX30 seeds. Per cell, the scale of R_delta and the scale of
the largest absolute mean signed delta H at one edge clock time are their medians over the splits.
A split's score is its largest statistic-to-scale ratio over the six cells and two criteria, and
the multiplier T is the 95th percentile of the scores. A scale whose median is not above zero is
the median of the absolute values (the visibility floor if that is at most 1e-6), and the report
names every such cell. The R seed term is T times the R scale, and the edge seed term is T times
the edge scale. The cell passes when R_delta is at most the R floor and that largest edge mean is
at most the edge floor, which uses the edge seed term and the largest half-width of the edge means'
block intervals.
Before it, the script prints the reported form that gates nothing, PM30's R_edge against 10% of
C30's plus the floor; after it, the positive control, C30 against IX30 with the same seed terms
(gates nothing; it should fail in every 3-hourly cell), PM30 against experiment 742's stored
three-seed arm IX file with no seed term, and each disjoint three-seed subset of PM30 against that
file. Wind: the step check is
`e00745_gate.one_sided_check`, WS20's own R_edge at most WC20's own R_edge plus WS20's floor in
every cell; the paired form, with its mean signed delta H at each edge clock time, is printed and
gates nothing, because H counts a corner that WS20 removes as a step. The wind corner gate reads
`e00745_kinks`'s corner excess K: WS20's edge excess Ef_K_edge at most 25% of WC20's plus a floor,
and its largest excess at one stamp at most 25% of WC20's largest plus the floor. The floor, in K
units, is the largest of 0.1, the half-width of WS20's 95% block interval of Ef_K_edge, and the
difference in Ef_K_edge between WC20's two seed halves. PM30 - IX30 in overall CRPS is reported with
a two-sided 95% interval from paired seeds and decides nothing.

**Seed count.** For each k in 1, 3, 5, 10, 20, and for solar 30, the point is the mean CRPS of the
served k-seed forecast over 20 random subsets of k of the arm's real seeds, drawn without
replacement. The intervals come from 500 draws: each draw resamples the seeds with replacement and
the 14-day blocks with replacement, takes 20 subsets of k positions without replacement within the
drawn seeds, and records the gain from each k to the next size up. Eight worker processes run on
cores 0 to 7. `--time-curve` times one draw on experiment 743's arm S and prints the estimate.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug>:ml-experiments/00743-<slug> \
        OMP_NUM_THREADS=1 systemd-run --user --scope -p MemoryMax=32G -p MemorySwapMax=0 \
        taskset -c 0-7 uv run --no-sync python ml-experiments/00745-*/e00745_score.py \
        --technology solar [--smoke]
"""

import argparse
import json
import math
import os
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from datetime import timedelta
from pathlib import Path
from typing import Final, Literal

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import itertools

import e00666_common as common
import e00666_score as score666
import e00666_solar_fit as solar_fit
import e00742_score as e742  # ty: ignore[unresolved-import]
import e00743_common as e743_paths  # ty: ignore[unresolved-import]
import e00743_score as e743  # ty: ignore[unresolved-import]
import e00745_common as paths
import e00745_export as export
import e00745_gate as gate
import e00745_kinks as kinks
import numpy as np
import polars as pl
from studies.pv_dataset import wind_sites

paths.require_attributes(
    required={
        common: ("QUANTILES", "LEVELS", "RUN_TO_PUBLICATION_HOURS"),
        score666: ("prepare",),
        solar_fit: ("REFITS",),
        e742: ("KEYS", "HEADLINE_END", "scored_rows", "per_row_losses", "climatology", "lead_band"),
        e743: ("seed_forecasts", "check_seeds", "draw_counts"),
        e743_paths: ("FIT_DIR",),
        kinks: (
            "Source",
            "load_knots",
            "cell_sums",
            "bootstrap_profiles",
            "summarise",
            "own_control_share",
            "BANDS",
            "VISIBILITY_FLOOR",
        ),
    }
)

type TechnologyType = Literal["solar", "wind"]

MARGIN: Final[float] = 0.03
"""M, in points of capacity of overall CRPS, chosen by the maintainer before any fit."""
SEED_DRAWS: Final[int] = 2_000
RESAMPLES: Final[int] = 40_000
RANDOM_SEED: Final[int] = 745
BAND_LABELS: Final[tuple[str, ...]] = ("1 d", "2-3 d", "4-7 d", "8-14 d")
METRICS: Final[tuple[str, ...]] = ("crps", "mae", *(f"crps {b}" for b in BAND_LABELS))
"""The deciding metric first, then the five secondary metrics."""
CORNER_SHARE: Final[float] = 0.25
TEN_PERCENT: Final[float] = 0.1
CURVE_DRAWS: Final[int] = 500
CURVE_SUBSETS: Final[int] = 20
CURVE_WORKERS: Final[int] = 8
PROJECTED_SE: Final[dict[str, float]] = {"solar": 0.0112, "wind": 0.0120}
"""The standard errors of the deciding contrast that the plan projected (30 and 20 seeds)."""
KEYS: Final[list[str]] = ["time_series_id", "valid_time", "nwp_init_time"]
WORK_DIR: Final[Path] = paths.DATA_DIR / "score_work"


@dataclass(frozen=True)
class Plan:
    """The arms and seeds of one technology's scoring."""

    new: str
    control: str
    seeds: tuple[int, ...]
    reference: str
    halves: tuple[tuple[int, ...], tuple[int, ...]]
    curve_ks: tuple[int, ...]


SCRIPTS: Final[tuple[Path, ...]] = (
    Path(__file__),
    paths.CODE_DIR / "e00745_common.py",
    paths.CODE_DIR / "e00745_export.py",
    paths.CODE_DIR / "e00745_fitting.py",
    paths.CODE_DIR / "e00745_gate.py",
    paths.CODE_DIR / "e00745_kinks.py",
)
"""The scorer and the experiment modules it imports, whose bytes stamp the score file."""


PLANS: Final[dict[TechnologyType, Plan]] = {
    "solar": Plan(
        new="PM30",
        control="C30",
        seeds=paths.SOLAR_SEEDS,
        reference="IX30",
        halves=(paths.SOLAR_SEEDS[:15], paths.SOLAR_SEEDS[15:]),
        curve_ks=(1, 3, 5, 10, 20, 30),
    ),
    "wind": Plan(
        new="WS20",
        control="WC20",
        seeds=paths.WIND_SEEDS,
        reference="WC20",
        halves=(paths.WIND_SEEDS[:10], paths.WIND_SEEDS[10:]),
        curve_ks=(1, 3, 5, 10, 20),
    ),
}


def fit_files(*, arm: str, seeds: tuple[int, ...] | None = None) -> list[Path]:
    """Return an arm's fit files, optionally only those of the given seeds."""
    files = sorted(paths.fit_dir(arm=arm).glob("refit=*_seed=*.parquet"))
    if seeds is None:
        return files
    return [p for p in files if int(p.stem.split("seed=")[1]) in seeds]


def served(*, arm: str, seeds: tuple[int, ...], smoke: bool) -> pl.DataFrame:
    """Return the served forecast of an arm's chosen seeds."""
    files = fit_files(arm=arm, seeds=seeds)
    if arm in paths.WIND_ARMS:
        return export.served_wind(files=files, full_year=not smoke)
    spec = paths.SOLAR_ARMS[arm]  # ty: ignore[invalid-argument-type]
    flags = export.daylight_flags(
        folder=paths.solar_inputs_dir(inputs=spec.inputs), column=spec.daylight
    )
    return export.served_solar(files=files, flags=flags, full_year=not smoke)


def halves_of(*, arm: str, plan: Plan, smoke: bool) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Return the arm's two seed halves: the plan's, or for a smoke test the fitted seeds split."""
    if not smoke:
        return plan.halves
    seeds = seeds_of(arm)
    return seeds[: len(seeds) // 2], seeds[len(seeds) // 2 :]


def solar_rows(*, frames: dict[str, pl.DataFrame], smoke: bool) -> pl.DataFrame:
    """Return the solar headline rows with each served arm's per-row losses."""
    flags = export.daylight_flags(folder=paths.solar_inputs_dir(inputs="PM"), column="daylight")
    flags = flags.with_columns(pl.col("time_series_id").cast(pl.Int8))
    others = {k: v for k, v in frames.items() if k != "C30"}
    refits = sorted(set(solar_fit.REFITS))
    if smoke:
        refits = [frames["C30"]["nwp_init_time"].min()]
    rows = e742.scored_rows(reference=frames["C30"], arms=others, flags=flags, refits=refits)
    return rows.filter(pl.col("headline")).rename(
        {"14-day block": "block"}
        | {f"{m}_ref": f"{m}_C30" for m in ("score", "mae_median", "inside", "above", "below")}
    )


def wind_rows(*, frames: dict[str, pl.DataFrame], smoke: bool) -> pl.DataFrame:
    """Return the wind headline rows with each served arm's per-row losses."""
    sites = wind_sites()
    base = score666.prepare(forecast=frames["WC20"], sites=sites, mask=True)
    base = base.filter(pl.col("valid_time") < e742.HEADLINE_END).rename(
        {q: f"{q}_WC20" for q in common.QUANTILES}
    )
    refits = [base["nwp_init_time"].min()] if smoke else list(solar_fit.REFITS)
    clim = e742.climatology(sites=sites, forecast=frames["WC20"], refits=refits)
    for name, frame in {**{k: v for k, v in frames.items() if k != "WC20"}, "clim": clim}.items():
        base = base.join(
            frame.select(*KEYS, **{f"{q}_{name}": pl.col(q) for q in common.QUANTILES}),
            on=KEYS,
            how="inner",
            validate="1:1",
        )
    base = base.drop_nulls([f"{q}_clim" for q in common.QUANTILES]).drop_nulls("actual")
    names = [*list(frames), "clim"]
    losses = pl.concat(
        [e742.per_row_losses(frame=base, suffix=f"_{s}") for s in names], how="horizontal"
    )
    return base.select(
        *KEYS,
        "power_fcst_init_time",
        "actual",
        "capacity_mw",
        band=e742.lead_band(days=pl.col("days")),
        block=kinks.block_of(origin=pl.col("power_fcst_init_time")).cast(pl.String),
    ).hstack(losses)


def seed_frame(*, technology: TechnologyType, arm: str, rows: pl.DataFrame) -> pl.DataFrame:
    """Return each seed's quantiles (MW) on the headline rows, sorted, night-zeroed for solar."""
    files = fit_files(arm=arm)
    origins = rows.select("time_series_id", "nwp_init_time").unique()
    if technology == "solar":
        return e743.seed_forecasts(files=files, origins=origins)
    frame = (
        pl.concat([pl.read_parquet(f) for f in files])
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            "valid_time",
            nwp_init_time=pl.col("power_fcst_init_time")
            - timedelta(hours=common.RUN_TO_PUBLICATION_HOURS),
            seed="seed",
            **{q: pl.col(q) for q in common.QUANTILES},
        )
        .join(origins, on=["time_series_id", "nwp_init_time"], how="semi")
    )
    values = np.sort(frame.select(common.QUANTILES).to_numpy(), axis=1)
    return frame.select(*KEYS, "seed").with_columns(
        **{q: pl.Series(values[:, i]) for i, q in enumerate(common.QUANTILES)}
    )


def seed_cube(*, frame: pl.DataFrame, rows: pl.DataFrame, seeds: tuple[int, ...]) -> np.ndarray:
    """Return quantiles over capacity as (rows, seeds, levels); rows the arm never forecasts are 0.

    A headline row with no fit row is a solar half-hour the arm's daylight rule leaves dark, where
    the served forecast is zero; such a row has no seed at all, which the function asserts.
    """
    present = frame.join(rows.select(KEYS), on=KEYS, how="semi")
    e743.check_seeds(frame=present, name="arm", seeds=list(seeds))
    joined = rows.select(*KEYS, "capacity_mw").with_row_index("row").join(present, on=KEYS)
    cube = np.zeros((rows.height, len(seeds), len(common.QUANTILES)))
    index = np.searchsorted(np.array(sorted(seeds)), joined["seed"].to_numpy())
    values = joined.select(common.QUANTILES).to_numpy() / joined["capacity_mw"].to_numpy()[:, None]
    cube[joined["row"].to_numpy(), index] = values
    return cube


def row_losses(*, quantiles: np.ndarray, actual: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return per-row CRPS and absolute error of the median, in points of capacity."""
    d = actual[:, None] - quantiles
    levels = np.asarray(common.LEVELS, dtype=np.float64)
    crps = 100.0 * np.maximum(levels * d, (levels - 1.0) * d).mean(axis=1)
    return crps, 100.0 * np.abs(d[:, 5])


@dataclass(frozen=True)
class Scoring:
    """The arrays every draw needs: actual power, block index, and one mask per metric."""

    actual: np.ndarray
    block: np.ndarray
    n_blocks: int
    masks: np.ndarray
    """(metrics, rows): which rows each metric averages."""


def scoring_of(rows: pl.DataFrame) -> Scoring:
    """Return the scoring arrays of the headline rows."""
    _, block = np.unique(rows["block"].to_numpy(), return_inverse=True)
    band = rows["band"].to_numpy()
    masks = np.stack(
        [np.ones(rows.height, dtype=bool)] * 2 + [band == b for b in BAND_LABELS], axis=0
    )
    return Scoring(
        actual=rows["actual"].to_numpy().astype(np.float64),
        block=block,
        n_blocks=int(block.max()) + 1,
        masks=masks,
    )


def block_metric_sums(*, quantiles: np.ndarray, scoring: Scoring) -> np.ndarray:
    """Return the per-metric, per-block loss sums of a served forecast, shape (metrics, blocks)."""
    crps, mae = row_losses(quantiles=np.sort(quantiles, axis=1), actual=scoring.actual)
    out = np.zeros((len(METRICS), scoring.n_blocks))
    for m, name in enumerate(METRICS):
        loss = mae if name == "mae" else crps
        out[m] = np.bincount(
            scoring.block[scoring.masks[m]],
            weights=loss[scoring.masks[m]],
            minlength=scoring.n_blocks,
        )
    return out


def counts_of(scoring: Scoring) -> np.ndarray:
    """Return the per-metric, per-block row counts."""
    return np.stack(
        [
            np.bincount(scoring.block[mask], minlength=scoring.n_blocks).astype(np.float64)
            for mask in scoring.masks
        ]
    )


def draw_difference(
    *,
    new: np.ndarray,
    old: np.ndarray,
    scoring: Scoring,
    draws: int,
    paired: bool,
    generator: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    """Return all seeds' and each seed draw's per-metric, per-block sums of new minus old.

    Each draw takes as many seed indices as each arm has, with replacement; `paired` uses the same
    indices in both arms, which needs equal seed counts.
    """
    full = block_metric_sums(quantiles=new.mean(axis=1), scoring=scoring) - block_metric_sums(
        quantiles=old.mean(axis=1), scoring=scoring
    )
    sums = np.zeros((draws, *full.shape))
    n_new, n_old = new.shape[1], old.shape[1]
    for k in range(draws):
        pick_new = generator.integers(0, n_new, n_new)
        pick_old = pick_new if paired else generator.integers(0, n_old, n_old)
        weight_new = np.bincount(pick_new, minlength=n_new) / n_new
        weight_old = np.bincount(pick_old, minlength=n_old) / n_old
        sums[k] = block_metric_sums(
            quantiles=np.einsum("rsl,s->rl", new, weight_new), scoring=scoring
        ) - block_metric_sums(quantiles=np.einsum("rsl,s->rl", old, weight_old), scoring=scoring)
    return full, sums


def resample(
    *,
    full: np.ndarray,
    sums: np.ndarray,
    counts: np.ndarray,
    n_seeds: int,
    resamples: int,
    generator: np.random.Generator,
) -> np.ndarray:
    """Return the resampled per-metric contrasts, shape (resamples, metrics).

    Each resample pairs a draw of blocks with a random stored seed draw, and inflates the seed
    deviation by sqrt(n / (n - 1)).
    """
    blocks = e743.draw_counts(generator=generator, size=full.shape[1], resamples=resamples)
    pick = generator.integers(0, sums.shape[0], resamples)
    inflate = math.sqrt(n_seeds / (n_seeds - 1)) if n_seeds > 1 else 1.0
    denominator = blocks @ counts.T
    base = (blocks @ full.T) / denominator
    drawn = np.einsum("rb,rmb->rm", blocks, sums[pick]) / denominator
    return base + inflate * (drawn - base)


def centred(*, point: float, values: np.ndarray, low: float, high: float) -> tuple[float, float]:
    """Return the interval centred on the point estimate from percentiles `low` and `high`."""
    mean = float(values.mean())
    return (
        point - (mean - float(np.percentile(values, low))),
        point + (float(np.percentile(values, high)) - mean),
    )


def contrast_table(
    *, full: np.ndarray, values: np.ndarray, counts: np.ndarray, low: float, high: float
) -> pl.DataFrame:
    """Return per metric the point estimate, the resamples' mean and SD, and the interval."""
    point = full.sum(axis=1) / counts.sum(axis=1)
    rows = []
    for m, name in enumerate(METRICS):
        lo, hi = centred(point=float(point[m]), values=values[:, m], low=low, high=high)
        rows.append(
            {
                "metric": name,
                "point": float(point[m]),
                "resample_mean": float(values[:, m].mean()),
                "resample_sd": float(values[:, m].std()),
                "lower": lo,
                "upper": hi,
            }
        )
    return pl.DataFrame(rows)


def rule_verdict(
    *, gate_ok: bool, placebo_ok: bool, deciding: dict[str, float], partly: list[str]
) -> str:
    """Return the verdict by the first matching rule (a) to (e)."""
    if not gate_ok:
        return "refuted (a): the gate fails"
    if not placebo_ok:
        return "inconclusive (b): the placebo interval excludes zero"
    return rule_c_onwards(deciding=deciding, partly=partly)


def rule_c_onwards(*, deciding: dict[str, float], partly: list[str]) -> str:
    """Return the verdict of rules (c) to (e) alone."""
    if deciding["lower"] >= MARGIN:
        return "refuted (c): L >= M"
    if deciding["upper"] >= MARGIN:
        return f"inconclusive (d): U = {deciding['upper']:+.4f} >= M"
    if partly:
        return f"partly supported (e): secondary at or above its scaled margin: {', '.join(partly)}"
    return "supported (e)"


def write_served(*, frame: pl.DataFrame, name: str) -> Path:
    """Write a served frame to the scorer's working folder, for `e00745_kinks.load_knots`."""
    WORK_DIR.mkdir(parents=True, exist_ok=True)
    path = WORK_DIR / f"{name}.parquet"
    frame.write_parquet(path)
    return path


def kinks_summary(
    *, path: Path, technology: TechnologyType, band: str, regime: str
) -> dict[str, object]:
    """Return `e00745_kinks`'s class summary of one served file, band, and regime, and K shares."""
    source = kinks.Source(
        spec=str(path),
        truth=f"ground_truth_{technology}.parquet",
        solar=technology == "solar",
    )
    knots, _ = kinks.load_knots(source=source, band=band)
    profile = kinks.bootstrap_profiles(
        cells=kinks.cell_sums(knots=knots),
        regime=regime,
        generator=gate.generator_for(f"{path.stem} {band} {regime}"),
    )
    out = kinks.summarise(profile=profile)
    out["shares"] = kinks.own_control_share(knots=knots, column="K_f")
    return out


def print_paired(*, cells: dict[str, dict[str, float | list[float] | bool]]) -> None:
    """Print each cell of a paired gate: R_Δ, the floor, and the mean signed ΔH at each edge."""
    for key, cell in cells.items():
        edges = ", ".join(
            f"{m // 60:02d}:{m % 60:02d} {v:+.3f} [{lo:+.3f}, {hi:+.3f}]"
            for m, v, lo, hi in zip(
                cell["edge_minutes"],  # ty: ignore[invalid-argument-type]
                cell["edge_mean_dH"],  # ty: ignore[invalid-argument-type]
                cell["edge_mean_dH_lo"],  # ty: ignore[invalid-argument-type]
                cell["edge_mean_dH_hi"],  # ty: ignore[invalid-argument-type]
                strict=True,
            )
        )
        print(
            f"{key}: R_delta_edge {cell['R_delta_edge']:+.3f} [{cell['R_delta_edge_lo']:+.3f}, "
            f"{cell['R_delta_edge_hi']:+.3f}]; floor {cell['floor']:.3f} (half-width "
            f"{cell['half_width']:.3f}, seed term {cell['seed_halves_R']:.3f}); largest |mean dH| "
            f"{cell['largest_abs_edge_mean_dH']:.3f} against edge floor {cell['edge_floor']:.3f} "
            f"(half-width {cell['edge_half_width']:.3f}, edge seed term "
            f"{cell['edge_seed_term']:.3f}); mean signed dH at edges {edges}; "
            f"passes {cell['passes']}"
        )


def positive_control_section(
    *,
    plan: Plan,
    frames: dict[str, pl.DataFrame],
    reference: pl.DataFrame,
    seed_terms: dict[str, gate.SeedTerms] | None,
) -> dict[str, dict[str, float | list[float] | bool]]:
    """Print the solar positive control, the control arm against the reference; it gates nothing.

    Args:
        plan: The arms of the technology.
        frames: The served forecast of each arm.
        reference: The served reference forecast.
        seed_terms: The permutation seed terms of the new arm against the reference.

    Returns:
        The paired gate's report per cell.
    """
    report = gate.paired_gate(
        new=frames[plan.control],
        ref=reference,
        halves=None,
        solar=True,
        label="positive control",
        seed_terms=seed_terms,
    )
    print(
        f"\n## Positive control, gates nothing: {plan.control} against {plan.reference} with "
        f"the same seed terms; every 3-hourly cell should fail, because {plan.control} has "
        "none of the interpolation"
    )
    print_paired(cells=report)
    three_hourly = [c["passes"] for k, c in report.items() if k.endswith("3h")]
    print(
        f"positive control fails in {three_hourly.count(False)} of {len(three_hourly)} "
        "3-hourly cells"
    )
    return report


def step_gate_section(
    *, technology: TechnologyType, plan: Plan, frames: dict[str, pl.DataFrame], smoke: bool
) -> tuple[bool, dict[str, object]]:
    """Print the 10% form, the paired step gate, and the three-seed subsets; return pass."""
    split = halves_of(arm=plan.new, plan=plan, smoke=smoke)
    halves = (
        served(arm=plan.new, seeds=split[0], smoke=smoke),
        served(arm=plan.new, seeds=split[1], smoke=smoke),
    )
    zero = frames[plan.new].with_columns(pl.lit(0.0).alias(q) for q in common.QUANTILES)
    new_alone = gate.paired_gate(
        new=frames[plan.new],
        ref=zero,
        halves=halves,
        solar=technology == "solar",
        label="alone new",
    )
    control_alone = gate.paired_gate(
        new=frames[plan.control],
        ref=zero,
        halves=None,
        solar=technology == "solar",
        label="alone control",
    )
    print("\n## Reported form, gates nothing: the new arm's R_edge against 10% of the control's")
    for key, cell in new_alone.items():
        limit = TEN_PERCENT * float(control_alone[key]["R_delta_edge"]) + float(cell["floor"])  # ty: ignore[invalid-argument-type]
        print(
            f"{key}: {plan.new} R_edge {cell['R_delta_edge']:+.3f}, {plan.control} R_edge "
            f"{control_alone[key]['R_delta_edge']:+.3f}, limit 10% + floor {limit:.3f}: "
            f"{'below' if float(cell['R_delta_edge']) <= limit else 'above'}"  # ty: ignore[invalid-argument-type]
        )
    reference = frames[plan.reference]
    seed_terms = None
    gate_halves: tuple[pl.DataFrame, pl.DataFrame] | None = halves
    if technology == "solar":
        new_seeds, ref_seeds = seeds_of(plan.new), seeds_of(plan.reference)
        started = time.time()
        knots = gate.seed_knots(
            frames=(
                served(arm=arm, seeds=(seed,), smoke=smoke)
                for arm, seeds in ((plan.new, new_seeds), (plan.reference, ref_seeds))
                for seed in seeds
            ),
            solar=True,
        )
        joint = gate.permutation_terms(
            knots=knots,
            groups=[
                np.arange(len(new_seeds)),
                np.arange(len(new_seeds), len(new_seeds) + len(ref_seeds)),
            ],
        )
        seed_terms = joint.terms
        gate_halves = None
        scale_text = "; ".join(
            f"{key}: R {t.r:.3f}, edge {t.edge:.3f}" for key, t in joint.scales.items()
        )
        seed_text = (
            f"T = {joint.multiplier:.3f} times the median scales, T the {joint.percentile:g}th "
            f"percentile over {gate.PERMUTATION_SPLITS} random matched splits of {plan.new}'s "
            f"and {plan.reference}'s seeds of the largest statistic-to-scale ratio over cells "
            f"and criteria ({time.time() - started:.0f} s); scales ({scale_text}); cells and "
            f"criteria on a fallback scale (median not above zero): "
            f"{'; '.join(joint.fallbacks) or 'none'}"
        )
    else:
        seed_text = f"{plan.new}'s seed halves"
    paired = gate.paired_gate(
        new=frames[plan.new],
        ref=reference,
        halves=gate_halves,
        solar=technology == "solar",
        label="gate",
        seed_terms=seed_terms,
    )
    title = (
        "Paired step gate"
        if technology == "solar"
        else "Paired step check (reported, gates nothing)"
    )
    print(
        f"\n## {title}: {plan.new} against {plan.reference}, on the same knots; seed term "
        f"from {seed_text}"
    )
    print_paired(cells=paired)
    positive_control = (
        positive_control_section(
            plan=plan, frames=frames, reference=reference, seed_terms=seed_terms
        )
        if technology == "solar"
        else None
    )
    if technology == "wind":
        one_sided = gate.one_sided_check(
            new=frames[plan.new], ref=reference, halves=halves, solar=False, label="one-sided"
        )
        print(
            f"\n## One-sided step check: {plan.new}'s own R_edge at most {plan.reference}'s plus "
            f"the floor ({plan.new}'s halves for the seed term)"
        )
        for key, cell in one_sided.items():
            cell.pop("cells")
            print(
                f"{key}: {plan.new} R_edge {cell['R_edge_new']:+.3f}, {plan.reference} R_edge "
                f"{cell['R_edge_ref']:+.3f}, floor {cell['floor']:.3f}; passes {cell['passes']}"
            )
        passes = all(bool(c["passes"]) for c in one_sided.values())
        return passes, {"one_sided": one_sided, "paired_reported": paired, "alone": new_alone}
    stored = frames["IX"]
    stored_paired = gate.paired_gate(
        new=frames[plan.new], ref=stored, halves=None, solar=True, label="stored IX"
    )
    print(
        f"\n## {plan.new} against experiment 742's stored arm IX file (three seeds), no seed term "
        "(reported, gates nothing)"
    )
    print_paired(cells=stored_paired)
    if technology == "solar":
        reference = stored
        print(
            f"\n## {plan.new}'s disjoint three-seed subsets against the stored arm IX file (three "
            f"seeds; reported, gates nothing)"
        )
        fitted = seeds_of(plan.new)
        size = min(3, len(fitted))
        triples = [fitted[i : i + size] for i in range(0, len(fitted) - size + 1, size)]
        subset_rows = []
        for triple in triples:
            subset = gate.paired_gate(
                new=served(arm=plan.new, seeds=triple, smoke=smoke),
                ref=reference,
                halves=None,
                solar=True,
                label=f"triple {triple[0]}",
            )
            subset_rows.extend(
                {"seeds": f"{triple[0]}-{triple[-1]}", "cell": k, "R_delta_edge": v["R_delta_edge"]}
                for k, v in subset.items()
            )
        table = pl.DataFrame(subset_rows)
        print(
            table.group_by("cell", maintain_order=True).agg(
                median=pl.col("R_delta_edge").median(),
                low=pl.col("R_delta_edge").min(),
                high=pl.col("R_delta_edge").max(),
            )
        )
    return all(bool(c["passes"]) for c in paired.values()), {
        "paired": paired,
        "positive_control_c30_against_ix30": positive_control,
        "stored_ix": stored_paired,
        "alone": new_alone,
    }


def corner_gate_section(
    *, plan: Plan, frames: dict[str, pl.DataFrame], smoke: bool
) -> tuple[bool, dict[str, object]]:
    """Print the wind corner gate in K units and the headline smoothness measures; return pass."""
    split = halves_of(arm=plan.control, plan=plan, smoke=smoke)
    paths_of = {
        "new": write_served(frame=frames[plan.new], name=plan.new),
        "control": write_served(frame=frames[plan.control], name=plan.control),
        "half 1": write_served(
            frame=served(arm=plan.control, seeds=split[0], smoke=smoke), name="control_half1"
        ),
        "half 2": write_served(
            frame=served(arm=plan.control, seeds=split[1], smoke=smoke), name="control_half2"
        ),
    }
    passes = True
    out: dict[str, object] = {}
    print(f"\n## Wind corner gate: {plan.new} against {plan.control}, K in points of capacity")
    for band in kinks.BANDS:
        for regime in gate.REGIMES:
            s = {
                k: kinks_summary(path=p, technology="wind", band=band, regime=regime)
                for k, p in paths_of.items()
            }
            floor = max(
                kinks.VISIBILITY_FLOOR,
                (float(s["new"]["Ef_K_edge_hi"]) - float(s["new"]["Ef_K_edge_lo"])) / 2,  # ty: ignore[invalid-argument-type]
                abs(float(s["half 1"]["Ef_K_edge"]) - float(s["half 2"]["Ef_K_edge"])),  # ty: ignore[invalid-argument-type]
            )
            k_new, k_old = float(s["new"]["Ef_K_edge"]), float(s["control"]["Ef_K_edge"])  # ty: ignore[invalid-argument-type]
            top_new = float(s["new"]["Ef_K_edge_max"])  # ty: ignore[invalid-argument-type]
            top_old = float(s["control"]["Ef_K_edge_max"])  # ty: ignore[invalid-argument-type]
            ok = k_new <= CORNER_SHARE * k_old + floor and top_new <= CORNER_SHARE * top_old + floor
            passes &= ok
            ratio = {
                k: 2 * float(v["Ef_K_edge_max"]) / float(v["L_edge_f"])  # ty: ignore[invalid-argument-type]
                for k, v in s.items()
                if k in ("new", "control")
            }
            share = {
                k: s[k]["shares"][f"{regime} edge"]  # ty: ignore[not-subscriptable]
                for k in ("new", "control")
            }
            print(
                f"{band} {regime}: Ef_K_edge {k_new:.3f} against {k_old:.3f}; largest "
                f"{top_new:.3f} against {top_old:.3f}; floor {floor:.3f}; passes {ok}; "
                f"2K/L {ratio['new']:.2f} against {ratio['control']:.2f}; edge share above "
                "controls' 95th percentile "
                f"{share['new']:.3f} against {share['control']:.3f}"
            )
            out[f"{band} {regime}"] = {
                "Ef_K_edge_new": k_new,
                "Ef_K_edge_control": k_old,
                "floor": floor,
                "passes": ok,
                "2K_over_L": ratio,
                "edge_share": share,
            }
    return passes, out


_CURVE_STATE: dict[str, object] = {}
"""Each curve worker's copy of the cube and the scoring, set once by `curve_init`."""


def curve_init(cube: np.ndarray, scoring: Scoring) -> None:
    """Hold the cube and the scoring in this process, so each task sends only its seed."""
    _CURVE_STATE["cube"] = cube
    _CURVE_STATE["scoring"] = scoring


def curve_draw(task: tuple[tuple[int, ...], int, bool]) -> np.ndarray:
    """Return one draw's mean CRPS per k; k-subsets are drawn without replacement."""
    ks, seed, resample_seeds = task
    cube: np.ndarray = _CURVE_STATE["cube"]  # ty: ignore[invalid-assignment]
    scoring: Scoring = _CURVE_STATE["scoring"]  # ty: ignore[invalid-assignment]
    generator = np.random.default_rng([RANDOM_SEED, seed])
    n = cube.shape[1]
    pool = generator.integers(0, n, n) if resample_seeds else np.arange(n)
    blocks = (
        e743.draw_counts(generator=generator, size=scoring.n_blocks, resamples=1)[0]
        if resample_seeds
        else np.ones(scoring.n_blocks)
    )
    mask = scoring.masks[0]
    counts = np.bincount(scoring.block[mask], minlength=scoring.n_blocks).astype(np.float64)
    out = np.zeros(len(ks))
    for i, k in enumerate(ks):
        values = []
        for _ in range(CURVE_SUBSETS if k < n else 1):
            chosen = pool[generator.choice(n, size=k, replace=False)]
            crps, _ = row_losses(
                quantiles=np.sort(cube[:, chosen].mean(axis=1), axis=1), actual=scoring.actual
            )
            sums = np.bincount(scoring.block[mask], weights=crps[mask], minlength=scoring.n_blocks)
            values.append(float(blocks @ sums / (blocks @ counts)))
        out[i] = np.mean(values)
    return out


def seed_curve(
    *, cube: np.ndarray, scoring: Scoring, ks: tuple[int, ...], draws: int, label: str
) -> None:
    """Print the seed-count curve of one arm: points, gains, and their 95% intervals."""
    started = time.time()
    curve_init(cube, scoring)
    point = curve_draw((ks, 0, False))
    with ProcessPoolExecutor(
        max_workers=CURVE_WORKERS, initializer=curve_init, initargs=(cube, scoring)
    ) as pool:
        values = np.stack(list(pool.map(curve_draw, [(ks, 1 + d, True) for d in range(draws)])))
    print(f"\n## Seed-count curve of {label} ({draws} draws, {time.time() - started:.0f} s)")
    gains: dict[tuple[int, int], tuple[float, float]] = {}
    pairs = [(i, i + 1) for i in range(len(ks) - 1)]
    if 5 in ks and 20 in ks:
        pairs.append((ks.index(5), ks.index(20)))
    for i, j in pairs:
        gain = point[i] - point[j]
        lo, hi = centred(point=gain, values=values[:, i] - values[:, j], low=2.5, high=97.5)
        gains[(ks[i], ks[j])] = (lo, hi)
        print(
            f"k = {ks[i]} (CRPS {point[i]:.4f}) to k = {ks[j]}: gain {gain:+.4f} "
            f"[{lo:+.4f}, {hi:+.4f}]"
        )
    print(f"k = {ks[-1]}: CRPS {point[-1]:.4f}")
    if len(ks) > 2:
        print(f"recommended seed count by the rule: {recommendation(gains=gains, ks=ks)}")


def recommendation(
    *, gains: dict[tuple[int, int], tuple[float, float]], ks: tuple[int, ...]
) -> str:
    """Return the seed count that the pre-registered rule recommends."""
    if (5, 20) in gains and gains[(5, 20)][0] > 0:
        return "20"
    for a, b in itertools.pairwise(ks):
        if a in (1, 3, 5, 10) and gains[(a, b)][0] <= 0 <= gains[(a, b)][1]:
            return str(a)
    return "20"


def main() -> None:  # noqa: PLR0912, PLR0915 - one linear report
    """Score one technology and print the report in the order of the decision rule."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--technology", choices=("solar", "wind"), required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--time-curve", action="store_true")
    args = parser.parse_args()
    if args.time_curve:
        time_curve()
        return
    technology: TechnologyType = args.technology
    out = paths.DATA_DIR / "scores" / f"{technology}{'_smoke' if args.smoke else ''}.json"
    stamp = paths.code_stamp(scripts=SCRIPTS, options=f"technology={technology} smoke={args.smoke}")
    if not paths.claim(path=out, stamp=stamp):
        print(f"{out} exists with a matching stamp", flush=True)
        return
    plan = PLANS[technology]
    draws, resamples, curve_draws = (
        (20, 400, 8) if args.smoke else (SEED_DRAWS, RESAMPLES, CURVE_DRAWS)
    )
    started = time.time()
    arms = (plan.new, plan.control) + (("PMw10", "IX30") if technology == "solar" else ())
    frames = {arm: served(arm=arm, seeds=seeds_of(arm), smoke=args.smoke) for arm in arms}
    if technology == "solar":
        if args.smoke:
            # The stored references start at 2025-11-01, after a smoke test's rows.
            frames["IX"] = frames["C30"]
        else:
            frames["IX"] = pl.read_parquet(
                kinks.BACKTEST_DIR / "solar_smooth_weather_inputs.parquet"
            )
            frames["S666"] = pl.read_parquet(kinks.BACKTEST_DIR / "solar.parquet")
        rows = solar_rows(frames=frames, smoke=args.smoke)
    else:
        if not args.smoke:
            frames["W666"] = pl.read_parquet(kinks.BACKTEST_DIR / "wind.parquet")
        rows = wind_rows(frames=frames, smoke=args.smoke)
    rows = rows.sort(KEYS)
    print(f"{technology}: {rows.height:,} headline rows, {time.time() - started:.0f} s")
    print("\n## Served forecasts, headline rows, points of capacity")
    names = [*list(frames), "clim"]
    print(
        pl.DataFrame(
            {
                "arm": names,
                "crps": [float(rows[f"score_{n}"].mean()) for n in names],  # ty: ignore[invalid-argument-type]
                "mae_median": [float(rows[f"mae_median_{n}"].mean()) for n in names],  # ty: ignore[invalid-argument-type]
                "q05-q95 coverage": [float(rows[f"inside_{n}"].mean()) for n in names],  # ty: ignore[invalid-argument-type]
                "above q99": [float(rows[f"above_{n}"].mean()) for n in names],  # ty: ignore[invalid-argument-type]
                "below q01": [float(rows[f"below_{n}"].mean()) for n in names],  # ty: ignore[invalid-argument-type]
            }
        ).with_columns(skill=1 - pl.col("crps") / float(rows["score_clim"].mean()))  # ty: ignore[invalid-argument-type]
    )

    scoring = scoring_of(rows)
    counts = counts_of(scoring)
    cubes = {
        arm: seed_cube(
            frame=seed_frame(technology=technology, arm=arm, rows=rows),
            rows=rows,
            seeds=seeds_of(arm),
        )
        for arm in arms
    }
    for arm, cube in cubes.items():
        served_crps = float(
            block_metric_sums(quantiles=cube.mean(axis=1), scoring=scoring)[0].sum()
            / counts[0].sum()
        )
        stored = float(rows[f"score_{arm}"].mean())  # ty: ignore[invalid-argument-type]
        print(f"{arm}: cube's served CRPS {served_crps:.6f} against the export's {stored:.6f}")
        if abs(served_crps - stored) > 1e-4:
            msg = f"{arm}: the seed cube does not reproduce the served forecast's CRPS"
            raise AssertionError(msg)
    generator = np.random.default_rng(RANDOM_SEED)
    full, sums = draw_difference(
        new=cubes[plan.new],
        old=cubes[plan.control],
        scoring=scoring,
        draws=draws,
        paired=True,
        generator=generator,
    )
    n = len(plan.seeds)
    values = resample(
        full=full, sums=sums, counts=counts, n_seeds=n, resamples=resamples, generator=generator
    )
    one_sided = contrast_table(full=full, values=values, counts=counts, low=5.0, high=95.0)
    two_sided = contrast_table(full=full, values=values, counts=counts, low=0.5, high=99.5)
    deciding = one_sided.row(0, named=True)
    print(f"\n## Deciding contrast {plan.new} - {plan.control}, overall CRPS, one-sided 95%")
    print(one_sided.head(1))
    control_crps = float(rows[f"score_{plan.control}"].mean())  # ty: ignore[invalid-argument-type]
    scaled = {}
    for m, name in enumerate(METRICS[1:], start=1):
        mask = scoring.masks[m]
        column = "mae_median" if name == "mae" else "score"
        scaled[name] = (
            MARGIN
            * float(rows[f"{column}_{plan.control}"].filter(pl.Series(mask)).mean())  # ty: ignore[invalid-argument-type]
            / control_crps
        )
    secondary = two_sided.tail(len(METRICS) - 1).with_columns(
        scaled_margin=pl.Series([scaled[m] for m in METRICS[1:]])
    )
    print("\n## Secondary contrasts, two-sided 99%, against M scaled by the control's ratio")
    print(secondary)
    partly = secondary.filter(pl.col("lower") >= pl.col("scaled_margin"))["metric"].to_list()

    shown = halves_of(arm=plan.control, plan=plan, smoke=args.smoke)
    print(
        f"\n## Placebo: {plan.control}'s seeds {shown[0][0]}-{shown[0][-1]} against "
        f"{shown[1][0]}-{shown[1][-1]}, two-sided 95%"
    )
    control = cubes[plan.control]
    half = control.shape[1] // 2
    if not args.smoke and half != len(plan.halves[0]):
        msg = f"{plan.control} has {control.shape[1]} seeds, not twice {len(plan.halves[0])}"
        raise ValueError(msg)
    p_full, p_sums = draw_difference(
        new=control[:, :half],
        old=control[:, half:],
        scoring=scoring,
        draws=draws,
        paired=False,
        generator=generator,
    )
    p_values = resample(
        full=p_full,
        sums=p_sums,
        counts=counts,
        n_seeds=half,
        resamples=resamples,
        generator=generator,
    )
    placebo = contrast_table(full=p_full, values=p_values, counts=counts, low=2.5, high=97.5).head(
        1
    )
    print(placebo)
    placebo_ok = bool(placebo["lower"][0] <= 0.0 <= placebo["upper"][0])

    if technology == "solar":
        for a, b in (("PMw10", "C30"), ("PM30", "PMw10")):
            d_full, d_sums = draw_difference(
                new=cubes[a],
                old=cubes[b],
                scoring=scoring,
                draws=max(draws // 4, 10),
                paired=False,
                generator=generator,
            )
            d_values = resample(
                full=d_full,
                sums=d_sums,
                counts=counts,
                n_seeds=min(cubes[a].shape[1], cubes[b].shape[1]),
                resamples=resamples,
                generator=generator,
            )
            print(f"\n## {a} - {b}, two-sided 95%, seeds drawn independently (decides nothing)")
            print(contrast_table(full=d_full, values=d_values, counts=counts, low=2.5, high=97.5))
        x_full, x_sums = draw_difference(
            new=cubes["PM30"],
            old=cubes["IX30"],
            scoring=scoring,
            draws=draws,
            paired=True,
            generator=generator,
        )
        x_values = resample(
            full=x_full,
            sums=x_sums,
            counts=counts,
            n_seeds=n,
            resamples=resamples,
            generator=generator,
        )
        print("\n## PM30 - IX30, two-sided 95%, paired seeds (secondary, decides nothing)")
        print(contrast_table(full=x_full, values=x_values, counts=counts, low=2.5, high=97.5))
        gate_ok, gate_report = step_gate_section(
            technology=technology, plan=plan, frames=frames, smoke=args.smoke
        )
        attribution = attribution_of()
        failing = [k for k, v in gate_report["paired"].items() if not v["passes"]]  # ty: ignore[unresolved-attribute]
        unexplained = [k for k in failing if not attribution.get(k, False)]
        print(
            f"\nfailing gate cells: {failing}; attributed to production's shortwave rescale by "
            f"phase S2: {[k for k in failing if k not in unexplained]}"
        )
        gate_ok = not unexplained
    else:
        step_ok, gate_report = step_gate_section(
            technology=technology, plan=plan, frames=frames, smoke=args.smoke
        )
        corner_ok, corner_report = corner_gate_section(plan=plan, frames=frames, smoke=args.smoke)
        gate_report["corner"] = corner_report
        gate_ok = step_ok and corner_ok

    verdict = rule_verdict(gate_ok=gate_ok, placebo_ok=placebo_ok, deciding=deciding, partly=partly)
    print(f"\n## VERDICT ({technology}): {verdict}")
    print(
        "Rules (c) to (e) alone, without the placebo rule (b): "
        f"{rule_c_onwards(deciding=deciding, partly=partly)}"
    )

    print("\n## How well the power table held")
    for arm, cube in cubes.items():
        single = [
            float(
                block_metric_sums(quantiles=cube[:, [s]].mean(axis=1), scoring=scoring)[0].sum()
                / counts[0].sum()
            )
            for s in range(cube.shape[1])
        ]
        print(
            f"{arm}: seed SD of single-seed CRPS {np.std(single, ddof=1):.4f} over "
            f"{len(single)} seeds"
        )
    print(
        f"deciding contrast: SE of the resamples {deciding['resample_sd']:.4f} against "
        f"{PROJECTED_SE[technology]:.4f} projected"
    )

    for arm in (plan.new, plan.control):
        seed_curve(
            cube=cubes[arm],
            scoring=scoring,
            ks=plan.curve_ks if not args.smoke else (1, cubes[arm].shape[1]),
            draws=curve_draws,
            label=arm,
        )

    report = {
        "technology": technology,
        "deciding": deciding,
        "placebo": placebo.row(0, named=True),
        "partly": partly,
        "verdict": verdict,
        "gate": gate_report,
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2, default=str))
    paths.write_stamp(path=out, stamp=stamp)
    print(f"\nwrote {out}; {time.time() - started:.0f} s in all")


def seeds_of(arm: str) -> tuple[int, ...]:
    """Return an arm's seeds as its fit files hold them (a smoke test fits fewer)."""
    found = tuple(sorted({int(p.stem.split("seed=")[1]) for p in fit_files(arm=arm)}))
    if not found:
        msg = f"arm {arm} has no fit files"
        raise FileNotFoundError(msg)
    return found


def attribution_of() -> dict[str, bool]:
    """Return phase S2's attribution of each gate cell to production's shortwave rescale."""
    path = paths.DATA_DIR / "predict_only" / "attribution.json"
    if not path.exists():
        print(f"no attribution file at {path}; no failing cell is attributed")
        return {}
    return {k: bool(v) for k, v in json.loads(path.read_text()).items()}


def time_curve() -> None:
    """Time one seed-curve draw on experiment 743's arm S and print the measured estimate."""
    files = sorted(e743_paths.FIT_DIR.glob("refit=*_seed=*.parquet"))
    rows = pl.read_parquet(kinks.BACKTEST_DIR / "solar_smooth_weather_inputs.parquet")
    flags = export.daylight_flags(folder=e743_paths.INPUTS_DIR, column="daylight").with_columns(
        pl.col("time_series_id").cast(pl.Int8)
    )
    scored = e742.scored_rows(reference=rows, arms={}, flags=flags, refits=list(solar_fit.REFITS))
    scored = scored.filter(pl.col("headline")).rename({"14-day block": "block"}).sort(KEYS)
    frame = e743.seed_forecasts(
        files=files, origins=scored.select("time_series_id", "nwp_init_time").unique()
    )
    cube = seed_cube(frame=frame, rows=scored, seeds=tuple(range(10)))
    scoring = scoring_of(scored)
    ks = (1, 3, 5, 10)
    started = time.time()
    curve_init(cube, scoring)
    curve_draw((ks, 1, True))
    one = time.time() - started
    # A draw on a 30-seed arm fits 5 x 20 subsets and one full set, against 3 x 20 and one here.
    per_draw_30 = one * (5 * CURVE_SUBSETS + 1) / (3 * CURVE_SUBSETS + 1)
    print(
        f"one draw on arm S (10 seeds, k = {ks}): {one:.1f} s; estimate for {CURVE_DRAWS} draws "
        f"of a 30-seed arm (k to 30) on {CURVE_WORKERS} workers: "
        f"{CURVE_DRAWS * per_draw_30 / CURVE_WORKERS / 60:.0f} minutes"
    )


if __name__ == "__main__":
    paths.guarded_main(main)
