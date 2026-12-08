# ruff: noqa: E402
"""Score experiment 775's arms: slices, metrics, the nine deciding intervals, K4, and the verdict.

Every score is of the served (seed-averaged) forecast, on experiment 745's headline rows
(`e00775_rows`), in points of the stored effective capacity. Every contrast pairs an arm with the
reference R0, the served forecast rebuilt from the predict-only control. Files are scored one at a
time, and each file's per-row losses go to `scores/rows_<file>.parquet`, so that the intervals read
only the columns they need.

- **T** is the mean of the q95 and q99 pinball losses on forecast-clear day-ahead rows (the `clear`
  flag), **CRPS** the 11-level quantile score on all headline rows, and the **q01 pinball loss** on
  all headline rows.
- **The believability share** is the share of eligible forecast-clear day-ahead farm-days whose
  observed daily peak exceeds the forecast's largest q99 of the day. A farm-day is eligible when at
  least 90% of its daylight half-hours have an observation.
- **The nine deciding intervals** (arms A, B, and C minus R0 on PM30, in T, CRPS, and the q01
  pinball loss) form the Bonferroni family, so every interval is 99.444%, from 40,000 resamples of
  14-day blocks of origins. K4 (R on PM30 minus R on C30, in T and in the believability share) and
  every other contrast are printed at the same level outside the family.
- **The verdict** follows the plan's `decision_rule` in order and is written to
  `scores/verdict.json`; the full report goes to `scores/score_report.txt`.

Stages: `look` builds the headline rows and scores R only (the data look, interim numbers);
`all` scores every file and arm, computes the intervals, and writes the verdict.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=<666>:<742>:<745>:<775 folder> .venv/bin/python e00775_score.py --stage look|all \
        [--smoke] [--workers 8] [--resamples 40000]
"""

import argparse
import json
import multiprocessing
import os
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00745_common as e745_paths  # ty: ignore[unresolved-import]
import e00775_common as paths
import e00775_rows as rows_lib
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

from studies import bootstrap, experiment_store

e745_paths.require_attributes(
    required={
        bootstrap: (
            "bootstrap_difference_at_level",
            "bootstrap_absolute",
            "paired_differences",
        ),
        experiment_store: ("losses_for_bootstrap",),
    }
)

SCORE_DIR: Final[Path] = paths.SCORE_DIR
BASE_PATH: Final[Path] = SCORE_DIR / "base_rows.parquet"
DAYS_PATH: Final[Path] = SCORE_DIR / "farm_days.parquet"
NOTES_PATH: Final[Path] = SCORE_DIR / "notes.json"
REPORT_PATH: Final[Path] = SCORE_DIR / "score_report.txt"
VERDICT_PATH: Final[Path] = SCORE_DIR / "verdict.json"
GRID_ARMS: Final[tuple[str, ...]] = (
    *(f"A{m:.2f}" for m in paths.MARGIN_GRID),
    *paths.SIGMA_GRID_ARMS,
    paths.SIGMA_GRID_REFERENCE,
)
"""The descriptive rows. The sigma-grid arms and their reference exist on PM30 only, on 10 seeds."""
ALL_ARMS: Final[tuple[str, ...]] = ("R", "R0", "A", "B", "C", *GRID_ARMS)
CLIP_BIND_SHARE: Final[float] = 0.995
BAR_POOLED: Final[float] = 0.05
BAR_FARM: Final[float] = 0.10
BAR_FARM_MIN_DAYS: Final[int] = 10
CRPS_TOLERANCE: Final[float] = 0.02
Q01_TOLERANCE: Final[float] = 0.05
ABOVE_Q99_FLOOR: Final[float] = 0.005
C_THRESHOLD_SHARE: Final[float] = 0.05
GAP_POINTS: Final[float] = 2.0
PRINT_TOLERANCE: Final[float] = 5e-5
"""Half of one unit in the fourth decimal place, for experiment 745's printed scores."""


def arm_paths(*, file: str, smoke: bool) -> dict[str, Path]:
    """Return the stored or served forecast of every arm that exists for one file."""
    folder = paths.served_dir(file=file)
    found: dict[str, Path] = {}
    if file in paths.STORED_EXPORTS:
        found["R"] = paths.STORED_EXPORTS[file]
    elif smoke:
        found["R"] = folder / "R0.parquet"
    else:
        found["R"] = paths.FILES[file].export
    for arm in ALL_ARMS[1:]:
        if (folder / f"{arm}.parquet").exists():
            found[arm] = folder / f"{arm}.parquet"
    return found


def serve_name(arm: str) -> str:
    """Return the served file's stem of an arm; grid arms are written as `A1.02` and `C0.02`."""
    return arm


def score_file(
    *, file: str, base: pl.DataFrame, days: pl.DataFrame, smoke: bool, only: tuple[str, ...] | None
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return the per-row losses and the farm-day q99 peaks of every arm of one file."""
    window = rows_lib.window_for(smoke=smoke)
    actual = base["actual"].to_numpy()
    losses: dict[str, np.ndarray] = {}
    peaks = days.select(rows_lib.FARM_DAY)
    for arm, path in arm_paths(file=file, smoke=smoke).items():
        if only is not None and arm not in only:
            continue
        served = rows_lib.read_served(path=path, headline_end=window.headline_end)
        quantiles = rows_lib.align(base=base, served=served)
        for name, values in rows_lib.arm_losses(quantiles=quantiles, actual=actual).items():
            losses[f"{name}__{arm}"] = values.astype(np.float32)
        peaks = peaks.join(
            rows_lib.day_peaks(served=served).rename({"q99_peak_mw": f"q99_peak_mw__{arm}"}),
            on=rows_lib.FARM_DAY,
            how="left",
        )
    if file == "PM30" or only is None:
        clim = np.stack(
            [
                base[f"{q}_clim"].to_numpy() / base["capacity_mw"].to_numpy()
                for q in paths.QUANTILES
            ],
            axis=1,
        )
        for name, values in rows_lib.arm_losses(quantiles=clim, actual=actual).items():
            losses[f"{name}__clim"] = values.astype(np.float32)
    frame = base.select(rows_lib.KEYS).hstack(pl.DataFrame(losses))
    return frame, peaks


def parameters_by_refit() -> pl.DataFrame:
    """Return `capacity_before_mw`, the clip, and the margin per farm and refit."""
    return pl.read_parquet(paths.PARAMETERS_PATH).select(
        "time_series_id", "refit", "capacity_before_mw", "clip", "m", "sigma"
    )


def believability(*, days: pl.DataFrame, arm: str, params: pl.DataFrame) -> dict[str, object]:
    """Return the believability share and the clip-binding share of one arm, pooled and by farm.

    Args:
        days: The farm-days with `eligible`, `clear`, `obs_peak_mw`, `capacity_mw`, and the arm's
            `q99_peak_mw__<arm>`.
        arm: The arm name.
        params: `parameters_by_refit`.

    Returns:
        The pooled share, the share by farm with its count, the clip-binding share on all and on
        the failing farm-days, and the share whose gap exceeds 2 points of capacity.
    """
    column = f"q99_peak_mw__{arm}"
    if arm == "B":
        cap_factor = pl.col("clip")
    elif arm == "A":
        cap_factor = pl.col("m")
    elif arm.startswith("A"):
        cap_factor = pl.lit(float(arm.removeprefix("A")))
    else:
        cap_factor = pl.lit(1.0)
    selected = (
        days.filter(pl.col("eligible") & pl.col("clear"))
        .join(
            params.select(
                pl.col("time_series_id").cast(pl.Int8), "refit", "capacity_before_mw", "clip", "m"
            ),
            on=["time_series_id", "refit"],
            how="left",
        )
        .with_columns(
            peak=pl.col(column),
            exceeds=(pl.col("obs_peak_mw") > pl.col(column)).cast(pl.Float64),
            gap=(
                (pl.col("obs_peak_mw") - pl.col(column)) / pl.col("capacity_mw") * 100.0
                > GAP_POINTS
            ).cast(pl.Float64),
            cap_mw=pl.col("capacity_before_mw") * cap_factor,
        )
        .with_columns(
            binding=(pl.col("peak") >= CLIP_BIND_SHARE * pl.col("cap_mw")).cast(pl.Float64)
        )
    )
    if selected.height == 0:
        return {"n": 0}
    failing = selected.filter(pl.col("exceeds") == 1.0)
    by_farm = selected.group_by("time_series_id").agg(n=pl.len(), share=pl.col("exceeds").mean())
    return {
        "n": selected.height,
        "share": float(selected["exceeds"].mean()),  # ty: ignore[invalid-argument-type]
        "gap2_share": float(selected["gap"].mean()),  # ty: ignore[invalid-argument-type]
        "binding_share": float(selected["binding"].mean()),  # ty: ignore[invalid-argument-type]
        "binding_share_failing": float(failing["binding"].mean()) if failing.height else None,  # ty: ignore[invalid-argument-type]
        "failing": failing.height,
        "farms": {
            int(r["time_series_id"]): (r["n"], r["share"]) for r in by_farm.iter_rows(named=True)
        },
    }


def meets_bar(*, belief: dict[str, object]) -> bool:
    """Return the believability bar: pooled share at most 5%, no farm (10+ days) above 10%."""
    if not belief.get("n"):
        return False
    farms: dict[int, tuple[int, float]] = belief["farms"]  # ty: ignore[invalid-assignment]
    return float(belief["share"]) <= BAR_POOLED and all(  # ty: ignore[invalid-argument-type]
        share <= BAR_FARM for n, share in farms.values() if n >= BAR_FARM_MIN_DAYS
    )


@dataclass(frozen=True)
class Task:
    """One interval: a metric of `a` minus `b` (or of `a` alone), on rows resampled by block."""

    label: str
    kind: str
    metric: str
    scope: str
    file_a: str
    arm_a: str
    file_b: str
    arm_b: str
    level: float
    resamples: int
    family: bool
    reference_a: str = ""
    reference_b: str = ""
    smoke: bool = False


def values_of(*, file: str, arm: str, reference: str, metric: str, scope: str) -> pl.DataFrame:
    """Return the keys and one metric's per-row values, or per-farm-day values for `belief`.

    The value of `metric` is the arm's column; with `reference` given it is the arm's column minus
    the reference arm's column (the arm's effect). The scope `clear` keeps the forecast-clear
    day-ahead rows.
    """
    if metric == "belief":
        days = pl.read_parquet(SCORE_DIR / f"days_{file}.parquet")
        return (
            days.filter(pl.col("eligible") & pl.col("clear"))
            .select(
                "time_series_id",
                "power_fcst_init_time",
                valid_time="first_valid_time",
                value=(pl.col("obs_peak_mw") > pl.col(f"q99_peak_mw__{arm}")).cast(pl.Float64),
            )
            .with_columns(seed=pl.lit(0, dtype=pl.Int32))
        )
    columns = [f"{metric}__{arm}"] + ([f"{metric}__{reference}"] if reference else [])
    base = pl.read_parquet(BASE_PATH, columns=[*rows_lib.KEYS, "power_fcst_init_time", "clear"])
    losses = pl.read_parquet(SCORE_DIR / f"rows_{file}.parquet", columns=[*rows_lib.KEYS, *columns])
    joined = base.join(losses, on=rows_lib.KEYS, how="inner", validate="1:1")
    if scope == "clear":
        joined = joined.filter(pl.col("clear"))
    value = pl.col(columns[0]).cast(pl.Float64)
    if reference:
        value = value - pl.col(columns[1]).cast(pl.Float64)
    return joined.select(
        "time_series_id", "power_fcst_init_time", "valid_time", value=value
    ).with_columns(seed=pl.lit(0, dtype=pl.Int32))


def run_task(task: Task) -> dict[str, object]:
    """Compute one interval and its point estimate; also the normalised MAE difference."""
    kwargs = {"metric": task.metric, "scope": task.scope}
    first = values_of(file=task.file_a, arm=task.arm_a, reference=task.reference_a, **kwargs)
    result: dict[str, object] = {**asdict(task), "n_rows": first.height}
    if task.kind == "abs":
        losses = experiment_store.losses_for_bootstrap(arm_losses={"a": first}).with_columns(
            month=rows_lib.block_expr()
        )
        interval = bootstrap.bootstrap_absolute(losses=losses, arm="a", metric="value")
        result.update(
            point=interval["value"],
            lo=interval["lower_95"],
            hi=interval["upper_95"],
            n_blocks=interval["n_months"],
        )
        return result
    second = values_of(file=task.file_b, arm=task.arm_b, reference=task.reference_b, **kwargs)
    losses = experiment_store.losses_for_bootstrap(
        arm_losses={"a": first, "b": second}
    ).with_columns(month=rows_lib.block_expr())
    differences, months = bootstrap.paired_differences(
        losses=losses, treatment="a", reference="b", metric="value"
    )
    low, high = bootstrap.bootstrap_difference_at_level(
        losses=losses,
        treatment="a",
        reference="b",
        metric="value",
        level=task.level,
        n_resamples=task.resamples,
    )
    result.update(point=float(differences.mean()), lo=low, hi=high, n_blocks=len(np.unique(months)))
    if task.metric != "belief":
        mae_a = values_of(
            file=task.file_a,
            arm=task.arm_a,
            reference=task.reference_a,
            metric="mae",
            scope=task.scope,
        )
        mae_b = values_of(
            file=task.file_b,
            arm=task.arm_b,
            reference=task.reference_b,
            metric="mae",
            scope=task.scope,
        )
        result["mae_difference"] = float(mae_a["value"].mean() - mae_b["value"].mean())  # ty: ignore[unsupported-operator]
    return result


def family_checked(*, tasks: list[Task]) -> list[Task]:
    """Return the tasks after checking that exactly the nine deciding intervals form the family."""
    size = sum(t.family for t in tasks)
    if size != paths.FAMILY_SIZE:
        msg = f"the family has {size} intervals, not {paths.FAMILY_SIZE}"
        raise AssertionError(msg)
    return tasks


def sigma_grid_tasks(
    *, level: float, resamples: int, smoke: bool, arms_by_file: dict[str, list[str]]
) -> list[Task]:
    """Return the descriptive sigma-grid intervals: each grid arm minus R0 on the same 10 seeds.

    These tasks are outside the nine-interval family, and they exist on PM30 only.
    """
    available = arms_by_file.get("PM30", [])
    if paths.SIGMA_GRID_REFERENCE not in available:
        return []
    return [
        Task(
            label=f"{paths.arm_label(arm)} minus {paths.SIGMA_GRID_REFERENCE} {name} PM30",
            kind="diff",
            metric=metric,
            scope=scope,
            file_a="PM30",
            arm_a=arm,
            file_b="PM30",
            arm_b=paths.SIGMA_GRID_REFERENCE,
            level=level,
            resamples=resamples,
            family=False,
            smoke=smoke,
        )
        for arm in paths.SIGMA_GRID_ARMS
        if arm in available
        for name, metric, scope in (
            ("T", "tail", "clear"),
            ("CRPS", "crps", "all"),
            ("q01", "pin01", "all"),
        )
    ]


def make_tasks(*, resamples: int, smoke: bool, arms_by_file: dict[str, list[str]]) -> list[Task]:
    """Return every interval the report prints, the nine deciding ones first."""
    level = paths.LEVEL
    metrics = (("T", "tail", "clear"), ("CRPS", "crps", "all"), ("q01", "pin01", "all"))
    tasks: list[Task] = []

    def contrast(*, label: str, file: str, arm: str, family: bool, reference: str = "R0") -> None:
        tasks.extend(
            Task(
                label=f"{label} {name} {file}",
                kind="diff",
                metric=metric,
                scope=scope,
                file_a=file,
                arm_a=arm,
                file_b=file,
                arm_b=reference,
                level=level,
                resamples=resamples,
                family=family,
                smoke=smoke,
            )
            for name, metric, scope in metrics
        )

    for number, arm in enumerate(paths.ARMS, start=1):
        contrast(label=f"K{number} arm {arm}", file="PM30", arm=arm, family=True)
    if "C30" in arms_by_file:
        tasks.extend(
            [
                Task(
                    "K4 T PM30 R minus C30 R",
                    "diff",
                    "tail",
                    "clear",
                    "PM30",
                    "R",
                    "C30",
                    "R",
                    level,
                    resamples,
                    False,
                    smoke=smoke,
                ),
                Task(
                    "K4 believability PM30 R minus C30 R",
                    "diff",
                    "belief",
                    "clear",
                    "PM30",
                    "R",
                    "C30",
                    "R",
                    level,
                    resamples,
                    False,
                    smoke=smoke,
                ),
            ]
        )
    for file in ("C30", "IX", "666"):
        for arm in paths.ARMS:
            if arm in arms_by_file.get(file, []):
                contrast(label=f"arm {arm}", file=file, arm=arm, family=False)
    tasks.extend(
        sigma_grid_tasks(level=level, resamples=resamples, smoke=smoke, arms_by_file=arms_by_file)
    )
    if "A" in arms_by_file.get("666cal", []):
        tasks.extend(
            Task(
                f"arm A minus R {name} 666cal",
                "diff",
                metric,
                scope,
                "666cal",
                "A",
                "666cal",
                "R",
                level,
                resamples,
                False,
                smoke=smoke,
            )
            for name, metric, scope in metrics
        )
    for arm in paths.ARMS:
        if arm in arms_by_file.get("PM30", []) and arm in arms_by_file.get("C30", []):
            tasks.extend(
                Task(
                    f"arm {arm} effect on PM30 minus effect on C30 {name}",
                    "diff",
                    metric,
                    scope,
                    "PM30",
                    arm,
                    "C30",
                    arm,
                    level,
                    resamples,
                    False,
                    reference_a="R0",
                    reference_b="R0",
                    smoke=smoke,
                )
                for name, metric, scope in metrics[:2]
            )
    for file, arms in arms_by_file.items():
        for arm in arms:
            if arm in ("R", "R0", *paths.ARMS):
                for name, metric, scope in (
                    ("T", "tail", "clear"),
                    ("above q99", "gt99", "all"),
                    ("belief", "belief", "clear"),
                ):
                    tasks.append(
                        Task(
                            f"absolute {name} {arm} {file}",
                            "abs",
                            metric,
                            scope,
                            file,
                            arm,
                            file,
                            arm,
                            95.0,
                            0,
                            False,
                            smoke=smoke,
                        )
                    )
    return family_checked(tasks=tasks)


def verdict_of(*, facts: dict[str, object]) -> dict[str, object]:
    """Return the plan's verdict by its ordered rule, from the facts the scorer measured.

    Args:
        facts: `controls_ok` (bool), `blocks` (int), and per arm in "A", "B", "C": `t_hi` (upper end
            of the T interval on PM30), `t_hi_threshold`, `t_point`, `crps_hi`, `q01_hi`,
            `above_q99`, `bar`, `c30_t_point`, `t_lo`... see the keys read below.

    Returns:
        The verdict, the best arm, and each arm's gain, harm-guard, bar, and replicate flags.
    """
    arms = {}
    for arm in paths.ARMS:
        f = facts[arm]
        gain = f["t_hi"] < f["threshold"]  # ty: ignore[not-subscriptable, unsupported-operator]
        harm_ok = (
            f["crps_hi"] < CRPS_TOLERANCE  # ty: ignore[not-subscriptable, unsupported-operator]
            and f["q01_hi"] < Q01_TOLERANCE  # ty: ignore[not-subscriptable, unsupported-operator]
            and f["above_q99"] >= ABOVE_Q99_FLOOR  # ty: ignore[not-subscriptable, unsupported-operator]
        )
        arms[arm] = {
            "gain": bool(gain),
            "harm_ok": bool(harm_ok),
            "bar": bool(f["bar"]),  # ty: ignore[not-subscriptable]
            "c30_negative": bool(f["c30_t_point"] < 0),  # ty: ignore[not-subscriptable, unsupported-operator]
            "t_point": f["t_point"],  # ty: ignore[not-subscriptable]
        }
    if not facts["controls_ok"] or facts["blocks"] < paths.MIN_BLOCKS:  # ty: ignore[unsupported-operator]
        return {"verdict": "inconclusive", "best_arm": None, "arms": arms}
    supported = [
        a for a, v in arms.items() if v["gain"] and v["harm_ok"] and v["bar"] and v["c30_negative"]
    ]
    partly = [a for a, v in arms.items() if v["gain"] and v["harm_ok"]]
    if supported:
        verdict, pool = "supported", supported
    elif partly:
        verdict, pool = "partly supported", partly
    else:
        c = facts["C"]
        small = c["t_hi"] < 0 and arms["C"]["harm_ok"]  # ty: ignore[not-subscriptable, unsupported-operator]
        verdict, pool = ("small gain", ["C"]) if small else ("not supported", [])
    best = min(pool, key=lambda a: arms[a]["t_point"]) if pool else None  # ty: ignore[invalid-argument-type]
    return {"verdict": verdict, "best_arm": best, "arms": arms}


def pooled(*, frame: pl.DataFrame, mask: np.ndarray | None, arm: str, column: str) -> float:
    """Return the mean of one arm's loss column on the masked rows."""
    values = frame[f"{column}__{arm}"].to_numpy()
    return float(values[mask].mean() if mask is not None else values.mean())


def summary_tables(*, base: pl.DataFrame, frame: pl.DataFrame, labels: dict[int, str]) -> str:
    """Return the per-slice means of every metric for every arm of one file, as printed text."""
    arms = sorted({c.split("__")[1] for c in frame.columns if "__" in c})
    slices: dict[str, np.ndarray] = {
        "all headline rows": np.ones(base.height, dtype=bool),
        "forecast-clear day-ahead": base["clear"].to_numpy(),
        "forecast-cloudy": base["cloudy"].fill_null(value=False).to_numpy(),
        "forecast-clear any lead": (base["kens"] >= paths.CLEAR_K)
        .fill_null(value=False)
        .to_numpy(),
    }
    if base["obs_clear"].null_count() < base.height:
        slices["observed-clear (CAMS)"] = base["obs_clear"].fill_null(value=False).to_numpy()
    for band in ("1 d", "2-3 d", "4-7 d", "8-14 d"):
        slices[f"lead {band}"] = (base["band"] == band).to_numpy()
    for month in sorted(base["month"].unique().to_list()):
        slices[f"origin month {month}"] = (base["month"] == month).to_numpy()
    for ts_id, label in sorted(labels.items(), key=lambda kv: kv[1]):
        slices[label] = (base["time_series_id"] == ts_id).to_numpy()
    rows = [
        {
            "slice": slice_name,
            "arm": paths.arm_label(arm),
            "rows": int(mask.sum()),
            **{c: pooled(frame=frame, mask=mask, arm=arm, column=c) for c in rows_lib.LOSS_COLUMNS},
        }
        for slice_name, mask in slices.items()
        if mask.any()
        for arm in arms
    ]
    note = (
        f"the sigma-grid arms and {paths.SIGMA_GRID_REFERENCE} are served from "
        f"{paths.SIGMA_GRID_NOTE} (seeds {paths.SIGMA_GRID_SEEDS[0]} to "
        f"{paths.SIGMA_GRID_SEEDS[-1]}) and are descriptive; compare each only with "
        f"{paths.SIGMA_GRID_REFERENCE}, never with the 30-seed rows\n"
        if paths.SIGMA_GRID_REFERENCE in arms
        else ""
    )
    with pl.Config(tbl_rows=2000, tbl_cols=30, float_precision=4):
        return note + str(pl.DataFrame(rows))


def tasks_in_pool(*, tasks: list[Task], workers: int) -> list[dict[str, object]]:
    """Run the tasks in a pool of single-thread workers and return their results in order."""
    with multiprocessing.get_context("spawn").Pool(workers, maxtasksperchild=4) as pool:
        return pool.map(run_task, tasks, chunksize=1)


def look(*, smoke: bool) -> None:
    """Build the headline rows and score R only: the interim data look."""
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    reference_path = (
        paths.served_dir(file="PM30") / "R0.parquet" if smoke else paths.FILES["PM30"].export
    )
    window = rows_lib.window_for(smoke=smoke)
    reference = rows_lib.read_served(path=reference_path, headline_end=window.headline_end)
    base, days, notes = rows_lib.build_base(reference=reference, smoke=smoke)
    base.write_parquet(BASE_PATH)
    days.write_parquet(DAYS_PATH)
    NOTES_PATH.write_text(
        json.dumps(
            {**notes, "headline_rows": base.height, "farm_days": days.height}, indent=2, default=str
        )
    )
    params = parameters_by_refit()
    labels = paths.farm_labels(time_series_ids=pv_sites()["time_series_id"].to_list())
    lines = [
        "## Data look (interim: printed before any arm is scored)",
        (
            f"headline rows {base.height:,}; day-ahead farm-days {days.height:,}; "
            f"eligible and forecast-clear {int((days['eligible'] & days['clear']).sum()):,}; "
            f"clear rule: {notes['clear_rule']}"
        ),
    ]
    ratio = (
        days.filter(pl.col("eligible") & pl.col("clear"))
        .join(
            params.select(
                pl.col("time_series_id").cast(pl.Int8), "refit", "capacity_before_mw", "m", "clip"
            ),
            on=["time_series_id", "refit"],
        )
        .with_columns(ratio=pl.col("obs_peak_mw") / pl.col("capacity_before_mw"))
    )
    ratio.write_parquet(SCORE_DIR / "data_look.parquet")
    by_farm = (
        ratio.group_by("time_series_id")
        .agg(
            farm_days=pl.len(),
            median_ratio=pl.col("ratio").median(),
            p90_ratio=pl.col("ratio").quantile(0.9),
            max_ratio=pl.col("ratio").max(),
            above_1=(pl.col("ratio") > 1.0).mean(),
            clip=pl.col("clip").mean(),
            margin=pl.col("m").mean(),
        )
        .with_columns(farm=pl.col("time_series_id").replace_strict(labels, return_dtype=pl.String))
        .sort("farm")
        .drop("time_series_id")
    )
    lines.append("observed daily peak over capacity_before on forecast-clear day-ahead farm-days:")
    with pl.Config(tbl_rows=50, float_precision=3):
        lines.append(str(by_farm))
    rows_r, peaks_r = score_file(file="PM30", base=base, days=days, smoke=smoke, only=("R",))
    for file in (*paths.FILE_NAMES, *paths.STORED_EXPORTS):
        if smoke and file != "PM30":
            continue
        frame, peaks = (
            (rows_r, peaks_r)
            if file == "PM30"
            else score_file(file=file, base=base, days=days, smoke=smoke, only=("R",))
        )
        belief = believability(
            days=days.join(peaks, on=rows_lib.FARM_DAY, how="left"), arm="R", params=params
        )
        above = pooled(frame=frame, mask=None, arm="R", column="gt99")
        lines.append(
            f"R on {file}: believability share {belief.get('share')}, clip-binding share "
            f"{belief.get('binding_share')} (failing farm-days "
            f"{belief.get('binding_share_failing')}), farm-days {belief.get('n')}; "
            f"share above q99 {above:.4f}"
        )
    report = "\n".join(lines)
    print(report, flush=True)
    (SCORE_DIR / "data_look_report.txt").write_text(report + "\n")


def full(*, smoke: bool, workers: int, resamples: int) -> None:
    """Score every file and arm, compute the intervals and the verdict, and write the report."""
    SCORE_DIR.mkdir(parents=True, exist_ok=True)
    if not BASE_PATH.exists():
        look(smoke=smoke)
    base = pl.read_parquet(BASE_PATH)
    days = pl.read_parquet(DAYS_PATH)
    params = parameters_by_refit()
    labels = paths.farm_labels(time_series_ids=pv_sites()["time_series_id"].to_list())
    out = ["# Experiment 775 score report (private; contains no generator names)"]
    notes = json.loads(NOTES_PATH.read_text())
    out.append(f"rows and farm-days: {notes}")
    arms_by_file: dict[str, list[str]] = {}
    beliefs: dict[str, dict[str, dict[str, object]]] = {}
    pooled_stats: dict[str, dict[str, dict[str, float]]] = {}
    files = ["PM30"] if smoke else [*paths.FILE_NAMES, *paths.STORED_EXPORTS]
    for file in files:
        if file not in paths.FILES and file not in paths.STORED_EXPORTS:
            continue
        frame, peaks = score_file(file=file, base=base, days=days, smoke=smoke, only=None)
        frame.write_parquet(SCORE_DIR / f"rows_{file}.parquet")
        file_days = days.join(peaks, on=rows_lib.FARM_DAY, how="left")
        file_days.write_parquet(SCORE_DIR / f"days_{file}.parquet")
        arms = sorted({c.split("__")[1] for c in frame.columns if "__" in c} - {"clim"})
        arms_by_file[file] = arms
        beliefs[file] = {arm: believability(days=file_days, arm=arm, params=params) for arm in arms}
        clear_mask = base["clear"].to_numpy()
        pooled_stats[file] = {
            arm: {
                "crps": pooled(frame=frame, mask=None, arm=arm, column="crps"),
                "mae": pooled(frame=frame, mask=None, arm=arm, column="mae"),
                "gt99": pooled(frame=frame, mask=None, arm=arm, column="gt99"),
                "T": pooled(frame=frame, mask=clear_mask, arm=arm, column="tail")
                if clear_mask.any()
                else float("nan"),
            }
            for arm in arms
        }
        out.append(f"\n## File {file}: summary by slice (points of stored capacity)")
        out.append(summary_tables(base=base, frame=frame, labels=labels))
        out.append(f"\n## File {file}: believability by arm")
        for arm, belief in beliefs[file].items():
            farms = belief.get("farms", {})
            by_farm = ", ".join(
                f"{labels[k]} {v[1]:.3f} (n {v[0]})"
                for k, v in sorted(farms.items(), key=lambda kv: labels[kv[0]])  # ty: ignore[unresolved-attribute]
            )  # ty: ignore[invalid-argument-type, unresolved-attribute]
            out.append(
                f"{paths.arm_label(arm)}: n {belief.get('n')}, share {belief.get('share')}, "
                f"gap above 2 points {belief.get('gap2_share')}, "
                f"clip-binding {belief.get('binding_share')} "
                f"(on failing {belief.get('binding_share_failing')}); by farm: {by_farm}"
            )
        del frame, file_days
    tasks = make_tasks(resamples=resamples, smoke=smoke, arms_by_file=arms_by_file)
    results = tasks_in_pool(tasks=tasks, workers=workers)
    table = pl.DataFrame(
        [
            {k: v for k, v in r.items() if k not in ("reference_a", "reference_b", "smoke")}
            for r in results
        ],
        infer_schema_length=None,
    )
    with pl.Config(tbl_rows=500, tbl_cols=30, float_precision=4):
        out.append(
            "\n## Contrasts: point, 99.444% interval (95% for absolute rows), points of capacity"
        )
        out.append(
            str(
                table.select(
                    "label",
                    "family",
                    "n_rows",
                    "n_blocks",
                    "point",
                    "lo",
                    "hi",
                    pl.col("mae_difference")
                    if "mae_difference" in table.columns
                    else pl.lit(None).alias("mae_difference"),
                )
            )
        )
    table.write_parquet(SCORE_DIR / "contrasts.parquet")
    by_label = {r["label"]: r for r in results}
    controls_ok, control_lines = control_status(file_stats=pooled_stats, smoke=smoke)
    out.extend(control_lines)
    facts = collect_facts(
        by_label=by_label,  # ty: ignore[invalid-argument-type]
        beliefs=beliefs,
        pooled_stats=pooled_stats,
        controls_ok=controls_ok,
        smoke=smoke,
    )
    decision = verdict_of(facts=facts)
    out.append(f"\n## Verdict\n{json.dumps(decision, indent=2, default=str)}")
    VERDICT_PATH.write_text(
        json.dumps({"decision": decision, "facts": facts}, indent=2, default=str)
    )
    REPORT_PATH.write_text("\n".join(out) + "\n")
    print("\n".join(out), flush=True)


def control_status(
    *, file_stats: dict[str, dict[str, dict[str, float]]], smoke: bool
) -> tuple[bool, list[str]]:
    """Return whether R reproduces experiment 745's printed scores and R-po matches the stored."""
    lines = ["\n## Controls"]
    ok = True
    if smoke:
        lines.append("smoke test: the printed-score control is not applicable")
        return True, lines
    for file, printed in paths.PRINTED_CRPS.items():
        r = file_stats[file]["R"]
        crps_ok = abs(r["crps"] - printed) < PRINT_TOLERANCE
        share_ok = abs(r["gt99"] - paths.PRINTED_ABOVE_Q99[file]) < PRINT_TOLERANCE
        lines.append(
            f"R on {file}: CRPS {r['crps']:.4f} (printed {printed}), share above q99 "
            f"{r['gt99']:.4f} (printed {paths.PRINTED_ABOVE_Q99[file]}): {crps_ok and share_ok}"
        )
        ok &= crps_ok and share_ok
    controls = (
        json.loads(paths.CONTROLS_PATH.read_text())
        if paths.CONTROLS_PATH.exists()
        else {"passes": False}
    )
    lines.append(f"R-po against the stored per-seed tables: {controls}")
    return bool(ok and controls["passes"]), lines


def collect_facts(
    *,
    by_label: dict[str, dict[str, object]],
    beliefs: dict[str, dict[str, dict[str, object]]],
    pooled_stats: dict[str, dict[str, dict[str, float]]],
    controls_ok: bool,
    smoke: bool,
) -> dict[str, object]:
    """Return the numbers the verdict rule reads."""
    facts: dict[str, object] = {"controls_ok": controls_ok}
    t_r0 = pooled_stats["PM30"]["R0"]["T"]
    facts["T_R0_PM30"] = t_r0
    for number, arm in enumerate(paths.ARMS, start=1):
        t = by_label[f"K{number} arm {arm} T PM30"]
        c30 = by_label.get(f"arm {arm} T C30")
        facts[arm] = {
            "t_point": t["point"],
            "t_hi": t["hi"],
            "threshold": -C_THRESHOLD_SHARE * t_r0 if arm == "C" else 0.0,
            "crps_hi": by_label[f"K{number} arm {arm} CRPS PM30"]["hi"],
            "q01_hi": by_label[f"K{number} arm {arm} q01 PM30"]["hi"],
            "above_q99": pooled_stats["PM30"][arm]["gt99"],
            "bar": meets_bar(belief=beliefs["PM30"][arm]),
            "c30_t_point": c30["point"] if c30 else float("nan"),
        }
    facts["blocks"] = min(
        int(by_label[f"K{n} arm {a} T PM30"]["n_blocks"])  # ty: ignore[invalid-argument-type]
        for n, a in enumerate(paths.ARMS, start=1)
    )
    facts["smoke"] = smoke
    return facts


def main() -> None:
    """Run one stage of the scorer."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("look", "all"), required=True)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--resamples", type=int, default=paths.RESAMPLES)
    args = parser.parse_args()
    paths.require_marker(phase="data_look" if args.stage == "look" else "score")
    started = datetime.now(tz=UTC)
    if args.stage == "look":
        look(smoke=args.smoke)
    else:
        full(smoke=args.smoke, workers=args.workers, resamples=args.resamples)
    print(
        f"stage {args.stage} took {(datetime.now(tz=UTC) - started).total_seconds():.0f} s",
        flush=True,
    )


if __name__ == "__main__":
    paths.guarded_main(main)
