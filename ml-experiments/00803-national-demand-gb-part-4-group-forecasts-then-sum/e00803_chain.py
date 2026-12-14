"""Experiment 803: run one pair of month and seed, and store everything it produced.

A pair reads experiment 799's rows table (read only), builds the fold exactly as 799's chain does
(`_frames`: the arm `k1`'s lag source, the date-time columns, each training target as of the fold's
training cutoff, the origin check), then:

1. trains stage 1 (`e00799_model.GbK1`, `e00799_train.train_step` unedited, 799's two steps) on the
   14 groups: once on every training row (the all-rows network) and once for each of the
   `OOF_GROUPS` out-of-fold groups (`e00803_oof`), each without its own blocks and their embargo
   days;
2. forecasts every training row out of fold (the held block's knot is clamped), every training row
   in sample, and the held weeks and the test month with the all-rows network;
3. fits the ridge offset and each arm's stage 2 (`e00803_stage2`), and the two joint fits of `H3`;
4. writes each arm's national forecasts, the groups' forecasts, the references, the diagnostics,
   and the loss histories.

Outputs, in `pairs/<month>/s<seed>/` under the output root:

- `stage1/models` (state dicts), `stage1/predictions.parquet` (the groups, `row_kind` `test` and
  `val`), `diagnostics.json`, `losses.json`, `references.parquet`;
- `<arm>/predictions.parquet` (`series_id`, `time`, `valid_time`, `local_date`, `row_kind`,
  `target_mw`, and `q01` to `q99`, in MW, for Great Britain) and `<arm>/summary.json`;
- `done.json`, written last with the code fingerprint.

The folder is written under a temporary name and renamed into place. A pair that raises writes
`s<seed>.failure.json` (the message and the traceback) and exits with `EXIT_CHAIN_FAILED`.
"""

import argparse
import copy
import json
import os
import shutil
import sys
import time
import traceback
from dataclasses import asdict, dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Final, cast

import numpy as np
import polars as pl
import torch
from e00778_gate import month_bounds
from e00799_gate import input_tables
from e00799_model import GbK1, Widths, mixture_quantiles
from e00799_settings import (
    NATIONAL_SERIES_ID,
    QUANTILE_LEVELS,
    STEP_ENS,
    STEP_FINETUNE,
    RunSettings,
    Step,
)
from e00799_settings import Arm as Arm799
from e00799_train import StepResult, Tensors, train_step
from e00799_world import (
    Arrays,
    Layout,
    Standardiser,
    TargetScale,
    apply_training_targets,
    assert_known_at_origin,
    assert_targets_known_at_cutoff,
    build_arrays,
    build_grid,
    expected_table,
    fit_standardiser,
    fit_target_scale,
    knot_count,
    layout_for,
    read_rows,
    read_vintages,
    select_rows,
    series_index,
    source_dir,
    step_standardiser,
    test_rows,
    training_cutoff_time,
    use_lag_source,
    with_calendar,
)
from e00803_gate import (
    EXIT_CHAIN_FAILED,
    EXIT_GATE,
    EXIT_SHORT_FOLD,
    add_common_arguments,
    check_months,
    code_fingerprint,
    failure_path,
    gate_or_smoke,
    pair_dir,
    write_atomic,
)
from e00803_oof import (
    block_start,
    clamp_knot_position,
    oof_group,
    week_start,
)
from e00803_oof import in_embargo as _in_embargo
from e00803_settings import (
    ARM_BY_NAME,
    GROUP_IDS,
    HELD_WEEK_ANCHOR,
    HELD_WEEK_PERIOD,
    INPUT_ROOT_SLUG,
    MIN_OOF_TRAIN_HOURS,
    N_GROUPS,
    NESO_SOLAR_COLUMNS,
    OOF_GROUP_LADDER,
    OOF_GROUPS,
    REFERENCE_ARM,
    RUN,
    Arm,
)
from e00803_stage2 import (
    N_LAG_INPUTS,
    InputScale,
    Stage2Data,
    SummationNet,
    fit_ridge,
    mixture_moments,
    train_joint,
    train_stage2,
)
from studies.sources import ML_EXPERIMENTS_DATA_DIR

QUANTILE_COLUMNS: Final[tuple[str, ...]] = tuple(
    f"q{round(level * 100):02d}" for level in QUANTILE_LEVELS
)
PREDICT_BATCH: Final[int] = 65_536
K1_ARM: Final[str] = "k1"
"""799's arm whose lag source 803 reads."""


def layout_arm(*, settings: RunSettings) -> Arm799:
    """Return 799's K1 with NESO's embedded solar forecast added to the weather block (`K1-Ns`)."""
    return replace(settings.arm(name=K1_ARM), name=REFERENCE_ARM, add_weather=NESO_SOLAR_COLUMNS)


FIRST_SCORED_MONTH: Final[str] = "2023-01"
"""The first scored month; a smoke run may forecast a test month only before it."""
EXIT_GATE_CODE: Final[int] = EXIT_GATE
"""The exit code of a pair that a review marker or a refused option stopped."""


class ShortFoldError(RuntimeError):
    """An out-of-fold network's training rows fall below `MIN_OOF_TRAIN_HOURS`."""


def input_root() -> Path:
    """Return experiment 799's data folder, whose `tables/` 803 reads."""
    return ML_EXPERIMENTS_DATA_DIR / INPUT_ROOT_SLUG


def build_frame(*, settings: RunSettings, month: str, root: Path) -> pl.DataFrame:
    """Build the rows of the 09:00 UTC origin up to the end of the test month, with the targets.

    The same steps as `e00799_chain._frames`: read the rows, check them against the origin, apply
    the arm `k1`'s lag source, join the date-time columns, and replace each training target by its
    value as of the fold's training cutoff.

    Args:
        settings: The run settings.
        month: The test month.
        root: Experiment 799's data folder.

    Returns:
        The rows of every series.
    """
    arm = settings.arm(name=K1_ARM)
    origin = settings.origin(name=arm.origin)
    last_day = month_bounds(month=month)[1]
    rows = read_rows(settings=settings, root=root, origin=origin, sealed=False).filter(
        pl.col("local_date") <= last_day
    )
    assert_known_at_origin(settings=settings, origin=origin, frame=rows)
    rows = use_lag_source(frame=rows, arm=arm)
    grid = build_grid(
        settings=settings,
        tables=input_tables(settings=settings),
        source=source_dir(settings=settings),
        first=rows["time"].min(),
        last=rows["time"].max(),
    )
    rows = with_calendar(rows=rows, grid=grid)
    cutoff = training_cutoff_time(month=month)
    rows = apply_training_targets(frame=rows, vintages=read_vintages(root=root), cutoff=cutoff)
    assert_targets_known_at_cutoff(frame=rows, cutoff=cutoff)
    return rows


def _limit(*, rows: pl.DataFrame, limit_days: int | None) -> pl.DataFrame:
    """Keep the rows of the newest `limit_days` target days, for a CPU smoke on a tiny slice."""
    if limit_days is None or rows.is_empty():
        return rows
    newest = rows["local_date"].max()
    if newest is None:
        return rows
    return rows.filter(pl.col("local_date") > pl.lit(newest) - pl.duration(days=limit_days))


def subset(*, arrays: Arrays, mask: np.ndarray) -> Arrays:
    """Return the rows of `arrays` where `mask` holds."""
    return Arrays(
        x=arrays.x[mask],
        z=arrays.z[mask],
        series=arrays.series[mask],
        weight=arrays.weight[mask],
        keys=arrays.keys.filter(pl.Series(mask)),
        imputed=arrays.imputed,
    )


ARM_ORDER: Final[dict[str, int]] = {name: i for i, name in enumerate(ARM_BY_NAME)}


def keep_mask(*, keys: pl.DataFrame, group: int | None, groups: int = OOF_GROUPS) -> np.ndarray:
    """Return which rows an out-of-fold network of `group` may train on (all, if group is None).

    Args:
        keys: Rows with `local_date`.
        group: The held group, or None for the all-rows network.
        groups: The number of out-of-fold groups of the fold.

    Returns:
        A Boolean array, True for a row the network may train and early-stop on.
    """
    if group is None:
        return np.ones(keys.height, dtype=bool)
    dates = pl.col("local_date")
    return keys.select(
        keep=(oof_group(dates=dates, groups=groups) != group)
        & ~_in_embargo(dates=dates, group=group, groups=groups)
    )["keep"].to_numpy()


@dataclass
class Fold:
    """Everything stage 1 needs for one fold, built once and shared by every network.

    Attributes:
        mode: `groups` or `all15`.
        layout: The layout (one for every step).
        standardiser: The fold's standardiser, fitted on the all-rows step 1 training rows.
        table: The expected-input table.
        table_start: The table's first hour.
        scale: The target scale (every series).
        step_arrays: For each step name, the training and held arrays.
        widths: The input widths.
        n_knots: The number of monthly knots.
    """

    mode: str
    layout: Layout
    standardiser: Standardiser
    table: np.ndarray
    table_start: datetime
    scale: TargetScale
    step_arrays: dict[str, tuple[Arrays, Arrays]]
    widths: Widths
    n_knots: int


STEPS: Final[tuple[Step, ...]] = (STEP_ENS, STEP_FINETUNE)


def build_fold(
    *,
    settings: RunSettings,
    ens: pl.DataFrame,
    month: str,
    mode: str,
    limit_days: int | None,
) -> Fold:
    """Build the arrays of one fold's stage 1 (`groups` leaves the national series out).

    Args:
        settings: The run settings.
        ens: The rows of every series.
        month: The test month.
        mode: `groups` or `all15`.
        limit_days: Keep only the newest this-many training days per step, or None.

    Returns:
        The fold.
    """
    layout = layout_for(settings=settings, arm=layout_arm(settings=settings), step=STEP_ENS)
    scale_rows, _ = select_rows(
        settings=settings, frame=ens, step=STEP_ENS, month=month, layout=layout
    )
    scale = fit_target_scale(frame=scale_rows, settings=settings)
    rows = ens if mode == "all15" else ens.filter(pl.col("series_id") != NATIONAL_SERIES_ID)
    selected = {
        step.name: tuple(
            _limit(rows=part, limit_days=limit_days)
            for part in select_rows(
                settings=settings, frame=rows, step=step, month=month, layout=layout
            )
        )
        for step in STEPS
    }
    standardiser = step_standardiser(layout=layout, train=selected[STEP_ENS.name][0], previous=None)
    table, table_start = expected_table(
        rows=rows, layout=layout, standardiser=standardiser, settings=settings
    )
    step_arrays = {
        name: tuple(
            build_arrays(
                settings=settings,
                rows=part,
                layout=layout,
                standardiser=standardiser,
                scale=scale,
                table=table,
                table_start=table_start,
            )
            for part in parts
        )
        for name, parts in selected.items()
    }
    return Fold(
        mode=mode,
        layout=layout,
        standardiser=standardiser,
        table=table,
        table_start=table_start,
        scale=scale,
        step_arrays=step_arrays,
        widths=Widths.of(layout=layout),
        n_knots=knot_count(settings=settings, month=month),
    )


def fit_stage1(
    *,
    fold: Fold,
    group: int | None,
    n_oof: int,
    seed: int,
    device: str,
    max_epochs: int | None,
    tag: int,
) -> tuple[GbK1, list[StepResult]]:
    """Train one stage 1 network through 799's two steps, without an out-of-fold group's rows.

    Args:
        fold: The fold.
        group: The held group, or None for the all-rows network.
        n_oof: The number of out-of-fold groups of the fold.
        seed: The pair's seed.
        device: The torch device.
        max_epochs: A cap on every step's epochs, or None.
        tag: A number that separates the batch-order seeds of the five networks.

    Returns:
        The trained network and each step's result.
    """
    torch.manual_seed(seed * 100 + tag)
    model = GbK1(n_series=len(fold.scale.series_ids), n_knots=fold.n_knots, widths=fold.widths).to(
        device
    )
    model.table = torch.from_numpy(fold.table).to(device)
    model.pretraining = False
    model.use_widths(widths=fold.widths)
    results = []
    for index, step in enumerate(STEPS):
        train, held = fold.step_arrays[step.name]
        train = subset(arrays=train, mask=keep_mask(keys=train.keys, group=group, groups=n_oof))
        held = subset(arrays=held, mask=keep_mask(keys=held.keys, group=group, groups=n_oof))
        results.append(
            train_step(
                model=model,
                step=step,
                train=Tensors.of(arrays=train, device=device),
                val=Tensors.of(arrays=held, device=device),
                seed=(seed * 100 + tag) * 1000 + index,
                max_epochs=max_epochs,
            )
        )
        if index == 0:
            model.freeze_old_knots()
    return model, results


def predict_raw(*, model: GbK1, x: np.ndarray, series: np.ndarray, device: str) -> np.ndarray:
    """Return the raw mixture outputs (rows, 9) of a network on input rows."""
    model.eval()
    out = []
    with torch.no_grad():
        for start in range(0, len(x), PREDICT_BATCH):
            xb = torch.from_numpy(x[start : start + PREDICT_BATCH]).to(device)
            sb = torch.from_numpy(series[start : start + PREDICT_BATCH]).to(device)
            out.append(model(xb, sb).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 9), dtype=np.float32)


def quantiles_mw(*, out: np.ndarray, series: np.ndarray, scale: TargetScale) -> np.ndarray:
    """Return each row's 11 quantiles in MW, sorted, from raw mixture outputs."""
    with torch.no_grad():
        z = mixture_quantiles(out=torch.from_numpy(out)).numpy()
    mw = z * scale.std_mw[series, None] + scale.mean_mw[series, None]
    return np.sort(mw, axis=1).astype(np.float32)


def clamped(
    *, settings: RunSettings, widths: Widths, arrays: Arrays, starts: pl.Series
) -> np.ndarray:
    """Return a copy of the input rows with each knot position clamped to the start's last knot."""
    x = arrays.x.copy()
    column = widths.lag_column(name="knot_position")
    x[:, column] = clamp_knot_position(settings=settings, starts=starts, position=x[:, column])
    return x


def block_clamped(*, settings: RunSettings, widths: Widths, arrays: Arrays, by: str) -> np.ndarray:
    """Clamp each row's knot to the start of its 4-week block (`block`) or its week (`week`)."""
    dates = pl.col("local_date")
    start = block_start(dates=dates) if by == "block" else week_start(dates=dates)
    starts = arrays.keys.select(start=start)["start"]
    return clamped(settings=settings, widths=widths, arrays=arrays, starts=starts)


@dataclass
class Stage1Outputs:
    """The raw outputs of stage 1 on the rows stage 2 needs.

    Attributes:
        union: The step-1 training and held rows of the groups, joined (their keys and arrays).
        is_held: Which union rows are held weeks.
        oof: Raw outputs of the out-of-fold networks on the union rows, knots clamped to the block.
        insample: Raw outputs of the all-rows network on the union rows, knots as they are.
        held_clamped: Raw outputs of the all-rows network on the union rows, knots clamped to the
            row's week (used on the held weeks).
        x_insample: The union rows' input rows.
        x_clamped: The union rows' input rows with each knot clamped to the row's week.
    """

    union: Arrays
    is_held: np.ndarray
    oof: np.ndarray
    insample: np.ndarray
    held_clamped: np.ndarray
    x_clamped: np.ndarray


def concat_arrays(*, first: Arrays, second: Arrays) -> Arrays:
    """Return two row sets of the same layout, one after the other."""
    return Arrays(
        x=np.concatenate([first.x, second.x]),
        z=np.concatenate([first.z, second.z]),
        series=np.concatenate([first.series, second.series]),
        weight=np.concatenate([first.weight, second.weight]),
        keys=pl.concat([first.keys, second.keys]),
        imputed=first.imputed + second.imputed,
    )


def forecast_union(
    *,
    settings: RunSettings,
    fold: Fold,
    networks: list[GbK1],
    full: GbK1,
    device: str,
) -> Stage1Outputs:
    """Forecast every step 1 row of the groups out of fold, in sample, and with the knot clamped.

    Args:
        settings: The run settings.
        fold: The fold.
        networks: The out-of-fold networks, indexed by their held group.
        full: The all-rows network.
        device: The torch device.

    Returns:
        The outputs.
    """
    train, held = fold.step_arrays[STEP_ENS.name]
    union = concat_arrays(first=train, second=held)
    is_held = np.concatenate([np.zeros(train.x.shape[0], bool), np.ones(held.x.shape[0], bool)])
    n_oof = len(networks)
    group = union.keys.select(g=oof_group(dates=pl.col("local_date"), groups=n_oof))["g"].to_numpy()
    x_block = block_clamped(settings=settings, widths=fold.widths, arrays=union, by="block")
    x_week = block_clamped(settings=settings, widths=fold.widths, arrays=union, by="week")
    oof = np.full((union.x.shape[0], 9), np.nan, dtype=np.float32)
    for held_group, model in enumerate(networks):
        index = np.flatnonzero(group == held_group)
        if keep_mask(keys=union.keys[index], group=held_group, groups=n_oof).any():
            msg = f"network {held_group} would forecast rows it trained on"
            raise RuntimeError(msg)
        oof[index] = predict_raw(
            model=model, x=x_block[index], series=union.series[index], device=device
        )
    insample = predict_raw(model=full, x=union.x, series=union.series, device=device)
    held_clamped = predict_raw(model=full, x=x_week, series=union.series, device=device)
    return Stage1Outputs(
        union=union,
        is_held=is_held,
        oof=oof,
        insample=insample,
        held_clamped=held_clamped,
        x_clamped=x_week,
    )


def assemble(
    *, hours: pl.DataFrame, keys: pl.DataFrame, values: np.ndarray, settings: RunSettings
) -> tuple[np.ndarray, np.ndarray]:
    """Return one row per hour, with each group's row of `values` side by side.

    Args:
        hours: The hours (`time`).
        keys: The `series_id` and `time` of each row of `values`.
        values: The per-row values, (rows,) or (rows, k).
        settings: The run settings.

    Returns:
        An array (hours, 14, k) with NaN where a group has no row, and the rows of `hours` where
        every group has a row.
    """
    del settings
    flat = values.reshape(len(values), -1)
    out = np.full((hours.height, N_GROUPS, flat.shape[1]), np.nan, dtype=np.float32)
    indexed = keys.with_row_index("row").select("series_id", "time", "row")
    for j, group_id in enumerate(GROUP_IDS):
        rows = (
            hours.select("time")
            .join(indexed.filter(pl.col("series_id") == group_id), on="time", how="left")["row"]
            .to_numpy()
        )
        present = ~np.isnan(rows.astype(np.float64))
        out[present, j] = flat[rows[present].astype(np.int64)]
    complete = ~np.isnan(out).any(axis=(1, 2))
    return out, complete


@dataclass
class NationalRows:
    """The national series' training, held-out, and test rows, as arrays.

    Attributes:
        standardiser: The national columns' standardiser (fitted on the national training rows).
        train: The training rows' arrays.
        held: The held weeks' arrays.
        test: The test month's arrays.
        widths: The national input widths.
    """

    standardiser: Standardiser
    train: Arrays
    held: Arrays
    test: Arrays
    widths: Widths


def build_national(
    *, settings: RunSettings, ens: pl.DataFrame, month: str, fold: Fold, limit_days: int | None
) -> NationalRows:
    """Build the national series' arrays with their own standardiser and expected-input table."""
    national = ens.filter(pl.col("series_id") == NATIONAL_SERIES_ID)
    train, held = (
        _limit(rows=part, limit_days=limit_days)
        for part in select_rows(
            settings=settings, frame=national, step=STEP_ENS, month=month, layout=fold.layout
        )
    )
    standardiser = fit_standardiser(frame=train, columns=fold.layout.features)
    table, table_start = expected_table(
        rows=national, layout=fold.layout, standardiser=standardiser, settings=settings
    )
    test = test_rows(frame=national, month=month)
    arrays = [
        build_arrays(
            settings=settings,
            rows=part,
            layout=fold.layout,
            standardiser=standardiser,
            scale=fold.scale,
            table=table,
            table_start=table_start,
        )
        for part in (train, held, test)
    ]
    return NationalRows(
        standardiser=standardiser,
        train=arrays[0],
        held=arrays[1],
        test=arrays[2],
        widths=fold.widths,
    )


def national_inputs(*, arrays: Arrays, widths: Widths) -> tuple[np.ndarray, np.ndarray]:
    """Return a national row set's standardised columns and its lag block's first 6 columns."""
    n = widths.n_features
    return arrays.x[:, :n], arrays.x[:, n : n + N_LAG_INPUTS]


def stage2_data(
    *,
    settings: RunSettings,
    national: Arrays,
    widths: Widths,
    outputs: Stage1Outputs,
    raw: np.ndarray,
    x_groups: np.ndarray | None,
    row_filter: np.ndarray | None = None,
) -> tuple[Stage2Data, np.ndarray]:
    """Join a national row set to the 14 groups' raw outputs of the same hours.

    Args:
        settings: The run settings.
        national: The national rows' arrays.
        widths: The national input widths.
        outputs: Stage 1's outputs (their keys).
        raw: The raw outputs of the union rows to read (rows, 9).
        x_groups: The union rows' input rows, for the joint training, or None.
        row_filter: Which of `national`'s rows to keep (before dropping incomplete hours), or None.

    Returns:
        The data (hours with all 14 groups only), and the mask of `national`'s rows kept.
    """
    hours = national.keys.select("time")
    z_group = outputs.union.z
    values = [raw, z_group[:, None]]
    keys = outputs.union.keys
    out, complete = assemble(
        hours=hours, keys=keys, values=np.concatenate(values, axis=1), settings=settings
    )
    if row_filter is not None:
        complete &= row_filter
    cols, lag = national_inputs(arrays=national, widths=widths)
    group_x = None
    if x_groups is not None:
        group_x_full, _ = assemble(hours=hours, keys=keys, values=x_groups, settings=settings)
        group_x = torch.from_numpy(np.nan_to_num(group_x_full[complete]))
    data = Stage2Data(
        group_out=torch.from_numpy(out[complete, :, :9]),
        lag=torch.from_numpy(lag[complete]),
        national=torch.from_numpy(cols[complete]),
        z=torch.from_numpy(national.z[complete]),
        group_z=torch.from_numpy(out[complete, :, 9]),
        group_x=group_x,
    )
    return data, complete


def group_series_index(*, settings: RunSettings) -> torch.Tensor:
    """Return the 14 groups' series indices, in `GROUP_IDS` order."""
    index = series_index(settings=settings)
    return torch.tensor([index[g] for g in GROUP_IDS], dtype=torch.long)


def moments_of(*, data: Stage2Data) -> np.ndarray:
    """Return the moments (rows, 14, 3) of a row set's group outputs."""
    with torch.no_grad():
        return mixture_moments(out=data.group_out).numpy()


def make_net(*, arm: Arm, train: Stage2Data, widths: Widths) -> SummationNet:
    """Fit the standardiser and the ridge offset on the training rows and build stage 2."""
    moments = moments_of(data=train)
    coef, intercept = fit_ridge(features=moments[:, :, 0], target=train.z.numpy())
    return SummationNet(
        scale=InputScale.fit(moments=moments),
        ridge_coef=coef,
        ridge_intercept=intercept,
        widths=(
            (widths.weather, widths.history, widths.datetime, widths.mixer)
            if arm.encoders
            else None
        ),
    )


def stage2_widths(*, net: SummationNet) -> list[int] | None:
    """Return the stage 2 encoder widths (weather, history, date-time, mixer), or None."""
    return None if net.widths is None else list(net.widths)


# ---------------------------------------------------------------------------------------------
# The pair
# ---------------------------------------------------------------------------------------------


@dataclass
class Bundle:
    """Stage 1 for one mode: the all-rows network, the out-of-fold networks, and their outputs.

    Attributes:
        fold: The fold.
        full: The all-rows network.
        networks: The out-of-fold networks.
        outputs: Their forecasts of the step 1 rows.
        results: Every fit's step results, `all` then `g0` to `g3`.
        test: The test month's group arrays (empty in a smoke run).
        test_out: The all-rows network's raw outputs on the test rows.
        gpu_seconds: The seconds spent fitting.
        n_oof: The number of out-of-fold groups the fold used (4, or more for a short fold).
    """

    fold: Fold
    full: GbK1
    networks: list[GbK1]
    outputs: Stage1Outputs
    results: dict[str, list[StepResult]]
    test: Arrays | None
    test_out: np.ndarray | None
    gpu_seconds: float
    n_oof: int


def oof_training_hours(*, train: Arrays, mode: str, n_oof: int) -> list[float]:
    """Return the training hours of each out-of-fold network of a fold with `n_oof` groups."""
    per_row = N_GROUPS + (1 if mode == "all15" else 0)
    return [
        int(keep_mask(keys=train.keys, group=group, groups=n_oof).sum()) / per_row
        for group in range(n_oof)
    ]


def choose_oof_groups(*, train: Arrays, mode: str, month: str, limit_days: int | None) -> int:
    """Return how many out-of-fold groups a fold uses: the first ladder count that is long enough.

    The rule is deterministic: try `OOF_GROUP_LADDER` (4, 5, 6, 7, 8) in order and take the first
    count for which every out-of-fold network trains on at least `MIN_OOF_TRAIN_HOURS` hours. More
    groups hold out a smaller share of the rows, but the smallest network also depends on how the
    4-week blocks line up with the fold's first day, so the ladder goes beyond 5.

    Args:
        train: The step 1 training rows of the fold.
        mode: The stage 1 mode.
        month: The test month.
        limit_days: A smoke run's day limit, which skips the rule.

    Returns:
        The number of groups.

    Raises:
        ShortFoldError: If no count on the ladder is long enough.
    """
    if limit_days is not None:
        return OOF_GROUPS
    shortest = {}
    for n_oof in OOF_GROUP_LADDER:
        shortest[n_oof] = min(oof_training_hours(train=train, mode=mode, n_oof=n_oof))
        if shortest[n_oof] >= MIN_OOF_TRAIN_HOURS:
            return n_oof
    msg = (
        f"every out-of-fold network of {month} is shorter than {MIN_OOF_TRAIN_HOURS} hours for "
        f"every count of groups; the shortest by count is {shortest}"
    )
    raise ShortFoldError(msg)


def stage1_bundle(
    *,
    settings: RunSettings,
    ens: pl.DataFrame,
    month: str,
    mode: str,
    seed: int,
    device: str,
    forecast_test: bool,
    max_epochs: int | None,
    limit_days: int | None,
) -> Bundle:
    """Train the five stage 1 networks of a mode and forecast with them.

    Raises:
        ShortFoldError: If an out-of-fold network trains on fewer than `MIN_OOF_TRAIN_HOURS`.
    """
    started = time.monotonic()
    fold = build_fold(settings=settings, ens=ens, month=month, mode=mode, limit_days=limit_days)
    train, _ = fold.step_arrays[STEP_ENS.name]
    n_oof = choose_oof_groups(train=train, mode=mode, month=month, limit_days=limit_days)
    full, full_results = fit_stage1(
        fold=fold, group=None, n_oof=n_oof, seed=seed, device=device, max_epochs=max_epochs, tag=0
    )
    results = {"all": full_results}
    networks = []
    for group in range(n_oof):
        network, group_results = fit_stage1(
            fold=fold,
            group=group,
            n_oof=n_oof,
            seed=seed,
            device=device,
            max_epochs=max_epochs,
            tag=group + 1,
        )
        networks.append(network)
        results[f"g{group}"] = group_results
    outputs = forecast_union(
        settings=settings, fold=fold, networks=networks, full=full, device=device
    )
    test = test_out = None
    if forecast_test:
        groups = ens.filter(pl.col("series_id") != NATIONAL_SERIES_ID)
        test = build_arrays(
            settings=settings,
            rows=test_rows(frame=groups, month=month),
            layout=fold.layout,
            standardiser=fold.standardiser,
            scale=fold.scale,
            table=fold.table,
            table_start=fold.table_start,
        )
        test_out = predict_raw(model=full, x=test.x, series=test.series, device=device)
    return Bundle(
        fold, full, networks, outputs, results, test, test_out, time.monotonic() - started, n_oof
    )


def reference_columns(
    *,
    bundle: Bundle,
    nat: NationalRows,
    train: Stage2Data,
    test_data: Stage2Data,
    keep: np.ndarray,
    settings: RunSettings,
) -> pl.DataFrame:
    """Return the descriptive references on the test hours: the plain sum and the ridge `H0`.

    Args:
        bundle: Stage 1.
        nat: The national rows.
        train: `H1`'s stage 2 training rows.
        test_data: The test hours' stage 2 data.
        keep: Which of the national test rows `test_data` holds.
        settings: The run settings.

    Returns:
        Columns `time`, `plain_sum_mw`, and `h0_mw`.
    """
    scale = bundle.fold.scale
    national = series_index(settings=settings)[NATIONAL_SERIES_ID]
    group_index = group_series_index(settings=settings).numpy()
    flat = test_data.group_out.reshape(-1, 9).numpy()
    q50 = quantiles_mw(out=flat, series=np.tile(group_index, len(test_data)), scale=scale)[:, 5]
    plain = q50.reshape(len(test_data), N_GROUPS).sum(axis=1)
    features = np.concatenate([moments_of(data=train)[:, :, 0], train.lag.numpy()], axis=1)
    coef, intercept = fit_ridge(features=features, target=train.z.numpy())
    test_features = np.concatenate(
        [moments_of(data=test_data)[:, :, 0], test_data.lag.numpy()], axis=1
    )
    h0 = (test_features @ coef + intercept) * scale.std_mw[national] + scale.mean_mw[national]
    times = nat.test.keys["time"].filter(pl.Series(keep))
    return pl.DataFrame({"time": times, "plain_sum_mw": plain, "h0_mw": h0})


def arm_predictions(
    *,
    net: SummationNet,
    data: Stage2Data,
    arrays: Arrays,
    keep: np.ndarray,
    kind: str,
    scale: TargetScale,
    national_index: int,
) -> pl.DataFrame:
    """Return an arm's national forecasts of a row set, in 799's predictions schema."""
    net.eval()
    with torch.no_grad():
        out = net(
            group_out=data.group_out,
            lag=data.lag,
            national=data.national if net.widths is not None else None,
        ).numpy()
    series = np.full(len(out), national_index)
    quantiles = quantiles_mw(out=out, series=series, scale=scale)
    keys = arrays.keys.filter(pl.Series(keep))
    target = arrays.z[keep] * scale.std_mw[national_index] + scale.mean_mw[national_index]
    return keys.select(
        "series_id",
        "time",
        valid_time=pl.col("time").dt.replace_time_zone("UTC"),
        local_date="local_date",
        row_kind=pl.lit(kind),
        target_mw=pl.Series(target),
    ).hstack(pl.DataFrame(quantiles, schema=list(QUANTILE_COLUMNS), orient="row"))


def group_predictions(*, bundle: Bundle) -> pl.DataFrame:
    """Return stage 1's group forecasts: the test month and the held weeks, in the schema."""
    scale = bundle.fold.scale
    pieces = []
    union = bundle.outputs.union
    held = bundle.outputs.is_held
    quantiles = quantiles_mw(
        out=bundle.outputs.held_clamped[held], series=union.series[held], scale=scale
    )
    keys = union.keys.filter(pl.Series(held))
    target = union.z[held] * scale.std_mw[union.series[held]] + scale.mean_mw[union.series[held]]
    pieces.append((keys, "val", target, quantiles))
    if bundle.test is not None and bundle.test_out is not None:
        test = bundle.test
        mw = test.z * scale.std_mw[test.series] + scale.mean_mw[test.series]
        pieces.append(
            (
                test.keys,
                "test",
                mw,
                quantiles_mw(out=bundle.test_out, series=test.series, scale=scale),
            )
        )
    frames = [
        k.select(
            "series_id",
            "time",
            valid_time=pl.col("time").dt.replace_time_zone("UTC"),
            local_date="local_date",
            row_kind=pl.lit(kind),
            target_mw=pl.Series(t),
        ).hstack(pl.DataFrame(q, schema=list(QUANTILE_COLUMNS), orient="row"))
        for k, kind, t, q in pieces
    ]
    return pl.concat(frames)


def oof_diagnostics(*, bundle: Bundle, month: str, settings: RunSettings) -> dict:
    """Return the group MAE and the spread of monthly mean errors, out of fold against test month.

    Args:
        bundle: Stage 1.
        month: The test month.
        settings: The run settings.

    Returns:
        The out-of-fold group MAE in MW by year, the monthly mean error's spread over the
        out-of-fold rows, and the same figures on the test month (None in a smoke run).
    """
    scale = bundle.fold.scale
    union = bundle.outputs.union
    q50 = quantiles_mw(out=bundle.outputs.oof, series=union.series, scale=scale)[:, 5]
    target = union.z * scale.std_mw[union.series] + scale.mean_mw[union.series]
    error = pl.DataFrame(
        {"date": union.keys["local_date"], "error": target - q50, "ae": np.abs(target - q50)}
    ).with_columns(year=pl.col("date").dt.year(), month=pl.col("date").dt.strftime("%Y-%m"))
    by_year = {
        str(row["year"]): float(row["mae"])
        for row in error.group_by("year")
        .agg(mae=pl.col("ae").mean())
        .sort("year")
        .iter_rows(named=True)
    }
    monthly = error.group_by("month").agg(mean=pl.col("error").mean())["mean"]
    out = {
        "oof_group_mae_mw": cast("float", error["ae"].mean()),
        "oof_group_mae_mw_by_year": by_year,
        "oof_monthly_mean_error_sd_mw": cast("float", monthly.std()) if monthly.len() > 1 else None,
        "test_group_mae_mw": None,
        "test_monthly_mean_error_mw": None,
    }
    if bundle.test is not None and bundle.test_out is not None:
        test = bundle.test
        median = quantiles_mw(out=bundle.test_out, series=test.series, scale=scale)[:, 5]
        actual = test.z * scale.std_mw[test.series] + scale.mean_mw[test.series]
        out["test_group_mae_mw"] = float(np.abs(actual - median).mean())
        out["test_monthly_mean_error_mw"] = float((actual - median).mean())
    del month, settings
    return out


def scramble_test_targets(*, ens: pl.DataFrame, month: str) -> pl.DataFrame:
    """Replace the test month's targets by random values, for the canary check (c) of the plan."""
    in_month = pl.col("local_date").dt.strftime("%Y-%m") == month
    noise = np.random.default_rng(12345).uniform(1_000.0, 50_000.0, size=ens.height)
    return ens.with_columns(
        target_mw=pl.when(in_month).then(pl.Series(noise)).otherwise(pl.col("target_mw"))
    )


def week_parity(*, arrays: Arrays) -> np.ndarray:
    """Return 0 or 1 for each row: the parity of its held week (held weeks alternate)."""
    held_index = arrays.keys.select(
        d=(
            (pl.col("local_date") - pl.lit(HELD_WEEK_ANCHOR)).dt.total_days()
            // 7
            // HELD_WEEK_PERIOD
        )
        % 2
    )["d"].to_numpy()
    return held_index.astype(np.int64)


def run_pair(  # noqa: PLR0912, PLR0915 - one pass over the arms, as 799's run_chain
    *,
    settings: RunSettings,
    month: str,
    seed: int,
    arm_names: list[str],
    device: str,
    destination: Path,
    smoke: bool,
    forecast_test: bool,
    max_epochs: int | None,
    limit_days: int | None,
    canary: bool = False,
) -> None:
    """Train one pair and write its folder.

    Args:
        settings: The run settings.
        month: The test month.
        seed: The seed.
        arm_names: The arms to run (`h1` is added when an `H3` arm is asked for).
        device: The torch device.
        destination: The pair's folder (written under a temporary name first).
        smoke: Whether this is a smoke run (recorded in the summary).
        forecast_test: Whether to build and forecast the test month; a smoke run leaves it off.
        max_epochs: A cap on every step's epochs, or None.
        limit_days: Keep only the newest this-many training days per step, or None.
        canary: Whether to replace the test month's targets by random values first (the plan's
            check (c): no stored test forecast may change).
    """
    started = time.monotonic()
    torch.set_num_threads(1)
    print(
        f"Pair {month} s{seed}: {torch.get_num_threads()} torch thread, "
        f"cores {sorted(os.sched_getaffinity(0))}.",
        flush=True,
    )
    arms = [ARM_BY_NAME[name] for name in arm_names]
    if any(a.joint for a in arms) and "h1" not in arm_names:
        arms.append(ARM_BY_NAME["h1"])
    arms.sort(key=lambda a: (a.joint, ARM_ORDER[a.name]))
    ens = build_frame(settings=settings, month=month, root=input_root())
    if canary:
        ens = scramble_test_targets(ens=ens, month=month)
    for stale in destination.parent.glob(f".{destination.name}.*.tmp"):
        shutil.rmtree(stale, ignore_errors=True)
    staging = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    staging.mkdir(parents=True)
    national_index = series_index(settings=settings)[NATIONAL_SERIES_ID]
    bundles: dict[str, Bundle] = {}
    for mode in sorted({a.stage1 for a in arms}):
        bundles[mode] = stage1_bundle(
            settings=settings,
            ens=ens,
            month=month,
            mode=mode,
            seed=seed,
            device=device,
            forecast_test=forecast_test,
            max_epochs=max_epochs,
            limit_days=limit_days,
        )
        print(f"Stage 1 ({mode}) done in {bundles[mode].gpu_seconds:.0f} s.", flush=True)
    groups_bundle = bundles["groups" if "groups" in bundles else next(iter(bundles))]
    fold = groups_bundle.fold
    nat = build_national(settings=settings, ens=ens, month=month, fold=fold, limit_days=limit_days)
    series = group_series_index(settings=settings).to(device)
    summaries: dict[str, dict] = {}
    losses: dict[str, list] = {
        f"stage1_{mode}_{name}": [asdict(r) for r in results]
        for mode, one in bundles.items()
        for name, results in one.results.items()
    }
    h1_state: tuple[SummationNet, dict] | None = None
    references: pl.DataFrame | None = None
    joint_seconds = 0.0
    for arm in arms:
        bundle = bundles[arm.stage1]
        out = bundle.outputs
        if arm.stage2_rows == "oof":
            raw_train, raw_held = out.oof, out.oof
        elif arm.stage2_rows == "insample":
            raw_train, raw_held = out.insample, out.held_clamped
        else:
            raw_train = raw_held = out.held_clamped
        train, _ = stage2_data(
            settings=settings,
            national=nat.train,
            widths=nat.widths,
            outputs=out,
            raw=raw_train,
            x_groups=None,
        )
        held, held_keep = stage2_data(
            settings=settings,
            national=nat.held,
            widths=nat.widths,
            outputs=out,
            raw=raw_held,
            x_groups=None,
        )
        held_arrays, held_kept = nat.held, held_keep
        if arm.stage2_rows == "held":
            parity = week_parity(arrays=nat.held)
            train, _ = stage2_data(
                settings=settings,
                national=nat.held,
                widths=nat.widths,
                outputs=out,
                raw=raw_train,
                x_groups=None,
                row_filter=parity == 0,
            )
            held, held_keep = stage2_data(
                settings=settings,
                national=nat.held,
                widths=nat.widths,
                outputs=out,
                raw=raw_held,
                x_groups=None,
                row_filter=parity == 1,
            )
            held_kept = held_keep
        if arm.joint:
            assert h1_state is not None
            net = copy.deepcopy(h1_state[0])
            stage1 = copy.deepcopy(bundle.full).to(device)
            stage1.table = torch.from_numpy(bundle.fold.table).to(device)
            stage1.pretraining = False
            stage1.use_widths(widths=bundle.fold.widths)
            joint_train, _ = stage2_data(
                settings=settings,
                national=nat.train,
                widths=nat.widths,
                outputs=out,
                raw=out.insample,
                x_groups=out.union.x,
            )
            joint_held, _ = stage2_data(
                settings=settings,
                national=nat.held,
                widths=nat.widths,
                outputs=out,
                raw=out.held_clamped,
                x_groups=out.x_clamped,
            )
            tick = time.monotonic()
            fit = train_joint(
                stage1=stage1,
                net=net.to(device),
                train=joint_train.to(device=device),
                held=joint_held.to(device=device),
                series=series,
                group_weight=arm.group_loss_weight,
                seed=seed * 10 + 7,
                max_epochs=max_epochs,
            )
            joint_seconds += time.monotonic() - tick
            held_raw = predict_raw(
                model=stage1, x=out.x_clamped, series=out.union.series, device=device
            )
            held, held_keep = stage2_data(
                settings=settings,
                national=nat.held,
                widths=nat.widths,
                outputs=out,
                raw=held_raw,
                x_groups=None,
            )
            held_kept = held_keep
            net = net.cpu()
            test_stage1 = stage1.cpu()
            test_stage1.table = torch.from_numpy(bundle.fold.table)
            fit_stage1_out = test_stage1
        else:
            net = make_net(arm=arm, train=train, widths=nat.widths)
            fit = train_stage2(
                net=net, train=train, held=held, seed=seed * 10 + 3, max_epochs=max_epochs
            )
            fit_stage1_out = None
            if arm.name == "h1":
                h1_state = (copy.deepcopy(net), {})
        frames = [
            arm_predictions(
                net=net,
                data=held,
                arrays=held_arrays,
                keep=held_kept,
                kind="val",
                scale=bundle.fold.scale,
                national_index=national_index,
            )
        ]
        if forecast_test and bundle.test is not None and bundle.test_out is not None:
            test_out = bundle.test_out
            if fit_stage1_out is not None:
                fit_stage1_out.to("cpu")
                test_out = predict_raw(
                    model=fit_stage1_out, x=bundle.test.x, series=bundle.test.series, device="cpu"
                )
            test_data, test_keep = stage2_data(
                settings=settings,
                national=nat.test,
                widths=nat.widths,
                outputs=Stage1Outputs(
                    union=bundle.test,
                    is_held=np.zeros(0, bool),
                    oof=test_out,
                    insample=test_out,
                    held_clamped=test_out,
                    x_clamped=bundle.test.x,
                ),
                raw=test_out,
                x_groups=None,
            )
            if not test_keep.all():
                msg = f"{arm.name} {month}: {int((~test_keep).sum())} test hours lack a group row"
                raise RuntimeError(msg)
            frames.append(
                arm_predictions(
                    net=net,
                    data=test_data,
                    arrays=nat.test,
                    keep=test_keep,
                    kind="test",
                    scale=bundle.fold.scale,
                    national_index=national_index,
                )
            )
            if arm.name == "h1":
                references = reference_columns(
                    bundle=bundle,
                    nat=nat,
                    train=train,
                    test_data=test_data,
                    keep=test_keep,
                    settings=settings,
                )
        folder = staging / arm.name
        folder.mkdir()
        torch.save(net.state_dict(), folder / "stage2.pt")
        if fit_stage1_out is not None:
            torch.save(fit_stage1_out.state_dict(), folder / "stage1_finetuned.pt")
        pl.concat(frames).write_parquet(folder / "predictions.parquet")
        summaries[arm.name] = {
            "stage2_widths": stage2_widths(net=net),
            "joint_kept_stage1": bool(fit.fallback) if arm.joint else None,
            "train_hours": len(train),
            "held_hours": len(held),
            **{k: v for k, v in asdict(fit).items() if k != "log"},
        }
        losses[arm.name] = fit.log
        write_atomic(path=folder / "summary.json", text=json.dumps(summaries[arm.name], indent=2))
        print(
            f"{arm.name}: {fit.epochs} epochs, best {fit.best_epoch}, "
            f"held {fit.initial_val:.4f} -> "
            f"{fit.best_val:.4f}, fallback {fit.fallback}, {len(train)} training hours.",
            flush=True,
        )
    stage1_dir = staging / "stage1"
    stage1_dir.mkdir()
    for mode, bundle in bundles.items():
        for name, model in [
            ("all", bundle.full),
            *[(f"g{i}", m) for i, m in enumerate(bundle.networks)],
        ]:
            torch.save(model.state_dict(), stage1_dir / f"model_{mode}_{name}.pt")
    group_predictions(bundle=groups_bundle).write_parquet(stage1_dir / "predictions.parquet")
    if references is not None:
        references.write_parquet(staging / "references.parquet")
    diagnostics = {
        mode: oof_diagnostics(bundle=bundle, month=month, settings=settings)
        | {
            "oof_groups": bundle.n_oof,
            "oof_train_hours": {
                f"g{g}": h
                for g, h in enumerate(
                    oof_training_hours(
                        train=bundle.fold.step_arrays[STEP_ENS.name][0],
                        mode=mode,
                        n_oof=bundle.n_oof,
                    )
                )
            },
        }
        for mode, bundle in bundles.items()
    }
    write_atomic(path=staging / "diagnostics.json", text=json.dumps(diagnostics, indent=2))
    for mode, one in diagnostics.items():
        print(
            f"Diagnostics ({mode}) {month} s{seed}: "
            f"out-of-fold MAE {one.get('oof_group_mae_mw')} MW, "
            f"test MAE {one.get('test_group_mae_mw')} MW, "
            f"monthly mean-error sd {one.get('oof_monthly_mean_error_sd_mw')} MW, "
            f"{one['oof_groups']} out-of-fold groups, smallest out-of-fold training hours "
            f"{min(cast('dict[str, float]', one['oof_train_hours']).values()):.0f}.",
            flush=True,
        )
    write_atomic(path=staging / "losses.json", text=json.dumps(losses))
    stage1_seconds = sum(b.gpu_seconds for b in bundles.values())
    gpu_seconds = stage1_seconds + joint_seconds
    summary = {
        "month": month,
        "seed": seed,
        "arms": [a.name for a in arms],
        "smoke": smoke,
        "device": device,
        "gpu_seconds": gpu_seconds,
        "stage1_gpu_seconds": stage1_seconds,
        "folds_used": {mode: b.n_oof for mode, b in bundles.items()},
        "joint_kept_stage1": {
            a: summaries[a]["joint_kept_stage1"] for a in summaries if ARM_BY_NAME[a].joint
        },
        "stage1_seconds_by_mode": {mode: b.gpu_seconds for mode, b in bundles.items()},
        "joint_gpu_seconds": joint_seconds,
        "seconds": time.monotonic() - started,
        "peak_gpu_gb": torch.cuda.max_memory_allocated() / 1e9
        if device.startswith("cuda")
        else 0.0,
        "fingerprint": code_fingerprint(),
    }
    write_atomic(path=staging / "summary.json", text=json.dumps(summary, indent=2))
    write_atomic(
        path=staging / "done.json",
        text=json.dumps({**summary, "finished": datetime.now(UTC).isoformat()}, indent=2),
    )
    if destination.exists():
        shutil.rmtree(destination)
    staging.replace(destination)
    print(f"Pair {month} s{seed} done in {summary['seconds']:.0f} s.", flush=True)


def main() -> None:
    """Run one pair from the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--month", required=True)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--arms", default=",".join(ARM_BY_NAME))
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--gpu-memory-gb", type=float, default=None)
    parser.add_argument("--max-epochs", type=int, default=None)
    parser.add_argument("--limit-days", type=int, default=None)
    parser.add_argument("--canary", action="store_true", help="scramble the test month's targets")
    parser.add_argument(
        "--forecast-test",
        action="store_true",
        help="a smoke run only: also forecast a test month before 2023-01, which 803 never scores",
    )
    add_common_arguments(parser=parser)
    args = parser.parse_args()
    check_months(
        months=[args.month], sealed=args.sealed, first_sealed=RUN.country.sealed_from_month
    )
    if args.forecast_test and not (args.smoke and args.month < FIRST_SCORED_MONTH):
        print("Refused: --forecast-test needs --smoke and a month before 2023-01.", file=sys.stderr)
        sys.exit(EXIT_GATE_CODE)
    root = gate_or_smoke(smoke=args.smoke, smoke_dir=args.smoke_dir)
    if args.gpu_memory_gb and args.device.startswith("cuda"):
        total = torch.cuda.get_device_properties(0).total_memory / 1e9
        torch.cuda.set_per_process_memory_fraction(min(1.0, args.gpu_memory_gb / total))
    destination = pair_dir(root=root, month=args.month, seed=args.seed)
    destination.parent.mkdir(parents=True, exist_ok=True)
    try:
        run_pair(
            settings=RUN,
            month=args.month,
            seed=args.seed,
            arm_names=args.arms.split(","),
            device=args.device,
            destination=destination,
            smoke=args.smoke,
            forecast_test=args.forecast_test or not args.smoke,
            max_epochs=args.max_epochs,
            limit_days=args.limit_days,
            canary=args.canary,
        )
        failure_path(root=root, month=args.month, seed=args.seed).unlink(missing_ok=True)
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code says so
        record = {
            "message": str(error),
            "type": type(error).__name__,
            "traceback": traceback.format_exc(),
        }
        write_atomic(
            path=failure_path(root=root, month=args.month, seed=args.seed),
            text=json.dumps(record, indent=2),
        )
        print(f"Pair failed: {error}", file=sys.stderr, flush=True)
        sys.exit(EXIT_SHORT_FOLD if isinstance(error, ShortFoldError) else EXIT_CHAIN_FAILED)


if __name__ == "__main__":
    main()
