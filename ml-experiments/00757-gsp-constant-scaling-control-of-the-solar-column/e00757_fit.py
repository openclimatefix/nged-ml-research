# ruff: noqa: E501
"""Experiment 757: the per-arm fit wrapper of arms K and K1 (GPU).

Run with `PYTHONPATH` holding every experiment folder (`source ml-experiments/00524*/env.sh`) and
with `E755_ROOT` set to this experiment's root and `E00740_ROOT` set to `<757 data>/<ARM>`
(`gpu.sh` does both). `e00757_common.bind_root()` runs first and refuses any other root, because
experiment 755's helpers fall back to experiment 755's own data folder if `E755_ROOT` is unset.

Arm K refits experiment 753's arm S from experiment 753's stored pre-trained states with the two
solar columns multiplied by a constant `c` on every training row and by 1 on every test row. The
constant is one number per fold, series, and training stage, read from the frozen table
`<757 root>/inputs/constants.parquet`. Arm K1 is the same code with every constant 1, the
known-answer gate. This script calls experiment 755's `install_ratio_patch` with its arm S1 (the
ratio column held at 1: experiment 753's solar patches, `CapSolarLagMdn`, and the NaN guard), then
replaces `finetune_b1_columns` by a wrapper that writes the constant into the last column. It
never calls experiment 755's `run`, `gate`, or `parse_args`, never imports experiment 755's score,
report, post hoc, or audit modules, and calls no experiment 755 function that writes under its own
data folder.

Commands:

- `prepare` (CPU): experiment 755's `prepare` (copies, with a SHA-256 check of every file,
  experiment 753's arm S inputs, 120 pre-trained states, 12 B1 scale files, and the solar grid into
  the arm's folder), then a copy of experiment 755's frozen path table, whose SHA-256 must equal
  the one in experiment 755's `paths_frozen.ok` (exit 79 otherwise).
- `c-build` (GPU, arm K): build every fold's training rows with arm SP's exact ratio, compute the
  48 constants, and write `inputs/constants.parquet` once. It never builds test rows.
- `step2`, `fit`, `assemble`, `readout`: as experiment 740's commands of the same names; `step2`
  rows get the step-2 constants and every other command's training rows the fine-tune constants.
- `k-origin-test` (GPU, arm K): experiment 740's origin test, then on every fold the rows the
  network trains on carry the frozen constant of their fold, series, and stage exactly, every test
  row's ratio is exactly 1, the constants recomputed in the process match the table to 1e-6, and the
  tensors the GPU holds are the rows the constants were computed on.
- `kg-log` (CPU): every saved network's `k_g`, from experiment 753's reader.

Usage: python e00757_fit.py COMMAND --arm {K,K1} [--months ...] [--seeds 0 1] [--smoke]
    [--rows {test|validation}] [--device cuda]
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00740_fit as f740  # ty: ignore[unresolved-import]
import e00753_columns as columns  # ty: ignore[unresolved-import]
import e00753_fit as f753  # ty: ignore[unresolved-import]
import e00755_fit as f755  # ty: ignore[unresolved-import]
import e00755_scap_common as s755  # ty: ignore[unresolved-import]
import e00757_common as mine
import numpy as np
import polars as pl

COMMANDS: Final[tuple[str, ...]] = (
    "prepare",
    "c-build",
    "step2",
    "fit",
    "assemble",
    "readout",
    "k-origin-test",
    "kg-log",
)
GPU_COMMANDS: Final[frozenset[str]] = frozenset(
    {"c-build", "step2", "fit", "readout", "k-origin-test"}
)
ARM_K_ONLY: Final[frozenset[str]] = frozenset({"c-build", "k-origin-test"})
REFUSED_COMMANDS: Final[frozenset[str]] = frozenset({"pretrain-wt", "pretrain"})
K_LOG: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]] = []
"""Every logged call of the patched `finetune_b1_columns`: the month, the stage, the rows'
primaries, their origin indices, and `r`. Only filled while `LOG_ON` holds True."""
LOG_ON: list[bool] = [False]
"""A one-element switch (a list, so the patch reads its current value): the origin test turns it on."""
SW_COLUMN_SPAN: Final[int] = 3
"""The last three columns of a row are `GHI_cs`, `g_cs`, and `r`."""


def parse_args() -> argparse.Namespace:
    """Parse the command line (this experiment's own: experiment 755's choices exclude arms K and K1)."""
    if len(sys.argv) > 1 and sys.argv[1] in REFUSED_COMMANDS:
        msg = "experiment 757 reuses experiment 753's pre-trained states and never pre-trains"
        raise SystemExit(msg)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--arm", choices=mine.ARMS, required=True)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(mine.SEEDS))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.command in ARM_K_ONLY and args.arm != "K":
        parser.error(f"{args.command} runs on arm K only")
    if args.months is None:
        args.months = [mine.SMOKE_MONTH] if args.smoke else list(mine.MONTHS)
    if not set(args.months) <= set(mine.MONTHS):
        parser.error(f"unknown months {args.months}")
    args.hidden, args.variants = False, ["base"]
    return args


# --- review gates --------------------------------------------------------------------------------


def required_markers(*, args: argparse.Namespace) -> tuple[mine.MarkerType, ...]:
    """Return the review markers a command needs.

    A smoke run and `prepare` need the code review. `c-build` and every phase of arm K1 need the
    smoke review and the second review. Every phase of arm K also needs the frozen constants.
    """
    if args.smoke or args.command == "prepare":
        return ("code_review",)
    if args.command == "c-build" or args.arm == "K1":
        return ("smoke_review", "second_review")
    return ("smoke_review", "second_review", "constants_frozen")


def gate(*, args: argparse.Namespace) -> None:
    """Apply the review gate of the command with this experiment's markers.

    Args:
        args: The parsed command line; `smoke` selects a smoke run.

    Raises:
        IsolationError: If a smoke run would write outside the repository's scratch folder.
        GateError: If a required marker is missing or stale.
    """
    root = s755.top_root()
    if args.smoke and (not mine.is_smoke() or not root.is_relative_to(mine.SMOKE_SCRATCH.parent)):
        msg = "a smoke run writes under the repository's .claude/scratch with E757_SMOKE=1"
        raise k740.IsolationError(msg)
    if mine.is_smoke() and not args.smoke:
        msg = "E757_SMOKE=1 is set without --smoke"
        raise k740.IsolationError(msg)
    for marker in required_markers(args=args):
        mine.require_marker(marker=marker, script=Path(sys.argv[0]).name)
        print(f"review marker {marker} found", flush=True)


# --- the prepared arm ----------------------------------------------------------------------------


def prepare(*, args: argparse.Namespace) -> None:
    """Copy experiment 753's inputs and states, then experiment 755's frozen path table, into this root.

    Args:
        args: The parsed command line; `arm` names the arm whose folder is filled.

    Raises:
        ConstantsError: If the copied path table's SHA-256 differs from the one in experiment
            755's `paths_frozen.ok`.
    """
    f755.prepare(args=args)
    manifest: dict[str, str] = {}
    target = s755.paths_file()
    f755.copy_verified(
        source=mine.E755_PATHS, target=target, manifest=manifest, key="paths.parquet"
    )
    expected = mine.frozen_paths_body()["paths_sha256"]
    actual = s755.sha256_of(path=target)
    if actual != expected:
        msg = f"the copied path table's SHA-256 {actual} differs from experiment 755's frozen {expected}"
        raise mine.ConstantsError(msg)
    mine.write_text_atomic(
        target=target.with_name("paths_copy.json"),
        text=json.dumps({"source": str(mine.E755_PATHS), "sha256": actual}, indent=1),
    )
    print(f"path table copied; SHA-256 {actual} equals experiment 755's frozen hash", flush=True)


# --- the constant patch --------------------------------------------------------------------------


def install_constant_patch(*, e: ModuleType, args: argparse.Namespace) -> None:
    """Install experiment 755's arm S1 patch, then write the constant into the last B1 column.

    On a row whose origin is before the fold's refit (a training row), the last column becomes the
    constant of the fold, the series (through the row's primary), and the stage that
    `f740.STATE["stage"]` names now; on a row whose origin is in the refit month or later (a test
    row), it stays exactly 1. Arm K1 reads no table and writes 1 everywhere.

    Args:
        e: Experiment 574's fit module, imported through experiment 669's closure.
        args: The parsed command line; `arm` is `K` or `K1`.

    Raises:
        IsolationError: If experiment 755's patch does not leave 1 in the last column.
    """
    s1_args = argparse.Namespace(**{**vars(args), "arm": "S1"})
    f755.install_ratio_patch(e=e, args=s1_args)
    table = mine.load_constants(verify=not args.smoke) if args.arm == "K" else None
    inner = e.finetune_b1_columns

    def finetune_b1_columns(
        *, month: str, primary: np.ndarray, origin_idx: np.ndarray, target_idx: np.ndarray
    ) -> np.ndarray:
        """Return arm S's B1 columns with the constant (training rows) or 1 (test rows) as the last one."""
        cols = inner(month=month, primary=primary, origin_idx=origin_idx, target_idx=target_idx)
        if not (cols[:, -1] == 1.0).all():
            msg = "experiment 755's arm S1 patch left a ratio other than 1"
            raise k740.IsolationError(msg)
        refit_us = int(e.c.us(t=e.c.month_start(month=month)))
        training = s755.origin_us_of(origin_idx=origin_idx) < refit_us
        stage = mine.stage_of(state_stage=f740.STATE["stage"])
        per_primary = table[(month, stage)] if table is not None else np.ones(2)
        r = np.where(training, per_primary[np.asarray(primary)], 1.0).astype(np.float32)
        if LOG_ON[0]:
            K_LOG.append(
                (
                    month,
                    stage,
                    np.array(primary, copy=True),
                    np.array(origin_idx, copy=True),
                    r.copy(),
                )
            )
        out = cols.copy()
        out[:, -1] = r
        return out

    e.finetune_b1_columns = finetune_b1_columns  # ty: ignore[unresolved-attribute]


# --- the constants -------------------------------------------------------------------------------


def u_of_rows(*, x: np.ndarray) -> np.ndarray:
    """Return the network's solar load factor `u`.

    The rows' last three columns are `GHI_cs`, `g_cs`, and `r`.

    Uses experiment 753's `load_factor_u` with the fold's short-wave standardiser, in float64, as
    experiment 753's `u_origin_test` does. Call it only after the fold's `build_month`, which sets
    the standardiser's scale.

    Args:
        x: The rows' input matrix.

    Returns:
        `u` per row.
    """
    import e00753_model as m753  # ty: ignore[unresolved-import]
    import torch  # ty: ignore[unresolved-import]

    sw_mean, sw_std = f753.CTX753["sw_scale"]
    u = m753.load_factor_u(
        sw_standardised=torch.from_numpy(x[:, f753.BASE["sw_col"]]),
        ghi=torch.from_numpy(x[:, -SW_COLUMN_SPAN]),
        gain=torch.from_numpy(x[:, -SW_COLUMN_SPAN + 1]),
        sw_mean=sw_mean,
        sw_std=sw_std,
    )
    return u.numpy().astype(np.float64)


def refit_rows(*, e: ModuleType, mr: Any, month: str, stage: str) -> Any:
    """Return the stage's selected rows of a fold, exactly as the fit selects them.

    Args:
        e: Experiment 574's fit module.
        mr: The fold's rows.
        month: The fold.
        stage: `step2` (every weight 1) or `finetune` (half-life of the fine-tune's spec).

    Returns:
        The refit's rows, targets, weights, and early-stopping flags, with the newest 3 days of
        targets embargoed.

    Raises:
        IsolationError: If a selected row's valid time or origin is past the refit's cut, the
            schedule is not `3sE`, or a step-2 weight is not 1.
    """
    cut = e.c.month_start(month=month)
    half_life = e.UNIFORM_HALF_LIFE if stage == "step2" else e.SPEC.half_life
    refit = e.c.select_rows(rows=mr, cutoff=cut, half_life_days=half_life)
    if refit.report["rows_past_valid_cut"] or refit.report["rows_past_origin_cut"]:
        msg = f"{month} {stage}: rows past the cut {refit.report}"
        raise k740.IsolationError(msg)
    if e.SPEC.sched != "3sE":
        msg = f"the schedule is {e.SPEC.sched}, not 3sE"
        raise k740.IsolationError(msg)
    refit = e.embargoed(mr=mr, refit=refit, cut=cut)
    if stage == "step2" and not refit.weight.min() > 0.999:
        msg = f"{month}: step 2 has a recency weight below 0.999"
        raise k740.IsolationError(msg)
    return refit


def constant_rows_of(
    *, e: ModuleType, mr: Any, month: str, r: np.ndarray, u: np.ndarray, paths_sha256: str
) -> list[dict[str, Any]]:
    """Return the fold's 4 rows of the constant table (2 stages, 2 series) from its training rows.

    The sums run over the rows whose loss trains the network (the early-stopping rows are left
    out), with the stage's loss weight. No row after the refit's cut enters.

    Args:
        e: Experiment 574's fit module.
        mr: The fold's rows.
        month: The fold.
        r: Arm SP's ratio on every row of `mr`, in float64.
        u: The solar load factor on every row of `mr`, in float64.
        paths_sha256: The SHA-256 of the path table that `r` came from.

    Returns:
        One row per stage and series, with the columns of `CONSTANT_SCHEMA`.

    Raises:
        IsolationError: If a used row's valid time is later than the cut minus 3.5 hours, or its
            origin is later than the cut.
    """
    cut_us = int(e.c.us(t=e.c.month_start(month=month)))
    rows: list[dict[str, Any]] = []
    for stage in mine.STAGES:
        refit = refit_rows(e=e, mr=mr, month=month, stage=stage)
        keep = ~refit.is_val
        index = refit.index[keep]
        weight = refit.weight[keep].astype(np.float64)
        if (
            mr.valid_us[index].max() > cut_us - e.c.CUTOFF_AGE_US
            or mr.origin_us[index].max() > cut_us
        ):
            msg = f"{month} {stage}: a used row lies after the refit's cut"
            raise k740.IsolationError(msg)
        for primary, series in enumerate(s755.SERIES_OF_PRIMARY):
            sel = mr.primary[index] == primary
            rows.append(
                mine.constant_row(
                    month=month,
                    stage=stage,
                    series=series,
                    primary=primary,
                    r=r[index][sel],
                    u=u[index][sel],
                    w=weight[sel],
                    val_rows_excluded=int(refit.is_val.sum()),
                    latest_valid_us=int(mr.valid_us[index][sel].max()),
                    latest_origin_us=int(mr.origin_us[index][sel].max()),
                    cut_us=cut_us,
                    paths_sha256=paths_sha256,
                )
            )
    return rows


def month_constants(
    *, e: ModuleType, month: str, clean: np.ndarray, paths_sha256: str
) -> list[dict[str, Any]]:
    """Return one fold's rows of the constant table; this function never builds test rows.

    The fold's rows carry arm SP's exact ratio in their last column, because experiment 755's patch
    is installed on `e`.

    Args:
        e: Experiment 574's fit module.
        month: The fold.
        clean: The cleaned readings.
        paths_sha256: The SHA-256 of the path table the ratio reads.

    Returns:
        The fold's 4 rows.

    Raises:
        ConstantsError: If the patch logged no ratio, the last column of the rows differs from the
            last logged ratio, or the two columns before it differ from the solar grid's.
    """
    f755.R_LOG.clear()
    mr = e.k.build_month(month=month, clean=clean)
    if not f755.R_LOG:
        msg = f"{month}: experiment 755's patch logged no ratio while building the fold's rows"
        raise mine.ConstantsError(msg)
    if not np.array_equal(mr.x[:, -1], f755.R_LOG[-1][3]):
        msg = f"{month}: the last column of the fold's rows is not arm SP's ratio"
        raise mine.ConstantsError(msg)
    expected = columns.solar_columns(primary=mr.primary, target_idx=mr.target_idx)
    if not np.array_equal(mr.x[:, -SW_COLUMN_SPAN:-1], expected):
        msg = f"{month}: the two columns before the ratio are not the solar grid's GHI_cs and g_cs"
        raise mine.ConstantsError(msg)
    u = u_of_rows(x=mr.x)
    r = mr.x[:, -1].astype(np.float64)
    return constant_rows_of(e=e, mr=mr, month=month, r=r, u=u, paths_sha256=paths_sha256)


def install_no_test_rows(*, e: ModuleType) -> None:
    """Make `e.data.build_test` and `e.build_test` raise, so `c-build` cannot read any test row."""

    def refuse(*_args: object, **_kwargs: object) -> None:
        msg = "c-build must not build test rows"
        raise k740.IsolationError(msg)

    e.data.build_test = refuse  # ty: ignore[unresolved-attribute]
    e.build_test = refuse  # ty: ignore[unresolved-attribute]  # 669's fold module rebinds it


def build_constants(*, e: ModuleType, args: argparse.Namespace, clean: np.ndarray) -> None:
    """Compute the constants of every fold and write the table once.

    Args:
        e: Experiment 574's fit module, with experiment 755's arm SP patch installed.
        args: The parsed command line.
        clean: The cleaned readings.

    Raises:
        ConstantsError: If the table or the frozen marker already exists, the months are not
            the full set (or the smoke fold), or a constant is not finite or outside 0.4 to 1.3.
            An out-of-range table is saved as `constants_rejected.parquet` for inspection.
    """
    import torch  # ty: ignore[unresolved-import]

    months = (mine.SMOKE_MONTH,) if args.smoke else mine.MONTHS
    if tuple(args.months) != months:
        msg = f"c-build must run on the months {months}, not {args.months}"
        raise mine.ConstantsError(msg)
    mine.assert_constants_writable()
    paths_sha256 = s755.sha256_of(path=s755.paths_file())
    rows: list[dict[str, Any]] = []
    for month in months:
        rows.extend(month_constants(e=e, month=month, clean=clean, paths_sha256=paths_sha256))
        print(f"c-build {month}: {len(rows)} constants so far", flush=True)
        torch.cuda.empty_cache()
    frame = mine.constants_frame(rows=rows)
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=250):
        print(
            frame.select(
                "month",
                "stage",
                "series",
                "c",
                "c_u2",
                "c_mean_r",
                "soft_mismatch",
                "train_rows",
                "daylight_rows",
            )
        )
    try:
        mine.check_constants(frame=frame, months=months)
    except mine.ConstantsError:
        mine.write_parquet_atomic(
            frame=frame, target=mine.constants_file().with_name("constants_rejected.parquet")
        )
        raise
    path = mine.write_constants(frame=frame)
    f740.CHECKS["constants"] = {
        "path": str(path),
        "sha256": s755.sha256_of(path=path),
        "rows": frame.height,
    }
    print(f"wrote {path}; the session writes constants_frozen.ok with its SHA-256", flush=True)


# --- the origin test -----------------------------------------------------------------------------


def check_logged_rows(
    *,
    calls: list[tuple[str, str, np.ndarray, np.ndarray, np.ndarray]],
    table: dict[tuple[str, str], np.ndarray],
    month: str,
    stage: str,
    refit_us: int,
) -> dict[str, int]:
    """Check logged calls of the patch: training rows carry the frozen constant, every other row is 1.

    Args:
        calls: The logged calls (month, stage, primary, origin index, ratio).
        table: The frozen constants, from `load_constants`.
        month: The fold.
        stage: The stage whose constants the calls must carry.
        refit_us: The fold's refit time in microseconds.

    Returns:
        The number of training rows (origin before the refit) and other rows checked.

    Raises:
        IsolationError: If a call has the wrong month or stage, a training row's ratio differs
            from the float32 constant of its fold, primary, and stage, or any other row's ratio is
            not exactly 1.
    """
    constants = table[(month, stage)].astype(np.float32)
    rows = {"training": 0, "other": 0}
    for call_month, call_stage, primary, origin_idx, ratio in calls:
        if call_month != month or call_stage != stage:
            msg = f"{month} {stage}: a call was logged for {call_month} {call_stage}"
            raise k740.IsolationError(msg)
        training = s755.origin_us_of(origin_idx=origin_idx) < refit_us
        expected = np.where(training, constants[np.asarray(primary)], np.float32(1.0))
        if not np.array_equal(ratio, expected.astype(np.float32)):
            msg = f"{month} {stage}: a row's ratio differs from the frozen constant"
            raise k740.IsolationError(msg)
        rows["training"] += int(training.sum())
        rows["other"] += int((~training).sum())
    return rows


def k_origin_test(*, f669: ModuleType, args: argparse.Namespace) -> None:  # noqa: PLR0915 - one check per rule
    """Run experiment 740's origin test, then assert the constant rules on every fold's real rows.

    Args:
        f669: Experiment 669's fold module, installed for the arm.
        args: The parsed command line.

    Raises:
        IsolationError: If a training row's ratio is not its frozen constant, a test row's ratio is
            not exactly 1, the trailing test columns differ from the solar grid, or the tensors
            the GPU holds differ from the rows the constants were computed on.
        ConstantsError: If a constant recomputed in this process differs from the table by more
            than 1e-6.
    """
    import torch  # ty: ignore[unresolved-import]

    f740.origin_test(f669=f669)
    e = f669.e
    clean = e.c.clean_stack()
    table = mine.load_constants(verify=not args.smoke)
    frame = pl.read_parquet(mine.constants_file())
    paths = s755.load_paths_by_primary(name="probe")
    paths_sha256 = s755.sha256_of(path=s755.paths_file())
    report: dict[str, Any] = {}
    LOG_ON[0] = True
    for month in args.months:
        refit_us = int(e.c.us(t=e.c.month_start(month=month)))
        K_LOG.clear()
        f740.STATE["stage"] = "step2"
        mr = e.k.build_month(month=month, clean=clean)
        step2_rows = check_logged_rows(
            calls=list(K_LOG), table=table, month=month, stage="step2", refit_us=refit_us
        )
        if not np.array_equal(mr.x[:, -1], K_LOG[-1][4]):
            msg = f"{month}: the built rows' last column differs from the logged ratio"
            raise k740.IsolationError(msg)
        origin_idx = (mr.origin_us - s755.GRID_START_US) // s755.STEP_US
        K_LOG.clear()
        f740.STATE["stage"] = "finetune"
        again = e.finetune_b1_columns(
            month=month, primary=mr.primary, origin_idx=origin_idx, target_idx=mr.target_idx
        )
        finetune_rows = check_logged_rows(
            calls=list(K_LOG), table=table, month=month, stage="finetune", refit_us=refit_us
        )
        if not np.array_equal(again[:, :-1], mr.x[:, -again.shape[1] : -1]):
            msg = f"{month}: the patch changed a B1 column other than the last"
            raise k740.IsolationError(msg)
        K_LOG.clear()
        test = e.data.build_test(month=month, standardiser=mr.base.standardiser)
        test_calls = list(K_LOG)
        if not test_calls or not all((call[4] == 1.0).all() for call in test_calls):
            msg = f"{month}: a test row's ratio is not exactly 1, or the patch did not see the test rows"
            raise k740.IsolationError(msg)
        width = test.x.shape[1]
        if not (test.x[:, width - 1] == 1.0).all():
            msg = f"{month}: the last test column is not r == 1"
            raise k740.IsolationError(msg)
        grid_columns = columns.solar_columns(primary=test.primary, target_idx=test.target_idx)
        if not np.array_equal(test.x[:, width - 3 : width - 1], grid_columns):
            msg = f"{month}: columns -3 and -2 of the test rows differ from the solar grid"
            raise k740.IsolationError(msg)
        # Recompute every constant in this process from arm SP's own ratio and the rows' load factor.
        r_sp = s755.ratio_column(
            paths=paths, primary=mr.primary, origin_idx=origin_idx, refit_us=refit_us
        ).astype(np.float64)
        u_all = u_of_rows(x=mr.x)
        recomputed = constant_rows_of(
            e=e, mr=mr, month=month, r=r_sp, u=u_all, paths_sha256=paths_sha256
        )
        gap = 0.0
        for row in recomputed:
            stored = frame.filter(
                (pl.col("month") == month)
                & (pl.col("stage") == row["stage"])
                & (pl.col("series") == row["series"])
            )["c"].item()
            gap = max(gap, abs(row["c"] - stored))
        if gap > mine.RECOMPUTE_TOLERANCE:
            msg = f"{month}: a recomputed constant differs from the frozen table by {gap:.2e}"
            raise mine.ConstantsError(msg)
        # The network sees the rows the constants were computed on, in the same order.
        e.CTX.update(
            on=False, shift=None, sign=0, block=None, seed=0, cut=e.c.month_start(month=month)
        )
        gpu_month = e.k.GpuMonth(mr=mr, device=args.device)
        refit = refit_rows(e=e, mr=mr, month=month, stage="step2")
        tensors = gpu_month.refit_tensors(refit=refit)
        x_gpu = tensors["x"].detach().cpu().numpy()
        u_gpu = u_of_rows(x=x_gpu)
        if not np.allclose(u_gpu, u_all[refit.index], atol=1e-6, rtol=0.0) or not np.array_equal(
            x_gpu[:, -1], mr.x[refit.index, -1]
        ):
            msg = f"{month}: the GPU tensors differ from the rows the constants were computed on"
            raise k740.IsolationError(msg)
        report[month] = {
            "step2_rows": step2_rows,
            "finetune_rows": finetune_rows,
            "test_rows": len(test.x),
            "largest_recompute_gap": gap,
            "gpu_rows_checked": len(refit.index),
            "constants": {f"{stage}": table[(month, stage)].tolist() for stage in mine.STAGES},
        }
        print(f"k origin test {month}: {report[month]}", flush=True)
        del mr, test, gpu_month, tensors
        torch.cuda.empty_cache()
    LOG_ON[0] = False
    f740.CHECKS["k_origin_test"] = report


# --- the command ---------------------------------------------------------------------------------


def run(*, args: argparse.Namespace) -> None:
    """Bind the root, gate the command, install the arm, patch experiment 574, and run the command.

    Args:
        args: The parsed command line.

    Raises:
        IsolationError: If the command is refused, or any isolation rule breaks.
    """
    if args.command in REFUSED_COMMANDS:
        msg = "experiment 757 never pre-trains"
        raise k740.IsolationError(msg)
    mine.bind_root(arm=args.arm)
    gate(args=args)
    with mine.listing_guard():
        execute(args=args)


def execute(*, args: argparse.Namespace) -> None:  # noqa: PLR0912, PLR0915 - one branch per command
    """Run one command inside the listing guard."""
    f740.STATE["smoke"] = args.smoke
    if args.command == "prepare":
        prepare(args=args)
        return
    if os.environ.get("E00669_HIDE", "0") == "1":
        msg = "E00669_HIDE=1 is set outside experiment 740's hidden run"
        raise k740.IsolationError(msg)
    os.environ["E00669_HIDE"] = "0"
    verified = f755.verify_prepared(args=args)
    if args.command == "kg-log":
        f753.kg_log(args=args)
        return
    gpu = args.command in GPU_COMMANDS and str(args.device).startswith("cuda")
    if gpu:
        mine.cap_gpu_memory()
    k740.install_arm(arm="R")
    before = k740.shared_listing()
    started = time.monotonic()
    f669 = f740.load_closure(args=args)
    e = f669.e
    e.W560 = k740.arm_root(arm="R") / "inputs" / "w560"
    f740.STATE["history"] = Path(f669.W) / "loss_history"
    f740.STATE["stage"] = f740.STAGE_OF.get(args.command, args.command)
    f740.install_build_month_recorder(e=e, arm="R")
    if args.command == "c-build":
        sp_args = argparse.Namespace(**{**vars(args), "arm": "SP"})
        f755.install_ratio_patch(e=e, args=sp_args)
        install_no_test_rows(e=e)
    else:
        install_constant_patch(e=e, args=args)
    f740.check_isolation(f669=f669, arm="R", hidden=False)
    clean = e.c.clean_stack()
    k740.assert_d1_sign(arm="R", d1_mean=float(np.nanmean(clean[0])), what="clean_stack() row")
    command = args.command
    if command == "c-build":
        build_constants(e=e, args=args, clean=clean)
    elif command == "step2":
        del clean
        e.step2(months=args.months, seeds=args.seeds, device=args.device)
    elif command == "fit":
        del clean
        e.fit_arm(
            months=args.months, seeds=args.seeds, stress=False, limit=None, device=args.device
        )
    elif command == "assemble":
        f669.assemble()
    elif command == "readout":
        differences = f740.readout(
            f669=f669, args=args, model_dir=Path(f669.W) / "models" / mine.TAG, out_suffix=""
        )
        f740.CHECKS["readout_largest_difference_from_stored_11_levels"] = differences
        if differences and max(differences.values()) > f740.READOUT_MATCH:
            msg = f"the 11-level readout differs from its own stored forecasts: {differences}"
            raise k740.IsolationError(msg)
    elif command == "k-origin-test":
        k_origin_test(f669=f669, args=args)
    if gpu:
        peak = mine.assert_gpu_peak(peak_bytes=mine.gpu_peak_bytes(), phase=command)
        f740.CHECKS["gpu_peak_reserved_gib"] = peak
        print(f"GPU peak reserved memory {peak:.2f} GiB (cap 12 GiB)", flush=True)
    f740.record_b1_scales(e=e, months=args.months)
    f740.CHECKS["fit_checks_of_e00574"] = {a: v for a, v in e.CHECK.items() if a != "months"}
    f740.CHECKS["prepared_files_checked"] = verified
    f740.CHECKS["seconds"] = round(time.monotonic() - started, 1)
    f740.write_checks(args=args)
    k740.assert_shared_unchanged(before=before)


def main() -> None:
    """Parse the arguments and run the command under experiment 740's failure guard.

    A non-finite loss exits with `NAN_LOSS_EXIT`; a constant out of range, a recomputation that
    differs, or a path copy with the wrong hash exits with `CONSTANTS_EXIT`. Both write a failure
    record first. A GPU peak over the cap exits with `GPU_MEMORY_EXIT`, also after a failure
    record.
    """
    args = parse_args()
    phase = f"fit {args.command} {args.arm} {' '.join(args.months)}"

    def work() -> None:
        try:
            run(args=args)
        except s755.NanLossError as error:
            record = k740.write_failure_record(
                folder=k740.experiment_root() / "logs", phase=phase, arm=args.arm, error=error
            )
            print(f"NAN LOSS: {phase}; record {record}", file=sys.stderr, flush=True)
            raise SystemExit(mine.NAN_LOSS_EXIT) from error
        except mine.ConstantsError as error:
            record = k740.write_failure_record(
                folder=k740.experiment_root() / "logs", phase=phase, arm=args.arm, error=error
            )
            print(f"CONSTANTS: {phase}: {error}; record {record}", file=sys.stderr, flush=True)
            raise SystemExit(mine.CONSTANTS_EXIT) from error
        except mine.GpuMemoryError as error:
            record = k740.write_failure_record(
                folder=k740.experiment_root() / "logs", phase=phase, arm=args.arm, error=error
            )
            print(f"GPU MEMORY: {phase}: {error}; record {record}", file=sys.stderr, flush=True)
            raise SystemExit(mine.GPU_MEMORY_EXIT) from error

    raise SystemExit(k740.run_guarded(phase=phase, arm=args.arm, main=work))


if __name__ == "__main__":
    main()
