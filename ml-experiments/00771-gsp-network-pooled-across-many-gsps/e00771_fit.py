"""Experiment 771: fits and readouts of the arms O2, PN, and PA (GPU).

The process runs experiment 740's reviewed code (`e00740_common`, `e00740_fit`) over experiment
669's import closure, as experiment 760's fit script does, with these changes:

- the group of series is the arm's: series 28 (`D1`) and series 27 (`D6`), plus none (O2), the 10
  nearest admitted public GSPs (PN), or all 50 admitted public GSPs (PA);
- `e00611_pool.group_table` and `e00611_pool.install` serve that group, and experiment 669's fit
  script is run from an edited copy of its source (`load_pooled_closure`);
- there is no stage 1. `step2` trains the network from random weights on the 730 days before the
  cut-off (experiment 751's arm O "stage A" with every part trainable) and stores it where
  `fit_arm` reads step 2; `fit` is the 90-day-half-life fine-tune of experiment 740;
- the two previous-day CAMS columns hold the standardised value of zero in every stage;
- the fold's B1 scale is fitted on the training rows of the first `build_month` call, because no
  pre-training rows exist;
- early stopping of arm PA reads the validation rows of series 27 and 28 only, while the
  held-out weeks stay held out for every series.

Commands: `import-check` (CPU), `testrows-link` (CPU), `step2`, `fit`, `assemble`, `readout`,
`origin-test`, `hidden-compare`.

Usage: python e00771_fit.py COMMAND --arm {O2|PN|PA} [--months ...] [--seeds ...] [--smoke]
    [--hidden] [--rows {test|validation}]
"""

import argparse
import contextlib
import os
import sys
import time
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00740_fit as f740  # ty: ignore[unresolved-import]
import e00751_common as k751  # ty: ignore[unresolved-import]
import e00771_common as k
import e00771_control as mine
import numpy as np

COMMANDS: Final[tuple[str, ...]] = (
    "import-check", "testrows-link", "step2", "fit", "chain", "assemble", "readout",
    "origin-test", "hidden-compare",
)  # fmt: skip
TRAIN_COMMANDS: Final[frozenset[str]] = frozenset({"step2", "fit", "chain"})
STAGE_OF: Final[dict[str, str]] = {"step2": "stageA", "fit": "finetune", "chain": "stageA"}
RAW_STAGE_A: Final[str] = "stageA"
STAGE_A_ATTRIBUTES: Final[dict[str, tuple[str, ...]]] = {
    "e00511_common": ("build_month", "GpuMonth", "window_of"),
    "e00574_fit": (
        "UNIFORM_HALF_LIFE",
        "embargoed",
        "step2_file",
        "fit_arm",
        "new_model",
        "CTX",
        "EX",
        "finetune_b1_columns",
        "FOLDS",
        "c562",
        "stats_file",
        "row_nll",
    ),
}
CAMS_CALLS: dict[str, int] = {}
"""The number of times the CAMS zeroing wrapper ran, by stage."""
B1_FITTED: dict[str, str] = {}
"""Per fold, the stage whose rows fitted the fold's B1 scale."""
POOLED_SOURCE_EDITS: Final[tuple[tuple[str, str], ...]] = (
    ('choices=("bsp", "gsp")', 'choices=("bsp", "gsp", "o2", "pn", "pa", "paf")'),
    (
        "assert e.EX is not None and set(e.EX.rows) == {0, 1}",
        "assert e.EX is not None and set(e.EX.rows) == set(range(len(pool.GROUPS[MINE.group])))",
    ),
)
"""Edits to experiment 669's fit script for a pooled group, each of which must apply once."""


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line and apply the fold rules of the experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--arm", choices=tuple(mine.ARM_SITES), required=True)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--hidden", action="store_true")
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.variants = ["base"]
    if args.months is None:
        if args.smoke:
            args.months = [mine.SMOKE_MONTH]
        elif args.hidden:
            args.months = [mine.HIDDEN_FOLD]
        else:
            args.months = list(mine.FOLDS)
    if args.seeds is None:
        if args.smoke:
            args.seeds = list(mine.SMOKE_SEEDS)
        elif args.hidden:
            args.seeds = [mine.HIDDEN_SEED]
        else:
            args.seeds = list(mine.SEEDS)
    if not set(args.months) <= set(mine.FOLDS):
        parser.error(f"unknown months {args.months}")
    if args.arm == "PAF":
        parser.error("arm PAF is not implemented in this script yet")
    if args.hidden and args.command not in TRAIN_COMMANDS | {"readout"}:
        parser.error("--hidden runs step2, fit, or readout")
    if args.hidden and not args.smoke and (len(args.months) != 1 or args.seeds != [0]):
        parser.error("--hidden runs one fold with seed 0")
    return args


def run_root(*, args: argparse.Namespace) -> Path:
    """Return the root a process runs under: the arm's, or its `hidden_gate/`."""
    base = mine.arm_root(arm=args.arm)
    return base / "hidden_gate" if args.hidden else base


def work_dir(*, root: Path, arm: str) -> Path:
    """Return a root's work folder as experiment 669's fit script lays it out."""
    return root / "work" / mine.group_name(arm=arm)


def gate(*, args: argparse.Namespace) -> None:
    """Apply the root rules and the review gate of the command."""
    root = mine.experiment_root()
    if k740.experiment_root() != root:
        msg = f"E00740_ROOT ({k740.experiment_root()}) must equal E771_ROOT ({root})"
        raise k740.IsolationError(msg)
    if args.smoke:
        if mine.under_data_dir(path=root) or not root.is_relative_to(mine.REPO_DIR):
            msg = "a smoke run writes under the repository's .claude/scratch; set E771_ROOT there"
            raise k740.IsolationError(msg)
    elif root.resolve() != k.ROOT.resolve() and args.command != "import-check":
        msg = f"a real run writes into {k.ROOT}, not {root}"
        raise k740.IsolationError(msg)
    if args.command == "import-check":
        if mine.under_data_dir(path=root):
            msg = "import-check makes links under the arm's root; set E771_ROOT to a scratch path"
            raise k740.GateError(msg)
        print("import-check writes only links under the scratch root: no review gate", flush=True)
    else:
        markers = ("code_review",) if args.smoke else ("smoke_review", "fixed_code_review")
        for marker in markers:
            mine.require_marker(marker=marker, script="e771/e00771_fit.py")


# --- inputs and links ---------------------------------------------------------------------------


def sites_of(*, arm: str) -> tuple[str, ...]:
    """Return the arm's site labels in series-index order (D1, D6, then the public GSPs)."""
    import e00771_sites as sites

    table = sites.extended_series_table(original=_original_table(), subset=mine.ARM_SITES[arm])
    gsps = [s for s in table["site"].to_list() if s not in mine.SITES_NGED]
    return (*mine.SITES_NGED, *gsps)


def _original_table() -> Any:
    """Return experiment 87's own 20-series table with series 28's and 27's rows."""
    import e00087_common as common  # ty: ignore[unresolved-import]
    import e00771_sites as sites

    common.OBSERVED_PATH = sites.E760_OBSERVED
    return common.series_table()


def input_files(*, sites: tuple[str, ...]) -> list[Path]:
    """Return the files every fit of the arm reads."""
    return [
        k.FLAGGED_KEYS,
        *[k.INPUTS / "raw" / "summary" / f"{s}.npz" for s in sites],
        *[k.INPUTS / "raw_test" / "summary" / f"{s}.npz" for s in sites],
        *[k.INPUTS / "trailing437_nodes" / f"{s}.parquet" for s in sites],
    ]


def require_inputs(*, sites: tuple[str, ...]) -> None:
    """Raise `ControlMissingError` unless the arm's input files exist."""
    wanted = input_files(sites=sites)
    wanted += [k.ADMISSION_TABLE, k.SUMMARIES / "init=2020-10-15.parquet"]
    missing = [str(p) for p in wanted if not (p.exists() or p.is_symlink())]
    if missing:
        msg = f"{len(missing)} inputs missing, first {missing[:3]}"
        raise mine.ControlMissingError(msg)
    built = [p for p in wanted if p.parent.name in {"summary", "trailing437_nodes"}]
    stale = [str(p) for p in built if not k.stamp_matches(path=p, group="inputs")]
    if stale or mine.upstream_problems():
        msg = f"inputs written under other code: {stale[:3]} {mine.upstream_problems()}"
        raise mine.GateFailedError(msg)


def link_test_rows(*, root: Path) -> None:
    """Link `root/inputs/raw_test` to this experiment's test matrices."""
    target = root / "inputs" / "raw_test"
    target.parent.mkdir(parents=True, exist_ok=True)
    wanted = k.INPUTS / "raw_test"
    if target.is_symlink() or target.exists():
        if target.resolve() != wanted.resolve():
            msg = f"{target} exists and is not a link to {wanted}"
            raise k740.IsolationError(msg)
        return
    target.symlink_to(wanted)


# --- the closure --------------------------------------------------------------------------------


def patch_e669_common(*, args: argparse.Namespace, sites: tuple[str, ...]) -> None:
    """Replace experiment 669's folds, origin count, and group tables for the arm's group."""
    import e00669_common as c669  # ty: ignore[unresolved-import]

    group = mine.group_name(arm=args.arm)
    c669.MONTHS = mine.FOLDS  # ty: ignore[invalid-assignment]
    c669.FIRST_ORIGIN_DAY = mine.FIRST_ORIGIN_DAY  # ty: ignore[invalid-assignment]
    c669.N_ORIGINS = mine.N_ORIGINS  # ty: ignore[invalid-assignment]
    c669.GROUP_DIR[group] = group
    c669.GROUP_SITES[group] = sites


def install_pool(*, args: argparse.Namespace, sites: tuple[str, ...]) -> None:
    """Make experiment 611's pool serve the arm's group, with no links to experiment 564's files."""
    import e00087_common as common  # ty: ignore[unresolved-import]
    import e00397_prep as prep  # ty: ignore[unresolved-import]
    import e00418_prep as prep418  # ty: ignore[unresolved-import]
    import e00422_prep as prep422  # ty: ignore[unresolved-import]
    import e00611_pool as pool  # ty: ignore[unresolved-import]
    import polars as pl

    group = mine.group_name(arm=args.arm)
    pool.GROUPS[group] = sites  # ty: ignore[invalid-assignment]

    def group_table() -> Any:
        """Return the group's series with a `primary` index (D1 is 0, D6 is 1)."""
        if pool._table is None:
            series = common.series_table()
            rows = pl.concat([series.filter(pl.col("site") == s) for s in pool.GROUPS[pool.GROUP]])
            assert rows["site"].to_list() == list(pool.GROUPS[pool.GROUP])
            pool._table = rows.with_row_index("primary")
        return pool._table

    def install(*, group: str) -> Path:
        """Switch the harness to the group; link nothing (the arm has no stage 1)."""
        pool.GROUP, pool._table = group, None
        work = pool.WORK / "work" / group
        prep.primaries = group_table
        prep.RAW_DIR = work / "raw"
        prep418.RAW_DIR = work / "raw_pretrain"
        prep422.cleaned_arrays = pool.cleaned_arrays
        return work

    pool.group_table = group_table
    pool.install = install


def load_pooled_closure(*, args: argparse.Namespace) -> ModuleType:
    """Import experiment 669's fit script for the arm's group, from an edited copy of its source.

    The edited lines are asserted to have applied once each.
    """
    import types

    import e00669_common as c669  # ty: ignore[unresolved-import]

    source = (Path(c669.__file__).parent / "e00669_fit.py").read_text()
    for old, new in POOLED_SOURCE_EDITS:
        if source.count(old) != 1:
            msg = f"experiment 669's fit script no longer holds {old!r} exactly once"
            raise k740.IsolationError(msg)
        source = source.replace(old, new)
    command = args.command if args.command in {"step2", "assemble"} else "fit"
    saved = sys.argv
    sys.argv = [
        "e00669_fit.py", command, "--group", mine.group_name(arm=args.arm),
        "--months", *args.months, "--seeds", *map(str, args.seeds),
    ]  # fmt: skip
    module = types.ModuleType("e00669_fit")
    module.__file__ = str(Path(c669.__file__).parent / "e00669_fit.py")
    sys.modules["e00669_fit"] = module
    try:
        exec(compile(source, module.__file__, "exec"), module.__dict__)  # noqa: S102
    finally:
        sys.argv = saved
    return module


def patch_demand_frames(*, e: Any, root: Path) -> None:
    """Fall back to a frame built from the ENS summary of the run where no demand frame exists."""
    import polars as pl

    original = e.common.demand_frame_path
    folder = root / "inputs" / "frames_stub"

    def demand_frame_path(*, run: datetime) -> Path:
        path = original(run=run)
        if path.exists():
            return path
        target = folder / f"init={run:%Y-%m-%d}.parquet"
        if not target.exists():
            summary = k.SUMMARIES / f"init={run:%Y-%m-%d}.parquet"
            if not summary.exists():
                msg = f"no demand frame and no ENS summary for the run of {run}"
                raise k740.IsolationError(msg)
            origins = pl.read_parquet(summary, columns=["power_fcst_init_time"])[
                "power_fcst_init_time"
            ].unique()
            wrong = [o for o in origins.to_list() if o != run.replace(hour=9, tzinfo=UTC)]
            if wrong:
                msg = f"{summary}: origins {wrong} are not 09:00 UTC of the run's day"
                raise k740.IsolationError(msg)
            folder.mkdir(parents=True, exist_ok=True)
            pl.DataFrame(
                {
                    "nwp_init_time": origins - timedelta(hours=9),
                    "power_fcst_init_time": origins,
                }
            ).write_parquet(target)
        return target

    e.common.demand_frame_path = demand_frame_path


def patch_inputs(*, e: Any, args: argparse.Namespace) -> None:
    """Point experiment 669's inputs at this experiment's, after `e00669_fold.install` set them."""
    import e00410_stale_predict as stale  # ty: ignore[unresolved-import]
    import e00437_features as f437  # ty: ignore[unresolved-import]

    e.prep.RAW_DIR = k.INPUTS / "raw"
    e.prep.SUMMARY_DIR = k.SUMMARIES
    f437.TRAILING_DIR = k.INPUTS / "trailing437_nodes"
    stale.FLAGGED_KEYS = k.FLAGGED_KEYS
    e.W560 = run_root(args=args) / "inputs" / "w560"
    patch_demand_frames(e=e, root=run_root(args=args))


# --- B1 scale and the CAMS columns --------------------------------------------------------------


def install_b1_scale(*, e: Any) -> None:
    """Fit a fold's B1 scale on its training rows' columns, then reuse it.

    No stage 1 exists to fit the scale on pre-training rows. The first call of a fold builds its
    training rows, and `build_month` appends the rows of the fold's daily cut-offs (the extension),
    whose valid times reach into the scored month. The scale is therefore fitted only on the rows
    whose valid time is at or before the fold's cut-off minus 3.5 hours, and the call raises if no
    row qualifies (a call on test rows) or if the file was written under other code.
    """
    inner = e.finetune_b1_columns

    def finetune_b1_columns(*, month: str, primary: Any, origin_idx: Any, target_idx: Any) -> Any:
        """Fit the fold's B1 scale from this call's rows when the scale file does not exist."""
        path = Path(e.stats_file(month=month))
        if path.exists() and not k.stamp_matches(path=path, group="fit"):
            msg = f"{path} was written under other code; delete it and its fits"
            raise mine.GateFailedError(msg)
        if not path.exists():
            if month not in e.FOLDS:
                e.FOLDS.clear()
                e.FOLDS[month] = e.c562.FoldColumns(fit_until_idx=e.fit_until(month=month))
            limit = e.c.us(t=e.c.month_start(month=month)) - e.c.CUTOFF_AGE_US
            valid_us = e.c.prep422.GRID_START_US + np.asarray(target_idx) * e.c.prep422.STEP_US
            use = valid_us <= limit
            if not use.any():
                msg = f"{month}: the first B1 call holds no row before the cut-off minus 3.5 hours"
                raise mine.GateFailedError(msg)
            raw = e.FOLDS[month]._raw_real(
                arm="B1", primary=np.asarray(primary)[use],
                origin_idx=np.asarray(origin_idx)[use], valid_idx=np.asarray(target_idx)[use],
            )  # fmt: skip
            if int(valid_us[use].max()) > limit:
                msg = f"{month}: the B1 scale read a valid time after the cut-off minus 3.5 hours"
                raise mine.GateFailedError(msg)
            e.EX.fit(raw=raw)
            path.parent.mkdir(parents=True, exist_ok=True)
            np.savez(path, mean=e.EX.mean, std=e.EX.std)
            k.write_stamp(path=path, group="fit")
            B1_FITTED[month] = str(f740.STATE["stage"])
            print(
                f"{month}: B1 scale fitted on {len(raw):,} of {len(valid_us):,} rows with valid "
                f"time up to {datetime.fromtimestamp(int(valid_us[use].max()) / 1e6, UTC)}",
                flush=True,
            )
        return inner(month=month, primary=primary, origin_idx=origin_idx, target_idx=target_idx)

    e.finetune_b1_columns = finetune_b1_columns


def zero_cams(*, e: Any) -> None:
    """Make every stage read the two previous-day CAMS columns as the standardised value of zero.

    `EX.fit` is not wrapped, so the scale file is fitted on the real values (the NaN of a public
    GSP is skipped by `nanmean`).
    """
    ex = e.EX
    names = list(e.cols569.COLUMNS[e.SPEC.b1])
    columns = [names.index(n) for n in mine.CAMS_COLUMNS]
    inner = ex.scale

    def scale(*, raw: np.ndarray) -> np.ndarray:
        """Return the standardised columns with the CAMS columns at the standardised zero."""
        out = inner(raw=raw)
        for j in columns:
            out[:, j] = (0.0 - ex.mean[j]) / ex.std[j]
        stage = str(f740.STATE["stage"])
        CAMS_CALLS[stage] = CAMS_CALLS.get(stage, 0) + 1
        return out

    ex.scale = scale


# --- isolation rules ----------------------------------------------------------------------------


def check_isolation(*, f669: Any, args: argparse.Namespace, sites: tuple[str, ...]) -> None:
    """Assert every isolation rule; raise `IsolationError` on the first broken one."""
    import e00087_common as common  # ty: ignore[unresolved-import]
    import e00410_stale_predict as stale  # ty: ignore[unresolved-import]
    import e00611_pool as pool  # ty: ignore[unresolved-import]
    import e00633_common as k633  # ty: ignore[unresolved-import]
    import e00669_common as c669  # ty: ignore[unresolved-import]
    import e00669_fold as fold  # ty: ignore[unresolved-import]
    import e00669_testrows  # ty: ignore[unresolved-import]  # noqa: F401 - for the attribute check

    e = f669.e
    root = Path(os.environ["E00669_ROOT"])
    work = work_dir(root=root, arm=args.arm)
    table = pool.group_table()
    names = e.data.non_lag_layout()[1]
    missing = mine.missing_attributes(
        modules={name: sys.modules.get(name) for name in STAGE_A_ATTRIBUTES},
        wanted=STAGE_A_ATTRIBUTES,
    ) + mine.missing_attributes(
        modules={name: sys.modules.get(name) for name in k740.IMPORTED_ATTRIBUTES},
        wanted=dict(k740.IMPORTED_ATTRIBUTES),
    )
    rules = {
        "every imported attribute exists": not missing,
        "e00669_common.ROOT is the run's root": Path(c669.ROOT) == root,
        "the root is the arm's or its hidden_gate": root
        in {mine.arm_root(arm=args.arm), mine.arm_root(arm=args.arm) / "hidden_gate"},
        "the hidden run has its own root": (root.name == "hidden_gate") == args.hidden,
        "e00669_fold.HIDE matches --hidden": bool(fold.HIDE) == args.hidden,
        "the root is under the experiment root": root.is_relative_to(mine.experiment_root()),
        "e00669_fit.W is the run's work folder": Path(f669.W) == work,
        "e00574_fit.W and WORK are the run's": Path(e.W) == work and Path(e.WORK) == root,
        "e00611_pool.WORK is the run's root": Path(pool.WORK) == root,
        "the months are this experiment's": tuple(c669.MONTHS) == mine.FOLDS
        and c669.FIRST_ORIGIN_DAY == mine.FIRST_ORIGIN_DAY
        and c669.N_ORIGINS == mine.N_ORIGINS,
        "the grid ends on 2026-12-19 23:30": k633.GRID_END == mine.GRID_END == common.GRID_END,
        "the tag is experiment 669's": c669.TAG == k740.TAG == e.SPEC.tag,
        "training matrices are this experiment's": Path(e.prep.RAW_DIR) == k.INPUTS / "raw",
        "summaries are this experiment's": Path(e.prep.SUMMARY_DIR) == k.SUMMARIES,
        "flags are experiment 760's": Path(stale.FLAGGED_KEYS) == k.FLAGGED_KEYS,
        "the power grid is experiment 760's": Path(common.OBSERVED_PATH)
        == k.E760_INPUTS / "observed.parquet",
        "step-2 weights go under the run's root": Path(
            e.step2_file(month=mine.SMOKE_MONTH, seed=0)
        ).is_relative_to(work),
        "fine-tuned weights go under the run's root": Path(
            e.model_file(tag=k740.TAG, month=mine.SMOKE_MONTH, day=0, seed=0)
        ).is_relative_to(work),
        "B1 scales go under the run's root": Path(
            e.stats_file(month=mine.SMOKE_MONTH)
        ).is_relative_to(work),
        "the lag clip is 5": float(e.prep.INPUT_CLIP_SD) == k740.LAG_CLIP_SD,
        "the lag cap is 3.5 hours": e.SPEC.cap_steps == e.lg.CAP_3_5H == 7,
        "the fine-tune window is 730 days": int(e.c.WINDOW_DAYS)
        == mine.FINE_TUNE_WINDOW_DAYS
        == int(e.prep.WINDOW_DAYS),
        "the group's sites are the arm's": table["site"].to_list() == list(sites)
        and set(e.EX.rows) == set(range(len(sites)))
        and table["time_series_id"].to_list()[:2] == [k740.SERIES_28, k740.SERIES_27],
        "the 37 non-lag columns hold no power": len(names) == 37
        and not any("lag" in n or "power" in n for n in names),
    }
    broken = [rule for rule, holds in rules.items() if not holds]
    if missing:
        print("missing attributes:", missing, flush=True)
    if broken:
        msg = f"arm {args.arm}: isolation rules broken: {broken}"
        raise k740.IsolationError(msg)
    k740.assert_installed(arm="R")
    print(f"arm {args.arm}: {len(rules)} isolation rules hold", flush=True)


# --- training -----------------------------------------------------------------------------------


@contextlib.contextmanager
def window(*, e: Any, days: float) -> Generator[None]:
    """Set the training window of `build_fold` and `select_rows`."""
    saved = (e.prep.WINDOW_DAYS, e.c.WINDOW_DAYS)
    e.prep.WINDOW_DAYS = e.c.WINDOW_DAYS = days
    try:
        yield
    finally:
        e.prep.WINDOW_DAYS, e.c.WINDOW_DAYS = saved


def save_atomic(*, obj: Any, target: Path) -> None:
    """Save a torch object atomically."""
    import torch  # ty: ignore[unresolved-import]

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    torch.save(obj, temporary)
    temporary.replace(target)


def write_fit_log(*, e: Any, stage: str, month: str, seed: int, body: dict[str, Any]) -> None:
    """Write one fit's JSON log under `logs/e771/<stage>/`."""
    e.c.write_json(obj=body, path=Path(e.W) / "logs" / "e771" / stage / f"{month}_s{seed}.json")


def pooled_train(  # noqa: PLR0912, PLR0915 - a copy of `f740.recording_train`
    *, model: Any, x: Any, z: Any, w: Any, p: Any, is_val: Any, seed: int, lr: float,
    max_epochs: int, fresh_lr: float | None, frozen: bool, anchor: dict | None, lam: float,
    device: str,
) -> tuple[int, float]:  # fmt: skip
    """Train as `f740.recording_train` does, with early stopping on series 27 and 28 if asked.

    The held-out rows (`is_val`) are excluded from training for every series. When
    `f740.STATE["val_nged_only"]` is true, the validation loss is the mean over the held-out rows of
    series 0 and 1 only (series 28 and 27).
    """
    import torch  # ty: ignore[unresolved-import]

    e = sys.modules["e00574_fit"]
    c = e.c
    if f740.STATE["smoke"]:
        max_epochs = 1
    torch.manual_seed(seed)
    train_idx = torch.nonzero(~is_val).squeeze(1)
    held = is_val & (p < len(mine.SITES_NGED)) if f740.STATE.get("val_nged_only") else is_val
    val_idx = torch.nonzero(held).squeeze(1)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if len(val_idx) > c.VALIDATION_ROWS:
        pick = torch.randperm(len(val_idx), generator=generator)[: c.VALIDATION_ROWS]
        val_idx = val_idx[pick.to(device)]
    encoder_ids = {id(q) for part in (model.weather, model.datetime) for q in part.parameters()}
    if frozen:
        for part in (model.weather, model.datetime):
            for q in part.parameters():
                q.requires_grad_(False)
    fresh = list(model.mixer_ft.parameters()) if fresh_lr is not None else []
    fresh_ids = {id(q) for q in fresh}
    normal = [
        q
        for q in model.parameters()
        if id(q) not in fresh_ids and not (frozen and id(q) in encoder_ids)
    ]
    groups = [{"params": normal, "lr": lr}]
    if fresh:
        groups.append({"params": fresh, "lr": fresh_lr})
    optimiser = torch.optim.AdamW(groups, weight_decay=c.WEIGHT_DECAY)
    anchors = (
        {a: v.to(device) for a, v in anchor.items()} if anchor is not None and lam > 0 else None
    )
    best, best_state, stale, epochs = float("inf"), None, 0, 0
    history: list[dict[str, float]] = []
    for epoch in range(max_epochs):
        model.train()
        if frozen:
            model.weather.eval()
            model.datetime.eval()
        order = train_idx[torch.randperm(len(train_idx), device=device)]
        order = order[: int(c.ROW_FRACTION * len(order))]
        running = torch.zeros((), device=device)
        batches = 0
        for start in range(0, len(order), c.BATCH):
            b = order[start : start + c.BATCH]
            nll = e.row_nll(out=model(x[b], p[b]), z=z[b], p=p[b])
            loss = (w[b] * nll).sum() / w[b].sum()
            if hasattr(model, "penalty"):
                loss = loss + model.penalty()
            if anchors is not None:
                loss = loss + lam * sum(
                    ((q - anchors[a]) ** 2).sum()
                    for a, q in model.named_parameters()
                    if q.requires_grad
                )
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), c.GRAD_CLIP)
            optimiser.step()
            running = running + loss.detach()
            batches += 1
        model.eval()
        with torch.no_grad():
            val = float(
                torch.cat(
                    [
                        e.row_nll(out=model(x[i], p[i]), z=z[i], p=p[i])
                        for i in val_idx.split(c.BATCH * 2)
                    ]
                ).mean()
            )
        history.append({"epoch": epoch + 1, "train": float(running) / max(batches, 1), "val": val})
        epochs = epoch + 1
        if val < best - 1e-5:
            best, stale = val, 0
            best_state = {a: v.detach().clone() for a, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= c.PATIENCE:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    for q in model.parameters():
        q.requires_grad_(True)
    f740.save_history(seed=seed, history=history, best=best)
    return epochs, best


def _months_before(*, month: str, months: int) -> str:
    """Return the month `months` calendar months before `month` (both as `YYYY-MM`)."""
    year, mon = (int(part) for part in month.split("-"))
    index = year * 12 + mon - 1 - months
    return f"{index // 12}-{index % 12 + 1:02d}"


def check_w560(*, e: Any, stage: str) -> None:
    """Raise unless the expected-weather cache was written under the current fit code.

    The cache is built by the first `build_month` of a fresh root and then reused. After the first
    build the cache gets the code stamp; a cache without a matching stamp is stale.
    """
    cache = Path(e.W560) / "expected" / "expected_ft_cols.npy"
    if not cache.exists():
        return
    if not k.stamp_path(path=cache).exists():
        k.write_stamp(path=cache, group="fit")
    elif not k.stamp_matches(path=cache, group="fit"):
        msg = f"{cache} ({stage}) was written under other code; delete the cache folder"
        raise mine.GateFailedError(msg)


def stage_a(*, e: Any, args: argparse.Namespace) -> None:  # noqa: PLR0915 - one loop over folds and seeds
    """Train stage A: a network from random weights on the 730 days before the cut-off.

    Every parameter is trainable and so is every offset knot, the weights are flat, the learning
    rate and epoch limit are experiment 740's pre-training ones, and early stopping reads the
    held-out weeks (series 27 and 28 only for arm PA). The weights are saved as trained
    (`stageA/`) and with the knots split where `fit_arm` reads step 2.
    """
    import torch  # ty: ignore[unresolved-import]

    clean = e.c.clean_stack()
    for month in args.months:
        todo = []
        for s in args.seeds:
            done = Path(e.step2_file(month=month, seed=s))
            if done.exists() and not k.stamp_matches(path=done, group="fit"):
                msg = f"{done} was written under other code; delete it and the fits after it"
                raise mine.GateFailedError(msg)
            if not done.exists():
                todo.append(s)
        if not todo:
            continue
        cut = e.c.month_start(month=month)
        mr = e.k.build_month(month=month, clean=clean)
        check_w560(e=e, stage="after build")
        g = e.k.GpuMonth(mr=mr, device=args.device)
        refit = e.c.select_rows(rows=mr, cutoff=cut, half_life_days=e.UNIFORM_HALF_LIFE)
        refit = e.embargoed(mr=mr, refit=refit, cut=cut)
        valid = mr.valid_us[refit.index]
        if refit.report["rows_past_valid_cut"] or refit.report["rows_past_origin_cut"]:
            msg = f"{month}: stage A's rows run past the cut-off"
            raise k740.IsolationError(msg)
        if int(valid.max()) > e.c.us(t=cut) - e.c.CUTOFF_AGE_US:
            msg = f"{month}: stage A's latest valid time is after the cut-off minus 3.5 hours"
            raise k740.IsolationError(msg)
        rows = {
            "rows": len(refit.index), "val_rows": int(refit.is_val.sum()),
            "val_rows_nged": int(
                (refit.is_val & (mr.primary[refit.index] < len(mine.SITES_NGED))).sum()
            ),
            "first_valid": str(datetime.fromtimestamp(int(valid.min()) / 1e6, UTC)),
            "latest_valid": str(datetime.fromtimestamp(int(valid.max()) / 1e6, UTC)),
            "series": len(np.unique(mr.primary[refit.index])),
        }  # fmt: skip
        for seed in todo:
            started = time.monotonic()
            e.CTX.update(on=False, shift=None, sign=0, block=None, seed=seed, cut=cut)
            t = g.refit_tensors(refit=refit)
            assert float(t["w"].min()) > 0.999, "stage A must have flat weights"
            torch.manual_seed(seed)
            model = e.new_model(n_primaries=len(mr.base.target_mean))
            k751.make_knots_trainable(model=model)
            model.to(args.device)
            f740.STATE.update(stage=RAW_STAGE_A, month=month)
            epochs, best = e.train(
                model=model, x=t["x"], z=t["z"], w=t["w"], p=t["p"], is_val=t["v"], seed=seed,
                lr=e.c.PRETRAIN_LR, max_epochs=e.c.MAX_EPOCHS, fresh_lr=None, frozen=False,
                anchor=None, lam=0.0, device=args.device,
            )  # fmt: skip
            state = {a: v.detach().cpu() for a, v in model.state_dict().items()}
            save_atomic(obj=state, target=Path(e.W) / RAW_STAGE_A / f"{month}_s{seed}.pt")
            knots = state["knots"].numpy()
            first_knot = k751.knot_index(month=_months_before(month=month, months=24))
            used = knots[:, first_knot : k751.knot_index(month=month) + 1]
            if not np.any(used):
                msg = f"arm {args.arm} {month} s{seed}: every knot of the 730-day window is zero"
                raise k740.IsolationError(msg)
            step2 = Path(e.step2_file(month=month, seed=seed))
            save_atomic(obj=k751.stage_b_state(state=state), target=step2)
            k.write_stamp(path=step2, group="fit")
            seconds = round(time.monotonic() - started, 1)
            write_fit_log(
                e=e, stage=RAW_STAGE_A, month=month, seed=seed,
                body={
                    **rows, "epochs": epochs, "best_val_nll": best, "seconds": seconds,
                    "smoke": args.smoke, "arm": args.arm,
                    "peak_gpu_gib": float(torch.cuda.max_memory_allocated() / 2**30)
                    if str(args.device).startswith("cuda") else 0.0,
                },
            )  # fmt: skip
            print(
                f"stage A ({args.arm}) {month} s{seed}: {rows['rows']:,} rows, "
                f"{rows['series']} series, {epochs} epochs, val NLL {best:.4f}, {seconds:.0f} s",
                flush=True,
            )
            del t, model
        del g, mr
        torch.cuda.empty_cache()


def fit_all(*, e: Any, args: argparse.Namespace) -> None:
    """Run experiment 740's fine-tune (stage 3), one fold at a time."""
    for month in args.months:
        f740.STATE["month"] = month
        e.fit_arm(months=[month], seeds=args.seeds, stress=False, limit=None, device=args.device)


def chain(*, e: Any, args: argparse.Namespace) -> None:
    """Run stage A and the fine-tune of each fold in one process, with one build of the fold.

    `step2` followed by `fit` builds each fold twice. Here `build_month` keeps the fold it built
    last, so the fine-tune of a fold reuses stage A's build; nothing else differs from the two
    commands, and `tests/test_e00771_chain.py` compares their outputs.
    """
    original = e.k.build_month
    held: dict[str, Any] = {}

    def build_month(*, month: str, clean: Any) -> Any:
        """Return the fold's rows, building them once."""
        if month not in held:
            held.clear()
            held[month] = original(month=month, clean=clean)
        return held[month]

    e.k.build_month = build_month
    try:
        for month in args.months:
            one = argparse.Namespace(**{**vars(args), "months": [month]})
            f740.STATE["stage"] = RAW_STAGE_A
            stage_a(e=e, args=one)
            f740.STATE["stage"] = STAGE_OF["fit"]
            fit_all(e=e, args=one)
            held.clear()
    finally:
        e.k.build_month = original


# --- readouts -----------------------------------------------------------------------------------


def readout(*, f669: Any, args: argparse.Namespace, model_dir: Path, suffix: str) -> None:
    """Read the saved networks out at 13 and 11 levels, per fold and seed, and write Parquet.

    Test rows are the fold's month of daily origins; validation rows are the early-stopping rows
    (all held-out rows, public GSPs included).
    """
    import polars as pl
    import torch  # ty: ignore[unresolved-import]

    e = f669.e
    clean = e.c.clean_stack()
    work = Path(f669.W)
    suffix += "_val" if args.rows == "validation" else ""
    for month in args.months:
        mr = e.k.build_month(month=month, clean=clean)
        if args.rows == "test":
            test = e.data.build_test(month=month, standardiser=mr.base.standardiser)
            lo, hi = e.k.window_of(month=month, cadence=e.CADENCE, index=0)
            sel = np.nonzero((test.origin >= lo) & (test.origin < hi))[0]
            x, primary = test.x[sel], test.primary[sel]
            origin, valid = test.origin[sel], test.valid[sel]
        else:
            sel = np.nonzero(mr.is_val)[0]
            x, primary = mr.x[sel], mr.primary[sel]
            origin, valid = mr.origin_us[sel], mr.valid_us[sel]
        keys = f740.keys_frame(e=e, primary=primary, origin=origin, valid=valid)
        for seed in args.seeds:
            model = e.new_model(n_primaries=len(mr.base.target_mean)).to(args.device)
            model.load_state_dict(
                torch.load(model_dir / f"{month}_d0_s{seed}.pt", map_location=args.device)
            )
            model.eval()
            model.table = e.CTX["table_ft"]
            q13, q11, mixture_mean = f740.read_out(
                e=e, model=model, x=x, primary=primary, rows=mr.base, device=args.device
            )
            frame13 = keys.hstack(
                pl.DataFrame(q13, schema=list(k740.DELIVERY_COLUMNS), orient="row")
            ).with_columns(mean=pl.Series(mixture_mean))
            frame11 = keys.hstack(
                pl.DataFrame(q11, schema=list(k740.RESEARCH_COLUMNS), orient="row")
            )
            file = f"{month}_s{seed}.parquet"
            f740.write_frame(frame=frame13, target=work / f"seed_preds13{suffix}" / k740.TAG / file)
            f740.write_frame(frame=frame11, target=work / f"seed_preds11{suffix}" / k740.TAG / file)
            print(f"read out {month} s{seed}: {frame13.height:,} rows", flush=True)
            del model
        del mr
        torch.cuda.empty_cache()


def hidden_compare(*, f669: Any, args: argparse.Namespace) -> None:
    """Run the hidden-power gate: the hidden run's networks and forecasts equal the real run's.

    The hidden run hides every series' power from the cut-off minus 3 hours. It compares the
    weights of stage A, step 2, and the fine-tune, and the 13-level forecasts of the hidden
    fine-tuned network against the real run's.
    """
    import polars as pl
    import torch  # ty: ignore[unresolved-import]

    month, seed = args.months[0], args.seeds[0]
    args.rows = "test"
    work = Path(f669.W)
    hidden = mine.arm_root(arm=args.arm) / "hidden_gate" / "work" / mine.group_name(arm=args.arm)
    readout(f669=f669, args=args, model_dir=hidden / "models" / k740.TAG, suffix="_hidden")
    names = [f"{month}_s{seed}.parquet"]
    quantile = 0.0
    for name in names:
        real = pl.read_parquet(work / "seed_preds13" / k740.TAG / name)
        fake = pl.read_parquet(work / "seed_preds13_hidden" / k740.TAG / name)
        keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
        joined = real.join(fake, on=keys, how="inner", suffix="_h", validate="1:1")
        if joined.height != real.height:
            msg = f"hidden gate: {real.height - joined.height} rows have no hidden forecast"
            raise mine.GateFailedError(msg)
        quantile = max(
            quantile,
            *[
                float((joined[c].cast(pl.Float64) - joined[f"{c}_h"].cast(pl.Float64)).abs().max())  # ty: ignore[invalid-argument-type]
                for c in k740.DELIVERY_COLUMNS
            ],
        )
    weights = {}
    pairs = {
        "stageA": f"{RAW_STAGE_A}/{month}_s{seed}.pt",
        "finetune": f"models/{k740.TAG}/{month}_d0_s{seed}.pt",
    }
    for label, name in pairs.items():
        a = torch.load(work / name, map_location="cpu")
        b = torch.load(hidden / name, map_location="cpu")
        weights[label] = max(float((a[n].double() - b[n].double()).abs().max()) for n in a)
    result = {
        "largest_quantile_difference": quantile, "largest_weight_difference": weights,
        "tolerance": mine.HIDDEN_TOLERANCE, "passed": bool(quantile <= mine.HIDDEN_TOLERANCE),
    }  # fmt: skip
    f740.CHECKS["hidden_gate"] = result
    print("hidden-power gate:", result, flush=True)
    if not result["passed"] and not args.smoke:
        msg = f"arm {args.arm}: the hidden-power gate failed: {result}"
        raise mine.GateFailedError(msg)


def origin_test(*, e: Any, f669: Any) -> None:
    """Run experiment 740's origin-time test once per summary folder.

    The NGED series read experiment 760's summaries (ids 27 and 28), the public GSPs read this
    experiment's. The test compares each series' weather with its own summary, so each series
    must be tested against the folder that holds it.
    """
    import e00771_rows as rows

    original = e.prep.primaries
    full = original()
    saved_dir = e.prep.SUMMARY_DIR
    report: dict[str, Any] = {}
    try:
        for folder, selected in (
            (rows.NGED_SUMMARIES, full.filter(full["site"].is_in(list(mine.SITES_NGED)))),
            (k.SUMMARIES, full.filter(~full["site"].is_in(list(mine.SITES_NGED)))),
        ):
            if selected.height == 0:
                continue
            e.prep.SUMMARY_DIR = folder
            e.prep.primaries = lambda selected=selected: selected
            f740.origin_test(f669=f669)
            report.update(f740.CHECKS["origin_test"])
    finally:
        e.prep.primaries = original
        e.prep.SUMMARY_DIR = saved_dir
    f740.CHECKS["origin_test"] = report


def cap_gpu_memory(*, device: str) -> None:
    """Cap this process's GPU memory at `GPU_MEMORY_CAP_GIB` (a no-op without a GPU)."""
    import torch  # ty: ignore[unresolved-import]

    if not device.startswith("cuda") or not torch.cuda.is_available():
        return
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, mine.GPU_MEMORY_CAP_GIB / total))


# --- driver -------------------------------------------------------------------------------------


def run(*, args: argparse.Namespace) -> None:  # noqa: PLR0912, PLR0915 - one branch per command
    """Install the arm, import the closure, patch it, and run the command."""
    gate(args=args)
    f740.STATE["smoke"] = args.smoke
    f740.STATE["val_nged_only"] = args.arm in mine.NGED_VAL_ONLY
    if os.environ.get("E00669_HIDE", "0") == "1" and not args.hidden:
        msg = "E00669_HIDE=1 is set outside the hidden run"
        raise k740.IsolationError(msg)
    os.environ["E00669_HIDE"] = "1" if args.hidden else "0"
    root = run_root(args=args)
    if args.command == "testrows-link":
        link_test_rows(root=root)
        print(f"linked {root / 'inputs' / 'raw_test'}", flush=True)
        return
    sites = sites_of(arm=args.arm)
    require_inputs(sites=sites)
    cap_gpu_memory(device=args.device)
    import e00087_common as common  # ty: ignore[unresolved-import]
    import e00633_common as k633  # ty: ignore[unresolved-import]
    import e00771_sites as site_tables

    k633.GRID_END = mine.GRID_END  # ty: ignore[invalid-assignment]  # before install_arm's redirect
    k740.observed_path = lambda *, arm: site_tables.E760_OBSERVED
    k740.install_arm(arm="R", e00669_root=root)
    before = k740.shared_listing()
    started = time.monotonic()
    site_tables.install(subset=mine.ARM_SITES[args.arm])
    patch_e669_common(args=args, sites=sites)
    link_test_rows(root=root)
    import e00611_pool as pool  # ty: ignore[unresolved-import]

    pool.WORK = root
    install_pool(args=args, sites=sites)
    f669 = load_pooled_closure(args=args)
    e = f669.e
    patch_inputs(e=e, args=args)
    cache = Path(e.W560) / "expected" / "expected_ft_cols.npy"
    if cache.exists() and not k.stamp_matches(path=cache, group="fit"):
        msg = f"{cache} was written under other code (or has no stamp); delete the cache folder"
        raise mine.GateFailedError(msg)
    e.train = pooled_train
    if args.hidden:
        f740.hide_from_cap(e=e, month=args.months[0])
    f740.STATE["history"] = Path(f669.W) / "loss_history"
    f740.STATE["stage"] = STAGE_OF.get(args.command, args.command)
    f740.install_build_month_recorder(e=e, arm="R")
    install_b1_scale(e=e)
    zero_cams(e=e)
    check_isolation(f669=f669, args=args, sites=sites)
    clean = e.c.clean_stack()
    k740.assert_d1_sign(arm="R", d1_mean=float(np.nanmean(clean[0])), what="clean_stack() row")
    del clean, common
    command = args.command
    if command == "import-check":
        print(f"arm {args.arm}: import check passed, {len(sites)} series", flush=True)
        k740.assert_shared_unchanged(before=before)
        return
    if command == "step2":
        stage_a(e=e, args=args)
    elif command == "fit":
        fit_all(e=e, args=args)
        check_w560(e=e, stage="after fit")
    elif command == "chain":
        chain(e=e, args=args)
        check_w560(e=e, stage="after chain")
    elif command == "assemble":
        f669.assemble()
    elif command == "readout":
        readout(f669=f669, args=args, model_dir=Path(f669.W) / "models" / k740.TAG, suffix="")
    elif command == "hidden-compare":
        hidden_compare(f669=f669, args=args)
    else:
        origin_test(e=e, f669=f669)
    f740.record_b1_scales(e=e, months=args.months)
    f740.CHECKS["e771"] = {"b1_fitted_in_stage": dict(B1_FITTED), "sites": list(sites)}
    f740.CHECKS["cams_zero_calls_by_stage"] = dict(CAMS_CALLS)
    if command in TRAIN_COMMANDS | {"readout"} and not CAMS_CALLS:
        msg = f"arm {args.arm}: the CAMS wrapper did not fire in {command}"
        raise k740.IsolationError(msg)
    f740.CHECKS["seconds"] = round(time.monotonic() - started, 1)
    f740.write_checks(args=args)
    k740.assert_shared_unchanged(before=before)


def main() -> None:
    """Parse the arguments and run the command under the failure guard."""
    args = parse_args()
    phase = f"e771 {args.command}{' hidden' if args.hidden else ''} {' '.join(args.months)}"
    raise SystemExit(mine.run_guarded(phase=phase, arm=args.arm, main=lambda: run(args=args)))


if __name__ == "__main__":
    main()
