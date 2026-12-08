"""Experiment 760: fits and readouts of arms R, RL, RG, and RZ (GPU).

The process runs experiment 740's reviewed code (`e00740_common`, `e00740_fit`) over experiment
669's import closure, with the patches below. The order is fixed: patch `e00633_common.GRID_END`,
`install_arm`, patch `e00669_common` (`MONTHS`, `FIRST_ORIGIN_DAY`, `N_ORIGINS`, and for arm RG
`GROUP_SITES` and `GROUP_DIR`), `load_closure`, then the input paths, because `install_arm` refuses
once `e00669_common` is imported and `e00669_fold.install` sets the input paths at import.

- `e00633_common.GRID_END` becomes `e00760_common.GRID_END` (2026-12-19 23:30), which
  `e00633_common.redirect` copies into `e00087_common.GRID_END`;
- `e00740_common.observed_path` returns this experiment's `inputs/observed.parquet`;
- `e00397_prep.RAW_DIR`, `e00397_prep.SUMMARY_DIR`, `e00437_features.TRAILING_DIR`, and
  `e00410_stale_predict.FLAGGED_KEYS` point at this experiment's inputs (`e00760_data.py`);
- `e00574_fit.W560`, the expected-weather cache, is a fresh folder under each arm's root;
- `e00574_fit.train` is experiment 740's `recording_train`;
- arm RL wraps `build_fold`, `lag_stats`, and `build_month` so that its long-window rows are
  standardised with arm R's scalers of the fold (computed in-process exactly as arm R computes
  them, and compared with the digests arm R recorded);
- arm RZ wraps `e00574_fit.EX.scale` so that the two previous-day CAMS columns hold the standardised
  value of a raw zero in every stage; `EX.fit` still sees the real values;
- arm RG runs one process per group (`--group gsp_d1` or `gsp_d6`). Experiment 669's fit script
  names the two groups `bsp` and `gsp` in an argument check and asserts two series, so RG loads a
  copy of its source with two lines replaced (`load_rg_closure`).

Commands (every command takes `--arm`; RG also takes `--group`):

- `import-check` (CPU): imports the closure, checks every imported attribute, runs the isolation
  rules, and prints the installed power's sign checks.
- `testrows-link` (CPU): links `inputs/raw_test` in the arm's root to the test matrices.
- `pretrain-wt`, `step2`, `fit`: the three training stages. `step2` of arm RL reads arm R's stage-1
  network and the long window; `--hidden` runs under `hidden_gate/` with every reading from the
  cut-off minus 3 hours on missing; `--repeat` refits the real chain once under `determinism/`.
- `assemble`, `readout`, `origin-test`, `prune`: as in experiment 740 (`readout` writes the 13
  delivery levels; the ship fold has no `assemble`).
- `merge` (arm RG): concatenates the two groups' forecasts and checks the keys against arm R's.
- `hidden-compare`: the hidden-power gate, with the determinism control for a difference between
  1e-5 and 1e-3.

Usage: python e00760_fit.py COMMAND --arm {R|RL|RG|RZ} [--group {gsp_d1|gsp_d6}] [--months ...]
    [--seeds ...] [--smoke] [--hidden | --repeat] [--rows {test|validation}]

Exit codes: see `e00760_common`.
"""

import argparse
import contextlib
import hashlib
import json
import os
import sys
import time
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import e00740_common as k740  # ty: ignore[import-not-found]
import e00740_fit as f740  # ty: ignore[import-not-found]
import e00751_common as k751  # ty: ignore[import-not-found]
import e00760_common as mine
import numpy as np

COMMANDS: Final[tuple[str, ...]] = (
    "import-check", "testrows-link", "pretrain-wt", "step2", "fit", "assemble", "readout",
    "origin-test", "prune", "merge", "hidden-compare",
)  # fmt: skip
TRAIN_COMMANDS: Final[frozenset[str]] = frozenset({"pretrain-wt", "step2", "fit"})
STAGE_OF: Final[dict[str, str]] = {"pretrain-wt": "pretrain", "step2": "step2", "fit": "finetune"}
SCALERS: dict[str, k751.Scalers] = {}
"""Arm R's scalers per fold, computed once per process (arm RL only)."""
BUILD: dict[str, dict[str, Any]] = {}
"""The rows of each fold's last `build_month` call: count, first and latest valid time, window."""
CURRENT: dict[str, str] = {"month": ""}
ORIGINAL: dict[str, Any] = {}
"""The unpatched `build_fold`, `lag_stats`, and `Standardiser.fit`, saved at install time."""
CAMS_CALLS: dict[str, int] = {}
"""Arm RZ: how many times the zeroing wrapper ran, by stage."""
RG_SOURCE_EDITS: Final[tuple[tuple[str, str], ...]] = (
    ('choices=("bsp", "gsp")', 'choices=("bsp", "gsp", "gsp_d1", "gsp_d6")'),
    (
        "assert e.EX is not None and set(e.EX.rows) == {0, 1}",
        "assert e.EX is not None and set(e.EX.rows) == {0}",
    ),
)
"""Edits to experiment 669's fit script for a one-series group, each of which must apply once."""


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line and apply the fold rules of the experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--arm", choices=mine.ARMS, required=True)
    parser.add_argument("--group", choices=tuple(mine.RG_GROUPS), default=None)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--hidden", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    args.variants = ["base"]
    if (args.arm == "RG") != (args.group is not None) and args.command != "merge":
        parser.error("--group is required for arm RG and only for arm RG")
    if args.hidden and args.repeat:
        parser.error("--hidden and --repeat are separate runs")
    if args.months is None:
        args.months = [mine.SMOKE_MONTH] if args.smoke or args.hidden else list(mine.FOLDS)
    if args.seeds is None:
        args.seeds = list(mine.SMOKE_SEEDS if args.smoke else mine.SEEDS)
    if not set(args.months) <= set(mine.ALL_FIT_MONTHS):
        parser.error(f"unknown months {args.months}")
    if mine.SHIP_FOLD in args.months and (args.arm not in {"R", "RL"} or args.rows != "test"):
        parser.error("the ship fold is fitted for arms R and RL, and read out on test rows only")
    if (args.hidden or args.repeat) and args.command not in TRAIN_COMMANDS | {"readout"}:
        parser.error("--hidden and --repeat run pretrain-wt, step2, fit, or readout")
    if (
        args.hidden
        and not args.smoke
        and (
            len(args.months) != 1
            or args.months[0] not in {mine.HIDDEN_FOLD, mine.SHIP_FOLD}
            or args.seeds != [mine.HIDDEN_SEED]
        )
    ):
        parser.error("--hidden runs one fold (2024-11 or the ship fold) with seed 0")
    return args


def group_name(*, args: argparse.Namespace) -> str:
    """Return the experiment 669 group name an arm runs: `gsp`, or arm RG's `gsp_d1` or `gsp_d6`."""
    return args.group or k740.GROUP


def base_root(*, args: argparse.Namespace) -> Path:
    """Return the arm's root (arm RG: the group's root)."""
    return mine.arm_root(arm=args.arm, group=args.group)


def run_root(*, args: argparse.Namespace) -> Path:
    """Return the root a process runs under: the arm's, `hidden_gate/`, or `determinism/`."""
    base = base_root(args=args)
    if args.hidden:
        return base / "hidden_gate"
    return base / "determinism" if args.repeat else base


def control_root(*, args: argparse.Namespace) -> Path:
    """Return the root of arm R whose stage-1 networks arm RL reads (hidden and repeat included)."""
    root = mine.arm_root(arm="R")
    if args.hidden:
        return root / "hidden_gate"
    return root / "determinism" if args.repeat else root


def work_dir(*, root: Path, group: str) -> Path:
    """Return a root's work folder as experiment 669's fit script lays it out."""
    return root / "work" / group


def gate(*, args: argparse.Namespace) -> None:
    """Apply the root rules and the review gate of the command."""
    root = mine.experiment_root()
    if k740.experiment_root() != root:
        msg = f"E00740_ROOT ({k740.experiment_root()}) must equal E760_ROOT ({root})"
        raise k740.IsolationError(msg)
    if args.smoke:
        if mine.under_data_dir(path=root) or not root.is_relative_to(mine.REPO_DIR):
            msg = "a smoke run writes under the repository's .claude/scratch; set E760_ROOT there"
            raise k740.IsolationError(msg)
    elif root.resolve() != mine.DATA_DIR.resolve() and args.command != "import-check":
        msg = f"a real run writes into {mine.DATA_DIR}, not {root}"
        raise k740.IsolationError(msg)
    if args.command == "import-check":
        if mine.under_data_dir(path=root):
            msg = "import-check makes links under the arm's root; set E760_ROOT to a scratch path"
            raise k740.GateError(msg)
        print("import-check writes only links under the scratch root: no review gate", flush=True)
    else:
        mine.require_marker(
            marker="code_review" if args.smoke else "smoke_review", script="e760/e00760_fit.py"
        )


# --- inputs, control files, and links -----------------------------------------------------------


def input_files() -> list[Path]:
    """Return the files of `e00760_data.py` that every fit reads."""
    return [
        mine.INPUTS / "observed.parquet", mine.INPUTS / "flagged_keys.parquet",
        mine.INPUTS / "ens_summary_nodes" / "init=2020-10-15.parquet",
        mine.INPUTS / "ens_summary_nodes" / "init=2026-12-04.parquet",
        *[mine.INPUTS / "raw" / "summary" / f"{s}.npz" for s in mine.SITES],
        *[mine.INPUTS / "raw_test" / "summary" / f"{s}.npz" for s in mine.SITES],
        *[mine.INPUTS / "trailing437_nodes" / f"{s}.parquet" for s in mine.SITES],
    ]  # fmt: skip


def require_inputs(*, args: argparse.Namespace) -> None:
    """Raise `ControlMissingError` unless the inputs of `e00760_data.py` exist."""
    wanted = list(input_files())
    if mine.SHIP_FOLD in args.months:
        wanted += [mine.INPUTS / "raw_ship" / "summary" / f"{s}.npz" for s in mine.SITES]
    missing = [str(p) for p in wanted if not (p.exists() or p.is_symlink())]
    if missing:
        msg = f"inputs missing (run e00760_data.py): {missing}"
        raise mine.ControlMissingError(msg)


def require_control(*, args: argparse.Namespace) -> None:
    """Raise `ControlMissingError` unless arm R's files that arms RL and RZ read exist.

    Arm RL's step 2 reads arm R's stage-1 network and B1 scale of each fold and seed. Arm RL's
    fine-tune and arm RZ read their own. Arm RL's fine-tune also compares its scalers with the
    checks file of arm R.
    """
    if args.arm != "RL" or args.command not in {"step2", "fit"}:
        return
    work = work_dir(root=control_root(args=args), group=k740.GROUP)
    needed = [work / "stats" / "B1" / f"{m}.npz" for m in args.months]
    if args.command == "step2":
        needed += [
            work / f"pretrained_{k740.TAG}" / f"{m}_s{s}.pt"
            for m in args.months
            for s in args.seeds
        ]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        msg = f"{len(missing)} of arm R's files are missing, first {missing[:3]}"
        raise mine.ControlMissingError(msg)


def link(*, source: Path, target: Path) -> None:
    """Make `target` a symlink to `source`; raise if `target` exists and points elsewhere."""
    root = mine.experiment_root().resolve()
    if not (target.parent.resolve() / target.name).is_relative_to(root):
        msg = f"{target} is outside the experiment root {root}"
        raise k740.IsolationError(msg)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or target.exists():
        if target.resolve() != source.resolve():
            msg = f"{target} exists and is not a link to {source}"
            raise k740.IsolationError(msg)
        return
    target.symlink_to(source)


def relink(*, target: Path, source: Path) -> None:
    """Point the symlink `target` at `source`, atomically."""
    temporary = target.with_name(target.name + ".new")
    temporary.unlink(missing_ok=True)
    temporary.symlink_to(source)
    temporary.replace(target)


def link_control(*, e: Any, args: argparse.Namespace) -> None:
    """Link arm R's B1 scales and stage-1 networks into arm RL's work folder for step 2.

    Experiment 574's `stats_file` and `pretrained_file` then find them unchanged. The links point
    at files that nothing in arm RL writes.
    """
    if args.arm != "RL" or args.command != "step2":
        return
    source = work_dir(root=control_root(args=args), group=k740.GROUP)
    for month in args.months:
        link(
            source=source / "stats" / "B1" / f"{month}.npz",
            target=Path(e.stats_file(month=month)),
        )
        for seed in args.seeds:
            target = Path(e.pretrained_dir()) / f"{month}_s{seed}.pt"
            link(source=source / f"pretrained_{k740.TAG}" / target.name, target=target)


def link_test_rows(*, root: Path, source: str = "raw_test") -> None:
    """Link `root/inputs/raw_test` to this experiment's test matrices (`raw_test` or `raw_ship`)."""
    target = root / "inputs" / "raw_test"
    target.parent.mkdir(parents=True, exist_ok=True)
    wanted = mine.INPUTS / source
    if target.is_symlink() or target.exists():
        relink(target=target, source=wanted)
    else:
        target.symlink_to(wanted)


@contextlib.contextmanager
def test_matrices(*, root: Path, month: str) -> Generator[None]:
    """Point `inputs/raw_test` at the ship matrices for the ship fold, and back afterwards."""
    if month != mine.SHIP_FOLD:
        yield
        return
    link_test_rows(root=root, source="raw_ship")
    try:
        yield
    finally:
        link_test_rows(root=root, source="raw_test")


# --- the closure --------------------------------------------------------------------------------


def patch_e669_common(*, args: argparse.Namespace) -> None:
    """Replace experiment 669's hard-coded folds, origin count, and (arm RG) group tables.

    Runs after `install_arm` and before the closure's fit script is imported. The fit script
    asserts at import that its months lie in `e00669_common.MONTHS`, `e00669_testrows` asserts the
    origin count, and `origin_days` lists the origins.
    """
    import e00669_common as k  # ty: ignore[import-not-found]

    k.MONTHS = mine.ALL_FIT_MONTHS  # ty: ignore[invalid-assignment]
    k.FIRST_ORIGIN_DAY = mine.FIRST_ORIGIN_DAY  # ty: ignore[invalid-assignment]
    k.N_ORIGINS = mine.N_ORIGINS  # ty: ignore[invalid-assignment]
    if args.group:
        k.GROUP_DIR[args.group] = args.group
        k.GROUP_SITES[args.group] = mine.RG_GROUPS[args.group]


def load_rg_closure(*, args: argparse.Namespace) -> ModuleType:
    """Import experiment 669's fit script for a one-series group, from an edited copy of its source.

    Three facts of experiment 611 and 669 name two series: the fit script's `--group` choices and
    its assertion that two series are in the extras, and `e00611_pool.group_table`'s assertion
    that the group's `substation_type` equals the upper-cased group name. The group is registered
    in `e00611_pool.GROUPS`, `group_table` is replaced by a version without the type assertion, and
    the fit script's source is executed with its two lines edited. The edited lines are asserted to
    have applied once each.
    """
    import types

    import e00087_common as common  # ty: ignore[import-not-found]
    import e00611_pool as pool  # ty: ignore[import-not-found]
    import e00669_common as k  # ty: ignore[import-not-found]
    import polars as pl

    sites = mine.RG_GROUPS[args.group]
    pool.GROUPS[args.group] = sites  # ty: ignore[invalid-assignment]

    def group_table() -> Any:
        """Return the group's series with a `primary` index (no substation-type assertion)."""
        if pool._table is None:
            rows = pl.concat(
                [common.series_table().filter(pl.col("site") == s) for s in pool.GROUPS[pool.GROUP]]
            )
            assert rows["site"].to_list() == list(pool.GROUPS[pool.GROUP])
            pool._table = rows.with_row_index("primary")
        return pool._table

    pool.group_table = group_table
    source = (Path(k.__file__).parent / "e00669_fit.py").read_text()
    for old, new in RG_SOURCE_EDITS:
        if source.count(old) != 1:
            msg = f"experiment 669's fit script no longer holds {old!r} exactly once"
            raise k740.IsolationError(msg)
        source = source.replace(old, new)
    saved = sys.argv
    sys.argv = [
        "e00669_fit.py", args.command if args.command in {"step2", "assemble"} else
        ("pretrain-wt" if args.command == "pretrain-wt" else "fit"),
        "--group", args.group, "--months", *args.months, "--seeds", *map(str, args.seeds),
    ]  # fmt: skip
    module = types.ModuleType("e00669_fit")
    module.__file__ = str(Path(k.__file__).parent / "e00669_fit.py")
    sys.modules["e00669_fit"] = module
    try:
        exec(compile(source, module.__file__, "exec"), module.__dict__)  # noqa: S102
    finally:
        sys.argv = saved
    return module


def load_closure(*, args: argparse.Namespace) -> ModuleType:
    """Import experiment 669's fit module for the arm's group (a copy of its source for arm RG)."""
    if args.arm == "RG":
        return load_rg_closure(args=args)
    load_args = argparse.Namespace(**vars(args))
    load_args.months = args.months
    return f740.load_closure(args=load_args)


PUBLICATION_DELAY: Final[timedelta] = timedelta(hours=9)
"""The native origin is 09:00 UTC, so the run of an origin's day was issued 9 hours earlier."""


def summary_demand_frame(*, run: datetime, summary_dir: Path, folder: Path) -> Path:
    """Return a demand-frame file for `run` built from this experiment's ENS summary of the run.

    Experiment 574's `build_test` reads a demand frame per test origin only to assert that the
    weather run precedes the origin and that the frame's origin is the test origin. The frames on
    disk end on 2026-10-31 and start on 2025-07-01, so for every other origin the same assertion
    is made on the summary file: its origins must be that day at 09:00 UTC
    (`summary_origin_problems`), and the frame this function writes carries those origins with
    `nwp_init_time` 9 hours earlier.

    Args:
        run: The ENS run's issue time (00:00 UTC of the origin's day).
        summary_dir: The folder of this experiment's ENS summaries.
        folder: The folder that receives the frame.

    Returns:
        The path of the demand-frame file.

    Raises:
        k740.IsolationError: If the summary file is missing or holds an origin that is not 09:00
            UTC of the run's day.
    """
    import polars as pl

    summary = summary_dir / f"init={run:%Y-%m-%d}.parquet"
    if not summary.exists():
        msg = f"no demand frame and no ENS summary for the run of {run}: {summary}"
        raise k740.IsolationError(msg)
    origins = pl.read_parquet(summary, columns=["power_fcst_init_time"])[
        "power_fcst_init_time"
    ].unique()
    problems = mine.summary_origin_problems(
        run_date=run, origins=[o.replace(tzinfo=UTC) for o in origins.to_list()]
    )
    if problems:
        msg = f"{summary}: {problems}"
        raise k740.IsolationError(msg)
    target = folder / f"init={run:%Y-%m-%d}.parquet"
    if not target.exists():
        folder.mkdir(parents=True, exist_ok=True)
        pl.DataFrame(
            {"nwp_init_time": origins - PUBLICATION_DELAY, "power_fcst_init_time": origins}
        ).write_parquet(target)
    return target


def patch_demand_frames(*, e: Any, root: Path) -> None:
    """Fall back to `summary_demand_frame` where neither experiment 669's nor 633's frame exists."""
    original = e.common.demand_frame_path

    def demand_frame_path(*, run: datetime) -> Path:
        path = original(run=run)
        if path.exists():
            return path
        return summary_demand_frame(
            run=run, summary_dir=Path(e.prep.SUMMARY_DIR), folder=root / "inputs" / "frames_stub"
        )

    e.common.demand_frame_path = demand_frame_path


def patch_inputs(*, e: Any, args: argparse.Namespace) -> None:
    """Point experiment 669's inputs at this experiment's, after `e00669_fold.install` set them."""
    stale: Any = sys.modules["e00410_stale_predict"]
    f437: Any = sys.modules["e00437_features"]
    e.prep.RAW_DIR = mine.INPUTS / "raw"
    e.prep.SUMMARY_DIR = mine.INPUTS / "ens_summary_nodes"
    f437.TRAILING_DIR = mine.INPUTS / "trailing437_nodes"
    stale.FLAGGED_KEYS = mine.INPUTS / "flagged_keys.parquet"
    e.W560 = run_root(args=args) / "inputs" / "w560"
    patch_demand_frames(e=e, root=run_root(args=args))


def check_w560(*, e: Any) -> None:
    """Raise unless a cached expected-weather table spans the extended grid and the long window."""
    cache = Path(e.W560) / "expected" / "expected_ft_origin.npy"
    if not cache.exists():
        return
    origin = np.load(cache, mmap_mode="r")
    c = e.c
    idx = (c.us(t=datetime(2021, 11, 1, tzinfo=UTC)) - c.prep422.GRID_START_US) // c.prep422.STEP_US
    if origin.shape[1] != c.data.grid_length() or not (origin[:, idx] > 0).all():
        msg = f"the expected-weather cache {cache} does not cover 2021-11-01 or the grid; delete it"
        raise k740.IsolationError(msg)


def check_isolation(*, f669: Any, args: argparse.Namespace) -> None:
    """Assert every isolation rule; raise `IsolationError` on the first broken one."""
    import e00087_common as common  # ty: ignore[import-not-found]
    import e00418_prep as prep418  # ty: ignore[import-not-found]
    import e00611_pool as pool  # ty: ignore[import-not-found]
    import e00633_common as k633  # ty: ignore[import-not-found]
    import e00669_common as k  # ty: ignore[import-not-found]
    import e00669_fold as fold  # ty: ignore[import-not-found]
    import e00669_testrows  # ty: ignore[import-not-found]  # noqa: F401 - for the attribute check

    wanted = {**k740.IMPORTED_ATTRIBUTES, **mine.FROM_CLOSURE}
    missing = mine.missing_attributes(
        modules={name: sys.modules.get(name) for name in wanted}, wanted=wanted
    )
    e = f669.e
    root = Path(os.environ["E00669_ROOT"])
    group = group_name(args=args)
    work = work_dir(root=root, group=group)
    stale = sys.modules["e00410_stale_predict"]
    names = e.data.non_lag_layout()[1]
    sites = mine.RG_GROUPS[args.group] if args.group else mine.SITES
    series = [mine.GROUP_SERIES[args.group]] if args.group else [k740.SERIES_28, k740.SERIES_27]
    table = pool.group_table()
    rules = {
        "every imported attribute exists": not missing,
        "e00669_common.ROOT is the run's root": Path(k.ROOT) == root,
        "the root is the arm's, its hidden_gate, or its determinism": root
        in {
            base_root(args=args),
            base_root(args=args) / "hidden_gate",
            base_root(args=args) / "determinism",
        },
        "the hidden run has its own root": (root.name == "hidden_gate") == args.hidden,
        "the repeat run has its own root": (root.name == "determinism") == args.repeat,
        "e00669_fold.HIDE matches --hidden": bool(fold.HIDE) == args.hidden,
        "the root is under the experiment root": root.is_relative_to(mine.experiment_root()),
        "e00669_fit.W is the run's work folder": Path(f669.W) == work,
        "e00574_fit.W and WORK are the run's": Path(e.W) == work and Path(e.WORK) == root,
        "e00611_pool.WORK is the run's root": Path(pool.WORK) == root,
        "the months are this experiment's": tuple(k.MONTHS) == mine.ALL_FIT_MONTHS
        and k.FIRST_ORIGIN_DAY == mine.FIRST_ORIGIN_DAY
        and k.N_ORIGINS == mine.N_ORIGINS,
        "the grid ends on 2026-12-19 23:30": k633.GRID_END == mine.GRID_END == common.GRID_END,
        "the tag is experiment 669's": k.TAG == k740.TAG == e.SPEC.tag,
        "pre-training matrices are the group's links": Path(prep418.RAW_DIR)
        == work / "raw_pretrain",
        "training matrices are this experiment's": Path(e.prep.RAW_DIR) == mine.INPUTS / "raw",
        "summaries are this experiment's": Path(e.prep.SUMMARY_DIR)
        == mine.INPUTS / "ens_summary_nodes",
        "trailing tables are this experiment's": Path(sys.modules["e00437_features"].TRAILING_DIR)
        == mine.INPUTS / "trailing437_nodes",
        "flags are this experiment's": Path(stale.FLAGGED_KEYS)
        == mine.INPUTS / "flagged_keys.parquet",
        "raw_table's cache is the run's": Path(e.W560) == run_root(args=args) / "inputs" / "w560",
        "the power grid is this experiment's": k740.observed_path(arm="R")
        == mine.INPUTS / "observed.parquet"
        == Path(common.OBSERVED_PATH),
        "pre-trained weights go under the run's root": Path(e.pretrained_dir()).is_relative_to(
            work
        ),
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
        "the group's sites and series are the arm's": table["site"].to_list() == list(sites)
        and table["time_series_id"].to_list() == series
        and set(e.EX.rows) == set(range(len(sites))),
        "the 37 non-lag columns hold no power": len(names) == mine.N_NON_LAG_COLUMNS
        and not any("lag" in n or "power" in n for n in names),
    }
    broken = [rule for rule, holds in rules.items() if not holds]
    if missing:
        print("missing attributes:", missing, flush=True)
    if broken:
        msg = f"arm {args.arm}: isolation rules broken: {broken}"
        raise k740.IsolationError(msg)
    k740.assert_installed(arm="R")
    check_w560(e=e)
    print(f"arm {args.arm}: {len(rules)} isolation rules hold", flush=True)


# --- records ------------------------------------------------------------------------------------


def rows_digest(*, rows: Any) -> str:
    """Return a SHA-256 of a fold's built rows: inputs, targets, keys, and held-out flags."""
    digest = hashlib.sha256()
    for part in (rows.x, rows.y, rows.primary, rows.origin_idx, rows.target_idx, rows.is_val):
        digest.update(np.ascontiguousarray(part).tobytes())
    return digest.hexdigest()


def is_long_window(*, e: Any) -> bool:
    """Return True while the long window (arm RL's step 2) is installed."""
    return float(e.prep.WINDOW_DAYS) != mine.FINE_TUNE_WINDOW_DAYS


@contextlib.contextmanager
def window(*, e: Any, days: float) -> Generator[None]:
    """Set the training window of `build_fold` and `select_rows`."""
    saved = (e.prep.WINDOW_DAYS, e.c.WINDOW_DAYS)
    e.prep.WINDOW_DAYS = e.c.WINDOW_DAYS = days
    try:
        yield
    finally:
        e.prep.WINDOW_DAYS, e.c.WINDOW_DAYS = saved


def recorded_by_r(*, month: str, args: argparse.Namespace) -> dict[str, Any] | None:
    """Return the scaler and row digests that arm R recorded for a fold in its checks files."""
    for path in sorted((control_root(args=args) / "checks").glob("*.json")):
        found = json.loads(path.read_text()).get("months", {}).get(month)
        if found and "standardiser_sha256" in found and "rows_sha256" in found:
            return found
    return None


def install_recorder(*, e: Any, args: argparse.Namespace) -> None:
    """Wrap `build_month` so each fold's scalers and 730-day row digest go into the checks file.

    A copy of `f740.install_build_month_recorder` for a one-series group, whose sign assertion
    applies to series 28 only, with the rows' digest added.
    """
    original = e.k.build_month
    is_d1_group = args.group in {None, "gsp_d1"}

    def build_month(*, month: str, clean: np.ndarray) -> Any:
        """Build the fold's rows with experiment 574's code, then record the fold's statistics."""
        f740.STATE["month"] = month  # before `original`: its `EX.scale` calls are filed by fold
        mr = original(month=month, clean=clean)
        base = mr.base
        if is_d1_group:
            k740.assert_d1_sign(
                arm="R", d1_mean=float(base.target_mean[0]), what=f"{month} target_mean"
            )
        elif not np.isfinite(base.target_mean).all():
            msg = f"{month}: a target mean is not finite"
            raise k740.IsolationError(msg)
        record = {
            "target_mean": base.target_mean.tolist(), "target_std": base.target_std.tolist(),
            "lag_mean_std": np.asarray(e.CTX.get("stats", np.full((2, 2), np.nan))).tolist(),
            "standardiser_sha256": f740.standardiser_sha256(standardiser=base.standardiser),
            "standardiser_columns": len(base.columns), "train_rows": len(mr.y),
            "unusable_targets": int(base.dropped),
        }  # fmt: skip
        if not is_long_window(e=e):
            record["rows_sha256"] = rows_digest(rows=base)
        f740.CHECKS["months"].setdefault(month, {}).update(record)
        return mr

    e.k.build_month = build_month


# --- arm RL's scalers ---------------------------------------------------------------------------


def r_scalers(*, e: Any, month: str, args: argparse.Namespace) -> k751.Scalers:
    """Return arm R's scalers of a fold, as arm R's own `build_month` produces them.

    The rows are this experiment's matrices over 730 days with this experiment's flags. When arm
    R's checks file holds the fold, the standardiser, target statistics, lag statistics, and the
    730-day rows' digest must equal it; a real run without arm R's record raises.
    """
    if month in SCALERS:
        return SCALERS[month]
    saved = (e.prep.WINDOW_DAYS, e.c.WINDOW_DAYS)
    e.prep.WINDOW_DAYS = e.c.WINDOW_DAYS = mine.FINE_TUNE_WINDOW_DAYS
    try:
        clean = e.c.clean_stack()
        rows = ORIGINAL["build_fold"](refit=e.c.month_start(month=month), clean=clean)
        lag = ORIGINAL["lag_stats"](rows=rows, clean=clean, cap_steps=e.SPEC.cap_steps)
    finally:
        e.prep.WINDOW_DAYS, e.c.WINDOW_DAYS = saved
    scalers = k751.Scalers(
        mean=rows.standardiser.mean, std=rows.standardiser.std, mask=rows.standardiser.mask,
        target_mean=rows.target_mean, target_std=rows.target_std, lag_stats=np.asarray(lag),
    )  # fmt: skip
    recorded = recorded_by_r(month=month, args=args)
    if recorded is not None:
        same = (
            f740.standardiser_sha256(standardiser=rows.standardiser)
            == recorded["standardiser_sha256"]
            and np.array_equal(rows.target_mean, np.asarray(recorded["target_mean"]))
            and np.array_equal(rows.target_std, np.asarray(recorded["target_std"]))
            and np.array_equal(np.asarray(lag), np.asarray(recorded["lag_mean_std"]))
            and rows_digest(rows=rows) == recorded["rows_sha256"]
        )
        if not same:
            msg = f"{month}: the scalers or the 730-day rows differ from the ones arm R recorded"
            raise mine.GateFailedError(msg)
    elif not args.smoke:
        msg = f"{month}: arm R recorded no scalers; fit arm R first"
        raise mine.ControlMissingError(msg)
    else:
        print(f"{month}: arm R recorded no scalers; self-consistency only", flush=True)
    SCALERS[month] = scalers
    return scalers


def install_scalers(*, e: Any, args: argparse.Namespace) -> None:
    """Wrap `build_fold`, `lag_stats`, and `build_month` so arm RL uses arm R's scalers."""
    prep = e.prep
    ORIGINAL.update(
        build_fold=e.data.build_fold, lag_stats=e.lg.lag_stats,
        fit=prep.Standardiser.__dict__["fit"],
    )  # fmt: skip

    def build_fold(*, refit: datetime, clean: np.ndarray) -> Any:
        """Build the fold's rows standardised with arm R's standardiser and target statistics."""
        scalers = r_scalers(e=e, month=f"{refit:%Y-%m}", args=args)
        fixed = prep.Standardiser(mean=scalers.mean, std=scalers.std, mask=scalers.mask)
        prep.Standardiser.fit = classmethod(lambda cls, *, x, mask: fixed)
        try:
            rows = ORIGINAL["build_fold"](refit=refit, clean=clean)
        finally:
            prep.Standardiser.fit = ORIGINAL["fit"]
        rows.target_mean, rows.target_std = scalers.target_mean.copy(), scalers.target_std.copy()
        return rows

    def lag_stats(*, rows: Any, clean: np.ndarray, cap_steps: int) -> np.ndarray:
        """Return arm R's pooled lag statistics for the fold being built."""
        return r_scalers(e=e, month=CURRENT["month"], args=args).lag_stats.copy()

    inner = e.k.build_month

    def build_month(*, month: str, clean: np.ndarray) -> Any:
        """Build the fold's rows, then assert that every scaler is byte-equal to arm R's."""
        CURRENT["month"] = month
        mr = inner(month=month, clean=clean)
        base = mr.base
        built = k751.Scalers(
            mean=base.standardiser.mean, std=base.standardiser.std, mask=base.standardiser.mask,
            target_mean=base.target_mean, target_std=base.target_std,
            lag_stats=np.asarray(e.CTX["stats"]),
        )  # fmt: skip
        try:
            k751.assert_scalers_equal(a=built, b=r_scalers(e=e, month=month, args=args), what=month)
        except k751.GateFailedError as error:
            raise mine.GateFailedError(str(error)) from error
        long = is_long_window(e=e)
        BUILD[month] = {
            "long_window": long, "rows_built": len(mr.y),
            "train_rows_built": int((~mr.is_val).sum()),
            "first_valid_built": str(datetime.fromtimestamp(mr.valid_us.min() / 1e6, UTC)),
            "last_valid_built": str(datetime.fromtimestamp(mr.valid_us.max() / 1e6, UTC)),
            "window_days": float(e.prep.WINDOW_DAYS),
        }  # fmt: skip
        print(f"{month}: scalers byte-equal to arm R's {SCALERS[month].digests()['mean'][:12]}",
              flush=True)  # fmt: skip
        return mr

    e.data.build_fold, e.lg.lag_stats, e.k.build_month = build_fold, lag_stats, build_month


def scaler_digest_record(*, e: Any, month: str) -> dict[str, Any]:
    """Return the fold's scaler digests, the B1 scale's SHA-256, and the rows built last."""
    out: dict[str, Any] = dict(BUILD.get(month, {}))
    if month in SCALERS:
        out["scalers_sha256"] = SCALERS[month].digests()
    path = Path(e.stats_file(month=month))
    if path.exists():
        out["b1_scale_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    return out


def install_fine_tune_log(*, e: Any) -> None:
    """Wrap `fine_tune` so its log also holds the scaler hashes and the knot summary."""
    original = e.fine_tune

    def fine_tune(**kw: Any) -> tuple[Any, dict]:
        """Run experiment 574's fine-tune and add this experiment's records to its log."""
        model, log = original(**kw)
        month = kw["month"]
        knots = model.all_knots().detach().cpu().numpy()
        log["e760"] = {
            **scaler_digest_record(e=e, month=month),
            "knots": k751.knot_summary(knots=knots, last_month=month),
            "rows": log.get("rows"), "latest_valid": log.get("latest_valid"),
        }  # fmt: skip
        return model, log

    e.fine_tune = fine_tune


# --- finite raw CAMS ----------------------------------------------------------------------------

CAMS_FINITE: dict[str, dict[str, list[int]]] = {}
"""Per stage and fold, the finite raw CAMS values and the number of CAMS values."""


def record_cams_finite(*, e: Any) -> None:
    """Record the share of finite raw CAMS values per stage and fold, and raise below 1.

    `Extras.scale` turns a NaN into the standardised column mean without a message, so a missing
    CAMS day would change the network's input silently. Every stage after pre-training must read
    finite values in a real run. The ship fold is the one exception: the CAMS file ends on
    2026-12-01 00:00, so its origins of `CAMS_MISSING_ORIGIN_DAYS` have none (share recorded).
    """
    ex = e.EX
    names = list(e.cols569.COLUMNS[e.SPEC.b1])
    columns = [names.index(n) for n in mine.CAMS_COLUMNS]
    inner = ex.scale

    def scale(*, raw: np.ndarray) -> np.ndarray:
        """Count the finite raw CAMS values of the call, then scale as before."""
        stage, month = str(f740.STATE["stage"]), str(f740.STATE.get("month", ""))
        block = np.asarray(raw)[:, columns]
        tally = CAMS_FINITE.setdefault(stage, {}).setdefault(month, [0, 0])
        tally[0] += int(np.isfinite(block).sum())
        tally[1] += int(block.size)
        if stage != "pretrain" and month != mine.SHIP_FOLD and not np.isfinite(block).all():
            bad = int((~np.isfinite(block)).sum())
            msg = f"{month} {stage}: {bad} raw CAMS values are not finite"
            raise mine.GateFailedError(msg)
        return inner(raw=raw)

    ex.scale = scale


# --- arm RZ -------------------------------------------------------------------------------------


def check_rz_scale(*, args: argparse.Namespace) -> dict[str, bool]:
    """Raise unless arm RZ's B1 scale of every fold equals arm R's, array by array.

    The plan fits RZ's scale on the real CAMS values, so the zeroing must not reach `EX.fit`. A
    scale fitted on zeros would give RZ a different standardised zero from the one the plan defines.

    Args:
        args: The parsed command line (arm RZ, with the months to check).

    Returns:
        For each month, True when the two scales are equal.

    Raises:
        mine.ControlMissingError: If a scale file of either arm is missing.
        mine.GateFailedError: If a scale differs.
    """
    equal = {}
    for month in args.months:
        paths = [
            work_dir(root=run_root(args=args), group=k740.GROUP) / "stats" / "B1" / f"{month}.npz",
            work_dir(root=mine.arm_root(arm="R"), group=k740.GROUP)
            / "stats"
            / "B1"
            / f"{month}.npz",
        ]
        missing = [str(p) for p in paths if not p.exists()]
        if missing:
            msg = f"B1 scale files are missing: {missing}"
            raise mine.ControlMissingError(msg)
        with np.load(paths[0]) as first, np.load(paths[1]) as second:
            same = set(first.files) == set(second.files) and all(
                np.array_equal(first[k], second[k]) for k in first.files
            )
        equal[month] = bool(same)
    if not all(equal.values()):
        msg = f"arm RZ's B1 scale differs from arm R's: {equal}"
        raise mine.GateFailedError(msg)
    return equal


def zero_cams(*, e: Any) -> None:
    """Make every stage read the two previous-day CAMS columns as the standardised value of zero.

    Wraps the `Extras` instance's `scale`: after scaling, the two columns are set to
    `(0 - mean) / std` of the fold's B1 scale, which is what experiment 740's `cams_zero` reads out.
    `EX.fit` is not wrapped, so the scale file is fitted on the real values and equals arm R's.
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


# --- arm RL's step 2 and the stages -------------------------------------------------------------


def write_fit_log(*, e: Any, stage: str, month: str, seed: int, body: dict[str, Any]) -> None:
    """Write one fit's JSON log under `logs/e760/<stage>/`."""
    e.c.write_json(obj=body, path=Path(e.W) / "logs" / "e760" / stage / f"{month}_s{seed}.json")


def step2_long(*, e: Any, args: argparse.Namespace) -> None:
    """Run experiment 740's step 2 of arm RL on the long window, then log each fit's records."""
    import torch  # ty: ignore[import-not-found]

    for month in args.months:
        todo = [s for s in args.seeds if not e.step2_file(month=month, seed=s).exists()]
        if not todo:
            continue
        with window(e=e, days=k751.long_window_days(month=month)):
            e.step2(months=[month], seeds=todo, device=args.device)
        check_w560(e=e)
        built = BUILD[month]
        start = datetime.fromisoformat(mine.LONG_WINDOW_START).replace(tzinfo=UTC)
        first_built = datetime.fromisoformat(built["first_valid_built"])
        if not built["long_window"] or not start <= first_built <= start + timedelta(days=3):  # ty: ignore[unsupported-operator]
            msg = f"RL {month}: step 2's rows start on {first_built}, not on {start}"
            raise k740.IsolationError(msg)
        for seed in todo:
            log = json.loads(
                (Path(e.W) / "logs" / "step2" / k740.TAG / f"{month}_s{seed}.json").read_text()
            )
            if datetime.fromisoformat(log["latest_valid"]) <= start:  # ty: ignore[unsupported-operator]
                msg = f"RL {month} s{seed}: step 2 read no row after {start}"
                raise k740.IsolationError(msg)
            state = torch.load(e.step2_file(month=month, seed=seed), map_location="cpu")
            knots = torch.cat([state["knots_old"], state["knot_new"][:, None, :]], dim=1).numpy()
            write_fit_log(
                e=e, stage="step2", month=month, seed=seed,
                body={
                    **log, "knots": k751.knot_summary(knots=knots, last_month=month),
                    **scaler_digest_record(e=e, month=month), "smoke": args.smoke,
                },
            )  # fmt: skip
        torch.cuda.empty_cache()


def fit_all(*, e: Any, args: argparse.Namespace) -> None:
    """Run experiment 740's fine-tune (stage 3), one fold at a time."""
    for month in args.months:
        f740.STATE["month"] = month
        # The ship fold's test rows (origins of 2026-12-01 to 04) are in `raw_ship`.
        with test_matrices(root=Path(os.environ["E00669_ROOT"]), month=month):
            e.fit_arm(
                months=[month], seeds=args.seeds, stress=False, limit=None, device=args.device
            )


# --- readouts -----------------------------------------------------------------------------------


def write_stored_difference(*, frame: Any, stored: Path) -> float | None:
    """Return the 11-level difference from the stored forecast, or None when no file is stored."""
    return f740.stored_difference(frame=frame, stored=stored) if stored.exists() else None


def readout(
    *, f669: Any, args: argparse.Namespace, model_dir: Path, out_suffix: str
) -> dict[str, float]:
    """Read the saved networks out at 13 levels, per fold and seed, and write Parquet.

    A copy of `f740.readout` that reads the ship fold's rows from `raw_ship` and skips the
    comparison with stored 11-level forecasts for the ship fold (it has no `assemble`).

    Args:
        f669: Experiment 669's imported fit script.
        args: The parsed command line.
        model_dir: The folder of the saved networks.
        out_suffix: A suffix for the forecast folders (`_hidden` for the hidden run).

    Returns:
        Per fold and seed, the largest difference of the 11 levels from the stored forecast (test
        rows of the development folds only).
    """
    import polars as pl
    import torch  # ty: ignore[import-not-found]

    e = f669.e
    clean = e.c.clean_stack()
    work = Path(f669.W)
    root = Path(os.environ["E00669_ROOT"])
    differences = {}
    suffix = out_suffix + ("_val" if args.rows == "validation" else "")
    for month in args.months:
        f740.STATE["month"] = month
        mr = e.k.build_month(month=month, clean=clean)
        if args.rows == "test":
            with test_matrices(root=root, month=month):
                test = e.data.build_test(month=month, standardiser=mr.base.standardiser)
            lo, hi = e.k.window_of(month=month, cadence=e.CADENCE, index=0)
            sel = np.nonzero((test.origin >= lo) & (test.origin < hi))[0]
            x, primary = test.x[sel], test.primary[sel]
            origin, valid = test.origin[sel], test.valid[sel]
        else:
            # Base rows only: the extension rows (origins in the fold month) are no held-out rows.
            sel = np.nonzero(mr.is_val[: mr.n_base])[0]
            x, primary = mr.x[sel], mr.primary[sel]
            origin, valid = mr.origin_us[sel], mr.valid_us[sel]
        keys = f740.keys_frame(e=e, primary=primary, origin=origin, valid=valid)
        for seed in args.seeds:
            model = e.new_model(n_primaries=len(mr.base.target_mean)).to(args.device)
            state = torch.load(model_dir / f"{month}_d0_s{seed}.pt", map_location=args.device)
            model.load_state_dict(state)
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
            if suffix:
                f740.write_frame(
                    frame=frame11, target=work / f"seed_preds{suffix}" / k740.TAG / file
                )
            if args.rows == "test" and not out_suffix and month != mine.SHIP_FOLD:
                difference = write_stored_difference(
                    frame=frame11, stored=work / "seed_preds" / k740.TAG / file
                )
                if difference is not None:
                    differences[f"{month}_s{seed}"] = difference
            print(f"read out {month} s{seed}: {frame13.height:,} rows", flush=True)
            del model
        del mr
        torch.cuda.empty_cache()
    return differences


def cmd_prune(*, f669: Any, args: argparse.Namespace) -> None:
    """Delete each fold's assembled forecast variants once its 11-level readout check passed."""
    work = Path(f669.W)
    for month in args.months:
        checks = sorted((Path(os.environ["E00669_ROOT"]) / "checks").glob("readout_test_*.json"))
        passed = False
        for path in checks:
            body = json.loads(path.read_text())
            diffs = body.get("readout_largest_difference_from_stored_11_levels", {})
            if (
                any(key.startswith(f"{month}_s") for key in diffs)
                and max(diffs.values()) <= f740.READOUT_MATCH
            ):
                passed = True
        if not passed and month != mine.SHIP_FOLD and not args.smoke:
            msg = f"{month}: no passing 11-level readout check; the variants stay"
            raise mine.GateFailedError(msg)
        for path in (work / "fits").glob(f"{k740.TAG}*/{month}_*"):
            path.unlink()
        print(f"{month}: assembled variants deleted", flush=True)


def cmd_merge(*, args: argparse.Namespace) -> None:
    """Concatenate arm RG's two groups per fold and seed and check the keys against arm R's."""
    import polars as pl

    keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
    out = mine.arm_root(arm="RG") / "work" / k740.GROUP / "seed_preds13" / k740.TAG
    suffix = "_val" if args.rows == "validation" else ""
    for month in args.months:
        for seed in args.seeds:
            parts = []
            for group in mine.RG_GROUPS:
                path = (
                    mine.arm_root(arm="RG", group=group) / "work" / group
                    / f"seed_preds13{suffix}" / k740.TAG / f"{month}_s{seed}.parquet"
                )  # fmt: skip
                parts.append(
                    pl.read_parquet(path).with_columns(pl.col("time_series_id").cast(pl.Int32))
                )
            merged = pl.concat(parts).sort(keys)
            reference = pl.read_parquet(
                mine.arm_root(arm="R") / "work" / k740.GROUP / f"seed_preds13{suffix}"
                / k740.TAG / f"{month}_s{seed}.parquet", columns=keys,
            ).with_columns(pl.col("time_series_id").cast(pl.Int32))  # fmt: skip
            joined = merged.select(keys).join(reference, on=keys, how="full", coalesce=True)
            if not (merged.height == reference.height == joined.height):
                msg = f"RG {month} s{seed}: merged keys differ from arm R's"
                raise mine.GateFailedError(msg)
            target = (
                out if not suffix else out.parent.parent / f"seed_preds13{suffix}" / k740.TAG
            ) / f"{month}_s{seed}.parquet"
            f740.write_frame(frame=merged, target=target)
            print(f"merged RG {month} s{seed}: {merged.height:,} rows", flush=True)


# --- hidden-power gate --------------------------------------------------------------------------


def largest_difference_13(*, a: Path, b: Path) -> float:
    """Return the largest absolute 13-level difference between two forecast files on shared keys."""
    import polars as pl

    keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
    first = pl.read_parquet(a).with_columns(pl.col("time_series_id").cast(pl.Int32))
    second = pl.read_parquet(b).with_columns(pl.col("time_series_id").cast(pl.Int32))
    joined = first.join(second, on=keys, how="inner", suffix="_b", validate="1:1")
    if joined.height != first.height:
        msg = f"{a.name}: {first.height - joined.height} rows have no twin in {b}"
        raise k740.IsolationError(msg)
    diffs = joined.select(
        *[(pl.col(q) - pl.col(f"{q}_b")).abs().max() for q in k740.DELIVERY_COLUMNS]
    )
    return float(np.max(diffs.to_numpy()))


def hidden_decision(*, difference: float, repeat: float | None) -> dict[str, Any]:
    """Return the hidden-power gate's decision for one fold and seed.

    A difference up to `HIDDEN_TOL` passes. One between that and `HIDDEN_LOOSE_TOL` needs the
    determinism control: it passes if the difference is at most twice the repeat run's difference.
    A larger difference fails.
    """
    if difference <= mine.HIDDEN_TOL:
        return {"passed": True, "needs_determinism": False}
    if difference > mine.HIDDEN_LOOSE_TOL:
        return {"passed": False, "needs_determinism": False}
    if repeat is None:
        return {"passed": False, "needs_determinism": True}
    return {"passed": bool(difference <= 2 * repeat), "needs_determinism": False}


def hidden_diagnostics(
    *, e: Any, work: Path, hidden_work: Path, month: str, seed: int
) -> dict[str, Any]:
    """Return experiment 740's hidden-gate diagnostics: weight differences and equal B1 scales.

    The largest absolute weight difference between the real and the hidden run is listed per
    stage (a stage whose files are missing reads None). The B1 scales of the two runs must be
    equal: the hidden run hides power from the cut-off on, which stage 1 does not read.
    """
    import torch  # ty: ignore[import-not-found]

    stages = {
        "pretrain": (Path(e.pretrained_dir()), hidden_work / f"pretrained_{k740.TAG}"),
        "step2": (work / "step2" / k740.TAG, hidden_work / "step2" / k740.TAG),
        "finetune": (work / "models" / k740.TAG, hidden_work / "models" / k740.TAG),
    }
    weights: dict[str, float | None] = {}
    for label, (real, hidden) in stages.items():
        name = f"{month}_d0_s{seed}.pt" if label == "finetune" else f"{month}_s{seed}.pt"
        if not (real / name).exists() or not (hidden / name).exists():
            weights[label] = None
            continue
        a = torch.load(real / name, map_location="cpu")
        b = torch.load(hidden / name, map_location="cpu")
        weights[label] = max(float((a[n].double() - b[n].double()).abs().max()) for n in a)
    real_b1 = np.load(e.stats_file(month=month))
    hidden_path = hidden_work / "stats" / "B1" / f"{month}.npz"
    hidden_b1 = np.load(hidden_path) if hidden_path.exists() else None
    equal = hidden_b1 is not None and bool(
        np.array_equal(real_b1["mean"], hidden_b1["mean"])
        and np.array_equal(real_b1["std"], hidden_b1["std"])
    )
    return {"largest_weight_difference": weights, "b1_scales_equal": equal}


def hidden_compare(*, f669: Any, args: argparse.Namespace) -> None:
    """Run the hidden-power gate: the hidden run's forecasts must equal the real run's.

    The hidden run's networks are read out on the real rows (written to `seed_preds13_hidden`),
    and compared with the real 13-level forecasts of the same fold and seed. For the ship fold the
    comparison covers the origins of 2026-12-01 to 2026-12-04.
    """
    month = args.months[0]
    seed = mine.HIDDEN_SEED
    args.seeds, args.rows = [seed], "test"
    base = base_root(args=args)
    work = Path(f669.W)
    hidden_work = work_dir(root=base / "hidden_gate", group=group_name(args=args))
    readout(f669=f669, args=args, model_dir=hidden_work / "models" / k740.TAG, out_suffix="_hidden")
    file = f"{month}_s{seed}.parquet"
    real = work / "seed_preds13" / k740.TAG / file
    hidden = work / "seed_preds13_hidden" / k740.TAG / file
    difference = largest_difference_13(a=hidden, b=real)
    repeat_path = (
        work_dir(root=base / "determinism", group=group_name(args=args))
        / "seed_preds13" / k740.TAG / file
    )  # fmt: skip
    repeat = largest_difference_13(a=repeat_path, b=real) if repeat_path.exists() else None
    decision = hidden_decision(difference=difference, repeat=repeat)
    diagnostics = hidden_diagnostics(
        e=f669.e, work=work, hidden_work=hidden_work, month=month, seed=seed
    )
    if not diagnostics["b1_scales_equal"]:
        decision = {**decision, "passed": False, "needs_determinism": False}
    result = {
        **diagnostics,
        "arm": args.arm, "group": args.group, "month": month, "seed": seed,
        "largest_quantile_difference": difference, "repeat_difference": repeat,
        "tolerance": mine.HIDDEN_TOL, "loose_tolerance": mine.HIDDEN_LOOSE_TOL, **decision,
    }  # fmt: skip
    tag = f"{args.arm}{'_' + args.group if args.group else ''}_{month}"
    path = mine.experiment_root() / "checks" / f"hidden_gate_{tag}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    f740.CHECKS["hidden_gate"] = result
    print("hidden-power gate:", result, flush=True)
    if not decision["passed"] and not decision["needs_determinism"] and not args.smoke:
        msg = f"arm {args.arm} {month}: the hidden-power gate failed: {result}"
        raise mine.GateFailedError(msg)


# --- driver -------------------------------------------------------------------------------------


GPU_MEMORY_CAP_GIB: Final[float] = 12.0
"""The most GPU memory one process may take (the GPU is shared with other sessions)."""


def cap_gpu_memory(*, device: str) -> None:
    """Cap this process's GPU memory at `GPU_MEMORY_CAP_GIB` (a no-op without a GPU)."""
    import torch  # ty: ignore[import-not-found]

    if not device.startswith("cuda") or not torch.cuda.is_available():
        return
    total = torch.cuda.get_device_properties(0).total_memory / 2**30
    torch.cuda.set_per_process_memory_fraction(min(1.0, GPU_MEMORY_CAP_GIB / total))


def run(*, args: argparse.Namespace) -> None:  # noqa: PLR0912, PLR0915 - one branch per command
    """Install the arm, import the closure, patch it, and run the command."""
    gate(args=args)
    f740.STATE["smoke"] = args.smoke
    if os.environ.get("E00669_HIDE", "0") == "1" and not args.hidden:
        msg = "E00669_HIDE=1 is set outside the hidden run"
        raise k740.IsolationError(msg)
    os.environ["E00669_HIDE"] = "1" if args.hidden else "0"
    root = run_root(args=args)
    if args.command == "testrows-link":
        link_test_rows(root=root)
        print(f"linked {root / 'inputs' / 'raw_test'}", flush=True)
        return
    require_inputs(args=args)
    cap_gpu_memory(device=args.device)
    import e00633_common as k633  # ty: ignore[import-not-found]

    k633.GRID_END = mine.GRID_END  # ty: ignore[invalid-assignment]  # before install_arm's redirect
    k740.observed_path = lambda *, arm: mine.INPUTS / "observed.parquet"
    k740.install_arm(arm="R", e00669_root=root)
    before = k740.shared_listing()
    started = time.monotonic()
    patch_e669_common(args=args)
    if args.command != "import-check":
        require_control(args=args)
    link_test_rows(root=root)
    f669 = load_closure(args=args)
    e = f669.e
    patch_inputs(e=e, args=args)
    expected_cache = Path(e.W560) / "expected" / "expected_ft_cols.npy"
    if args.hidden and args.command == "fit" and not expected_cache.exists():
        msg = "the hidden run reads its expected-weather cache; run its step 2 first"
        raise k740.IsolationError(msg)
    e.train = f740.recording_train
    if args.hidden:
        f740.hide_from_cap(e=e, month=args.months[0])
    f740.STATE["history"] = Path(f669.W) / "loss_history"
    f740.STATE["stage"] = STAGE_OF.get(args.command, args.command)
    install_recorder(e=e, args=args)
    if args.arm == "RL":
        install_scalers(e=e, args=args)
    record_cams_finite(e=e)
    if args.arm == "RZ":
        zero_cams(e=e)
    install_fine_tune_log(e=e)
    link_control(e=e, args=args)
    check_isolation(f669=f669, args=args)
    clean = e.c.clean_stack()
    if args.group != "gsp_d6":
        k740.assert_d1_sign(arm="R", d1_mean=float(np.nanmean(clean[0])), what="clean_stack() row")
    elif not np.isfinite(np.nanmean(clean[0])):
        msg = "D6's clean_stack() row has no finite reading"
        raise k740.IsolationError(msg)
    del clean
    command = args.command
    if command == "import-check":
        print(f"arm {args.arm}: import check passed", flush=True)
        k740.assert_shared_unchanged(before=before)
        return
    if command == "pretrain-wt":
        e.pretrain_wt(device=args.device)
        if args.arm == "RZ" and not args.hidden and not args.repeat:
            f740.CHECKS["rz_b1_scale_equals_arm_r"] = check_rz_scale(args=args)
    elif command == "step2":
        (
            step2_long
            if args.arm == "RL"
            else lambda **kw: e.step2(months=args.months, seeds=args.seeds, device=args.device)
        )(e=e, args=args)
    elif command == "fit":
        fit_all(e=e, args=args)
    elif command == "assemble":
        if mine.SHIP_FOLD in args.months:
            msg = "the ship fold has no assemble step; read it out with `readout`"
            raise k740.IsolationError(msg)
        f669.assemble()
    elif command == "readout":
        differences = readout(
            f669=f669, args=args, model_dir=Path(f669.W) / "models" / k740.TAG, out_suffix=""
        )
        f740.CHECKS["readout_largest_difference_from_stored_11_levels"] = differences
        if differences and max(differences.values()) > f740.READOUT_MATCH:
            msg = f"the 11-level readout differs from the stored forecasts: {differences}"
            raise k740.IsolationError(msg)
    elif command == "prune":
        cmd_prune(f669=f669, args=args)
    elif command == "hidden-compare":
        hidden_compare(f669=f669, args=args)
    elif command == "origin-test":
        # `--months 2026-12` tests the ship origins against `raw_ship`.
        with test_matrices(root=root, month=args.months[0] if len(args.months) == 1 else ""):
            f740.origin_test(f669=f669)
    f740.record_b1_scales(e=e, months=args.months)
    f740.CHECKS["e760"] = {m: scaler_digest_record(e=e, month=m) for m in args.months}
    if args.arm == "RZ":
        f740.CHECKS["cams_zero_calls_by_stage"] = dict(CAMS_CALLS)
        needed = STAGE_OF.get(command, command)
        if command in TRAIN_COMMANDS | {"readout"} and CAMS_CALLS.get(needed, 0) == 0:
            msg = f"arm RZ: the CAMS wrapper did not fire in stage {needed}"
            raise k740.IsolationError(msg)
    f740.CHECKS["cams_finite_values_by_stage_and_fold"] = {
        stage: {m: {"finite": t[0], "values": t[1]} for m, t in by.items()}
        for stage, by in CAMS_FINITE.items()
    }
    f740.CHECKS["seconds"] = round(time.monotonic() - started, 1)
    checks_args = argparse.Namespace(**vars(args))
    if args.repeat:
        checks_args.command = f"{args.command}-repeat"
    f740.write_checks(args=checks_args)
    k740.assert_shared_unchanged(before=before)


def main() -> None:
    """Parse the arguments and run the command under the failure guard."""
    args = parse_args()
    if args.command == "merge":
        phase = f"e760 merge {' '.join(args.months)}"
        raise SystemExit(mine.run_guarded(phase=phase, arm="RG", main=lambda: cmd_merge(args=args)))
    tag = f"{args.command}{' hidden' if args.hidden else ''}{' repeat' if args.repeat else ''}"
    phase = f"e760 {tag} {args.group or ''} {' '.join(args.months)}"
    raise SystemExit(mine.run_guarded(phase=phase, arm=args.arm, main=lambda: run(args=args)))


if __name__ == "__main__":
    main()
