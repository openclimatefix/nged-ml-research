# ruff: noqa: E501
"""Experiment 755: the per-arm fit wrapper of the S-cap arms S1, SP, SV, SL, and SQ (GPU).

Run with `PYTHONPATH` holding every experiment folder (`source ml-experiments/00524*/env.sh`; the
closure needs the folders of experiments 753, 740, 669, 574, 559, 510, and the ones they import)
and with `E00740_ROOT` set to `<755 data>/<ARM>` (`gpu.sh` does both).

Each arm refits experiment 753's arm S from experiment 753's stored pre-trained states, so no arm
pre-trains. This script has its own `run()`, which calls experiment 753's `install_patches` (the
solar columns, the short-wave scale, and the training loop that records `k_g`), then replaces
three things. `finetune_b1_columns` also appends the capacity ratio `r` as the last B1 column
(`e00755_scap_common.ratio_column` on the arm's path, read from `<755 data>/inputs/paths.parquet`;
arm S1 appends 1), `N_B1` is 3 wider than arm R's, and `new_model` builds
`e00755_model.CapSolarLagMdn`. Pre-training is refused: `pretrain-wt` is not a command, and
`pretrain_wt` and `pretrain_b1_columns` raise if anything calls them. The script never calls
experiment 753's `run` or `gate`, which check experiment 753's review markers, and never reads or
writes experiment 753's data folder except to copy from it. It checks the markers of
`e00755_scap_common.MARKERS` instead.

Commands:

- `prepare` (CPU): copy, with a SHA-256 check of every file, experiment 753's arm S inputs
  (`inputs/`, the raw-matrix links), the 120 pre-trained states, the 12 B1 scale files, and
  `inputs/solar_grid.npz` into the arm's folder, and write `checks/prepare_manifest.json`.
- `step2`, `fit`, `assemble`, `readout`: as experiment 740's commands of the same names.
- `r-origin-test` (GPU, as the fold builder uploads a table): experiment 740's origin test, then
  on every training and test row of the months, the `r` the network receives must equal `r`
  recomputed from the path table at the start of the row's origin month, every knot used must
  have been computed from data that ended at least the path's margin before the knot, and `r`
  must be exactly 1 on every test row, whose last three columns must be `GHI_cs`, `g_cs`, and `r`.
- `kg-log` (CPU): every saved network's `k_g`, from experiment 753's reader.

Usage: python e00755_fit.py COMMAND --arm {S1,SP,SV,SL,SQ} [--months ...] [--seeds 0 1] [--smoke]
    [--rows {test|validation}] [--device cuda]
"""

import argparse
import json
import math
import os
import shutil
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00740_fit as f740  # ty: ignore[unresolved-import]
import e00753_columns as columns  # ty: ignore[unresolved-import]
import e00753_fit as f753  # ty: ignore[unresolved-import]
import e00755_common as common
import e00755_scap_common as mine
import numpy as np

COMMANDS: Final[tuple[str, ...]] = (
    "prepare",
    "step2",
    "fit",
    "assemble",
    "readout",
    "r-origin-test",
    "kg-log",
)
GPU_COMMANDS: Final[frozenset[str]] = frozenset({"step2", "fit", "readout", "r-origin-test"})
FIT_COMMANDS: Final[frozenset[str]] = frozenset(
    {"step2", "fit", "assemble", "readout", "r-origin-test", "kg-log"}
)
"""Commands that read the prepared arm and need the review markers of a fit phase."""
REFUSED_COMMANDS: Final[frozenset[str]] = frozenset({"pretrain-wt", "pretrain"})
N_RATIO_B1: Final[int] = 1
R_LOG: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
"""Every call of the patched `finetune_b1_columns`: the month, the rows' primaries, their origin
indices, and `r`."""


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    if len(sys.argv) > 1 and sys.argv[1] in REFUSED_COMMANDS:
        msg = "experiment 755 reuses experiment 753's pre-trained states and never pre-trains"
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
    if args.months is None:
        args.months = [k740.SMOKE_MONTH] if args.smoke else list(mine.MONTHS)
    if not set(args.months) <= set(mine.MONTHS):
        parser.error(f"unknown months {args.months}")
    args.hidden, args.variants = False, ["base"]
    return args


# --- review gates --------------------------------------------------------------------------------


def required_markers(*, args: argparse.Namespace) -> tuple[mine.MarkerType, ...]:
    """Return the review markers a command needs.

    A smoke run and `prepare` need the code review. Arm S1's fit phases need the smoke review.
    Every S-cap arm's fit phases also need the frozen paths and the second review.
    """
    if args.smoke or args.command == "prepare":
        return ("code_review",)
    if args.arm == "S1":
        return ("smoke_review",)
    return ("smoke_review", "paths_frozen", "second_review")


def gate(*, args: argparse.Namespace) -> None:
    """Apply the review gate of the command with experiment 755's markers.

    Args:
        args: The parsed command line; `smoke` selects a smoke run.

    Raises:
        IsolationError: If a smoke run would write outside the repository's scratch folder or into
            the experiment's data folder.
        GateError: If a required marker is missing or stale.
    """
    root = mine.top_root()
    if args.smoke:
        scratch = mine.CODE_DIR.parents[1] / ".claude" / "scratch"
        if not root.is_relative_to(scratch) or root == mine.DATA_DIR.resolve():
            msg = "a smoke run writes under the repository's .claude/scratch; set E755_ROOT there"
            raise k740.IsolationError(msg)
    for marker in required_markers(args=args):
        mine.require_marker(marker=marker, script=Path(sys.argv[0]).name)
        print(f"review marker {marker} found", flush=True)


# --- the prepared arm ----------------------------------------------------------------------------


def arm_root_r(*, arm: str) -> Path:
    """Return the folder that experiment 740 calls `arm_root("R")` for an S-cap arm."""
    return mine.arm_dir(arm=arm) / "arm_R"


def copy_verified(*, source: Path, target: Path, manifest: dict[str, str], key: str) -> None:
    """Copy a file or recreate a link, skipping a file that is already identical, and record it.

    Args:
        source: The file or link to copy.
        target: Where the copy goes.
        manifest: The map from key to SHA-256 (or `link:<destination>`) that this call extends.
        key: The manifest key under which the copy is recorded.

    Raises:
        IsolationError: If the copy's SHA-256 differs from the source's.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    if source.is_symlink():
        link = source.readlink()
        if target.is_symlink() or target.exists():
            if not (target.is_symlink() and target.readlink() == link):
                target.unlink()
                target.symlink_to(link)
        else:
            target.symlink_to(link)
        manifest[key] = f"link:{link}"
        return
    expected = mine.sha256_of(path=source)
    if not (target.exists() and mine.sha256_of(path=target) == expected):
        temporary = target.with_suffix(target.suffix + ".tmp")
        shutil.copy2(source, temporary)
        temporary.replace(target)
    if mine.sha256_of(path=target) != expected:
        msg = f"the copy {target} differs from {source}"
        raise k740.IsolationError(msg)
    manifest[key] = expected


def copy_tree_verified(*, source: Path, target: Path, manifest: dict[str, str], prefix: str) -> int:
    """Copy every file and link under `source` into `target`; return the number copied."""
    count = 0
    for path in sorted(source.rglob("*")):
        if path.is_dir() and not path.is_symlink():
            continue
        relative = path.relative_to(source)
        copy_verified(
            source=path, target=target / relative, manifest=manifest, key=f"{prefix}/{relative}"
        )
        count += 1
    return count


def prepare(*, args: argparse.Namespace) -> None:
    """Copy experiment 753's arm S inputs and pre-trained states into the arm's folder.

    The pre-trained states, the B1 scale files, and the solar grid are the ones every S-cap arm
    starts from; the copies are hash-checked against experiment 753's files and the manifest is
    written under the arm's `checks/`.

    Args:
        args: The parsed command line; `arm` names the arm whose folder is filled.

    Raises:
        IsolationError: If a source file is missing or a copy differs from its source.
    """
    states = sorted(mine.E753_S_PRETRAINED.glob("*.pt"))
    expected = len(mine.MONTHS) * len(mine.SEEDS)
    if len(states) != expected:
        msg = f"{mine.E753_S_PRETRAINED} holds {len(states)} states, not {expected}"
        raise k740.IsolationError(msg)
    work_source, work_target = mine.E753_S_WORK, mine.work_dir(arm=args.arm)
    root_source, root_target = mine.E753_S_ROOT, arm_root_r(arm=args.arm)
    manifest: dict[str, str] = {}
    counts = {
        "inputs": copy_tree_verified(
            source=root_source / "inputs",
            target=root_target / "inputs",
            manifest=manifest,
            prefix="inputs",
        )
    }
    for name in ("raw", "raw_pretrain", f"pretrained_{mine.TAG}"):
        counts[name] = copy_tree_verified(
            source=work_source / name, target=work_target / name, manifest=manifest, prefix=name
        )
    counts["stats/B1"] = copy_tree_verified(
        source=mine.E753_S_STATS,
        target=work_target / "stats" / "B1",
        manifest=manifest,
        prefix="stats/B1",
    )
    grid_target = mine.inputs_dir() / "solar_grid.npz"
    copy_verified(
        source=mine.E753_SOLAR_GRID, target=grid_target, manifest=manifest, key="solar_grid.npz"
    )
    body = {
        "arm": args.arm,
        "source": str(mine.E753_S_ROOT),
        "written_utc": datetime.now(tz=UTC).isoformat(),
        "counts": counts,
        "sha256": manifest,
    }
    target = mine.arm_dir(arm=args.arm) / "checks" / "prepare_manifest.json"
    common.write_text_atomic(target=target, text=json.dumps(body, indent=1))
    print(f"arm {args.arm}: prepared {counts}; wrote {target}", flush=True)


def verify_prepared(*, args: argparse.Namespace) -> dict[str, int]:
    """Check that the arm's pre-trained states, B1 scales, observed power, and solar grid are experiment 753's.

    Args:
        args: The parsed command line, whose months and seeds name the states to check.

    Returns:
        The number of files hashed per kind.

    Raises:
        IsolationError: If a file is missing or its SHA-256 differs from experiment 753's file.
    """
    work = mine.work_dir(arm=args.arm)
    pairs: list[tuple[Path, Path]] = [
        (
            mine.E753_S_PRETRAINED / f"{month}_s{seed}.pt",
            work / f"pretrained_{mine.TAG}" / f"{month}_s{seed}.pt",
        )
        for month in args.months
        for seed in args.seeds
    ]
    states = len(pairs)
    pairs += [
        (mine.E753_S_STATS / f"{month}.npz", work / "stats" / "B1" / f"{month}.npz")
        for month in args.months
    ]
    pairs.append((mine.E753_SOLAR_GRID, mine.inputs_dir() / "solar_grid.npz"))
    pairs.append(
        (
            mine.E753_S_ROOT / "inputs" / "observed.parquet",
            arm_root_r(arm=args.arm) / "inputs" / "observed.parquet",
        )
    )
    for source, copy in pairs:
        if not copy.exists() or mine.sha256_of(path=copy) != mine.sha256_of(path=source):
            msg = f"{copy} is missing or differs from experiment 753's {source}; run `prepare`"
            raise k740.IsolationError(msg)
    print(f"arm {args.arm}: {len(pairs)} prepared files match experiment 753's", flush=True)
    return {"states": states, "stats": len(args.months), "other": 2}


# --- the ratio patch -----------------------------------------------------------------------------


def refuse_pretraining(*_args: object, **_kwargs: object) -> None:
    """Raise: experiment 755 never pre-trains."""
    msg = "experiment 755 reuses experiment 753's pre-trained states and never pre-trains"
    raise k740.IsolationError(msg)


def install_ratio_patch(*, e: ModuleType, args: argparse.Namespace) -> None:
    """Install experiment 753's solar patches, then the capacity ratio on experiment 574's module `e`.

    Args:
        e: Experiment 574's fit module, imported through experiment 669's closure.
        args: The parsed command line.

    Raises:
        NanLossError: Later, from the patched training loop, if a fit's loss is not finite.
    """
    import e00755_model as net

    solar_args = argparse.Namespace(arm=mine.SOLAR_ARM_753, command=args.command)
    f753.install_patches(e=e, args=solar_args)
    base = int(f753.BASE["n_b1"])
    path = mine.PATH_OF_ARM[args.arm]
    mine.assert_paths_frozen_match(arm=args.arm)
    paths = mine.load_paths_by_primary(name=path) if path is not None else None
    solar_columns = e.finetune_b1_columns

    def finetune_b1_columns(
        *, month: str, primary: np.ndarray, origin_idx: np.ndarray, target_idx: np.ndarray
    ) -> np.ndarray:
        """Return arm S's B1 columns plus `r`, the capacity ratio at the row's origin month.

        `r` uses the path of each row's own network primary.
        """
        left = solar_columns(
            month=month, primary=primary, origin_idx=origin_idx, target_idx=target_idx
        )
        if paths is None:
            ratio = np.ones(len(origin_idx), dtype=np.float32)
        else:
            refit_us = int(e.c.us(t=e.c.month_start(month=month)))
            ratio = mine.ratio_column(
                paths=paths, primary=primary, origin_idx=origin_idx, refit_us=refit_us
            )
        R_LOG.append(
            (month, np.array(primary, copy=True), np.array(origin_idx, copy=True), ratio.copy())
        )
        return np.concatenate([left, ratio[:, None]], axis=1)

    e.finetune_b1_columns = finetune_b1_columns  # ty: ignore[unresolved-attribute]
    e.pretrain_b1_columns = refuse_pretraining  # ty: ignore[unresolved-attribute]
    e.pretrain_wt = refuse_pretraining  # ty: ignore[unresolved-attribute]
    e.N_B1 = base + 2 + N_RATIO_B1  # ty: ignore[unresolved-attribute]

    def new_model(*, n_primaries: int, stage: str = "ft") -> Any:
        """Return an untrained S-cap network with the expected-input table."""
        mean, std = f753.CTX753["sw_scale"]
        model = net.CapSolarLagMdn(
            n_primaries=n_primaries,
            stage=stage,
            n_knots=e.KNOTS,
            base_n_b1=base,
            variant="solar",
            sw_col=f753.BASE["sw_col"],
            sw_mean=mean,
            sw_std=std,
            zero_solar=False,
        )
        model.table = e.CTX.get(f"table_{stage}")
        return model

    e.new_model = new_model  # ty: ignore[unresolved-attribute]
    trainer = e.train

    def train(**kwargs: Any) -> tuple[int, float]:
        """Train as experiment 753's loop does and stop on a non-finite loss."""
        try:
            epochs, best = trainer(**kwargs)
        except AssertionError as error:
            msg = "no epoch had a finite validation loss"
            raise mine.NanLossError(msg) from error
        if not math.isfinite(best):
            msg = f"the best validation loss is {best}"
            raise mine.NanLossError(msg)
        return epochs, best

    e.train = train  # ty: ignore[unresolved-attribute]


def r_origin_test(*, f669: ModuleType, args: argparse.Namespace) -> None:
    """Run experiment 740's origin test, then assert the origin-time rules of the ratio column.

    For every month, the rows the fold builder gives the fine-tuning and test sets are checked
    against an independent recomputation of `r` from the path table at the start of each row's
    origin month. Every test row has `r` exactly 1, and its last three columns are `GHI_cs`,
    `g_cs`, and `r`.

    Args:
        f669: Experiment 669's fold module, installed for the arm.
        args: The parsed command line.

    Raises:
        IsolationError: If a row's `r` differs from the recomputation, a test row's `r` is not 1,
            the trailing columns are wrong, or a knot's window ended too late.
    """
    f740.origin_test(f669=f669)
    e = f669.e
    path = mine.PATH_OF_ARM[args.arm]
    mine.assert_paths_frozen_match(arm=args.arm)
    paths = mine.load_paths_by_primary(name=path) if path is not None else None
    window_ends = mine.load_window_ends_by_primary(name=path) if path is not None else None
    margin_us = int(mine.LEAKAGE_MARGIN_HOURS[path] * 3_600_000_000) if path is not None else 0
    legality = mine.assert_path_origin_legal(name=path) if path is not None else {"knots": 0}
    clean = e.c.clean_stack()
    report: dict[str, Any] = {"path": path, "legality": legality}
    for month in args.months:
        refit_us = int(e.c.us(t=e.c.month_start(month=month)))
        R_LOG.clear()
        mr = e.k.build_month(month=month, clean=clean)
        train_calls = list(R_LOG)
        R_LOG.clear()
        test = e.data.build_test(month=month, standardiser=mr.base.standardiser)
        test_calls = list(R_LOG)
        rows = {"train": 0, "test": 0}
        for kind, calls in (("train", train_calls), ("test", test_calls)):
            for _month, primary, origin_idx, ratio in calls:
                expected = _independent_ratio(
                    paths=paths, primary=primary, origin_idx=origin_idx, refit_us=refit_us
                )
                if not np.array_equal(ratio, expected):
                    msg = f"{month}: {kind} rows' r differs from the recomputation"
                    raise k740.IsolationError(msg)
                if window_ends is not None:
                    _assert_knot_windows_end_early(
                        window_ends=window_ends,
                        margin_us=margin_us,
                        primary=primary,
                        origin_idx=origin_idx,
                        label=f"{month} {kind}",
                    )
                if kind == "test" and not (ratio == 1.0).all():
                    msg = f"{month}: a test row's r is not exactly 1"
                    raise k740.IsolationError(msg)
                rows[kind] += len(ratio)
        if not rows["test"] or not rows["train"]:
            msg = f"{month}: the fold builder did not call the ratio patch for both row sets"
            raise k740.IsolationError(msg)
        width = test.x.shape[1]
        if not (test.x[:, width - 1] == 1.0).all():
            msg = f"{month}: the last test column is not r == 1"
            raise k740.IsolationError(msg)
        appended = test.x[:, width - 3 : width - 1]
        grid_columns = columns.solar_columns(primary=test.primary, target_idx=test.target_idx)
        if not np.array_equal(appended, grid_columns):
            msg = f"{month}: columns -3 and -2 of the test rows differ from the solar grid"
            raise k740.IsolationError(msg)
        spread = float(np.ptp(train_calls[0][3])) if train_calls else 0.0
        report[month] = {**rows, "train_r_range": spread}
        print(f"r origin test {month}: {report[month]}", flush=True)
        del mr, test
        import torch  # ty: ignore[unresolved-import]

        torch.cuda.empty_cache()
    f740.CHECKS["r_origin_test"] = report


def _assert_knot_windows_end_early(
    *,
    window_ends: list[tuple[np.ndarray, np.ndarray]],
    margin_us: int,
    primary: np.ndarray,
    origin_idx: np.ndarray,
    label: str,
) -> None:
    """Assert, per row, that the knot of the row's origin month read data from before the origin.

    The knot used is the latest one at or before the start of the origin's month, and its
    `window_end` must be at or before `origin - margin`, on the row's own primary.

    Args:
        window_ends: For each primary, the knot times and the `window_end` of each knot, in
            microseconds.
        margin_us: The margin that a window must end before the origin, in microseconds.
        primary: For each row, the index of the row's primary (0 or 1).
        origin_idx: For each row, the index of the row's origin.
        label: A name for the check, used in the error message.

    Raises:
        IsolationError: If any row's knot window ends too late.
    """
    origin_us = mine.origin_us_of(origin_idx=origin_idx)
    month_us = mine.month_start_us(us=origin_us)
    primary = np.asarray(primary)
    assert set(np.unique(primary).tolist()) <= {0, 1}, "a row's primary is not 0 or 1"
    for index, (knots, ends) in enumerate(window_ends):
        rows = primary == index
        used = mine.capacity_at(knots=knots, values=ends, us=month_us[rows])
        if (used > origin_us[rows] - margin_us).any():
            msg = f"{label}: a row's knot window ends within the margin of its origin"
            raise k740.IsolationError(msg)


def _independent_ratio(
    *,
    paths: list[tuple[np.ndarray, np.ndarray]] | None,
    primary: np.ndarray,
    origin_idx: np.ndarray,
    refit_us: int,
) -> np.ndarray:
    """Recompute `r` with a loop over rows, sharing no code with `ratio_column`."""
    if paths is None:
        return np.ones(len(origin_idx), dtype=np.float32)
    out = np.empty(len(origin_idx), dtype=np.float32)

    def held(*, which: int, us: int) -> float:
        knots, values = paths[which]
        chosen = values[0]
        for knot, value in zip(knots, values, strict=True):
            if int(knot) <= us:
                chosen = value
        return float(chosen)

    for i, idx in enumerate(origin_idx):
        origin = datetime.fromtimestamp((mine.GRID_START_US + int(idx) * mine.STEP_US) / 1e6, UTC)
        month_start = origin.replace(day=1, hour=0, minute=0, second=0, microsecond=0)
        which = int(primary[i])
        out[i] = held(which=which, us=int(month_start.timestamp() * 1_000_000)) / held(
            which=which, us=refit_us
        )
    return out


# --- the command ---------------------------------------------------------------------------------


def run(*, args: argparse.Namespace) -> None:  # noqa: PLR0915 - one branch per command
    """Gate the command, install the arm, patch experiment 574, and run the command."""
    if args.command in REFUSED_COMMANDS:
        msg = "experiment 755 never pre-trains"
        raise k740.IsolationError(msg)
    gate(args=args)
    mine.bind_753_root()
    f740.STATE["smoke"] = args.smoke
    if args.command == "prepare":
        prepare(args=args)
        return
    if os.environ.get("E00669_HIDE", "0") == "1":
        msg = "E00669_HIDE=1 is set outside experiment 740's hidden run"
        raise k740.IsolationError(msg)
    os.environ["E00669_HIDE"] = "0"
    if Path(os.environ.get("E00740_ROOT", "")).resolve() != mine.arm_dir(arm=args.arm).resolve():
        msg = f"E00740_ROOT must be {mine.arm_dir(arm=args.arm)}"
        raise k740.IsolationError(msg)
    verified = verify_prepared(args=args)
    if args.command == "kg-log":
        f753.kg_log(args=args)
        return
    k740.install_arm(arm="R")
    before = k740.shared_listing()
    started = time.monotonic()
    f669 = f740.load_closure(args=args)
    e = f669.e
    e.W560 = k740.arm_root(arm="R") / "inputs" / "w560"
    f740.STATE["history"] = Path(f669.W) / "loss_history"
    f740.STATE["stage"] = f740.STAGE_OF.get(args.command, args.command)
    f740.install_build_month_recorder(e=e, arm="R")
    install_ratio_patch(e=e, args=args)
    f740.check_isolation(f669=f669, arm="R", hidden=False)
    clean = e.c.clean_stack()
    k740.assert_d1_sign(arm="R", d1_mean=float(np.nanmean(clean[0])), what="clean_stack() row")
    del clean
    command = args.command
    if command == "step2":
        e.step2(months=args.months, seeds=args.seeds, device=args.device)
    elif command == "fit":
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
    elif command == "r-origin-test":
        r_origin_test(f669=f669, args=args)
    f740.record_b1_scales(e=e, months=args.months)
    f740.CHECKS["fit_checks_of_e00574"] = {a: v for a, v in e.CHECK.items() if a != "months"}
    f740.CHECKS["prepared_files_checked"] = verified
    f740.CHECKS["seconds"] = round(time.monotonic() - started, 1)
    f740.write_checks(args=args)
    k740.assert_shared_unchanged(before=before)


def main() -> None:
    """Parse the arguments and run the command under experiment 740's failure guard.

    A non-finite loss writes a failure record and exits with `NAN_LOSS_EXIT`, which differs from
    the launcher's busy-GPU code.
    """
    args = parse_args()
    phase = f"fit {args.command} {args.arm} {' '.join(args.months)}"

    def work() -> None:
        try:
            run(args=args)
        except mine.NanLossError as error:
            record = k740.write_failure_record(
                folder=k740.experiment_root() / "logs", phase=phase, arm=args.arm, error=error
            )
            print(f"NAN LOSS: {phase}; record {record}", file=sys.stderr, flush=True)
            raise SystemExit(mine.NAN_LOSS_EXIT) from error

    raise SystemExit(k740.run_guarded(phase=phase, arm=args.arm, main=work))


if __name__ == "__main__":
    main()
