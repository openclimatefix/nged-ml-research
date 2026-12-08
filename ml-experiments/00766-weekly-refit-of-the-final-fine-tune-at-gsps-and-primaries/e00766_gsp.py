# ruff: noqa: E501
"""Experiment 766: weekly stage-3 refits of arm R at the grid supply points (GPU, plus CPU commands).

The process runs experiment 760's reviewed set-up (`e00760_fit`) over experiment 669's import
closure with 766's root, then installs the weekly cut-off schedule (`e00766_weekly`). Experiment
760's `gate` and `run` functions are not called, because their root rule names 760's data folder.
Experiment 760's folder is imported read-only from the commit that `e00766_common` pins.

Order inside `setup` (the order of experiment 760's `run`, which each step needs):
`e00633_common.GRID_END`, `install_arm`, `patch_e669_common`, links of the stored states and the
test matrices, `load_closure`, `patch_inputs`, the recording training loop, the recorders, the weekly
cut-offs, the embargo recorder, the step-2 seed map, and `check_isolation`.

Arms: `W` fits stage 3 at days 7, 14, 21, and 28 on the rows available at each cut-off; `P` (the
placebo) fits the same weeks on the day-0 rows with a new training seed. Day 0 is the stored control
fit of experiment 760 and is never refitted outside the reproduction gate.

Commands:

- `import-check` (CPU): runs `setup` on one fold and prints the isolation result;
- `fit` (GPU): the weekly fits of the fold(s), one file per fit under `models/` and `logs/`;
- `readout` (GPU): the 13-level forecasts of windows 1 to 4 under `seed_preds13_weeks/`;
- `assemble` (CPU): window 0 of the stored control plus the weekly windows, under `seed_preds13_weekly/`;
- `origin-test` (CPU): experiment 740's origin-time weather test on the fold's test rows;
- `gate-fit`, `gate-readout` (GPU): the fits and read-outs of the reproduction gate (`--gate l5`) and
  of the hidden-power gate (`--gate l4_real`, `l4_hidden`, `l4_repeat`), under `gsp/gate/<name>/`.
  `e00766_gate.py` compares them.

Usage: python e00766_gsp.py COMMAND [--arm {W|P}] [--gate NAME] [--months ...] [--seeds ...]
    [--smoke] [--rows {test|validation}]

Exit codes: see `e00766_common`.
"""

import argparse
import itertools
import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import e00766_common as mine
import e00766_weekly as weekly
import numpy as np

COMMANDS: Final[tuple[str, ...]] = (
    "import-check", "fit", "readout", "assemble", "origin-test", "gate-fit", "gate-readout",
)  # fmt: skip
GPU_COMMANDS: Final[frozenset[str]] = frozenset({"fit", "readout", "gate-fit", "gate-readout"})
GATES: Final[tuple[str, ...]] = ("l5", "l4_real", "l4_hidden", "l4_repeat")
MARKER_OF: Final[dict[str, mine.MarkerType]] = {
    "import-check": "code_review", "fit": "gate_review", "readout": "gate_review",
    "assemble": "gate_review", "origin-test": "gate_review", "gate-fit": "smoke_review",
    "gate-readout": "smoke_review",
}  # fmt: skip
GATE_FILES: Final[tuple[str, ...]] = ("gate_l5_gsp.json", "gate_l4_gsp.json")
"""The gate records that a counted `fit` needs to exist and to say `passed: true`."""
TAG: Final[str] = mine.GSP_TAG
GROUP: Final[str] = mine.GSP_GROUP
STATES_LINKED: Final[tuple[str, ...]] = ("stats", "step2")


@dataclass
class Setup:
    """What `setup` returns: the closure's module, the pieces of experiment 760 and 740, the root."""

    f669: Any
    e: Any
    f760: Any
    f740: Any
    k740: Any
    root: Path
    work: Path
    before: dict[str, tuple[int, int]]


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line and apply the fold rules of the experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--arm", choices=("W", "P"), default="W")
    parser.add_argument("--gate", choices=GATES, default=None)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.command.startswith("gate-") != (args.gate is not None):
        parser.error("--gate is required for the gate commands and only for them")
    if args.months is None:
        args.months = (
            [mine.GSP_SMOKE_FOLD]
            if args.smoke
            else list(mine.GSP_L5_FOLDS if args.gate == "l5" else
                      [mine.L4_GSP_FOLD] if args.gate else mine.GSP_DEV_FOLDS)
        )  # fmt: skip
    if args.seeds is None:
        args.seeds = list(
            mine.GSP_SMOKE_SEEDS if args.smoke
            else mine.GSP_L5_SEEDS if args.gate == "l5"
            else [mine.L4_GSP_SEED] if args.gate
            else mine.GSP_SEEDS
        )  # fmt: skip
    if not set(args.months) <= set(mine.GSP_FOLDS):
        parser.error(f"unknown months {args.months}")
    if args.rows == "validation" and not args.smoke:
        parser.error("validation rows are for the smoke run only")
    if args.command in {"readout", "gate-readout"} and args.arm == "P" and args.gate:
        parser.error("the gates run arm W")
    args.group = None
    args.hidden = False
    args.repeat = False
    args.variants = ["base"]
    return args


def run_root(*, args: argparse.Namespace) -> Path:
    """Return the `E760_ROOT` of a run: the arm's folder, or the gate's own folder."""
    if args.gate:
        return mine.gsp_root(arm="W", gate=True) / args.gate
    return mine.gsp_root(arm=args.arm)


def f760_args(*, args: argparse.Namespace) -> argparse.Namespace:
    """Return a copy of `args` for experiment 760's functions, which always run its arm `R`.

    `f760.run_root` puts the closure under `<E760_ROOT>/arm_<args.arm>`. This experiment's arms
    are `W` and `P`, so without the copy the closure would sit in `arm_W/arm_W`.
    """
    copy = argparse.Namespace(**vars(args))
    copy.arm = "R"
    return copy


def work_dir(*, args: argparse.Namespace) -> Path:
    """Return the closure's work folder of a run (experiment 669's layout under `arm_R`)."""
    return mine.gsp_work_dir(arm=args.arm, gate=args.gate)


def gate(*, args: argparse.Namespace) -> None:
    """Apply the root rules, the dependency pins, the review marker, and the gate records."""
    root = mine.experiment_root()
    if args.smoke:
        if mine.under_data_dir(path=root) or not root.is_relative_to(mine.REPO_DIR):
            msg = "a smoke run writes under the repository's .claude/scratch; set E766_ROOT there"
            raise mine.IsolationError(msg)
    elif root.resolve() != mine.DATA_DIR.resolve() and args.command != "import-check":
        msg = f"a real run writes into {mine.DATA_DIR}, not {root}"
        raise mine.IsolationError(msg)
    if args.command == "import-check" and mine.under_data_dir(path=root):
        msg = "import-check makes links under the run's root; set E766_ROOT to a scratch path"
        raise mine.GateFailedError(msg)
    marker = "code_review" if args.smoke else MARKER_OF[args.command]
    mine.require_marker(marker=marker, script="e766/e00766_gsp.py")
    if args.command in GPU_COMMANDS:
        mine.require_gpu_budget(log=mine.time_log_path())
    if args.command in {"fit", "readout", "assemble"} and not args.smoke:
        missing = [n for n in GATE_FILES if not _gate_passed(path=root / "checks" / n)]
        if missing:
            msg = f"the gates {missing} have not passed; run `e00766_gate.py` first"
            raise mine.GateFailedError(msg)


def _gate_passed(*, path: Path) -> bool:
    """Return True when a gate record exists and says it passed."""
    return path.exists() and bool(json.loads(path.read_text()).get("passed"))


# --- set-up -------------------------------------------------------------------------------------


def link_states(*, f760: Any, args: argparse.Namespace) -> None:
    """Link the control's stored B1 scales and stage-2 networks into the run's work folder.

    Experiment 574's `stats_file` and `step2_file` then find them unchanged. The links point at
    files that nothing here writes, and only files are linked, never a folder a writer writes into
    (the folder of saved networks is this run's own). The hidden-power run links the cache of the
    expected-weather table that the matching real run built.
    """
    work = work_dir(args=args)
    control = mine.E760_CONTROL_WORK
    for month in args.months:
        f760.link(
            source=control / "stats" / "B1" / f"{month}.npz",
            target=work / "stats" / "B1" / f"{month}.npz",
        )
        for seed in args.seeds:
            name = f"{month}_s{mine.control_seed(seed=seed)}.pt"
            f760.link(source=control / "step2" / TAG / name, target=work / "step2" / TAG / name)
    f760.link(source=control / "raw_pretrain", target=work / "raw_pretrain")
    if args.gate == "l4_hidden":
        real = mine.gsp_root(arm="W", gate=True) / "l4_real" / "arm_R" / "inputs" / "w560"
        if not real.exists():
            msg = f"the hidden-power run reads the cache of the real run; {real} is missing"
            raise mine.ControlMissingError(msg)
        f760.link(source=real, target=run_root(args=args) / "arm_R" / "inputs" / "w560")


def hide_from_cut(*, e: Any, month: str, day: int) -> None:
    """Hide every cleaned reading from the cut-off at `day` minus 3 hours on, as experiment 740 does.

    The reading at exactly the cut-off minus 3.5 hours stays visible, so the hidden-power gate
    tests the 3.5-hour claim. `readout` runs without this patch, on the real readings.
    """
    c = e.c
    cut = next(
        x for x in mine.weekly_cutoffs(month=month) if mine.day_of(month=month, cut=x) == day
    )
    index = int((c.us(t=cut) - c.prep422.GRID_START_US) // c.prep422.STEP_US)
    original = c.clean_stack

    def clean_stack() -> np.ndarray:
        """Return experiment 669's power stack with the readings from the cut-off minus 3 hours hidden."""
        stack = original().copy()
        stack[:, index - 6 :] = np.nan
        return stack

    c.clean_stack = clean_stack
    print(
        f"hidden run: power from grid index {index - 6} (day {day} minus 3 hours) on is NaN",
        flush=True,
    )


def setup(*, args: argparse.Namespace, hide_day: int | None = None) -> Setup:
    """Install the arm, import the closure, patch it, and install the weekly cut-offs."""
    import e00633_common as k633  # ty: ignore[unresolved-import]
    import e00740_common as k740  # ty: ignore[unresolved-import]
    import e00740_fit as f740  # ty: ignore[unresolved-import]
    import e00760_common as m760  # ty: ignore[unresolved-import]
    import e00760_fit as f760  # ty: ignore[unresolved-import]

    mine.require_dependencies()
    args760 = f760_args(args=args)
    f760.require_inputs(args=args760)
    f760.cap_gpu_memory(device=args.device)
    f740.STATE["smoke"] = args.smoke
    root = f760.run_root(args=args760)
    k633.GRID_END = m760.GRID_END  # ty: ignore[invalid-assignment]  # before install_arm's redirect
    k740.observed_path = lambda *, arm: m760.INPUTS / "observed.parquet"  # ty: ignore[invalid-assignment]
    k740.install_arm(arm="R", e00669_root=root)
    before = k740.shared_listing()
    f760.patch_e669_common(args=args760)
    link_states(f760=f760, args=args)
    f760.link_test_rows(root=root)
    f669 = f760.load_closure(args=args760)
    e = f669.e
    f760.patch_inputs(e=e, args=args760)
    e.train = f740.recording_train
    f740.STATE["history"] = Path(f669.W) / "loss_history"
    f740.STATE["stage"] = "finetune"
    f760.install_recorder(e=e, args=args760)
    f760.record_cams_finite(e=e)
    f760.install_fine_tune_log(e=e)
    weekly.install_weekly_cutoffs(e=e)
    weekly.install_embargo_recorder(e=e, embargo_days=mine.GSP_EMBARGO_DAYS)
    weekly.install_step2_seed_map(e=e)
    if hide_day is not None:
        hide_from_cut(e=e, month=args.months[0], day=hide_day)
    f760.check_isolation(f669=f669, args=args760)
    check_weekly(e=e, args=args)
    clean = e.c.clean_stack()
    k740.assert_d1_sign(arm="R", d1_mean=float(np.nanmean(clean[0])), what="clean_stack() row")
    del clean
    return Setup(
        f669=f669, e=e, f760=f760, f740=f740, k740=k740, root=root, work=Path(f669.W), before=before
    )


def check_weekly(*, e: Any, args: argparse.Namespace) -> None:
    """Raise unless the weekly schedule and the isolation of the writes hold after the patches."""
    for month in args.months:
        cuts = e.k.cutoffs(month=month, cadence=e.CADENCE)
        if cuts != mine.weekly_cutoffs(month=month) or e.cutoffs is not e.k.cutoffs:
            msg = f"{month}: the weekly cut-offs are not installed ({cuts})"
            raise mine.IsolationError(msg)
        windows = [e.k.window_of(month=month, cadence=e.CADENCE, index=i) for i in range(len(cuts))]
        tiled = all(a[1] == b[0] for a, b in itertools.pairwise(windows))
        if not tiled or windows[-1][1] != e.c.us(t=mine.month_stop(month=month)):
            msg = f"{month}: the weekly windows do not tile the month"
            raise mine.IsolationError(msg)
    mine.assert_writable(path=Path(e.W))
    mine.assert_writable(path=Path(e.model_file(tag=TAG, month=args.months[0], day=7, seed=0)))


# --- commands -----------------------------------------------------------------------------------


def cmd_fit(*, s: Setup, args: argparse.Namespace) -> None:
    """Fit stage 3 at the weekly cut-offs of each fold and write the fold's timing record."""
    f740 = s.f740

    def before_fit(*, month: str, day: int, seed: int) -> None:
        """Name the loss-history file of the fit after its day (experiment 740's recording loop)."""
        _ = seed
        f740.STATE["month"] = f"{month}_d{day}"

    only = [mine.L4_DAY] if args.gate and args.gate.startswith("l4") else None
    if args.smoke and args.arm == "P" and not args.gate:
        only = [mine.GSP_SMOKE_P_DAY]
    for month in args.months:
        started = datetime.now(tz=UTC)
        record = weekly.fit_month(
            e=s.e, month=month, seeds=args.seeds, arm=args.arm, device=args.device,
            include_day0=args.gate == "l5", only_days=only, before_fit=before_fit,
        )  # fmt: skip
        record["device"] = args.device
        record["start"] = started.isoformat()
        record["end"] = datetime.now(tz=UTC).isoformat()
        name = f"timing_gsp_{args.gate or args.arm}_{month}.json"
        mine.atomic_json(obj=record, path=mine.experiment_root() / "logs" / name)


def cmd_readout(*, s: Setup, args: argparse.Namespace) -> None:
    """Read the weekly networks out at 13 levels on the rows of windows 1 to 4 (gates: one window)."""
    suffix = "_val" if args.rows == "validation" else ""
    out = s.work / f"seed_preds13_weeks{suffix}" / TAG
    for month in args.months:
        n = len(mine.weekly_cutoffs(month=month))
        if args.gate == "l5":
            windows = [0]
        elif args.gate:
            windows = [mine.L4_DAY // 7]
        else:
            windows = list(range(1, n))

        def model_file_of(*, day: int, seed: int, month: str = month) -> Path:
            return weekly.model_path(e=s.e, month=month, day=day, seed=seed)

        record = weekly.readout_windows(
            e=s.e, f740=s.f740, month=month, seeds=args.seeds, windows=windows,
            model_file_of=model_file_of, out_dir=out, device=args.device, rows=args.rows,
        )  # fmt: skip
        mine.atomic_json(
            obj=record,
            path=mine.experiment_root()
            / "logs"
            / f"readout_gsp_{args.gate or args.arm}_{month}.json",
        )


def cmd_origin_test(*, s: Setup, args: argparse.Namespace) -> None:
    """Run experiment 740's origin-time weather test on the fold's test rows (look-ahead rule L3)."""
    month = args.months[0] if len(args.months) == 1 else ""
    try:
        with s.f760.test_matrices(root=Path(os.environ["E00669_ROOT"]), month=month):
            s.f740.origin_test(f669=s.f669)
    except Exception as error:
        record = {"passed": False, "month": month, "error": repr(error)[:500]}
        mine.atomic_json(obj=record, path=origin_record(month=month))
        raise
    mine.atomic_json(obj={"passed": True, "month": month}, path=origin_record(month=month))


def origin_record(*, month: str) -> Path:
    """Return the record that says whether the origin-time weather test passed for a fold."""
    return mine.experiment_root() / "checks" / f"origin_test_gsp_{month}.json"


def cmd_assemble(*, args: argparse.Namespace) -> None:
    """Join the control's window 0 and the weekly windows into one file per fold and seed.

    The assembled file holds the same rows as the control's file, once each. Window 0 is copied
    from the control, so those rows are equal to the control's by construction (checked), and every
    later row carries the day of the fit that forecast it (`fit_day`), checked against the rule that
    the latest cut-off at or before the origin forecasts it (look-ahead rule L2).
    """
    import e00740_common as k740  # ty: ignore[unresolved-import]
    import polars as pl

    work = work_dir(args=args)
    suffix = "_val" if args.rows == "validation" else ""
    keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
    for month in args.months:
        stop0 = mine.weekly_cutoffs(month=month)[1]
        for seed in args.seeds:
            weeks = pl.read_parquet(
                work / f"seed_preds13_weeks{suffix}" / TAG / f"{month}_s{seed}.parquet"
            )
            if args.rows == "validation":
                target = work / "seed_preds13_weekly_val" / TAG / f"{month}_s{seed}.parquet"
                weekly_write(frame=weeks, target=target)
                continue
            control = pl.read_parquet(
                mine.E760_CONTROL_WORK / "seed_preds13" / TAG / f"{month}_s{seed}.parquet"
            ).with_columns(pl.col("time_series_id").cast(pl.Int32))
            first = control.filter(pl.col("power_fcst_init_time") < stop0).with_columns(
                fit_day=pl.lit(0, dtype=pl.Int8)
            )
            later = weeks.with_columns(pl.col("time_series_id").cast(pl.Int32)).select(
                first.columns
            )
            both = pl.concat([first, later]).sort(keys)
            joined = both.join(control.select(keys), on=keys, how="full", coalesce=True)
            if (
                not (both.height == control.height == joined.height)
                or both.select(keys).is_duplicated().any()
            ):
                msg = f"{month} s{seed}: assembled keys differ from the control's ({both.height} vs {control.height})"
                raise mine.GateFailedError(msg)
            same = (
                first.sort(keys)
                .select(*k740.DELIVERY_COLUMNS)
                .equals(
                    control.filter(pl.col("power_fcst_init_time") < stop0)
                    .sort(keys)
                    .select(*k740.DELIVERY_COLUMNS)
                )
            )
            if not same:
                msg = f"{month} s{seed}: window 0 differs from the control"
                raise mine.GateFailedError(msg)
            origins = both["power_fcst_init_time"].to_list()
            problems = mine.forecasting_fit_problems(
                month=month, origins=origins, fit_days=both["fit_day"].to_list()
            )
            if problems:
                msg = f"{month} s{seed}: look-ahead rule L2 broken: {problems[:3]}"
                raise mine.GateFailedError(msg)
            weekly_write(
                frame=both, target=work / "seed_preds13_weekly" / TAG / f"{month}_s{seed}.parquet"
            )
            print(f"assembled {month} s{seed}: {both.height:,} rows", flush=True)


def weekly_write(*, frame: Any, target: Path) -> None:
    """Write a Parquet file atomically under this run's root."""
    mine.assert_writable(path=target)
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    frame.write_parquet(tmp)
    tmp.replace(target)


# --- driver -------------------------------------------------------------------------------------


def run(*, args: argparse.Namespace) -> None:
    """Gate the command, set the process up, and run it."""
    root = run_root(args=args)
    os.environ["E760_ROOT"] = os.environ["E00740_ROOT"] = str(root)
    os.environ["E00669_HIDE"] = "0"
    gate(args=args)
    if args.command == "assemble":
        cmd_assemble(args=args)
        return
    started = time.monotonic()
    hide_day = mine.L4_DAY if args.gate == "l4_hidden" and args.command == "gate-fit" else None
    s = setup(args=args, hide_day=hide_day)
    command = args.command
    if command == "import-check":
        missing = mine.missing_attributes(
            modules={n: sys.modules.get(n) for n in mine.FROM_CLOSURE}, wanted=mine.FROM_CLOSURE
        )
        if missing:
            msg = f"imported attributes are missing: {missing}"
            raise mine.IsolationError(msg)
        print(
            f"import check passed: {len(mine.FROM_CLOSURE)} closure modules, weekly cut-offs installed",
            flush=True,
        )
    elif command in {"fit", "gate-fit"}:
        cmd_fit(s=s, args=args)
    elif command in {"readout", "gate-readout"}:
        cmd_readout(s=s, args=args)
    elif command == "origin-test":
        cmd_origin_test(s=s, args=args)
    s.f740.CHECKS["e766"] = {"seconds": round(time.monotonic() - started, 1), "command": command}
    s.f740.write_checks(args=args)
    s.k740.assert_shared_unchanged(before=s.before)
    print(json.dumps({"command": command, "arm": args.arm, "gate": args.gate}), flush=True)


def main() -> None:
    """Parse the arguments and run the command under the failure guard."""
    args = parse_args()
    phase = f"e766 gsp {args.command} {args.gate or args.arm} {' '.join(args.months)}"
    os.environ.setdefault("E00669_HIDE", "0")
    raise SystemExit(mine.run_guarded(phase=phase, arm=args.arm, main=lambda: run(args=args)))


if __name__ == "__main__":
    main()
