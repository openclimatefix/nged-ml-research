# ruff: noqa: E501
"""Experiment 766: the weekly refit of Primary NN v1's final fine-tune (GPU for fits and read-outs).

Primary NN v1 is experiment 677's step-5 network with the two CAMS columns at zero. Experiment 759's
arm P0 (refits 2024-11, 2024-12, 2025-01, and 2025-03) and experiment 754's arm C (the other refits)
stored its stage-1 and stage-2 networks and its day-0 stage-3 networks. This script runs
experiment 759's own step-5 chain entry point, `e00759_k1.py`, through `runpy`, as
`e00759_run.py` does, with three changes that turn its single monthly stage-3 fit into weekly fits:

1. `e00677_fold.install` forces one cut-off per month, makes the month's extension rows empty, and
   hides the cleaned power from the month's first instant. The wrapper below saves experiment 510's
   original `_extension` and `clean_stack` before that install runs, then puts the weekly cut-offs
   and the original `_extension` back, and hides the cleaned power only from the month's last
   cut-off (every fit then keeps the rows it may use through `select_rows`, which `e00766_gate.py`
   tests as look-ahead rule L4).
2. `e00581_bank.synthetic_clean` draws the synthetic lag-only load-shifts over the first to the
   last target of the rows it is given. The weekly build gives it the extension rows too, which
   would move every event and so change the day-0 fit. The wrapper limits the range to the base
   rows, which are the rows of the monthly build, so day 0 is reproduced. Extension rows whose
   lags fall outside that range carry no synthetic shifts.
3. `e00574_fit.fit_arm` is replaced by the loops of `e00766_weekly.py`: arm W fits at days 7, 14, 21,
   and 28 from the stored stage-2 network, and arm P fits at the same days on the day-0 rows with
   seed plus 1,000 times the week.

The commands are:

- `import-check` (CPU): import the chain, install the patches, and check the imported attributes;
- `fit` (GPU): the weekly stage-3 fits of a refit, under `<run>/arms/k1_5w_sp1/work/{models,logs}`;
- `readout` (GPU): every window of the refit at 13 levels, window 0 from the stored day-0 network,
  into `primary/arm_<X>/readout13/<refit>_s<seed>.parquet`;
- `control13` (GPU): the stored day-0 network read out at 13 levels over the whole month, into
  `primary/control13/`, checked against the stored 11-level forecasts at the 7 levels the two sets share;
- `origin-test` (CPU): every origin of a read-out file is at 09:00 UTC (look-ahead rule L3 for the
  Primaries; experiment 740's test of the ENS run is the grid supply points' version);
- `gate-fit`, `gate-readout` (GPU): the reproduction gate `l5` and the hidden-power gates `l4_real`,
  `l4_hidden`, and `l4_repeat`, under `primary/gate/<name>/<refit>`. `e00766_gate.py` compares them.

Experiments 754 and 759 refuse to import when their data folder is not named for them, so this
script gives them shadow folders `e754` and `e759` under the run's root and links the stored states
read only into the chain folder `<run>/chains/5/<refit>/work`.

Usage: python e00766_primary.py COMMAND --refit M [--arm {W|P}] [--gate NAME] [--seeds ...] [--smoke]

Exit codes: see `e00766_common`.
"""

import argparse
import importlib
import itertools
import json
import os
import runpy
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import e00766_common as mine

COMMANDS: Final[tuple[str, ...]] = (
    "import-check", "fit", "readout", "control13", "origin-test", "gate-fit", "gate-readout",
)  # fmt: skip
GPU_COMMANDS: Final[frozenset[str]] = frozenset(
    {"fit", "readout", "control13", "gate-fit", "gate-readout"}
)
GATES: Final[tuple[str, ...]] = ("l5", "l4_real", "l4_hidden", "l4_repeat")
MARKER_OF: Final[dict[str, mine.MarkerType]] = {
    "import-check": "code_review", "fit": "primary_review", "readout": "primary_review",
    "control13": "smoke_review", "origin-test": "primary_review", "gate-fit": "smoke_review",
    "gate-readout": "smoke_review",
}  # fmt: skip
GATE_FILES: Final[tuple[str, ...]] = ("gate_l5_primary.json", "gate_l4_primary.json")
TAG: Final[str] = mine.PRIMARY_TAG
ARM_NAME: Final[str] = mine.PRIMARY_ARM_NAME
K1_SCRIPT: Final[str] = "e00759_k1.py"
SMOKE_DAY: Final[int] = 7
"""The smoke run fits the Primary cut-off at day 7 only (the plan's smoke run)."""
SHARED_LEVELS: Final[tuple[str, ...]] = ("q01", "q05", "q10", "q50", "q90", "q95", "q99")
"""The levels that the 13 delivery levels and the 11 research levels have in common."""
CONTROL_TOLERANCE: Final[float] = 5e-4
"""The largest difference, in share of capacity, between the stored 11-level forecast and the read-out."""
SAVED: dict[str, Any] = {}
"""The originals that the wrappers replace, for the tests and the gates."""


# --- the command line and the run's folders ----------------------------------------------------


def parse_args(*, argv: list[str] | None = None) -> argparse.Namespace:
    """Parse the command line and apply the refit rules of the experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--arm", choices=("W", "P"), default="W")
    parser.add_argument("--gate", choices=GATES, default=None)
    parser.add_argument("--refit", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args(argv)
    if args.command.startswith("gate-") != (args.gate is not None):
        parser.error("--gate is required for the gate commands and only for them")
    if args.refit is None:
        args.refit = (
            mine.PRIMARY_SMOKE_REFIT if args.smoke
            else mine.PRIMARY_L5_REFIT if args.gate == "l5"
            else mine.L4_PRIMARY_REFIT if args.gate
            else None
        )  # fmt: skip
    if args.refit is None or args.refit not in mine.PRIMARY_ALL_REFITS:
        parser.error(f"--refit must be one of {mine.PRIMARY_ALL_REFITS}")
    if args.seeds is None:
        args.seeds = list(
            (0,) if args.smoke
            else mine.PRIMARY_L5_SEEDS if args.gate == "l5"
            else (0,) if args.gate
            else mine.PRIMARY_SEEDS
        )  # fmt: skip
    if args.gate and args.arm == "P":
        parser.error("the gates run arm W")
    return args


def run_root(*, args: argparse.Namespace) -> Path:
    """Return the run's `E00677_ROOT`: an arm's refit folder, a gate's folder, or the control's."""
    base = mine.experiment_root() / "primary"
    if args.gate:
        return base / "gate" / args.gate / args.refit
    if args.command == "control13":
        return base / "control" / args.refit
    return mine.primary_root(arm=args.arm, refit=args.refit)


def source_arm_dir(*, refit: str) -> Path:
    """Return the stored arm folder that holds a refit's states (read only)."""
    if mine.PRIMARY_SOURCE[refit] == "759":
        return mine.E759_DATA / "arms" / "P0"
    return mine.E754_DATA / "arms" / "C"


def source_work(*, refit: str) -> Path:
    """Return the stored closure work folder (models, logs, forecasts) of a refit."""
    return source_arm_dir(refit=refit) / "arms" / ARM_NAME / "work"


def stored_model(*, refit: str, seed: int) -> Path:
    """Return the stored day-0 stage-3 network of a refit and seed."""
    return source_work(refit=refit) / "models" / TAG / f"{refit}_d0_s{seed}.pt"


def link(*, source: Path, target: Path) -> None:
    """Link `target` to `source` (a file), never replacing a different link."""
    if not source.exists():
        msg = f"the stored file {source} is missing"
        raise mine.ControlMissingError(msg)
    mine.assert_writable(path=target)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or target.exists():
        if target.resolve() != source.resolve():
            msg = f"{target} exists and does not point at {source}"
            raise mine.IsolationError(msg)
        return
    target.symlink_to(source)


def link_chain(*, args: argparse.Namespace, root: Path) -> Path:
    """Link the stored stage-1 weights, stage-2 weights, and B1 statistics into the chain folder."""
    refit = args.refit
    src = source_arm_dir(refit=refit) / "chains" / "5" / refit / "work"
    chain = root / "chains" / "5" / refit / "work"
    link(
        source=src / "stats" / "B1" / f"{refit}.npz", target=chain / "stats" / "B1" / f"{refit}.npz"
    )
    for seed in args.seeds:
        name = f"{refit}_s{mine.control_seed(seed=seed)}.pt"
        link(source=src / "step2" / TAG / name, target=chain / "step2" / TAG / name)
        pre = src / "pretrained_P2" / name
        if pre.exists():
            link(source=pre, target=chain / "pretrained_P2" / name)
    return chain


def set_environment(*, args: argparse.Namespace, root: Path, chain: Path) -> None:
    """Set the environment that experiments 677, 704, 754, and 759 read at import."""
    phase = "train" if args.command in {"fit", "gate-fit", "import-check"} else "predict"
    base = mine.experiment_root()
    env = {
        "E00677_ROOT": str(root), "E00677_SPAN": "1", "E00677_MONTH": args.refit,
        "E00677_PHASE": phase, "CHAIN677": str(chain), "STATS677": str(chain),
        "E00759_ARM": "P0", "E00759_DATA_DIR": str(base / "e759"),
        "E00754_DATA_DIR": str(base / "e754"), "E00704_ARM": "drop",
        "E766_PRIMARY_COMMAND": args.command, "E766_ARM": args.arm,
        "E766_GATE": args.gate or "", "E766_SEEDS": " ".join(map(str, args.seeds)),
        "E766_DEVICE": args.device, "E766_REFIT": args.refit, "E766_SMOKE": "1" if args.smoke else "",
    }  # fmt: skip
    os.environ.update(env)
    for name in ("e759", "e754"):
        (base / name).mkdir(parents=True, exist_ok=True)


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
    mine.require_marker(marker=marker, script="e766/e00766_primary.py")
    if args.command in GPU_COMMANDS:
        mine.require_gpu_budget(log=mine.time_log_path())
    if args.command in {"fit", "readout"} and not args.smoke:
        missing = [n for n in GATE_FILES if not _gate_passed(path=root / "checks" / n)]
        if missing:
            msg = f"the gates {missing} have not passed; run `e00766_gate.py` first"
            raise mine.GateFailedError(msg)


def _gate_passed(*, path: Path) -> bool:
    """Return True when a gate record exists and says it passed."""
    return path.exists() and bool(json.loads(path.read_text()).get("passed"))


# --- the wrappers -------------------------------------------------------------------------------


def hide_from_last_cut(*, e: Any, month: str) -> None:
    """Hide every cleaned reading from the month's last cut-off minus 3 hours on.

    The rows of the fit at cut-off `c` are those that `select_rows` allows at `c`, which is a
    subset of the rows whose targets are visible here. The reading at exactly the last cut-off
    minus 3.5 hours stays visible.
    """
    import numpy as np

    c = e.c
    last = mine.weekly_cutoffs(month=month)[-1]
    index = int((c.us(t=last) - c.prep422.GRID_START_US) // c.prep422.STEP_US)
    original = SAVED["clean_stack"]

    def clean_stack() -> np.ndarray:
        """Return the cleaned power with the readings from the last cut-off minus 3 hours hidden."""
        stack = original().copy()
        stack[:, index - 6 :] = np.nan
        return stack

    c.clean_stack = clean_stack


def install_synthetic_range() -> None:
    """Limit experiment 581's synthetic load-shifts to the range of the base rows.

    `build_month_syn` of experiment 591 calls `synthetic_clean` with the first and last target
    index of every row of the month's build. With the weekly build that range includes the
    extension rows, which moves every event. The wrapper reads the caller's `mr` (the month's
    rows) and passes the range of its first `n_base` rows, as the monthly build does.
    """
    import e00581_bank as bank  # ty: ignore[unresolved-import]

    original = bank.synthetic_clean
    SAVED["synthetic_clean"] = original

    def synthetic_clean(*, clean: Any, first: int, last: int, seed: int) -> Any:
        mr = sys._getframe(1).f_locals.get("mr")
        if mr is not None and hasattr(mr, "n_base"):
            base = mr.target_idx[: mr.n_base]
            first, last = int(base.min()), int(base.max())
        return original(clean=clean, first=first, last=last, seed=seed)

    bank.synthetic_clean = synthetic_clean  # ty: ignore[invalid-assignment]


def install_fold_wrapper() -> None:
    """Wrap `e00677_fold.install` so that the weekly patches follow experiment 677's patches.

    The wrapper saves experiment 510's `_extension` and `clean_stack` before the install runs.
    Everything else is installed in `fit_arm` below, because experiment 759's k1 script adds its
    own patches (the embargo of 7 days and the synthetic shifts) after `install` returns.
    """
    import e00677_fold as fold  # ty: ignore[unresolved-import]

    original = fold.install
    SAVED["fold_install"] = original

    def install(e: Any, **kwargs: Any) -> None:
        SAVED["extension"] = e.c._extension
        SAVED["clean_stack"] = e.c.clean_stack
        SAVED["window_of"] = e.k.window_of
        original(e, **kwargs)
        e.fit_arm = fit_arm_replacement(e=e)

    fold.install = install  # ty: ignore[invalid-assignment]


def apply_weekly(*, e: Any, args_env: dict[str, str]) -> None:
    """Put the weekly schedule and the original rows extension in place (after k1's patches)."""
    import e00766_weekly as weekly

    month = args_env["refit"]
    e.c._extension = SAVED["extension"]
    e.k.window_of = SAVED["window_of"]  # experiment 677's patched version asserts index 0
    weekly.install_weekly_cutoffs(e=e)
    weekly.install_embargo_recorder(e=e, embargo_days=mine.PRIMARY_EMBARGO_DAYS)
    weekly.install_step2_seed_map(e=e)
    install_synthetic_range()
    if args_env["command"] in {"fit", "gate-fit", "import-check"}:
        hide_from_last_cut(e=e, month=month)
        if args_env["gate"] == "l4_hidden":
            from e00766_gsp import hide_from_cut

            hide_from_cut(e=e, month=month, day=mine.L4_DAY)
    cuts = e.k.cutoffs(month=month, cadence=e.CADENCE)
    if cuts != mine.weekly_cutoffs(month=month):
        msg = f"{month}: the weekly cut-offs are not installed ({cuts})"
        raise mine.IsolationError(msg)
    windows = [e.k.window_of(month=month, cadence=e.CADENCE, index=i) for i in range(len(cuts))]
    tiled = all(a[1] == b[0] for a, b in itertools.pairwise(windows))
    if not tiled or windows[-1][1] != e.c.us(t=mine.month_stop(month=month)):
        msg = f"{month}: the weekly windows do not tile the month"
        raise mine.IsolationError(msg)
    mine.assert_writable(path=Path(e.W))


def environment_record() -> dict[str, str]:
    """Return the run's settings from the environment `set_environment` set."""
    return {
        "command": os.environ["E766_PRIMARY_COMMAND"], "arm": os.environ["E766_ARM"],
        "gate": os.environ["E766_GATE"], "seeds": os.environ["E766_SEEDS"],
        "device": os.environ["E766_DEVICE"], "refit": os.environ["E766_REFIT"],
        "smoke": os.environ["E766_SMOKE"],
    }  # fmt: skip


def fit_arm_replacement(*, e: Any) -> Any:
    """Return the function that stands in for `e.fit_arm` once experiment 759's k1 script calls it."""

    def fit_arm(
        *,
        months: list[str],
        seeds: list[int],
        stress: bool = False,
        limit: Any = None,
        device: str = "cuda",
    ) -> None:
        _ = (stress, limit)
        env = environment_record()
        if list(months) != [env["refit"]]:
            msg = f"the process is for refit {env['refit']}, not {months}"
            raise mine.IsolationError(msg)
        apply_weekly(e=e, args_env=env)
        dispatch(e=e, env=env, seeds=list(seeds), device=device)

    return fit_arm


# --- the commands -------------------------------------------------------------------------------


def copy_history(*, e: Any, month: str, day: int, seed: int, log: dict[str, Any]) -> dict[str, Any]:
    """Return the fit's loss-history file name; experiment 574 writes it to the work folder."""
    _ = log
    folder = Path(e.W) / "loss_history"
    return {"loss_history_dir": str(folder), "loss_history_prefix": f"{month}_d{day}_s{seed}"}


def cmd_fit(*, e: Any, env: dict[str, str], seeds: list[int], device: str) -> None:
    """Fit stage 3 at the weekly cut-offs of the refit and write the timing record."""
    import e00766_weekly as weekly

    month = env["refit"]
    gate_name = env["gate"]
    only = [mine.L4_DAY] if gate_name.startswith("l4") else None
    if env["smoke"] and not gate_name:
        only = [SMOKE_DAY]  # the plan's smoke run fits one Primary cut-off, day 7
    started = datetime.now(tz=UTC)
    record = weekly.fit_month(
        e=e, month=month, seeds=seeds, arm=env["arm"], device=device,  # ty: ignore[invalid-argument-type]
        include_day0=gate_name == "l5", only_days=[0] if gate_name == "l5" else only,
        after_fit=lambda **kw: copy_history(e=e, **kw),
    )  # fmt: skip
    record.update(
        {"device": device, "start": started.isoformat(), "end": datetime.now(tz=UTC).isoformat()}
    )
    name = f"timing_primary_{gate_name or env['arm']}_{month}.json"
    mine.atomic_json(obj=record, path=mine.experiment_root() / "logs" / name)


def model_file_of(*, e: Any, env: dict[str, str]) -> Any:
    """Return the function that maps a day and a seed to a saved network: stored for day 0."""
    month = env["refit"]
    use_stored_day0 = env["gate"] != "l5"

    def path(*, day: int, seed: int) -> Path:
        if day == 0 and use_stored_day0:
            return stored_model(refit=month, seed=seed)
        import e00766_weekly as weekly

        return weekly.model_path(e=e, month=month, day=day, seed=seed)

    return path


def readout_dir(*, env: dict[str, str]) -> Path:
    """Return the folder that this run's 13-level read-outs go in (the folder the scorer reads).

    A smoke run reads validation rows, so its folder gets the suffix `_val`.
    """
    folder = mine.primary_readout_dir(
        arm=env["arm"],  # ty: ignore[invalid-argument-type]
        refit=env["refit"],
        gate=env["gate"] or None,
    )
    if env.get("smoke") and not env["gate"]:
        return folder.with_name(f"{folder.name}_val")
    return folder


def cmd_readout(*, e: Any, env: dict[str, str], seeds: list[int], device: str) -> None:
    """Read the refit's networks out at 13 levels on every window (a gate: one window)."""
    import e00740_fit as f740  # ty: ignore[unresolved-import]
    import e00766_weekly as weekly

    month = env["refit"]
    n = len(mine.weekly_cutoffs(month=month))
    gate_name = env["gate"]
    windows = [0] if gate_name == "l5" else [mine.L4_DAY // 7] if gate_name else list(range(n))
    if env["smoke"] and not gate_name:
        windows = [0, SMOKE_DAY // 7]  # the stored day-0 network and the smoke fit, validation rows
    out = readout_dir(env=env)
    record = weekly.readout_windows(
        e=e, f740=f740, month=month, seeds=seeds, windows=windows,
        model_file_of=model_file_of(e=e, env=env), out_dir=out, device=device,
        rows="validation" if env["smoke"] and not gate_name else "test",
    )  # fmt: skip
    mine.atomic_json(
        obj=record,
        path=mine.experiment_root()
        / "logs"
        / f"readout_primary_{gate_name or env['arm']}_{month}.json",
    )


def cmd_control13(*, e: Any, env: dict[str, str], seeds: list[int], device: str) -> None:
    """Read the stored day-0 networks out at 13 levels over the month and check the 11 stored levels."""
    import e00740_fit as f740  # ty: ignore[unresolved-import]
    import e00766_weekly as weekly
    import polars as pl

    month = env["refit"]
    out = mine.experiment_root() / "primary" / "control13"
    record_path = mine.experiment_root() / "checks" / f"control13_{month}.json"
    if record_path.exists() and all((out / f"{month}_s{s}.parquet").exists() for s in seeds):
        print(f"control13 {month}: the record and the files exist; skipped", flush=True)
        return
    record = weekly.readout_windows(
        e=e, f740=f740, month=month, seeds=seeds, windows=[], whole_month_day=0,
        model_file_of=lambda *, day, seed: stored_model(refit=month, seed=seed), out_dir=out, device=device,
    )  # fmt: skip
    keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
    checks = {}
    for seed in seeds:
        new = pl.read_parquet(out / f"{month}_s{seed}.parquet").with_columns(
            pl.col("time_series_id").cast(pl.Int32)
        )
        stored = pl.read_parquet(
            source_work(refit=month) / "fits" / TAG / f"{month}_d0_s{seed}.parquet"
        ).with_columns(pl.col("time_series_id").cast(pl.Int32))
        joined = stored.join(new, on=keys, how="inner", suffix="_new", validate="1:1")
        worst = float("inf")
        if joined.height:
            gaps = [(joined[c] - joined[f"{c}_new"]).abs().max() for c in SHARED_LEVELS]
            worst = max(float(g) for g in gaps)  # ty: ignore[invalid-argument-type]
        checks[f"s{seed}"] = {
            "stored_rows": stored.height, "matched_rows": joined.height, "new_rows": new.height,
            "largest_difference": worst,
        }  # fmt: skip
        if joined.height != stored.height or worst > CONTROL_TOLERANCE:
            msg = f"{month} s{seed}: the 13-level read-out does not reproduce the stored forecast: {checks[f's{seed}']}"
            raise mine.GateFailedError(msg)
    mine.atomic_json(
        obj={
            "passed": True,
            "tolerance": CONTROL_TOLERANCE,
            "refit": month,
            "checks": checks,
            "record": record,
        },
        path=record_path,
    )


def cmd_origin_test(*, e: Any, env: dict[str, str], seeds: list[int], device: str) -> None:
    """Check that every origin of a read-out file is at 09:00 UTC (look-ahead rule L3)."""
    _ = (e, device)
    import polars as pl

    month = env["refit"]
    folder = readout_dir(env=env)
    problems = []
    for seed in seeds:
        frame = pl.read_parquet(
            folder / f"{month}_s{seed}.parquet", columns=["power_fcst_init_time"]
        )
        origins = frame["power_fcst_init_time"].unique().to_list()
        bad = [o for o in origins if (o.hour, o.minute) != (mine.NATIVE_ORIGIN_HOUR, 0)]
        if bad:
            problems.append(
                f"{month} s{seed}: {len(bad)} origins are not at 09:00 UTC, first {bad[0]}"
            )
    mine.atomic_json(
        obj={
            "passed": not problems,
            "problems": problems,
            "refit": month,
            "scope": "origin hour only",
        },
        path=mine.experiment_root() / "checks" / f"origin_test_primary_{month}.json",
    )
    if problems:
        raise mine.GateFailedError("; ".join(problems))


def cmd_import_check(*, e: Any, env: dict[str, str], seeds: list[int], device: str) -> None:
    """Check every attribute this experiment takes from the Primary chain's modules."""
    _ = (env, seeds, device)
    wanted = {**mine.FROM_CLOSURE, **mine.FROM_PRIMARY}
    # The scorer and the training patch load some of these modules later, so import each one here.
    modules = {name: importlib.import_module(name) for name in wanted}
    missing = mine.missing_attributes(modules=modules, wanted=wanted)
    if missing:
        msg = f"imported attributes are missing: {missing}"
        raise mine.IsolationError(msg)
    print(
        f"import check passed: {len(wanted)} modules; weekly cut-offs installed for {e.W}",
        flush=True,
    )


def dispatch(*, e: Any, env: dict[str, str], seeds: list[int], device: str) -> None:
    """Run the command that the environment names."""
    started = time.monotonic()
    command = env["command"]
    actions = {
        "fit": cmd_fit, "gate-fit": cmd_fit, "readout": cmd_readout, "gate-readout": cmd_readout,
        "control13": cmd_control13, "origin-test": cmd_origin_test, "import-check": cmd_import_check,
    }  # fmt: skip
    actions[command](e=e, env=env, seeds=seeds, device=device)
    print(
        json.dumps(
            {
                "command": command,
                "refit": env["refit"],
                "seconds": round(time.monotonic() - started, 1),
            }
        ),
        flush=True,
    )


# --- driver -------------------------------------------------------------------------------------


def run(*, args: argparse.Namespace) -> None:
    """Prepare the folders and the environment, install the wrappers, and run experiment 759's k1 script."""
    root = run_root(args=args)
    gate(args=args)
    mine.assert_writable(path=root)
    chain = link_chain(args=args, root=root)
    set_environment(args=args, root=root, chain=chain)
    for entry in mine.pythonpath_entries():
        if str(entry) not in sys.path:
            sys.path.insert(0, str(entry))
    import e00704_arm  # ty: ignore[unresolved-import]  # noqa: F401  (the CAMS patch, before the chain imports the pipeline)
    import e00759_train  # ty: ignore[unresolved-import]

    mine.require_dependencies()
    e00759_train.install(arm="P0")
    install_fold_wrapper()
    script = mine.E759_FOLDER / K1_SCRIPT
    seeds = [str(mine.control_seed(seed=s)) for s in args.seeds]
    sys.argv = [
        str(script),
        ARM_NAME[: -len("_sp1")],
        "fit",
        "--months",
        args.refit,
        "--seeds",
        *seeds,
    ]
    # The k1 script writes `checks_fit.json` here after the command, so the folder must exist.
    (root / "arms" / ARM_NAME).mkdir(parents=True, exist_ok=True)
    runpy.run_path(str(script), run_name="__main__")
    mine.require_dependencies()  # a module that the k1 script imported must be pinned too


def main() -> None:
    """Parse the command line and run it under the failure guard."""
    args = parse_args()
    phase = f"e766 primary {args.command} {args.gate or args.arm} {args.refit}"
    raise SystemExit(mine.run_guarded(phase=phase, arm=args.arm, main=lambda: run(args=args)))


if __name__ == "__main__":
    main()
