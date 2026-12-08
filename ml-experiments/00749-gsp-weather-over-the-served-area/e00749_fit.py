"""Experiment 749: arms A and P over experiment 740's arm R recipe, with 3 columns appended to B1.

Each process installs one arm (`e00749_common.install`), which points experiment 740's machinery at
this experiment's data folder (`arm_A` or `arm_P`) and keeps experiment 740's arm R observed power
(series 28's sign repaired). It then runs experiment 740's wrapper (`e00740_fit`) around experiment
669's fit code for the GSP group, with one more patch on `e00574_fit` (`install_new_columns`):

- `N_B1` becomes 17, so the weather encoder reads 7 + 8 + 17 inputs; at a lag's own time the B1
  slots still read 0, as in arm R;
- `pretrain_b1_columns` returns experiment 569's 14 standardised columns followed by the arm's 3
  ERA5 columns at each pre-training row's valid time, standardised by the fold's pre-training mean
  and standard deviation, which go into `stats/B1_new/<month>.npz` beside the B1 scale;
- `finetune_b1_columns` returns the 14 columns followed by the arm's 3 ENS columns, looked up by
  each row's native origin and valid time (the 00:00 UTC run of the origin day, the run arm R's
  single-cell columns use) and standardised with that fold's pre-training scale.

Arm A reads the NESO-region means ("area" tables); arm P reads the home cell's values ("home"
tables), built by the same code with weight 1. Everything else is arm R's recipe: 12 monthly folds,
the same pre-training, step-2, and fine-tuning schedule, and the same lag cap. Both arms build the
network after `torch.manual_seed(seed)` with identical shapes, and draw the batch order from the
same seed over the same rows, so seed s gives both arms the same initial weights and batch order
(`init-check` writes the hashes; `test_e00749_guards.py` compares them).

Commands (as experiment 740's, `--arm {A|P}`):

- `import-check` (CPU, scratch root only), `testrows` (CPU), `pretrain-wt`, `step2`, `fit`,
  `assemble`, `readout` (GPU, `--rows {test|validation}`), `hidden-compare` (GPU; also compares the
  new columns' scale), `origin-test` (CPU; experiment 740's test, then every test row's new ENS
  columns are looked up and their run asserted issued at or before the origin);
- `init-check` (CPU, scratch root only): writes, per seed, the SHA-256 of the pre-training
  network's initial weights and of the first epoch's batch order for a fixed row count.

Usage: python e00749_fit.py COMMAND --arm {A|P} [--months ...] [--seeds 0 ... 9] [--smoke]
    [--hidden] [--rows {test|validation}]
"""

import argparse
import contextlib
import hashlib
import os
import sys
import time
from collections.abc import Generator
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import e00749_common as k
import e00749_lookup as lookup
import numpy as np

COMMANDS: Final[tuple[str, ...]] = (
    "import-check",
    "init-check",
    "testrows",
    "pretrain-wt",
    "step2",
    "fit",
    "assemble",
    "readout",
    "hidden-compare",
    "origin-test",
)
GPU_COMMANDS: Final[frozenset[str]] = frozenset(
    {"pretrain-wt", "step2", "fit", "assemble", "readout", "hidden-compare"}
)
SCRATCH_COMMANDS: Final[frozenset[str]] = frozenset({"import-check", "init-check"})
STAGE_OF: Final[dict[str, str]] = {"pretrain-wt": "pretrain", "step2": "step2", "fit": "finetune"}
INIT_CHECK_ROWS: Final[int] = 100_000
"""Row count of the batch-order hash in `init-check` (the order depends on the seed and count)."""
NEW_STATS: Final[str] = "B1_new"
"""Folder (beside experiment 574's `stats/B1`) of the new columns' per-fold scale."""
STATE: dict[str, Any] = {}


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--arm", choices=k.ARMS, required=True)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(k.SEEDS))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--hidden", action="store_true")
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.months is None:
        args.months = [k.SMOKE_MONTH] if args.smoke or args.hidden else list(k.MONTHS)
    if not set(args.months) <= set(k.MONTHS):
        parser.error(f"unknown months {args.months}")
    if args.hidden and (
        args.command not in {"pretrain-wt", "step2", "fit"}
        or args.months != [k.SMOKE_MONTH]
        or args.seeds != [k.HIDDEN_GATE_SEED]
    ):
        parser.error("--hidden runs pretrain-wt, step2, or fit on one fold with seed 0")
    args.variants = ["base"]
    return args


def gate(*, args: argparse.Namespace) -> None:
    """Apply the command's review gate: refuse to start a phase whose review marker is missing.

    A smoke run writes under the repository's `.claude/scratch` and needs the code review. The
    scratch-only checks need no marker and refuse to write into the data folder. Every other
    command needs the smoke review before writing into the experiment's data folder.

    Args:
        args: The parsed command line; the gate reads `command` and `smoke`.

    Raises:
        GateError: If the marker the command needs is missing or stale, or a scratch-only command
            or a smoke run points at the data folder.
    """
    root = k.experiment_root()
    outside = k.under_data_dir(path=root) or not root.is_relative_to(k.REPO_DIR / ".claude")
    if (args.smoke or args.command in SCRATCH_COMMANDS) and outside:
        msg = f"{args.command} (smoke {args.smoke}) writes only under .claude/scratch"
        raise k.GateError(msg + "; set E00749_ROOT")
    if args.command in SCRATCH_COMMANDS:
        print(
            f"{args.command} writes only under the scratch root {root}: no review gate", flush=True
        )
    elif args.smoke:
        k.require_marker(marker="code_review")
    else:
        k.require_marker(marker="smoke_review")


def extra_stats_file(*, e: ModuleType, month: str) -> Path:
    """Return the fold's file of the new columns' pre-training mean and standard deviation."""
    return Path(e.stats_file(month=month)).parent.parent / NEW_STATS / f"{month}.npz"


def series_of(*, e: ModuleType, primary: np.ndarray) -> np.ndarray:
    """Return each row's time-series ID from its primary index (D1 is 0, D6 is 1)."""
    ids = e.prep.primaries().sort("primary")["time_series_id"].to_numpy()
    return ids[np.asarray(primary, dtype=np.int64)]


def install_new_columns(*, e: ModuleType, arm: k.ArmType) -> lookup.WeatherLookup:
    """Append the arm's three columns to B1 in pre-training, fine-tuning, and test rows.

    Must run after `e00669_fit` is imported (its import asserts arm R's B1 width of 14).

    Args:
        e: Experiment 574's fit module, as experiment 669 configured it.
        arm: "A" (NESO-region means) or "P" (home cell).

    Returns:
        The lookup the patched functions read.

    Raises:
        IsolationError: If the B1 block is not arm R's 14 columns before the patch.
    """
    k740 = sys.modules["e00740_common"]
    if e.SPEC.b1 != "B1" or e.N_B1 != k.N_B1_ARM_R or e.N_B1_COLUMNS != k.N_B1_ARM_R:
        msg = f"the B1 block has {e.N_B1} columns before the patch, not {k.N_B1_ARM_R}"
        raise k740.IsolationError(msg)
    table = lookup.WeatherLookup(
        kind=k.KIND_OF_ARM[arm],
        grid_start_us=int(e.c.prep422.GRID_START_US),
        step_us=int(e.c.prep422.STEP_US),
        root=k.INPUTS_DIR,
    )
    original_pretrain = e.pretrain_b1_columns
    original_finetune = e.finetune_b1_columns
    checks = sys.modules["e00740_fit"].CHECKS

    def pretrain_b1_columns(*, month: str, pre: Any) -> np.ndarray:
        """Return arm R's 14 B1 columns and the arm's 3 ERA5 columns, and store their scale."""
        base = original_pretrain(month=month, pre=pre)
        raw = table.era5(series=series_of(e=e, primary=pre.primary), target_idx=pre.target_idx)
        mean, std = lookup.standardise(raw=raw)
        target = extra_stats_file(e=e, month=month)
        target.parent.mkdir(parents=True, exist_ok=True)
        np.savez(target, mean=mean, std=std, columns=np.array(k.NEW_COLUMNS))
        checks["months"].setdefault(month, {})["new_columns_pretrain"] = {
            "rows": len(raw),
            "kind": table.kind,
            "mean": mean.tolist(),
            "std": std.tolist(),
        }
        return np.concatenate([base, (raw - mean) / std], axis=1).astype(np.float32)

    def finetune_b1_columns(
        *, month: str, primary: np.ndarray, origin_idx: np.ndarray, target_idx: np.ndarray
    ) -> np.ndarray:
        """Return arm R's 14 B1 columns and the arm's 3 ENS columns on the fold's scale."""
        base = original_finetune(
            month=month, primary=primary, origin_idx=origin_idx, target_idx=target_idx
        )
        raw = table.ens(
            series=series_of(e=e, primary=primary), origin_idx=origin_idx, target_idx=target_idx
        )
        scale = np.load(extra_stats_file(e=e, month=month))
        record = checks["months"].setdefault(month, {}).setdefault("new_columns_rows", 0)
        checks["months"][month]["new_columns_rows"] = record + len(raw)
        return np.concatenate([base, (raw - scale["mean"]) / scale["std"]], axis=1).astype(
            np.float32
        )

    e.pretrain_b1_columns = pretrain_b1_columns  # ty: ignore[unresolved-attribute]
    e.finetune_b1_columns = finetune_b1_columns  # ty: ignore[unresolved-attribute]
    e.N_B1 = k.N_B1  # ty: ignore[unresolved-attribute]
    print(
        f"arm {arm}: B1 is {e.N_B1} columns; the 3 new ones read the {table.kind} tables",
        flush=True,
    )
    return table


@contextlib.contextmanager
def check_knots(*, e: ModuleType, month: str) -> Generator[None]:
    """Set `e.KNOTS` to the fold's knot count while a check builds a network, then restore it.

    Experiment 574 sets `KNOTS` from the data when it builds a fold's month; the checks build a
    network before that, so they use the count of monthly knots from 2019-09 to the fold's month.
    """
    year, mon = (int(part) for part in month.split("-"))
    saved = e.KNOTS
    if not saved:
        e.KNOTS = (year - 2019) * 12 + (mon - 9) + 1  # ty: ignore[unresolved-attribute]
    try:
        yield
    finally:
        e.KNOTS = saved  # ty: ignore[unresolved-attribute]


def check_new_columns(*, e: ModuleType, f669: ModuleType, arm: k.ArmType) -> None:
    """Assert the patch's isolation rules; raise `IsolationError` on the first broken one."""
    k740 = sys.modules["e00740_common"]
    model = f669.new_model(n_primaries=2, stage="pre")
    linear = next(m for m in model.weather.modules() if hasattr(m, "in_features"))
    rules = {
        "N_B1 is 17": e.N_B1 == k.N_B1,
        "N_B1_COLUMNS is arm R's 14": e.N_B1_COLUMNS == k.N_B1_ARM_R,
        "the network's B1 width is 17": model.n_b1 == k.N_B1,
        "the weather encoder reads 7 + 8 + 17 inputs": linear.in_features == 7 + 8 + k.N_B1,
        "pretrain_b1_columns is the patched one": e.pretrain_b1_columns.__qualname__.startswith(
            "install_new_columns"
        ),
        "finetune_b1_columns is the patched one": e.finetune_b1_columns.__qualname__.startswith(
            "install_new_columns"
        ),
        "the new-column scale goes under the arm's root": extra_stats_file(
            e=e, month=k.SMOKE_MONTH
        ).is_relative_to(k.arm_root(arm=arm)),
        "the observed power is experiment 740's arm R file": Path(
            sys.modules["e00087_common"].OBSERVED_PATH
        )
        == k.E740_OBSERVED,
    }
    broken = [rule for rule, holds in rules.items() if not holds]
    if broken:
        msg = f"arm {arm}: new-column rules broken: {broken}"
        raise k740.IsolationError(msg)
    print(f"arm {arm}: {len(rules)} new-column rules hold", flush=True)


def init_check(*, f669: ModuleType, seeds: list[int]) -> None:
    """Record, per seed, hashes of the initial pre-training weights and of a batch order."""
    import torch  # ty: ignore[unresolved-import]

    checks = sys.modules["e00740_fit"].CHECKS
    out = {}
    for seed in seeds:
        torch.manual_seed(seed)
        model = f669.new_model(n_primaries=2, stage="pre")
        digest = hashlib.sha256()
        for name, value in sorted(model.state_dict().items()):
            digest.update(name.encode())
            digest.update(value.detach().cpu().numpy().tobytes())
        torch.manual_seed(seed)
        order = torch.randperm(INIT_CHECK_ROWS).numpy().tobytes()
        out[str(seed)] = {
            "weights_sha256": digest.hexdigest(),
            "batch_order_sha256": hashlib.sha256(order).hexdigest(),
            "n_b1": int(model.n_b1),
        }
    checks["init_check"] = out
    print("init check:", out, flush=True)


def hidden_compare(*, f669: ModuleType, args: argparse.Namespace) -> None:
    """Run experiment 740's leakage gate, then require equal new-column scales in both runs."""
    f740 = sys.modules["e00740_fit"]
    k740 = sys.modules["e00740_common"]
    f740.hidden_compare(f669=f669, args=args, arm="R")
    e = f669.e
    real = np.load(extra_stats_file(e=e, month=k.SMOKE_MONTH))
    hidden_root = k.arm_root(arm=args.arm) / "hidden_gate" / "work" / k740.GROUP / "stats"
    hidden = np.load(hidden_root / NEW_STATS / f"{k.SMOKE_MONTH}.npz")
    equal = bool(
        np.array_equal(real["mean"], hidden["mean"]) and np.array_equal(real["std"], hidden["std"])
    )
    f740.CHECKS["hidden_gate"]["new_column_scales_equal"] = equal
    if not equal and not args.smoke:
        msg = f"arm {args.arm}: the hidden run's new-column scale differs"
        raise k740.IsolationError(msg)


def origin_test(*, f669: ModuleType, table: lookup.WeatherLookup) -> None:
    """Run experiment 740's origin test, then check every test row's new ENS columns."""
    f740 = sys.modules["e00740_fit"]
    f740.origin_test(f669=f669)
    e = f669.e
    common = sys.modules["e00669_common"]
    report = {}
    for row in e.prep.primaries().iter_rows(named=True):
        z = np.load(Path(common.ROOT) / "inputs" / "raw_test" / "summary" / f"{row['site']}.npz")
        grid_start, step = int(e.c.prep422.GRID_START_US), int(e.c.prep422.STEP_US)
        origin_idx = (z["origin"] - grid_start) // step
        target_idx = (z["valid"] - grid_start) // step
        series = np.full(len(origin_idx), int(row["time_series_id"]))
        values = table.ens(series=series, origin_idx=origin_idx, target_idx=target_idx)
        report[row["site"]] = {"rows": len(values), "kind": table.kind}
    f740.CHECKS["origin_test_new_columns"] = report
    print("new columns: every test row's ENS run was issued by its origin:", report, flush=True)


def run(*, args: argparse.Namespace) -> None:  # noqa: PLR0912, PLR0915 - one branch per command
    """Install the arm, import the closure, patch it, and run the command."""
    arm: k.ArmType = args.arm
    gate(args=args)
    k740 = k.install(arm=arm)
    import e00740_fit as f740  # ty: ignore[unresolved-import]

    f740.STATE["smoke"] = args.smoke
    if os.environ.get("E00669_HIDE", "0") == "1" and not args.hidden:
        msg = "E00669_HIDE=1 is set outside the hidden run"
        raise k740.IsolationError(msg)
    os.environ["E00669_HIDE"] = "1" if args.hidden else "0"
    hidden_root = k.arm_root(arm=arm) / "hidden_gate" if args.hidden else None
    k740.install_arm(arm="R", e00669_root=hidden_root)
    before = k740.shared_listing()
    started = time.monotonic()
    if args.command == "testrows":
        f740.run_testrows(arm="R")
        k740.assert_shared_unchanged(before=before)
        return
    f669 = f740.load_closure(args=args)
    e = f669.e
    table = install_new_columns(e=e, arm=arm)
    e.W560 = k.arm_root(arm=arm) / "inputs" / "w560"
    if args.hidden and not (Path(e.W560) / "expected" / "expected_ft_cols.npy").exists():
        msg = "the hidden run reads the arm's expected-weather cache; run the arm's fits first"
        raise k740.IsolationError(msg)
    e.train = f740.recording_train
    if args.hidden:
        f740.hide_from_cap(e=e, month=args.months[0])
    f740.STATE["history"] = Path(f669.W) / "loss_history"
    f740.STATE["stage"] = STAGE_OF.get(args.command, args.command)
    f740.install_build_month_recorder(e=e, arm="R")
    f740.check_isolation(f669=f669, arm="R", hidden=args.hidden)
    with check_knots(e=e, month=args.months[0]):
        check_new_columns(e=e, f669=f669, arm=arm)
    command = args.command
    if command == "import-check":
        print(f"arm {arm}: import check passed", flush=True)
    elif command == "init-check":
        with check_knots(e=e, month=args.months[0]):
            init_check(f669=f669, seeds=args.seeds)
    elif command == "pretrain-wt":
        e.pretrain_wt(device=args.device)
    elif command == "step2":
        e.step2(months=args.months, seeds=args.seeds, device=args.device)
    elif command == "fit":
        e.fit_arm(
            months=args.months, seeds=args.seeds, stress=False, limit=None, device=args.device
        )
    elif command == "assemble":
        f669.assemble()
    elif command == "readout":
        differences = f740.readout(
            f669=f669, args=args, model_dir=Path(f669.W) / "models" / k740.TAG, out_suffix=""
        )
        f740.CHECKS["readout_largest_difference_from_stored_11_levels"] = differences
        if differences and max(differences.values()) > f740.READOUT_MATCH:
            msg = f"the 11-level readout differs from the arm's assembled forecasts: {differences}"
            raise k740.IsolationError(msg)
    elif command == "hidden-compare":
        hidden_compare(f669=f669, args=args)
    else:
        origin_test(f669=f669, table=table)
    f740.record_b1_scales(e=e, months=args.months)
    f740.CHECKS["fit_checks_of_e00574"] = {a: v for a, v in e.CHECK.items() if a != "months"}
    f740.CHECKS["seconds"] = round(time.monotonic() - started, 1)
    f740.write_checks(args=args)
    k740.assert_shared_unchanged(before=before)


def main() -> None:
    """Parse the arguments and run the command under experiment 740's failure guard."""
    args = parse_args()
    phase = f"fit {args.command}{' hidden' if args.hidden else ''} {' '.join(args.months)}"
    import e00740_common as k740  # ty: ignore[unresolved-import]

    k740.experiment_root = k.experiment_root
    k740.GateError = k.GateError
    raise SystemExit(k740.run_guarded(phase=phase, arm=args.arm, main=lambda: run(args=args)))


if __name__ == "__main__":
    main()
