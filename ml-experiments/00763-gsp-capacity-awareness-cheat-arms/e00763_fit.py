"""Experiment 763: the per-arm fit wrapper of the capacity arms (GPU).

Phase A fits Ca0, Ca, and Ta; phase B (`E763_PHASE=B` or `--phase B`) fits Ca0, Cb0, Ca, Ta, Cb,
and Tb. The two phases share the capacity patch, the network, and every command. They differ in
what they read: phase A patches experiment 751's arm R3L process onto experiment 750's stage 1
networks (12 folds); phase B patches the copy of experiment 760's arm RL process
(`e00763_ext760.py`) onto experiment 760's arm R stage 1 networks and extended inputs (25 folds).
Phase B's `testrows-link` replaces `testrows` (it links experiment 760's test matrices), and
`import-check` installs everything on the CPU and trains nothing.

Run with `PYTHONPATH` holding every experiment folder (`source ml-experiments/00524*/env.sh`; the
closure needs the folders of experiments 751, 750, 740, 669, 591, 574, 572, 560, and the ones they
import) and with `E00740_ROOT` and `E763_ROOT`-derived roots set by `gpu.sh`: both
`E00740_ROOT` and `E751_ROOT` are `<763 data>/<ARM>`.

Each arm refits experiment 751's arm R3L (RL) from experiment 750's stored stage 1 networks, so no
arm pre-trains. The process runs experiment 751's reviewed code with experiment 751's roots moved
to the arm's folder. Experiment 751's own `run` and `gate` are never called, because they check
experiment 751's review markers and refuse a root outside experiment 751's data folder. This
script checks the markers of `e00763_common.STAGE_MARKERS` instead, and installs one more patch
on top of experiment 751's input and scaler patches:

- `e00574_fit.finetune_b1_columns` appends one column, `z`, after arm R's B1 columns (the
  capacity of arm Ca and Ca0, or Ta's line, standardised by the fold's pre-cut-off statistics; the
  column does not pass through experiment 574's B1 scaler);
- `e00574_fit.N_B1` is one wider only for the assertions that count the columns appended;
- `e00574_fit.new_model` builds `e00763_model.CapacityLagMdn` with arm R's `n_b1`;
- `e00574_fit.load_pretrained_fresh` loads stage 1 strictly apart from the three capacity vectors;
- `e00574_fit.pretrain_b1_columns` and `e00574_fit.pretrain_wt` raise (`pretrain` is no command);
- `e00574_fit.train` records the optimiser's parameter groups of every fit, and a non-finite loss
  raises `NanLossError`.

Every command refuses to run unless the review marker of its stage exists
(`e00763_common.gate_command`), and Ca and Ta also need Ca0's known-answer gate to have passed.

Commands:

- `capacity-tables` (CPU): write the capacity, standardiser, line, and collinearity tables, and
  print the data-validation report (no closure).
- `prepare` (CPU): check, with a SHA-256, experiment 750's stage 1 networks and B1 scales, copy the
  expected-weather cache, and write `checks/prepare_manifest.json`.
- `testrows` (CPU), `step2`, `fit`, `assemble`, `readout`, `origin-test`: as experiment 751's.
- `readout-variants` (GPU, arm Ca): read Ca's saved networks out with the capacity held at its
  cut-off value (`Ca-cut`) and times 1.2 (`Ca+20`), writing `seed_preds13_cut` and
  `seed_preds13_plus20`.
- `cap-origin-test` (GPU, as the fold builder uploads a table): on every training and test row of
  the months, the `z` the network receives must equal `z` recomputed with a loop that shares no
  code with the tables, the standardiser must equal its recomputation from pre-cut-off origins
  only, and the last column of every test row must be `z`.
- `hidden-compare` (GPU): the hidden-power gate on fold 2025-11, seed 0.
- `known-answer` (CPU): Ca0's forecasts against RL's on the gate folds and seeds.
- `weights-log` (CPU): every saved network's capacity vector norms; Ca0's must be exactly zero
  and no vector of Ca or Ta may have a norm below 1e-6 at any fold and seed.

Usage: python e00763_fit.py COMMAND --arm {Ca0,Cb0,Ca,Ta,Cb,Tb} [--phase {A,B}] [--months ...]
    [--seeds 0 1] [--smoke] [--hidden] [--rows {test|validation}] [--variants cut plus20]
    [--device cuda]
"""

import argparse
import contextlib
import json
import math
import os
import shutil
import sys
import time
from collections.abc import Generator
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00740_fit as f740  # ty: ignore[unresolved-import]
import e00751_common as k751  # ty: ignore[unresolved-import]
import e00751_fit as f751  # ty: ignore[unresolved-import]
import e00763_capacity as cap
import e00763_common as common
import e00763_ext760 as ext
import numpy as np
import polars as pl

COMMANDS: Final[tuple[str, ...]] = (
    "capacity-tables", "prepare", "testrows", "testrows-link", "import-check", "step2", "fit",
    "assemble", "readout", "readout-variants", "origin-test", "cap-origin-test",
    "hidden-compare", "known-answer", "weights-log",
)  # fmt: skip
GPU_COMMANDS: Final[frozenset[str]] = frozenset(
    {"step2", "fit", "readout", "readout-variants", "origin-test", "cap-origin-test",
     "hidden-compare"}
)  # fmt: skip
CPU_LIGHT_COMMANDS: Final[frozenset[str]] = frozenset(
    {"capacity-tables", "known-answer", "weights-log", "prepare", "testrows-link"}
)
"""Commands that import none of experiment 669's closure."""
FIT_COMMANDS: Final[frozenset[str]] = frozenset({"step2", "fit", "assemble", "readout"})
SMOKE_SEEDS: Final[tuple[int, ...]] = (0, 9)
KNOWN_ANSWER_FILE: Final[str] = "known_answer_gate.json"
STAGE_FILES: Final[dict[str, str]] = {
    "step2": "step2/{tag}/{month}_s{seed}.pt",
    "finetune": "models/{tag}/{month}_d0_s{seed}.pt",
}
"""Where the saved network of each stage sits under an arm's work folder."""
CTX763: dict[str, Any] = {"lookup": None, "base_n_b1": 0, "standardisers": {}, "held": {}}
"""The capacity tables, arm R's B1 width, each fold's standardiser hash, and the held share."""
Z_LOG: list[tuple[str, np.ndarray, np.ndarray, np.ndarray]] = []
"""Every call of the patched `finetune_b1_columns` while `LOG_Z["on"]` is set (only inside
`cap_origin_test`): month, primaries, origin indices, and `z`."""
LOG_Z: dict[str, bool] = {"on": False}
"""Whether the patched `finetune_b1_columns` appends to `Z_LOG`."""
GROUPS: dict[str, Any] = {}
"""The parameter groups of the optimiser built by the last fit."""


def parse_args() -> argparse.Namespace:  # noqa: PLR0912 - one branch per default
    """Parse the command line; `--phase B` sets `E763_PHASE` before any path is read."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--arm", choices=common.ARMS, default=None)
    parser.add_argument("--phase", choices=("A", "B"), default=None)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--hidden", action="store_true")
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--variants", nargs="+", choices=common.READOUT_VARIANTS, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.phase is not None:
        os.environ[common.PHASE_ENV] = args.phase
    if args.arm is None:
        if args.command == "known-answer":
            args.arm = "Ca0"
        elif args.command != "capacity-tables":
            parser.error(f"{args.command} needs --arm")
    if args.command == "testrows" and common.is_phase_b():
        parser.error("phase B links experiment 760's test matrices: use testrows-link")
    if args.command in {"testrows-link", "import-check"} and not common.is_phase_b():
        parser.error(f"{args.command} is a phase B command")
    if args.months is None:
        args.months = [common.SMOKE_MONTH] if args.smoke else list(common.phase_months())
        if args.hidden or args.command == "hidden-compare":
            args.months = [common.hidden_month(smoke=args.smoke)]
        if args.command == "known-answer" and not args.smoke:
            args.months = list(common.KNOWN_ANSWER_MONTHS)
    if args.seeds is None:
        args.seeds = list(SMOKE_SEEDS if args.smoke else common.SEEDS)
        if args.hidden:
            args.seeds = [common.HIDDEN_SEED]
        if args.command == "known-answer":
            args.seeds = [0] if args.smoke else list(common.KNOWN_ANSWER_SEEDS)
    if not set(args.months) <= set(common.phase_months()):
        parser.error(f"unknown months {args.months}")
    if args.hidden and (
        args.command not in {"step2", "fit"}
        or args.months != [common.hidden_month(smoke=args.smoke)]
        or args.seeds != [common.HIDDEN_SEED]
    ):
        parser.error(
            f"--hidden runs step2 or fit on fold {common.hidden_month(smoke=args.smoke)} "
            "with seed 0"
        )
    if args.command == "hidden-compare" and len(args.months) != 1:
        parser.error("hidden-compare takes exactly one fold")
    if args.variants is None:
        # Experiment 740's readout reads only "base"; the capacity variants belong to
        # readout-variants.
        args.variants = (
            list(common.READOUT_VARIANTS) if args.command == "readout-variants" else ["base"]
        )
    if args.command == "readout-variants" and args.arm != "Ca":
        parser.error("the readout variants read Ca's networks out")
    return args


# --- review gates --------------------------------------------------------------------------------


def known_answer_passed(*, arm: str = "Ca0") -> bool:
    """Return whether a gate arm's (Ca0's or Cb0's) known-answer gate file exists and passes."""
    path = common.arm_dir(arm=arm) / "checks" / KNOWN_ANSWER_FILE
    return path.exists() and bool(json.loads(path.read_text()).get("passed"))


def require_control_forecasts(*, months: list[str], seeds: list[int]) -> None:
    """Raise `ControlMissingError` unless the control RL has a forecast of each fold and seed.

    Args:
        months: The folds to check.
        seeds: The seeds to check.

    Raises:
        ControlMissingError: If a forecast file of the control RL (experiment 751's R3L in phase
            A, experiment 760's RL in phase B) is missing (exit 6).
    """
    folder = common.control_seed_preds13()
    missing = [
        str(folder / f"{m}_s{s}.parquet")
        for m in months
        for s in seeds
        if not (folder / f"{m}_s{s}.parquet").exists()
    ]
    if missing:
        msg = f"the control RL has no forecast yet ({len(missing)} files), first {missing[:2]}"
        raise ext.ControlMissingError(msg)


def gate(*, args: argparse.Namespace) -> None:
    """Refuse an arm of the other phase, apply the stage's review gate, and check smoke isolation.

    Args:
        args: The parsed command line.

    Raises:
        IsolationError: If a smoke run would write outside the scratch folder or into the
            experiment's data folder.
        GateError: If a required marker is missing or stale, or an arm fits before its gate arm's
            known-answer gate has passed (Ca and Ta need Ca0's; Cb and Tb need Cb0's).
    """
    if args.arm is not None:
        common.check_arm(arm=args.arm)
    root = common.top_root()
    if args.smoke:
        scratch = common.CODE_DIR.parents[1] / ".claude" / "scratch"
        if not root.is_relative_to(scratch) or root == common.DATA_DIR.resolve():
            msg = "a smoke run writes under the repository's .claude/scratch; set E763_ROOT there"
            raise k740.IsolationError(msg)
    common.gate_command(command=args.command, smoke=args.smoke, script=Path(sys.argv[0]).name)
    if (
        args.arm in {"Ca0", "Cb0"}
        and common.is_phase_b()
        and not args.smoke
        and args.command in {*FIT_COMMANDS, "cap-origin-test"}
    ):
        require_control_forecasts(months=list(common.KNOWN_ANSWER_MONTHS), seeds=[0, 1])
    gate_arm = common.GATE_ARM_OF.get(args.arm or "")
    needs_gate = gate_arm is not None and args.command in {*FIT_COMMANDS, "readout-variants"}
    if needs_gate and not args.smoke and not known_answer_passed(arm=str(gate_arm)):
        msg = f"arm {gate_arm}'s known-answer gate has not passed; no {args.arm} fit runs"
        raise common.GateError(msg)


# --- the CPU commands ----------------------------------------------------------------------------


def load_lookup() -> cap.CapacityLookup:
    """Return the capacity tables, read once per process."""
    if CTX763["lookup"] is None:
        CTX763["lookup"] = cap.CapacityLookup(tables=cap.load_pvlive())
    return CTX763["lookup"]


def copy_verified(*, source: Path, target: Path, manifest: dict[str, str], key: str) -> None:
    """Copy a file, skipping one that is already identical, and record its SHA-256.

    Args:
        source: The file to copy.
        target: Where the copy goes.
        manifest: The map from key to SHA-256 that this call extends.
        key: The manifest key.

    Raises:
        IsolationError: If the copy's SHA-256 differs from the source's.
    """
    target.parent.mkdir(parents=True, exist_ok=True)
    expected = common.sha256_of(path=source)
    if not (target.exists() and common.sha256_of(path=target) == expected):
        temporary = target.with_suffix(target.suffix + ".tmp")
        shutil.copy2(source, temporary)
        temporary.replace(target)
    if common.sha256_of(path=target) != expected:
        msg = f"the copy {target} differs from {source}"
        raise k740.IsolationError(msg)
    manifest[key] = expected


def prepare(*, args: argparse.Namespace) -> None:
    """Check experiment 750's stage 1 files, copy experiment 751's expected-weather cache, and log.

    The 10 seeds' stage 1 states and the fold's B1 scales are read in place by experiment 751's
    `link_control`, which links them into the arm's work folder; this command only hashes them, so
    that the manifest records which stage 1 states the arm started from (phase B reuses a phase A
    fit only if experiment 760's stage 1 states have the same hashes). The expected-weather cache
    of experiment 751's arm R3L (`inputs/w560`) is copied and hash-checked.

    Args:
        args: The parsed command line; `arm` names the arm whose folder is filled.

    Raises:
        ControlMissingError: If an input of experiment 751 or 750 is missing.
    """
    if common.is_phase_b():
        prepare_b(args=args)
        return
    f751.require_inputs()
    shim = argparse.Namespace(**{**vars(args), "arm": "R3L", "command": "step2"})
    f751.require_control(args=shim)
    manifest: dict[str, str] = {}
    for month in common.MONTHS:
        copy = k751.E750_STATS / f"{month}.npz"
        manifest[f"stats/B1/{month}.npz"] = common.sha256_of(path=copy)
        for seed in common.SEEDS:
            state = k751.E750_PRETRAINED / f"{month}_s{seed}.pt"
            if not state.exists():
                msg = f"{state} is missing"
                raise k751.ControlMissingError(msg)
            manifest[f"pretrained/{month}_s{seed}.pt"] = common.sha256_of(path=state)
    source = common.E751_DATA / "arm_R3L" / "inputs" / "w560"
    target = common.arm_dir(arm=args.arm) / "arm_R3L" / "inputs" / "w560"
    copied = 0
    for path in sorted(source.rglob("*")):
        if path.is_file():
            relative = path.relative_to(source)
            copy_verified(
                source=path, target=target / relative, manifest=manifest, key=f"w560/{relative}"
            )
            copied += 1
    body = {
        "arm": args.arm, "written_utc": datetime.now(tz=UTC).isoformat(),
        "w560_files": copied, "sha256": manifest,
    }  # fmt: skip
    path = common.arm_dir(arm=args.arm) / "checks" / "prepare_manifest.json"
    common.write_text_atomic(target=path, text=json.dumps(body, indent=1))
    print(
        f"arm {args.arm}: hashed {len(manifest) - copied} stage 1 files, copied {copied}",
        flush=True,
    )


def prepare_b(*, args: argparse.Namespace) -> None:
    """Hash experiment 760's arm R stage 1 files and compare them with experiment 750's.

    Phase B reads experiment 760's 25 folds x 10 seeds of stage 1 networks and the B1 scale of
    each fold in place. The manifest records their SHA-256, so the arm's fits name the stage 1
    states they started from. For the 12 folds that experiment 750 also stored (2025-11 to
    2026-10), the manifest also records whether each network and scale is byte-identical to
    experiment 750's; phase A's fits may be reused in phase B only where all are. Each arm builds
    its own expected-weather cache on its first step 2 (nothing is copied).

    A real run first checks that experiment 760 has stored everything that the later steps read
    (`ext.require_phase_b_requirements`: arm R's hidden-power networks of fold 2024-11, arm RL's
    forecasts of the known-answer folds, and the baselines), so a missing file stops the chain
    before any GPU time. The manifest also records the hidden-power networks' hashes.

    Args:
        args: The parsed command line; `arm` names the arm whose folder is filled.

    Raises:
        ControlMissingError: If a stage 1 file of experiment 760's arm R, or any other file that a
            real phase B run needs from experiment 760, is missing.
    """
    ext.require_inputs()
    if not args.smoke:
        ext.require_phase_b_requirements()
    ext.require_control(
        command="step2", months=list(common.MONTHS_B), seeds=list(common.SEEDS), hidden=False
    )
    work = ext.control_work(hidden=False)
    manifest: dict[str, str] = {}
    identical: dict[str, bool] = {}
    if not args.smoke:
        hidden_work = ext.control_work(hidden=True)
        month = common.HIDDEN_MONTH_B
        manifest[f"hidden/stats/B1/{month}.npz"] = common.sha256_of(
            path=hidden_work / "stats" / "B1" / f"{month}.npz"
        )
        manifest[f"hidden/pretrained/{month}_s0.pt"] = common.sha256_of(
            path=hidden_work / f"pretrained_{common.TAG}" / f"{month}_s0.pt"
        )
    for month in common.MONTHS_B:
        scale = work / "stats" / "B1" / f"{month}.npz"
        manifest[f"stats/B1/{month}.npz"] = common.sha256_of(path=scale)
        old_scale = k751.E750_STATS / f"{month}.npz"
        if old_scale.exists():
            identical[f"stats/B1/{month}.npz"] = (
                common.sha256_of(path=old_scale) == manifest[f"stats/B1/{month}.npz"]
            )
        for seed in common.SEEDS:
            state = work / f"pretrained_{common.TAG}" / f"{month}_s{seed}.pt"
            key = f"pretrained/{month}_s{seed}.pt"
            manifest[key] = common.sha256_of(path=state)
            old = k751.E750_PRETRAINED / f"{month}_s{seed}.pt"
            if old.exists():
                identical[key] = common.sha256_of(path=old) == manifest[key]
    body = {
        "arm": args.arm, "phase": "B", "written_utc": datetime.now(tz=UTC).isoformat(),
        "sha256": manifest, "identical_to_experiment_750": identical,
        "all_shared_files_identical": bool(identical) and all(identical.values()),
        "shared_files_compared": len(identical),
    }  # fmt: skip
    path = common.arm_dir(arm=args.arm) / "checks" / "prepare_manifest.json"
    common.write_text_atomic(target=path, text=json.dumps(body, indent=1))
    print(
        f"arm {args.arm}: hashed {len(manifest)} stage 1 files of experiment 760; "
        f"{sum(identical.values())} of {len(identical)} shared files equal experiment 750's",
        flush=True,
    )


def known_answer(*, args: argparse.Namespace) -> None:
    """Compare Ca0's forecasts with RL's on the gate folds and seeds, and write the gate file.

    Ca0 is Ca's code with the capacity weights pinned to zero, and Cb0 (phase B) is Cb's code
    with the solar branch pinned to zero, so each must reproduce RL (experiment 751's arm R3L in
    phase A, experiment 760's arm RL in phase B). The gate passes if the largest difference of
    any of the 13 quantiles, in shares of effective capacity, is at most `GATE_TOLERANCE` (1e-3).
    A pass above `GATE_EXPECTED` (1e-5) is reported as loose.

    Args:
        args: The parsed command line; the arm is Ca0 or Cb0, months and seeds are the gate's.

    Raises:
        ControlMissingError: In phase B, if experiment 760's arm RL has no forecast of a gate fold
            and seed yet (exit 6).
        GateFailedError: If the gate fails (outside a smoke run).
    """
    if args.arm not in {"Ca0", "Cb0"}:
        msg = f"the known-answer gate is Ca0's or Cb0's, not {args.arm}'s"
        raise common.PhaseBError(msg)
    control_folder = common.control_seed_preds13()
    try:
        require_control_forecasts(months=args.months, seeds=args.seeds)
    except ext.ControlMissingError as error:
        if not args.smoke:
            raise
        print(f"smoke run: the known-answer gate is skipped, {error}", flush=True)
        return
    keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
    columns = list(k740.DELIVERY_COLUMNS)
    differences: dict[str, float] = {}
    for month in args.months:
        for seed in args.seeds:
            name = f"{month}_s{seed}.parquet"
            ca0 = pl.read_parquet(common.seed_dir(arm=args.arm) / name).with_columns(
                pl.col("time_series_id").cast(pl.Int32)
            )
            control = pl.read_parquet(control_folder / name).with_columns(
                pl.col("time_series_id").cast(pl.Int32)
            )
            joined = ca0.join(control, on=keys, how="inner", suffix="_rl", validate="1:1")
            if joined.height != ca0.height or joined.height != control.height:
                msg = f"{name}: {args.arm} and RL hold different rows"
                raise k740.IsolationError(msg)
            worst = joined.select(
                *[(pl.col(q) - pl.col(f"{q}_rl")).abs().max() for q in columns]
            ).to_numpy()
            differences[f"{month}_s{seed}"] = float(np.max(worst))
    largest = max(differences.values())
    result = {
        "largest_quantile_difference": differences, "largest": largest,
        "tolerance": common.GATE_TOLERANCE, "expected": common.GATE_EXPECTED,
        "passed": bool(largest <= common.GATE_TOLERANCE),
        "loose": bool(largest > common.GATE_EXPECTED), "smoke": args.smoke,
        "arm": args.arm, "phase": common.phase(),
    }  # fmt: skip
    target = common.arm_dir(arm=args.arm) / "checks" / KNOWN_ANSWER_FILE
    common.write_text_atomic(target=target, text=json.dumps(result, indent=1))
    print(
        "known-answer gate:",
        {a: v for a, v in result.items() if a != "largest_quantile_difference"},
    )
    if result["passed"] and result["loose"]:
        print(
            f"WARNING: the known-answer gate is loose: largest {largest} > {common.GATE_EXPECTED}"
        )
    if not result["passed"] and not args.smoke:
        msg = f"the known-answer gate failed: largest difference {largest}"
        raise k751.GateFailedError(msg)


SOLAR_NORM_NAME: Final[str] = "solar_h_out"
"""The key of arm Cb's and Tb's bug-stop norm: the output layer (weight and bias) of `h`."""


def norm_names(*, arm: str) -> tuple[str, ...]:
    """Return the norms a saved network of an arm must hold: the three vectors, or `h`'s output."""
    return (SOLAR_NORM_NAME,) if arm in common.RAW_RATIO_ARMS else common.CAP_NAMES


def solar_output_layer(*, state: Any) -> str:
    """Return the name prefix of the output layer of `h` in a state dictionary.

    The layers of `h` are numbered inside the `Sequential`; the output layer is the one with the
    largest number.

    Args:
        state: A state dictionary, mapping parameter names to tensors.

    Returns:
        The name prefix of the output layer, `solar_h.` followed by the number of the output layer.

    Raises:
        ValueError: If the state holds no `solar_h.` weight.
    """
    numbers = {
        int(name.split(".")[1])
        for name in state
        if name.startswith(common.SOLAR_H_PREFIX) and name.endswith(".weight")
    }
    if not numbers:
        msg = "the state holds no solar_h weight"
        raise ValueError(msg)
    return f"{common.SOLAR_H_PREFIX}{max(numbers)}"


def state_norms(*, path: Path) -> dict[str, float]:
    """Return the bug-stop norms of a saved network (CPU).

    Args:
        path: A saved network.

    Returns:
        For a network with capacity vectors (arms Ca0, Ca, Ta), the Euclidean norm per vector. For
        a network with a solar branch (arms Cb0, Cb, Tb), `solar_h_out`: the norm of `h`'s output
        layer, weight and bias together. An empty mapping if the state has neither.
    """
    import torch  # ty: ignore[unresolved-import]

    state = torch.load(path, map_location="cpu")
    norms = {name: float(state[name].double().norm()) for name in common.CAP_NAMES if name in state}
    if any(name.startswith(common.SOLAR_H_PREFIX) for name in state):
        layer = solar_output_layer(state=state)
        parts = [state[f"{layer}.weight"].double().flatten(), state[f"{layer}.bias"].double()]
        norms[SOLAR_NORM_NAME] = float(torch.cat(parts).norm())
    return norms


def bug_stops(*, arm: str, label: str, norms: dict[str, float]) -> list[str]:
    """Return why a saved network breaks a bug stop (an empty list when none does).

    The gates Ca0 and Cb0 must hold exact zeros. For Ca and Ta, a norm of any of the three vectors
    below `CAP_NORM_STOP` means no gradient reached it. For Cb and Tb, a norm of `h`'s output
    layer below `CAP_NORM_STOP` means the same (the output layer starts at zero, so it is the
    weight that has to move first). The cap vectors are not Cb's and Tb's: they have none.

    Args:
        arm: The arm.
        label: The stage, fold, and seed, for the message.
        norms: The output of `state_norms`.

    Returns:
        One message per stop.
    """
    wanted = norm_names(arm=arm)
    if set(norms) != set(wanted):
        return [f"{label} holds the norms {sorted(norms)}, not {sorted(wanted)}"]
    if arm in {"Ca0", "Cb0"}:
        return [f"{arm} {label}: {n} is not exactly zero" for n, v in norms.items() if v != 0.0]
    small = sorted(n for n, v in norms.items() if v < common.CAP_NORM_STOP)
    return [f"{arm} {label}: {small} below 1e-6"] if small else []


def weights_log(*, args: argparse.Namespace) -> None:
    """Write every saved network's bug-stop norms, and apply the bug stops.

    Ca0's vectors and Cb0's output layer must be exactly zero after each stage. For Ca and Ta, the
    bug stop, pre-registered as `CAP_NORM_STOP`, is a norm below 1e-6 for ANY of the three vectors
    at any fold and seed, after stage 2 or after fine-tuning, which means no gradient reached that
    vector. For Cb and Tb, the same stop applies to the norm of `h`'s output layer.

    Args:
        args: The parsed command line.

    Raises:
        GateFailedError: If a stop fires (outside a smoke run).
    """
    work = common.work_dir(arm=args.arm)
    rows: list[dict[str, Any]] = []
    stops: list[str] = []
    for stage, pattern in STAGE_FILES.items():
        for month in args.months:
            for seed in args.seeds:
                path = work / pattern.format(tag=common.TAG, month=month, seed=seed)
                if not path.exists():
                    continue
                norms = state_norms(path=path)
                rows.append({"stage": stage, "month": month, "seed": seed, **norms})
                stops.extend(bug_stops(arm=args.arm, label=f"{stage} {month} s{seed}", norms=norms))
    target = common.arm_dir(arm=args.arm) / "checks" / "weights_log.json"
    common.write_text_atomic(
        target=target, text=json.dumps({"rows": rows, "stops": stops}, indent=1)
    )
    print(f"weights log: {len(rows)} networks, {len(stops)} stops", flush=True)
    if stops and not args.smoke:
        msg = f"the capacity vectors or the solar branch broke a bug stop: {stops[:5]}"
        raise k751.GateFailedError(msg)


# --- the capacity patch --------------------------------------------------------------------------


def refuse_pretraining(*_args: object, **_kwargs: object) -> None:
    """Raise: experiment 763 reuses experiment 750's stage 1 states and never pre-trains."""
    msg = "experiment 763 reuses experiment 750's stage 1 states and never pre-trains"
    raise k740.IsolationError(msg)


def never_improved(*, error: AssertionError) -> bool:
    """Return whether an `AssertionError` is `train`'s `assert best_state is not None`.

    The check reads the local `best_state` of the innermost frame, which must be a function called
    `train`; any other assertion failure is not a non-finite loss.

    Args:
        error: The error `e00574_fit.train` raised.

    Returns:
        True if the innermost frame is `train` and its `best_state` is None.
    """
    tb = error.__traceback__
    if tb is None:
        return False
    while tb.tb_next is not None:
        tb = tb.tb_next
    frame = tb.tb_frame
    return frame.f_code.co_name == "train" and frame.f_locals.get("best_state", 0) is None


@contextlib.contextmanager
def record_optimiser_groups(*, model: Any) -> Generator[None]:
    """Record the parameter groups of every `torch.optim.AdamW` built inside the block.

    The record goes to `GROUPS`: per group, the names of its parameters, its learning rate, and
    the weight decay, and the names of the parameters that are frozen when the optimiser is built.

    Args:
        model: The network whose parameter names label the groups.
    """
    import torch  # ty: ignore[unresolved-import]

    names = {id(q): name for name, q in model.named_parameters()}
    original = torch.optim.AdamW

    class Recording(original):  # ty: ignore[unsupported-base]
        """AdamW that notes which named parameters sit in which group."""

        def __init__(self, params: Any, **kwargs: Any) -> None:
            groups = [dict(g) for g in params]
            GROUPS["groups"] = [
                {
                    "names": [names.get(id(q), "?") for q in g["params"]],
                    "lr": g.get("lr", kwargs.get("lr")),
                }
                for g in groups
            ]
            GROUPS["weight_decay"] = kwargs.get("weight_decay")
            GROUPS["frozen"] = sorted(
                name for name, q in model.named_parameters() if not q.requires_grad
            )
            super().__init__(groups, **kwargs)

    torch.optim.AdamW = Recording  # ty: ignore[invalid-assignment]
    try:
        yield
    finally:
        torch.optim.AdamW = original


def trained_names(*, model: Any) -> tuple[str, ...]:
    """Return the names of the parameters that are new in an arm: its vectors, or its `h`.

    Args:
        model: The network.

    Returns:
        The three capacity vectors for `input` mode, every parameter of `solar_h` for `solar`.
    """
    if model.cap_mode == "solar":
        return tuple(n for n, _ in model.named_parameters() if n.startswith(common.SOLAR_H_PREFIX))
    return common.CAP_NAMES


def check_groups(
    *, expected_lr: float, expected_decay: float, names: tuple[str, ...] = common.CAP_NAMES
) -> dict[str, Any]:
    """Assert every new parameter sits in exactly one group, the first, at the normal rate.

    Args:
        expected_lr: `SPEC.lr`, the learning rate of the `normal` group.
        expected_decay: `e00510_common.WEIGHT_DECAY`.
        names: The names of the arm's new parameters (`trained_names`).

    Returns:
        The record of the groups, to go into the checks file.

    Raises:
        IsolationError: If a capacity vector is in no group or two groups, is not in the `normal`
            group, the group's rate or the weight decay differs, or a frozen parameter (a frozen
            encoder's) sits in any group.
    """
    groups = GROUPS.get("groups", [])
    frozen = GROUPS.get("frozen", [])
    for name in frozen:
        homes = [i for i, g in enumerate(groups) if name in g["names"]]
        if homes:
            msg = f"the frozen parameter {name} is in optimiser groups {homes}"
            raise k740.IsolationError(msg)
    for name in names:
        homes = [i for i, g in enumerate(groups) if name in g["names"]]
        if homes != [0]:
            msg = f"{name} is in groups {homes}, not exactly the normal group 0"
            raise k740.IsolationError(msg)
    if not math.isclose(groups[0]["lr"], expected_lr) or GROUPS["weight_decay"] != expected_decay:
        msg = f"the normal group has lr {groups[0]['lr']} and decay {GROUPS['weight_decay']}"
        raise k740.IsolationError(msg)
    return {"groups": groups, "weight_decay": GROUPS["weight_decay"], "frozen": frozen}


def z_of_rows(*, month: str, primary: np.ndarray, origin_idx: np.ndarray, arm: str) -> np.ndarray:
    """Return the dedicated column of rows for an arm.

    Arms Ca0, Ca, and Ta get `z`: the capacity or its line, standardised per series by the fold's
    statistics. Arms Cb0, Cb, and Tb get the raw ratio `r`, which no standardiser touches.
    """
    if arm in common.RAW_RATIO_ARMS:
        return cap.ratio_for_rows(
            lookup=load_lookup(), month=month, kind=common.Z_KIND_OF_ARM[arm], primary=primary,
            origin_idx=origin_idx,
        )  # fmt: skip
    return cap.z_for_rows(
        lookup=load_lookup(), month=month, kind=common.Z_KIND_OF_ARM[arm], primary=primary,
        origin_idx=origin_idx,
    )  # fmt: skip


def install_capacity_patch(  # noqa: PLR0915 - the patches are installed together
    *, e: ModuleType, args: argparse.Namespace
) -> None:
    """Install the capacity column and network on experiment 574's module `e`.

    Experiment 751's input and scaler patches are already installed. Afterwards, the rows a fold
    builder produces end in `z`, the network is `CapacityLagMdn` with arm R's `n_b1`, and stage 1
    loads strictly apart from the capacity vectors.

    Args:
        e: Experiment 574's fit module, imported through experiment 669's closure.
        args: The parsed command line.

    Raises:
        NanLossError: Later, from the patched training loop, if a fit's loss is not finite.
    """
    import e00763_model as net

    base = int(e.N_B1)
    CTX763["base_n_b1"] = base
    if e.SPEC.variant != "lagoff":
        msg = f"experiment 574's recipe is {e.SPEC.variant!r}, not the lag-offset recipe"
        raise k740.IsolationError(msg)
    arm = args.arm
    inner = e.finetune_b1_columns
    lookup = load_lookup()

    def finetune_b1_columns(
        *, month: str, primary: np.ndarray, origin_idx: np.ndarray, target_idx: np.ndarray
    ) -> np.ndarray:
        """Return arm R's B1 columns plus `z`, the standardised capacity at the row's origin."""
        left = inner(month=month, primary=primary, origin_idx=origin_idx, target_idx=target_idx)
        z = z_of_rows(month=month, primary=primary, origin_idx=origin_idx, arm=arm)
        kind = common.Z_KIND_OF_ARM[arm]
        if arm not in common.RAW_RATIO_ARMS:
            CTX763["standardisers"][month] = cap.fold_standardiser(
                lookup=lookup, month=month, kind=kind
            ).sha256
        held = lookup.for_rows(primary=primary, origin_idx=origin_idx)[1]
        CTX763["held"].setdefault(month, []).append(float(held.mean()) if len(held) else 0.0)
        if LOG_Z["on"]:
            Z_LOG.append(
                (month, np.array(primary, copy=True), np.array(origin_idx, copy=True), z.copy())
            )
        return np.concatenate([left, z[:, None]], axis=1)

    e.finetune_b1_columns = finetune_b1_columns  # ty: ignore[unresolved-attribute]
    e.pretrain_b1_columns = refuse_pretraining  # ty: ignore[unresolved-attribute]
    e.pretrain_wt = refuse_pretraining  # ty: ignore[unresolved-attribute]
    e.N_B1 = base + net.N_Z_COLUMNS  # ty: ignore[unresolved-attribute]

    def new_model(*, n_primaries: int, stage: str = "ft") -> Any:
        """Return an untrained capacity network with the expected-input table."""
        model = net.CapacityLagMdn(
            n_primaries=n_primaries, stage=stage, n_knots=e.KNOTS, n_b1=base,
            cap_mode=common.CAP_MODE_OF_ARM[arm],
        )  # fmt: skip
        model.table = e.CTX.get(f"table_{stage}")
        return model

    def load_pretrained_fresh(*, model: Any, path: Path) -> None:
        """Load experiment 750's stage 1 state, then experiment 574's fresh mixer."""
        net.load_pretrained_fresh(e=e, model=model, path=path)

    e.new_model = new_model  # ty: ignore[unresolved-attribute]
    e.load_pretrained_fresh = load_pretrained_fresh  # ty: ignore[unresolved-attribute]
    trainer = e.train

    def train(**kwargs: Any) -> tuple[int, float]:
        """Train as experiment 751's loop does, record the optimiser groups, stop on a NaN loss."""
        model = kwargs["model"]
        try:
            with record_optimiser_groups(model=model):
                epochs, best = trainer(**kwargs)
        except AssertionError as error:
            if not never_improved(error=error):
                raise
            msg = "no epoch had a finite validation loss"
            raise common.NanLossError(msg) from error
        if not math.isfinite(best):
            msg = f"the best validation loss is {best}"
            raise common.NanLossError(msg)
        if model.cap_mode in {"input", "solar"}:
            record = check_groups(
                expected_lr=e.SPEC.lr, expected_decay=e.c.WEIGHT_DECAY,
                names=trained_names(model=model),
            )  # fmt: skip
            f740.CHECKS["optimiser_groups"] = record
        elif model.cap_mode == "solar_zero":
            net.assert_solar_zero(model=model)
        else:
            net.assert_cap_zero(model=model)
        return epochs, best

    e.train = train  # ty: ignore[unresolved-attribute]


# --- the capacity origin test --------------------------------------------------------------------


def independent_z(
    *, month: str, kind: str, primary: np.ndarray, origin_idx: np.ndarray
) -> np.ndarray:
    """Recompute `z` with loops over rows and origins, sharing no code with the tables."""
    lookup = load_lookup()
    start = cap.us_of(moment=common.WINDOW_START) + common.ORIGIN_HOUR_UTC * 3_600_000_000
    stop = cap.cutoff_us_of(month=month) - int(common.CUTOFF_AGE.total_seconds() * 1_000_000)
    days = list(range(start, stop + 1, cap.DAY_US))
    c0_us, c1_us = cap.us_of(moment=common.WINDOW_START), cap.cutoff_us_of(month=month)
    out = np.empty(len(origin_idx), dtype=np.float64)
    stats: dict[int, tuple[float, float]] = {}
    for index, series in enumerate(common.PRIMARY_SERIES):
        table = lookup.tables[series]
        c0, c1 = (
            cap.lookup_loop(table=table, at_us=c0_us),
            cap.lookup_loop(table=table, at_us=c1_us),
        )

        def source(at: int, *, table: Any = table, c0: float = c0, c1: float = c1) -> float:
            if kind == "capacity":
                return cap.lookup_loop(table=table, at_us=at)
            fraction = min(max((at - c0_us) / (c1_us - c0_us), 0.0), 1.0)
            return c0 + (c1 - c0) * fraction

        values = [source(at) for at in days]
        mean = sum(values) / len(values)
        std = math.sqrt(sum((v - mean) ** 2 for v in values) / len(values))
        stats[index] = (mean, std)
        for row in np.nonzero(primary == index)[0]:
            at = common.GRID_START_US + int(origin_idx[row]) * common.STEP_US
            out[row] = (source(at) - mean) / std
    return out.astype(np.float32)


def independent_ratio(
    *, month: str, kind: str, primary: np.ndarray, origin_idx: np.ndarray
) -> np.ndarray:
    """Recompute the raw ratio `r` of arms Cb and Tb with loops, sharing no code with the tables.

    Arm Cb's ratio is the capacity at the origin over the capacity at the fold's cut-off. Arm Tb's
    is a straight line in time from that ratio at the start of the stage 2 window to 1 at the
    cut-off, held at the ends.
    """
    lookup = load_lookup()
    c0_us, c1_us = cap.us_of(moment=common.WINDOW_START), cap.cutoff_us_of(month=month)
    out = np.empty(len(origin_idx), dtype=np.float64)
    for index, series in enumerate(common.PRIMARY_SERIES):
        table = lookup.tables[series]
        at_cut = cap.lookup_loop(table=table, at_us=c1_us)
        r_start = cap.lookup_loop(table=table, at_us=c0_us) / at_cut
        for row in np.nonzero(primary == index)[0]:
            at = common.GRID_START_US + int(origin_idx[row]) * common.STEP_US
            if kind == "capacity":
                out[row] = cap.lookup_loop(table=table, at_us=at) / at_cut
            else:
                fraction = min(max((at - c0_us) / (c1_us - c0_us), 0.0), 1.0)
                out[row] = r_start + (1.0 - r_start) * fraction
    return out.astype(np.float32)


def sample_rows(*, primary: np.ndarray, origin_idx: np.ndarray, limit: int = 600) -> np.ndarray:
    """Return row positions covering the first row of up to `limit` origins per primary."""
    chosen: list[int] = []
    for index in (0, 1):
        rows = np.nonzero(primary == index)[0]
        _, first = np.unique(origin_idx[rows], return_index=True)
        picks = rows[np.sort(first)]
        step = max(1, len(picks) // limit)
        chosen.extend(picks[::step].tolist())
    return np.array(sorted(chosen), dtype=np.int64)


def cap_origin_test(  # noqa: PLR0912, PLR0915 - one block per assertion
    *, f669: ModuleType, args: argparse.Namespace
) -> None:
    """Run experiment 740's checks, then assert the origin-time rules of the capacity column.

    For every month, the rows the fold builder gives the fine-tuning and test sets are checked: the
    `z` column equals a recomputation by loops (the capacity read at the origin with the end of the
    half-hour at or before the origin; the origin is the network's native 09:00 UTC origin, and `z`
    is the same at 12:00 UTC of the same day), the standardiser's hash equals its recomputation from
    pre-cut-off origins, no window origin is at or after the cut-off minus 3.5 hours, and the last
    column of every test row is `z`. The `origin_idx` the patch received for the test rows equals
    `origin_idx_of(us=test.origin)`. The rows that step 2 builds on the long window are not
    covered. A negative control on fold 2025-01 shows that a lookup at the
    valid time would read other capacities than the lookup at the origin.

    Args:
        f669: Experiment 669's fold module, installed for the arm.
        args: The parsed command line.

    Raises:
        IsolationError: If any check fails.
    """
    e = f669.e
    kind = common.Z_KIND_OF_ARM[args.arm]
    raw = args.arm in common.RAW_RATIO_ARMS
    lookup = load_lookup()
    control = cap.negative_control(lookup=lookup)
    if control["rows_that_differ"] <= 0:
        msg = (
            "the negative control of fold 2025-01 found no row whose capacity depends on the clock"
        )
        raise k740.IsolationError(msg)
    clean = e.c.clean_stack()
    report: dict[str, Any] = {"negative_control": control}
    LOG_Z["on"] = True
    for month in args.months:
        Z_LOG.clear()
        mr = e.k.build_month(month=month, clean=clean)
        train_calls = list(Z_LOG)
        Z_LOG.clear()
        test = e.data.build_test(month=month, standardiser=mr.base.standardiser)
        test_calls = list(Z_LOG)
        if not train_calls or not test_calls:
            msg = f"{month}: the fold builder did not call the capacity patch for both row sets"
            raise k740.IsolationError(msg)
        rows = {"train": 0, "test": 0}
        for label, calls in (("train", train_calls), ("test", test_calls)):
            for _month, primary, origin_idx, z in calls:
                pick = sample_rows(primary=primary, origin_idx=origin_idx)
                recompute = independent_ratio if raw else independent_z
                expected = recompute(
                    month=month, kind=kind, primary=primary[pick], origin_idx=origin_idx[pick]
                )
                if not np.allclose(z[pick], expected, rtol=0, atol=1e-5):
                    msg = f"{month}: {label} rows' z differs from the recomputation"
                    raise k740.IsolationError(msg)
                rows[label] += len(z)
        recomputed = None
        if not raw:
            window = cap.window_origins_us(month=month)
            latest = cap.cutoff_us_of(month=month) - int(common.CUTOFF_AGE.total_seconds() * 1e6)
            if window.max() > latest:
                msg = f"{month}: a standardiser origin is after the cut-off minus 3.5 hours"
                raise k740.IsolationError(msg)
            recomputed = cap.fold_standardiser(lookup=lookup, month=month, kind=kind).sha256
            if recomputed != CTX763["standardisers"][month]:
                msg = f"{month}: the standardiser's hash differs from its recomputation"
                raise k740.IsolationError(msg)
        elif month in CTX763["standardisers"]:
            msg = f"{month}: arm {args.arm} carries the raw ratio, but a standardiser was applied"
            raise k740.IsolationError(msg)
        origin_seen = np.concatenate([c[2] for c in test_calls])
        if not np.array_equal(origin_seen, e.origin_idx_of(us=test.origin)):
            msg = f"{month}: the test rows' origin_idx is not the grid index of their origin"
            raise k740.IsolationError(msg)
        primary_seen = np.concatenate([c[1] for c in test_calls])
        if not np.array_equal(primary_seen, test.primary):
            msg = f"{month}: the capacity patch saw other primaries than the test rows hold"
            raise k740.IsolationError(msg)
        z_last = np.concatenate([c[3] for c in test_calls])
        if not np.array_equal(test.x[:, -1], z_last):
            msg = f"{month}: the last column of the test rows is not z"
            raise k740.IsolationError(msg)
        report[month] = {**rows, "standardiser_sha256": recomputed}
        print(f"capacity origin test {month}: {report[month]}", flush=True)
        del mr, test
        import torch  # ty: ignore[unresolved-import]

        torch.cuda.empty_cache()
    LOG_Z["on"] = False
    Z_LOG.clear()
    f740.CHECKS["cap_origin_test"] = report


# --- the readout variants and the hidden gate ----------------------------------------------------


def readout_variants(*, f669: ModuleType, args: argparse.Namespace) -> None:
    """Read Ca's saved networks out with the capacity held at the cut-off, and times 1.2.

    The test rows' last column (`z`) is replaced by `z_for_rows(..., variant)`; every other column
    is Ca's. The forecasts go to `seed_preds13_cut` and `seed_preds13_plus20`, one Parquet file per
    fold and seed, with the 13 delivery levels and the mixture mean.

    Args:
        f669: Experiment 669's fold module, installed for the arm.
        args: The parsed command line; `variants` names the readouts.

    Raises:
        IsolationError: If a test row's `z` is not the capacity at its origin before replacement.
    """
    import torch  # ty: ignore[unresolved-import]

    e = f669.e
    clean = e.c.clean_stack()
    work = Path(f669.W)
    lookup = load_lookup()
    for month in args.months:
        mr = e.k.build_month(month=month, clean=clean)
        test = e.data.build_test(month=month, standardiser=mr.base.standardiser)
        lo, hi = e.k.window_of(month=month, cadence=e.CADENCE, index=0)
        sel = np.nonzero((test.origin >= lo) & (test.origin < hi))[0]
        x, primary = test.x[sel], test.primary[sel]
        origin, valid = test.origin[sel], test.valid[sel]
        origin_idx = e.origin_idx_of(us=origin)
        base_z = cap.z_for_rows(
            lookup=lookup, month=month, kind="capacity", primary=primary, origin_idx=origin_idx
        )
        if not np.array_equal(x[:, -1], base_z):
            msg = f"{month}: the test rows' z is not Ca's capacity at the origin"
            raise k740.IsolationError(msg)
        keys = f740.keys_frame(e=e, primary=primary, origin=origin, valid=valid)
        for variant in args.variants:
            changed = x.copy()
            changed[:, -1] = cap.z_for_rows(
                lookup=lookup, month=month, kind="capacity", primary=primary,
                origin_idx=origin_idx, variant=variant,
            )  # fmt: skip
            for seed in args.seeds:
                model = e.new_model(n_primaries=len(mr.base.target_mean)).to(args.device)
                state = torch.load(
                    work / "models" / common.TAG / f"{month}_d0_s{seed}.pt",
                    map_location=args.device,
                )
                model.load_state_dict(state)
                model.eval()
                model.table = e.CTX["table_ft"]
                q13, _q11, mixture_mean = f740.read_out(
                    e=e, model=model, x=changed, primary=primary, rows=mr.base, device=args.device
                )  # fmt: skip
                frame = keys.hstack(
                    pl.DataFrame(q13, schema=list(k740.DELIVERY_COLUMNS), orient="row")
                ).with_columns(mean=pl.Series(mixture_mean))
                target = work / f"seed_preds13_{variant}" / common.TAG / f"{month}_s{seed}.parquet"
                f740.write_frame(frame=frame, target=target)
                print(f"read out {variant} {month} s{seed}: {frame.height:,} rows", flush=True)
                del model
        del mr, test
        torch.cuda.empty_cache()


def hidden_compare(*, f669: ModuleType, args: argparse.Namespace) -> None:
    """Run the hidden-power gate on one fold (2025-11; 2026-03 in a smoke run), seed 0.

    The hidden run must equal the real run: the gate passes if the largest difference of any
    quantile is at most `GATE_TOLERANCE` (1e-3) and the B1 scales are exactly equal. A difference
    above `GATE_EXPECTED` (1e-5) prints a warning and is marked loose, because GPU run-to-run noise
    is not controlled.

    The hidden run set every power reading from the cut-off on to NaN. The capacity
    comes from PV_Live, not from the readings, so the gate tests that training read no reading at
    or after the cut-off. The 11-level forecasts of the hidden run's fine-tuned network are
    compared with the assembled real forecasts, and the two runs' step 2 and fine-tuned weights
    with each other. The two runs' B1 scales must be exactly equal.

    Args:
        f669: Experiment 669's fold module, installed for the arm.
        args: The parsed command line.

    Raises:
        GateFailedError: If the largest quantile difference exceeds 1e-3 or the B1 scales
            differ (outside a smoke run).
    """
    import torch  # ty: ignore[unresolved-import]

    month, seed = args.months[0], common.HIDDEN_SEED
    if month != common.hidden_month(smoke=args.smoke):
        msg = f"the hidden-power gate runs on fold {common.hidden_month(smoke=args.smoke)}"
        raise k740.IsolationError(msg)
    args.months, args.seeds, args.rows, args.variants = [month], [seed], "test", ["base"]
    shim = argparse.Namespace(**{**vars(args), "arm": "R3L"})
    work = Path(f669.W)
    hidden = common.run_root(arm=args.arm) / "hidden_gate" / "work" / k740.GROUP
    differences = f740.readout(
        f669=f669, args=shim, model_dir=hidden / "models" / k740.TAG, out_suffix="_hidden"
    )
    weights = {}
    pairs = {
        "step2": f"step2/{k740.TAG}/{month}_s{seed}.pt",
        "finetune": f"models/{k740.TAG}/{month}_d0_s{seed}.pt",
    }
    for label, name in pairs.items():
        a = torch.load(work / name, map_location="cpu")
        b = torch.load(hidden / name, map_location="cpu")
        weights[label] = max(float((a[n].double() - b[n].double()).abs().max()) for n in a)
    real_b1 = np.load(f669.e.stats_file(month=month))
    hidden_b1 = np.load(hidden / "stats" / "B1" / f"{month}.npz")
    b1_equal = bool(
        np.array_equal(real_b1["mean"], hidden_b1["mean"])
        and np.array_equal(real_b1["std"], hidden_b1["std"])
    )
    largest = max(differences.values())
    result = {
        "largest_quantile_difference": differences, "largest_weight_difference": weights,
        "b1_scales_equal": b1_equal, "largest": largest, "tolerance": common.GATE_TOLERANCE,
        "loose": bool(largest > common.GATE_EXPECTED),
        "passed": bool(largest <= common.GATE_TOLERANCE and b1_equal),
    }  # fmt: skip
    f740.CHECKS["hidden_gate"] = result
    print("hidden-power gate:", result, flush=True)
    if result["loose"]:
        print(
            f"WARNING: hidden-power difference {largest:.2e} exceeds {common.GATE_EXPECTED:.0e}; "
            "GPU run-to-run noise is the likely cause (the gate fails only above 1e-3)",
            flush=True,
        )
    if not result["passed"] and not args.smoke:
        msg = f"arm {args.arm}: the hidden-power gate failed: {result}"
        raise k751.GateFailedError(msg)


# --- the command ---------------------------------------------------------------------------------


def check_saved_states(*, args: argparse.Namespace, stage: str) -> None:
    """Check the saved networks of a stage that just ran: Ca0 exactly zero, Ca and Ta not stuck."""
    if args.arm not in common.ARMS:
        return
    weights_log(args=args)
    _ = stage


STAGE_OF_B: Final[dict[str, str]] = {"step2": "step2", "fit": "finetune"}
"""The stage name `recording_train` files each phase B command's loss history under."""


def check_stage1_hashes(*, e: Any, args: argparse.Namespace, control_hidden: bool) -> None:
    """Check each linked stage 1 file against the hash that `prepare` recorded (phase B).

    Step 2 and the fine-tune read arm R's B1 scale of each fold through a link, and step 2 reads
    arm R's stage 1 network of each fold and seed. This hashes each file that the link points at
    and compares it with `prepare_manifest.json`, so a stage 1 file that changed after `prepare`
    stops the run.

    Args:
        e: Experiment 574's module (its `stats_file` and `pretrained_dir` give the link paths).
        args: The parsed command line.
        control_hidden: Whether the run reads arm R's hidden-power networks.

    Raises:
        ControlMissingError: If `prepare` has not written the manifest for this arm.
        IsolationError: If a linked file is missing from the manifest or its hash differs.
    """
    if args.command not in {"step2", "fit"}:
        return
    path = common.arm_dir(arm=args.arm) / "checks" / "prepare_manifest.json"
    if not path.exists():
        msg = f"{path} is missing; run `prepare --arm {args.arm}` first"
        raise ext.ControlMissingError(msg)
    recorded = json.loads(path.read_text())["sha256"]
    prefix = "hidden/" if control_hidden else ""
    wrong: list[str] = []
    for month in args.months:
        pairs = [(f"{prefix}stats/B1/{month}.npz", Path(e.stats_file(month=month)))]
        if args.command == "step2":
            pairs += [
                (
                    f"{prefix}pretrained/{month}_s{seed}.pt",
                    Path(e.pretrained_dir()) / f"{month}_s{seed}.pt",
                )
                for seed in args.seeds
            ]
        for key, linked in pairs:
            if recorded.get(key) != common.sha256_of(path=linked):
                wrong.append(key)
    if wrong:
        msg = f"stage 1 files differ from prepare_manifest.json (or are not in it): {wrong[:5]}"
        raise k740.IsolationError(msg)
    print(f"checked {len(args.months)} fold(s) of stage 1 hashes against the manifest", flush=True)


def run_b(*, args: argparse.Namespace) -> None:  # noqa: PLR0912, PLR0915 - one branch per command
    """Phase B: install the copy of experiment 760's arm RL process, the capacity patch, and run.

    Experiment 760's patches (`e00763_ext760`) replace experiment 751's: the grid ends on
    2026-12-19, the 25 folds replace experiment 669's months, and every input is experiment 760's.
    Stage 1 is arm R's of experiment 760, linked per fold and seed. Experiment 760's input data
    folder and arm R's folder are only read.

    Args:
        args: The parsed command line.

    Raises:
        IsolationError: If `E00740_ROOT` is not the arm's root, or a hidden run is not flagged.
        ControlMissingError: If experiment 760's inputs or arm R's files are missing (exit 6).
    """
    arm_root = common.arm_dir(arm=args.arm)
    if k740.experiment_root().resolve() != arm_root.resolve():
        msg = f"E00740_ROOT ({k740.experiment_root()}) must be the arm's root {arm_root}"
        raise k740.IsolationError(msg)
    f740.STATE["smoke"] = args.smoke
    if os.environ.get("E00669_HIDE", "0") == "1" and not args.hidden:
        msg = "E00669_HIDE=1 is set outside the hidden run"
        raise k740.IsolationError(msg)
    os.environ["E00669_HIDE"] = "1" if args.hidden else "0"
    base = common.run_root(arm=args.arm)
    root = base / "hidden_gate" if args.hidden else base
    ext.require_inputs()
    control_hidden = ext.control_hidden(hidden=args.hidden, smoke=args.smoke)
    if args.command == "testrows-link":
        ext.link_test_rows(root=root)
        print(f"linked {root / 'inputs' / 'raw_test'}", flush=True)
        return
    ext.require_control(
        command=args.command, months=args.months, seeds=args.seeds, hidden=control_hidden
    )
    ext.link_test_rows(root=root)
    import e00633_common as k633  # ty: ignore[unresolved-import]

    k633.GRID_END = ext.GRID_END  # ty: ignore[invalid-assignment]  # before install_arm's redirect
    k740.observed_path = lambda *, arm: common.E760_INPUTS / "observed.parquet"
    k740.install_arm(arm="R", e00669_root=root)
    before = k740.shared_listing()
    started = time.monotonic()
    ext.patch_e669_common()
    f669 = f740.load_closure(args=args)
    e = f669.e
    ext.patch_inputs(e=e, root=root)
    cache = Path(e.W560) / "expected" / "expected_ft_cols.npy"
    if args.hidden and args.command == "fit" and not cache.exists():
        msg = "the hidden run reads its expected-weather cache; run its step 2 first"
        raise k740.IsolationError(msg)
    e.train = f740.recording_train
    if args.hidden:
        f740.hide_from_cap(e=e, month=args.months[0])
    f740.STATE["history"] = Path(f669.W) / "loss_history"
    f740.STATE["stage"] = STAGE_OF_B.get(args.command, args.command)
    f740.install_build_month_recorder(e=e, arm="R")
    ext.install_scalers(e=e, control=ext.control_root(hidden=control_hidden), smoke=args.smoke)
    ext.record_cams_finite(e=e)
    ext.install_fine_tune_log(e=e)
    ext.link_control(
        e=e, command=args.command, months=args.months, seeds=args.seeds, hidden=control_hidden
    )
    check_stage1_hashes(e=e, args=args, control_hidden=control_hidden)
    install_capacity_patch(e=e, args=args)
    ext.check_isolation(f669=f669, arm=args.arm, base=base, hidden=args.hidden, attributes={})
    clean = e.c.clean_stack()
    k740.assert_d1_sign(arm="R", d1_mean=float(np.nanmean(clean[0])), what="clean_stack() row")
    del clean
    command = args.command
    if command == "import-check":
        print(f"arm {args.arm}: phase B import check passed", flush=True)
        k740.assert_shared_unchanged(before=before)
        return
    if command == "step2":
        ext.step2_long(e=e, args=args)
    elif command == "fit":
        ext.fit_all(e=e, args=args)
    elif command == "assemble":
        f669.assemble()
    elif command == "readout":
        differences = f740.readout(
            f669=f669, args=args, model_dir=Path(f669.W) / "models" / k740.TAG, out_suffix=""
        )
        f740.CHECKS["readout_largest_difference_from_stored_11_levels"] = differences
        if differences and max(differences.values()) > f740.READOUT_MATCH:
            msg = f"the 11-level readout differs from the stored forecasts: {differences}"
            raise k740.IsolationError(msg)
    elif command == "readout-variants":
        readout_variants(f669=f669, args=args)
    elif command == "cap-origin-test":
        f740.origin_test(f669=f669)
        cap_origin_test(f669=f669, args=args)
    elif command == "hidden-compare":
        hidden_compare(f669=f669, args=args)
    else:
        f740.origin_test(f669=f669)
    f740.record_b1_scales(e=e, months=args.months)
    f740.CHECKS["e760"] = {m: ext.scaler_digest_record(e=e, month=m) for m in args.months}
    f740.CHECKS["e763"] = {
        "arm": args.arm, "phase": "B", "standardiser_sha256": dict(CTX763["standardisers"]),
        "held_share_of_rows": {m: float(np.mean(v)) for m, v in CTX763["held"].items()},
        "cams_finite_values_by_stage_and_fold": {
            stage: {m: {"finite": t[0], "values": t[1]} for m, t in by.items()}
            for stage, by in ext.CAMS_FINITE.items()
        },
    }  # fmt: skip
    f740.CHECKS["seconds"] = round(time.monotonic() - started, 1)
    f740.write_checks(args=args)
    k740.assert_shared_unchanged(before=before)
    if command in {"step2", "fit"}:
        check_saved_states(args=args, stage=command)
    if command in {"readout", "readout-variants"} and args.rows == "test" and not args.hidden:
        counts = ext.prune(
            work=Path(f669.W),
            checks=Path(os.environ["E00669_ROOT"]) / "checks",
            months=args.months,
            seeds=args.seeds,
            keep=frozenset(
                {(common.hidden_month(smoke=args.smoke), common.HIDDEN_SEED)}
                if args.arm in {"Ca", "Cb"}
                else set()
            ),
        )
        print(f"pruned files no later step reads: {counts}", flush=True)


def run(*, args: argparse.Namespace) -> None:  # noqa: PLR0912, PLR0915 - one branch per command
    """Gate the command, install the arm, import the closure, patch it, and run the command."""
    gate(args=args)
    command = args.command
    if command == "capacity-tables":
        lookup = load_lookup()
        folder = cap.write_tables(lookup=lookup, months=common.phase_months())
        print(f"wrote the capacity tables under {folder}", flush=True)
        print(json.dumps(cap.validation_report(lookup=lookup), indent=1, default=str))
        return
    if command == "prepare":
        prepare(args=args)
        return
    if command == "known-answer":
        known_answer(args=args)
        return
    if command == "weights-log":
        weights_log(args=args)
        return
    if common.is_phase_b():
        run_b(args=args)
        return
    arm_root = common.arm_dir(arm=args.arm)
    os.environ["E751_ROOT"] = str(arm_root)
    if k740.experiment_root().resolve() != arm_root.resolve():
        msg = f"E00740_ROOT ({k740.experiment_root()}) must be the arm's root {arm_root}"
        raise k740.IsolationError(msg)
    f740.STATE["smoke"] = args.smoke
    if os.environ.get("E00669_HIDE", "0") == "1" and not args.hidden:
        msg = "E00669_HIDE=1 is set outside the hidden run"
        raise k740.IsolationError(msg)
    os.environ["E00669_HIDE"] = "1" if args.hidden else "0"
    f751.require_inputs()
    base = k751.arm_root(arm="R3L")
    root = base / "hidden_gate" if args.hidden else base
    k740.observed_path = lambda *, arm: k751.E740_OBSERVED
    k740.install_arm(arm="R", e00669_root=root)
    before = k740.shared_listing()
    started = time.monotonic()
    if command == "testrows":
        f740.run_testrows(arm="R")
        k740.assert_shared_unchanged(before=before)
        return
    shim = argparse.Namespace(**{**vars(args), "arm": "R3L"})
    f751.require_control(args=shim)
    f669 = f740.load_closure(args=shim)
    e = f669.e
    if k740.TAG != common.TAG or e.SPEC.tag != common.TAG:
        msg = f"the network tag is {e.SPEC.tag}, not {common.TAG}"
        raise k740.IsolationError(msg)
    f751.patch_inputs(e=e, arm="R3L", command=command)
    e.train = f740.recording_train
    if args.hidden:
        f740.hide_from_cap(e=e, month=args.months[0])
    f740.STATE["history"] = Path(f669.W) / "loss_history"
    f740.STATE["stage"] = f751.STAGE_OF.get((command, "R3L"), command)
    f740.install_build_month_recorder(e=e, arm="R")
    f751.install_scalers(e=e)
    f751.install_fine_tune_log(e=e)
    f751.link_control(e=e, args=shim)
    install_capacity_patch(e=e, args=args)
    f751.check_isolation(f669=f669, args=shim)
    clean = e.c.clean_stack()
    k740.assert_d1_sign(arm="R", d1_mean=float(np.nanmean(clean[0])), what="clean_stack() row")
    del clean
    if command == "step2":
        f751.step2_long(e=e, args=shim)
    elif command == "fit":
        f751.fit_all(e=e, args=shim)
    elif command == "assemble":
        f669.assemble()
    elif command == "readout":
        differences = f740.readout(
            f669=f669, args=shim, model_dir=Path(f669.W) / "models" / k740.TAG, out_suffix=""
        )
        f740.CHECKS["readout_largest_difference_from_stored_11_levels"] = differences
        if differences and max(differences.values()) > f740.READOUT_MATCH:
            msg = f"the 11-level readout differs from the stored forecasts: {differences}"
            raise k740.IsolationError(msg)
    elif command == "readout-variants":
        readout_variants(f669=f669, args=args)
    elif command == "cap-origin-test":
        f740.origin_test(f669=f669)
        cap_origin_test(f669=f669, args=args)
    elif command == "hidden-compare":
        hidden_compare(f669=f669, args=args)
    else:
        f740.origin_test(f669=f669)
    f740.record_b1_scales(e=e, months=args.months)
    f740.CHECKS["e763"] = {
        "arm": args.arm, "standardiser_sha256": dict(CTX763["standardisers"]),
        "held_share_of_rows": {m: float(np.mean(v)) for m, v in CTX763["held"].items()},
    }  # fmt: skip
    f740.CHECKS["seconds"] = round(time.monotonic() - started, 1)
    f740.write_checks(args=args)
    k740.assert_shared_unchanged(before=before)
    if command in {"step2", "fit"}:
        check_saved_states(args=args, stage=command)


def main() -> None:
    """Parse the arguments and run the command under experiment 751's failure guard.

    A missing marker exits 5, a gate or bug stop exits 4, and a non-finite loss writes a failure
    record and exits with `NAN_LOSS_EXIT`, which differs from the launcher's busy-GPU code.
    """
    args = parse_args()
    arm = args.arm or "Ca0"
    phase = f"fit {args.command} {arm} {' '.join(args.months)}"

    def work() -> None:
        try:
            run(args=args)
        except common.GateError as error:
            print(f"REFUSED: {error}", file=sys.stderr, flush=True)
            raise SystemExit(common.MISSING_MARKER_EXIT) from error
        except common.PhaseBError as error:
            print(f"REFUSED: {error}", file=sys.stderr, flush=True)
            raise SystemExit(common.FAILED_EXIT) from error
        except common.NanLossError as error:
            record = k740.write_failure_record(
                folder=k740.experiment_root() / "logs", phase=phase, arm=arm, error=error
            )
            print(f"NAN LOSS: {phase}; record {record}", file=sys.stderr, flush=True)
            raise SystemExit(common.NAN_LOSS_EXIT) from error

    raise SystemExit(k751.run_guarded(phase=phase, arm=arm, main=work))


if __name__ == "__main__":
    main()
