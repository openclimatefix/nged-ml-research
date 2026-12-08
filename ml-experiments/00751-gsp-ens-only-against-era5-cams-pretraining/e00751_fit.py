"""Experiment 751: fits and readouts of arm O (ENS only) and arm R3L (long step 2) (GPU).

The process runs experiment 740's reviewed code (`e00740_common`, `e00740_fit`) over experiment
669's import closure, with the patches below, each made at call time or right after the closure is
imported (`e00669_fold.install` overwrites them at import):

- `e00633_common.redirect` (via `e00740_common.install_arm`) points the observed power at
  experiment 740's arm R grid; `e00740_common.observed_path` is patched to return that file;
- `e00397_prep.RAW_DIR`, `e00397_prep.SUMMARY_DIR`, `e00437_features.TRAILING_DIR`, and
  `e00410_stale_predict.FLAGGED_KEYS` point at this experiment's inputs (`e00751_inputs.py`);
- `e00574_fit.W560`, the cache of `e00560_data.raw_table`, is a fresh folder under the arm's root;
- `e00574_fit.train` is experiment 740's `recording_train`, and `e00574_fit.fine_tune` is wrapped to
  add the scalers' hashes and the knot summary to its log;
- `e00511_common.build_month`, `e00428_data.build_fold`, and `e00572_lags.lag_stats` are wrapped so
  that every row set of the two new arms is standardised with arm R3's scalers (computed once per
  fold with experiment 633's raw rows and experiment 398's flags, as arm R3 built them), and the
  wrapper asserts byte equality of every scaler with arm R3's; a 730-day build reads experiment
  633's matrices, and its rows must hash equal to arm R3's;
- `e00397_prep.WINDOW_DAYS` and `e00510_common.WINDOW_DAYS` are set to the long window only while
  arm O's stage A (`step2 --arm O`) or arm R3L's step 2 (`step2 --arm R3L`) builds and selects its
  rows, and are restored before the fine-tune.

Commands (every command takes `--arm`; `R3` is arm R3, read out from experiment 750's networks):

- `import-check` (CPU): imports the closure, checks every imported attribute, runs the isolation
  asserts.
- `testrows` (CPU): experiment 669's test matrices of the two GSP sites under the arm's root.
- `step2`: arm O's stage A (`ft`-stage network, random weights, every part and every knot
  trainable, flat weights) or arm R3L's step 2 (experiment 750's pre-trained network, experiment
  740's step 2) on the long window. Stage A's weights go to `stageA/`, and the same weights with the
  knots split for the stage-B network go where `fit_arm` reads step 2 (`step2/K_LG35_B1/`).
- `fit`: experiment 740's fine-tune (`e00574_fit.fit_arm`) from those weights, on 730 days.
- `assemble`, `readout`, `origin-test`, `hidden-compare`: as in experiment 740 (`readout` writes the
  13 delivery levels, `hidden-compare` is the hidden-power gate on fold 2026-03, seed 0, for which
  `step2` and `fit` run with `--hidden`).
- `climreadout`: prediction only, days 6 to 13, with the 14 ENS columns replaced by their UTC month
  by half-hour-of-day mean over the fold's 730-day fine-tune rows at the series' cell.

Usage: python e00751_fit.py COMMAND --arm {O|R3L|R3} [--months ...] [--seeds ...] [--smoke]
    [--hidden] [--rows {test|validation}]

Exit codes: 0 done; 3 failed; 4 a gate failed; 5 a review marker is missing or stale; 6 experiment
750's stored networks or the inputs are missing; 75 and 76 are the launcher's (GPU busy, too little
free GPU memory).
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
from typing import Any, Final

import e00740_common as k740  # ty: ignore[import-not-found]
import e00740_fit as f740  # ty: ignore[import-not-found]
import e00751_common as mine
import numpy as np

COMMANDS: Final[tuple[str, ...]] = (
    "import-check", "testrows", "step2", "fit", "assemble", "readout", "climreadout",
    "hidden-compare", "origin-test",
)  # fmt: skip
STAGE_OF: Final[dict[tuple[str, str], str]] = {
    ("step2", "O"): "stageA", ("step2", "R3L"): "step2", ("fit", "O"): "finetune",
    ("fit", "R3L"): "finetune",
}  # fmt: skip
RAW_STAGE_A: Final[str] = "stageA"
"""Folder of stage A's weights as trained (one `knots` tensor), beside `step2/` (knots split)."""
SCALERS: dict[str, mine.Scalers] = {}
"""Arm R3's scalers per fold, computed once per process."""
BUILD: dict[str, dict[str, Any]] = {}
"""The rows of each fold's last `build_month` call: count, first and latest valid time, window."""
CURRENT: dict[str, str] = {"month": ""}
ORIGINAL: dict[str, Any] = {}
"""The unpatched `build_fold`, `lag_stats`, and `Standardiser.fit`, saved at install time."""


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--arm", choices=mine.ARMS, required=True)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=None)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--hidden", action="store_true")
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    args.variants = ["base"]
    if args.months is None:
        args.months = [mine.SMOKE_MONTH] if args.smoke or args.hidden else list(mine.MONTHS)
    if args.seeds is None:
        args.seeds = list(mine.SMOKE_SEEDS if args.smoke else mine.SEEDS)
    if not set(args.months) <= set(mine.MONTHS):
        parser.error(f"unknown months {args.months}")
    if args.arm == "R3" and args.command not in {"climreadout", "import-check"}:
        parser.error("arm R3 is experiment 750's; only climreadout reads it out here")
    if args.hidden and (
        args.command not in {"step2", "fit"}
        or args.months != [mine.SMOKE_MONTH]
        or args.seeds != [k740.HIDDEN_GATE_SEED]
    ):
        parser.error("--hidden runs step2 or fit on one fold with seed 0")
    return args


def gate(*, args: argparse.Namespace) -> None:
    """Apply the root rules and the review gate of the command."""
    root = mine.experiment_root()
    if k740.experiment_root() != root:
        msg = f"E00740_ROOT ({k740.experiment_root()}) must equal E751_ROOT ({root})"
        raise k740.IsolationError(msg)
    if args.smoke:
        if mine.under_data_dir(path=root) or not root.is_relative_to(mine.CODE_DIR.parents[1]):
            msg = "a smoke run writes under the repository's .claude/scratch; set E751_ROOT there"
            raise k740.IsolationError(msg)
    elif root.resolve() != mine.DATA_DIR.resolve() and args.command != "import-check":
        msg = f"a real run writes into {mine.DATA_DIR}, not {root}"
        raise k740.IsolationError(msg)
    if args.command == "import-check":
        if mine.under_data_dir(path=root):
            msg = "import-check makes links under the arm's root; set E751_ROOT to a scratch path"
            raise k740.GateError(msg)
        print("import-check writes only links under the scratch root: no review gate", flush=True)
    else:
        mine.require_marker(
            marker="code_review" if args.smoke else "smoke_review", script="e751/e00751_fit.py"
        )


# --- inputs, control files, and isolation -------------------------------------------------------


def require_inputs() -> None:
    """Raise `ControlMissingError` unless the inputs of `e00751_inputs.py` exist."""
    wanted = [
        mine.E740_OBSERVED, mine.FLAGGED_KEYS, mine.SUMMARY_DIR / "init=2020-10-15.parquet",
        *[mine.RAW_DIR / "summary" / f"{s}.npz" for s in ("D1", "D6")],
        *[mine.TRAILING_DIR / f"{s}.parquet" for s in ("D1", "D6")],
    ]  # fmt: skip
    missing = [str(p) for p in wanted if not p.exists()]
    if missing:
        msg = f"inputs missing (run e00751_inputs.py): {missing}"
        raise mine.ControlMissingError(msg)


def require_control(*, args: argparse.Namespace) -> None:
    """Raise `ControlMissingError` unless experiment 750's files this command reads exist."""
    needed = [mine.E750_STATS / f"{m}.npz" for m in args.months]
    if args.command == "step2" and args.arm == "R3L":
        needed += [mine.E750_PRETRAINED / f"{m}_s{s}.pt" for m in args.months for s in args.seeds]
    if args.arm == "R3":
        needed += [mine.E750_MODELS / f"{m}_d0_s{s}.pt" for m in args.months for s in args.seeds]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        msg = f"{len(missing)} of experiment 750's files are missing, first {missing[:3]}"
        raise mine.ControlMissingError(msg)


def link(*, source: Path, target: Path) -> None:
    """Make `target` a symlink to `source`; raise if `target` exists and points elsewhere."""
    if not (target.parent.resolve() / target.name).is_relative_to(mine.experiment_root().resolve()):
        msg = f"{target} is outside the experiment root {mine.experiment_root()}"
        raise k740.IsolationError(msg)
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_symlink() or target.exists():
        if target.resolve() != source.resolve():
            msg = f"{target} exists and is not a link to {source}"
            raise k740.IsolationError(msg)
        return
    target.symlink_to(source)


def link_control(*, e: Any, args: argparse.Namespace) -> None:
    """Link experiment 750's B1 scales (and arm R3L's pre-trained networks) into the work folder.

    Experiment 574's `stats_file` and `pretrained_file` then find them unchanged. The links point at
    experiment 750's files, which nothing here writes.
    """
    for month in args.months:
        link(source=mine.E750_STATS / f"{month}.npz", target=Path(e.stats_file(month=month)))
        if args.arm == "R3L" and args.command == "step2":
            for seed in args.seeds:
                target = Path(e.pretrained_dir()) / f"{month}_s{seed}.pt"
                link(source=mine.E750_PRETRAINED / target.name, target=target)


def long_window_process(*, command: str) -> bool:
    """Return whether the command is `step2`, the only one that builds rows before 2024-04.

    Arm O's stage A and arm R3L's step 2 read the long window, whose rows before 2024-04-01 need
    this experiment's B1 tables and expected-weather cache. Every other command, the fine-tunes and
    all test-time inputs included, reads experiment 633's B1 tables and experiment 750's cache, so
    that its inputs equal arm R3's.
    """
    return command == "step2"


def patch_inputs(*, e: Any, arm: str, command: str) -> None:
    """Point experiment 669's inputs at experiment 751's, after `e00669_fold.install` set them.

    The B1 tables and the expected-weather cache are this experiment's only in the `step2`
    process (`long_window_process`); the other processes read arm R3's own.
    """
    stale: Any = sys.modules["e00410_stale_predict"]
    f437: Any = sys.modules["e00437_features"]
    e.prep.RAW_DIR = mine.RAW_DIR
    e.prep.SUMMARY_DIR = mine.SUMMARY_DIR
    stale.FLAGGED_KEYS = mine.FLAGGED_KEYS
    if long_window_process(command=command):
        f437.TRAILING_DIR = mine.TRAILING_DIR
        e.W560 = mine.arm_root(arm=arm) / "inputs" / "w560"
    else:
        f437.TRAILING_DIR = mine.K633_TRAILING_DIR
        e.W560 = mine.E750_W560


def check_w560(*, e: Any) -> None:
    """Raise unless a cached expected-weather table covers the long window (not a stale cache)."""
    cache = Path(e.W560) / "expected" / "expected_ft_origin.npy"
    if Path(e.W560) == mine.E750_W560 or not cache.exists():
        return
    origin = np.load(cache, mmap_mode="r")
    c = e.c
    idx = (c.us(t=datetime(2021, 11, 1, tzinfo=UTC)) - c.prep422.GRID_START_US) // c.prep422.STEP_US
    if origin.shape[1] != c.data.grid_length() or not (origin[:, idx] > 0).all():
        msg = f"the expected-weather cache {cache} does not cover 2021-11-01; delete it"
        raise k740.IsolationError(msg)


def check_isolation(*, f669: Any, args: argparse.Namespace) -> None:
    """Assert every isolation rule; raise `IsolationError` on the first broken one."""
    import e00418_prep as prep418  # ty: ignore[import-not-found]
    import e00611_pool as pool  # ty: ignore[import-not-found]
    import e00669_common as k  # ty: ignore[import-not-found]
    import e00669_fold as fold  # ty: ignore[import-not-found]
    import e00669_testrows  # ty: ignore[import-not-found]  # noqa: F401 - imported for the attribute check

    wanted = {**k740.IMPORTED_ATTRIBUTES, **mine.FROM_CLOSURE}
    missing = mine.missing_attributes(
        modules={name: sys.modules.get(name) for name in wanted}, wanted=wanted
    )
    e = f669.e
    root = Path(os.environ["E00669_ROOT"])
    base = mine.arm_root(arm=args.arm)
    work = root / "work" / k740.GROUP
    stale = sys.modules["e00410_stale_predict"]
    names = e.data.non_lag_layout()[1]
    long = long_window_process(command=args.command)
    rules = {
        "every imported attribute exists": not missing,
        "e00669_common.ROOT is the arm's root": Path(k.ROOT) == root,
        "the root is the arm's, or its hidden_gate": root in {base, base / "hidden_gate"},
        "the hidden run has its own root": (root.name == "hidden_gate") == args.hidden,
        "e00669_fold.HIDE matches --hidden": bool(fold.HIDE) == args.hidden,
        "the root is under the experiment root": root.is_relative_to(mine.experiment_root()),
        "e00669_fit.W is the arm's GSP work folder": Path(f669.W) == work,
        "e00574_fit.W and WORK are the arm's": Path(e.W) == work and Path(e.WORK) == root,
        "e00611_pool.WORK is the arm's root": Path(pool.WORK) == root,
        "the months are experiment 669's": tuple(k.MONTHS) == k740.MONTHS,
        "the tag is experiment 669's": k.TAG == k740.TAG == e.SPEC.tag,
        "pre-training matrices are experiment 740's links": Path(prep418.RAW_DIR)
        == work / "raw_pretrain",
        "training matrices are experiment 751's": Path(e.prep.RAW_DIR) == mine.RAW_DIR,
        "summaries are experiment 751's": Path(e.prep.SUMMARY_DIR) == mine.SUMMARY_DIR,
        "trailing tables are experiment 751's for step2, else 633's": Path(
            sys.modules["e00437_features"].TRAILING_DIR
        )
        == (mine.TRAILING_DIR if long else mine.K633_TRAILING_DIR),
        "flags are experiment 751's": Path(stale.FLAGGED_KEYS) == mine.FLAGGED_KEYS,
        "raw_table's cache is the arm's for step2, else 750's": Path(e.W560)
        == (base / "inputs" / "w560" if long else mine.E750_W560),
        "the power grid is experiment 740's arm R": k740.observed_path(arm="R")
        == mine.E740_OBSERVED,
        "pre-trained weights go under the arm's root": Path(e.pretrained_dir()).is_relative_to(
            work
        ),
        "step-2 weights go under the arm's root": Path(
            e.step2_file(month=mine.SMOKE_MONTH, seed=0)
        ).is_relative_to(work),
        "fine-tuned weights go under the arm's root": Path(
            e.model_file(tag=k740.TAG, month=mine.SMOKE_MONTH, day=0, seed=0)
        ).is_relative_to(work),
        "B1 scales go under the arm's root": Path(
            e.stats_file(month=mine.SMOKE_MONTH)
        ).is_relative_to(work),
        "the lag clip is 5": float(e.prep.INPUT_CLIP_SD) == k740.LAG_CLIP_SD,
        "the lag cap is 3.5 hours": e.SPEC.cap_steps == e.lg.CAP_3_5H == 7,
        "the fine-tune window is 730 days": int(e.c.WINDOW_DAYS)
        == mine.FINE_TUNE_WINDOW_DAYS
        == int(e.prep.WINDOW_DAYS),
        "the group is D1 then D6": pool.group_table()["time_series_id"].to_list()
        == [k740.SERIES_28, k740.SERIES_27],
        # The new raw rows were built from experiment 633's observed file (series 28 with the wrong
        # sign). Their stored lag and power columns never reach a fit: the 37 columns that
        # `non_lag_layout` keeps hold weather, sun position, calendar, holidays, and lead only, and
        # `build_fold` reads the target from `clean`.
        "the 37 non-lag columns hold no power": len(names) == mine.N_NON_LAG_COLUMNS
        and not any("lag" in n or "power" in n for n in names)
        and sum(n.startswith(("mean_", "std_")) for n in names) == mine.N_ENS_COLUMNS,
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


# --- arm R3's scalers ---------------------------------------------------------------------------


def r3_raw_dir() -> Path:
    """Return experiment 633's training matrices, the rows of arm R3's 730-day fits."""
    return Path(sys.modules["e00633_common"].ROOT) / "inputs" / "raw"


def is_long_window(*, e: Any) -> bool:
    """Return True while the long window (arm O's stage A, arm R3L's step 2) is installed."""
    return float(e.prep.WINDOW_DAYS) != mine.FINE_TUNE_WINDOW_DAYS


def rows_digest(*, rows: Any) -> str:
    """Return a SHA-256 of a fold's built rows: inputs, targets, keys, and held-out flags."""
    digest = hashlib.sha256()
    for part in (rows.x, rows.y, rows.primary, rows.origin_idx, rows.target_idx, rows.is_val):
        digest.update(np.ascontiguousarray(part).tobytes())
    return digest.hexdigest()


R3_ROWS: dict[str, str] = {}
"""Per fold, the digest of arm R3's 730-day rows, which every 730-day build here must equal."""


def recorded_scalers(*, month: str) -> dict[str, Any] | None:
    """Return the scalers experiment 750 recorded for a fold in its checks files, or None."""
    for path in sorted(mine.E750_CHECKS.glob("fit_test_*.json")):
        found = json.loads(path.read_text()).get("months", {}).get(month)
        if found and "standardiser_sha256" in found:
            return found
    return None


def r3_scalers(*, e: Any, month: str) -> mine.Scalers:
    """Return arm R3's scalers of a fold, as arm R3's own `build_month` produces them.

    The rows are experiment 633's raw rows over 730 days and the power is cleaned with experiment
    398's flags, as in arm R3; nothing here depends on the new inputs. When experiment 750's checks
    file holds the fold, the standardiser, target statistics, and lag statistics must equal it.
    """
    if month in SCALERS:
        return SCALERS[month]
    stale: Any = sys.modules["e00410_stale_predict"]
    saved = (e.prep.RAW_DIR, stale.FLAGGED_KEYS, e.prep.WINDOW_DAYS, e.c.WINDOW_DAYS)
    e.prep.RAW_DIR = r3_raw_dir()
    stale.FLAGGED_KEYS = k740.E398_FLAGS
    e.prep.WINDOW_DAYS = e.c.WINDOW_DAYS = mine.FINE_TUNE_WINDOW_DAYS
    try:
        clean = e.c.clean_stack()
        rows = ORIGINAL["build_fold"](refit=e.c.month_start(month=month), clean=clean)
        lag = ORIGINAL["lag_stats"](rows=rows, clean=clean, cap_steps=e.SPEC.cap_steps)
    finally:
        e.prep.RAW_DIR, stale.FLAGGED_KEYS, e.prep.WINDOW_DAYS, e.c.WINDOW_DAYS = saved
    scalers = mine.Scalers(
        mean=rows.standardiser.mean, std=rows.standardiser.std, mask=rows.standardiser.mask,
        target_mean=rows.target_mean, target_std=rows.target_std, lag_stats=np.asarray(lag),
    )  # fmt: skip
    recorded = recorded_scalers(month=month)
    if recorded is not None:
        same = (
            f740.standardiser_sha256(standardiser=rows.standardiser)
            == recorded["standardiser_sha256"]
            and np.array_equal(rows.target_mean, np.asarray(recorded["target_mean"]))
            and np.array_equal(rows.target_std, np.asarray(recorded["target_std"]))
            and np.array_equal(np.asarray(lag), np.asarray(recorded["lag_mean_std"]))
        )
        if not same:
            msg = f"{month}: the scalers differ from the ones experiment 750 recorded for arm R3"
            raise mine.GateFailedError(msg)
    else:
        print(f"{month}: experiment 750 recorded no scalers; self-consistency only", flush=True)
    R3_ROWS[month] = rows_digest(rows=rows)
    SCALERS[month] = scalers
    return scalers


def scaler_digest_record(*, e: Any, month: str) -> dict[str, Any]:
    """Return the fold's scaler digests, the B1 scale's SHA-256, and the rows built last."""
    b1 = hashlib.sha256(Path(e.stats_file(month=month)).read_bytes()).hexdigest()
    return {
        "scalers_sha256": SCALERS[month].digests(),
        "b1_scale_sha256": b1,
        **BUILD.get(month, {}),
    }


@contextlib.contextmanager
def window(*, e: Any, days: float) -> Generator[None]:
    """Set the training window of `build_fold` and `select_rows`."""
    saved = (e.prep.WINDOW_DAYS, e.c.WINDOW_DAYS)
    e.prep.WINDOW_DAYS = e.c.WINDOW_DAYS = days
    try:
        yield
    finally:
        e.prep.WINDOW_DAYS, e.c.WINDOW_DAYS = saved


def install_scalers(*, e: Any) -> None:
    """Wrap `build_fold`, `lag_stats`, and `build_month` so every fold uses arm R3's scalers."""
    prep = e.prep
    ORIGINAL.update(
        build_fold=e.data.build_fold, lag_stats=e.lg.lag_stats,
        fit=prep.Standardiser.__dict__["fit"],
    )  # fmt: skip

    def build_fold(*, refit: datetime, clean: np.ndarray) -> Any:
        """Build the fold's rows standardised with arm R3's standardiser and target statistics.

        The long window reads this experiment's matrices, which reach back to 2020-10-15. A
        730-day build reads experiment 633's matrices, arm R3's own, so that the fine-tune, the
        climatology, and the validation readout see exactly arm R3's rows: this experiment's
        matrices would add the rows of 2023-11 to 2024-03 to the folds 2025-11 to 2026-03.
        """
        scalers = r3_scalers(e=e, month=f"{refit:%Y-%m}")
        fixed = prep.Standardiser(mean=scalers.mean, std=scalers.std, mask=scalers.mask)
        saved_raw = prep.RAW_DIR
        if not is_long_window(e=e):
            prep.RAW_DIR = r3_raw_dir()
        prep.Standardiser.fit = classmethod(lambda cls, *, x, mask: fixed)
        try:
            rows = ORIGINAL["build_fold"](refit=refit, clean=clean)
        finally:
            prep.Standardiser.fit = ORIGINAL["fit"]
            prep.RAW_DIR = saved_raw
        rows.target_mean, rows.target_std = scalers.target_mean.copy(), scalers.target_std.copy()
        return rows

    def lag_stats(*, rows: Any, clean: np.ndarray, cap_steps: int) -> np.ndarray:
        """Return arm R3's pooled lag statistics for the fold being built."""
        return r3_scalers(e=e, month=CURRENT["month"]).lag_stats.copy()

    inner = e.k.build_month

    def build_month(*, month: str, clean: np.ndarray) -> Any:
        """Build the fold's rows, then assert that every scaler is byte-equal to arm R3's."""
        CURRENT["month"] = month
        mr = inner(month=month, clean=clean)
        base = mr.base
        built = mine.Scalers(
            mean=base.standardiser.mean, std=base.standardiser.std, mask=base.standardiser.mask,
            target_mean=base.target_mean, target_std=base.target_std,
            lag_stats=np.asarray(e.CTX["stats"]),
        )  # fmt: skip
        mine.assert_scalers_equal(a=built, b=r3_scalers(e=e, month=month), what=f"fold {month}")
        long = is_long_window(e=e)
        if not long and rows_digest(rows=base) != R3_ROWS[month]:
            msg = f"fold {month}: the 730-day rows are not arm R3's (inputs, targets, or flags)"
            raise mine.GateFailedError(msg)
        BUILD[month] = {
            "long_window": long, "rows_equal_arm_r3": not long,
            "rows_built": len(mr.y), "train_rows_built": int((~mr.is_val).sum()),
            "first_valid_built": str(datetime.fromtimestamp(mr.valid_us.min() / 1e6, UTC)),
            "last_valid_built": str(datetime.fromtimestamp(mr.valid_us.max() / 1e6, UTC)),
            "window_days": float(e.prep.WINDOW_DAYS),
        }  # fmt: skip
        print(
            f"{month}: scalers byte-equal to arm R3's {SCALERS[month].digests()['mean'][:12]}",
            flush=True,
        )
        return mr

    e.data.build_fold, e.lg.lag_stats, e.k.build_month = build_fold, lag_stats, build_month


def install_fine_tune_log(*, e: Any) -> None:
    """Wrap `fine_tune` so its log also holds the scaler hashes and the knot summary."""
    original = e.fine_tune

    def fine_tune(**kw: Any) -> tuple[Any, dict]:
        """Run experiment 574's fine-tune and add this experiment's records to its log."""
        model, log = original(**kw)
        month = kw["month"]
        knots = model.all_knots().detach().cpu().numpy()
        log["e751"] = {
            **scaler_digest_record(e=e, month=month),
            "knots": mine.knot_summary(knots=knots, last_month=month),
            "rows": log.get("rows"), "latest_valid": log.get("latest_valid"),
        }  # fmt: skip
        return model, log

    e.fine_tune = fine_tune


# --- arm O's stage A and arm R3L's step 2 -------------------------------------------------------


def save_atomic(*, obj: Any, target: Path) -> None:
    """Save a torch object atomically."""
    import torch  # ty: ignore[import-not-found]

    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    torch.save(obj, temporary)
    temporary.replace(target)


def check_long_rows(*, e: Any, mr: Any, refit: Any, cut: datetime) -> dict[str, Any]:
    """Assert the long window's rows start on 2021-10-01 and end by the cut-off minus 3.5 hours."""
    valid = mr.valid_us[refit.index]
    first_us = e.c.us(t=datetime.fromisoformat(mine.LONG_WINDOW_START).replace(tzinfo=UTC))
    first, latest = int(valid.min()), int(valid.max())
    if not first_us <= first <= first_us + 3 * e.c.DAY_US:
        msg = f"the long window's first valid time is {datetime.fromtimestamp(first / 1e6, UTC)}"
        raise k740.IsolationError(msg)
    if latest > e.c.us(t=cut) - e.c.CUTOFF_AGE_US:
        msg = f"the long window's latest valid time {latest} is after the cut-off minus 3.5 hours"
        raise k740.IsolationError(msg)
    if refit.report["rows_past_valid_cut"] or refit.report["rows_past_origin_cut"]:
        msg = "the long window has rows past the cut-off"
        raise k740.IsolationError(msg)
    return {
        "rows": len(refit.index), "val_rows": int(refit.is_val.sum()),
        "first_valid": str(datetime.fromtimestamp(first / 1e6, UTC)),
        "latest_valid": str(datetime.fromtimestamp(latest / 1e6, UTC)),
        "first_origin": str(datetime.fromtimestamp(mr.origin_us[refit.index].min() / 1e6, UTC)),
    }  # fmt: skip


def write_fit_log(*, e: Any, stage: str, month: str, seed: int, body: dict[str, Any]) -> None:
    """Write one fit's JSON log under `logs/e751/<stage>/`."""
    e.c.write_json(obj=body, path=Path(e.W) / "logs" / "e751" / stage / f"{month}_s{seed}.json")


def stage_a(*, e: Any, args: argparse.Namespace) -> None:
    """Train arm O's stage A: an `ft`-stage network from random weights on the long window.

    Every parameter is trainable and so is every offset knot, the weights are flat, the learning
    rate and epoch limit are experiment 740's pre-training ones, and early stopping reads the long
    window's held-out weeks. The weights are saved as trained (`stageA/`) and with the knots split
    for the stage-B network where `fit_arm` reads step 2.
    """
    import torch  # ty: ignore[import-not-found]

    clean = e.c.clean_stack()
    for month in args.months:
        todo = [s for s in args.seeds if not e.step2_file(month=month, seed=s).exists()]
        if not todo:
            continue
        cut = e.c.month_start(month=month)
        with window(e=e, days=mine.long_window_days(month=month)):
            mr = e.k.build_month(month=month, clean=clean)
            g = e.k.GpuMonth(mr=mr, device=args.device)
            refit = e.c.select_rows(rows=mr, cutoff=cut, half_life_days=e.UNIFORM_HALF_LIFE)
        check_w560(e=e)
        refit = e.embargoed(mr=mr, refit=refit, cut=cut)
        rows = check_long_rows(e=e, mr=mr, refit=refit, cut=cut)
        for seed in todo:
            started = time.monotonic()
            e.CTX.update(on=False, shift=None, sign=0, block=None, seed=seed, cut=cut)
            t = g.refit_tensors(refit=refit)
            assert float(t["w"].min()) > 0.999, "stage A must have flat weights"
            torch.manual_seed(seed)
            model = e.new_model(n_primaries=len(mr.base.target_mean))
            mine.make_knots_trainable(model=model)
            model.to(args.device)
            f740.STATE.update(stage=RAW_STAGE_A, month=month)
            epochs, best = e.train(
                model=model, x=t["x"], z=t["z"], w=t["w"], p=t["p"], is_val=t["v"], seed=seed,
                lr=e.c.PRETRAIN_LR, max_epochs=e.c.MAX_EPOCHS, fresh_lr=None, frozen=False,
                anchor=None, lam=0.0, device=args.device,
            )  # fmt: skip
            state = {a: v.detach().cpu() for a, v in model.state_dict().items()}
            save_atomic(obj=state, target=Path(e.W) / RAW_STAGE_A / f"{month}_s{seed}.pt")
            knots = mine.knot_summary(knots=state["knots"].numpy(), last_month=month)
            # Checked before the step-2 file exists: a rerun skips a fold whose step-2 file exists.
            if knots["all_zero"]:
                msg = f"arm O {month} s{seed}: every knot from 2021-10 is zero after stage A"
                raise k740.IsolationError(msg)
            save_atomic(
                obj=mine.stage_b_state(state=state), target=e.step2_file(month=month, seed=seed)
            )
            write_fit_log(
                e=e, stage=RAW_STAGE_A, month=month, seed=seed,
                body={
                    **rows, "epochs": epochs, "best_val_nll": best, "knots": knots,
                    **scaler_digest_record(e=e, month=month),
                    "seconds": round(time.monotonic() - started, 1), "smoke": args.smoke,
                },
            )  # fmt: skip
            print(
                f"stage A (O) {month} s{seed}: {rows['rows']:,} rows, {epochs} epochs, val NLL "
                f"{best:.4f}, {time.monotonic() - started:.0f} s; "
                f"first valid {rows['first_valid']}, "
                f"latest valid {rows['latest_valid']}; knots {knots}",
                flush=True,
            )
            del t, model
        del g, mr
        torch.cuda.empty_cache()


def step2_long(*, e: Any, args: argparse.Namespace) -> None:
    """Run experiment 740's step 2 of arm R3L on the long window, then log each fit's records."""
    import torch  # ty: ignore[import-not-found]

    for month in args.months:
        todo = [s for s in args.seeds if not e.step2_file(month=month, seed=s).exists()]
        if not todo:
            continue
        with window(e=e, days=mine.long_window_days(month=month)):
            e.step2(months=[month], seeds=todo, device=args.device)
        check_w560(e=e)
        built = BUILD[month]
        start = datetime.fromisoformat(mine.LONG_WINDOW_START).replace(tzinfo=UTC)
        first_built = datetime.fromisoformat(built["first_valid_built"])
        if not built["long_window"] or not start <= first_built <= start + timedelta(days=3):  # ty: ignore[unsupported-operator]
            msg = f"R3L {month}: step 2's rows start on {first_built}, not on {start}"
            raise k740.IsolationError(msg)
        for seed in todo:
            log = json.loads(
                (Path(e.W) / "logs" / "step2" / k740.TAG / f"{month}_s{seed}.json").read_text()
            )
            first = datetime.fromisoformat(mine.LONG_WINDOW_START).replace(tzinfo=UTC)
            if datetime.fromisoformat(log["latest_valid"]) <= first:  # ty: ignore[unsupported-operator]
                msg = f"R3L {month} s{seed}: step 2 read no row after {first}"
                raise k740.IsolationError(msg)
            state = torch.load(e.step2_file(month=month, seed=seed), map_location="cpu")
            knots = torch.cat([state["knots_old"], state["knot_new"][:, None, :]], dim=1).numpy()
            write_fit_log(
                e=e, stage="step2", month=month, seed=seed,
                body={
                    **log, "knots": mine.knot_summary(knots=knots, last_month=month),
                    **scaler_digest_record(e=e, month=month), "smoke": args.smoke,
                },
            )  # fmt: skip
        torch.cuda.empty_cache()


def fit_all(*, e: Any, args: argparse.Namespace) -> None:
    """Run experiment 740's fine-tune (stage B or step 3), one fold at a time."""
    for month in args.months:
        e.fit_arm(months=[month], seeds=args.seeds, stress=False, limit=None, device=args.device)


# --- readouts -----------------------------------------------------------------------------------


def ens_columns(*, e: Any) -> np.ndarray:
    """Return the positions of the 14 ENS mean and standard-deviation columns of the inputs."""
    names = e.data.non_lag_layout()[1]
    columns = np.array([i for i, n in enumerate(names) if n.startswith(("mean_", "std_"))])
    if len(columns) != mine.N_ENS_COLUMNS or columns.max() >= mine.N_NON_LAG_COLUMNS:
        msg = f"the ENS columns are {columns}"
        raise k740.IsolationError(msg)
    return columns


def check_against_750(
    *, f669: Any, model: Any, x: np.ndarray, primary: np.ndarray, keys: Any, mr: Any,
    month: str, seed: int, device: str,
) -> None:  # fmt: skip
    """Raise `GateFailedError` unless an unmodified readout equals experiment 750's forecasts.

    Reads out experiment 750's network on the rows `x` (nothing replaced), joins the 13 levels with
    experiment 750's stored `seed_preds13` forecasts on the three keys (inner, one to one, every row
    found), and compares them with `k740.GATE_TOLERANCE`. The result is an end-to-end check of every
    test-time input under this experiment's root: B1 tables, expected-weather cache, scalers, and
    test matrices. The largest difference goes into `CHECKS["r3_unmodified_vs_750"]`.
    """
    import polars as pl

    e = f669.e
    q13, _, _ = f740.read_out(e=e, model=model, x=x, primary=primary, rows=mr.base, device=device)
    mine_frame = keys.hstack(pl.DataFrame(q13, schema=list(k740.DELIVERY_COLUMNS), orient="row"))
    stored = pl.read_parquet(
        mine.E750_WORK / "seed_preds13" / k740.TAG / f"{month}_s{seed}.parquet"
    )
    names = ["time_series_id", "power_fcst_init_time", "valid_time"]
    joined = mine_frame.join(
        stored.select(*names, *k740.DELIVERY_COLUMNS), on=names, how="inner", suffix="_750",
        validate="1:1",
    )  # fmt: skip
    if joined.height != mine_frame.height:
        msg = (
            f"R3 {month} s{seed}: {mine_frame.height - joined.height} of {mine_frame.height} "
            "rows have no forecast in experiment 750's file"
        )
        raise mine.GateFailedError(msg)
    largest = max(
        float((joined[c].cast(pl.Float64) - joined[f"{c}_750"].cast(pl.Float64)).abs().max())  # ty: ignore[invalid-argument-type]
        for c in k740.DELIVERY_COLUMNS
    )
    record = f740.CHECKS.setdefault("r3_unmodified_vs_750", {})
    record[f"{month}_s{seed}"] = {"largest_difference": largest, "rows": joined.height}
    print(
        f"R3 {month} s{seed}: unmodified readout vs experiment 750, largest {largest:.3e}",
        flush=True,
    )
    if largest > k740.GATE_TOLERANCE:
        msg = (
            f"R3 {month} s{seed}: the unmodified readout differs from experiment 750's forecasts "
            f"by {largest:.3e}, above {k740.GATE_TOLERANCE}"
        )
        raise mine.GateFailedError(msg)


def climreadout(*, f669: Any, args: argparse.Namespace) -> None:
    """Read out days 6 to 13 with the ENS columns at their climatology, prediction only.

    The climatology is the mean of each standardised ENS column, the standard-deviation columns
    included, over the fold's 730-day fine-tune rows (the rows `fine_tune` selects, embargo
    included) whose lead is at least 147 hours from the 09:00 origin, by series, UTC month, and
    half-hour of the day. Restricting the table to days 6 to 13 gives the standard-deviation columns
    the spread that the replaced rows have, because the ensemble spread is smaller at shorter leads.
    The B1 columns and the lag-time expected-weather table are left as they are. Rows with a lead
    under 147 hours from the 09:00 origin (144 hours from the 12:00 contract origin) are dropped
    from the readout.
    """
    import polars as pl
    import torch  # ty: ignore[import-not-found]

    e = f669.e
    clean = e.c.clean_stack()
    work = Path(f669.W)
    out_work = mine.experiment_root() / f"arm_{args.arm}" / "work" / k740.GROUP
    model_dir = mine.E750_MODELS if args.arm == "R3" else work / "models" / k740.TAG
    columns = ens_columns(e=e)
    suffix = "_val" if args.rows == "validation" else ""
    for month in args.months:
        mr = e.k.build_month(month=month, clean=clean)
        cut = e.c.month_start(month=month)
        selected = e.c.select_rows(rows=mr, cutoff=cut, half_life_days=e.SPEC.half_life)
        refit = e.embargoed(mr=mr, refit=selected, cut=cut)
        rows = refit.index[
            (mr.valid_us[refit.index] - mr.origin_us[refit.index]) / 3.6e9
            >= mine.CLIM_MIN_LEAD_HOURS
        ]
        table = mine.climatology_table(
            primary=mr.primary[rows], valid_us=mr.valid_us[rows],
            x=mr.x[rows][:, columns], columns=np.arange(len(columns)),
            n_primary=len(mr.base.target_mean),
        )  # fmt: skip
        if args.rows == "test":
            test = e.data.build_test(month=month, standardiser=mr.base.standardiser)
            lo, hi = e.k.window_of(month=month, cadence=e.CADENCE, index=0)
            sel = np.nonzero((test.origin >= lo) & (test.origin < hi))[0]
            x, primary, origin, valid = (
                test.x[sel],
                test.primary[sel],
                test.origin[sel],
                test.valid[sel],
            )
        else:
            sel = np.nonzero(mr.is_val)[0]
            x, primary, origin, valid = (
                mr.x[sel],
                mr.primary[sel],
                mr.origin_us[sel],
                mr.valid_us[sel],
            )
        far = (valid - origin) / 3.6e9 >= mine.CLIM_MIN_LEAD_HOURS
        x, primary, origin, valid = x[far], primary[far], origin[far], valid[far]
        unmodified = x
        x = mine.apply_climatology(
            x=x, primary=primary, valid_us=valid, table=table, columns=columns
        )
        keys = f740.keys_frame(e=e, primary=primary, origin=origin, valid=valid)
        for seed in args.seeds:
            model = e.new_model(n_primaries=len(mr.base.target_mean)).to(args.device)
            model.load_state_dict(
                torch.load(model_dir / f"{month}_d0_s{seed}.pt", map_location=args.device)
            )
            model.eval()
            model.table = e.CTX["table_ft"]
            if args.arm == "R3" and args.rows == "test":
                check_against_750(
                    f669=f669, model=model, x=unmodified, primary=primary, keys=keys,
                    mr=mr, month=month, seed=seed, device=args.device,
                )  # fmt: skip
            q13, _, mixture_mean = f740.read_out(
                e=e, model=model, x=x, primary=primary, rows=mr.base, device=args.device
            )
            frame = keys.hstack(
                pl.DataFrame(q13, schema=list(k740.DELIVERY_COLUMNS), orient="row")
            ).with_columns(mean=pl.Series(mixture_mean))
            f740.write_frame(
                frame=frame,
                target=out_work
                / f"seed_preds13_clim{suffix}"
                / k740.TAG
                / f"{month}_s{seed}.parquet",
            )
            print(f"clim readout {args.arm} {month} s{seed}: {frame.height:,} rows", flush=True)
            del model
        f740.CHECKS.setdefault("climatology", {})[month] = {
            "fine_tune_rows": len(refit.index), "table_rows": len(rows),
            "columns": columns.tolist(), "rows_read_out": len(x),
        }  # fmt: skip
        del mr
        torch.cuda.empty_cache()


def hidden_compare(*, f669: Any, args: argparse.Namespace) -> None:
    """Run the hidden-power gate: the hidden run's networks and forecasts must equal the real run's.

    Compares the weights of every stage the arm has (stage A as trained, step 2, fine-tune) and the
    11-level forecasts of the hidden fine-tuned network against the assembled real forecasts.
    """
    import torch  # ty: ignore[import-not-found]

    month, seed = mine.SMOKE_MONTH, k740.HIDDEN_GATE_SEED
    args.months, args.seeds, args.rows, args.variants = [month], [seed], "test", ["base"]
    work = Path(f669.W)
    hidden = mine.arm_root(arm=args.arm) / "hidden_gate" / "work" / k740.GROUP
    differences = f740.readout(
        f669=f669, args=args, model_dir=hidden / "models" / k740.TAG, out_suffix="_hidden"
    )
    weights = {}
    pairs = {
        "step2": f"step2/{k740.TAG}/{month}_s{seed}.pt",
        "finetune": f"models/{k740.TAG}/{month}_d0_s{seed}.pt",
    }
    if args.arm == "O":
        pairs[RAW_STAGE_A] = f"{RAW_STAGE_A}/{month}_s{seed}.pt"
    for label, name in pairs.items():
        a = torch.load(work / name, map_location="cpu")
        b = torch.load(hidden / name, map_location="cpu")
        weights[label] = max(float((a[n].double() - b[n].double()).abs().max()) for n in a)
    result = {
        "largest_quantile_difference": differences, "largest_weight_difference": weights,
        "tolerance": k740.GATE_TOLERANCE,
        "passed": bool(max(differences.values()) <= k740.GATE_TOLERANCE),
    }  # fmt: skip
    f740.CHECKS["hidden_gate"] = result
    print("hidden-power gate:", result, flush=True)
    if not result["passed"] and not args.smoke:
        msg = f"arm {args.arm}: the hidden-power gate failed: {result}"
        raise mine.GateFailedError(msg)


# --- driver -------------------------------------------------------------------------------------


def run(*, args: argparse.Namespace) -> None:  # noqa: PLR0912, PLR0915 - one branch per command
    """Install the arm, import the closure, patch it, and run the command."""
    gate(args=args)
    f740.STATE["smoke"] = args.smoke
    if os.environ.get("E00669_HIDE", "0") == "1" and not args.hidden:
        msg = "E00669_HIDE=1 is set outside the hidden run"
        raise k740.IsolationError(msg)
    os.environ["E00669_HIDE"] = "1" if args.hidden else "0"
    require_inputs()
    base = mine.arm_root(arm=args.arm)
    root = base / "hidden_gate" if args.hidden else base
    k740.observed_path = lambda *, arm: mine.E740_OBSERVED
    k740.install_arm(arm="R", e00669_root=root)
    before = k740.shared_listing()
    started = time.monotonic()
    if args.command == "testrows":
        f740.run_testrows(arm="R")
        k740.assert_shared_unchanged(before=before)
        return
    if args.command != "import-check":
        require_control(args=args)
    f669 = f740.load_closure(args=args)
    e = f669.e
    patch_inputs(e=e, arm=args.arm, command=args.command)
    if args.hidden and not (Path(e.W560) / "expected" / "expected_ft_cols.npy").exists():
        msg = "the hidden run reads the arm's expected-weather cache; run the arm's fits first"
        raise k740.IsolationError(msg)
    e.train = f740.recording_train
    if args.hidden:
        f740.hide_from_cap(e=e, month=args.months[0])
    f740.STATE["history"] = Path(f669.W) / "loss_history"
    f740.STATE["stage"] = STAGE_OF.get((args.command, args.arm), args.command)
    f740.install_build_month_recorder(e=e, arm="R")
    install_scalers(e=e)
    install_fine_tune_log(e=e)
    if args.command != "import-check":
        link_control(e=e, args=args)
    check_isolation(f669=f669, args=args)
    clean = e.c.clean_stack()
    k740.assert_d1_sign(arm="R", d1_mean=float(np.nanmean(clean[0])), what="clean_stack() row")
    del clean
    command = args.command
    if command == "import-check":
        print(f"arm {args.arm}: import check passed", flush=True)
        k740.assert_shared_unchanged(before=before)
        return
    if command == "step2":
        (stage_a if args.arm == "O" else step2_long)(e=e, args=args)
    elif command == "fit":
        fit_all(e=e, args=args)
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
    elif command == "climreadout":
        climreadout(f669=f669, args=args)
    elif command == "hidden-compare":
        hidden_compare(f669=f669, args=args)
    else:
        f740.origin_test(f669=f669)
    f740.record_b1_scales(e=e, months=args.months)
    f740.CHECKS["e751"] = {
        m: scaler_digest_record(e=e, month=m) for m in SCALERS if m in args.months
    }
    f740.CHECKS["seconds"] = round(time.monotonic() - started, 1)
    checks_args = argparse.Namespace(**vars(args))
    if args.arm == "R3":
        # Arm R3 is read out under arm R3L's root, and `write_checks` names the file by command,
        # rows, months, and seeds only: without its own name, arm R3's file replaces arm R3L's.
        checks_args.command = f"{args.command}-R3"
    f740.write_checks(args=checks_args)
    k740.assert_shared_unchanged(before=before)


def main() -> None:
    """Parse the arguments and run the command under the failure guard."""
    args = parse_args()
    phase = f"e751 {args.command}{' hidden' if args.hidden else ''} {' '.join(args.months)}"
    raise SystemExit(mine.run_guarded(phase=phase, arm=args.arm, main=lambda: run(args=args)))


if __name__ == "__main__":
    main()
