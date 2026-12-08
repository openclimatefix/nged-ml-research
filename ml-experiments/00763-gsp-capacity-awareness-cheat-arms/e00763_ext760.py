"""Experiment 763 phase B: the code of experiment 760 that phase B runs, COPIED (GPU closure).

**This file is a copy.** Experiment 760's code is not merged, and a script of this folder may not
import an unmerged folder. The functions below were copied from the branch
`origin/e11-gsp-extended-folds` at commit

    44a618acc8ef7166c29d829a5277dd6615f0d67f

(`e00763_common.E760_COMMIT`; a test compares the two), from
`ml-experiments/00760-gsp-extended-folds-arm-r-family/e00760_fit.py` and `e00760_common.py`.
When experiment 760 merges, read its code against this copy before trusting either.

**What was copied, and what was changed.**

- `summary_origin_problems` and `weather_leaks` (from `e00760_common.py`): unchanged.
- `patch_e669_common`, `summary_demand_frame`, `patch_demand_frames`, `patch_inputs`,
  `check_w560`, `window`, `rows_digest`, `is_long_window`, `recorded_by_r`, `r_scalers`,
  `install_scalers`, `scaler_digest_record`, `install_fine_tune_log`, `record_cams_finite`,
  `write_fit_log`, `step2_long`, `fit_all`, `link`, `relink`, `link_test_rows`, `link_control`,
  `require_inputs`, `require_control`, and `check_isolation` (from `e00760_fit.py`): the logic is
  unchanged. The changes are these. The module-level `mine.*` constants became the constants
  below or `e00763_common`'s. The arm is any arm of phase B, not "RL" only, so `link_control`
  links arm R's stage 1 networks and B1 scales for every arm, and `require_control` checks them
  for every arm. The ship fold (2026-12), arm RG's groups, arm RZ's CAMS zeroing, and the
  reproduction of arm R's rows by a recorder are left out: phase B has no ship fold, one group,
  and no CAMS ablation. `patch_e669_common` sets `MONTHS` to the 25 folds, not to the 26 months
  with the ship fold. `install_scalers` and `r_scalers` take the control's root and the smoke flag
  as arguments instead of reading the command line. `record_cams_finite` has no ship-fold
  exception. `check_isolation` takes the roots as arguments, drops the group rules, and checks
  attributes against `k740.IMPORTED_ATTRIBUTES` and `ATTRIBUTES_USED` only.
- Three further changes, found by comparing each function with its original. `input_files` expects
  the last ENS summary to be `init=2026-11-30` (phase B's last origin day), not `init=2026-12-04`
  (the ship fold's), and drops `raw_ship`. `fit_all` calls `fit_arm` directly: the
  `test_matrices` wrapper that points a fold at `raw_ship` is the ship fold's and is left out.
  `link` anchors on experiment 763's root (`common.top_root()`), not on experiment 760's
  `experiment_root()`. `recorded_by_r` takes the control's folder, `patch_inputs` takes the arm's
  root for the expected-weather cache, and the error messages of `step2_long` name the arm, as
  three smaller signature or message changes.
- Added after copying: `prune` and `prune_arm` below, copied from experiment 760's `cmd_prune`
  (see their docstrings).
- Not copied: the data builder `e00760_data.py` (its output is read in place from
  `e00763_common.E760_INPUTS`), arm RG's closure loader, the hidden-power gate and its
  determinism control (phase B keeps experiment 763's gate), the readout (experiment 740's is
  used), the scorer, and the report.

**What phase B reads of experiment 760, read only**: `inputs/` (observed power, flags, ENS
summaries to 2026-12, raw and test matrices, trailing tables), `arm_R/work/gsp/` (the stage 1
networks and B1 scales of 25 folds and 10 seeds, plus the checks that record arm R's scalers), and
`arm_RL/work/gsp/seed_preds13/` (the control RL's forecasts, read by the known-answer gate and
the scorer only).

Run with `PYTHONPATH` holding every experiment folder (`source ml-experiments/00524*/env.sh`).
"""

import argparse
import contextlib
import hashlib
import json
import os
import sys
from collections.abc import Generator
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import e00740_common as k740  # ty: ignore[import-not-found]
import e00740_fit as f740  # ty: ignore[import-not-found]
import e00751_common as k751  # ty: ignore[import-not-found]
import e00763_common as common
import numpy as np

GRID_END: Final[datetime] = datetime(2026, 12, 19, 23, 30, tzinfo=UTC)
"""The last valid time of experiment 760's grid (its ship fold's last forecast)."""
FIRST_ORIGIN_DAY: Final[datetime] = datetime(2024, 11, 1, tzinfo=UTC)
N_ORIGINS: Final[int] = 760
"""Origin days 2024-11-01 to 2026-11-30."""
FINE_TUNE_WINDOW_DAYS: Final[int] = 730
LONG_WINDOW_START: Final[str] = "2021-10-01"
SITES: Final[tuple[str, str]] = ("D1", "D6")
N_NON_LAG_COLUMNS: Final[int] = 37
CAMS_COLUMNS: Final[tuple[str, str]] = ("cams_prev_day_mean", "cams_prev_day_csi")
NATIVE_ORIGIN_HOUR: Final[int] = 9
"""Each 00:00 UTC ENS run is used from the network's native origin at 09:00 UTC the same day."""
PUBLICATION_DELAY: Final[timedelta] = timedelta(hours=9)
"""The native origin is 09:00 UTC, so the run of an origin's day was issued 9 hours earlier."""
ATTRIBUTES_USED: Final[dict[str, tuple[str, ...]]] = {
    "e00397_prep": ("Standardiser", "WINDOW_DAYS", "RAW_DIR", "SUMMARY_DIR", "FIRST_RUN"),
    "e00410_stale_predict": ("FLAGGED_KEYS", "cleaned_power"),
    "e00437_features": ("TRAILING_DIR",),
    "e00611_pool": ("GROUPS", "GROUP", "group_table", "install", "WORK"),
    "e00633_common": ("GRID_END", "ROOT", "redirect"),
    "e00669_common": (
        "ROOT", "MONTHS", "FIRST_ORIGIN_DAY", "N_ORIGINS", "GROUP_DIR", "GROUP_SITES", "TAG",
        "NODE_SITES", "origin_days",
    ),
}  # fmt: skip
"""Attributes of experiment 669's closure that this module reads, checked by `check_isolation`."""

SCALERS: dict[str, k751.Scalers] = {}
"""Arm R's scalers per fold, computed once per process."""
BUILD: dict[str, dict[str, Any]] = {}
"""The rows of each fold's last `build_month` call: count, first and latest valid time, window."""
CURRENT: dict[str, str] = {"month": ""}
ORIGINAL: dict[str, Any] = {}
"""The unpatched `build_fold`, `lag_stats`, and `Standardiser.fit`, saved at install time."""
CAMS_FINITE: dict[str, dict[str, list[int]]] = {}
"""Per stage and fold, the finite raw CAMS values and the number of CAMS values."""


class ControlMissingError(k751.ControlMissingError):
    """Experiment 760's inputs, or arm R's stored networks and scales, are missing (exit 6)."""


# --- leakage guards ------------------------------------------------------------------------------


def weather_leaks(*, run_init: datetime, origin: datetime) -> bool:
    """Return True if a weather run issued at `run_init` would be unknown at the native `origin`."""
    return run_init > origin


def summary_origin_problems(*, run_date: datetime, origins: list[datetime]) -> list[str]:
    """Return why an ENS summary file may not feed forecasts: its origins must be 09:00 that day.

    Every weather input of a forecast comes from the run of its origin's own day, issued at 00:00
    UTC, so a row whose origin is not that day at 09:00 UTC (or whose run was issued after its
    origin) reads a weather forecast that did not exist yet.
    """
    expected = run_date.replace(hour=NATIVE_ORIGIN_HOUR, minute=0, second=0, microsecond=0)
    problems = []
    for origin in sorted(set(origins)):
        if origin != expected:
            problems.append(f"origin {origin} is not {expected}")
        if weather_leaks(run_init=run_date, origin=origin):
            problems.append(f"run {run_date} is issued after origin {origin}")
    return problems


# --- inputs, control files, and links ------------------------------------------------------------


def input_files() -> list[Path]:
    """Return the files of experiment 760's data builder that every fit reads."""
    inputs = common.E760_INPUTS
    return [
        inputs / "observed.parquet", inputs / "flagged_keys.parquet",
        inputs / "ens_summary_nodes" / "init=2020-10-15.parquet",
        inputs / "ens_summary_nodes" / "init=2026-11-30.parquet",
        *[inputs / "raw" / "summary" / f"{s}.npz" for s in SITES],
        *[inputs / "raw_test" / "summary" / f"{s}.npz" for s in SITES],
        *[inputs / "trailing437_nodes" / f"{s}.parquet" for s in SITES],
    ]  # fmt: skip


def require_inputs() -> None:
    """Raise `ControlMissingError` unless experiment 760's extended inputs exist."""
    missing = [str(p) for p in input_files() if not (p.exists() or p.is_symlink())]
    if missing:
        msg = f"experiment 760's inputs are missing (its data builder has not run): {missing}"
        raise ControlMissingError(msg)


def control_hidden(*, hidden: bool, smoke: bool) -> bool:
    """Return whether the hidden run reads arm R's hidden-power networks (False in a smoke run).

    Experiment 760 stores arm R's hidden-power networks for fold 2024-11 only. A smoke run hides
    another fold, so it reads arm R's real stage 1 networks for that fold. That is sound: stage 1
    reads no power at or after its fold's cut-off, so hiding the readings from the cut-off on
    cannot change it. The run prints a note.
    """
    if hidden and smoke:
        print(
            "NOTE: smoke hidden run: using arm R's real stage 1 (it reads nothing at or after "
            "the cut-off), because arm R's hidden-power networks exist for fold 2024-11 only",
            flush=True,
        )
    return hidden and not smoke


def phase_b_requirements() -> dict[str, list[str]]:
    """Return the files a real phase B run needs from experiment 760 that do not exist yet.

    Returns:
        The missing files, by what they are for: `hidden_gate` (arm R's hidden-power networks and
        B1 scale of fold `HIDDEN_MONTH_B`), `control_rl` (arm RL's 13-level forecasts of the
        development folds and all 10 seeds), and `baselines` (the climatology and
        manual-heuristic forecasts of the 20 development folds).
    """
    hidden = control_work(hidden=True)
    month = common.HIDDEN_MONTH_B
    needed = {
        "hidden_gate": [
            hidden / "stats" / "B1" / f"{month}.npz",
            hidden / f"pretrained_{k740.TAG}" / f"{month}_s0.pt",
        ],
        "control_rl": [
            common.E760_RL_SEED_PREDS13 / f"{m}_s{s}.parquet"
            for m in common.DEVELOPMENT_MONTHS_B
            for s in common.SEEDS
        ],
        "baselines": [
            common.E760_DATA / "baselines" / "test" / name / f"{m}.parquet"
            for name in ("climatology", "manual_heuristic")
            for m in common.DEVELOPMENT_MONTHS_B
        ],
    }
    return {kind: [str(p) for p in paths if not p.exists()] for kind, paths in needed.items()}


def require_phase_b_requirements() -> None:
    """Raise `ControlMissingError` listing what a real phase B run still lacks from experiment 760.

    Raises:
        ControlMissingError: If arm R's hidden-power files, arm RL's known-answer forecasts, or
            the baselines are missing (exit 6), so the chain stops before any GPU time.
    """
    missing = {kind: files for kind, files in phase_b_requirements().items() if files}
    if missing:
        lines = [
            f"{kind}: {len(files)} missing, first {files[0]}" for kind, files in missing.items()
        ]
        msg = "experiment 760 has not yet stored files that phase B needs: " + "; ".join(lines)
        raise ControlMissingError(msg)


def control_root(*, hidden: bool) -> Path:
    """Return the root of experiment 760's arm R whose stage 1 networks every arm reads."""
    return common.E760_ARM_R / "hidden_gate" if hidden else common.E760_ARM_R


def control_work(*, hidden: bool) -> Path:
    """Return arm R's `work/gsp` folder (its hidden-power run's, when `hidden`)."""
    return control_root(hidden=hidden) / "work" / k740.GROUP


def require_control(*, command: str, months: list[str], seeds: list[int], hidden: bool) -> None:
    """Raise `ControlMissingError` unless arm R's files that this command reads exist.

    Step 2 reads arm R's stage 1 network and B1 scale of each fold and seed. Stage 3 reads the
    B1 scale that step 2 linked and compares the scalers with arm R's checks file.

    Args:
        command: The command that is about to run; only `step2` and `fit` read arm R's files.
        months: The folds whose files are needed.
        seeds: The seeds whose stage 1 networks are needed (read by `step2` only).
        hidden: Whether the run uses the hidden-test control folder.

    Raises:
        ControlMissingError: If a file is missing.
    """
    if command not in {"step2", "fit"}:
        return
    work = control_work(hidden=hidden)
    needed = [work / "stats" / "B1" / f"{m}.npz" for m in months]
    if command == "step2":
        needed += [work / f"pretrained_{k740.TAG}" / f"{m}_s{s}.pt" for m in months for s in seeds]
    missing = [str(p) for p in needed if not p.exists()]
    if missing:
        msg = f"{len(missing)} of experiment 760's arm R files are missing, first {missing[:3]}"
        raise ControlMissingError(msg)


def link(*, source: Path, target: Path) -> None:
    """Make `target` a symlink to `source`; raise if `target` exists and points elsewhere."""
    root = common.top_root().resolve()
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


def link_control(
    *, e: Any, command: str, months: list[str], seeds: list[int], hidden: bool
) -> None:
    """Link arm R's B1 scales, and for step 2 its stage 1 networks, into the arm's work folder.

    Experiment 574's `stats_file` and `pretrained_file` then find them unchanged. The links point
    at files that nothing in phase B writes.
    """
    source = control_work(hidden=hidden)
    for month in months:
        link(
            source=source / "stats" / "B1" / f"{month}.npz",
            target=Path(e.stats_file(month=month)),
        )
        if command == "step2":
            for seed in seeds:
                target = Path(e.pretrained_dir()) / f"{month}_s{seed}.pt"
                link(source=source / f"pretrained_{k740.TAG}" / target.name, target=target)


def link_test_rows(*, root: Path) -> None:
    """Link `root/inputs/raw_test` to experiment 760's test matrices."""
    target = root / "inputs" / "raw_test"
    target.parent.mkdir(parents=True, exist_ok=True)
    wanted = common.E760_INPUTS / "raw_test"
    if target.is_symlink() or target.exists():
        relink(target=target, source=wanted)
    else:
        target.symlink_to(wanted)


# --- the closure ---------------------------------------------------------------------------------


def patch_e669_common() -> None:
    """Replace experiment 669's hard-coded folds and origin count with phase B's 25 folds.

    Runs after `install_arm` and before the closure's fit script is imported. The fit script
    asserts at import that its months lie in `e00669_common.MONTHS`, `e00669_testrows` asserts the
    origin count, and `origin_days` lists the origins.
    """
    import e00669_common as k  # ty: ignore[import-not-found]

    k.MONTHS = common.MONTHS_B  # ty: ignore[invalid-assignment]
    k.FIRST_ORIGIN_DAY = FIRST_ORIGIN_DAY  # ty: ignore[invalid-assignment]
    k.N_ORIGINS = N_ORIGINS  # ty: ignore[invalid-assignment]


def summary_demand_frame(*, run: datetime, summary_dir: Path, folder: Path) -> Path:
    """Return a demand-frame file for `run` built from the ENS summary of the run.

    Experiment 574's `build_test` reads a demand frame per test origin only to assert that the
    weather run precedes the origin and that the frame's origin is the test origin. The frames on
    disk end on 2026-10-31 and start on 2025-07-01, so for every other origin the same assertion
    is made on the summary file: its origins must be that day at 09:00 UTC
    (`summary_origin_problems`), and the frame this function writes carries those origins with
    `nwp_init_time` 9 hours earlier.

    Args:
        run: The weather run whose demand frame is needed.
        summary_dir: The folder of the ENS summary files, one per run.
        folder: The folder that holds the demand-frame files.

    Returns:
        The path of the demand-frame file of the run.

    Raises:
        IsolationError: If the summary file is missing or holds an origin that is not 09:00 UTC
            of the run's day.
    """
    import polars as pl

    summary = summary_dir / f"init={run:%Y-%m-%d}.parquet"
    if not summary.exists():
        msg = f"no demand frame and no ENS summary for the run of {run}: {summary}"
        raise k740.IsolationError(msg)
    origins = pl.read_parquet(summary, columns=["power_fcst_init_time"])[
        "power_fcst_init_time"
    ].unique()
    problems = summary_origin_problems(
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


def patch_inputs(*, e: Any, root: Path) -> None:
    """Point experiment 669's inputs at experiment 760's, after `e00669_fold.install` set them.

    The expected-weather cache is a fresh folder under the arm's root, which the arm builds
    itself on its first step 2.
    """
    stale: Any = sys.modules["e00410_stale_predict"]
    f437: Any = sys.modules["e00437_features"]
    e.prep.RAW_DIR = common.E760_INPUTS / "raw"
    e.prep.SUMMARY_DIR = common.E760_INPUTS / "ens_summary_nodes"
    f437.TRAILING_DIR = common.E760_INPUTS / "trailing437_nodes"
    stale.FLAGGED_KEYS = common.E760_INPUTS / "flagged_keys.parquet"
    e.W560 = root / "inputs" / "w560"
    patch_demand_frames(e=e, root=root)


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


def check_isolation(
    *, f669: Any, arm: str, base: Path, hidden: bool, attributes: dict[str, tuple[str, ...]]
) -> None:
    """Assert every isolation rule of phase B; raise `IsolationError` on the first broken one.

    Args:
        f669: Experiment 669's fit module.
        arm: The arm, for the message.
        base: The arm's `E00669_ROOT` (`common.run_root`); the hidden run's is `base/hidden_gate`.
        hidden: Whether the run is the hidden-power gate's.
        attributes: Further attributes of imported modules to check (this module's and the
            caller's), by module name.
    """
    import e00087_common as common087  # ty: ignore[import-not-found]
    import e00418_prep as prep418  # ty: ignore[import-not-found]
    import e00611_pool as pool  # ty: ignore[import-not-found]
    import e00633_common as k633  # ty: ignore[import-not-found]
    import e00669_common as k  # ty: ignore[import-not-found]
    import e00669_fold as fold  # ty: ignore[import-not-found]
    import e00669_testrows  # ty: ignore[import-not-found]  # noqa: F401 - for the attribute check

    wanted = {**k740.IMPORTED_ATTRIBUTES, **ATTRIBUTES_USED, **attributes}
    missing = [
        f"{name}.{a}"
        for name, names in wanted.items()
        for a in names
        if not hasattr(sys.modules.get(name), a)
    ]
    e = f669.e
    root = Path(os.environ["E00669_ROOT"])
    work = root / "work" / k740.GROUP
    stale = sys.modules["e00410_stale_predict"]
    names = e.data.non_lag_layout()[1]
    series = [k740.SERIES_28, k740.SERIES_27]
    table = pool.group_table()
    inputs = common.E760_INPUTS
    rules = {
        "every imported attribute exists": not missing,
        "e00669_common.ROOT is the run's root": Path(k.ROOT) == root,
        "the root is the arm's or its hidden_gate": root in {base, base / "hidden_gate"},
        "the hidden run has its own root": (root.name == "hidden_gate") == hidden,
        "e00669_fold.HIDE matches --hidden": bool(fold.HIDE) == hidden,
        "the root is under the experiment root": root.is_relative_to(common.top_root()),
        "e00669_fit.W is the run's work folder": Path(f669.W) == work,
        "e00574_fit.W and WORK are the run's": Path(e.W) == work and Path(e.WORK) == root,
        "e00611_pool.WORK is the run's root": Path(pool.WORK) == root,
        "the months are phase B's": tuple(k.MONTHS) == common.MONTHS_B
        and k.FIRST_ORIGIN_DAY == FIRST_ORIGIN_DAY
        and k.N_ORIGINS == N_ORIGINS,
        "the grid ends on 2026-12-19 23:30": k633.GRID_END == GRID_END == common087.GRID_END,
        "the tag is experiment 669's": k.TAG == k740.TAG == e.SPEC.tag,
        "pre-training matrices are the group's links": Path(prep418.RAW_DIR)
        == work / "raw_pretrain",
        "training matrices are experiment 760's": Path(e.prep.RAW_DIR) == inputs / "raw",
        "summaries are experiment 760's": Path(e.prep.SUMMARY_DIR) == inputs / "ens_summary_nodes",
        "trailing tables are experiment 760's": Path(sys.modules["e00437_features"].TRAILING_DIR)
        == inputs / "trailing437_nodes",
        "flags are experiment 760's": Path(stale.FLAGGED_KEYS) == inputs / "flagged_keys.parquet",
        "raw_table's cache is the run's": Path(e.W560) == root / "inputs" / "w560",
        "the power grid is experiment 760's": k740.observed_path(arm="R")
        == inputs / "observed.parquet"
        == Path(common087.OBSERVED_PATH),
        "pre-trained weights go under the run's root": Path(e.pretrained_dir()).is_relative_to(
            work
        ),
        "step-2 weights go under the run's root": Path(
            e.step2_file(month=common.SMOKE_MONTH, seed=0)
        ).is_relative_to(work),
        "fine-tuned weights go under the run's root": Path(
            e.model_file(tag=k740.TAG, month=common.SMOKE_MONTH, day=0, seed=0)
        ).is_relative_to(work),
        "B1 scales go under the run's root": Path(
            e.stats_file(month=common.SMOKE_MONTH)
        ).is_relative_to(work),
        "the lag clip is 5": float(e.prep.INPUT_CLIP_SD) == k740.LAG_CLIP_SD,
        "the lag cap is 3.5 hours": e.SPEC.cap_steps == e.lg.CAP_3_5H == 7,
        "the fine-tune window is 730 days": int(e.c.WINDOW_DAYS)
        == FINE_TUNE_WINDOW_DAYS
        == int(e.prep.WINDOW_DAYS),
        "the sites and series are D1 and D6": table["site"].to_list() == list(SITES)
        and table["time_series_id"].to_list() == series
        and set(e.EX.rows) == {0, 1},
        "the 37 non-lag columns hold no power": len(names) == N_NON_LAG_COLUMNS
        and not any("lag" in n or "power" in n for n in names),
    }
    broken = [rule for rule, holds in rules.items() if not holds]
    if missing:
        print("missing attributes:", missing, flush=True)
    if broken:
        msg = f"arm {arm}: isolation rules broken: {broken}"
        raise k740.IsolationError(msg)
    k740.assert_installed(arm="R")
    check_w560(e=e)
    print(f"arm {arm}: {len(rules)} isolation rules hold", flush=True)


# --- records -------------------------------------------------------------------------------------


def rows_digest(*, rows: Any) -> str:
    """Return a SHA-256 of a fold's built rows: inputs, targets, keys, and held-out flags."""
    digest = hashlib.sha256()
    for part in (rows.x, rows.y, rows.primary, rows.origin_idx, rows.target_idx, rows.is_val):
        digest.update(np.ascontiguousarray(part).tobytes())
    return digest.hexdigest()


def is_long_window(*, e: Any) -> bool:
    """Return True while the long window (step 2) is installed."""
    return float(e.prep.WINDOW_DAYS) != FINE_TUNE_WINDOW_DAYS


@contextlib.contextmanager
def window(*, e: Any, days: float) -> Generator[None]:
    """Set the training window of `build_fold` and `select_rows`."""
    saved = (e.prep.WINDOW_DAYS, e.c.WINDOW_DAYS)
    e.prep.WINDOW_DAYS = e.c.WINDOW_DAYS = days
    try:
        yield
    finally:
        e.prep.WINDOW_DAYS, e.c.WINDOW_DAYS = saved


def recorded_by_r(*, month: str, control: Path) -> dict[str, Any] | None:
    """Return the scaler and row digests that arm R recorded for a fold in its checks files."""
    for path in sorted((control / "checks").glob("*.json")):
        found = json.loads(path.read_text()).get("months", {}).get(month)
        if found and "standardiser_sha256" in found and "rows_sha256" in found:
            return found
    return None


def r_scalers(*, e: Any, month: str, control: Path, smoke: bool) -> k751.Scalers:
    """Return arm R's scalers of a fold, as arm R's own `build_month` produces them.

    The rows are experiment 760's matrices over 730 days with experiment 760's flags. When arm R's
    checks file holds the fold, the standardiser, target statistics, lag statistics, and the
    730-day rows' digest must equal it; a real run without arm R's record raises.

    Args:
        e: Experiment 574's fit module.
        month: The fold.
        control: Arm R's root (`control_root`), whose `checks/` folder holds the record.
        smoke: Whether the run is a smoke run, which accepts a fold arm R recorded nothing for.

    Returns:
        The scalers of the fold.

    Raises:
        GateFailedError: If a recorded value differs.
        ControlMissingError: If arm R recorded nothing for the fold in a real run.
    """
    if month in SCALERS:
        return SCALERS[month]
    saved = (e.prep.WINDOW_DAYS, e.c.WINDOW_DAYS)
    e.prep.WINDOW_DAYS = e.c.WINDOW_DAYS = FINE_TUNE_WINDOW_DAYS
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
    recorded = recorded_by_r(month=month, control=control)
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
            raise k751.GateFailedError(msg)
    elif not smoke:
        msg = f"{month}: arm R recorded no scalers; experiment 760's arm R is incomplete"
        raise ControlMissingError(msg)
    else:
        print(f"{month}: arm R recorded no scalers; self-consistency only", flush=True)
    SCALERS[month] = scalers
    return scalers


def install_scalers(*, e: Any, control: Path, smoke: bool) -> None:
    """Wrap `build_fold`, `lag_stats`, and `build_month` so every arm uses arm R's scalers."""
    prep = e.prep
    ORIGINAL.update(
        build_fold=e.data.build_fold, lag_stats=e.lg.lag_stats,
        fit=prep.Standardiser.__dict__["fit"],
    )  # fmt: skip

    def build_fold(*, refit: datetime, clean: np.ndarray) -> Any:
        """Build the fold's rows standardised with arm R's standardiser and target statistics."""
        scalers = r_scalers(e=e, month=f"{refit:%Y-%m}", control=control, smoke=smoke)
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
        return r_scalers(e=e, month=CURRENT["month"], control=control, smoke=smoke).lag_stats.copy()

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
        k751.assert_scalers_equal(
            a=built, b=r_scalers(e=e, month=month, control=control, smoke=smoke), what=month
        )
        BUILD[month] = {
            "long_window": is_long_window(e=e), "rows_built": len(mr.y),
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


def record_cams_finite(*, e: Any) -> None:
    """Record the share of finite raw CAMS values per stage and fold, and raise below 1.

    `Extras.scale` turns a NaN into the standardised column mean without a message, so a missing
    CAMS day would change the network's input silently. Every stage after pre-training must read
    finite values in a real run.

    Args:
        e: Experiment 574's fit module, whose `EX.scale` this function wraps.

    Raises:
        GateFailedError: Later, from the wrapped `scale`, if a raw CAMS value is not finite.
    """
    ex = e.EX
    names = list(e.cols569.COLUMNS[e.SPEC.b1])
    columns = [names.index(n) for n in CAMS_COLUMNS]
    inner = ex.scale

    def scale(*, raw: np.ndarray) -> np.ndarray:
        """Count the finite raw CAMS values of the call, then scale as before."""
        stage, month = str(f740.STATE["stage"]), str(f740.STATE.get("month", ""))
        block = np.asarray(raw)[:, columns]
        tally = CAMS_FINITE.setdefault(stage, {}).setdefault(month, [0, 0])
        tally[0] += int(np.isfinite(block).sum())
        tally[1] += int(block.size)
        if stage != "pretrain" and not np.isfinite(block).all():
            bad = int((~np.isfinite(block)).sum())
            msg = f"{month} {stage}: {bad} raw CAMS values are not finite"
            raise k751.GateFailedError(msg)
        return inner(raw=raw)

    ex.scale = scale


# --- step 2 on the long window, and stage 3 ------------------------------------------------------


def write_fit_log(*, e: Any, stage: str, month: str, seed: int, body: dict[str, Any]) -> None:
    """Write one fit's JSON log under `logs/e760/<stage>/`."""
    e.c.write_json(obj=body, path=Path(e.W) / "logs" / "e760" / stage / f"{month}_s{seed}.json")


def step2_long(*, e: Any, args: argparse.Namespace) -> None:
    """Run experiment 740's step 2 on the long window (RL's), then log each fit's records."""
    import torch  # ty: ignore[import-not-found]

    for month in args.months:
        todo = [s for s in args.seeds if not e.step2_file(month=month, seed=s).exists()]
        if not todo:
            continue
        with window(e=e, days=k751.long_window_days(month=month)):
            e.step2(months=[month], seeds=todo, device=args.device)
        check_w560(e=e)
        built = BUILD[month]
        start = datetime.fromisoformat(LONG_WINDOW_START).replace(tzinfo=UTC)
        first_built = datetime.fromisoformat(built["first_valid_built"])
        if not built["long_window"] or not start <= first_built <= start + timedelta(days=3):  # ty: ignore[unsupported-operator]
            msg = f"{args.arm} {month}: step 2's rows start on {first_built}, not on {start}"
            raise k740.IsolationError(msg)
        for seed in todo:
            log = json.loads(
                (Path(e.W) / "logs" / "step2" / k740.TAG / f"{month}_s{seed}.json").read_text()
            )
            if datetime.fromisoformat(log["latest_valid"]) <= start:  # ty: ignore[unsupported-operator]
                msg = f"{args.arm} {month} s{seed}: step 2 read no row after {start}"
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
        e.fit_arm(months=[month], seeds=args.seeds, stress=False, limit=None, device=args.device)


READOUT_MATCH: Final[float] = 1e-5
"""A fold and seed's 11-level readout matches its stored forecast to this share of capacity."""


def passing_readouts(*, checks: Path) -> set[tuple[str, int]]:
    """Return the (fold, seed) pairs whose 11-level readout check passed, from the checks files.

    Args:
        checks: The arm's `checks` folder, which holds the `readout_test_*.json` files.

    Returns:
        The set of (fold, seed) pairs whose readout check passed.
    """
    passed: set[tuple[str, int]] = set()
    for path in sorted(checks.glob("readout_test_*.json")):
        body = json.loads(path.read_text())
        differences = body.get("readout_largest_difference_from_stored_11_levels", {})
        for key, value in differences.items():
            month, _, seed = key.rpartition("_s")
            if float(value) <= READOUT_MATCH:
                passed.add((month, int(seed)))
    return passed


def prune(
    *,
    work: Path,
    checks: Path,
    months: list[str],
    seeds: list[int],
    keep: frozenset[tuple[str, int]] = frozenset(),
) -> dict[str, int]:
    """Delete forecast files that no later step reads, once a fold's readout has matched.

    This is `cmd_prune` of experiment 760 (`e00760_fit.py`), widened to the files phase B leaves.
    For each fold and seed whose 11-level readout matched the stored forecast, it deletes the
    assembled variants (`fits/<tag>*/`, including the aged and removed variants) and the stored
    11-level forecast (`seed_preds/<tag>/`). The 13-level forecasts (`seed_preds13*`) and the saved
    networks stay. For every fold and seed read out as a variant (`cut`, `plus20`), the 11-level
    variant forecasts are deleted, because only the 13-level files are scored.

    Args:
        work: The arm's `work/<group>` folder.
        checks: The arm's `checks` folder.
        months: The folds to prune.
        seeds: The seeds to prune.
        keep: Folds and seeds whose stored 11-level forecast stays, because a later step reads it
            (the hidden-power comparison reads it once more).

    Returns:
        The number of files deleted, by folder kind.
    """
    passed = passing_readouts(checks=checks)
    counts = {"fits": 0, "seed_preds": 0, "seed_preds_variants": 0}
    for month in months:
        for seed in seeds:
            if (month, seed) in passed:
                for path in (work / "fits").glob(f"{common.TAG}*/{month}_*s{seed}.parquet"):
                    path.unlink()
                    counts["fits"] += 1
                stored = work / "seed_preds" / common.TAG / f"{month}_s{seed}.parquet"
                if stored.exists() and (month, seed) not in keep:
                    stored.unlink()
                    counts["seed_preds"] += 1
            for variant in common.READOUT_VARIANTS:
                eleven = work / f"seed_preds_{variant}" / common.TAG / f"{month}_s{seed}.parquet"
                if eleven.exists() and (work / f"seed_preds13_{variant}" / common.TAG).exists():
                    eleven.unlink()
                    counts["seed_preds_variants"] += 1
    return counts
