# ruff: noqa: E501, PLR0915
"""Experiment 770: the adapter from experiment 669's GSP input closure to the axial-attention network.

Experiment 756's adapter read experiment 740's inputs, which end in 2026-10. This module points
the same construction at experiment 760's extended inputs (the power grid to 2026-12, the flags,
the test matrices, the ENS summaries, and the expected-weather cache whose ENS history starts in
2020-10, so that no history cell of a development fold falls back to analysis weather). Nothing is
written into an earlier experiment's folder: experiment 632's dense-array cache is redirected to
`<data root>/cache`, and the chain's links are read only.

- `load_closure` installs arm R under `<data root>/chain` and imports experiment 669's fit module.
- `build_fold_data` builds the fold's dense arrays on the device, the ensemble target-row table, and
  the live history-weather source of experiment 725 (stage 1 reads the analysis weather everywhere).
- `FreshSource` and `FreshLiveSource` are M0f's sources: the newest visible power reading is 3.5
  hours old at the native origin, so the history starts at age 1 day and its weather table is
  experiment 725's table for ages 1 to 14.
"""

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, time, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import e00713_batch as bt  # ty: ignore[unresolved-import]
import e00713_inputs as inp713  # ty: ignore[unresolved-import]
import e00713_layout as lay  # ty: ignore[unresolved-import]
import e00725_batch as b725  # ty: ignore[unresolved-import]
import e00725_rule as rule  # ty: ignore[unresolved-import]
import e00740_common as k740  # ty: ignore[unresolved-import]
import e00770_common as mine
import e00770_patch  # noqa: F401  (sets N_PRIMARIES to 2 before the batch module is used)
import numpy as np
import polars as pl
import torch  # ty: ignore[unresolved-import]

PUBLICATION_DELAY: Final[timedelta] = timedelta(hours=9)
"""The native origin is 09:00 UTC, so the run of an origin's day was issued 9 hours earlier."""
NATIVE_ORIGIN_HOUR: Final[int] = 9
N_ENS_COLUMNS: Final[int] = rule.N_ENS_COLUMNS


# --- the weather rule for the fresh-power arm ---------------------------------------------------


def fresh_ages() -> np.ndarray:
    """Return the ages 1 to 14 of M0f's 14 history rows, newest first."""
    return np.arange(mine.FRESH_FIRST_AGE, mine.FRESH_FIRST_AGE + rule.N_ROWS, dtype=np.int64)


def cell_sources(*, rule_name: str, first_age: int) -> np.ndarray:
    """Return experiment 725's (14, 48, 21) table of weather sources for history rows from `first_age`.

    A copy of `e00725_rule.cell_sources` with the rows' ages as an argument: at `first_age` 2 the
    table equals experiment 725's (a test asserts that). A token's source depends on its stamp (the
    CAMS and day-summary cells) and on its row's age (the ERA5 cells), so the table of ages 1 to 14
    differs from the table of ages 2 to 15.

    Args:
        rule_name: `L`, `Z`, or `E`.
        first_age: The age in days of the newest history row.

    Returns:
        The int8 table with experiment 725's codes.
    """
    assert rule_name in rule.RULES, rule_name
    ages = np.arange(first_age, first_age + rule.N_ROWS, dtype=np.int64)
    day = rule.REFERENCE_DAY
    c = rule.STEPS_PER_DAY * day + rule.STEPS_PER_DAY // 2
    g = c - rule.STEPS_PER_DAY * ages[:, None] + np.arange(rule.STEPS_PER_DAY)[None, :]
    out = np.empty((rule.N_ROWS, rule.STEPS_PER_DAY, rule.N_WEATHER_COLUMNS), dtype=np.int8)
    out[..., list(rule.CAMS_COLUMNS)] = rule.SRC_CAMS
    out[..., list(rule.ERA5_COLUMNS)] = rule.SRC_ERA5
    out[..., list(rule.DAY_COLUMNS)] = rule.SRC_DAY
    if rule_name == "Z":
        return out
    cams_ok = rule.cams_source_index(grid_index=g) <= rule.STEPS_PER_DAY * (day - 2)
    era5_ok = np.broadcast_to((ages >= rule.ERA5_FIRST_AGE)[:, None], g.shape)
    for col in rule.CAMS_COLUMNS:
        out[..., col] = np.where(cams_ok, rule.SRC_CAMS, rule.SRC_ENS)
    for col in rule.ERA5_COLUMNS:
        out[..., col] = np.where(era5_ok, rule.SRC_ERA5, rule.SRC_ENS)
    if rule_name == "E":
        out[..., : rule.N_ENS_COLUMNS] = rule.SRC_ENS
    later = (g // rule.STEPS_PER_DAY - 1) > (day - rule.CAMS_LAST_DAY_BEFORE)
    out[..., list(rule.DAY_COLUMNS)] = np.where(later, rule.SRC_DAY_D3, rule.SRC_DAY)[..., None]
    return out


def reference_table(*, contract: datetime, rule_name: str, first_age: int) -> np.ndarray:
    """Return experiment 725's `reference_table` for history rows from `first_age`, by datetime arithmetic alone.

    A copy of `e00725_rule.reference_table` with the age of the newest row as an argument (no grid
    index appears, so it is independent of `cell_sources`). At `first_age` 2 it equals experiment
    725's, which a test asserts.

    Args:
        contract: The 12:00 UTC contract origin as an aware UTC datetime.
        rule_name: `L`, `Z`, or `E`.
        first_age: The age in days of the newest history row.

    Returns:
        The int8 table with experiment 725's codes.
    """
    native = contract - timedelta(hours=3)
    day_d = contract.date()
    cams_limit = datetime.combine(day_d - timedelta(days=2), time(0), tzinfo=UTC)
    era5_limit = native - timedelta(hours=rule.ERA5_LAG_HOURS)
    out = np.empty((rule.N_ROWS, rule.STEPS_PER_DAY, rule.N_WEATHER_COLUMNS), dtype=np.int8)
    for slot, age in enumerate(range(first_age, first_age + rule.N_ROWS)):
        stamps = [
            contract - timedelta(days=age) + timedelta(minutes=30 * j)
            for j in range(rule.STEPS_PER_DAY)
        ]
        row_era5 = all(max(s, rule._local_day_end(stamp=s)) <= era5_limit for s in stamps)
        for j, stamp in enumerate(stamps):
            cams_stamp = stamp if stamp.minute == 0 else stamp + timedelta(minutes=30)
            cams_in_hand = cams_stamp <= cams_limit
            for col in rule.CAMS_COLUMNS:
                out[slot, j, col] = (
                    rule.SRC_CAMS if cams_in_hand and rule_name != "E" else rule.SRC_ENS
                )
                if rule_name == "Z":
                    out[slot, j, col] = rule.SRC_CAMS
            for col in rule.ERA5_COLUMNS:
                out[slot, j, col] = rule.SRC_ERA5 if row_era5 and rule_name != "E" else rule.SRC_ENS
                if rule_name == "Z":
                    out[slot, j, col] = rule.SRC_ERA5
            later = (stamp.date() - timedelta(days=1)) > day_d - timedelta(
                days=rule.CAMS_LAST_DAY_BEFORE
            )
            for col in rule.DAY_COLUMNS:
                out[slot, j, col] = rule.SRC_DAY_D3 if later and rule_name != "Z" else rule.SRC_DAY
    return out


def check_fresh_batch(*, batch: bt.Assembled) -> None:
    """Assert M0f's origin-time rules on a batch (the cheap checks of experiment 713 are skipped).

    No visible history token is newer than the native origin minus `FRESH_CAP_STEPS`, a token that
    is not visible carries power 0, every target token is after the native origin, and every
    history token is older than the target row's first token.
    """
    inp = batch.inputs
    limit = (batch.c_idx - lay.NATIVE_OFFSET_STEPS - mine.FRESH_CAP_STEPS)[:, None, None]
    assert bool(((batch.hist_idx <= limit) | ~inp.hist_visible).all()), (
        "power newer than the native origin minus 3.5 h"
    )
    assert bool((inp.hist_power[~inp.hist_visible] == 0).all()), "a masked token carries power"
    assert bool((batch.target_idx > (batch.c_idx - lay.NATIVE_OFFSET_STEPS)[:, None]).all())
    assert bool((batch.hist_idx < batch.target_idx[:, :1, None]).all()), "history after the target"
    assert not bool(inp.hist_visible[~inp.row_exists].any()), "a visible token in an absent row"


class FreshSource(bt.Source):
    """Experiment 713's source with M0f's history: ages 1 to 14 and a power cap of 3.5 hours."""

    def __init__(self, **kwargs: Any) -> None:
        """Build the parent's arrays, then set the history ages to 1 to 14."""
        super().__init__(**kwargs)
        self.default_ages = torch.from_numpy(fresh_ages()).to(self.device)

    def with_power_in(self, *, power_in: torch.Tensor) -> FreshSource:  # ty: ignore[invalid-method-override]
        """Return a fresh source that reads `power_in` as history and keeps the targets."""
        return FreshSource(
            power_z=self.power_z, dense_weather=self.dense_weather,
            dense_datetime=self.dense_datetime, day_type=self.day_type, ens=self.ens,
            power_in=power_in,
        )  # fmt: skip

    def assemble(self, **kwargs: Any) -> bt.Assembled:  # ty: ignore[invalid-method-override]
        """Assemble with the 3.5-hour cap, then check the origin-time rules."""
        kwargs.setdefault("cap_steps", mine.FRESH_CAP_STEPS)
        out = super().assemble(**kwargs)
        check_fresh_batch(batch=out)
        return out


class FreshLiveSource(b725.LiveSource):
    """Experiment 725's live source with M0f's history: ages 1 to 14, cap 3.5 hours, own weather table."""

    def __init__(self, **kwargs: Any) -> None:
        """Build the live source, then replace its weather table by the table of ages 1 to 14."""
        super().__init__(**kwargs)
        self.default_ages = torch.from_numpy(fresh_ages()).to(self.device)
        self._set_table()

    def _set_table(self) -> None:
        """Set the cell-source codes and the ENS mask from the table of ages 1 to 14."""
        codes = cell_sources(rule_name=self.rule_name, first_age=mine.FRESH_FIRST_AGE)
        self.codes = torch.from_numpy(codes).to(self.device)
        self.rule_ens = torch.from_numpy(codes[..., : rule.N_ENS_COLUMNS] == rule.SRC_ENS).to(
            self.device
        )

    def assemble(self, **kwargs: Any) -> bt.Assembled:  # ty: ignore[invalid-method-override]
        """Assemble with the 3.5-hour cap, then check the origin-time rules."""
        kwargs.setdefault("cap_steps", mine.FRESH_CAP_STEPS)
        out = super().assemble(**kwargs)
        check_fresh_batch(batch=out)
        return out


# --- the closure --------------------------------------------------------------------------------


@dataclass
class Pipeline:
    """The imported modules of the GSP pipeline, after the fold patch."""

    e: ModuleType  # experiment 574's `e00574_fit`
    fold: ModuleType  # experiment 669's `e00669_fold`
    d632: ModuleType  # experiment 632's `e00632_data`
    f669: ModuleType  # experiment 669's `e00669_fit`
    month: str
    phase: str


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
        if run_date > origin:
            problems.append(f"run {run_date} is issued after origin {origin}")
    return problems


def summary_demand_frame(*, run: datetime, summary_dir: Path, folder: Path) -> Path:
    """Return a demand-frame file for `run` built from experiment 760's ENS summary of the run.

    Experiment 574's `build_test` reads a demand frame per test origin only to assert that the
    weather run precedes the origin and that the frame's origin is the test origin. The frames on
    disk end on 2026-10-31, so for every other origin the same assertion is made on the summary
    file: its origins must be that day at 09:00 UTC, and the frame this function writes carries
    those origins with `nwp_init_time` 9 hours earlier.

    Args:
        run: The weather run.
        summary_dir: The folder of experiment 760's ENS summaries.
        folder: The folder the frame is written to.

    Returns:
        The path of the demand-frame file.

    Raises:
        k740.IsolationError: If the summary file is missing or holds an origin that is not 09:00
            UTC of the run's day.
    """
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


def patch_demand_frames(*, e: Any, folder: Path) -> None:
    """Fall back to `summary_demand_frame` where neither experiment 669's nor 633's frame exists."""
    original = e.common.demand_frame_path

    def demand_frame_path(*, run: datetime) -> Path:
        path = original(run=run)
        if path.exists():
            return path
        return summary_demand_frame(run=run, summary_dir=Path(e.prep.SUMMARY_DIR), folder=folder)

    e.common.demand_frame_path = demand_frame_path


def patch_inputs(*, e: Any, hidden: bool) -> None:
    """Point experiment 669's inputs at experiment 760's, after `e00669_fold.install` set them.

    Args:
        e: Experiment 574's fit module as the closure loaded it.
        hidden: Whether this is the hidden-power gate (its own chain root).
    """
    stale: Any = sys.modules["e00410_stale_predict"]
    f437: Any = sys.modules["e00437_features"]
    e.prep.RAW_DIR = mine.E760_INPUTS / "raw"
    e.prep.SUMMARY_DIR = mine.E760_INPUTS / "ens_summary_nodes"
    f437.TRAILING_DIR = mine.E760_INPUTS / "trailing437_nodes"
    stale.FLAGGED_KEYS = mine.FLAGGED_KEYS
    e.W560 = mine.chain_root(hidden=hidden) / "arm_R" / "inputs" / "w560"
    e.stats_file = lambda *, month: mine.E760_STATS / f"{month}.npz"  # arm R's own B1 statistics
    patch_demand_frames(
        e=e, folder=mine.chain_root(hidden=hidden) / "arm_R" / "inputs" / "frames_stub"
    )


def check_w560(*, e: Any) -> None:
    """Raise unless the cached expected-weather table spans the extended grid and the long window."""
    cache = Path(e.W560) / "expected" / "expected_ft_origin.npy"
    if not cache.exists():
        msg = f"the expected-weather cache {cache} is missing"
        raise mine.CheckFailedError(msg)
    origin = np.load(cache, mmap_mode="r")
    c = e.c
    idx = (c.us(t=datetime(2021, 11, 1, tzinfo=UTC)) - c.prep422.GRID_START_US) // c.prep422.STEP_US
    if origin.shape[1] != c.data.grid_length() or not (origin[:, idx] > 0).all():
        msg = f"the expected-weather cache {cache} does not cover 2021-11-01 or the grid"
        raise mine.CheckFailedError(msg)


def load_closure(*, month: str, phase: str, hidden: bool = False) -> Pipeline:
    """Install arm R under the chain root and import experiment 669's fit module for one fold.

    The order is fixed, because `install_arm` refuses once `e00669_common` is imported and
    `e00669_fold.install` sets the input paths at import: patch the grid end, patch the power file,
    `install_arm`, patch experiment 669's months and origins, import the fit module, then patch the
    input paths.

    Args:
        month: The fold, such as `2026-01`.
        phase: `train` (the cleaned power is NaN from the cutoff on, in two places) or `predict`.
        hidden: The hidden-power gate: the power file under the hidden chain root holds no reading
            from the cutoff on, and the code does not hide it a second time.

    Returns:
        The imported modules.

    Raises:
        CheckFailedError: If a finite reading remains at or after the cutoff in the train phase.
    """
    if phase not in {"train", "predict"}:
        msg = f"phase {phase}"
        raise ValueError(msg)
    mine.link_chain(root=mine.chain_root(hidden=hidden))
    os.environ["E00740_ROOT"] = str(mine.chain_root(hidden=hidden))
    os.environ["E00669_HIDE"] = "1" if phase == "train" and not hidden else "0"
    import e00633_common as k633  # ty: ignore[unresolved-import]

    k633.GRID_END = mine.GRID_END  # ty: ignore[invalid-assignment]  # before install_arm's redirect
    k740.observed_path = lambda *, arm: mine.observed_path(hidden=hidden)
    k740.install_arm(arm="R")  # experiment 669's root is the chain's `arm_R` folder
    import e00669_common as k669  # ty: ignore[unresolved-import]

    k669.MONTHS = mine.E669_MONTHS  # ty: ignore[invalid-assignment]
    k669.FIRST_ORIGIN_DAY = mine.FIRST_ORIGIN_DAY  # ty: ignore[invalid-assignment]
    k669.N_ORIGINS = mine.N_ORIGINS  # ty: ignore[invalid-assignment]
    saved = sys.argv
    sys.argv = ["e00669_fit.py", "fit", "--group", mine.GROUP, "--months", month, "--seeds", "0"]
    try:
        import e00669_fit as f669  # ty: ignore[unresolved-import]
    finally:
        sys.argv = saved
    import e00632_data as d632  # ty: ignore[unresolved-import]
    import e00669_fold as fold  # ty: ignore[unresolved-import]

    e = f669.e
    cache = mine.DATA_DIR / "cache"
    cache.mkdir(parents=True, exist_ok=True)
    d632.CACHE = cache  # nothing may be written into experiment 632's folder
    patch_inputs(e=e, hidden=hidden)
    check_w560(e=e)
    k740.assert_installed(arm="R")
    if (phase == "train" and not hidden) != bool(fold.HIDE):
        msg = f"phase {phase} but e00669_fold.HIDE is {fold.HIDE}"
        raise mine.CheckFailedError(msg)
    return Pipeline(e=e, fold=fold, d632=d632, f669=f669, month=month, phase=phase)


# --- the fold -----------------------------------------------------------------------------------


@dataclass
class FoldData:
    """Everything one fold's training or prediction job reads."""

    month: str
    source: bt.Source
    cutoff_idx: int
    target_mean: np.ndarray
    target_std: np.ndarray
    clean: np.ndarray
    fingerprint: str
    train_ens_days: tuple[int, int]
    test_origin_idx: np.ndarray | None
    test_keys: dict[str, np.ndarray] | None
    dropped_per_fold: dict[str, int]
    ens_found: np.ndarray | None = None
    stats_hash: str = ""
    cams_zero: np.ndarray | None = None
    fresh: bool = False
    rows: tuple[Any, Any] | None = None


def flagged_counts(*, cutoff_us: int, month: str) -> dict[str, int]:
    """Return the `substation_zero` flags of the two series that the cleaning dropped, per fold.

    Counts the flagged half-hours before the cutoff (dropped from the training window) and those in
    the scored window (the month and the 15 days after it), at each series.
    """
    flags = pl.read_parquet(mine.FLAGGED_KEYS).filter(
        pl.col("time_series_id").is_in(list(mine.SERIES))
    )
    cutoff = datetime.fromtimestamp(cutoff_us / 1e6, tz=UTC)
    year, mon = (int(part) for part in month.split("-"))
    month_end = datetime(year + (mon == 12), mon % 12 + 1, 1, tzinfo=UTC)
    out: dict[str, int] = {}
    for series in mine.SERIES:
        times = flags.filter(pl.col("time_series_id") == series)["valid_time"].dt.replace_time_zone(
            "UTC"
        )
        out[f"flagged_before_cutoff_{series}"] = int((times < cutoff).sum())
        out[f"flagged_in_scored_window_{series}"] = int(
            ((times >= cutoff) & (times < month_end + timedelta(days=15))).sum()
        )
    return out


def ens_history_arrays(
    *, pipe: Pipeline, base: Any, b1_mean: np.ndarray, b1_std: np.ndarray, n_grid: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray]:
    """Return experiment 725's ENS history cache for the 2 series, standardised with the fold's statistics.

    The cache is built in memory from the stored `ft` table of experiment 560 (step-held ENS
    summaries) and experiment 562's B1 lookup, read through experiment 760's expected-weather
    cache, whose ENS history starts in 2020-10. A cell is `found` where both rows exist.

    Args:
        pipe: The loaded closure of the fold.
        base: Experiment 725's batch module, which owns the grid and the live-history source.
        b1_mean: The fold's mean of each B1 column.
        b1_std: The fold's standard deviation of each B1 column.
        n_grid: The number of half-hours of the grid.

    Returns:
        `ens_z` (2, G, 19) float16, `ens_found` (2, G) bool, `ens_origin` (2, G) int64, and the
        found mask as NumPy for the fallback count.
    """
    import e00422_prep as prep422  # ty: ignore[unresolved-import]
    import e00562_columns as c562  # ty: ignore[unresolved-import]
    import e00725_sources as s725  # ty: ignore[unresolved-import]

    expected = Path(pipe.e.W560) / "expected"
    for name in ("expected_ft_cols.npy", "expected_ft_origin.npy"):
        if not (expected / name).exists():
            msg = f"{expected / name} is missing; `raw_table` would write it into an earlier folder"
            raise mine.CheckFailedError(msg)
    cols, origin = pipe.e.d560.raw_table(source="ft", cache=expected)
    lookup = c562.TableLookup(columns=c562.TABLE_ARMS["B1"])
    raw, origin_idx, found = s725.assemble_raw(
        cols=cols, origin_us=np.asarray(origin), grid_start_us=int(prep422.GRID_START_US),
        b1_lookup=lookup, n_grid=n_grid,
    )  # fmt: skip
    cache = s725.EnsCache(raw=raw, origin_idx=origin_idx, found=found)
    std = base.standardiser
    ens_z = s725.standardise_cache(
        cache=cache, weather_mean=std.mean[: s725.N_WEATHER], weather_std=std.std[: s725.N_WEATHER],
        b1_mean=b1_mean, b1_std=b1_std,
    )  # fmt: skip
    return (
        torch.from_numpy(ens_z),
        torch.from_numpy(found),
        torch.from_numpy(origin_idx.astype(np.int64)),
        found,
    )


def build_fold_data(
    *,
    pipe: Pipeline,
    device: str,
    fresh: bool = False,
    live_history: bool = True,
    keep_rows: bool = False,
    hidden: bool = False,
) -> FoldData:
    """Build the fold's dense arrays, statistics, ensemble table, and live history source.

    Follows experiment 713's `build_fold_data` with experiment 669's names: the fold's cutoff is
    `e00669_fold.month_start(month)`, and the phase is this module's argument. In the train phase the
    cleaned power is NaN from the cutoff on, which is asserted here once more.

    Args:
        pipe: The imported closure.
        device: `cuda` or `cpu`.
        fresh: Build M0f's sources (history ages 1 to 14, power cap of 3.5 hours).
        live_history: Whether stages 2 and 3 and prediction read experiment 725's live history
            weather (every arm does; stage 1 reads the analysis weather and so builds its own source
            from `FoldData.source` with `stage_one_source`).
        keep_rows: Keep the Candidate's rows for checks.
        hidden: The hidden-power gate: do not set the power NaN in code (the file holds none).

    Returns:
        The fold's data.
    """
    e, d, fold = pipe.e, pipe.d632, pipe.fold
    import e00422_prep as prep422  # ty: ignore[unresolved-import]

    clean = e.c.clean_stack()
    if clean.shape[0] != len(mine.SERIES):
        msg = f"the pool holds {clean.shape[0]} series"
        raise mine.CheckFailedError(msg)
    truth, _capacity, _sites = k740.cleaned_truth()
    expected = np.stack([truth["D1"], truth["D6"]])
    k740.assert_d1_sign(arm="R", d1_mean=float(np.nanmean(clean[0])), what="clean_stack() row")
    cut_dt = fold.month_start(month=pipe.month)
    cutoff_idx = int((int(cut_dt.timestamp() * 1e6) - prep422.GRID_START_US) // prep422.STEP_US)
    # the pool's clean stack is experiment 740's cleaned truth, wherever the train phase hides it
    before = slice(None, cutoff_idx) if pipe.phase == "train" else slice(None)
    if not np.array_equal(clean[:, before], expected[:, before], equal_nan=True):
        msg = "clean_stack() differs from cleaned_truth()"
        raise mine.CheckFailedError(msg)
    if pipe.phase == "train":
        if not hidden:
            clean = clean.copy()
            clean[:, cutoff_idx:] = np.nan
        if bool(np.isfinite(clean[:, cutoff_idx:]).any()):
            msg = "a finite reading remains at or after the cutoff in the train phase"
            raise mine.CheckFailedError(msg)
    mr = e.build_month(month=pipe.month, clean=clean)
    base = mr.base
    mean_all, std_all, mask_all = (
        base.standardiser.mean,
        base.standardiser.std,
        base.standardiser.mask,
    )
    keep = list(range(7)) + list(range(14, 35))
    stat = d.Fold(
        mean=mean_all[keep], std=std_all[keep], standardise=mask_all[keep].astype(bool),
        target_mean=base.target_mean, target_std=base.target_std, train_end=0,
        first_valid=np.zeros(len(base.target_mean), dtype=np.int64),
    )  # fmt: skip
    raw = d.dense_raw()
    b1_grid, cams = d.dense_b1()
    stats_path = Path(e.stats_file(month=pipe.month))
    npz = np.load(stats_path)
    b1_g, b1_c = d.b1_scale(grid=b1_grid, cams=cams, mean=npz["mean"], std=npz["std"], device="cpu")
    std28 = d.standardised_inputs(raw=raw, fold=stat, device="cpu")
    n_grid = std28.shape[1]
    stamp_us = prep422.GRID_START_US + np.arange(n_grid, dtype=np.int64) * prep422.STEP_US
    day_code = np.clip(stamp_us // d.DAY_US - 1 - d.DAY0, 0, d.N_DAYS - 1)
    cams_dense = b1_c[:, torch.from_numpy(day_code)].half()
    dense_weather = torch.cat([std28[..., : d.N_WEATHER], b1_g, cams_dense], dim=-1)
    dense_datetime = std28[..., d.N_WEATHER :]
    if dense_weather.shape[-1] != bt.TOP_WIDTH or dense_datetime.shape[-1] != 21:
        msg = f"dense widths {dense_weather.shape[-1]}, {dense_datetime.shape[-1]}"
        raise mine.CheckFailedError(msg)
    holidays = lay.england_bank_holidays(years=range(2019, 2029))
    day_type = torch.from_numpy(
        lay.day_types_for_grid(
            grid_start_us=prep422.GRID_START_US, n_grid=n_grid, holidays=holidays
        )
    ).long()
    power_z = torch.from_numpy(
        ((clean - base.target_mean[:, None]) / base.target_std[:, None]).astype(np.float32)
    )
    origin_idx = ((mr.origin_us - prep422.GRID_START_US) // prep422.STEP_US).astype(np.int64)
    first_day = int((origin_idx.min() + lay.NATIVE_OFFSET_STEPS) // lay.STEPS_PER_DAY)
    last_day = int((origin_idx.max() + lay.NATIVE_OFFSET_STEPS) // lay.STEPS_PER_DAY)
    test = None
    test_origin_idx = None
    test_keys = None
    if pipe.phase == "predict":
        test = e.build_test(month=pipe.month, standardiser=base.standardiser)
        last_day = max(
            last_day, int((test.origin_idx.max() + lay.NATIVE_OFFSET_STEPS) // lay.STEPS_PER_DAY)
        )
        test_origin_idx = np.unique(test.origin_idx)
        test_keys = {"origin_us": np.unique(test.origin)}
    n_days = last_day - first_day + 1
    ens = inp713.ens_table(
        x=mr.x, primary=mr.primary, origin_idx=origin_idx, target_idx=mr.target_idx,
        origin_us=mr.origin_us, first_day=first_day, n_days=n_days,
    )  # fmt: skip
    if test is not None:
        scored = inp713.ens_table(
            x=test.x, primary=test.primary, origin_idx=test.origin_idx, target_idx=test.target_idx,
            origin_us=test.origin, first_day=first_day, n_days=n_days,
        )  # fmt: skip
        ens.weather = torch.where(scored.filled[..., None], scored.weather, ens.weather)
        ens.spread = torch.where(scored.filled[..., None], scored.spread, ens.spread)
        ens.run_us = torch.where(scored.filled.any(dim=-1), scored.run_us, ens.run_us)  # ty: ignore[no-matching-overload]
        ens.filled |= scored.filled
    ens = bt.EnsTensors(
        weather=ens.weather.to(device), spread=ens.spread.to(device),
        filled=ens.filled.to(device), first_day=first_day,
        run_us=None if ens.run_us is None else ens.run_us.to(device),
    )  # fmt: skip
    blocks = ens.filled.view(*ens.filled.shape[:2], lay.N_LEAD_DAYS, lay.STEPS_PER_DAY)
    partly = int((blocks.any(dim=-1) & ~blocks.all(dim=-1)).sum())
    source_class = FreshSource if fresh else bt.Source
    plain = source_class(
        power_z=power_z.to(device), dense_weather=dense_weather.to(device),
        dense_datetime=dense_datetime.to(device), day_type=day_type.to(device), ens=ens,
    )  # fmt: skip
    ens_found = None
    source: bt.Source = plain
    if live_history:
        ens_z, found_t, origin_t, ens_found = ens_history_arrays(
            pipe=pipe, base=base, b1_mean=npz["mean"], b1_std=npz["std"], n_grid=n_grid
        )
        live_class = FreshLiveSource if fresh else b725.LiveSource
        source = live_class(
            base=plain, rule_name="L", phase=pipe.phase, ens_z=ens_z.to(device),
            ens_found=found_t.to(device), ens_origin=origin_t.to(device),
            cams_days=b1_c.to(device), day0=d.DAY0, grid_start_us=int(prep422.GRID_START_US),
        )  # fmt: skip
    stats_hash = hashlib.sha256(stats_path.read_bytes()).hexdigest()
    cams_zero = -npz["mean"][d.N_B1_GRID :] / npz["std"][d.N_B1_GRID :]
    data = FoldData(
        month=pipe.month, source=source, cutoff_idx=cutoff_idx,
        target_mean=base.target_mean, target_std=base.target_std, clean=clean,
        fingerprint=inp713.fingerprint(mr_base=base), train_ens_days=(first_day, last_day),
        test_origin_idx=test_origin_idx, test_keys=test_keys,
        dropped_per_fold={
            **flagged_counts(cutoff_us=int(cut_dt.timestamp() * 1e6), month=pipe.month),
            "target_rows_partly_filled": partly,
            "target_rows_with_any_weather": int(blocks.any(dim=-1).sum()),
        },
        ens_found=ens_found, stats_hash=stats_hash, cams_zero=cams_zero, fresh=fresh,
    )  # fmt: skip
    rule_ens = getattr(source, "rule_ens", None)
    check_weather_finite_where_read(
        raw=raw, test_origin_idx=test_origin_idx, b1_grid=b1_grid, cams=cams, day_code=day_code,
        read_dense=None if rule_ens is None else ~np.asarray(rule_ens.cpu())[..., :N_RAW_WEATHER],
        first_age=mine.FRESH_FIRST_AGE if fresh else mine.DEFAULT_FIRST_AGE,
    )  # fmt: skip
    if (test_origin_idx is not None) and bool((np.asarray(clean[0]) > 0).sum() == 0):
        msg = "series 28 has no positive reading"
        raise mine.CheckFailedError(msg)
    if keep_rows:
        data.rows = (mr, test)
    return data


N_RAW_WEATHER: Final = 7
"""Weather columns of the raw grid: shortwave first, then six ERA5 columns."""


def check_weather_finite_where_read(
    *, raw: np.ndarray, test_origin_idx: np.ndarray | None, b1_grid: np.ndarray, cams: np.ndarray,
    day_code: np.ndarray, read_dense: np.ndarray | None, first_age: int = lay.MIN_AGE,
) -> None:  # fmt: skip
    """Assert the raw weather, B1, and CAMS days are finite in every cell a scored origin reads.

    Experiment 713's check also covers the 14 days after each origin. The ensemble source reads
    the target rows' weather and B1 from the ensemble table, and their CAMS summary from a day
    before the origin, so no grid cell after the origin is read. The history rows (14 rows from
    `first_age`: ages 2 to 15 days, or 1 to 14 for M0f) do read the grid: `raw` in the cells where
    the live rule does not read the ensemble, and B1 and CAMS in every cell. A non-finite cell there
    is read as 0 after standardising, so the check refuses it.

    Args:
        raw: The raw grid, shape (series, grid, 28).
        test_origin_idx: The native-origin index of every scored origin, or None for training.
        b1_grid: The valid-time B1 columns, shape (series, grid).
        cams: The CAMS day columns, shape (series, days, 2).
        day_code: The CAMS day of each grid step.
        read_dense: Shape (14, 48, 7); True where a history token reads `raw`, or None when every
            history cell does. Slot j holds the row of age `first_age + j`.
        first_age: The age in days of the newest history row the arm reads (2, or 1 for M0f).

    Raises:
        AssertionError: If a cell that is read is non-finite, or B1 or CAMS is non-finite in the
            history window.
    """
    if test_origin_idx is None:
        return
    ages = np.arange(first_age, first_age + lay.N_HISTORY_ROWS)
    mask = np.ones((len(ages), lay.STEPS_PER_DAY, N_RAW_WEATHER), dtype=bool)
    if read_dense is not None:
        mask = np.asarray(read_dense, dtype=bool)
    steps = np.arange(lay.STEPS_PER_DAY)
    for o in test_origin_idx:
        c = int(o) + lay.NATIVE_OFFSET_STEPS
        idx = c - lay.STEPS_PER_DAY * ages[:, None] + steps[None, :]
        bad = ~np.isfinite(np.asarray(raw)[:, idx, :N_RAW_WEATHER]) & mask[None]
        assert not bool(bad.any()), (
            f"non-finite raw weather in {int(bad.sum())} history cells that are read, "
            f"around index {c} (origin {_grid_time(c)})"
        )
        lo, hi = c - lay.STEPS_PER_DAY * int(ages[-1]), c
        assert bool(np.isfinite(np.asarray(b1_grid[:, lo:hi])).all()), (
            f"non-finite B1 valid-time column around index {c}"
        )
        assert bool(np.isfinite(np.asarray(cams)[:, day_code[lo:hi]]).all()), (
            f"non-finite CAMS day column around index {c}"
        )


def _grid_time(index: int) -> str:
    """Return the UTC time of a grid index as text, for error messages."""
    stamp_us = lay.GRID_START_US + index * lay.STEP_US
    return datetime.fromtimestamp(stamp_us / 1e6, tz=UTC).isoformat()


def stage_one_source(*, source: bt.Source, fresh: bool = False) -> bt.Source:
    """Return the stage 1 source: the analysis weather in every cell, as experiment 713 trains stage 1."""
    inner = source
    source_class = FreshSource if fresh else bt.Source
    return source_class(
        power_z=inner.power_z, dense_weather=inner.dense_weather,
        dense_datetime=inner.dense_datetime, day_type=inner.day_type, ens=inner.ens,
        power_in=inner.power_in,
    )  # fmt: skip


def counters(*, data: FoldData) -> dict[str, int]:
    """Return the live source's cell counters (ENS cells used, fallback cells, cells wanted)."""
    return dict(getattr(data.source, "counters", {}))


def write_json(*, obj: dict[str, Any], path: Path) -> None:
    """Write a JSON file atomically."""
    mine.write_text_atomic(path=path, text=json.dumps(obj, indent=1, default=str))
