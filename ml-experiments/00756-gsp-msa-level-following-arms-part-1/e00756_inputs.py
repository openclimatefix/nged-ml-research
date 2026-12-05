# ruff: noqa: E501, PLR0915
"""Experiment 756: the adapter from experiment 669's GSP input closure to the axial-attention network.

Experiment 713's adapter reads experiment 667's Primary pipeline. This module points the same
construction at the closure that experiment 740 installs for the two grid supply points (experiment
669, and under it experiments 633, 564, 607, and 398). Nothing is written into an earlier
experiment's folder: experiment 632's dense-array cache is redirected to `<data root>/cache`, and
the power file is arm R's, built by experiment 740's `e00740_inputs.py build` under
`<data root>/chain`.

- `load_closure` installs arm R under `<data root>/chain` and imports experiment 669's fit module.
- `build_fold_data` builds the fold's dense arrays on the device, the ensemble target-row table, the
  live history-weather source of experiment 725 (stage 1 reads the analysis weather everywhere), and
  M3's PV_Live grid.
- `GspSource` wraps that source and adds M2's `[Δ, flag]` and M3's PV tensors to every batch.
- `pvlive_grid` and `pv_visible` implement the PV_Live rules of the plan.
"""

import hashlib
import json
import os
import sys
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import e00713_batch as bt  # ty: ignore[unresolved-import]
import e00713_inputs as inp713  # ty: ignore[unresolved-import]
import e00713_layout as lay  # ty: ignore[unresolved-import]
import e00716_model as m716  # ty: ignore[unresolved-import]
import e00725_batch as b725  # ty: ignore[unresolved-import]
import e00725_rule as rule  # ty: ignore[unresolved-import]
import e00740_common as k740  # ty: ignore[unresolved-import]
import e00756_common as mine
import e00756_level as level
import e00756_patch  # noqa: F401  (sets N_PRIMARIES to 2 before the batch module is used)
import numpy as np
import polars as pl
import torch  # ty: ignore[unresolved-import]
from e00756_model import GspInputs, zero_pv_fields

CHAIN_DIR_NAME: Final[str] = "chain"
PV_HOURS_STEPS: Final[int] = mine.PV_MIN_AGE_HOURS * 2
"""48 hours in half-hours: a token sees PV_Live only this long or longer before the native origin."""
N_ENS_COLUMNS: Final[int] = rule.N_ENS_COLUMNS


def chain_root(*, hidden: bool = False) -> Path:
    """Return the root of experiment 740's chain under this experiment (`E00740_ROOT`).

    The hidden-power gate has a chain root of its own, whose power file holds no reading from the
    cutoff on.
    """
    return (mine.DATA_DIR / "hidden" if hidden else mine.DATA_DIR) / CHAIN_DIR_NAME


@dataclass
class Pipeline:
    """The imported modules of the GSP pipeline, after the fold patch."""

    e: ModuleType  # experiment 574's `e00574_fit`
    fold: ModuleType  # experiment 669's `e00669_fold`
    d632: ModuleType  # experiment 632's `e00632_data`
    f669: ModuleType  # experiment 669's `e00669_fit`
    month: str
    phase: str


def load_closure(*, month: str, phase: str, hidden: bool = False) -> Pipeline:
    """Install arm R under the chain root and import experiment 669's fit module for one fold.

    Args:
        month: The fold, such as `2026-03`.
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
    mine.link_chain(root=chain_root(hidden=hidden))
    os.environ["E00740_ROOT"] = str(chain_root(hidden=hidden))
    os.environ["E00669_HIDE"] = "1" if phase == "train" and not hidden else "0"
    k740.install_arm(arm="R")  # experiment 669's root is the chain's `arm_R` folder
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
    e.W560 = k740.arm_root(arm="R") / "inputs" / "w560"
    for name in ("expected_ft_cols.npy", "expected_ft_origin.npy"):
        if not (Path(e.W560) / "expected" / name).exists():
            msg = f"{Path(e.W560) / 'expected' / name} is missing"
            raise mine.CheckFailedError(msg)
    e.stats_file = lambda *, month: mine.E750_STATS / f"{month}.npz"  # arm R's own B1 statistics
    k740.assert_installed(arm="R")
    if (phase == "train" and not hidden) != bool(fold.HIDE):
        msg = f"phase {phase} but e00669_fold.HIDE is {fold.HIDE}"
        raise mine.CheckFailedError(msg)
    return Pipeline(e=e, fold=fold, d632=d632, f669=f669, month=month, phase=phase)


# --- PV_Live ------------------------------------------------------------------------------------


def pvlive_frame() -> pl.DataFrame:
    """Return PV_Live's generation per series and valid time (the start stamp plus 30 minutes).

    Returns:
        Columns `time_series_id`, `valid_time` (period end, UTC), and `generation_mw`.

    Raises:
        ValueError: If a grid supply point's name differs from `PVLIVE_GSP_NAMES`.
    """
    frame = pl.read_parquet(
        mine.PVLIVE_MARKET, columns=["time", "gsp_id", "gsp_name", "generation_mw"]
    ).filter(pl.col("gsp_id").is_in(list(mine.PVLIVE_GSP_OF_SERIES.values())))
    for gsp, name in mine.PVLIVE_GSP_NAMES.items():
        found = frame.filter(pl.col("gsp_id") == gsp)["gsp_name"].unique().to_list()
        if found != [name]:
            msg = f"PV_Live grid supply point {gsp} is named {found}, expected {name}"
            raise ValueError(msg)
    series_of = {gsp: series for series, gsp in mine.PVLIVE_GSP_OF_SERIES.items()}
    return frame.select(
        time_series_id=pl.col("gsp_id").replace_strict(series_of, return_dtype=pl.Int32),
        valid_time=pl.col("time") + pl.duration(minutes=mine.PVLIVE_SHIFT_MINUTES),
        generation_mw=pl.col("generation_mw"),
    )


def pvlive_grid(*, n_grid: int) -> np.ndarray:
    """Return PV_Live over capacity on the power grid, shape (2, n_grid), NaN where absent.

    Row 0 is series 28 and row 1 is series 27. Each value is the generation in MW divided by the
    series' effective capacity and clipped to `PV_CLIP`.

    Args:
        n_grid: The grid length.

    Returns:
        The float32 array.
    """
    import e00422_prep as prep422  # ty: ignore[unresolved-import]

    frame = pvlive_frame()
    out = np.full((len(mine.SERIES), n_grid), np.nan, dtype=np.float32)
    lo, hi = mine.PV_CLIP
    for row, series in enumerate(mine.SERIES):
        own = frame.filter(pl.col("time_series_id") == series).drop_nulls("generation_mw")
        stamp_us = own["valid_time"].dt.epoch("us").to_numpy()
        index = (stamp_us - prep422.GRID_START_US) // prep422.STEP_US
        keep = (index >= 0) & (index < n_grid)
        out[row, index[keep]] = np.clip(
            own["generation_mw"].to_numpy()[keep] / mine.CAPACITY_MW[series], lo, hi
        )
    return out


def pv_visible(*, origin_native_us: int, token_end_us: Any) -> Any:
    """Return whether a token's PV_Live value is visible: its end stamp is 48 hours or more old."""
    return token_end_us <= origin_native_us - mine.PV_MIN_AGE_HOURS * 3_600_000_000


# --- the batch wrapper ------------------------------------------------------------------------


class GspSource:
    """A source whose batches carry M2's `[Δ, flag]` and M3's PV tensors.

    The wrapper delegates every attribute to the inner source (experiment 725's `LiveSource`, or
    experiment 713's `Source` in stage 1), so experiment 713's training functions use it as they
    use a `Source`.
    """

    def __init__(self, *, inner: bt.Source, pv: torch.Tensor | None) -> None:
        """Wrap `inner`; `pv` is (2, G) PV_Live over capacity with NaN where absent, or None."""
        self.inner = inner
        self.pv = pv

    def __getattr__(self, name: str) -> Any:
        """Delegate every other attribute to the inner source."""
        return getattr(self.inner, name)

    def with_power_in(self, *, power_in: torch.Tensor) -> GspSource:
        """Return a wrapper around the inner source that reads `power_in` as history."""
        return GspSource(inner=self.inner.with_power_in(power_in=power_in), pv=self.pv)

    def with_inner(self, *, inner: bt.Source) -> GspSource:
        """Return a wrapper of the same PV grid around another inner source."""
        return GspSource(inner=inner, pv=self.pv)

    def assemble(self, **kwargs: Any) -> bt.Assembled:
        """Assemble with the inner source, then add `[Δ, flag]` and the PV tensors."""
        out = self.inner.assemble(**kwargs)
        inputs = out.inputs
        b = len(inputs.primary)
        device = inputs.hist_power.device
        stamp = lay.GRID_START_US + out.hist_idx.to(torch.int64) * lay.STEP_US
        night = level.night_mask(token_end_us=stamp)
        delta, flag = level.delta_input(
            hist_power=inputs.hist_power, hist_visible=inputs.hist_visible, night=night
        )
        fields = zero_pv_fields(like=inputs)
        if self.pv is not None:
            native = out.c_idx - lay.NATIVE_OFFSET_STEPS
            ok_time = out.hist_idx <= (native - PV_HOURS_STEPS)[:, None, None]
            value = self.pv[inputs.primary[:, None, None], out.hist_idx]
            ok = ok_time & torch.isfinite(value)
            fields["hist_pv"] = torch.where(ok, value, torch.zeros_like(value))
            fields["hist_pv_ok"] = ok
        wrapped = GspInputs(**inputs.__dict__, **fields, delta=torch.stack([delta, flag], dim=1))
        assert wrapped.delta.shape == (b, 2)
        assert wrapped.hist_pv.device == device
        return bt.Assembled(
            inputs=wrapped,  # ty: ignore[invalid-argument-type]
            target=out.target,
            target_idx=out.target_idx,
            hist_idx=out.hist_idx,
            c_idx=out.c_idx,
        )


# --- the fold ---------------------------------------------------------------------------------


@dataclass
class FoldData:
    """Everything one fold's training or prediction job reads."""

    month: str
    source: GspSource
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
    counters: dict[str, int] | None = None
    stats_hash: str = ""
    cams_zero: np.ndarray | None = None
    rows: tuple[Any, Any] | None = None


def flagged_counts(*, cutoff_us: int, month: str) -> dict[str, int]:
    """Return experiment 398's `substation_zero` flags of the two series, before and after the cutoff."""
    flags = pl.read_parquet(k740.E398_FLAGS).filter(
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

    The cache is built in memory (experiment 725 saved it to disk for the Primaries) from the stored
    `ft` table of experiment 560 and experiment 562's B1 lookup, whose paths the GSP closure has
    redirected to the nodes' tables. A cell is `found` where both rows exist.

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
    with_pv: bool,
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
        with_pv: Whether to build PV_Live's grid (M3).
        live_history: Whether stages 2 and 3 and prediction read experiment 725's live history
            weather (every arm does; stage 1 reads the analysis weather and so builds its own source
            from `FoldData.source.inner` with `stage_one_source`).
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
        msg = "clean_stack() differs from experiment 740's cleaned_truth()"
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
    plain = bt.Source(
        power_z=power_z.to(device), dense_weather=dense_weather.to(device),
        dense_datetime=dense_datetime.to(device), day_type=day_type.to(device), ens=ens,
    )  # fmt: skip
    ens_found = None
    inner: bt.Source = plain
    if live_history:
        ens_z, found_t, origin_t, ens_found = ens_history_arrays(
            pipe=pipe, base=base, b1_mean=npz["mean"], b1_std=npz["std"], n_grid=n_grid
        )
        inner = b725.LiveSource(
            base=plain, rule_name="L", phase=pipe.phase, ens_z=ens_z.to(device),
            ens_found=found_t.to(device), ens_origin=origin_t.to(device),
            cams_days=b1_c.to(device), day0=d.DAY0, grid_start_us=int(prep422.GRID_START_US),
        )  # fmt: skip
    pv = None
    if with_pv:
        pv = torch.from_numpy(pvlive_grid(n_grid=n_grid)).to(device)
    stats_hash = hashlib.sha256(stats_path.read_bytes()).hexdigest()
    cams_zero = -npz["mean"][d.N_B1_GRID :] / npz["std"][d.N_B1_GRID :]
    data = FoldData(
        month=pipe.month, source=GspSource(inner=inner, pv=pv), cutoff_idx=cutoff_idx,
        target_mean=base.target_mean, target_std=base.target_std, clean=clean,
        fingerprint=inp713.fingerprint(mr_base=base), train_ens_days=(first_day, last_day),
        test_origin_idx=test_origin_idx, test_keys=test_keys,
        dropped_per_fold={
            **flagged_counts(cutoff_us=int(cut_dt.timestamp() * 1e6), month=pipe.month),
            "target_rows_partly_filled": partly,
            "target_rows_with_any_weather": int(blocks.any(dim=-1).sum()),
        },
        ens_found=ens_found, stats_hash=stats_hash, cams_zero=cams_zero,
    )  # fmt: skip
    inp713.check_weather_finite(
        raw=raw, test_origin_idx=test_origin_idx, b1_grid=b1_grid, cams=cams, day_code=day_code
    )
    if (test_origin_idx is not None) and bool((np.asarray(clean[0]) > 0).sum() == 0):
        msg = "series 28 has no positive reading"
        raise mine.CheckFailedError(msg)
    if keep_rows:
        data.rows = (mr, test)
    return data


def stage_one_source(*, source: GspSource) -> GspSource:
    """Return the stage 1 source: the analysis weather in every cell, as experiment 713 trains stage 1."""
    inner = source.inner
    plain = bt.Source(
        power_z=inner.power_z, dense_weather=inner.dense_weather,
        dense_datetime=inner.dense_datetime, day_type=inner.day_type, ens=inner.ens,
        power_in=inner.power_in,
    )  # fmt: skip
    return source.with_inner(inner=plain)


def counters(*, data: FoldData) -> dict[str, int]:
    """Return the live source's cell counters (ENS cells used, fallback cells, cells wanted)."""
    inner = data.source.inner
    return dict(getattr(inner, "counters", {}))


def write_json(*, obj: dict[str, Any], path: Path) -> None:
    """Write a JSON file atomically."""
    mine.write_text_atomic(path=path, text=json.dumps(obj, indent=1, default=str))


_ = m716
