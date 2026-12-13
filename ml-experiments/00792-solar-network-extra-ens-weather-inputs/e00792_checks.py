r"""Controls of experiment 792 that run before any fit.

1. **Look-ahead, per column.** One farm's table is rebuilt from only the runs of a ten-day window,
   with every other run removed. Every one of the 18 base and 14 extra columns of the window's rows
   must equal the full table's (NaN equal to NaN), so no column reads another run. Every row also
   lies 12 to 347.5 hours after a 00 UTC run.
2. **Gaps.** `has_tcc` is 0 for runs before 2025-11-21 and 1 from then on, `has_ptype` is 0 for runs
   before 2024-11-13 and 1 from then on, and the columns of a flagged-off variable are NaN.
3. **Identity with experiment 745.** On the rows the two tables share (runs before 2026-11-01), the
   18 base columns equal experiment 745's arm PM files and `actual` equals experiment 666's stored
   `actual` where both hold it (tolerance 1e-6; half-hours that experiment 666 stored as null
   and the power data now holds are counted, and the reverse raises), and the two tables hold the
   same keys.
4. **Placebo.** Arm C1p's permuted cloud cover columns hold the same values as the originals within
   each (farm, day band, half-hour) group, and differ from the originals in most rows.
5. **Fill.** A NaN in a training column is replaced by the mean of that column over the fit rows
   that hold it, so the standardised column is 0 there.

    PYTHONPATH=<folders of experiments 666, 742, 743, 745, and 792> \
        .venv/bin/python ml-experiments/00792-*/e00792_checks.py
"""

import json
import os
import tempfile
from datetime import UTC, datetime
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00745_common as p745
import e00792_common as paths
import e00792_inputs as inputs
import e00792_solar_fit as fit
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

TOLERANCE: float = 1e-6
WINDOW: tuple[datetime, datetime] = (
    datetime(2026, 3, 1, tzinfo=UTC),
    datetime(2026, 3, 10, tzinfo=UTC),
)
GAP_END_CLOUD: datetime = paths.CLOUD_FIRST_INIT
GAP_END_PTYPE: datetime = datetime(2024, 11, 13, tzinfo=UTC)


def relative_difference(*, a: np.ndarray, b: np.ndarray) -> float:
    """Return the largest difference relative to max(1, |a|), NaN equal to NaN; inf on mismatch."""
    if (np.isnan(a) != np.isnan(b)).any():
        return float("inf")
    both = ~np.isnan(a)
    if not both.any():
        return 0.0
    return float((np.abs(a[both] - b[both]) / np.maximum(1.0, np.abs(a[both]))).max())


def check_lookahead(*, site: str, full: pl.DataFrame) -> dict[str, object]:
    """Rebuild a window from its own runs only and compare every column with the full table."""
    with tempfile.TemporaryDirectory(dir=paths.DATA_DIR.parent) as scratch:
        inputs.build_farm(site=site, init_from=WINDOW[0], init_to=WINDOW[1], out_dir=Path(scratch))
        window = pl.read_parquet(Path(scratch) / f"{site}.parquet")
    expected = full.filter((pl.col("init_time") >= WINDOW[0]) & (pl.col("init_time") <= WINDOW[1]))
    if not window.select("init_time", "time").equals(expected.select("init_time", "time")):
        msg = "the window's keys differ from the full table's"
        raise AssertionError(msg)
    worst = {}
    for name in (*paths.BASE, *paths.EXTRAS):
        diff = relative_difference(
            a=window[name].cast(pl.Float64).to_numpy(),
            b=expected[name].cast(pl.Float64).to_numpy(),
        )
        if diff > TOLERANCE:
            msg = f"column {name} depends on another run: relative difference {diff:.2e}"
            raise AssertionError(msg)
        worst[name] = diff
    lead = (full["time"] - full["init_time"]).dt.total_minutes() / 60.0
    if not ((lead >= 12.0) & (lead <= 347.5)).all() or (full["init_time"].dt.hour() != 0).any():
        msg = "a row lies outside leads 12 to 347.5 hours of a 00 UTC run"
        raise AssertionError(msg)
    return {"columns_checked": len(worst), "worst_relative_difference": max(worst.values())}


def check_gaps(*, full: pl.DataFrame) -> dict[str, float]:
    """Assert the presence flags follow the known gaps; return the share of flagged-on rows."""
    cloud_before = full.filter(pl.col("init_time") < GAP_END_CLOUD)
    cloud_after = full.filter(pl.col("init_time") >= GAP_END_CLOUD)
    type_before = full.filter(pl.col("init_time") < GAP_END_PTYPE)
    type_after = full.filter(pl.col("init_time") >= GAP_END_PTYPE)
    ok = (
        (cloud_before["has_tcc"] == 0.0).all()
        and (cloud_after["has_tcc"] == 1.0).all()
        and (type_before["has_ptype"] == 0.0).all()
        and (type_after["has_ptype"] == 1.0).all()
        and cloud_before["tcc_mean"].is_nan().all()
        and not cloud_after["tcc_mean"].is_nan().any()
        and type_before["share_rain"].is_nan().all()
        and not type_after["share_rain"].is_nan().any()
    )
    if not ok:
        msg = "the presence flags or the NaN pattern do not match the known gaps"
        raise AssertionError(msg)
    return {
        "has_tcc_share": float(full["has_tcc"].to_numpy().mean()),
        "has_ptype_share": float(full["has_ptype"].to_numpy().mean()),
    }


def check_identity(*, site: str, full: pl.DataFrame) -> dict[str, object]:
    """Compare the 18 base columns and `actual` with experiment 745's and 666's stored files."""
    theirs_pm = pl.read_parquet(p745.solar_inputs_dir(inputs="PM") / f"{site}.parquet").filter(
        pl.col("daylight")
    )
    theirs_666 = pl.read_parquet(common.SOLAR_DIR / f"{site}.parquet").select(
        "init_time", "time", "actual"
    )
    ours = full.filter(pl.col("init_time") < common.SOLAR_INIT_END)
    if not ours.select("init_time", "time").equals(theirs_pm.select("init_time", "time")):
        msg = f"{site}: the keys differ from experiment 745's daylight rows"
        raise AssertionError(msg)
    worst = {
        name: relative_difference(
            a=ours[name].cast(pl.Float64).to_numpy(),
            b=theirs_pm[name].cast(pl.Float64).to_numpy(),
        )
        for name in paths.BASE
    }
    joined = ours.select("init_time", "time", "actual").join(
        theirs_666, on=["init_time", "time"], how="inner", suffix="_666"
    )
    mine = joined["actual"].cast(pl.Float64).to_numpy()
    theirs = joined["actual_666"].cast(pl.Float64).to_numpy()
    lost = int((np.isnan(mine) & ~np.isnan(theirs)).sum())
    newly_observed = int((~np.isnan(mine) & np.isnan(theirs)).sum())
    if lost:
        msg = f"{site}: {lost} half-hours observed in experiment 666's table are null here"
        raise AssertionError(msg)
    both = ~np.isnan(mine) & ~np.isnan(theirs)
    worst["actual"] = relative_difference(a=mine[both], b=theirs[both])
    bad = {k: v for k, v in worst.items() if v > TOLERANCE}
    if bad:
        msg = f"{site}: columns differ from experiment 745 or 666: {bad}"
        raise AssertionError(msg)
    return {
        "rows": ours.height,
        "worst_relative_difference": max(worst.values()),
        "observed_since_666": newly_observed,
    }


def check_placebo(*, frame: pl.DataFrame) -> dict[str, float]:
    """Assert the placebo permutes cloud cover within groups and changes most rows."""
    placed = fit.add_placebo(frame=frame)
    present = placed.filter(pl.col("has_tcc") == 1.0).with_columns(
        slot=pl.col("time").dt.hour() * 2 + pl.col("time").dt.minute() // 30
    )
    grouped = present.group_by("series", "day", "slot").agg(
        original=pl.col("tcc_mean").sort(), permuted=pl.col("placebo_tcc_mean").sort()
    )
    same = all(
        np.allclose(o, p)
        for o, p in zip(grouped["original"].to_list(), grouped["permuted"].to_list(), strict=True)
    )
    if not same:
        msg = "the permuted cloud cover is not a permutation within its groups"
        raise AssertionError(msg)
    changed = float((present["tcc_mean"] != present["placebo_tcc_mean"]).to_numpy().mean())
    if changed < 0.5:
        msg = f"the placebo changes only {changed:.0%} of the rows"
        raise AssertionError(msg)
    if not placed.filter(pl.col("has_tcc") == 0.0)["placebo_tcc_mean"].is_nan().all():
        msg = "the placebo filled rows that lack cloud cover"
        raise AssertionError(msg)
    return {"share_changed": changed}


def check_fill(*, frame: pl.DataFrame) -> dict[str, float]:
    """Assert a NaN is filled with the fit rows' mean, so the standardised column is 0 there."""
    is_fit = np.ones(frame.height, dtype=bool)
    x, _, fill = fit.design(frame=frame, arm="C1", fill=None, is_fit=is_fit)
    column = fit.columns_of(arm="C1").index("tcc_mean")
    raw = frame["tcc_mean"].to_numpy()
    nan_rows = np.isnan(raw)
    if not nan_rows.any() or not np.allclose(x[nan_rows, column], fill[column]):
        msg = "a NaN cloud cover is not filled with the training mean"
        raise AssertionError(msg)
    if not np.isclose(fill[column], np.nanmean(raw)):
        msg = "the fill is not the mean of the rows that hold cloud cover"
        raise AssertionError(msg)
    if not np.isfinite(x).all():
        msg = "a filled matrix still holds a non-finite value"
        raise AssertionError(msg)
    early = (frame["init_time"] < datetime(2025, 11, 30, tzinfo=UTC)).to_numpy()
    try:
        fit.design(frame=frame, arm="C1", fill=None, is_fit=early)
    except ValueError:
        pass
    else:
        msg = "a fit with almost no cloud cover rows did not raise"
        raise AssertionError(msg)
    return {"fill_tcc_mean": float(fill[column])}


def main() -> None:
    """Run every check and write `checks.json`."""
    sites = pv_sites()["site"].to_list()
    results: dict[str, object] = {}
    for position, site in enumerate(sites):
        full = pl.read_parquet(paths.input_path(site=site))
        results[f"identity_{position}"] = check_identity(site=site, full=full)
        results[f"gaps_{position}"] = check_gaps(full=full)
        if position == 0:
            results["lookahead"] = check_lookahead(site=site, full=full)
    frame = fit.load_rows(sites=sites[:2])
    results["placebo"] = check_placebo(frame=frame)
    results["fill"] = check_fill(frame=frame)
    paths.DATA_DIR.mkdir(parents=True, exist_ok=True)
    tmp = paths.DATA_DIR / "checks.json.tmp"
    tmp.write_text(json.dumps(results, indent=2))
    tmp.rename(paths.DATA_DIR / "checks.json")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
