"""Experiment 755: monthly as-of capacity paths, the recovery gate, and `paths_frozen.ok`.

A **path** gives a capacity at every monthly knot. The value at knot `m` uses only data at or before
`m - 7 days` (the surrogate probe and the convex fit) or `m - 48 hours` (PV_Live), so it is known at
the origin of any row in month `m`. Each knot row stores `window_end` and `source_max_time`, the
latest reading, irradiance, or temperature stamp the value read, and `validate_paths` asserts
`source_max_time <= window_end <= knot - lag` for every row.

Four paths are built:

- `probe`: the surrogate probe's median-seed capacity, divided by the recovery divisor;
- `convex`: the convex fit's capacity, divided by the recovery divisor;
- `pvlive`: PV_Live's `capacity_mwp` at the latest half-hour at or before `knot - 48 hours`;
- `pvlive_stale`: PV_Live's path moved 12 months later, so that the step arrives a year late. It
  is real, origin-legal information and the control of the S-cap test.

A knot from `FLAT_AFTER_KNOT` on has no ERA5 data for its window, so the probe and convex values
hold flat and the rows say so (`held_flat`). With the quarterly cadence of the probe, the months
between two knots hold the earlier knot's value (`held_flat` too).

**The gate.** A path enters S-cap if, at series 28, its farm spread (largest over smallest per-farm
median recovery) is under 2.0 and its placebo 95th percentile is under 0.40. A constant divisor
cancels in the ratio `r = C(origin) / C(refit)`, so the median recovery does not gate entry; it
decides only the `in_band` flag of the agreement table. PV_Live is not calibrated and always
enters. The stale path is outside the count of contrasts. `paths_frozen.ok` holds the entering paths
and the Bonferroni z of their number.

Usage: `python e00755_paths.py smoke-flat` writes a flat smoke table for the GPU smoke (no
marker, no estimates). `python e00755_paths.py build [--smoke]`. `--smoke` writes to
`.claude/scratch/e755_smoke/inputs/` and writes no marker.
"""

import hashlib
import json
import sys
from collections.abc import Mapping
from datetime import datetime, timedelta
from pathlib import Path
from typing import Final

import e00755_common as common
import e00755_inputs as inputs
import numpy as np
import polars as pl

PATH_NAMES: Final[tuple[str, ...]] = ("probe", "convex", "pvlive", "pvlive_stale")
CALIBRATED: Final[tuple[str, ...]] = ("probe", "convex")
GATE_SERIES: Final[int] = 28
STALE_SHIFT_MONTHS: Final[int] = 12
STALE_MIN_AGE_DAYS: Final[int] = 360
"""A stale-path row reads a PV_Live knot at least this many days older than its own knot."""
SMOKE_DIR: Final[Path] = common.CODE_DIR.parents[1] / ".claude" / "scratch" / "e755_smoke"
"""The smoke root; the fits of the smoke run read `SMOKE_DIR / "inputs" / "paths.parquet"`."""


def pvlive_rows(*, site: inputs.SiteData, knots: list[datetime]) -> pl.DataFrame:
    """Return PV_Live's path: `capacity_mwp` at the latest half-hour at or before `knot - 48 h`.

    Args:
        site: The series' arrays.
        knots: The monthly knots.

    Returns:
        One row per knot with `value_mw`, `window_end` (the knot minus 48 hours), and
        `source_max_time` (the stamp of the half-hour read).
    """
    rows = []
    for knot in knots:
        end = knot - common.PVLIVE_LAG
        cut = common.np_us(moment=end)
        known = np.flatnonzero((site.time <= cut) & np.isfinite(site.pv_capacity))
        last = int(known[-1])
        rows.append(
            {
                "knot": knot,
                "value_mw": float(site.pv_capacity[last]),
                "window_start": end - timedelta(days=1),
                "window_end": end,
                "source_max_time": common.from_np_us(value=site.time[last]),
                "held_flat": False,
            }
        )
    return pl.DataFrame(rows)


def stale_rows(*, pv: pl.DataFrame, knots: list[datetime]) -> pl.DataFrame:
    """Return the stale path: at knot `m`, PV_Live's value at knot `m - 12 months`.

    The value is PV_Live's own knot value 12 months earlier, which is at least 12 months old at the
    origin, so the path is origin-legal. The row keeps that earlier knot's `window_end`.
    """
    by_knot = {r["knot"]: r for r in pv.iter_rows(named=True)}
    rows = []
    for knot in knots:
        earlier = common.add_months(moment=knot, months=-STALE_SHIFT_MONTHS)
        if earlier not in by_knot:
            continue
        rows.append({**by_knot[earlier], "knot": knot})
    return pl.DataFrame(rows, schema=pv.schema)


def expand_to_monthly(*, rows: pl.DataFrame, knots: list[datetime]) -> pl.DataFrame:
    """Return `rows` on every monthly knot, holding each value flat until the next fitted knot.

    A knot with no fitted row of its own takes the latest earlier fitted row (its `window_end` and
    `source_max_time` stay those of that earlier row) and is labelled `held_flat`. This covers a
    quarterly cadence and the knots after `FLAT_AFTER_KNOT`.
    """
    fitted = {r["knot"]: r for r in rows.sort("knot").iter_rows(named=True)}
    ordered = sorted(fitted)
    out = []
    for knot in knots:
        if knot in fitted:
            out.append({**fitted[knot], "held_flat": False})
            continue
        earlier = [k for k in ordered if k < knot]
        if not earlier:
            msg = f"no fitted knot at or before {knot}"
            raise ValueError(msg)
        out.append({**fitted[earlier[-1]], "knot": knot, "held_flat": True})
    return pl.DataFrame(out)


def load_method_rows(*, method: str, series: int, base: Path) -> pl.DataFrame:
    """Read a method's as-of table for one series into the common path columns."""
    if method == "convex":
        raw = pl.read_parquet(base / "convex_asof.parquet").filter(pl.col("series") == series)
        return raw.select("knot", "value_mw", "window_start", "window_end", "source_max_time")
    raw = pl.read_parquet(base / "probe_asof.parquet").filter(pl.col("series") == series)
    return raw.select(
        knot=pl.col("key").str.to_datetime(time_zone="UTC", time_unit="us"),
        value_mw=pl.col("c_median_mw"),
        window_start=pl.col("window_start"),
        window_end=pl.col("window_end"),
        source_max_time=pl.col("source_max_time"),
    )


def gate(*, pooled: dict[str, dict[str, dict[str, float]]]) -> dict[str, dict[str, object]]:
    """Return each calibrated method's gate result at series 28, with series 27 for information.

    A method passes if its farm spread is under `GATE_FARM_SPREAD_MAX` and its placebo 95th
    percentile is under `GATE_PLACEBO_P95_MAX`. The result also records whether it would have
    passed at Primaries' limit of `GATE_PLACEBO_P95_PRIMARY`, and whether the median recovery lies
    in `RECOVERY_BAND` (the agreement table's flag, not a gate).
    """
    out: dict[str, dict[str, object]] = {}
    for method in CALIBRATED:
        entry: dict[str, object] = {}
        for series in common.SERIES:
            stats = pooled.get(method, {}).get(str(series))
            if stats is None:
                entry[str(series)] = {"available": False}
                continue
            lo, hi = common.RECOVERY_BAND
            entry[str(series)] = {
                "available": True,
                "farm_spread": stats["farm_spread"],
                "placebo_p95": stats["placebo_p95"],
                "median_recovery": stats["median_recovery"],
                "spread_ok": stats["farm_spread"] < common.GATE_FARM_SPREAD_MAX,
                "placebo_ok": stats["placebo_p95"] < common.GATE_PLACEBO_P95_MAX,
                "placebo_ok_at_primary_limit": stats["placebo_p95"]
                < common.GATE_PLACEBO_P95_PRIMARY,
                "in_band": lo <= stats["median_recovery"] <= hi,
            }
        gate_entry = entry[str(GATE_SERIES)]
        entry["passes"] = bool(
            isinstance(gate_entry, dict)
            and gate_entry.get("spread_ok")
            and gate_entry.get("placebo_ok")
        )
        out[method] = entry
    return out


def entering_paths(*, gate_result: dict[str, dict[str, object]]) -> tuple[list[str], float, bool]:
    """Return the paths that enter S-cap, the Bonferroni z, and whether the verdict is capped.

    PV_Live always enters. If no calibrated path passes, PV_Live enters alone, z is that of one
    contrast, and the verdict is capped at partly supported (stop rule 6).
    """
    entering = [m for m in CALIBRATED if gate_result[m]["passes"]]
    capped = not entering
    names = [*entering, "pvlive"]
    return names, common.z_for(n_contrasts=len(names)), capped


def divisors(*, pooled: dict[str, dict[str, dict[str, float]]]) -> dict[str, dict[int, float]]:
    """Return the median recovery of each method and series, the divisor of the raw capacity."""
    return {
        method: {
            series: float(pooled[method][str(series)]["median_recovery"])
            for series in common.SERIES
            if str(series) in pooled.get(method, {})
        }
        for method in CALIBRATED
        if method in pooled
    }


def positivity_failures(*, paths: pl.DataFrame) -> dict[str, str]:
    """Return, per path name, why the path cannot enter S-cap: a knot with no positive capacity.

    The ratio `r` divides by a capacity, and `load_path` refuses a non-positive one, so a path
    with a value of zero or below (or a non-finite value) at any knot must not reach a fit.
    """
    bad = paths.filter(~(pl.col("value_mw") > 0) | ~pl.col("value_mw").is_finite())
    return {
        str(name): f"{n} knot rows have a non-positive or non-finite capacity"
        for name, n in bad.group_by("path").len().iter_rows()
    }


def validate_paths(*, paths: pl.DataFrame) -> None:
    """Assert the origin-time rules of every knot row.

    The rules are `source_max_time <= window_end <= knot - lag`, with a lag of 7 days for the probe
    and the convex fit and 48 hours for PV_Live (the stale path's rows are PV_Live's, 12 months
    earlier, so they obey the 48-hour rule a fortiori).

    Args:
        paths: The path table, one row per path, series, and knot.

    Raises:
        AssertionError: If any row breaks a rule.
    """
    lag = (
        pl.when(pl.col("path").is_in(["pvlive", "pvlive_stale"]))
        .then(pl.lit(common.PVLIVE_LAG))
        .otherwise(pl.lit(timedelta(days=common.KNOT_LAG_DAYS)))
    )
    bad = paths.filter(
        (pl.col("window_end") > pl.col("knot") - lag)
        | (pl.col("source_max_time") > pl.col("window_end"))
    )
    assert bad.is_empty(), f"{bad.height} knot rows read data newer than their lag allows"
    stale = paths.filter(pl.col("path") == "pvlive_stale")
    too_new = stale.filter(
        pl.col("window_end") > pl.col("knot") - timedelta(days=STALE_MIN_AGE_DAYS)
    )
    assert too_new.is_empty(), "a stale-path row is younger than 12 months"


def value_at(*, rows: pl.DataFrame, moment: datetime) -> float:
    """Return a path's value at the knot that starts `moment`'s month.

    A moment before the first knot takes the first knot's value, and one after the last knot takes
    the last knot's value.
    """
    knot = common.month_start(moment=moment)
    ordered = rows.sort("knot")
    first, last = common.earliest(series=ordered["knot"]), common.latest(series=ordered["knot"])
    knot = min(max(knot, first), last)
    return float(ordered.filter(pl.col("knot") == knot)["value_mw"][0])


def ratio_at(*, rows: pl.DataFrame, origin: datetime, refit: datetime) -> float:
    """Return `r(origin) = C(month_start(origin)) / C(refit)`, so `r = 1` on every test row."""
    return value_at(rows=rows, moment=origin) / value_at(rows=rows, moment=refit)


def file_hash(*, path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def assemble_paths(*, per_path_by_series: Mapping[int, Mapping[str, pl.DataFrame]]) -> pl.DataFrame:
    """Return the path table: one row per path, series, and knot, with the table's column order.

    Args:
        per_path_by_series: For each series, each path's knot rows (`value_mw`, `window_start`,
            `window_end`, `source_max_time`, `held_flat`, and optionally `raw_mw`).

    Returns:
        The path table, with one row per path, series, and knot.
    """
    parts = []
    for series, per_path in per_path_by_series.items():
        for name, path_rows in per_path.items():
            with_raw = (
                path_rows
                if "raw_mw" in path_rows.columns
                else path_rows.with_columns(raw_mw=pl.col("value_mw"))
            )
            parts.append(
                with_raw.with_columns(path=pl.lit(name), series=pl.lit(series, dtype=pl.Int32))
            )
    return pl.concat(parts, how="vertical_relaxed").select(
        "path",
        "series",
        "knot",
        "value_mw",
        "raw_mw",
        "window_start",
        "window_end",
        "source_max_time",
        "held_flat",
    )


def write_outputs(
    *,
    paths: pl.DataFrame,
    gate_result: dict[str, dict[str, object]],
    div: dict[str, dict[int, float]],
    quarterly: bool,
    out_dir: Path,
    smoke: bool,
) -> None:
    """Validate the paths, settle which enter S-cap, and write the outputs.

    A calibrated path with a non-positive capacity at any knot leaves `entering`, with the reason
    in `gate.json`. Every file is written to a temporary file and then replaced.

    Args:
        paths: The output of `assemble_paths`.
        gate_result: The output of `gate`.
        div: The recovery divisors of each method and series.
        quarterly: Whether the probe ran at the quarterly cadence.
        out_dir: The folder that holds `paths.parquet` and `gate.json`.
        smoke: If true, write no marker.
    """
    validate_paths(paths=paths)
    failures = positivity_failures(paths=paths)
    assert "pvlive" not in failures, f"PV_Live's path is not positive: {failures['pvlive']}"
    for method in CALIBRATED:
        if method in failures:
            gate_result[method]["passes"] = False
            gate_result[method]["positivity_failure"] = failures[method]
    entering, z, capped = entering_paths(gate_result=gate_result)
    target = out_dir / "paths.parquet"
    common.write_parquet_atomic(frame=paths.sort("path", "series", "knot"), target=target)
    common.write_text_atomic(
        target=out_dir / "gate.json",
        text=json.dumps(
            {
                "gate": gate_result,
                "entering": entering,
                "z": z,
                "capped": capped,
                "quarterly_probe": quarterly,
                "divisors": {m: {str(s): v for s, v in d.items()} for m, d in div.items()},
            },
            indent=1,
        ),
    )
    print(json.dumps({"entering": entering, "z": z, "capped": capped}, indent=1))
    if not smoke:
        common.write_paths_frozen(entering=entering, z=z, paths_hash=file_hash(path=target))


def build(*, out_dir: Path, smoke: bool) -> None:
    """Build the four paths and the gate, and write `paths.parquet` (and the marker unless smoke).

    Args:
        out_dir: The folder that holds `paths.parquet` and `gate.json`.
        smoke: If true, write to `out_dir` only and write no marker.
    """
    base = common.CAPACITY_DIR
    pooled = json.loads((base / "recovery_pooled.json").read_text())
    gate_result = gate(pooled=pooled)
    div = divisors(pooled=pooled)
    frame = pl.read_parquet(common.FRAME_PATH)
    quarterly_file = base / "probe_cadence.json"
    assert quarterly_file.exists(), (
        f"{quarterly_file} is missing; run `e00755_probe.py smoke` first"
    )
    quarterly = bool(json.loads(quarterly_file.read_text())["quarterly"])
    knots = common.knot_times()
    per_path_by_series: dict[int, dict[str, pl.DataFrame]] = {}
    for series in common.SERIES:
        site = inputs.site_data(frame=frame, series=series)
        pv = pvlive_rows(site=site, knots=knots)
        per_path = {"pvlive": pv, "pvlive_stale": stale_rows(pv=pv, knots=knots)}
        for method in CALIBRATED:
            fitted = load_method_rows(method=method, series=series, base=base)
            monthly = expand_to_monthly(rows=fitted, knots=knots)
            divisor = div.get(method, {}).get(series, 1.0)
            per_path[method] = monthly.with_columns(
                raw_mw=pl.col("value_mw"), value_mw=pl.col("value_mw") / divisor
            )
        per_path_by_series[series] = per_path
    write_outputs(
        paths=assemble_paths(per_path_by_series=per_path_by_series),
        gate_result=gate_result,
        div=div,
        quarterly=quarterly,
        out_dir=out_dir,
        smoke=smoke,
    )


def build_smoke_flat(*, out_dir: Path) -> None:
    """Write a flat smoke path table: PV_Live rows, stale rows, and probe and convex copies.

    The probe and convex copies are PV_Live's values with `window_end` at the knot minus 7 days, so
    the table passes `validate_paths` without any capacity estimate. It needs only the frame.

    Args:
        out_dir: The folder that receives `paths.parquet`.
    """
    frame = pl.read_parquet(common.FRAME_PATH)
    knots = common.knot_times()
    per_path_by_series: dict[int, dict[str, pl.DataFrame]] = {}
    for series in common.SERIES:
        pv = pvlive_rows(site=inputs.site_data(frame=frame, series=series), knots=knots)
        calibrated = pv.with_columns(
            window_end=pl.col("knot") - timedelta(days=7),
            source_max_time=pl.min_horizontal(
                "source_max_time", pl.col("knot") - timedelta(days=7)
            ),
        )
        per_path_by_series[series] = {
            "pvlive": pv,
            "pvlive_stale": stale_rows(pv=pv, knots=knots),
            "probe": calibrated,
            "convex": calibrated,
        }
    paths = assemble_paths(per_path_by_series=per_path_by_series)
    validate_paths(paths=paths)
    common.write_parquet_atomic(frame=paths, target=out_dir / "paths.parquet")


def main() -> None:
    """Dispatch `build` or `smoke-flat`; `build` needs `smoke_review` unless `--smoke` is given."""
    if len(sys.argv) == 2 and sys.argv[1] == "smoke-flat":
        build_smoke_flat(out_dir=SMOKE_DIR / "inputs")
        return
    if len(sys.argv) < 2 or sys.argv[1] != "build":
        print("usage: e00755_paths.py build [--smoke] | smoke-flat", file=sys.stderr)
        sys.exit(2)
    smoke = "--smoke" in sys.argv
    if not smoke:
        common.require_marker(marker="smoke_review")
    build(out_dir=SMOKE_DIR / "inputs" if smoke else common.INPUTS_DIR, smoke=smoke)


if __name__ == "__main__":
    main()
