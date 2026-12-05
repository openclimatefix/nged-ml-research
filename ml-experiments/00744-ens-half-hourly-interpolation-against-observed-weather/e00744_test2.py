# ruff: noqa: PLR0912, PLR0915
"""Test 2 of experiment 744: interpolate real ENS runs and check them for steps and corners.

Each ENS 00Z run is read at the H3 cells holding the 6 solar farms, the 3 wind farms, and the 22
demand points. Every method interpolates every member of the run separately, from that run's own
85 stamps only; wind speed and the dew point are derived per member. The ensemble mean, the
ensemble standard deviation (population), and member 0 are then checked for steps and corners at
the knots (gate G1), and the ensemble mean is scored against ERA5 (every group but shortwave) and
CAMS and SARAH-3 (shortwave) by lead band.

Writes, per run, Parquet tables of sums under `<out>/test2/run=<date>/`, each with a
`code_stamp` column and `errors` written last; a run is skipped only when its `errors` table carries
the current stamp. A failed run writes a failure record under `failures/` and the script exits
with `FAILED_EXIT`. Every row counts only where every method (and, for `errors`, the truth) is
finite.

- `knots`: per point, group, method, series (`mean`, `sd`, `member0`), `space`, knot kind, knot
  clock time, lead band, regime, and `switch_lead` (the exact lead in hours for knots at leads 132
  to 156 h, -1 elsewhere): `change`, `neighbour_change`, `corner`, `neighbour_corner`, `n`.
  `space` is "unit" (the variable's own unit), and for shortwave also "clear_sky_index" (the
  series over the half-hour clear sky, at knots whose every stencil half-hour has the sun at least
  10 degrees high at its start and its end).
- `errors`: per point, group, method, truth, variant ("all", or "reliable" for CAMS), lead band,
  short-lead band, and `switch` (lead in 132 to 156 h): `sum_abs`, `sum_sq`, `n`.
- `windows`: per point, group, method, regime: window-mean error sums over members.
- `bounds`: per point, group, method: `negative`, `n_values`, `csi_high`, `n_daylight`,
  `depression_negative`.

Run it through this folder's `e00744_run.sh`:

```bash
ml-experiments/00744-*/e00744_run.sh 12G e00744_test2.py --runs 2024-04-02 ... \
    --sarah sarah.parquet [--sites A B W1 D1] [--smoke]
```
"""

import argparse
import sys
import time
from dataclasses import dataclass
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Final

import e00744_common as common
import e00744_interp as interp
import numpy as np
import polars as pl

GROUP_METHODS: Final[dict[str, tuple[str, ...]]] = {
    "shortwave": interp.SHORTWAVE_METHODS,
    "longwave": interp.LONGWAVE_METHODS,
    "precipitation": interp.PRECIPITATION_METHODS,
    "temperature": interp.INSTANT_METHODS,
    "dew_point": interp.INSTANT_METHODS,
    "wind_10m": interp.INSTANT_METHODS,
    "wind_100m": interp.INSTANT_METHODS,
    "surface_pressure": interp.INSTANT_METHODS,
}
SWITCH_LEADS: Final[tuple[float, float]] = (132.0, 156.0)
"""Leads (start, end] around the 3-hourly to 6-hourly switch at 144 h; knots there keep their
exact lead, and errors there are summed separately."""
RELIABLE: Final[float] = 0.9
FAILED_EXIT: Final[int] = 3
WET_MM_PER_HOUR: Final[float] = 0.05
CSI_HIGH: Final[float] = 1.5
NEGATIVE_TOLERANCE: Final[float] = -1e-6
ERA5_OF: Final[dict[str, tuple[str, ...]]] = {
    "longwave": ("strd",),
    "precipitation": ("tp",),
    "temperature": ("t2m",),
    "dew_point": ("d2m",),
    "wind_10m": ("u10", "v10"),
    "wind_100m": ("u100", "v100"),
    "surface_pressure": ("sp",),
}


@dataclass(frozen=True)
class CellRun:
    """One run's native arrays at one cell, every member present.

    Attributes:
        run: The run's initialisation time.
        stamps: The stamps in hours since 1970, shape (85,).
        members: The ensemble members kept, shape (M,).
        values: Each `Nwp` column's values, shape (85, M), in the experiment's units.
    """

    run: datetime
    stamps: np.ndarray
    members: np.ndarray
    values: dict[str, np.ndarray]


def cell_run(*, frame: pl.DataFrame, run: datetime) -> CellRun | None:
    """Return one cell's arrays from the rows of `run` only, dropping a member with a missing value.

    Returns None when member 0 (the control) is incomplete, as `studies.dp_ens_weather` skips
    such a run.
    """
    frame = frame.filter(pl.col("init_time") == run).sort("ensemble_member", "valid_time")
    stamps = np.array(sorted(set(common.hours_of(frame["valid_time"]))))
    members = np.array(sorted(frame["ensemble_member"].unique().to_list()))
    arrays = {}
    for column in common.ENS_COLUMNS:
        wide = np.full((len(stamps), len(members)), np.nan)
        hours = common.hours_of(frame["valid_time"])
        row = np.searchsorted(stamps, hours)
        col = np.searchsorted(members, frame["ensemble_member"].to_numpy())
        wide[row, col] = frame[column].cast(pl.Float64).fill_null(np.nan).to_numpy()
        arrays[column] = wide
    complete = np.ones(len(members), dtype=bool)
    for column, wide in arrays.items():
        period = column in (
            "downward_short_wave_radiation_flux_surface",
            "downward_long_wave_radiation_flux_surface",
            "precipitation_surface",
        )
        complete &= ~np.isnan(wide[1:] if period else wide).any(axis=0)
    if len(stamps) != 85 or 0 not in members[complete]:
        return None
    return CellRun(
        run=run,
        stamps=stamps,
        members=members[complete],
        values={k: v[:, complete] for k, v in arrays.items()},
    )


def interpolate_cell(
    *, cell: CellRun, latitude: float, longitude: float, query: np.ndarray | None = None
) -> tuple[
    interp.Grid, dict[str, dict[str, np.ndarray]], dict[str, dict[str, np.ndarray]], np.ndarray
]:
    """Interpolate every group with every method, for every member of one cell's run.

    Period groups give half-hour means; instantaneous groups give values at the half-hour
    midpoints (the recipe's evaluation point) and, if `query` is given, at those times too.

    Args:
        cell: The run's native arrays at the cell.
        latitude: The point's latitude, for the clear sky.
        longitude: The point's longitude, for the clear sky.
        query: Extra times for the instantaneous groups, in hours since 1970.

    Returns:
        The grid; per group and method the half-hourly member values (H, M); per instantaneous
        group and method the values at `query` (Q, M) (with `depression` for dew point under
        key `"<method>|depression"`); and the half-hour clear sky (H,).
    """
    grid = interp.grid_of(stamps=cell.stamps)
    clear = common.clear_sky(ends_hours=grid.ends, latitude=latitude, longitude=longitude)
    frame = interp.shortwave_frame(grid=grid, clear_sky=clear)
    v = cell.values
    half: dict[str, dict[str, np.ndarray]] = {}
    at_query: dict[str, dict[str, np.ndarray]] = {}
    sw = v["downward_short_wave_radiation_flux_surface"][1:]
    half["shortwave"] = {
        m: interp.shortwave(method=m, grid=grid, frame=frame, native=sw)
        for m in interp.SHORTWAVE_METHODS
    }
    lw = v["downward_long_wave_radiation_flux_surface"][1:]
    half["longwave"] = {
        m: interp.longwave(method=m, grid=grid, native=lw) for m in interp.LONGWAVE_METHODS
    }
    pr = v["precipitation_surface"]
    half["precipitation"] = {
        m: interp.precipitation(method=m, grid=grid, native=pr[1:], first_stamp_value=pr[0])
        for m in interp.PRECIPITATION_METHODS
    }
    times = {"half": grid.middles}
    if query is not None:
        times["query"] = query
    for label, q in times.items():
        target = half if label == "half" else at_query
        for group, columns in (
            ("temperature", ("temperature_2m",)),
            ("surface_pressure", ("pressure_surface",)),
            ("wind_10m", ("wind_u_10m", "wind_v_10m")),
            ("wind_100m", ("wind_u_100m", "wind_v_100m")),
        ):
            out: dict[str, np.ndarray] = {}
            for m in interp.INSTANT_METHODS:
                parts = [
                    interp.instant(method=m, stamps=cell.stamps, values=v[c], query_hours=q)
                    for c in columns
                ]
                out[m] = parts[0] if len(parts) == 1 else np.hypot(parts[0], parts[1])
            target[group] = out
        out = {}
        depression = np.maximum(v["temperature_2m"] - v["dew_point_temperature_2m"], 0.0)
        for m in interp.INSTANT_METHODS:
            t = interp.instant(
                method=m, stamps=cell.stamps, values=v["temperature_2m"], query_hours=q
            )
            d = interp.instant(method=m, stamps=cell.stamps, values=depression, query_hours=q)
            out[m] = interp.dew_point_from_depression(temperature=t, depression=d)
            out[f"{m}|depression"] = d
        target["dew_point"] = out
    return grid, half, at_query, clear


def _band(lead: np.ndarray) -> np.ndarray:
    """Return each lead's band label, such as "12-36"; a lead is in (start, end]."""
    labels = np.full(len(lead), "", dtype=object)
    for start, end in common.LEAD_BANDS:
        labels[(lead > start) & (lead <= end)] = f"{int(start)}-{int(end)}"
    return labels


def _sum_by(
    *, keys: dict[str, np.ndarray], values: dict[str, np.ndarray], by: list[str]
) -> pl.DataFrame:
    """Aggregate value columns by key columns, summing, ignoring NaN."""
    frame = pl.DataFrame({**keys, **values})
    return frame.group_by(by).agg(*[pl.col(c).fill_nan(None).sum().alias(c) for c in values])


def score_cell(
    *,
    cell: CellRun,
    site: str,
    latitude: float,
    longitude: float,
    truths: dict[str, dict[str, pl.DataFrame]],
) -> dict[str, list[pl.DataFrame]]:
    """Return the run's tables of sums at one point; `truths` maps group to truth to table."""
    run_hours = common.hours_at(cell.run)
    hourly = np.arange(cell.stamps[0] + 1.0, cell.stamps[-1] + 1e-6, 1.0)
    grid, half, at_query, clear = interpolate_cell(
        cell=cell, latitude=latitude, longitude=longitude, query=hourly
    )
    tables: dict[str, list[pl.DataFrame]] = {"knots": [], "errors": [], "windows": [], "bounds": []}
    base = {"site": site, "run": cell.run.date().isoformat()}
    edges = grid.stamps[1:-1]
    middles = (grid.window_start + grid.window_end) / 2
    knots = np.concatenate([edges, middles])
    kind = np.concatenate([np.full(len(edges), "edge"), np.full(len(middles), "midpoint")])
    left = np.concatenate([np.arange(len(edges)), np.arange(len(middles))])
    right = np.concatenate([np.arange(len(edges)) + 1, np.arange(len(middles))])
    knot_lead = knots - run_hours
    in_switch = (knot_lead > SWITCH_LEADS[0]) & (knot_lead <= SWITCH_LEADS[1])
    # The exact lead in hours inside the switch, and -1 elsewhere (a group key, never null).
    switch_lead = np.where(in_switch, np.round(knot_lead, 1), -1.0)
    knot_band = _band(knot_lead)
    knot_regime = np.where(knot_lead <= 144.0 + 1e-6, "3-hourly", "6-hourly")
    clock = np.round((knots % 24.0) * 60).astype(np.int64)
    frame = interp.shortwave_frame(grid=grid, clear_sky=clear)
    daylight = frame.window_clear_sky >= interp.DAYLIGHT_FLOOR_W_M2
    # Shortwave's gated space, the clear-sky index, uses only knots whose every stencil
    # half-hour has the sun at least `SUN_ELEVATION_FLOOR_DEG` high at its start and its end.
    elevation = np.minimum(
        common.solar_elevation(hours=grid.ends - 0.5, latitude=latitude, longitude=longitude),
        common.solar_elevation(hours=grid.ends, latitude=latitude, longitude=longitude),
    )
    sun_ok = (elevation >= interp.SUN_ELEVATION_FLOOR_DEG) & (clear > 0)
    sun_knots = interp.knot_stencil_all(ok=sun_ok, positions=grid.middles, knots=knots)
    for group, methods in GROUP_METHODS.items():
        if group == "shortwave":
            mask = daylight[left] & daylight[right]
        elif group == "precipitation":
            native = cell.values["precipitation_surface"][1:]
            native_mean = native.mean(axis=1)
            mask_mean = (native_mean[left] >= WET_MM_PER_HOUR) & (
                native_mean[right] >= WET_MM_PER_HOUR
            )
            member0 = native[:, 0]
            mask_m0 = (member0[left] >= WET_MM_PER_HOUR) & (member0[right] >= WET_MM_PER_HOUR)
            mask = mask_mean
        else:
            mask = np.ones(len(knots), dtype=bool)
        # Knot terms of every method first, so every method is scored on the same knots, in
        # each space: "unit" for every group, and "clear_sky_index" for shortwave.
        series_names = ("mean", "sd", "member0")
        spaces = ("unit", "clear_sky_index") if group == "shortwave" else ("unit",)
        all_terms: dict[tuple[str, str], interp.KnotTerms] = {}
        finite = {space: np.ones((len(knots), len(series_names)), dtype=bool) for space in spaces}
        for method in methods:
            values = half[group][method]
            matrix = np.column_stack([values.mean(axis=1), values.std(axis=1), values[:, 0]])
            for space in spaces:
                if space == "clear_sky_index":
                    with np.errstate(divide="ignore", invalid="ignore"):
                        space_matrix = np.where(sun_ok[:, None], matrix / clear[:, None], np.nan)
                else:
                    space_matrix = matrix
                terms = interp.knot_terms(values=space_matrix, positions=grid.middles, knots=knots)
                all_terms[(method, space)] = terms
                for term in (
                    terms.change,
                    terms.neighbour_change,
                    terms.corner,
                    terms.neighbour_corner,
                ):
                    finite[space] &= np.isfinite(term)
        for method in methods:
            values = half[group][method]
            for space, (column, name) in (
                (sp, c) for sp in spaces for c in enumerate(series_names)
            ):
                terms = all_terms[(method, space)]
                use = mask_m0 if (group == "precipitation" and name == "member0") else mask
                if space == "clear_sky_index":
                    use = sun_knots
                term = {
                    "change": terms.change[:, column],
                    "neighbour_change": terms.neighbour_change[:, column],
                    "corner": terms.corner[:, column],
                    "neighbour_corner": terms.neighbour_corner[:, column],
                }
                keep = use & finite[space][:, column]
                if not keep.any():
                    continue
                tables["knots"].append(
                    _sum_by(
                        keys={
                            "knot_kind": kind[keep],
                            "clock": clock[keep],
                            "band": knot_band[keep].astype(str),
                            "regime": knot_regime[keep],
                            "switch_lead": switch_lead[keep],
                        },
                        values={
                            **{k: t[keep] for k, t in term.items()},
                            "n": np.ones(int(keep.sum())),
                        },
                        by=["knot_kind", "clock", "band", "regime", "switch_lead"],
                    ).with_columns(
                        **{k: pl.lit(v) for k, v in base.items()},
                        group=pl.lit(group),
                        method=pl.lit(method),
                        series=pl.lit(name),
                        space=pl.lit(space),
                    )
                )
            # Window means over members, and bounds.
            if group in ("shortwave", "longwave", "precipitation"):
                native = {
                    "shortwave": cell.values["downward_short_wave_radiation_flux_surface"][1:],
                    "longwave": cell.values["downward_long_wave_radiation_flux_surface"][1:],
                    "precipitation": cell.values["precipitation_surface"][1:],
                }[group]
                means = interp.window_means(grid=grid, half_hours=np.nan_to_num(values, nan=0.0))
                use = np.ones(native.shape, dtype=bool)
                if group == "shortwave":
                    use &= daylight[:, None]
                if group == "precipitation":
                    use &= native >= interp.DRY_MM_PER_HOUR
                window_regime = np.where(
                    grid.window_end - run_hours <= 144.0 + 1e-6, "3-hourly", "6-hourly"
                )
                regime = np.broadcast_to(window_regime[:, None], native.shape)
                difference = means - native
                tables["windows"].append(
                    _sum_by(
                        keys={"regime": regime[use]},
                        values={
                            "sum_sq": difference[use] ** 2,
                            "sum_native": native[use],
                            "n": np.ones(int(use.sum())),
                        },
                        by=["regime"],
                    ).with_columns(
                        **{k: pl.lit(v) for k, v in base.items()},
                        group=pl.lit(group),
                        method=pl.lit(method),
                    )
                )
                bound = {
                    "negative": float((values < NEGATIVE_TOLERANCE).sum()),
                    "n_values": float(np.isfinite(values).sum()),
                }
                if group == "shortwave":
                    day_half = ((clear > 0) & daylight[grid.window_of])[:, None]
                    with np.errstate(invalid="ignore", divide="ignore"):
                        csi = values / np.where(clear > 0, clear, 1.0)[:, None]
                    bound["csi_high"] = float((day_half & (csi > CSI_HIGH)).sum())
                    bound["n_daylight"] = float(np.broadcast_to(day_half, values.shape).sum())
                tables["bounds"].append(
                    pl.DataFrame(
                        {
                            **base,
                            "group": group,
                            "method": method,
                            **{k: [v] for k, v in bound.items()},
                        }
                    )
                )
            elif group == "dew_point":
                depression = half[group][f"{method}|depression"]
                tables["bounds"].append(
                    pl.DataFrame(
                        {
                            **base,
                            "group": group,
                            "method": method,
                            "depression_negative": [float((depression < NEGATIVE_TOLERANCE).sum())],
                            "n_values": [float(depression.size)],
                        }
                    )
                )
        # Errors of the ensemble mean against each truth, by lead band, on the hours where the
        # truth and every method are finite. CAMS adds the "reliable" variant, which drops every
        # hour of an ENS window holding an hour of reliability below `RELIABLE`.
        for truth_name, truth in truths.get(group, {}).items():
            if truth.is_empty():
                continue
            truth_hours = common.hours_of(truth["time"])
            truth_values = truth["value"].to_numpy()
            forecasts: dict[str, np.ndarray] = {}
            ends = hourly
            for method in methods:
                if group in ("shortwave", "longwave", "precipitation"):
                    mean = half[group][method].mean(axis=1, keepdims=True)
                    if truth_name == "sarah":
                        ends, forecasts[method] = grid.ends, mean[:, 0]
                    else:
                        ends, values = interp.hourly_from_half_hours(
                            half_hours=mean, ends=grid.ends
                        )
                        forecasts[method] = values[:, 0]
                else:
                    forecasts[method] = at_query[group][method].mean(axis=1)
            index = np.searchsorted(truth_hours, ends - 1e-6)
            found = (index < len(truth_hours)) & (
                np.abs(truth_hours[np.minimum(index, len(truth_hours) - 1)] - ends) < 1e-6
            )
            observed = np.full(len(ends), np.nan)
            observed[found] = truth_values[index[found]]
            common_mask = np.isfinite(observed)
            for forecast in forecasts.values():
                common_mask &= np.isfinite(forecast)
            variants = {"all": common_mask}
            if "reliability" in truth.columns:
                reliability = np.full(len(ends), np.nan)
                reliability[found] = truth["reliability"].to_numpy()[index[found]]
                window = np.clip(
                    np.searchsorted(grid.stamps, ends - 1e-6) - 1, 0, len(grid.window_start) - 1
                )
                low = np.zeros(len(grid.window_start), dtype=bool)
                np.logical_or.at(low, window, ~(reliability >= RELIABLE))
                variants["reliable"] = common_mask & ~low[window]
            lead = ends - run_hours
            in_switch = (lead > SWITCH_LEADS[0]) & (lead <= SWITCH_LEADS[1])
            for variant, keep in variants.items():
                if not keep.any():
                    continue
                for method, forecast in forecasts.items():
                    error = forecast - observed
                    tables["errors"].append(
                        _sum_by(
                            keys={
                                "band": _band(lead[keep]).astype(str),
                                "short": _short_band(lead[keep]),
                                "switch": in_switch[keep],
                            },
                            values={
                                "sum_abs": np.abs(error[keep]),
                                "sum_sq": error[keep] ** 2,
                                "n": np.ones(int(keep.sum())),
                            },
                            by=["band", "short", "switch"],
                        ).with_columns(
                            **{k: pl.lit(v) for k, v in base.items()},
                            group=pl.lit(group),
                            method=pl.lit(method),
                            truth=pl.lit(truth_name),
                            variant=pl.lit(variant),
                        )
                    )
    return tables


def _short_band(lead: np.ndarray) -> np.ndarray:
    """Return each lead's short-lead band ("3-hourly", "6-hourly"), or "" outside both."""
    out = np.full(len(lead), "", dtype=object)
    for name, (start, end) in common.SHORT_LEAD_BANDS.items():
        out[(lead > start) & (lead <= end)] = name
    return out.astype(str)


def points_table(*, sites: list[str] | None) -> pl.DataFrame:
    """Return Test 2's points with their ENS cell and nearest ERA5 grid point."""
    points = pl.concat(
        [common.farm_points(), common.wind_points(), common.demand_points()], how="vertical_relaxed"
    )
    if sites is not None:
        points = points.filter(pl.col("site").is_in(sites))
    return common.nearest_era5(points=common.with_cells(points))


def truth_tables(
    *, points: pl.DataFrame, sarah: pl.DataFrame
) -> dict[tuple[str, str], dict[str, pl.DataFrame]]:
    """Return, per (site, group), each truth as `time` and `value`, in the experiment's units."""
    era5 = {
        name: common.era5(variable=name)
        for name in ("strd", "tp", "t2m", "d2m", "u10", "v10", "u100", "v100", "sp")
    }
    cams = common.cams_hourly()
    out: dict[tuple[str, str], dict[str, pl.DataFrame]] = {}
    for row in points.iter_rows(named=True):
        at = (pl.col("latitude") == row["era5_latitude"]) & (
            pl.col("longitude") == row["era5_longitude"]
        )
        for group, names in ERA5_OF.items():
            parts = [era5[n].filter(at).select("time", pl.col("value").alias(n)) for n in names]
            frame = parts[0]
            for part in parts[1:]:
                frame = frame.join(part, on="time")
            if len(names) == 2:
                frame = frame.select(
                    "time", value=(pl.col(names[0]) ** 2 + pl.col(names[1]) ** 2).sqrt()
                )
            else:
                frame = frame.select("time", value=pl.col(names[0]))
            if group == "precipitation":
                frame = frame.with_columns(pl.col("value").clip(lower_bound=0.0))
            out[(row["site"], group)] = {"era5": frame.sort("time")}
        shortwave = {
            "cams": cams.filter(pl.col("site") == row["site"])
            .select("time", "reliability", value=pl.col("ghi"))
            .sort("time")
        }
        shortwave["sarah"] = (
            sarah.filter(pl.col("site") == row["site"])
            .select("time", value=pl.col("ghi"))
            .drop_nulls()
            .sort("time")
        )
        out[(row["site"], "shortwave")] = shortwave
    return out


def run_one(
    *,
    run: datetime,
    points: pl.DataFrame,
    truth: dict[tuple[str, str], dict[str, pl.DataFrame]],
    folder: Path,
    stamp: str,
) -> float:
    """Score one run at every point and write its tables, `errors` last; return its CPU seconds.

    A run is skipped only when its `errors` table exists and carries the current code stamp; a
    run written by other code is scored again and replaced.
    """
    started = time.process_time()
    target = folder / f"run={run:%Y-%m-%d}"
    done = target / "errors.parquet"
    if done.exists() and pl.read_parquet(done, columns=["code_stamp"])[
        "code_stamp"
    ].unique().to_list() == [stamp]:
        return 0.0
    done.unlink(missing_ok=True)
    frame = common.read_ens_run(run=run, cells=points["h3_index"].unique().to_list())
    tables: dict[str, list[pl.DataFrame]] = {"knots": [], "errors": [], "windows": [], "bounds": []}
    for row in points.iter_rows(named=True):
        cell = cell_run(frame=frame.filter(pl.col("h3_index") == row["h3_index"]), run=run)
        if cell is None:
            continue
        site_truth = {group: truth.get((row["site"], group), {}) for group in GROUP_METHODS}
        result = score_cell(
            cell=cell,
            site=row["site"],
            latitude=row["latitude"],
            longitude=row["longitude"],
            truths=site_truth,
        )
        for name, parts in result.items():
            tables[name].extend(parts)
    target.mkdir(parents=True, exist_ok=True)
    for name in ("knots", "windows", "bounds", "errors"):
        parts = tables[name]
        if not parts:
            continue
        path = target / f"{name}.parquet"
        pl.concat(parts, how="diagonal_relaxed").with_columns(
            code_stamp=pl.lit(stamp)
        ).write_parquet(path.with_suffix(".tmp"))
        path.with_suffix(".tmp").rename(path)
    return time.process_time() - started


def main() -> None:
    """Run Test 2 on the given runs; exit 3 if any run failed."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", type=date.fromisoformat, required=True)
    parser.add_argument("--sites", nargs="*")
    parser.add_argument(
        "--sarah",
        type=Path,
        required=True,
        help="SARAH-3 at the points (`e00744_truth.py sarah`), covering every run's valid times",
    )
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if not args.sarah.exists():
        msg = f"no SARAH-3 table at {args.sarah}"
        raise SystemExit(msg)
    out = common.scratch_or_data(smoke=args.smoke) / "test2"
    stamp = common.code_stamp()
    points = points_table(sites=args.sites)
    truth = truth_tables(points=points, sarah=pl.read_parquet(args.sarah))
    total = 0.0
    failed = []
    for day in args.runs:
        run = datetime(day.year, day.month, day.day, tzinfo=UTC)
        try:
            seconds = run_one(run=run, points=points, truth=truth, folder=out, stamp=stamp)
        except Exception as error:  # noqa: BLE001 - recorded, and the run exits non-zero below
            path = common.write_failure(folder=out / "failures", name=f"{day}", error=error)
            print(f"test2 run {day} failed: {error} (record {path})", flush=True)
            failed.append(day)
            continue
        total += seconds
        print(f"test2 run {day}: {points.height} points, {seconds:.1f} CPU s", flush=True)
    print(f"test2: {len(args.runs)} runs, {len(failed)} failed, {total:.1f} CPU s", flush=True)
    if failed:
        sys.exit(FAILED_EXIT)


if __name__ == "__main__":
    main()
