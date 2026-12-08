"""Draw SW-P against SW-R shortwave on real ENS runs, and measure the window-edge jump of each.

The shortwave is the input of the solar network, from real 00 UTC ENS runs at one farm (read from
the ENS store as `e00745_solar_inputs.read_native` reads it), never from rebuilt weather. For the
first ensemble member of each chosen run, the chart shows the native 3-hourly window mean (steps),
SW-P (production's per-window rescale of a linear clear-sky index) and SW-R (a PCHIP clear-sky
index times a PCHIP correction factor), over day 2 of the run (hours 24 to 48 after 00 UTC), plus
three zooms of 3 hours each at sunrise, around 12:00 UTC, and at sunset. Windows below production's
daylight floor are marked, because SW-R keeps a constant clear-sky index there and the two methods
may barely differ.

**Chosen runs, by a rule written before any figure was seen.** For each season (the months
December, March, June, and September, 2025-12 to 2026-06 only), among the runs of the month whose
day 2 has a positive mean clear-sky index: the broken-cloud run (the largest standard deviation of
the window clear-sky index over the day's daylight windows) and the overcast run (the lowest mean
window clear-sky index at or above 0.05). Ties go to the earliest run. Farm: the first farm of
`pv_sites`, shown by its private letter. Charts show hours of the day, never a date.

**Edge jump statistic.** Over every run of the farm in the sample months and all 51 members, the
mean absolute second difference of the half-hourly series at the half-hour either side of each
window edge, divided by the same at the half-hours at least one hour from an edge, on daylight
half-hours only. A value above 1 means the series bends or steps at the edges.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=<the 00666, 00742, 00743, 00744, 00745, and 00765 folders, colon-separated> \
        .venv/bin/python ml-experiments/00765-*/e00765_input_charts.py
"""

import os
from datetime import datetime
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import altair as alt
import e00666_common as common
import e00666_solar_inputs as old
import e00742_charts as e742_charts  # ty: ignore[unresolved-import]
import e00743_common as e743  # ty: ignore[unresolved-import]
import e00743_solar_inputs as e743_inputs  # ty: ignore[unresolved-import]
import e00744_interp as interp  # ty: ignore[unresolved-import]
import e00745_solar_inputs as e745  # ty: ignore[unresolved-import]
import e00765_common as paths
import e00765_sw_r as sw
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl
from studies.pv_dataset import pv_sites

SEASONS: Final[dict[str, tuple[int, int]]] = {
    "winter": (2025, 12),
    "spring": (2026, 3),
    "summer": (2026, 6),
    "autumn": (2025, 9),
}
"""Season to the (year, month) whose runs are searched."""
CHART_DIR: Final = paths.DATA_DIR / "charts" / "inputs"
DAY_START: Final[float] = 24.0
"""Day 2 of a run starts 24 hours after the run's 00 UTC."""
ZOOMS: Final[tuple[str, ...]] = ("sunrise", "12:00 UTC", "sunset")


def trajectories(*, site: str) -> tuple[pl.DataFrame, np.ndarray, dict]:
    """Return one farm's native stamps (with `idx`), their shortwave (stamps, 51), and its row."""
    row = pv_sites().filter(pl.col("site") == site).row(0, named=True)
    cells = (
        pl.scan_delta(old.NWP_URI)
        .filter(pl.col("init_time") == common.ENS_START)
        .select("h3_index")
        .unique()
        .collect()["h3_index"]
        .to_list()
    )
    cell = old.nearest_cell(latitude=row["latitude"], longitude=row["longitude"], cells=cells)
    native = e745.read_native(cell=cell)
    stamps = native.select("init_time", "valid_time").unique(maintain_order=True)
    ghi = (
        native["downward_short_wave_radiation_flux_surface"]
        .cast(pl.Float64)
        .to_numpy()
        .reshape(-1, common.MEMBERS)
    )
    return stamps.with_row_index("idx"), ghi, row


def run_series(*, keys: pl.DataFrame, ghi: np.ndarray, row: dict, run: datetime) -> dict:
    """Return SW-P, SW-R, native means, clear sky, and the grid of one run, for all members."""
    one = keys.filter(pl.col("init_time") == run).with_columns(
        lead=(pl.col("valid_time") - pl.col("init_time")).dt.total_hours()
    )
    one = one.filter(pl.col("lead").is_in(list(e743_inputs.WINDOW_WIDTH_HOURS)))
    sky = e743_inputs.clear_sky_grid(
        start=run,
        end=one["valid_time"].max(),
        time_series_id=row["time_series_id"],
        latitude=row["latitude"],
        longitude=row["longitude"],
    )
    leads = one["lead"].to_numpy().astype(np.int64)
    grid = interp.grid_of(stamps=sw.run_stamps(leads=leads))
    clear = sky[np.round(2 * grid.ends).astype(np.int64) - 1]
    native = ghi[one["idx"].to_numpy()]
    frame = interp.shortwave_frame(grid=grid, clear_sky=clear)
    return {
        "grid": grid,
        "frame": frame,
        "native": native,
        "p": interp.shortwave_production(grid=grid, frame=frame, native=native),
        "r": interp.shortwave_smooth_rescale(grid=grid, frame=frame, native=native)[0],
    }


def choose(*, keys: pl.DataFrame, ghi: np.ndarray, row: dict) -> list[tuple[str, str, datetime]]:
    """Return (season, criterion, run) by the rule in the module docstring, member 0."""
    chosen = []
    for season, (year, month) in SEASONS.items():
        runs = [
            r
            for r in keys["init_time"].unique().sort().to_list()
            if r.year == year and r.month == month
        ]
        scores = []
        for run in runs:
            data = run_series(keys=keys, ghi=ghi, row=row, run=run)
            grid, frame = data["grid"], data["frame"]
            day = (grid.window_start >= DAY_START) & (grid.window_end <= DAY_START + 24)
            usable = day & (frame.window_clear_sky >= interp.DAYLIGHT_FLOOR_W_M2)
            if usable.sum() < 2:
                continue
            index = data["native"][usable, 0] / frame.window_clear_sky[usable]
            scores.append((run, float(index.std()), float(index.mean())))
        broken = max(scores, key=lambda t: t[1])
        overcast = min((t for t in scores if t[2] >= 0.05), key=lambda t: t[2])
        chosen.append((season, "broken cloud", broken[0]))
        chosen.append((season, "overcast", overcast[0]))
    return chosen


def hours_frame(*, data: dict, member: int, lo: float, hi: float) -> pl.DataFrame:
    """Return SW-P, SW-R, and the native window mean per half-hour between `lo` and `hi` hours."""
    grid = data["grid"]
    at = grid.ends - 0.25
    keep = (at >= lo) & (at <= hi)
    return pl.DataFrame(
        {
            "hour": (at[keep] - DAY_START).tolist(),
            "Native window mean": data["native"][grid.window_of, member][keep].tolist(),
            "SW-P (production)": data["p"][:, member][keep].tolist(),
            "SW-R (smooth re-scale)": data["r"][:, member][keep].tolist(),
        }
    ).unpivot(index="hour", variable_name="series", value_name="ghi")


def day_chart(*, data: dict, title: str, lo: float, hi: float, zoom: bool) -> alt.LayerChart:
    """Return one panel of the three shortwave series, with window edges as grey rules."""
    frame = hours_frame(data=data, member=0, lo=lo, hi=hi)
    edges = pl.DataFrame({"hour": [e - DAY_START for e in data["grid"].stamps if lo <= e <= hi]})
    colour = alt.Color(
        "series:N",
        scale=alt.Scale(
            domain=["Native window mean", "SW-P (production)", "SW-R (smooth re-scale)"],
            range=[ocf.BLACK_1, ocf.BRAND_ORANGE, ocf.DATA_BLUE],
        ),
        legend=alt.Legend(title=None),
    )
    x = alt.X(
        "hour:Q",
        title="Hours after 00 UTC on day 2",
        scale=alt.Scale(domain=[lo - DAY_START, hi - DAY_START]),
    )
    line = (
        alt.Chart(frame)
        .mark_line(point=zoom, clip=True, aria=False)
        .encode(  # ty: ignore[unresolved-attribute]
            x=x, y=alt.Y("ghi:Q", title="Shortwave (W/m2)"), color=colour
        )
    )
    rules = (
        alt.Chart(edges).mark_rule(color=ocf.BLACK_1, opacity=0.2, aria=False).encode(x="hour:Q")  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(rules, line).properties(width=300 if zoom else 560, height=200, title=title)  # ty: ignore[invalid-return-type]


def zoom_windows(*, data: dict) -> dict[str, tuple[float, float]]:
    """Return the 3-hour zoom of day 2 at sunrise, at 12:00 UTC, and at sunset."""
    grid = data["grid"]
    sunlit = np.flatnonzero(data["frame"].clear_sky > 0)
    day = sunlit[(grid.ends[sunlit] > DAY_START) & (grid.ends[sunlit] <= DAY_START + 24)]
    rise, sets = grid.ends[day[0]] - 0.5, grid.ends[day[-1]]
    return {
        "sunrise": (rise - 1.0, rise + 2.0),
        "12:00 UTC": (DAY_START + 10.5, DAY_START + 13.5),
        "sunset": (sets - 2.0, sets + 1.0),
    }


def edge_statistic(*, keys: pl.DataFrame, ghi: np.ndarray, row: dict) -> None:
    """Print each method's edge-to-control ratio of the mean absolute second difference."""
    runs = [
        r
        for r in keys["init_time"].unique().sort().to_list()
        if r.year in (2025, 2026) and r.month in {m for _, m in SEASONS.values()}
    ][::3]
    totals = {"p": [0.0, 0.0, 0, 0], "r": [0.0, 0.0, 0, 0], "c": [0.0, 0.0, 0, 0]}
    for run in runs:
        data = run_series(keys=keys, ghi=ghi, row=row, run=run)
        grid = data["grid"]
        ends = grid.ends
        lead_ok = (ends >= 12) & (ends <= 120)
        data["c"] = np.repeat(data["frame"].clear_sky[:, None], common.MEMBERS, axis=1)
        for name in ("p", "r", "c"):
            x = data[name]
            second = np.abs(x[2:] - 2 * x[1:-1] + x[:-2])  # at half-hours 1..H-2
            at = ends[1:-1]
            daylight = (data["frame"].clear_sky[1:-1] > 0) & lead_ok[1:-1]
            phase = np.minimum(at % 3.0, 3.0 - at % 3.0)  # hours to the nearest 3-hour edge
            edge = daylight & (phase <= 0.5)
            control = daylight & (phase >= 1.0)
            totals[name][0] += float(second[edge].sum())
            totals[name][1] += float(second[control].sum())
            totals[name][2] += int(edge.sum()) * x.shape[1]
            totals[name][3] += int(control.sum()) * x.shape[1]
    for name, label in (("p", "SW-P"), ("r", "SW-R"), ("c", "Clear sky (reference)")):
        e, c, ne, nc = totals[name]
        print(
            f"{label}: mean |second difference| at the half-hours next to a 3-hour window edge "
            f"{e / ne:.2f} W/m2, at half-hours an hour or more from an edge {c / nc:.2f}; "
            f"ratio {(e / ne) / (c / nc):.2f} over {len(runs)} runs x 51 members"
        )


def main() -> None:
    """Draw the charts and print the edge statistic."""
    alt.theme.enable("ocf")
    site = pv_sites()["site"][0]
    keys, ghi, row = trajectories(site=site)
    label = e743.farm_labels().get(int(row["time_series_id"]), "?")
    print(f"farm {label}: {keys['init_time'].n_unique():,} runs")
    edge_statistic(keys=keys, ghi=ghi, row=row)
    for i, (season, criterion, run) in enumerate(choose(keys=keys, ghi=ghi, row=row)):
        data = run_series(keys=keys, ghi=ghi, row=row, run=run)
        title = f"Solar farm {label}, ensemble member 0: {criterion}, {season}"
        e742_charts.save(
            chart=day_chart(data=data, title=title, lo=DAY_START, hi=DAY_START + 24, zoom=False),
            name=f"shortwave_{i:02d}_day",
            folder=CHART_DIR,
        )
        zooms = zoom_windows(data=data)
        panels = [
            day_chart(data=data, title=name, lo=lo, hi=hi, zoom=True)
            for name, (lo, hi) in zooms.items()
        ]
        e742_charts.save(
            chart=alt.hconcat(*panels).properties(title=title),
            name=f"shortwave_{i:02d}_zooms",
            folder=CHART_DIR,
        )


if __name__ == "__main__":
    paths.guarded_main(main)
