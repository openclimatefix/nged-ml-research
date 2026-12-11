"""Experiment 778: draw one day of each ENS variable for France, with its stamps and its curve.

One panel per variable of the run's first 24 hours: the national population-weighted ensemble mean
of the half-hourly interpolation as a line, a value at the stamp as a dot, and a 3-hour window mean
as a short bar over its window. Run after `e00778_tables.py --part weights`:

```bash
.venv/bin/python ml-experiments/<this folder>/e00778_interpolation_figure.py [--smoke] \
    [--init 2026-01-15T00]
```

The figure is `figures/ens_interpolation.svg` under the output folder; run it through `npx svgo@4
--multipass --precision=1 --final-newline` before committing a copy.
"""

import argparse
from datetime import datetime
from typing import Final

import altair as alt
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl
import xarray as xr
from e00778_ens_interpolation import (
    DERIVED_INVERSION,
    DERIVED_WIND_SPEED,
    half_hour_ends,
    interpolate_half_hours,
    regional_stamps,
    series_centres,
    store_init,
)
from e00778_gate import add_common_arguments, gate_or_smoke, source_paths
from e00778_settings import SETTINGS_BY_NAME
from e00778_tables import ens_stores, weight_matrix

from studies import charts

HOURS_DRAWN: Final[int] = 24
PANEL_HEIGHT: Final[int] = 90
CURVE_LABEL: Final[str] = "Half-hourly interpolation"
STAMP_LABEL: Final[str] = "Value at the stamp"
WINDOW_LABEL: Final[str] = "Mean of the 3 hours ending at the stamp"
TITLES: Final[dict[str, str]] = {
    "temperature_2m": "2 m temperature (°C)",
    "dew_point_temperature_2m": "2 m dew point (°C)",
    "temperature_925hpa": "925 hPa temperature (°C)",
    DERIVED_INVERSION: "925 hPa minus 2 m temperature (°C)",
    "wind_u_10m": "10 m eastward wind (m/s)",
    "wind_v_10m": "10 m northward wind (m/s)",
    DERIVED_WIND_SPEED: "10 m wind speed (m/s)",
    "downward_short_wave_radiation_flux_surface": "Short-wave radiation (W/m²)",
    "downward_long_wave_radiation_flux_surface": "Long-wave radiation (W/m²)",
    "precipitation_surface": "Precipitation (mm/h)",
}


def figure_frames(
    *,
    half: dict[str, np.ndarray],
    stamps: dict[str, np.ndarray],
    leads: np.ndarray,
    ends: np.ndarray,
) -> tuple[pl.DataFrame, pl.DataFrame, pl.DataFrame]:
    """Return the curve, stamp, and window rows of the national series' first 24 hours.

    Args:
        half: Half-hourly members per variable, shape (half-hours, members, series).
        stamps: Regional members at the stamps per variable, shape (leads, members, series).
        leads: The leads in hours.
        ends: The ends of the half-hours, hours after the run.

    Returns:
        The curve (`variable`, `hour`, `value`), the stamps (`variable`, `hour`, `value`), and the
        windows (`variable`, `start`, `end`, `value`).
    """
    curve, points, windows = [], [], []
    midpoints = ends - 0.25
    keep = midpoints <= HOURS_DRAWN
    within = leads <= HOURS_DRAWN
    for variable, values in half.items():
        curve.append(
            pl.DataFrame(
                {
                    "variable": TITLES[variable],
                    "hour": midpoints[keep],
                    "value": values[keep, :, 0].mean(axis=1),
                }
            )
        )
        if variable not in stamps:
            continue
        mean = stamps[variable][:, :, 0].mean(axis=1)
        if np.isnan(mean[0]):
            windows.append(
                pl.DataFrame(
                    {
                        "variable": TITLES[variable],
                        "start": (leads[1:] - (leads[1] - leads[0]))[within[1:]].astype(float),
                        "end": leads[1:][within[1:]].astype(float),
                        "value": mean[1:][within[1:]],
                    }
                )
            )
        else:
            points.append(
                pl.DataFrame(
                    {
                        "variable": TITLES[variable],
                        "hour": leads[within].astype(float),
                        "value": mean[within],
                    }
                )
            )
    return pl.concat(curve), pl.concat(points), pl.concat(windows)


def chart(
    *, curve: pl.DataFrame, points: pl.DataFrame, windows: pl.DataFrame, init: datetime
) -> alt.VConcatChart:
    """Return the stacked panels, one per variable, with a three-entry key above them.

    Args:
        curve: The curve rows.
        points: The stamp rows.
        windows: The window rows.
        init: The run drawn.

    Returns:
        The chart.
    """
    hour_axis = alt.Axis(values=[0, 6, 12, 18, 24], title="Hours after the run's start (UTC)")
    x_scale = alt.Scale(domain=[0, HOURS_DRAWN], nice=False)
    panels = []
    for title in TITLES.values():
        layers = [
            alt.Chart(
                curve.filter(pl.col("variable") == title),
                mark=alt.MarkDef(type="line", strokeWidth=2),
            )
            .encode(
                x=alt.X("hour:Q", scale=x_scale, axis=hour_axis),
                y=alt.Y("value:Q", title=title, scale=alt.Scale(zero=False)),
                color=alt.Color(
                    "kind:N",
                    scale=alt.Scale(domain=[CURVE_LABEL], range=[ocf.DATA_BLUE]),
                    legend=alt.Legend(title=None, orient="top", symbolType="stroke", labelLimit=0),
                ),
            )
            .transform_calculate(kind=f"'{CURVE_LABEL}'")
        ]
        stamp_rows = points.filter(pl.col("variable") == title)
        if stamp_rows.height:
            layers.append(
                alt.Chart(
                    stamp_rows,
                    mark=alt.MarkDef(type="point", filled=True, size=40, color=ocf.BRAND_ORANGE),
                )
                .encode(
                    x="hour:Q",
                    y="value:Q",
                    shape=alt.Shape(
                        "kind:N",
                        scale=alt.Scale(domain=[STAMP_LABEL], range=["circle"]),
                        legend=alt.Legend(
                            title=None,
                            orient="top",
                            labelLimit=0,
                            symbolFillColor=ocf.BRAND_ORANGE,
                            symbolStrokeColor=ocf.BRAND_ORANGE,
                            symbolSize=40,
                        ),
                    ),
                )
                .transform_calculate(kind=f"'{STAMP_LABEL}'")
            )
        window_rows = windows.filter(pl.col("variable") == title)
        if window_rows.height:
            layers.append(
                alt.Chart(
                    window_rows,
                    mark=alt.MarkDef(type="rule", strokeWidth=3, color=ocf.BRAND_ORANGE),
                )
                .encode(
                    x="start:Q",
                    x2="end:Q",
                    y="value:Q",
                    strokeDash=alt.StrokeDash(
                        "kind:N",
                        scale=alt.Scale(domain=[WINDOW_LABEL], range=[[1, 0]]),
                        legend=alt.Legend(
                            title=None,
                            orient="top",
                            labelLimit=0,
                            symbolType="stroke",
                            symbolStrokeColor=ocf.BRAND_ORANGE,
                            symbolStrokeWidth=3,
                        ),
                    ),
                )
                .transform_calculate(kind=f"'{WINDOW_LABEL}'")
            )
        panels.append(
            alt.layer(*layers).properties(width=charts.CONTENT_WIDTH_PX - 90, height=PANEL_HEIGHT)
        )
    return alt.vconcat(*panels).properties(
        title=alt.TitleParams(
            text=f"How each ENS variable is interpolated in time: France, run of {init:%d %B %Y}",
            subtitle=[
                (
                    "National population-weighted ensemble mean of 51 members; each member is "
                    "interpolated before the mean is taken."
                ),
                (
                    "Temperatures and wind components pass through their stamps; radiation and "
                    "precipitation keep their window means."
                ),
            ],
            anchor="start",
        )
    )


def main() -> None:
    """Draw the figure for one run, by default the newest on disk."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--init", default=None, help="the run, YYYY-MM-DDTHH (default: newest)")
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(
        settings=settings, marker="code_review", smoke=args.smoke, smoke_dir=args.smoke_dir
    )
    paths = source_paths(settings=settings, source_study_dir=args.source_study_dir)
    stores = ens_stores(paths=paths)
    store = next(s for s in stores if s.name.startswith(args.init)) if args.init else stores[-1]
    weights = pl.read_parquet(root / "tables" / "cell_weights.parquet")
    with xr.open_zarr(store, consolidated=False, chunks=None) as dataset:
        shape = (dataset.sizes["latitude"], dataset.sizes["longitude"])
    position = settings.series_ids.index(settings.national_series_id)
    matrix = weight_matrix(settings=settings, weights=weights, shape=shape)[:, [position]]
    leads, stamps = regional_stamps(store=store, settings=settings, matrix=matrix)
    centres = (
        series_centres(settings=settings, weights=weights)
        .filter(pl.col("time_series_id") == position)
        .with_columns(time_series_id=pl.lit(0, dtype=pl.Int64))
    )
    init = store_init(store=store)
    half = interpolate_half_hours(
        leads=leads, regional=stamps, init=init, settings=settings, centres=centres
    )
    curve, points, windows = figure_frames(
        half=half, stamps=stamps, leads=leads, ends=half_hour_ends(settings=settings)
    )
    out = root / "figures"
    out.mkdir(parents=True, exist_ok=True)
    path = out / "ens_interpolation.svg"
    chart(curve=curve, points=points, windows=windows, init=init).save(str(path))
    print(f"Wrote {path}.", flush=True)


if __name__ == "__main__":
    main()
