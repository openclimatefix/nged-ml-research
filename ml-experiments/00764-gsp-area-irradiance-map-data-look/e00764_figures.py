# ruff: noqa: E501
"""Experiment 764 step 10: the figures, as optimised SVG files (CPU, read only).

Reads `fits/main/score.json`, the `main` fits, `checks.json`, the series tables, and the register
table, and writes into `docs/ml-experiments/00764-gsp-area-irradiance-map-data-look/` (or `--out`):

- `contrasts.svg`: the RMSE difference of area mean against single pixel, and of the learned map
  against the area mean, in each stratum and at each GSP, with intervals;
- `rmse_by_model.svg`: each model's RMSE in the sunny strata and over all daylight half-hours;
- `maps_series_28.svg` and `maps_series_27.svg`: the learned weight per pixel (mean over folds),
  the weights per season-year, and the register's operational solar sites, on the region outline;
- `example_days_series_28.svg` and `example_days_series_27.svg`: one sunny day and one broken-cloud
  day with the reading and four models' fitted values;
- `clipping.svg`: the mean residual of the map model by sunshine bin in the primary stratum.

Series 27 and 28 are grid supply points, not generators, so the charts name them and carry dates.
The register is public. No NGED metered generator is marked.

Usage: python e00764_figures.py [--out DIR]
"""

import argparse
import json
import subprocess
from pathlib import Path

import altair as alt
import e00764_common as k
import numpy as np
import polars as pl
from plotting import ocf_theme

WIDTH: int = 680
SERIES_LABEL: dict[int, str] = {28: "Bicker Fen (series 28)", 27: "Walpole (series 27)"}
STRATUM_LABEL: dict[str, str] = {
    "sunny_input": "Sunny by the satellite (primary)",
    "spread": "Broken cloud (pixels disagree)",
    "sunny_era5": "Sunny by ERA5",
    "sunny_pvlive": "Sunny by PV_Live (old definition)",
    "all": "All daylight half-hours",
}
MODEL_LABEL: dict[str, str] = {
    "none": "no sunshine",
    "era5": "ERA5 area mean",
    "pixel": "one pixel",
    "centroid": "centre pixel",
    "area": "satellite area mean",
    "map": "learned map",
    "map_year": "map per season-year",
    "oracle": "PV_Live (after the event)",
}
DOCS: Path = (
    Path(__file__).resolve().parents[2]
    / "docs/ml-experiments/00764-gsp-area-irradiance-map-data-look"
)


def save(*, chart: alt.TopLevelMixin, out: Path, name: str) -> None:
    """Write the chart as SVG, optimise it with svgo, and check its size."""
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}.svg"
    chart.save(path)
    subprocess.run(
        ["npx", "--yes", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(path)],
        check=True,
        capture_output=True,
    )
    size = path.stat().st_size
    if size > 500_000:
        msg = f"{path} is {size:,} bytes, over the 500 KB limit"
        raise ValueError(msg)
    print(f"wrote {path} ({size:,} bytes)", flush=True)


def contrasts(*, score: dict) -> alt.TopLevelMixin:
    """Return the two planned contrasts, per stratum and series."""
    rows = []
    for s, body in score.items():
        for stratum, per in body["strata"].items():
            for key, label in (
                ("area_minus_pixel", "Area mean minus one pixel"),
                ("map_minus_area", "Learned map minus area mean"),
            ):
                c = per["contrasts"][key]
                rows.append(
                    {
                        "series": SERIES_LABEL[int(s)],
                        "stratum": STRATUM_LABEL[stratum],
                        "contrast": label,
                        "point": c["rmse_diff_pct"],
                        "lo": c["rmse_diff_pct_lo"],
                        "hi": c["rmse_diff_pct_hi"],
                    }
                )
    frame = pl.DataFrame(rows)
    order = [STRATUM_LABEL[s] for s in STRATUM_LABEL]
    colour = alt.Color(
        "contrast:N",
        scale=alt.Scale(
            domain=["Area mean minus one pixel", "Learned map minus area mean"],
            range=[ocf_theme.DATA_BLUE, ocf_theme.BRAND_ORANGE],
        ),
        legend=alt.Legend(title=None, orient="top", labelLimit=400, symbolLimit=0),
    )
    panels = []
    for series in SERIES_LABEL.values():
        base = alt.Chart(frame.filter(pl.col("series") == series)).encode(  # ty: ignore[missing-attribute]
            y=alt.Y("stratum:N", sort=order, title=None, axis=alt.Axis(labelLimit=260)),
            yOffset=alt.YOffset("contrast:N"),
            color=colour,
        )
        rule = base.mark_rule(strokeWidth=3, aria=False).encode(  # ty: ignore[missing-attribute]
            x=alt.X(
                "lo:Q", title="RMSE difference (% of the second model's RMSE; below 0 is better)"
            ),
            x2="hi:Q",
        )
        point = base.mark_point(filled=True, size=70, aria=False).encode(x="point:Q")  # ty: ignore[missing-attribute]
        zero = (
            alt.Chart(pl.DataFrame({"x": [0.0]}))  # ty: ignore[missing-attribute]
            .mark_rule(color="#444444", strokeDash=[4, 3], aria=False)
            .encode(x="x:Q")
        )  # ty: ignore[missing-attribute]
        panels.append(
            (zero + rule + point).properties(
                width=WIDTH - 280,
                height=190,
                title=alt.TitleParams(
                    [
                        series,
                        "Dot: held-out estimate. Line: interval from resampling whole months (98.75% for the first two contrasts in every stratum, 95% for the others).",
                    ],
                    anchor="start",
                    fontSize=12,
                    subtitleFontSize=10,
                ),
            )
        )
    return alt.vconcat(*panels).resolve_scale(color="shared")  # ty: ignore[invalid-explicit-return]


def rmse_by_model(*, score: dict) -> alt.TopLevelMixin:
    """Return each model's RMSE in the primary sunny stratum and over all daylight."""
    rows = []
    for s, body in score.items():
        for stratum in ("sunny_input", "all"):
            for m, v in body["strata"][stratum]["models"].items():
                if m in MODEL_LABEL:
                    rows.append(
                        {
                            "series": SERIES_LABEL[int(s)],
                            "stratum": STRATUM_LABEL[stratum],
                            "model": MODEL_LABEL[m],
                            "rmse": v["rmse_mw"],
                        }
                    )
    frame = pl.DataFrame(rows)
    order = list(MODEL_LABEL.values())
    return (
        alt.Chart(frame)  # ty: ignore[missing-attribute]
        .mark_bar(color=ocf_theme.DATA_BLUE, aria=False)
        .encode(
            y=alt.Y("model:N", sort=order, title=None),
            x=alt.X(
                "rmse:Q", title="RMSE of the fitted mean on held-out months (MW; smaller is better)"
            ),
            color=alt.Color(
                "model:N",
                sort=order,
                legend=None,
                scale=alt.Scale(
                    domain=order,
                    range=[
                        ocf_theme.GREY_2,
                        ocf_theme.DATA_SKY,
                        ocf_theme.DATA_BLUE,
                        ocf_theme.DATA_PURPLE,
                        ocf_theme.DATA_GREEN,
                        ocf_theme.BRAND_ORANGE,
                        ocf_theme.DATA_DEEP_TEAL,
                        ocf_theme.DATA_AMBER,
                    ],
                ),
            ),
        )
        .properties(width=(WIDTH - 220) // 2, height=150)
        .facet(row=alt.Row("series:N", title=None), column=alt.Column("stratum:N", title=None))
    )


def outline(*, series: int) -> pl.DataFrame:
    """Return the region polygon's boundary as a line table."""
    polygon = k.region_polygons()[series]
    geoms = list(polygon.geoms) if hasattr(polygon, "geoms") else [polygon]  # ty: ignore[invalid-argument-type, missing-attribute]
    rows = []
    for gi, geom in enumerate(geoms):
        for i, (lon, lat) in enumerate(geom.exterior.coords):
            rows.append({"part": gi, "order": i, "lon": lon, "lat": lat})
    return pl.DataFrame(rows)


def map_panel(
    *,
    series: int,
    lat: np.ndarray,
    lon: np.ndarray,
    weight: np.ndarray,
    title: list[str],
    sites: pl.DataFrame | None,
) -> alt.TopLevelMixin:
    """Return one map panel: pixels shaded by weight, the region outline, and optional sites."""
    pix = pl.DataFrame(
        {
            "lat": lat,
            "lon": lon,
            "w": weight,
            "lat0": lat - 0.025,
            "lat1": lat + 0.025,
            "lon0": lon - 0.025,
            "lon1": lon + 0.025,
        }
    )
    xscale = alt.Scale(zero=False, domain=[float(lon.min() - 0.05), float(lon.max() + 0.05)])
    yscale = alt.Scale(zero=False, domain=[float(lat.min() - 0.05), float(lat.max() + 0.05)])
    rect = (
        alt.Chart(pix)  # ty: ignore[missing-attribute]
        .mark_rect(aria=False)
        .encode(
            x=alt.X("lon0:Q", scale=xscale, title="Longitude (degrees east)"),
            x2="lon1:Q",
            y=alt.Y("lat0:Q", scale=yscale, title="Latitude (degrees north)"),
            y2="lat1:Q",
            color=alt.Color(
                "w:Q",
                scale=alt.Scale(scheme="oranges", domain=[0, max(float(weight.max()), 1e-9)]),
                legend=alt.Legend(title="Weight (MW per kW/m2)", orient="right"),
            ),
        )
    )
    line = (
        alt.Chart(outline(series=series))  # ty: ignore[missing-attribute]
        .mark_line(color="#222222", strokeWidth=1.5, aria=False)
        .encode(x="lon:Q", y="lat:Q", order="order:Q", detail="part:N")
    )  # ty: ignore[missing-attribute]
    layers = rect + line
    if sites is not None and sites.height:
        layers = layers + alt.Chart(sites).mark_circle(
            color=ocf_theme.DATA_BLUE, opacity=0.8, aria=False
        ).encode(  # ty: ignore[missing-attribute]
            x="lon:Q",
            y="lat:Q",
            size=alt.Size(
                "mw:Q",
                scale=alt.Scale(range=[40, 400]),
                legend=alt.Legend(title="Register site (MW)", orient="right"),
            ),
        )
    return layers.properties(
        width=WIDTH - 220,
        height=230,
        title=alt.TitleParams(title, anchor="start", fontSize=12, subtitleFontSize=10),
    )


def maps(*, series: int) -> alt.TopLevelMixin:
    """Return the map figure of one series."""
    d = np.load(k.DATA_DIR / "fits" / "main" / f"series_{series}.npz")
    meta = json.loads((k.DATA_DIR / "fits" / "main" / f"series_{series}.json").read_text())
    z = np.load(k.DATA_DIR / "tables" / f"series_{series}.npz")
    repd = np.load(k.DATA_DIR / "repd" / f"series_{series}.npz")
    n_in, n_e = meta["n_inside"], len(meta["epochs"])
    folds = sorted({int(n.rsplit("_", 1)[1]) for n in d.files if n.startswith("w_map_year_")})
    mean_map = np.mean([d[f"w_map_{g}"] for g in folds], axis=0)
    by_year = np.mean(
        [d[f"w_map_year_{g}"][: n_e * n_in].reshape(n_e, n_in) for g in folds], axis=0
    )
    lat, lon = z["pixel_lat"], z["pixel_lon"]
    sites = pl.DataFrame({"lat": repd["site_lat"], "lon": repd["site_lon"], "mw": repd["site_mw"]})
    panels = [
        map_panel(
            series=series,
            lat=lat,
            lon=lon,
            weight=mean_map,
            sites=sites,
            title=[
                f"{SERIES_LABEL[series]}: learned weight per satellite pixel, mean of 12 held-out-month fits",
                "Blue circles: operational solar sites in the public planning register, sized by MW. Black line: the NESO region.",
            ],
        )
    ]
    for i, e in enumerate(meta["epochs"]):
        panels.append(
            map_panel(
                series=series,
                lat=lat,
                lon=lon,
                weight=by_year[i],
                sites=None,
                title=[
                    f"Weights fitted on the season-year ending October {e}",
                    "Each panel has its own colour scale, from 0 to its largest weight.",
                ],
            )
        )
    return alt.vconcat(*panels).resolve_scale(color="independent", size="independent")  # ty: ignore[invalid-argument-type, invalid-explicit-return]


def example_days(*, series: int) -> alt.TopLevelMixin:
    """Return a sunny day and a broken-cloud day with the reading and four models."""
    d = np.load(k.DATA_DIR / "fits" / "main" / f"series_{series}.npz")
    z = np.load(k.DATA_DIR / "tables" / f"series_{series}.npz")
    pos = np.searchsorted(z["time_end"], d["time_end"])
    day = (d["time_end"] - np.timedelta64(1, "m")).astype("datetime64[D]")
    elev = z["elevation"][pos]
    kc = z["kclear"][pos]
    cut = np.quantile(kc[(elev > 10) & np.isfinite(kc)], 0.9)
    spread = z["spread"][pos]
    area = z["sis_area"][pos]
    high = (elev > 10) & (area >= 100)
    scut = np.quantile(spread[high], 0.9)
    days = np.unique(day)
    n_sunny = {x: int(((day == x) & (elev > 10) & (kc >= cut)).sum()) for x in days}
    n_spread = {x: int(((day == x) & high & (spread >= scut)).sum()) for x in days}
    picks = {
        "Sunny day": max(n_sunny, key=n_sunny.get),  # ty: ignore[no-matching-overload]
        "Broken-cloud day": max(n_spread, key=n_spread.get),  # ty: ignore[no-matching-overload]
    }
    frames = []
    for label, x in picks.items():
        sel = day == x
        hours = ((d["time_end"][sel] - x) / np.timedelta64(30, "m")).astype(float) / 2.0
        for name, vals in (
            ("Reading", d["y"][sel]),
            ("One pixel", d["pred_pixel"][sel]),
            ("Satellite area mean", d["pred_area"][sel]),
            ("Learned map", d["pred_map"][sel]),
            ("PV_Live (after the event)", d["pred_oracle"][sel]),
        ):
            frames.append(
                pl.DataFrame({"panel": f"{label}, {x}", "hour": hours, "series": name, "mw": vals})
            )
    frame = pl.concat(frames)
    order = [
        "Reading",
        "One pixel",
        "Satellite area mean",
        "Learned map",
        "PV_Live (after the event)",
    ]
    panels = []
    for panel in frame["panel"].unique(maintain_order=True):
        sub = frame.filter(pl.col("panel") == panel)
        lo, hi = float(sub["hour"].min()), float(sub["hour"].max())  # ty: ignore[invalid-argument-type]
        panels.append(
            alt.Chart(sub)  # ty: ignore[missing-attribute]
            .mark_line(clip=True, aria=False)
            .encode(
                x=alt.X(
                    "hour:Q",
                    scale=alt.Scale(domain=[np.floor(lo), np.ceil(hi)]),
                    axis=alt.Axis(values=list(range(4, 21, 4))),
                    title="Hour of day (UTC, end of half-hour; daylight only)",
                ),
                y=alt.Y(
                    "mw:Q", title="Power (MW; negative is export)", scale=alt.Scale(zero=False)
                ),
                color=alt.Color(
                    "series:N",
                    sort=order,
                    scale=alt.Scale(
                        domain=order,
                        range=[
                            "#222222",
                            ocf_theme.DATA_SKY,
                            ocf_theme.DATA_BLUE,
                            ocf_theme.BRAND_ORANGE,
                            ocf_theme.DATA_GREEN,
                        ],
                    ),
                    legend=alt.Legend(title=None, orient="top"),
                ),
                strokeWidth=alt.condition(
                    alt.datum.series == "Reading", alt.value(2.5), alt.value(1.5)
                ),
            )
            .properties(
                width=WIDTH - 90,
                height=170,
                title=alt.TitleParams(
                    [
                        f"{SERIES_LABEL[series]}: {panel}",
                        "Fitted values are from the model fitted without that month.",
                    ],
                    anchor="start",
                    fontSize=12,
                    subtitleFontSize=10,
                ),
            )
        )
    return alt.vconcat(*panels).resolve_scale(color="shared")  # ty: ignore[invalid-explicit-return]


def clipping(*, score: dict) -> alt.TopLevelMixin:
    """Return the mean residual of the map model by sunshine bin in the primary stratum."""
    rows = []
    for s, body in score.items():
        for i, c in enumerate(body["clipping"]):
            rows.append(
                {
                    "series": SERIES_LABEL[int(s)],
                    "bin": f"{c['sis_lo']:.0f} to {c['sis_hi']:.0f}",
                    "i": i,
                    "residual": c["mean_residual_mw"],
                }
            )
    frame = pl.DataFrame(rows)
    return (
        alt.Chart(frame)  # ty: ignore[missing-attribute]
        .mark_bar(aria=False)
        .encode(
            x=alt.X(
                "bin:N",
                sort=alt.EncodingSortField("i"),
                title="Region-mean sunshine in the sunny stratum (W per square metre; quintiles)",
            ),
            y=alt.Y("residual:Q", title="Mean fitted minus reading (MW)"),
            color=alt.Color(
                "series:N",
                scale=alt.Scale(range=[ocf_theme.DATA_BLUE, ocf_theme.BRAND_ORANGE]),
                legend=alt.Legend(title=None, orient="top"),
            ),
            xOffset="series:N",
        )
        .properties(
            width=WIDTH - 100,
            height=200,
            title=alt.TitleParams(
                [
                    "Learned map model: residual by sunshine level",
                    "Above 0: the model predicts less export than was read. A residual that moves with sunshine means the straight-line sunshine term does not fit.",
                ],
                anchor="start",
                fontSize=12,
                subtitleFontSize=10,
            ),
        )
    )


def main() -> None:
    """Draw every figure."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=DOCS)
    args = parser.parse_args()
    score = json.loads((k.DATA_DIR / "fits" / "main" / "score.json").read_text())
    save(chart=contrasts(score=score), out=args.out, name="contrasts")
    save(chart=rmse_by_model(score=score), out=args.out, name="rmse_by_model")
    save(chart=clipping(score=score), out=args.out, name="clipping")
    for series in k.SERIES:
        save(chart=maps(series=series), out=args.out, name=f"maps_series_{series}")
        save(chart=example_days(series=series), out=args.out, name=f"example_days_series_{series}")


if __name__ == "__main__":
    main()
