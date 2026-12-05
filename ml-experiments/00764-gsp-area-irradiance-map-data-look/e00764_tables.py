# ruff: noqa: E501
"""Experiment 764 step 3: build each series' half-hourly analysis table (CPU).

Writes `<DATA_DIR>/tables/series_<s>.npz` holding, on the half-hour end labels `time_end` of the
SARAH-3 table (2021-01-01 00:30 to 2026-09-22 00:00 UTC):

- `power` (MW, NaN where experiment 740's cleaned reading is missing), `pvlive_mw` (PV_Live's GSP
  generation, NaN where missing), `pv_capacity` (PV_Live's capacity in MWp);
- `era5_sw`, `era5_temp`, `era5_wind` (the region means of experiment 749's ERA5 tables);
- `elevation` (degrees, at the half-hour midpoint at the GSP's map point), `sis_pixels`
  (`[time, pixel]`, W/m2 for the pixels inside the region), `pixel_lat`, `pixel_lon`,
  `nearest` (the column of the pixel nearest the map point), `sis_area` (mean over the pixels);
- `kclear` (region-mean SARAH-3 over its half-hour-of-year envelope, NaN where undefined).

The envelope is the 98th percentile of the region mean over the same half-hour of the day within 15
days of the same day of the year, over all years.

Usage: python e00764_tables.py
"""

import e00764_common as k
import numpy as np
import polars as pl
from pvlib import solarposition

ENVELOPE_QUANTILE: float = 0.98
ENVELOPE_HALF_WINDOW_DAYS: int = 15
MIN_ENVELOPE_W_M2: float = 20.0
ERA5_SITE: dict[int, str] = {28: "D1", 27: "D6"}


def envelope_index(*, sis_area: np.ndarray, time_end: np.ndarray) -> np.ndarray:
    """Return the half-hour-of-year envelope of the region mean at every time.

    Args:
        sis_area: Region-mean SARAH-3 per half-hour (NaN where void).
        time_end: Half-hour end labels.

    Returns:
        The 98th percentile of `sis_area` at the same half-hour of the day within the window of
        days around the same day of the year, over all years; NaN where fewer than 30 values exist.
    """
    day = time_end.astype("datetime64[D]")
    doy = (day - day.astype("datetime64[Y]")).astype(int)
    slot = ((time_end - day) / np.timedelta64(30, "m")).astype(int)
    out = np.full(sis_area.shape, np.nan)
    for s in range(1, 49):
        rows = np.where(slot == (s % 48))[0] if s == 48 else np.where(slot == s)[0]
        d = doy[rows]
        v = sis_area[rows]
        for target in range(366):
            diff = np.abs(d - target)
            diff = np.minimum(diff, 366 - diff)
            sel = (diff <= ENVELOPE_HALF_WINDOW_DAYS) & np.isfinite(v)
            if sel.sum() >= 30:
                out[rows[d == target]] = np.quantile(v[sel], ENVELOPE_QUANTILE)
    return out


def main() -> None:
    """Write one table per series."""
    z = np.load(k.DATA_DIR / "pixels" / "sis.npz")
    time_end = z["time_end"]
    grid = pl.DataFrame({"t": time_end}).with_columns(pl.col("t").dt.replace_time_zone("UTC"))
    observed = pl.read_parquet(k.E740_OBSERVED, columns=["time_series_id", "valid_time", "power"])
    pv = pl.read_parquet(k.PVLIVE)
    points = k.map_points()
    polygons = k.region_polygons()
    out_dir = k.DATA_DIR / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    for series in k.SERIES:
        cols = np.where(z[f"inside_{series}"])[0]
        sis = z["sis"][:, cols]
        lat0, lon0 = points[series]
        coslat = float(np.cos(np.radians(lat0)))
        nearest = int(
            np.argmin((z["lat"][cols] - lat0) ** 2 + ((z["lon"][cols] - lon0) * coslat) ** 2)
        )
        polygon = polygons[series]
        centre = polygon.centroid  # ty: ignore[unresolved-attribute]
        centroid = int(
            np.argmin(
                (z["lat"][cols] - centre.y) ** 2 + ((z["lon"][cols] - centre.x) * coslat) ** 2
            )
        )
        near = polygon.buffer(k.RING_DEG)  # ty: ignore[unresolved-attribute]
        ring_cols = np.array(
            [
                j
                for j in range(len(z["lat"]))
                if not z[f"inside_{series}"][j]
                and k.contains(polygon=near, lat=float(z["lat"][j]), lon=float(z["lon"][j]))
            ]
        )
        area = np.nanmean(sis, axis=1)
        spread = np.nanstd(sis, axis=1) / np.maximum(area, 1.0)
        own = (
            observed.filter(pl.col("time_series_id") == series)
            .select(pl.col("valid_time").alias("t"), "power")
            .unique(subset="t", keep="first", maintain_order=True)
        )
        pvl = (
            pv.filter(pl.col("gsp_id") == k.PVLIVE_GSP_OF_SERIES[series])
            .select(
                pl.col("datetime_gmt").alias("t"),
                pl.col("generation_mw").alias("pvlive_mw"),
                pl.col("capacity_mwp").alias("pv_capacity"),
            )
            .unique(subset="t", keep="first", maintain_order=True)
        )
        era = (
            pl.read_parquet(
                k.E749_DIR / "inputs" / "era5" / "area" / f"{ERA5_SITE[series]}.parquet"
            )
            .select(
                pl.from_epoch("valid_us", time_unit="us").dt.replace_time_zone("UTC").alias("t"),
                pl.col("shortwave").alias("era5_sw"),
                pl.col("temperature_2m").alias("era5_temp"),
                pl.col("wind_speed_10m").alias("era5_wind"),
            )
            .unique(subset="t", keep="first", maintain_order=True)
        )
        joined = (
            grid.join(own, on="t", how="left")
            .join(pvl, on="t", how="left")
            .join(era, on="t", how="left")
        )
        if joined.height != len(time_end):
            msg = "a join changed the number of half-hours"
            raise ValueError(msg)
        mid = (time_end - np.timedelta64(15, "m")).astype("datetime64[ns]")
        import pandas as pd  # noqa: TID251 (pvlib takes a pandas index)

        elevation = solarposition.get_solarposition(pd.DatetimeIndex(mid, tz="UTC"), lat0, lon0)[
            "elevation"
        ].to_numpy()
        envelope = envelope_index(sis_area=area, time_end=time_end)
        kclear = np.where(envelope > MIN_ENVELOPE_W_M2, area / envelope, np.nan)
        era5_env = envelope_index(
            sis_area=joined["era5_sw"].to_numpy().astype(np.float64), time_end=time_end
        )
        era5_sw = joined["era5_sw"].to_numpy().astype(np.float64)
        era5_kclear = np.where(era5_env > MIN_ENVELOPE_W_M2, era5_sw / era5_env, np.nan)
        np.savez_compressed(
            out_dir / f"series_{series}.npz",
            time_end=time_end,
            power=joined["power"].to_numpy().astype(np.float64),
            pvlive_mw=joined["pvlive_mw"].to_numpy().astype(np.float64),
            pv_capacity=joined["pv_capacity"].to_numpy().astype(np.float64),
            era5_sw=joined["era5_sw"].to_numpy().astype(np.float64),
            era5_temp=joined["era5_temp"].to_numpy().astype(np.float64),
            era5_wind=joined["era5_wind"].to_numpy().astype(np.float64),
            elevation=elevation,
            sis_pixels=sis.astype(np.float32),
            pixel_lat=z["lat"][cols],
            pixel_lon=z["lon"][cols],
            nearest=nearest,
            sis_area=area,
            kclear=kclear,
            envelope=envelope,
            centroid=centroid,
            spread=spread,
            sis_ring=z["sis"][:, ring_cols].astype(np.float32),
            ring_lat=z["lat"][ring_cols],
            ring_lon=z["lon"][ring_cols],
            era5_kclear=era5_kclear,
        )
        day = elevation > 10
        print(
            f"series {series}: {len(cols)} pixels; power rows {int(np.isfinite(joined['power'].to_numpy()).sum())}; "
            f"PV_Live rows {int(np.isfinite(joined['pvlive_mw'].to_numpy()).sum())}; "
            f"ERA5 rows {int(np.isfinite(joined['era5_sw'].to_numpy()).sum())}; "
            f"daylight (elev>10) {int(day.sum())}, with kclear {int((day & np.isfinite(kclear)).sum())}",
            flush=True,
        )


if __name__ == "__main__":
    main()
