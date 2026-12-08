# ruff: noqa: E501
"""Experiment 764 step 7: the Renewable Energy Planning Database's operational solar capacity per pixel.

Reads the public register fetched by `studies/solar_bmu_census` (`repd_register.json`), keeps the
sites with technology "Solar Photovoltaics" and development status "Operational", converts the
British National Grid coordinates to latitude and longitude, and assigns each site to the nearest
pixel of each series' table. Writes `<DATA_DIR>/repd/series_<s>.npz` with `capacity_mw` per inside
pixel and per ring pixel, and `site_lat`, `site_lon`, `site_mw` for the sites inside the region.
No site is named.
"""

import csv
import io
import json

import e00764_common as k
import numpy as np
from pyproj import Transformer
from studies.sources import REPO_DATA_DIR

REGISTER = REPO_DATA_DIR / "studies/per_study/solar_bmu_census/inputs/raw/repd_register.json"


def main() -> None:
    """Build the capacity-per-pixel tables."""
    rows = list(csv.DictReader(io.StringIO(json.loads(REGISTER.read_text())["body"])))
    solar = [
        r
        for r in rows
        if r["Technology Type"] == "Solar Photovoltaics"
        and r["Development Status (short)"] == "Operational"
        and r["X-coordinate"].strip()
        and r["Installed Capacity (MWelec)"].strip()
    ]
    transformer = Transformer.from_crs(27700, 4326, always_xy=True)
    x = np.array([float(r["X-coordinate"]) for r in solar])
    y = np.array([float(r["Y-coordinate"]) for r in solar])
    mw = np.array([float(r["Installed Capacity (MWelec)"].replace(",", "")) for r in solar])
    lon, lat = transformer.transform(x, y)
    polygons = k.region_polygons()
    out_dir = k.DATA_DIR / "repd"
    out_dir.mkdir(parents=True, exist_ok=True)
    for series in k.SERIES:
        z = np.load(k.DATA_DIR / "tables" / f"series_{series}.npz")
        pix_lat = np.concatenate([z["pixel_lat"], z["ring_lat"]])
        pix_lon = np.concatenate([z["pixel_lon"], z["ring_lon"]])
        # Both coordinate lists hold the pixel centres in the order of the sunshine columns.
        inside = np.array(
            [
                k.contains(polygon=polygons[series], lat=float(a), lon=float(b))
                for a, b in zip(lat, lon, strict=True)
            ]
        )
        near = np.array(
            [
                k.contains(polygon=polygons[series].buffer(k.RING_DEG), lat=float(a), lon=float(b))  # ty: ignore[unresolved-attribute]
                for a, b in zip(lat, lon, strict=True)
            ]
        )
        cap = np.zeros(len(pix_lat))
        for a, b, m in zip(lat[near], lon[near], mw[near], strict=True):
            j = int(np.argmin((pix_lat - a) ** 2 + (pix_lon - b) ** 2))
            if abs(pix_lat[j] - a) <= 0.03 and abs(pix_lon[j] - b) <= 0.03:
                cap[j] += m
        np.savez_compressed(
            out_dir / f"series_{series}.npz",
            capacity_mw=cap,
            site_lat=lat[inside],
            site_lon=lon[inside],
            site_mw=mw[inside],
        )
        print(
            f"series {series}: {int(inside.sum())} operational solar sites inside the region, "
            f"{mw[inside].sum():.0f} MW; {int(near.sum())} within the ring; "
            f"capacity assigned to {int((cap > 0).sum())} pixels",
            flush=True,
        )


if __name__ == "__main__":
    main()
