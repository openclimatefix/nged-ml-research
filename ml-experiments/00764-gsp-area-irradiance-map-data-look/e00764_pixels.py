"""Experiment 764 step 1: cut each region's SARAH-3 pixels out of the daily files (CPU).

For every pixel of the 0.05-degree grid inside either region's bounding box plus a margin, and the
pixels nearest the GSP map points and the CAMS check points, this writes
`<DATA_DIR>/pixels/sis.npz` with: `time_end` (half-hour end labels as `datetime64[us]`, the snapshot
stamp plus 30 minutes), `lat` and `lon` (pixel centres), `sis` (float32, `[time, pixel]`, NaN for
void slots and the fill value), and `inside_27` and `inside_28` (pixel centre inside the region).

Usage: python e00764_pixels.py [--workers 4]
"""

import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timedelta
from pathlib import Path

import e00764_common as k
import h5py
import numpy as np

EPOCH: datetime = datetime(1983, 1, 1)  # noqa: DTZ001


def pixel_grid(*, lat: np.ndarray, lon: np.ndarray) -> tuple[np.ndarray, np.ndarray, dict]:
    """Return the chosen pixels' grid indices and region membership.

    Args:
        lat: The file's pixel-centre latitudes.
        lon: The file's pixel-centre longitudes.

    Returns:
        Row indices, column indices, and a mapping from name to a boolean array over the pixels.
    """
    polygons = k.region_polygons()
    chosen: set[tuple[int, int]] = set()
    for polygon in polygons.values():
        w, s, e, n = polygon.bounds  # ty: ignore[unresolved-attribute]
        rows = np.where((lat >= s - k.BBOX_MARGIN_DEG) & (lat <= n + k.BBOX_MARGIN_DEG))[0]
        cols = np.where((lon >= w - k.BBOX_MARGIN_DEG) & (lon <= e + k.BBOX_MARGIN_DEG))[0]
        chosen |= {(int(r), int(c)) for r in rows for c in cols}
    extra = list(k.map_points().values()) + list(k.CAMS_CHECK_POINTS.values())
    for la, lo in extra:
        chosen.add((int(np.argmin(np.abs(lat - la))), int(np.argmin(np.abs(lon - lo)))))
    ordered = sorted(chosen)
    rows = np.array([r for r, _ in ordered])
    cols = np.array([c for _, c in ordered])
    inside = {
        f"inside_{series}": np.array(
            [
                k.contains(polygon=polygons[series], lat=float(lat[r]), lon=float(lon[c]))
                for r, c in ordered
            ]
        )
        for series in k.SERIES
    }
    return rows, cols, inside


def read_day(args: tuple[Path, np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
    """Return one day's half-hour end labels and pixel values.

    Args:
        args: The file, the row indices, and the column indices.

    Returns:
        The end labels (`datetime64[us]`) and the values `[48, pixel]` with NaN for bad slots.
    """
    path, rows, cols = args
    with h5py.File(path, "r") as handle:
        sis = handle["SIS"][:][:, rows, cols].astype(np.float32)
        status = handle["record_status"][:]
        hours = handle["time"][:]
    sis[sis == k.SARAH_FILL] = np.nan
    sis[status != 0, :] = np.nan
    stamps = np.array(
        [np.datetime64(EPOCH + timedelta(hours=float(h)), "us") for h in hours],
        dtype="datetime64[us]",
    )
    return stamps + k.SLOT_TO_END, sis


def main() -> None:
    """Cut the pixels of every daily file and write the table."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=0)
    args = parser.parse_args()
    files = sorted(k.SARAH_SIS_DIR.glob("SISin*.nc"))
    if args.limit:
        files = files[: args.limit]
    with h5py.File(files[0], "r") as handle:
        lat = handle["lat"][:].astype(np.float64)
        lon = handle["lon"][:].astype(np.float64)
    rows, cols, inside = pixel_grid(lat=lat, lon=lon)
    print(
        f"{len(rows)} pixels; inside: { {n: int(v.sum()) for n, v in inside.items()} }", flush=True
    )
    jobs = [(f, rows, cols) for f in files]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        days = list(pool.map(read_day, jobs, chunksize=8))
    time_end = np.concatenate([d[0] for d in days])
    sis = np.concatenate([d[1] for d in days])
    out = k.DATA_DIR / "pixels"
    out.mkdir(parents=True, exist_ok=True)
    target = out / "sis.npz"
    np.savez_compressed(
        out / "sis.tmp.npz", time_end=time_end, lat=lat[rows], lon=lon[cols], sis=sis, **inside
    )
    (out / "sis.tmp.npz").rename(target)
    print(f"wrote {target}: {sis.shape}, NaN share {np.isnan(sis).mean():.4f}", flush=True)


if __name__ == "__main__":
    main()
