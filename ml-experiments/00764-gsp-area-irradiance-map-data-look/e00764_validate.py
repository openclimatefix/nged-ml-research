"""Experiment 764 step 2: validate the pixel table and compare SARAH-3 with CAMS (CPU).

Checks: shape and regular half-hour grid, share of NaN, night-time and above-ceiling values, and
the correlation and mean difference of SARAH-3 against the CAMS hourly values at the two
`CAMS_public_points` grid points nearest the regions (the half-hours ending at H - 30 minutes and
at H are averaged to the hour ending at H, as the SARAH-3 README says). Writes `validation.json`.
"""

import json

import e00764_common as k
import numpy as np
import polars as pl
from studies.sources import CAMS_PUBLIC_POINTS_DIR


def main() -> None:
    """Run the checks and print and store the results."""
    z = np.load(k.DATA_DIR / "pixels" / "sis.npz")
    t = z["time_end"]
    sis = z["sis"]
    steps = np.unique(np.diff(t))
    out: dict = {
        "shape": list(sis.shape),
        "steps_minutes": [int(s / np.timedelta64(1, "m")) for s in steps],
        "first": str(t[0]),
        "last": str(t[-1]),
        "nan_share": float(np.isnan(sis).mean()),
        "max_w_m2": float(np.nanmax(sis)),
        "min_w_m2": float(np.nanmin(sis)),
    }
    hour = (t.astype("datetime64[h]").astype(np.int64) % 24).astype(int)
    out["mean_w_m2_at_00_utc_hour"] = float(np.nanmean(sis[hour == 0]))
    out["nan_share_per_pixel_max"] = float(np.isnan(sis).mean(axis=0).max())
    cams = pl.read_parquet(CAMS_PUBLIC_POINTS_DIR / "cams_public_points.parquet")
    frame = pl.DataFrame({"time": t.astype("datetime64[us]")}).with_columns(
        pl.col("time").dt.replace_time_zone("UTC")
    )
    result = {}
    for name, (la, lo) in k.CAMS_CHECK_POINTS.items():
        j = int(np.argmin((z["lat"] - la) ** 2 + (z["lon"] - lo) ** 2))
        sar = frame.with_columns(pl.Series("s", sis[:, j]))
        hourly = (
            sar.sort("time")
            .group_by_dynamic("time", every="1h", closed="right", label="right", period="1h")
            .agg(pl.col("s").mean(), pl.col("s").len().alias("n"))
            .filter(pl.col("n") == 2)
        )
        c = cams.filter(pl.col("point_id") == name).select("time", "ghi_w_m2", "clear_sky_ghi_w_m2")
        both = (
            hourly.join(c, on="time")
            .filter(pl.col("s").is_not_nan())
            .drop_nulls()
            .filter(pl.col("clear_sky_ghi_w_m2") > 50)
        )
        r = float(np.corrcoef(both["s"], both["ghi_w_m2"])[0, 1])
        result[name] = {
            "pixel_lat": float(z["lat"][j]),
            "pixel_lon": float(z["lon"][j]),
            "hours": both.height,
            "correlation": r,
            "mean_sarah_minus_cams_w_m2": float((both["s"] - both["ghi_w_m2"]).mean()),  # ty: ignore[invalid-argument-type]
            "rmse_w_m2": float(((both["s"] - both["ghi_w_m2"]) ** 2).mean() ** 0.5),  # ty: ignore[unsupported-operator]
        }
    out["cams_check"] = result
    (k.DATA_DIR / "validation.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
