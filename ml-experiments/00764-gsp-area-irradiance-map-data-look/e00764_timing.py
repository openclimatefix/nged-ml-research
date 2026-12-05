"""Experiment 764 step 4: choose the SARAH-3 half-hour timing rule on months before 2025-10 (CPU).

The rule of experiment 744 labels a snapshot stamped t as the half-hour ending t + 30 minutes
(shift 0 in the printout). Shifts of -2 to +2 half-hours move that label. Each shift is scored by
the correlation of the region-mean SARAH-3 series with PV_Live's generation at the same half-hour
(daylight, valid times from 2024-01-01 to 2025-09-30), and by the correlation of hourly means with
CAMS at the two grid points nearest the regions (hourly CAMS, 2025-01-01 to 2025-09-30). Writes
`timing.json` and prints the winner.
"""

import json

import e00764_common as k
import numpy as np
import polars as pl
from studies.sources import CAMS_PUBLIC_POINTS_DIR

SHIFTS: tuple[int, ...] = (-2, -1, 0, 1, 2)
CUTOFF = np.datetime64("2025-10-01T00:00:00")


def main() -> None:
    """Score every shift and write the result."""
    out: dict = {"pvlive_correlation": {}, "cams_hourly_correlation": {}}
    for series in k.SERIES:
        z = np.load(k.DATA_DIR / "tables" / f"series_{series}.npz")
        t = z["time_end"]
        area = z["sis_area"]
        pv = z["pvlive_mw"]
        keep = (t < CUTOFF) & (z["elevation"] > 10) & np.isfinite(pv)
        for shift in SHIFTS:
            shifted = np.roll(area, -shift)  # value at index i is the label i + shift
            ok = keep & np.isfinite(shifted)
            r = float(np.corrcoef(shifted[ok], pv[ok])[0, 1])
            out["pvlive_correlation"].setdefault(str(series), {})[str(shift)] = r
    z = np.load(k.DATA_DIR / "pixels" / "sis.npz")
    t = z["time_end"]
    cams = pl.read_parquet(CAMS_PUBLIC_POINTS_DIR / "cams_public_points.parquet")
    for shift in SHIFTS:
        rs = []
        for name, (la, lo) in k.CAMS_CHECK_POINTS.items():
            j = int(np.argmin((z["lat"] - la) ** 2 + (z["lon"] - lo) ** 2))
            v = np.roll(z["sis"][:, j], -shift)
            frame = pl.DataFrame({"time": t.astype("datetime64[us]"), "s": v}).with_columns(
                pl.col("time").dt.replace_time_zone("UTC")
            )
            hourly = (
                frame.group_by_dynamic(
                    "time", every="1h", closed="right", label="right", period="1h"
                )
                .agg(pl.col("s").mean(), pl.col("s").len().alias("n"))
                .filter(pl.col("n") == 2, pl.col("s").is_not_nan())
            )
            c = cams.filter(pl.col("point_id") == name).select(
                "time", "ghi_w_m2", "clear_sky_ghi_w_m2"
            )
            both = (
                hourly.join(c, on="time")
                .filter(pl.col("clear_sky_ghi_w_m2") > 50, pl.col("time").dt.year() == 2025)
                .filter(pl.col("time").dt.month() <= 9)
            )
            rs.append(float(np.corrcoef(both["s"], both["ghi_w_m2"])[0, 1]))
        out["cams_hourly_correlation"][str(shift)] = rs
    best_pv = {s: max(v, key=v.get) for s, v in out["pvlive_correlation"].items()}
    best_cams = max(
        out["cams_hourly_correlation"], key=lambda s: np.mean(out["cams_hourly_correlation"][s])
    )
    out["best_pvlive_shift"] = best_pv
    out["best_cams_shift"] = best_cams
    (k.DATA_DIR / "timing.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
