# ruff: noqa: E501
"""Experiment 752: the pre-fit diagnostic of the analysis proxy against ERA5 (CPU only).

README. For each calendar month it reports, over 2020-10-16 to 2024-03-31 and every Primary:

- the bias of the analysis-proxy temperature against ERA5 (proxy minus ERA5), its standard deviation,
  and how many half-hours both sources hold;
- the mean anomaly against the frozen climatology `C` of each source (`t_anom` for ERA5 and for the
  proxy);
- the second climatology `C_proxy` (the mean proxy temperature by Primary, month, and half-hour over
  the same window) minus `C`, averaged over the 48 half-hours and the Primaries.

The proxy at a half-hour is the freshest earlier run's ensemble mean at its first-day lead, as
`e00752_features.proxy_history` builds it. The report goes to the manager before any fit. The plan
keeps `C` for every stage; this diagnostic decides nothing except whether the manager asks for a change.

Writes `work/checks/proxy_diagnostic.csv` and prints the table. Usage: `python e00752_proxy_diag.py`.
"""

from datetime import UTC, datetime

import e00752_features as f
import numpy as np
import polars as pl

FIRST: datetime = datetime(2020, 10, 16, tzinfo=UTC)
LAST: datetime = datetime(2024, 3, 31, 23, 30, tzinfo=UTC)


def main() -> None:
    """Compute and print the monthly table."""
    folder = f.table_dir()
    origins, temp = np.load(folder / "runs_origins.npy"), np.load(folder / "runs_temp.npy")
    era5 = f.load_era5()
    table = f.load_climatology()
    clim = f.climatology_on_grid(table=table)
    proxy = f.proxy_history(origins=origins, temp=temp)
    cal = f.calendar()
    lo = int((FIRST - f.GRID_START).total_seconds() // 1800)
    hi = int((LAST - f.GRID_START).total_seconds() // 1800)
    sl = slice(lo, hi + 1)
    both = np.isfinite(proxy[:, sl]) & np.isfinite(era5[:, sl])
    diff = np.where(both, proxy[:, sl] - era5[:, sl], np.nan)
    month = cal.month[sl]
    half = cal.half_hour[sl]
    rows = []
    c_proxy_minus_c = {}
    for m in range(1, 13):
        sel = month == m
        d = diff[:, sel]
        a_e = np.where(both[:, sel], era5[:, sl][:, sel] - clim[:, sl][:, sel], np.nan)
        a_p = np.where(both[:, sel], proxy[:, sl][:, sel] - clim[:, sl][:, sel], np.nan)
        # second climatology by half-hour within the month, over half-hours where the proxy exists
        cells = []
        for h in range(f.STEPS_PER_DAY):
            v = np.where(
                both[:, sel][:, half[sel] == h], proxy[:, sl][:, sel][:, half[sel] == h], np.nan
            )
            cells.append(np.nanmean(v, axis=1))
        c_proxy = np.stack(cells, axis=1)
        c_proxy_minus_c[m] = float(np.nanmean(c_proxy - table[:, m - 1, :]))
        rows.append(
            {
                "month": m,
                "half_hours_per_primary": int(both[0, sel].sum()),
                "bias_proxy_minus_era5_k": float(np.nanmean(d)),
                "sd_of_difference_k": float(np.nanstd(d)),
                "mean_anomaly_era5_k": float(np.nanmean(a_e)),
                "mean_anomaly_proxy_k": float(np.nanmean(a_p)),
                "c_proxy_minus_c_k": c_proxy_minus_c[m],
            }
        )
    frame = pl.DataFrame(rows)
    by_primary = pl.DataFrame(
        {
            "primary": list(range(era5.shape[0])),
            "bias_k": [float(np.nanmean(diff[k])) for k in range(era5.shape[0])],
            "sd_k": [float(np.nanstd(diff[k])) for k in range(era5.shape[0])],
        }
    )
    out = f.WORK_DIR / "work" / "checks"
    out.mkdir(parents=True, exist_ok=True)
    frame.write_csv(out / "proxy_diagnostic.csv")
    by_primary.write_csv(out / "proxy_diagnostic_by_primary.csv")
    with pl.Config(tbl_rows=30, tbl_cols=10, float_precision=3):
        print("analysis proxy against ERA5, 2020-10-16 to 2024-03-31, all 16 Primaries")
        print(frame)
        print("by Primary (all months)")
        print(by_primary)
    print(
        f"largest absolute monthly bias {frame['bias_proxy_minus_era5_k'].abs().max():.3f} K; "
        f"largest |C_proxy - C| {frame['c_proxy_minus_c_k'].abs().max():.3f} K; "
        f"runs {len(origins)}, proxy half-hours without a run {int((~np.isfinite(proxy[:, sl])).sum() // era5.shape[0])} per Primary"
    )


if __name__ == "__main__":
    main()
