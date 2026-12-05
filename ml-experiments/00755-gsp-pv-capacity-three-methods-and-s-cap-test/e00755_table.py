"""Experiment 755: the season-year agreement table and the AC:DC knee table.

**The agreement table has one row per series and season-year** (2019/20 to 2025/26, with 2025/26
cut at 2026-06-30). Its columns are:

- the surrogate probe's AC capacity in MW (10th, 50th, and 90th percentile), after the recovery
  divisor;
- the convex fit's AC capacity in MW (the same three percentiles), after its divisor;
- PV_Live's `capacity_mwp` (the season-year mean, the first value, and the last value) and its AC
  capacity at a DC:AC ratio of 1.25, with the range for 1.1 to 1.5 (experiment 474's assumption);
- the ratios probe over convex and probe over PV_Live AC;
- an agreement flag for each pair: the 80% intervals overlap;
- the percentiles of the lag-masked probe of experiment 750 (outside the verdict), in the
  `probe750_*` columns, when `capacity/probe750.parquet` exists;
- the three methods' knees, in `knee_table`.

**The interval of a calibrated estimate** is `raw / f` with a standard deviation of
`sqrt((sigma_raw / f)^2 + (raw * farm_sd / f^2)^2)`, where `f` is the median recovery and `farm_sd`
is the standard deviation of the per-farm median recoveries (experiment 649's rule). The page reads
none of the three estimates as the truth.

**The knee table has one row per method, series, and season-year.** The convex fit and the probe
read their profiles from their seasonyear tables. PV_Live's knee regresses `generation_mw /
capacity_mwp` on `C * softmin(u_dc, k)`, which shows the knee in PV_Live's upscaled sample, not the
meter's. Experiment 755's knee is "not identified" when the interval reaches "no clip" or the
profile's drop is under 1% of the residual sum of squares. Arm S's fitted `k_g` medians are listed
beside the three knees.

Every table here holds scalar aggregates, none from an injected run, so they are publishable.
`assert_publishable` still checks the columns.

Usage: `python e00755_table.py` writes `capacity/agreement_table.parquet` and
`capacity/knee_table.parquet`.
"""

import json
from typing import Final

import e00755_common as common
import e00755_convex as convex
import e00755_inputs as inputs
import numpy as np
import polars as pl

Z_80: Final[float] = 1.2816
"""The standard normal quantile of an 80% two-sided interval."""
ARM_S_KNEE: Final[dict[int, float]] = {28: 0.836, 27: 0.870}
"""Experiment 753's arm S fitted `k_g` medians at D1 and D6, shown beside the three knees."""
PROBE750_LABEL: Final[str] = "lag-masked probe of experiment 750 (outside the verdict)"
"""The label of the `probe750_*` columns of the agreement table."""
PROBE750_PREFIX: Final[str] = "probe750"
METHODS: Final[tuple[str, ...]] = ("probe", "convex")


def calibrated_interval(
    *, raw_p10: float, raw_p50: float, raw_p90: float, median_recovery: float, farm_sd: float
) -> tuple[float, float, float]:
    """Return the calibrated 10th, 50th, and 90th percentile after the recovery divisor.

    Args:
        raw_p10: The raw capacity's 10th percentile in MW.
        raw_p50: The raw capacity's median in MW.
        raw_p90: The raw capacity's 90th percentile in MW.
        median_recovery: The divisor `f`.
        farm_sd: The standard deviation of the per-farm median recoveries.

    Returns:
        The percentiles, with a half-width that combines the raw spread and the farm spread in
        quadrature (experiment 649).
    """
    centre = raw_p50 / median_recovery
    sigma_raw = (raw_p90 - raw_p10) / (2.0 * Z_80)
    sigma = float(np.hypot(sigma_raw / median_recovery, raw_p50 * farm_sd / median_recovery**2))
    return centre - Z_80 * sigma, centre, centre + Z_80 * sigma


def intervals_overlap(*, a: tuple[float, float], b: tuple[float, float]) -> bool:
    """Return whether two `(low, high)` intervals overlap."""
    return max(a[0], b[0]) <= min(a[1], b[1])


def pvlive_season_year(*, site: inputs.SiteData, season_year: int) -> dict[str, float]:
    """Return PV_Live's mean, first, and last `capacity_mwp` in a season-year, and the AC range."""
    start, end = common.season_year_window(season_year=season_year)
    rows = inputs.window_rows(site=site, start=start, end=end)
    values = site.pv_capacity[rows]
    values = values[np.isfinite(values)]
    mean = float(values.mean())
    return {
        "pv_mean_mwp": mean,
        "pv_first_mwp": float(values[0]),
        "pv_last_mwp": float(values[-1]),
        "pv_ac_mw": mean / common.DC_AC_CENTRE,
        "pv_ac_low_mw": mean / common.DC_AC_RANGE[1],
        "pv_ac_high_mw": mean / common.DC_AC_RANGE[0],
    }


def pvlive_knee_profile(
    *,
    site: inputs.SiteData,
    rows: np.ndarray,
    n_resamples: int = common.N_BOOTSTRAP,
    seed: int = common.BOOTSTRAP_SEED,
) -> convex.KneeProfile:
    """Profile PV_Live's knee: regress its load factor on `C * softmin(u_dc, k)` at every `k`.

    Args:
        site: The series' arrays.
        rows: Row positions of the season-year.
        n_resamples: Month-block bootstrap resamples for the best knee.
        seed: The bootstrap seed.

    Returns:
        The residual sum of squares and `C` at each knee, with the best knee of each resample.
    """
    load_factor = site.pv_generation[rows] / site.pv_capacity[rows]
    ok = np.isfinite(load_factor)
    rows, load_factor = rows[ok], load_factor[ok]
    months = site.time[rows].astype("datetime64[M]").astype(np.int64)
    slot = months - months.min()
    n_months = int(slot.max()) + 1
    weights = convex.month_blocks(n_months=n_months, n_resamples=n_resamples, seed=seed)
    rss = np.zeros((len(common.KNEE_GRID), len(weights)))
    capacity = np.zeros_like(rss)
    for i, knee in enumerate(common.KNEE_GRID):
        x = site.knee[knee][rows]
        xx = np.bincount(slot, weights=x * x, minlength=n_months)
        xy = np.bincount(slot, weights=x * load_factor, minlength=n_months)
        yy = np.bincount(slot, weights=load_factor * load_factor, minlength=n_months)
        sxx, sxy, syy = weights @ xx, weights @ xy, weights @ yy
        with np.errstate(divide="ignore", invalid="ignore"):
            capacity[i] = np.where(sxx > 0, sxy / sxx, 0.0)
        rss[i] = syy - capacity[i] * sxy
    best = np.argmin(rss[:, 1:], axis=0)
    return convex.KneeProfile(
        knees=common.KNEE_GRID,
        rss=rss[:, 0],
        capacity=capacity[:, 0],
        best_draws=np.array(common.KNEE_GRID)[best],
    )


def knee_row(*, method: str, series: int, season_year: int, profile: convex.KneeProfile) -> dict:
    """Return one knee-table row from a profile."""
    summary = convex.summarise_knee(profile=profile)
    return {
        "method": method,
        "series": series,
        "season_year": season_year,
        "k_star": summary["k_star"],
        "dc_ac_ratio": summary["dc_ac_ratio"],
        "k_low": summary["k_low"],
        "k_high": summary["k_high"],
        "rss_drop_share": summary["rss_drop_share"],
        "identified": summary["identified"],
        "arm_s_k_g": ARM_S_KNEE[series],
    }


def probe750_season_year(
    *, probe750: pl.DataFrame | None, series: int, season_year: int
) -> dict[str, float]:
    """Return the 10th, 50th, and 90th percentile of the lag-masked probe of experiment 750.

    The percentiles are over every seed and refit month whose `window_end` falls in the
    season-year, in MW, without a recovery divisor. The probe is outside the verdict.
    """
    if probe750 is None:
        return {}
    start, end = common.season_year_window(season_year=season_year)
    values = probe750.filter(
        (pl.col("series") == series)
        & (pl.col("window_end") >= start)
        & (pl.col("window_end") < end)
    )["capacity_mw"].drop_nulls()
    if values.is_empty():
        return {}
    return {
        f"{PROBE750_PREFIX}_p10_mw": float(np.quantile(values.to_numpy(), 0.1)),
        f"{PROBE750_PREFIX}_p50_mw": float(np.quantile(values.to_numpy(), 0.5)),
        f"{PROBE750_PREFIX}_p90_mw": float(np.quantile(values.to_numpy(), 0.9)),
    }


def read_probe750() -> pl.DataFrame | None:
    """Return `capacity/probe750.parquet`, or None if the file is absent."""
    path = common.CAPACITY_DIR / "probe750.parquet"
    return pl.read_parquet(path) if path.exists() else None


def agreement_rows(
    *,
    probe: pl.DataFrame,
    convex_table: pl.DataFrame,
    pooled: dict[str, dict[str, dict[str, float]]],
    pv_rows: dict[tuple[int, int], dict[str, float]],
    probe750: pl.DataFrame | None = None,
) -> pl.DataFrame:
    """Build the agreement table from the seasonyear tables, the pooled recoveries, and PV_Live.

    Args:
        probe: The probe's seasonyear table (`c_p10_mw`, `c_median_mw`, `c_p90_mw` per series and
            season-year `key`).
        convex_table: The convex fit's seasonyear table.
        pooled: `recovery_pooled.json`.
        pv_rows: PV_Live's season-year values keyed by `(series, season_year)`.
        probe750: The lag-masked probe of experiment 750 (`PROBE750_LABEL`), shown beside the
            paths and outside the verdict, or None if its file is absent.

    Returns:
        One row per series and season-year.
    """
    rows = []
    for series in common.SERIES:
        for season_year in common.SEASON_YEARS:
            p = probe.filter((pl.col("series") == series) & (pl.col("key") == season_year))
            c = convex_table.filter(
                (pl.col("series") == series) & (pl.col("season_year") == season_year)
            )
            if p.is_empty() or c.is_empty():
                continue
            ps, cs = pooled["probe"][str(series)], pooled["convex"][str(series)]
            probe_ci = calibrated_interval(
                raw_p10=p["c_p10_mw"][0],
                raw_p50=p["c_median_mw"][0],
                raw_p90=p["c_p90_mw"][0],
                median_recovery=ps["median_recovery"],
                farm_sd=ps["per_farm_sd"],
            )
            convex_ci = calibrated_interval(
                raw_p10=c["c_p10_mw"][0],
                raw_p50=c["c_p50_mw"][0],
                raw_p90=c["c_p90_mw"][0],
                median_recovery=cs["median_recovery"],
                farm_sd=cs["per_farm_sd"],
            )
            pv = pv_rows[(series, season_year)]
            lo, hi = common.RECOVERY_BAND
            rows.append(
                {
                    "series": series,
                    "season_year": season_year,
                    "probe_p10_mw": probe_ci[0],
                    "probe_p50_mw": probe_ci[1],
                    "probe_p90_mw": probe_ci[2],
                    "convex_p10_mw": convex_ci[0],
                    "convex_p50_mw": convex_ci[1],
                    "convex_p90_mw": convex_ci[2],
                    **pv,
                    **probe750_season_year(
                        probe750=probe750, series=series, season_year=season_year
                    ),
                    "ratio_probe_over_convex": probe_ci[1] / convex_ci[1],
                    "ratio_probe_over_pvlive_ac": probe_ci[1] / pv["pv_ac_mw"],
                    "agree_probe_convex": intervals_overlap(
                        a=(probe_ci[0], probe_ci[2]), b=(convex_ci[0], convex_ci[2])
                    ),
                    "agree_probe_pvlive": intervals_overlap(
                        a=(probe_ci[0], probe_ci[2]), b=(pv["pv_ac_low_mw"], pv["pv_ac_high_mw"])
                    ),
                    "agree_convex_pvlive": intervals_overlap(
                        a=(convex_ci[0], convex_ci[2]), b=(pv["pv_ac_low_mw"], pv["pv_ac_high_mw"])
                    ),
                    "probe_recovery_in_band": lo <= ps["median_recovery"] <= hi,
                    "convex_recovery_in_band": lo <= cs["median_recovery"] <= hi,
                }
            )
    table = pl.DataFrame(rows)
    common.assert_publishable(frame=table, what="agreement table")
    return table


def knee_rows(
    *,
    probe: pl.DataFrame,
    convex_site_profiles: dict[tuple[int, int], convex.KneeProfile],
    pv_profiles: dict[tuple[int, int], convex.KneeProfile],
) -> pl.DataFrame:
    """Build the knee table: one row per method, series, and season-year.

    Args:
        probe: The probe's seasonyear table, with the list columns `knee_rss`, `knee_capacity`, and
            `knee_best_draws`.
        convex_site_profiles: The convex fit's profiles by `(series, season_year)`.
        pv_profiles: PV_Live's profiles by `(series, season_year)`.

    Returns:
        The knee table.
    """
    rows = []
    for (series, season_year), profile in convex_site_profiles.items():
        rows.append(
            knee_row(method="convex", series=series, season_year=season_year, profile=profile)
        )
    for (series, season_year), profile in pv_profiles.items():
        rows.append(
            knee_row(method="pvlive", series=series, season_year=season_year, profile=profile)
        )
    for r in probe.iter_rows(named=True):
        profile = convex.KneeProfile(
            knees=common.KNEE_GRID,
            rss=np.array(r["knee_rss"]),
            capacity=np.array(r["knee_capacity"]),
            best_draws=np.array(r["knee_best_draws"]),
        )
        rows.append(
            knee_row(method="probe", series=r["series"], season_year=r["key"], profile=profile)
        )
    table = pl.DataFrame(rows)
    common.assert_publishable(frame=table, what="knee table")
    return table


def main() -> None:
    """Write the agreement table and the knee table from the stored seasonyear tables."""
    base = common.CAPACITY_DIR
    probe = pl.read_parquet(base / "probe_seasonyear.parquet")
    convex_table = pl.read_parquet(base / "convex_seasonyear.parquet")
    pooled = json.loads((base / "recovery_pooled.json").read_text())
    frame = pl.read_parquet(common.FRAME_PATH)
    pv_rows, pv_profiles = {}, {}
    convex_profiles = {
        (r["series"], r["season_year"]): convex.KneeProfile(
            knees=common.KNEE_GRID,
            rss=np.array(r["knee_rss"]),
            capacity=np.array(r["knee_capacity"]),
            best_draws=np.array(r["knee_best_draws"]),
        )
        for r in convex_table.iter_rows(named=True)
    }
    for series in common.SERIES:
        site = inputs.site_data(frame=frame, series=series)
        for season_year in common.SEASON_YEARS:
            start, end = common.season_year_window(season_year=season_year)
            rows = inputs.window_rows(site=site, start=start, end=end)
            pv_rows[(series, season_year)] = pvlive_season_year(site=site, season_year=season_year)
            pv_profiles[(series, season_year)] = pvlive_knee_profile(site=site, rows=rows)
    agreement = agreement_rows(
        probe=probe,
        convex_table=convex_table,
        pooled=pooled,
        pv_rows=pv_rows,
        probe750=read_probe750(),
    )
    knees = knee_rows(probe=probe, convex_site_profiles=convex_profiles, pv_profiles=pv_profiles)
    common.write_parquet_atomic(frame=agreement, target=base / "agreement_table.parquet")
    common.write_parquet_atomic(frame=knees, target=base / "knee_table.parquet")
    print(agreement.shape, knees.shape)


if __name__ == "__main__":
    main()
