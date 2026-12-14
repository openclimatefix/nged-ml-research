"""Experiment 808: the `data-validation` checklist on the rows that experiment 808 added.

Checks the extended analysis-weather tables of experiments 791 and 795, the extended ENS tables of
experiment 792, and the three new raw downloads (hourly CAMS, ERA5 temperature and irradiance, and
the four ERA5 extras). Writes `validation.json` and prints one line per check. Farm labels only.
"""

import json
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Final

import numpy as np
import polars as pl
from e00808_common import as_float
from studies.sources import CAMS_SITE_POINTS_DIR, ERA5_SITE_POINTS_DIR, ML_EXPERIMENTS_DATA_DIR

OUT: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00808-solar-input-refresh-2026-12"
OLD_END: Final[datetime] = datetime(2026, 10, 31, 23, 0, tzinfo=UTC)
NEW_END: Final[datetime] = datetime(2026, 11, 30, 23, 0, tzinfo=UTC)
RESULT: dict[str, object] = {}


def note(key: str, value: object) -> None:
    """Record and print one result."""
    RESULT[key] = value
    print(f"{key}: {value}", flush=True)


def check_analysis(*, label: str, table_dir: Path) -> None:
    """Run the checks on one family of extended analysis tables."""
    for site in "ABCDEF":
        t = pl.read_parquet(table_dir / f"{site}.parquet")
        new = t.filter(pl.col("time") > OLD_END)
        old_nov = t.filter(
            (pl.col("time") >= datetime(2025, 11, 1, tzinfo=UTC))
            & (pl.col("time") <= datetime(2025, 11, 30, 23, 30, tzinfo=UTC))
        )
        k = f"{label}/{site}"
        note(f"{k}/rows_new", new.height)
        note(f"{k}/last_stamp", str(t["time"].max()))
        note(f"{k}/duplicate_stamps", int(t["time"].is_duplicated().sum()))
        # Gaps: every new stamp must be a half-hour, and the new stamps must equal the
        # daylight set of the same grid used for the same stamps one year earlier (count check).
        gaps = new.sort("time").select(pl.col("time").diff().dt.total_minutes()).drop_nulls()
        note(f"{k}/max_gap_minutes_in_new_rows", int(gaps.max().item()))
        note(
            f"{k}/daylight_stamps_nov2025_vs_nov2026",
            [old_nov.height, new.filter(pl.col("time") < datetime(2026, 12, 1, tzinfo=UTC)).height],
        )
        floats = [c for c in t.columns if t[c].dtype.is_float()]
        note(
            f"{k}/nan_or_null_new",
            {
                c: int(as_float(new[c].is_nan().sum()) + as_float(new[c].is_null().sum()))
                for c in floats
                if as_float(new[c].is_nan().sum()) + as_float(new[c].is_null().sum())
            },
        )
        rng = {c: [as_float(new[c].min()), as_float(new[c].max())] for c in floats}
        note(f"{k}/ranges_new", rng)
        # Hour-of-day ghi profile: new November against November 2025.
        prof = lambda f: {  # noqa: E731
            int(h): round(float(v), 1)
            for h, v in f.group_by(pl.col("time").dt.hour().alias("h"))
            .agg(pl.col("ghi_mean").mean())
            .sort("h")
            .iter_rows()
        }
        note(
            f"{k}/hour_profile_ghi_nov2026",
            prof(new.filter(pl.col("time") < datetime(2026, 12, 1, tzinfo=UTC))),
        )
        note(f"{k}/hour_profile_ghi_nov2025", prof(old_nov))
        # Stuck runs on temperature and pressure.
        for c in ("temp_mean", "pressure_surface", "wind_mean"):
            v = new.sort("time")[c].to_numpy()
            change = np.flatnonzero(np.diff(v) != 0)
            runs = np.diff(np.concatenate([[-1], change, [len(v) - 1]]))
            note(f"{k}/longest_constant_run_{c}", int(runs.max()))
        # Step at the join: last 7 days of old rows vs first 7 days of new rows, daylight only.
        join = datetime(2026, 11, 1, tzinfo=UTC)
        a = t.filter(
            (pl.col("time") > join - timedelta(days=7))
            & (pl.col("time") <= join)
            & (pl.col("elevation_deg") > 0)
        )
        b = t.filter(
            (pl.col("time") > join)
            & (pl.col("time") <= join + timedelta(days=7))
            & (pl.col("elevation_deg") > 0)
        )
        note(
            f"{k}/step_at_join_means_before_after",
            {
                c: [round(as_float(a[c].mean()), 3), round(as_float(b[c].mean()), 3)]
                for c in (
                    "ghi_mean",
                    "temp_mean",
                    "wind_mean",
                    "relative_humidity",
                    "pressure_surface",
                )
            },
        )
        # Internal consistency: irradiance at night and the range of the maximum.
        note(
            f"{k}/ghi_max_new_vs_old_max",
            [
                as_float(new["ghi_mean"].max()),
                as_float(t.filter(pl.col("time") <= OLD_END)["ghi_mean"].max()),
            ],
        )
        note(f"{k}/precip_negative_rows", int((new["precipitation"] < 0).sum()))
        note(
            f"{k}/elevation_negative_but_ghi_positive",
            int(((new["elevation_deg"] < 0) & (new["ghi_mean"] > 1.0)).sum()),
        )
    # Cross-correlation: 795 irradiance (15-minute CAMS) against 791 irradiance (hourly CAMS).
    for site in "ABCDEF":
        a = pl.read_parquet(OUT / "inputs" / "analysis_half_hours_791" / f"{site}.parquet").filter(
            pl.col("time") > OLD_END
        )
        b = pl.read_parquet(OUT / "inputs" / "analysis_half_hours_795" / f"{site}.parquet").filter(
            pl.col("time") > OLD_END
        )
        j = a.join(b, on="time", suffix="_795")
        if label == "791":
            note(
                f"cross/{site}/corr_ghi_791_vs_795_new_rows",
                round(float(np.corrcoef(j["ghi_mean"], j["ghi_mean_795"])[0, 1]), 4),
            )


def check_ens() -> None:
    """Checks on the extended ENS tables."""
    for site in "ABCDEF":
        t = pl.read_parquet(OUT / "ens_extended" / f"{site}.parquet")
        new = t.filter(pl.col("init_time") > datetime(2026, 11, 27, tzinfo=UTC))
        k = f"ens/{site}"
        note(f"{k}/runs_new", [str(x.date()) for x in new["init_time"].unique().sort()])
        note(
            f"{k}/duplicate_keys",
            int(t.group_by("init_time", "time").len().filter(pl.col("len") > 1).height),
        )
        per = new.group_by("init_time").agg(
            pl.len().alias("n"),
            pl.col("lead_hours").min().alias("lo"),
            pl.col("lead_hours").max().alias("hi"),
            pl.col("day").n_unique().alias("days"),
        )
        note(f"{k}/per_run_rows_lead_range_day_bands", per.sort("init_time").rows())
        floats = [c for c in t.columns if t[c].dtype.is_float()]
        bad = {c: int(new[c].is_null().sum()) for c in floats if new[c].is_null().sum()}
        note(f"{k}/nulls_new_by_column", bad)
        nan = {c: int(new[c].is_nan().sum()) for c in floats if new[c].is_nan().sum()}
        note(f"{k}/nans_new_by_column", nan)
        old_rows = t.filter(pl.col("init_time") <= datetime(2026, 11, 27, tzinfo=UTC))
        cmp_cols = [
            "ghi_mean",
            "temp_mean",
            "wind_mean",
            "relative_humidity",
            "tcc_mean",
            "dew_mean",
            "mslp_mean",
            "z500_mean",
        ]
        last7 = old_rows.filter(pl.col("init_time") > datetime(2026, 11, 20, tzinfo=UTC))
        note(
            f"{k}/step_at_join_last7runs_vs_new3runs",
            {
                c: [round(as_float(last7[c].mean()), 3), round(as_float(new[c].mean()), 3)]
                for c in cmp_cols
                if c in t.columns
            },
        )
        note(
            f"{k}/ranges_new",
            {
                c: [as_float(new[c].min()), as_float(new[c].max())]
                for c in cmp_cols
                if c in t.columns
            },
        )
        note(
            f"{k}/ghi_night_positive_rows",
            int(((~new["daylight"]) & (new["ghi_mean"] > 1)).sum())
            if "daylight" in t.columns
            else "n/a",
        )


def check_raw() -> None:
    """Checks on the three raw downloads."""
    cams = pl.read_parquet(CAMS_SITE_POINTS_DIR / "beam_diffuse_cams_2026-11-01_2026-11-30.parquet")
    note("raw/cams_hourly/rows_expected_vs_actual", [6 * 720, cams.height])
    note(
        "raw/cams_hourly/duplicates",
        int(cams.group_by("site", "time").len().filter(pl.col("len") > 1).height),
    )
    note("raw/cams_hourly/nulls", cams.null_count().row(0, named=True))
    note(
        "raw/cams_hourly/ranges_w_m2",
        {
            c: [as_float(cams[c].min()), as_float(cams[c].max())]
            for c in ("ghi_w_m2", "bhi_w_m2", "clear_sky_ghi_w_m2")
        },
    )
    note(
        "raw/cams_hourly/ghi_above_clear_sky_rows",
        int((cams["ghi_w_m2"] > cams["clear_sky_ghi_w_m2"] * 1.05).sum()),
    )
    note(
        "raw/cams_hourly/hour_profile_ghi",
        {
            int(h): round(float(v), 1)
            for h, v in cams.group_by(pl.col("time").dt.hour().alias("h"))
            .agg(pl.col("ghi_w_m2").mean())
            .sort("h")
            .iter_rows()
        },
    )
    om = pl.read_parquet(
        ERA5_SITE_POINTS_DIR / "beam_diffuse_open_meteo_2026-11-01_2026-11-30.parquet"
    )
    note("raw/open_meteo_temp/rows_expected_vs_actual", [20 * 720, om.height])
    note("raw/open_meteo_temp/nulls", om.null_count().row(0, named=True))
    note(
        "raw/open_meteo_temp/ranges",
        {
            c: [as_float(om[c].min()), as_float(om[c].max())]
            for c in ("ghi_w_m2", "bhi_w_m2", "temp_c")
        },
    )
    note(
        "raw/open_meteo_temp/ghi_less_than_bhi_rows",
        int((om["bhi_w_m2"] > om["ghi_w_m2"] + 1).sum()),
    )
    ex = pl.read_parquet(OUT / "inputs" / "era5_extra" / "era5_extra_2026.parquet")
    note("raw/era5_extra/rows_expected_vs_actual", [20 * 720, ex.height])
    note(
        "raw/era5_extra/ranges",
        {
            c: [as_float(ex[c].min()), as_float(ex[c].max())]
            for c in ("dew_point_c", "pressure_hpa", "precipitation_mm", "wind_speed_ms")
        },
    )
    note(
        "raw/era5_extra/dew_above_temp_rows",
        int(
            ex.join(
                om.select("time", "latitude", "longitude", "temp_c"),
                on=["time", "latitude", "longitude"],
            )
            .filter(pl.col("dew_point_c") > pl.col("temp_c") + 0.5)
            .height
        ),
    )
    cams15 = pl.read_parquet(
        ML_EXPERIMENTS_DATA_DIR
        / "00795-solar-network-trained-on-cams-and-era5-forecast-with-ens"
        / "inputs"
        / "cams15_extension"
        / "cams_fifteen_minute_extension.parquet"
    )
    nov = cams15.filter(pl.col("time") > OLD_END)
    note("raw/cams15_extension_nov/rows_per_site", nov.group_by("site").len().sort("site").rows())
    note("raw/cams15_extension_nov/last_stamp", str(cams15["time"].max()))


def main() -> None:
    """Run every check and write `validation.json`."""
    check_raw()
    check_analysis(label="791", table_dir=OUT / "inputs" / "analysis_half_hours_791")
    check_analysis(label="795", table_dir=OUT / "inputs" / "analysis_half_hours_795")
    check_ens()
    (OUT / "validation.json").write_text(json.dumps(RESULT, indent=1, default=str))


if __name__ == "__main__":
    main()
    sys.exit(0)
