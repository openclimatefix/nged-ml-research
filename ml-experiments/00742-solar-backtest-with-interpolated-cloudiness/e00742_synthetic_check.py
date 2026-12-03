"""Check the upsampled shortwave on a synthetic day with a smooth clear-sky index.

The synthetic truth is half-hour shortwave equal to a smooth clear-sky index times production's
Haurwitz clear-sky curve, a different smooth index for each of the 51 members. Each native
window's mean of that truth is the native value that `e00742_solar_inputs.resample_ghi` receives.
The script asserts four things: every attribute taken from an imported module exists; each native
window's mean is preserved; the excess of the index change across a window edge over the change
inside a window is at most a quarter of the excess that experiment 666's spreading shows; and that
excess for experiment 666's spreading (the native value times the cosine of the zenith over the
window's mean cosine) is large, which shows the check can see a step.
The upsampler keeps a small residual step, because each window is rescaled to keep its own mean.
A fifth check covers arm IX's `interpolate_extras`: a variable linear in time is reproduced exactly
between window midpoints, the half-hours outside the first and last midpoints hold the nearest
value, and a second run with different values does not leak into the first.

    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-* <python> e00742_synthetic_check.py
"""

import os
from datetime import UTC, datetime, timedelta

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("NGED_S3_BUCKET_URL", "https://example.com")
os.environ.setdefault("NGED_S3_BUCKET_ACCESS_KEY", "dummy")
os.environ.setdefault("NGED_S3_BUCKET_SECRET", "dummy")

import e00666_common as common
import e00666_solar_inputs as old
import e00742_solar_inputs as new
import ml_core.features._radiation as radiation
import numpy as np
import polars as pl

LATITUDE = 53.0
LONGITUDE = 0.0
INIT = datetime(2025, 6, 21, tzinfo=UTC)
CLEAR_SKY_FLOOR_W_M2 = 100.0
"""Half-hours with less clear-sky shortwave than this are left out of the index comparisons."""


def check_attributes() -> None:
    """Assert that every name taken from an imported module exists."""
    for name in (
        "SHORT_WAVE",
        "_resample_radiation",
        "_half_hour_clear_sky",
        "DAYLIGHT_FLOOR_W_M2",
    ):
        assert hasattr(radiation, name), f"ml_core.features._radiation has no {name}"
    for name in (
        "resample_ghi",
        "interpolate_extras",
        "build_day",
        "EXTRA_INPUTS",
        "INSTANTANEOUS_EXTRAS",
    ):
        assert hasattr(new, name), f"e00742_solar_inputs has no {name}"
    for name in (
        "INPUTS",
        "day_rows",
        "sun_grid",
        "physics_lite",
        "read_members",
        "read_extras",
        "archive_gaps",
    ):
        assert hasattr(old, name), f"e00666_solar_inputs has no {name}"
    for name in ("MEMBERS", "THREE_HOURLY_UNTIL_HOURS", "LAST_LEAD_HOURS", "SOLAR_DAYS"):
        assert hasattr(common, name), f"e00666_common has no {name}"


def synthetic_native() -> tuple[pl.DataFrame, np.ndarray, pl.DataFrame]:
    """Return the native stamps, their member values (W/m2), and the half-hour truth."""
    leads = [*range(3, common.THREE_HOURLY_UNTIL_HOURS + 1, 3), *range(150, 349, 6)]
    half_hours = pl.datetime_range(
        INIT + timedelta(minutes=30),
        INIT + timedelta(hours=348),
        interval="30m",
        time_zone="UTC",
        eager=True,
    )
    clear = (
        radiation._half_hour_clear_sky(
            targets=pl.LazyFrame(
                {
                    "time_series_id": pl.Series([1] * half_hours.len(), dtype=pl.Int32),
                    "valid_time": half_hours,
                }
            ),
            coordinates=pl.LazyFrame(
                {
                    "time_series_id": pl.Series([1], dtype=pl.Int32),
                    "latitude": [LATITUDE],
                    "longitude": [LONGITUDE],
                }
            ),
        )
        .sort("valid_time")
        .collect()
    )
    hours = (clear["valid_time"] - INIT).dt.total_minutes().to_numpy() / 60.0
    phase = np.linspace(0.0, 2.0, common.MEMBERS)
    index = 0.55 + 0.35 * np.sin(2 * np.pi * hours[:, None] / 40.0 + phase[None, :])
    truth = clear.select("valid_time", clear_sky="_clear_sky").with_columns(
        pl.Series(f"m{k}", index[:, k] * clear["_clear_sky"].to_numpy())
        for k in range(common.MEMBERS)
    )
    values = truth.select([f"m{k}" for k in range(common.MEMBERS)]).to_numpy()
    rows = []
    native = np.empty((len(leads), common.MEMBERS))
    for i, lead in enumerate(leads):
        width = 3 if lead <= common.THREE_HOURLY_UNTIL_HOURS else 6
        end = INIT + timedelta(hours=lead)
        inside = (truth["valid_time"] > end - timedelta(hours=width)) & (truth["valid_time"] <= end)
        native[i] = values[inside.to_numpy()].mean(axis=0)
        rows.append({"idx": i, "init_time": INIT, "valid_time": end})
    return pl.DataFrame(rows), native, truth


def old_spreading(*, stamps: pl.DataFrame, native: np.ndarray, times: pl.Series) -> np.ndarray:
    """Return experiment 666's half-hour shortwave of the 3-hour windows, shape (times, 51)."""
    grid = old.sun_grid(latitude=LATITUDE, longitude=LONGITUDE)
    sub = pl.DataFrame({"time": times}).join(grid, on="time", how="left")
    stamp_index = {v: i for i, v in enumerate(stamps["valid_time"].to_list())}
    out = np.full((times.len(), common.MEMBERS), np.nan)
    for j, row in enumerate(sub.iter_rows(named=True)):
        i = stamp_index.get(row["end3"])
        lead = (row["end3"] - INIT).total_seconds() / 3600.0
        if i is not None and lead <= common.THREE_HOURLY_UNTIL_HOURS and row["mean_cosine3"] > 0:
            out[j] = native[i] * row["cosine"] / row["mean_cosine3"]
    return out


def index_steps(
    *, ghi: np.ndarray, truth: pl.DataFrame, edge: np.ndarray, valid: np.ndarray
) -> tuple[float, float]:
    """Return the mean absolute index change across window edges and inside windows."""
    clear = truth["clear_sky"].to_numpy()
    sunlit = (clear >= CLEAR_SKY_FLOOR_W_M2) & valid
    ratio = np.where(sunlit[:, None], ghi / np.maximum(clear[:, None], 1e-9), np.nan)
    change = np.abs(np.diff(ratio, axis=0)).mean(axis=1)
    after_edge = edge[1:]
    return float(np.nanmean(change[after_edge])), float(np.nanmean(change[~after_edge]))


def check_interpolated_extras() -> None:
    """Assert that arm IX anchors each extra right, fits a linear signal, and stays in its run.

    Relative humidity and surface pressure are instantaneous, so their native value is linear in the
    stamp's own lead, lead 0 included. Longwave and precipitation are means over the window that
    ends at the stamp, so their native value is linear in the window's midpoint; their lead-0 value
    is set far off the line, so reading it would fail the check.
    """
    leads = [*range(0, common.THREE_HOURLY_UNTIL_HOURS + 1, 3), *range(150, 349, 6)]
    other = INIT + timedelta(days=1)
    rows = []
    for run, offset in ((INIT, 0.0), (other, 1000.0)):
        for lead in leads:
            width = 3 if lead <= common.THREE_HOURLY_UNTIL_HOURS else 6
            values = {}
            for k, name in enumerate(new.EXTRA_INPUTS):
                if name in new.INSTANTANEOUS_EXTRAS:
                    values[name] = offset + 2.0 * lead + k
                elif lead == 0:
                    values[name] = 1e6
                else:
                    values[name] = offset + 2.0 * (lead - width / 2) + k
            rows.append({"init_time": run, "period_end": run + timedelta(hours=lead), **values})
    extras = pl.DataFrame(rows)
    half_hours = pl.datetime_range(
        INIT + timedelta(minutes=30),
        INIT + timedelta(hours=348),
        interval="30m",
        time_zone="UTC",
        eager=True,
    )
    targets = pl.DataFrame({"init_time": [INIT] * half_hours.len(), "time": half_hours})
    out = new.interpolate_extras(extras=extras, targets=targets).sort("time")
    middle_h = (out["time"] - INIT).dt.total_minutes().to_numpy() / 60.0 - 0.25
    for k, name in enumerate(new.EXTRA_INPUTS):
        if name in new.INSTANTANEOUS_EXTRAS:
            expected_h = np.clip(middle_h, leads[0], leads[-1])
        else:
            expected_h = np.clip(middle_h, 3 - 1.5, leads[-1] - 3.0)
        worst = float(np.abs(out[name].to_numpy() - (2.0 * expected_h + k)).max())
        assert worst < 1e-9, (
            f"{name}: interpolation off by {worst} (wrong anchor or a run leaked in)"
        )
    print(
        "arm IX extras: stamp anchors for the instantaneous pair, window midpoints for the means, "
        "linear signal reproduced, ends held, no leak between runs",
        flush=True,
    )


def main() -> None:
    """Run the checks."""
    check_attributes()
    check_interpolated_extras()
    stamps, native, truth = synthetic_native()
    ghi_keys, ghi_h = new.resample_ghi(
        ghi_p=native, keys=stamps, time_series_id=1, latitude=LATITUDE, longitude=LONGITUDE
    )
    times = truth["valid_time"]
    position = ghi_keys.join(
        pl.DataFrame({"time": times}).with_row_index("t"),
        on="time",
        how="left",
        maintain_order="left",
    )
    assert position["t"].null_count() == 0, "an upsampled half-hour is not on the truth grid"
    resampled = np.full((times.len(), common.MEMBERS), np.nan)
    resampled[position["t"].to_numpy()] = ghi_h[ghi_keys["gidx"].to_numpy()]
    lead_h = (times - INIT).dt.total_minutes().to_numpy() / 60.0
    in_three_hour = lead_h <= common.THREE_HOURLY_UNTIL_HOURS

    # 1. Each native window keeps its mean.
    worst = 0.0
    for i, row in enumerate(stamps.iter_rows(named=True)):
        width = 3 if (row["valid_time"] - INIT).total_seconds() / 3600 <= 144 else 6
        inside = (
            (times > row["valid_time"] - timedelta(hours=width)) & (times <= row["valid_time"])
        ).to_numpy()
        mean = resampled[inside].mean(axis=0)
        worst = max(worst, float(np.abs(mean - native[i]).max() / max(native[i].max(), 1.0)))
    assert worst < 1e-9, f"a window's mean changed by {worst:.2e} of its largest member"

    # 2. No step at the first half-hour after a 3-hour window edge.
    minutes = ((times - INIT).dt.total_minutes().to_numpy()) % 180
    edge = (minutes == 30) & in_three_hour
    valid = in_three_hour & ~np.isnan(resampled).any(axis=1)
    edge_new, inside_new = index_steps(ghi=resampled, truth=truth, edge=edge, valid=valid)
    spread_old = old_spreading(stamps=stamps, native=native, times=times)
    valid_old = in_three_hour & ~np.isnan(spread_old).any(axis=1)
    edge_old, inside_old = index_steps(ghi=spread_old, truth=truth, edge=edge, valid=valid_old)
    print(
        f"mean |change in clear-sky index| between neighbouring half-hours: upsampler edge "
        f"{edge_new:.4f}, inside {inside_new:.4f}; constant-index spreading edge {edge_old:.4f}, "
        f"inside {inside_old:.4f}",
        flush=True,
    )
    excess_new, excess_old = edge_new - inside_new, edge_old - inside_old
    assert excess_old > 0.02, "the check cannot see experiment 666's steps"
    assert excess_new <= 0.25 * excess_old, "the upsampler still steps at the window edges"
    assert edge_new <= 2.0 * inside_new, (
        "the upsampler's edge change is out of line with the inside"
    )
    print(
        f"window means kept to {worst:.1e} of the largest member; synthetic check passed",
        flush=True,
    )


if __name__ == "__main__":
    main()
