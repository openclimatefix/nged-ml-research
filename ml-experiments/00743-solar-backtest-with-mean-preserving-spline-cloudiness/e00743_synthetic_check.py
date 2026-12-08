"""Check the mean-preserving spline on synthetic runs, and draw it beside production's upsampler.

The synthetic run is experiment 742's (`e00742_synthetic_check.synthetic_native`): from 00 UTC on
21 June at 53 degrees north, the half-hour shortwave of each of the 51 members is a smooth clear-sky
index times production's Haurwitz clear-sky curve, and each native window's mean of that truth is
the native value. The script asserts, and prints the numbers behind each assertion:

1. every attribute taken from an imported module exists;
2. every native window keeps its mean to 1e-9 of the run's largest native value, 3-hour and
   6-hour windows alike, and every half-hour is non-negative;
3. on the 3-hour windows, the mean absolute change of the clear-sky index across a window edge is
   no larger than inside a window (production's upsampler and experiment 666's spreading are
   printed beside it), and the same holds on the 6-hour windows and across lead 144 h;
4. a member with one nearly dark window between bright windows makes the quadratic spline dip
   below zero; the quadratic programme keeps every half-hour non-negative and every window's mean,
   its index has at most half the edge excess of clip-and-shift at the bound window's edges, and a
   second member whose spline stays positive keeps its quadratic spline; (4b) on random segments,
   a quarter of them with two neighbouring windows of zero mean, the active-set method reaches
   SLSQP's optimum;
5. a window whose clear-sky mean is below the floor keeps a constant clear-sky index
   (G x C_h / Cbar), and a window with no sunlight keeps the constant G;
6. a missing window stays missing, and the half-hours before it do not change when the values
   after it change (nothing is interpolated across the gap);
7. two runs passed together give each run the result it gets alone;
8. where two 3-hour windows give way to two 6-hour windows in daylight, the index changes by at
   most twice its mean change inside the windows (lead 144 h of a 00 UTC run is midnight, so the
   synthetic run cannot test this);
9. a night between two 6-hour windows that both pass the floor ends the spline: the second
   window's values do not change when the first window's mean changes.

It then draws two charts to `<data folder>/charts/spline/`: the clear-sky index of three members on
the synthetic run (truth, production's upsampler, and the spline) on one day of 3-hour windows and
one day of 6-hour windows, and the shortwave of 9 members and the member mean on four real days from
the ECMWF ENS archive at one solar farm (anonymised by experiment 742's private label, no dates),
before and after. The real days are fixed before anything was looked at: the 00 UTC runs on the
first day of July and of September 2025 (before the backtest year), each shown on its day 2
(leads 24 to 48 h, 3-hour windows) and day 8 (leads 168 to 192 h, 6-hour windows), 04:00 to
20:00 UTC.

    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-*:ml-experiments/00743-* \
        <python> e00743_synthetic_check.py [--label A | --site F] [--no-real]
"""

import argparse
import os
from datetime import UTC, datetime, timedelta
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
os.environ.setdefault("NGED_S3_BUCKET_URL", "https://example.com")
os.environ.setdefault("NGED_S3_BUCKET_ACCESS_KEY", "dummy")
os.environ.setdefault("NGED_S3_BUCKET_SECRET", "dummy")

import altair as alt
import e00666_common as common
import e00666_solar_inputs as old
import e00742_charts as charts742  # ty: ignore[unresolved-import]
import e00742_solar_inputs as e742  # ty: ignore[unresolved-import]
import e00742_synthetic_check as synthetic  # ty: ignore[unresolved-import]
import e00743_common as paths
import e00743_solar_inputs as inputs
import e00743_spline as spline
import ml_core.features._radiation as radiation
import numpy as np
import plotting.ocf_theme as ocf
import polars as pl
from scipy import optimize
from studies.pv_dataset import pv_sites

from studies import charts

INIT: Final[datetime] = synthetic.INIT
REAL_RUNS: Final[tuple[datetime, ...]] = (
    datetime(2025, 7, 1, tzinfo=UTC),
    datetime(2025, 9, 1, tzinfo=UTC),
)
REAL_DAYS: Final[tuple[int, ...]] = (2, 8)
"""The day of the run shown: day 2 (3-hour windows) and day 8 (6-hour windows)."""
SHOWN_MEMBERS: Final[tuple[int, ...]] = (0, 25, 50)
SOURCE_LABELS: Final[dict[str, str]] = {
    "truth": "Synthetic truth",
    "I": "Production's upsampler (arm I)",
    "S": "Mean-preserving spline (arm S)",
}
SOURCE_COLOURS: Final[dict[str, str]] = {
    "truth": ocf.BLACK_1,
    "I": ocf.DATA_BLUE,
    "S": ocf.BRAND_ORANGE,
}
EDGE_TOLERANCE: Final[float] = 0.1
"""The spline's edge-minus-inside change may exceed the truth's by this share of the truth's inside
change: on a smooth day the edge change is then no larger than the inside change, up to rounding of
the discrete half-hour grid."""
QP_CASES: Final[int] = 200
"""Random segments on which check 4b compares the active-set method with SLSQP."""
EDGE_HOURS_3: Final[list[float]] = [6.0, 9.0, 12.0, 15.0, 18.0]
EDGE_HOURS_6: Final[list[float]] = [6.0, 12.0, 18.0]


def check_attributes() -> None:
    """Assert that every name taken from an imported module exists."""
    for module, names in (
        (radiation, ("_half_hour_clear_sky", "DAYLIGHT_FLOOR_W_M2", "_resample_radiation")),
        (e742, ("resample_ghi", "build_day", "EXTRA_INPUTS")),
        (synthetic, ("synthetic_native", "old_spreading", "INIT", "LATITUDE", "LONGITUDE")),
        (old, ("INPUTS", "day_rows", "sun_grid", "read_members", "read_extras", "archive_gaps")),
        (common, ("MEMBERS", "THREE_HOURLY_UNTIL_HOURS", "LAST_LEAD_HOURS", "SOLAR_DAYS")),
        (charts742, ("save", "hour_axis", "hours_of", "MIDDLE_TITLE", "PANEL_HEIGHT_PX")),
    ):
        for name in names:
            assert hasattr(module, name), f"{module.__name__} has no {name}"


def on_grid(*, keys: pl.DataFrame, values: np.ndarray, times: pl.Series) -> np.ndarray:
    """Return `values` (rows indexed by `keys["gidx"]`) placed on the half-hours `times`."""
    position = keys.join(
        pl.DataFrame({"time": times}).with_row_index("t"), on="time", how="left"
    ).drop_nulls("t")
    out = np.full((times.len(), values.shape[1]), np.nan)
    out[position["t"].to_numpy()] = values[position["gidx"].to_numpy()]
    return out


def window_means_error(
    *, stamps: pl.DataFrame, native: np.ndarray, resampled: np.ndarray, times: pl.Series
) -> float:
    """Return the largest error of a window's mean, relative to the largest native value."""
    worst = 0.0
    for i, row in enumerate(stamps.iter_rows(named=True)):
        lead = (row["valid_time"] - INIT).total_seconds() / 3600
        if lead > common.LAST_LEAD_HOURS:
            continue
        width = 3 if lead <= common.THREE_HOURLY_UNTIL_HOURS else 6
        inside = (
            (times > row["valid_time"] - timedelta(hours=width)) & (times <= row["valid_time"])
        ).to_numpy()
        worst = max(worst, float(np.abs(resampled[inside].mean(axis=0) - native[i]).max()))
    return worst / float(native.max())


def edge_and_inside(
    *, ghi: np.ndarray, clear: np.ndarray, lead_h: np.ndarray, width: int, scope: np.ndarray
) -> tuple[float, float]:
    """Return the mean |change in clear-sky index| across window edges and inside windows.

    A change is between a half-hour and the one before it; it is an edge change when the
    half-hour is the first of a window of `width` hours.
    """
    sunlit = clear >= synthetic.CLEAR_SKY_FLOOR_W_M2
    ratio = np.where(sunlit[:, None], ghi / np.maximum(clear[:, None], 1e-9), np.nan)
    change = np.abs(np.diff(ratio, axis=0)).mean(axis=1)
    first = np.isclose((lead_h - 0.5) % width, 0.0)
    after_edge = first[1:] & scope[1:] & scope[:-1]
    inside = ~first[1:] & scope[1:] & scope[:-1]
    return float(np.nanmean(change[after_edge])), float(np.nanmean(change[inside]))


def check_synthetic() -> dict[str, np.ndarray | pl.Series]:
    """Run checks 2 and 3 on experiment 742's synthetic run; return the series the chart needs."""
    stamps, native, truth = synthetic.synthetic_native()
    times = truth["valid_time"]
    keys_s, values_s = inputs.spline_resample_ghi(
        ghi_p=native,
        keys=stamps,
        time_series_id=1,
        latitude=synthetic.LATITUDE,
        longitude=synthetic.LONGITUDE,
    )
    keys_i, values_i = e742.resample_ghi(
        ghi_p=native,
        keys=stamps,
        time_series_id=1,
        latitude=synthetic.LATITUDE,
        longitude=synthetic.LONGITUDE,
    )
    s = on_grid(keys=keys_s, values=values_s, times=times)
    i = on_grid(keys=keys_i, values=values_i, times=times)
    assert not np.isnan(s).any(), "the spline left a half-hour empty"
    error = window_means_error(stamps=stamps, native=native, resampled=s, times=times)
    print(f"2. window means kept to {error:.1e} of the largest native value", flush=True)
    assert error < 1e-9, "a window's mean changed"
    assert s.min() >= 0.0, f"a negative half-hour: {s.min()}"
    print(f"   smallest half-hour {s.min():.3g} W/m2; no negative value", flush=True)

    clear = truth["clear_sky"].to_numpy()
    lead_h = (times - INIT).dt.total_minutes().to_numpy() / 60.0
    member_truth = truth.select([f"m{k}" for k in range(common.MEMBERS)]).to_numpy()
    three = lead_h <= common.THREE_HOURLY_UNTIL_HOURS
    six = (lead_h > common.THREE_HOURLY_UNTIL_HOURS + 6) & (lead_h <= common.LAST_LEAD_HOURS)
    spread = synthetic.old_spreading(stamps=stamps, native=native, times=times)
    print("3. mean |change in clear-sky index| between neighbouring half-hours:", flush=True)
    results = {}
    for name, values in (("truth", member_truth), ("I", i), ("S", s), ("666", spread)):
        edge3, inside3 = edge_and_inside(
            ghi=values, clear=clear, lead_h=lead_h, width=3, scope=three
        )
        # Experiment 666's spreading of the 6-hour windows is not rebuilt here.
        edge6, inside6 = (
            (float("nan"), float("nan"))
            if name == "666"
            else edge_and_inside(ghi=values, clear=clear, lead_h=lead_h, width=6, scope=six)
        )
        sunlit = (clear >= synthetic.CLEAR_SKY_FLOOR_W_M2) & three
        rmse = float(
            np.sqrt(
                np.nanmean(((values[sunlit] - member_truth[sunlit]) / clear[sunlit, None]) ** 2)
            )
        )
        results[name] = (edge3, inside3, edge6, inside6)
        print(
            f"   {name:5s}: 3-hour windows edge {edge3:.4f}, inside {inside3:.4f}; "
            f"6-hour windows edge {edge6:.4f}, inside {inside6:.4f}; "
            f"RMSE of the index against the truth (3-hour leads) {rmse:.4f}",
            flush=True,
        )
    for k, width in ((0, 3), (2, 6)):
        excess_s = results["S"][k] - results["S"][k + 1]
        excess_truth = results["truth"][k] - results["truth"][k + 1]
        excess_i = results["I"][k] - results["I"][k + 1]
        print(
            f"   {width}-hour windows, edge minus inside: truth {excess_truth:+.4f}, "
            f"production's upsampler {excess_i:+.4f}, spline {excess_s:+.4f}",
            flush=True,
        )
        assert excess_s - excess_truth <= EDGE_TOLERANCE * results["truth"][k + 1], (
            f"the spline's index steps at the {width}-hour window edges"
        )
        assert excess_s <= 0.1 * excess_i, f"the spline steps as much as the upsampler ({width} h)"
    return {"times": times, "clear": clear, "truth": member_truth, "I": i, "S": s}


def simple_run(*, native_means: list[float], clear: list[float]) -> spline.SplineResult:
    """Return the spline of one member over 3-hour windows with constant clear sky per window."""
    n = len(native_means)
    clear_h = np.repeat(np.asarray(clear, dtype=float), 6)
    return spline.mean_preserving_spline(
        window_start_hours=np.arange(n) * 3.0,
        window_end_hours=np.arange(1, n + 1) * 3.0,
        native=np.asarray(native_means, dtype=float)[:, None],
        window_of=np.repeat(np.arange(n), 6),
        middle_hours=np.arange(6 * n) * 0.5 + 0.25,
        clear_sky=clear_h,
    )


def clip_and_shift(*, csi: np.ndarray, target: float) -> np.ndarray:
    """Return one window's CSI clipped at zero and shifted to keep its mean (equal weights).

    The rule this experiment's plan first used, kept here only as the comparator of check 4.
    """
    out = csi.copy()
    fixed = np.zeros(len(out), dtype=bool)
    while (out[~fixed] < 0).any():
        fixed |= out < 0
        out[fixed] = 0.0
        out[~fixed] += target - out.sum() / len(out)
    return out


def edge_excess_at(*, csi: np.ndarray, edge: int) -> float:
    """Return the CSI change across half-hour `edge` minus the mean change either side of it."""
    change = np.abs(np.diff(csi))
    return float(change[edge - 1] - (change[edge - 2] + change[edge]) / 2)


def check_bound() -> None:
    """Run check 4: a dark window forces the bound; means stay exact and no step appears."""
    clear = [300.0, 700.0, 800.0, 700.0, 300.0]
    means_w = np.array([250.0, 600.0, 5.0, 600.0, 250.0])
    bright = np.array([250.0, 600.0, 650.0, 600.0, 250.0])
    dark = spline.mean_preserving_spline(
        window_start_hours=np.arange(5) * 3.0,
        window_end_hours=np.arange(1, 6) * 3.0,
        native=np.column_stack([means_w, bright]),
        window_of=np.repeat(np.arange(5), 6),
        middle_hours=np.arange(30) * 0.5 + 0.25,
        clear_sky=np.repeat(np.asarray(clear), 6),
    )
    unbounded = spline.segment_system(
        widths=np.full(5, 3.0),
        positions=[np.arange(6) * 0.5 + 0.25] * 5,
        weights=[np.full(6, 1 / 6)] * 5,
    )
    rhs = np.zeros((15, 2))
    rhs[:5] = np.column_stack([means_w, bright]) / np.asarray(clear)[:, None]
    coefficients = np.linalg.solve(unbounded, rhs)
    x = np.arange(6) * 0.5 + 0.25
    raw = np.concatenate(
        [
            coefficients[3 * j, 0] * x**2
            + coefficients[3 * j + 1, 0] * x
            + coefficients[3 * j + 2, 0]
            for j in range(5)
        ]
    )
    raw_bright = np.concatenate(
        [
            coefficients[3 * j, 1] * x**2
            + coefficients[3 * j + 1, 1] * x
            + coefficients[3 * j + 2, 1]
            for j in range(5)
        ]
    )
    shifted = raw.copy()
    shifted[12:18] = clip_and_shift(csi=raw[12:18], target=means_w[2] / clear[2])
    values = dark.values[:, 0]
    csi = values / np.repeat(np.asarray(clear), 6)
    error = float(np.abs(values.reshape(5, 6).mean(axis=1) - means_w).max())
    excess_qp = max(edge_excess_at(csi=csi, edge=12), edge_excess_at(csi=csi, edge=18))
    excess_shift = max(edge_excess_at(csi=shifted, edge=12), edge_excess_at(csi=shifted, edge=18))
    bright_error = float(
        np.abs(dark.values[:, 1] - raw_bright * np.repeat(np.asarray(clear), 6)).max()
    )
    print(
        f"4. dark window: the quadratic spline's smallest index {raw.min():.3f}; with the bound "
        f"the smallest half-hour is {values.min():.3g} W/m2, window means kept to {error:.1e} "
        f"W/m2, {dark.clipped} window and {dark.bounded_segments} segment bound; the largest "
        f"index excess at the bound window's edges is {excess_qp:+.4f} (clip-and-shift "
        f"{excess_shift:+.4f}); the unbounded member differs from its quadratic spline by "
        f"{bright_error:.1e} W/m2",
        flush=True,
    )
    assert raw.min() < 0, "the case does not make the spline dip below zero"
    assert values.min() >= 0, "the bound left a negative half-hour"
    assert error < 1e-9, "the bound changed a window's mean"
    assert dark.clipped == 1, "the clipped count is wrong"
    assert dark.bounded_segments == 1, "the bounded segment count is wrong"
    assert excess_qp < 0.5 * excess_shift, "the bound window still steps at its edges"
    assert bright_error < 1e-9, "a member whose spline stays positive was changed"
    check_programme_optimal()


def check_programme_optimal() -> None:
    """Run check 4b: the active-set method matches a general solver on random segments."""
    rng = np.random.default_rng(seed=743)
    worst_gap = worst_mean = 0.0
    total_fallbacks = 0
    for case in range(QP_CASES):
        n_windows = int(rng.integers(2, 7))
        n = 6 * n_windows
        clear = np.abs(rng.normal(500.0, 200.0, n))
        clear[: int(rng.integers(0, 3))] = 0.0
        window_index = np.repeat(np.arange(n_windows), 6)
        weights = clear / np.bincount(window_index, weights=clear)[window_index]
        targets = rng.uniform(0.0, 1.0, n_windows)
        dim = int(rng.integers(n_windows))
        targets[dim] = rng.uniform(0.0, 0.02)
        if case % 4 == 0:
            # Two neighbouring windows with no shortwave: every bound on them binds at once.
            targets[dim : dim + 2] = 0.0
        sunlit = clear > 0
        csi, fallbacks = spline.minimum_curvature(
            targets=targets, window_index=window_index, weights=weights, sunlit=sunlit
        )
        total_fallbacks += fallbacks
        difference = np.diff(np.eye(n), n=2, axis=0)
        means = np.zeros((n_windows, n))
        means[window_index, np.arange(n)] = weights
        reference = optimize.minimize(
            lambda v, d=difference: float(((d @ v) ** 2).sum()),
            targets[window_index],
            jac=lambda v, d=difference: 2 * d.T @ (d @ v),
            method="SLSQP",
            constraints=[
                {"type": "eq", "fun": lambda v, a=means, t=targets: a @ v - t},
                {"type": "ineq", "fun": lambda v, s=sunlit: v[s]},
            ],
            options={"ftol": 1e-14, "maxiter": 1000},
        )
        mine = float(((difference @ csi) ** 2).sum())
        worst_gap = max(worst_gap, (mine - reference.fun) / max(reference.fun, 1e-12))
        worst_mean = max(worst_mean, float(np.abs(means @ csi - targets).max()))
        assert csi[sunlit].min() >= 0, "the programme left a negative sunlit half-hour"
    print(
        f"4b. on {QP_CASES} random segments the active-set method's curvature exceeds SLSQP's by "
        f"at most {worst_gap:.1e} (relative); means kept to {worst_mean:.1e}; "
        f"{total_fallbacks} least-squares fallbacks",
        flush=True,
    )
    assert worst_gap < 1e-6, "the active-set method is not optimal"
    assert worst_mean < 1e-9, "the programme changed a window's mean"


def check_night_break() -> None:
    """Run check 9: a spline does not cross a night between two windows that pass the floor."""
    middle = np.arange(24) * 0.5 + 0.25
    clear_h = np.where(middle < 3.0, 300.0 * (3.0 - middle) / 3.0, 0.0)
    clear_h += np.where(middle > 9.0, 300.0 * (middle - 9.0) / 3.0, 0.0)
    clear_h = np.where((middle > 3.0) & (middle < 9.0), 0.0, clear_h)

    def run(first: float) -> spline.SplineResult:
        return spline.mean_preserving_spline(
            window_start_hours=np.array([0.0, 6.0]),
            window_end_hours=np.array([6.0, 12.0]),
            native=np.array([[first], [60.0]]),
            window_of=np.repeat(np.arange(2), 12),
            middle_hours=middle,
            clear_sky=clear_h,
        )

    one, two = run(40.0), run(5.0)
    assert one.spline_windows == 2, "the case's windows do not pass the floor"
    assert np.array_equal(one.values[12:], two.values[12:]), "a spline crossed the night"
    print("9. a night between two windows that pass the floor ends the spline", flush=True)


def check_bounds_floor_gaps() -> None:
    """Run checks 5 to 7 on small hand-made runs."""
    floor = simple_run(native_means=[10.0, 400.0, 500.0, 3.0], clear=[8.0, 600.0, 700.0, 0.0])
    dawn = floor.values[:6, 0]
    night = floor.values[18:, 0]
    assert np.allclose(dawn, 10.0), "a window below the floor did not keep a constant index"
    assert np.allclose(night, 3.0), "a window with no sunlight did not keep its mean"
    assert floor.floor_windows == 2, "the floor windows were miscounted"
    assert floor.spline_windows == 2, "the spline windows were miscounted"
    print(
        "5. windows below the clear-sky floor keep a constant index; a dark window keeps its mean",
        flush=True,
    )

    gap_a = simple_run(
        native_means=[200.0, 500.0, float("nan"), 400.0, 100.0], clear=[300, 700, 800, 700, 300]
    )
    gap_b = simple_run(
        native_means=[200.0, 500.0, float("nan"), 50.0, 280.0], clear=[300, 700, 800, 700, 300]
    )
    assert np.isnan(gap_a.values[12:18]).all(), "a missing window was filled"
    assert np.allclose(gap_a.values[:12], gap_b.values[:12], rtol=0, atol=0), (
        "values after a gap changed the half-hours before it"
    )
    assert np.allclose(gap_a.values[18:].reshape(2, 6).mean(axis=1), [400.0, 100.0]), (
        "a window after the gap lost its mean"
    )
    print(
        "6. a missing window stays missing; nothing crosses it; windows after it keep their means",
        flush=True,
    )

    stamps, native, _ = synthetic.synthetic_native()
    second = INIT + timedelta(days=1)
    both = pl.concat(
        [
            stamps,
            stamps.with_columns(
                idx=pl.col("idx") + stamps.height,
                init_time=pl.lit(second, dtype=stamps.schema["init_time"]),
                valid_time=pl.col("valid_time") + timedelta(days=1),
            ),
        ]
    )
    kwargs = {
        "time_series_id": 1,
        "latitude": synthetic.LATITUDE,
        "longitude": synthetic.LONGITUDE,
    }
    keys_alone, alone = inputs.spline_resample_ghi(ghi_p=native, keys=stamps, **kwargs)
    keys_both, together = inputs.spline_resample_ghi(
        ghi_p=np.concatenate([native, native[::-1] * 0.3]), keys=both, **kwargs
    )
    first_run = keys_both.filter(pl.col("init_time") == INIT)
    assert first_run.select("time").equals(keys_alone.select("time")), "run keys differ"
    worst = float(np.abs(together[first_run["gidx"].to_numpy()] - alone).max())
    assert worst == 0.0, f"a second run changed the first run's values by {worst}"
    print("7. each run's spline uses its own windows only", flush=True)


def check_width_change() -> None:
    """Run check 8: no step where 3-hour windows give way to 6-hour windows in daylight."""
    # Lead 144 h of a 00 UTC run is midnight, so the synthetic run cannot test a daylit change of
    # width. This day has two 3-hour windows followed by two 6-hour windows, 06:00 to 24:00.
    start, end = np.array([0.0, 3.0, 6.0, 12.0]), np.array([3.0, 6.0, 12.0, 18.0])
    middle = np.arange(36) * 0.5 + 0.25
    clear_h = 900.0 * np.sin(np.pi * middle / 18.0)
    # The index stays high enough that the quadratic spline never needs the bound.
    index = 0.6 + 0.3 * np.sin(2 * np.pi * middle / 20.0)
    window_of = np.searchsorted(end, middle)
    native_w = np.array([(index * clear_h)[window_of == j].mean() for j in range(4)])
    widths = spline.mean_preserving_spline(
        window_start_hours=start,
        window_end_hours=end,
        native=native_w[:, None],
        window_of=window_of,
        middle_hours=middle,
        clear_sky=clear_h,
    )
    csi = widths.values[:, 0] / clear_h
    change = np.abs(np.diff(csi))
    at_switch = float(change[11])
    inside = float(np.delete(change, [5, 11, 23]).mean())
    print(
        f"8. index change where 3-hour windows give way to 6-hour windows {at_switch:.4f}, "
        f"inside the windows {inside:.4f} (truth {float(np.abs(np.diff(index)).mean()):.4f})",
        flush=True,
    )
    assert widths.bounded_segments == 0, "the case tests the bound, not the quadratic spline"
    assert at_switch <= 2 * inside, "the spline steps where the window width changes"


def line_frame(*, hours: np.ndarray, values: np.ndarray, source: str) -> pl.DataFrame:
    """Return long rows (source, member, hour, value) for the shown members."""
    return pl.concat(
        [
            pl.DataFrame(
                {
                    "source": SOURCE_LABELS[source],
                    "member": f"member {m}",
                    "hour": hours,
                    "value": values[:, m],
                }
            )
            for m in SHOWN_MEMBERS
        ]
    )


def index_panel(*, series: dict, day: int, title: str, edges: list[float]) -> charts.Panel:
    """Return one synthetic day's panel: the clear-sky index of three members by source."""
    times = series["times"]
    hours_from_init = (times - INIT).dt.total_minutes().to_numpy() / 60.0 - 0.25
    in_day = (hours_from_init >= 24 * day + 4) & (hours_from_init <= 24 * day + 20)
    clear = series["clear"][in_day]
    hours = hours_from_init[in_day] - 24 * day
    frame = pl.concat(
        [
            line_frame(hours=hours, values=series[name][in_day] / clear[:, None], source=name)
            for name in ("truth", "I", "S")
        ]
    )
    colours = alt.Scale(
        domain=list(SOURCE_LABELS.values()), range=[SOURCE_COLOURS[k] for k in SOURCE_LABELS]
    )
    lines = (
        alt.Chart(frame)
        .mark_line(strokeWidth=1.5, clip=True, aria=False)
        .encode(  # ty: ignore[unresolved-attribute]
            x=charts742.hour_axis(domain=(4, 20), values=[4, 8, 12, 16, 20], title="Hour of day"),
            y=alt.Y("value:Q", title="Clear-sky index"),
            color=alt.Color(
                "source:N", scale=colours, legend=alt.Legend(title=None, orient="top", labelLimit=0)
            ),
            detail=alt.Detail(["source:N", "member:N"]),
            strokeDash=alt.StrokeDash("source:N", legend=None),
        )
    )
    rules = (
        alt.Chart(pl.DataFrame({"hour": edges}))
        .mark_rule(color=ocf.BLACK_1, opacity=0.5, strokeDash=list(charts.DASH), aria=False)
        .encode(x="hour:Q")  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(lines, rules).properties(
        width=charts.CONTENT_WIDTH_PX - 90, height=charts742.PANEL_HEIGHT_PX, title=title
    )


def real_panels(*, row: dict) -> list[charts.Panel]:
    """Return the four real-day panels of member shortwave: production's upsampler, the spline."""
    store_cells = (
        pl.scan_delta(old.NWP_URI)
        .filter(pl.col("init_time") == common.ENS_START)
        .select("h3_index")
        .unique()
        .collect()["h3_index"]
        .to_list()
    )
    cell = old.nearest_cell(latitude=row["latitude"], longitude=row["longitude"], cells=store_cells)
    keys, ghi_p, _, _ = old.read_members(cell=cell)
    run_keys = keys.filter(pl.col("init_time").is_in(list(REAL_RUNS)))
    arguments = {
        "ghi_p": ghi_p,
        "keys": run_keys,
        "time_series_id": row["time_series_id"],
        "latitude": row["latitude"],
        "longitude": row["longitude"],
    }
    keys_i, values_i = e742.resample_ghi(**arguments)
    keys_s, values_s = inputs.spline_resample_ghi(**arguments)
    colours = alt.Scale(
        domain=[SOURCE_LABELS["I"], SOURCE_LABELS["S"]],
        range=[SOURCE_COLOURS["I"], SOURCE_COLOURS["S"]],
    )
    panels = []
    number = 0
    for run in REAL_RUNS:
        for day in REAL_DAYS:
            number += 1
            start = run + timedelta(days=day - 1)
            window = (pl.col("time") > start + timedelta(hours=4)) & (
                pl.col("time") <= start + timedelta(hours=20)
            )
            pieces = []
            for source, keys_x, values_x in (("I", keys_i, values_i), ("S", keys_s, values_s)):
                chosen = keys_x.filter((pl.col("init_time") == run) & window).sort("time")
                values = values_x[chosen["gidx"].to_numpy()]
                hours = chosen.select(hour=charts742.hours_of(column="time"))["hour"].to_numpy()
                pieces.append(
                    pl.concat(
                        [
                            line_frame(hours=hours, values=values, source=source),
                            pl.DataFrame(
                                {
                                    "source": SOURCE_LABELS[source],
                                    "member": "mean",
                                    "hour": hours,
                                    "value": values.mean(axis=1),
                                }
                            ),
                        ]
                    )
                )
            frame = pl.concat(pieces)
            x = charts742.hour_axis(
                domain=(4, 20), values=[4, 8, 12, 16, 20], title=charts742.MIDDLE_TITLE
            )
            y = alt.Y("value:Q", title="Shortwave (W/m2)")
            color = alt.Color(
                "source:N", scale=colours, legend=alt.Legend(title=None, orient="top", labelLimit=0)
            )
            members = (
                alt.Chart(frame.filter(pl.col("member") != "mean"))
                .mark_line(opacity=0.45, strokeWidth=0.9, clip=True, aria=False)
                .encode(x=x, y=y, color=color, detail=alt.Detail(["source:N", "member:N"]))  # ty: ignore[unresolved-attribute]
            )
            mean = (
                alt.Chart(frame.filter(pl.col("member") == "mean"))
                .mark_line(strokeWidth=2.2, clip=True, aria=False)
                .encode(x=x, y=y, color=color, detail="source:N")  # ty: ignore[unresolved-attribute]
            )
            edges = EDGE_HOURS_3 if day * 24 <= common.THREE_HOURLY_UNTIL_HOURS else EDGE_HOURS_6
            rules = (
                alt.Chart(pl.DataFrame({"hour": edges}))
                .mark_rule(color=ocf.BLACK_1, opacity=0.5, strokeDash=list(charts.DASH), aria=False)
                .encode(x="hour:Q")  # ty: ignore[unresolved-attribute]
            )
            width_text = "3-hour" if day * 24 <= common.THREE_HOURLY_UNTIL_HOURS else "6-hour"
            panels.append(
                alt.layer(members, mean, rules).properties(
                    width=charts.CONTENT_WIDTH_PX - 90,
                    height=charts742.PANEL_HEIGHT_PX,
                    title=f"Real day {number}: day {day} of its run, {width_text} windows",
                )
            )
    return panels


def main() -> None:
    """Run the checks and draw the charts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--label", type=str, default="A", help="The private label of the farm.")
    parser.add_argument("--site", type=str, default=None, help="The farm by site code instead.")
    parser.add_argument("--no-real", action="store_true", help="Skip the real-day chart.")
    args = parser.parse_args()
    check_attributes()
    series = check_synthetic()
    check_bound()
    check_bounds_floor_gaps()
    check_width_change()
    check_night_break()
    folder = paths.CHART_DIR / "spline"
    charts742.save(
        folder=folder,
        chart=charts.figure(
            panels=[
                index_panel(
                    series=series,
                    day=1,
                    title="Synthetic day 2: 3-hour windows",
                    edges=EDGE_HOURS_3,
                ),
                index_panel(
                    series=series,
                    day=8,
                    title="Synthetic day 9: 6-hour windows",
                    edges=EDGE_HOURS_6,
                ),
            ],
            number=4,
            title="Clear-sky index of a synthetic run: production's upsampler and the spline",
            subtitle=[
                (
                    "Three of 51 synthetic members at 53 degrees north near midsummer. Black: the "
                    "smooth index whose window means are the inputs. Each half-hour is drawn at "
                    "its middle. Dashed rules: edges of the weather forecast's native windows. "
                    "Daylight hours only."
                ),
            ],
            figure_planning=None,
        ),
        name="synthetic_index",
    )
    if args.no_real:
        return
    sites = pv_sites()
    labels = paths.farm_labels()
    if args.site is not None:
        row = sites.filter(pl.col("site") == args.site).row(0, named=True)
    else:
        by_label = {letter: series_id for series_id, letter in labels.items()}
        row = sites.filter(pl.col("time_series_id") == by_label[args.label]).row(0, named=True)
    label = f"Solar farm {labels[row['time_series_id']]}"
    charts742.save(
        folder=folder,
        chart=charts.figure(
            panels=real_panels(row=row),
            number=5,
            title="Half-hourly shortwave on four real days: production's upsampler and the spline",
            subtitle=[
                (
                    f"{label}, ECMWF ensemble, two 00 UTC runs from the summer before the "
                    "backtest year. Thin lines: 3 of 51 members. Bold: member mean. Each "
                    "half-hour is drawn at its middle. Dashed rules: edges of the native "
                    "windows. Both methods keep every window's mean. Daylight hours only."
                ),
            ],
            figure_planning=None,
        ),
        name="real_shortwave",
    )


if __name__ == "__main__":
    main()
