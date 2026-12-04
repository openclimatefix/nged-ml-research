"""Known-answer checks of experiment 744's methods, and their match with production's code.

Runs before any score is computed, and exits non-zero if any check fails:

1. **Production match, synthetic.** A synthetic ENS run (85 stamps, 3 members, 2 sites, with a
   missing shortwave window and a missing longwave window) goes through `ml_core`'s own
   `_upsample_nwp_to_half_hourly` and through this folder's SW-P, LW-P, PR-P, and IN-L; the two
   must agree to 1e-6 (relative to each variable's scale) at every half-hour.
2. **Production match, real.** The same comparison on one stored ENS run at 3 cells, all members.
3. **Known answers.** Window means kept exactly by SW-P, SW-S, LW-S, PR-M, and the step-holds,
   and to `RESCALE_TOLERANCE` by SW-R; no negative value from any shortwave method or PR-M; dry
   windows dry under PR-M; IN-L, IN-H, IN-A, and IN-C reproduce a straight line; LW-L and LW-P
   reproduce a straight line inside the anchor range; a constant clear-sky index comes back from
   every shortwave method; `knot_terms` returns hand-computed values.
4. **Imported attributes.** Every attribute a script of this folder reads from an imported
   experiment module exists.
5. **No look-ahead.** With the ENS reader patched to add an altered copy of the previous run's
   rows, and every truth outside the run's span altered, Test 2's `run_one` writes the same four
   tables; with every truth altered, the knot, window, and bound tables are unchanged.

It writes `checks.json` (the code stamp and the failed checks), which `e00744_report.py` reads.

Run it through this folder's `e00744_run.sh`, which puts this folder and experiment 743's on
`PYTHONPATH`:

```bash
ml-experiments/00744-*/e00744_run.sh 8G e00744_check.py [--real-run 2025-07-01]
```
"""

import argparse
import ast
import importlib
import json
import shutil
import sys
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from typing import Final

import e00744_common as common
import e00744_interp as interp
import e00744_test2 as test2
import numpy as np
import polars as pl
from contracts.weather_schemas import ECMWF_ENS_LEAD_TIME_HOURS
from ml_core.features._nwp import _upsample_nwp_to_half_hourly

SW: Final[str] = "downward_short_wave_radiation_flux_surface"
LW: Final[str] = "downward_long_wave_radiation_flux_surface"
PR: Final[str] = "precipitation_surface"
INSTANT: Final[tuple[str, ...]] = (
    "temperature_2m",
    "dew_point_temperature_2m",
    "pressure_surface",
    "wind_u_10m",
    "wind_v_10m",
    "wind_u_100m",
    "wind_v_100m",
)
TOLERANCE: Final[float] = 1e-6
SITES: Final[dict[int, tuple[float, float]]] = {1: (52.0, -2.0), 2: (50.6, -4.2)}
FAILURES: list[str] = []


def check(condition: bool, message: str) -> None:
    """Record a failed check."""
    print(("ok   " if condition else "FAIL ") + message, flush=True)
    if not condition:
        FAILURES.append(message)


def synthetic_run(*, run: datetime, members: int, seed: int) -> pl.DataFrame:
    """Return a synthetic native ENS run at the two sites, in production's units and dtypes."""
    rng = np.random.default_rng(seed)
    stamps = np.array(ECMWF_ENS_LEAD_TIME_HOURS, dtype=np.float64) + common.hours_at(run)
    rows = []
    for site, (lat, lon) in SITES.items():
        grid = interp.grid_of(stamps=stamps)
        clear = common.clear_sky(ends_hours=grid.ends, latitude=lat, longitude=lon)
        window_clear = np.add.reduceat(clear, grid.first_half_hour) / grid.counts
        for member in range(members):
            csi = rng.uniform(0.05, 1.2, size=len(window_clear))
            sw = np.concatenate([[np.nan], window_clear * csi])
            sw[20] = np.nan
            lw = np.concatenate(
                [[np.nan], 300 + 30 * np.sin(np.arange(84) / 5) + rng.normal(0, 5, 84)]
            )
            lw[40] = np.nan
            pr = np.concatenate(
                [[np.nan], np.where(rng.uniform(size=84) < 0.4, 0.0, rng.exponential(1e-4, 84))]
            )
            frame = {
                "time_series_id": np.full(len(stamps), site, dtype=np.int64),
                "ensemble_member": np.full(len(stamps), member, dtype=np.int64),
                "valid_time": common.times_of(stamps),
                SW: sw,
                LW: lw,
                PR: pr,
            }
            for k, column in enumerate(INSTANT):
                frame[column] = 10 * k + np.cumsum(rng.normal(0, 1, len(stamps)))
            rows.append(pl.DataFrame(frame))
    return pl.concat(rows).with_columns(
        nwp_init_time=pl.lit(run).cast(pl.Datetime("us", "UTC")),
        **{c: pl.col(c).fill_nan(None).cast(pl.Float32) for c in (SW, LW, PR, *INSTANT)},
    )


def production_match(*, native: pl.DataFrame, coordinates: pl.DataFrame, label: str) -> None:
    """Compare SW-P, LW-P, PR-P, and IN-L with `ml_core`'s upsampler on one native frame."""
    produced = (
        _upsample_nwp_to_half_hourly(native.lazy(), solar_coordinates=coordinates.lazy())
        .collect()
        .sort("time_series_id", "ensemble_member", "valid_time")
    )
    worst: dict[str, float] = {}
    complete = True
    for (site, member), part in native.sort("valid_time").group_by(
        "time_series_id", "ensemble_member"
    ):
        stamps = common.hours_of(part["valid_time"])
        grid = interp.grid_of(stamps=stamps)
        lat, lon = coordinates.filter(pl.col("time_series_id") == site).row(0)[1:]
        clear = common.clear_sky(ends_hours=grid.ends, latitude=lat, longitude=lon)
        frame = interp.shortwave_frame(grid=grid, clear_sky=clear)

        def column(name: str, part: pl.DataFrame = part) -> np.ndarray:
            return part[name].cast(pl.Float64).fill_null(np.nan).to_numpy()[:, None]

        mine = {
            SW: interp.shortwave_production(grid=grid, frame=frame, native=column(SW)[1:]),
            LW: interp.midpoint_curve(grid=grid, native=column(LW)[1:], kind="pchip"),
            PR: interp.precipitation_production(grid=grid, stamp_values=column(PR)),
        }
        for name in INSTANT:
            mine[name] = interp.instant(
                method="IN-L", stamps=stamps, values=column(name), query_hours=grid.ends
            )
        theirs = produced.filter(
            (pl.col("time_series_id") == site) & (pl.col("ensemble_member") == member)
        ).with_columns(hours=pl.col("valid_time").dt.epoch("s") / 3600.0)
        index = {h: i for i, h in enumerate(np.round(theirs["hours"].to_numpy(), 4))}
        rows = np.array([index.get(h, -1) for h in np.round(grid.ends, 4)])
        complete &= bool((rows >= 0).all())
        for name, values in mine.items():
            reference = theirs[name].cast(pl.Float64).fill_null(np.nan).to_numpy()[rows]
            scale = max(float(np.nanmax(np.abs(reference))), 1e-12)
            both_nan = np.isnan(reference) & np.isnan(values[:, 0])
            difference = np.where(both_nan, 0.0, np.abs(reference - values[:, 0]) / scale)
            worst[name] = max(
                worst.get(name, 0.0), float(np.nan_to_num(difference, nan=np.inf).max())
            )
    check(complete, f"{label}: production returns every half-hour of every site and member")
    for name, value in worst.items():
        check(
            value < TOLERANCE,
            f"{label}: {name} matches production (worst relative difference {value:.2e})",
        )


def known_answers() -> None:  # noqa: PLR0915
    """Check each method against answers known in advance."""
    rng = np.random.default_rng(1)
    start = common.hours_at(datetime(2025, 6, 1, tzinfo=UTC))
    stamps = start + np.array(ECMWF_ENS_LEAD_TIME_HOURS, dtype=np.float64)
    grid = interp.grid_of(stamps=stamps)
    clear = common.clear_sky(ends_hours=grid.ends, latitude=52.0, longitude=-2.0)
    frame = interp.shortwave_frame(grid=grid, clear_sky=clear)
    # A clear-sky index that wanders as real cloudiness does; an independent draw per window is
    # checked separately below, where SW-R may stop at its iteration limit.
    csi = np.clip(0.6 + np.cumsum(rng.normal(0, 0.15, size=(84, 4)), axis=0), 0.05, 1.1)
    sw = frame.window_clear_sky[:, None] * csi
    daylight = frame.window_clear_sky >= interp.DAYLIGHT_FLOOR_W_M2
    for method in interp.SHORTWAVE_METHODS:
        values = interp.shortwave(method=method, grid=grid, frame=frame, native=sw)
        check(bool((values >= -1e-9).all()), f"{method}: no negative half-hour")
        error = (
            np.abs(interp.window_means(grid=grid, half_hours=values) - sw)[daylight] / sw[daylight]
        )
        if method in ("hold", "SW-P", "SW-S"):
            check(
                float(error.max()) < 1e-9,
                f"{method}: keeps every daylight window's mean (worst {error.max():.1e})",
            )
        elif method == "SW-R":
            check(
                float(error.max()) < interp.RESCALE_TOLERANCE + 1e-9,
                f"SW-R: keeps every daylight window's mean to 0.1% (worst {error.max():.1e})",
            )
        else:
            print(f"     {method}: window-mean error up to {error.max():.1%} (not kept by design)")
    rough = frame.window_clear_sky[:, None] * rng.uniform(0.05, 1.1, size=(84, 4))
    values, iterations = interp.shortwave_smooth_rescale(grid=grid, frame=frame, native=rough)
    error = (
        np.abs(interp.window_means(grid=grid, half_hours=values) - rough)[daylight]
        / rough[daylight]
    )
    print(
        f"     SW-R on an independent index per window: {iterations} iterations, "
        f"worst {error.max():.2%}"
    )
    constant = frame.window_clear_sky[:, None] * np.full((84, 1), 0.7)
    for method in ("SW-L", "SW-H", "SW-S", "SW-R", "SW-P", "hold"):
        values = interp.shortwave(method=method, grid=grid, frame=frame, native=constant)[:, 0]
        sunlit = (clear > 0) & daylight[grid.window_of]
        check(
            bool(np.allclose(values[sunlit], 0.7 * clear[sunlit], rtol=1e-9, atol=1e-9)),
            f"{method}: a constant clear-sky index comes back unchanged",
        )
    lw = 300 + rng.normal(0, 10, size=(84, 3))
    for method in interp.LONGWAVE_METHODS:
        values = interp.longwave(method=method, grid=grid, native=lw)
        error = np.abs(interp.window_means(grid=grid, half_hours=values) - lw).max()
        if method in ("hold", "LW-S"):
            check(float(error) < 1e-8, f"{method}: keeps every window's mean (worst {error:.1e})")
    line = (5.0 + 0.1 * (grid.window_start + grid.window_end) / 2 - 0.1 * start)[:, None]
    for method in ("LW-L", "LW-P"):
        values = interp.longwave(method=method, grid=grid, native=line)[:, 0]
        expected = 5.0 + 0.1 * (grid.middles - start)
        inside = (grid.middles >= (stamps[0] + stamps[1]) / 2) & (
            grid.middles <= (stamps[-2] + stamps[-1]) / 2
        )
        check(
            bool(np.allclose(values[inside], expected[inside], atol=1e-9)),
            f"{method}: reproduces a straight line",
        )
    pr = np.where(rng.uniform(size=(84, 3)) < 0.4, 0.0, rng.exponential(0.5, size=(84, 3)))
    values = interp.precipitation(
        method="PR-M", grid=grid, native=pr, first_stamp_value=np.full(3, np.nan)
    )
    check(bool((values >= -1e-12).all()), "PR-M: no negative half-hour")
    error = np.abs(interp.window_means(grid=grid, half_hours=values) - pr).max()
    check(float(error) < 1e-8, f"PR-M: keeps every window's mean (worst {error:.1e})")
    dry = (pr < interp.DRY_MM_PER_HOUR)[grid.window_of]
    check(bool((values[dry] == 0).all()), "PR-M: dry windows stay dry")
    for method in ("PR-P", "PR-L"):
        values = interp.precipitation(
            method=method, grid=grid, native=pr, first_stamp_value=np.full(3, np.nan)
        )
        leak = (values[dry] > interp.DRY_MM_PER_HOUR).mean()
        print(f"     {method}: rains in {leak:.0%} of dry half-hours (expected above zero)")
    straight = (2.0 + 0.3 * (stamps - start))[:, None] * np.ones((1, 2))
    query = np.linspace(stamps[0], stamps[-1], 997)
    for method in ("IN-L", "IN-H", "IN-A", "IN-C"):
        values = interp.instant(method=method, stamps=stamps, values=straight, query_hours=query)
        check(
            bool(np.allclose(values, (2.0 + 0.3 * (query - start))[:, None], atol=1e-9)),
            f"{method}: reproduces a straight line",
        )
    hold = interp.instant(
        method="hold", stamps=stamps, values=straight, query_hours=stamps[1:] - 0.5
    )
    check(bool(np.allclose(hold, straight[1:])), "hold: a query takes its window's end-stamp value")
    # knot_terms on a hand-made series: a unit step between samples 3 and 4, a corner at sample 7.
    series = np.array([0, 0, 0, 0, 1, 1, 1, 1, 2, 3, 4, 5], dtype=float)[:, None]
    positions = np.arange(12, dtype=float)
    terms = interp.knot_terms(values=series, positions=positions, knots=np.array([3.5, 7.0]))
    check(bool(np.allclose(terms.change[:, 0], [1.0, 1.0])), "knot_terms: change")
    check(
        bool(np.allclose(terms.neighbour_change[:, 0], [0.0, 0.5])),
        "knot_terms: neighbouring change",
    )
    check(bool(np.allclose(terms.corner[:, 0], [1.0, 1.0])), "knot_terms: corner")
    check(
        bool(np.allclose(terms.neighbour_corner[:, 0], [0.0, 0.0])),
        "knot_terms: neighbouring corner",
    )


def _sorted(frame: pl.DataFrame) -> pl.DataFrame:
    """Return a table with its columns and rows in a fixed order, for comparison."""
    keys = sorted(frame.columns)
    return frame.select(keys).sort(keys, nulls_last=True)


def _same_tables(*, first: Path, second: Path, names: tuple[str, ...]) -> bool:
    """Return whether two Test 2 run folders hold identical tables of the given names."""
    for name in names:
        a, b = first / f"{name}.parquet", second / f"{name}.parquet"
        if a.exists() != b.exists():
            return False
        if a.exists() and not _sorted(pl.read_parquet(a)).equals(_sorted(pl.read_parquet(b))):
            return False
    return True


def look_ahead(*, day: date) -> None:
    """Check that Test 2 reads only its own run's rows, and that its interpolation reads no truth.

    The ENS reader is patched to return, beside the run's own rows, an altered copy of the previous
    day's run (whose valid times overlap the run's), and the truths are altered: first only outside
    the run's 0 to 360 h span, where every one of the run's tables must be unchanged; then
    everywhere, where the knot, window, and bound tables, which read no truth, must be unchanged.
    """
    run = datetime(day.year, day.month, day.day, tzinfo=UTC)
    other = run - timedelta(days=1)
    points = test2.points_table(sites=["A", "W1"])
    sarah = pl.DataFrame(
        {"site": [], "time": [], "ghi": []},
        schema={"site": pl.String, "time": pl.Datetime("us", "UTC"), "ghi": pl.Float64},
    )
    truth = test2.truth_tables(points=points, sarah=sarah)
    end = run + timedelta(hours=360)

    def altered_truth(*, everywhere: bool) -> dict[tuple[str, str], dict[str, pl.DataFrame]]:
        outside = (pl.col("time") <= run) | (pl.col("time") > end)
        where = pl.lit(value=True) if everywhere else outside
        return {
            key: {
                name: frame.with_columns(
                    value=pl.when(where).then(pl.col("value") * 3 + 1).otherwise(pl.col("value"))
                )
                for name, frame in tables.items()
            }
            for key, tables in truth.items()
        }

    original_reader = common.read_ens_run

    def mixed_reader(*, run: datetime, cells: list[int]) -> pl.DataFrame:
        own = original_reader(run=run, cells=cells)
        previous = original_reader(run=other, cells=cells)
        numeric = [c for c in common.ENS_COLUMNS if c in previous.columns]
        previous = previous.with_columns(**{c: pl.col(c) * 3 + 1 for c in numeric})
        return pl.concat([own, previous], how="vertical_relaxed")

    root = common.scratch_or_data(smoke=True) / "check_look_ahead"
    shutil.rmtree(root, ignore_errors=True)
    folders = {name: root / name for name in ("plain", "outside", "everywhere")}
    test2.run_one(run=run, points=points, truth=truth, folder=folders["plain"], stamp="check")
    common.read_ens_run = mixed_reader  # ty: ignore[invalid-assignment]
    try:
        test2.run_one(
            run=run,
            points=points,
            truth=altered_truth(everywhere=False),
            folder=folders["outside"],
            stamp="check",
        )
        test2.run_one(
            run=run,
            points=points,
            truth=altered_truth(everywhere=True),
            folder=folders["everywhere"],
            stamp="check",
        )
    finally:
        common.read_ens_run = original_reader
    run_folder = f"run={day}"
    check(
        _same_tables(
            first=folders["plain"] / run_folder,
            second=folders["outside"] / run_folder,
            names=("knots", "windows", "bounds", "errors"),
        ),
        "look-ahead: another run's rows and truths outside the run's span change no table",
    )
    check(
        _same_tables(
            first=folders["plain"] / run_folder,
            second=folders["everywhere"] / run_folder,
            names=("knots", "windows", "bounds"),
        ),
        "look-ahead: truths altered everywhere change no knot, window, or bound table",
    )
    check(
        not _same_tables(
            first=folders["plain"] / run_folder,
            second=folders["everywhere"] / run_folder,
            names=("errors",),
        ),
        "look-ahead: the test has power (altering the truths everywhere changes the errors)",
    )
    shutil.rmtree(root, ignore_errors=True)


def imported_attributes() -> None:
    """Check that every attribute this folder's scripts read from an imported module exists."""
    here = Path(__file__).resolve().parent
    for path in sorted(here.glob("e00744_*.py")):
        tree = ast.parse(path.read_text())
        aliases: dict[str, str] = {}
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for name in node.names:
                    if name.name.startswith("e00"):
                        aliases[name.asname or name.name] = name.name
        missing = []
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id in aliases
            ):
                try:
                    module = importlib.import_module(aliases[node.value.id])
                except ImportError:
                    continue
                if not hasattr(module, node.attr):
                    missing.append(f"{node.value.id}.{node.attr}")
        check(not missing, f"imported attributes exist in {path.name}: missing {missing}")


def real_run(*, day: date) -> None:
    """Compare SW-P, LW-P, PR-P, and IN-L with production on one stored run at 3 cells."""
    run = datetime(day.year, day.month, day.day, tzinfo=UTC)
    points = common.with_cells(common.farm_points()).head(3)
    frame = common.read_ens_run(run=run, cells=points["h3_index"].to_list()).drop("init_time")
    # Production's own units: precipitation and pressure back to the store's.
    frame = frame.with_columns(
        precipitation_surface=pl.col(PR) / common.SECONDS_PER_HOUR,
        pressure_surface=pl.col("pressure_surface") * 100.0,
    )
    ids = {cell: i for i, cell in enumerate(points["h3_index"].to_list(), start=1)}
    native = (
        frame.with_columns(
            time_series_id=pl.col("h3_index").replace_strict(ids, return_dtype=pl.Int64),
            ensemble_member=pl.col("ensemble_member").cast(pl.Int64),
            nwp_init_time=pl.lit(run).cast(pl.Datetime("us", "UTC")),
        )
        .drop("h3_index")
        .with_columns(**{c: pl.col(c).cast(pl.Float32) for c in (SW, LW, PR, *INSTANT)})
    )
    coordinates = pl.DataFrame(
        {
            "time_series_id": list(ids.values()),
            "latitude": points["latitude"].to_list(),
            "longitude": points["longitude"].to_list(),
        }
    )
    production_match(native=native, coordinates=coordinates, label=f"real run {day}")


def main() -> None:
    """Run every check; exit 1 if any fails."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--real-run", type=date.fromisoformat, default=date(2025, 7, 1))
    parser.add_argument("--look-ahead-run", type=date.fromisoformat, default=date(2025, 6, 17))
    parser.add_argument(
        "--smoke", action="store_true", help="write the record to the scratch folder"
    )
    args = parser.parse_args()
    run = datetime(2025, 6, 20, tzinfo=UTC)
    native = synthetic_run(run=run, members=3, seed=0)
    coordinates = pl.DataFrame(
        {
            "time_series_id": list(SITES),
            "latitude": [v[0] for v in SITES.values()],
            "longitude": [v[1] for v in SITES.values()],
        }
    )
    production_match(native=native, coordinates=coordinates, label="synthetic run")
    winter = synthetic_run(run=run - timedelta(days=180), members=2, seed=3)
    production_match(native=winter, coordinates=coordinates, label="synthetic winter run")
    known_answers()
    imported_attributes()
    look_ahead(day=args.look_ahead_run)
    real_run(day=args.real_run)
    print(f"{len(FAILURES)} checks failed", flush=True)
    record = common.scratch_or_data(smoke=args.smoke) / "checks.json"
    record.write_text(
        json.dumps({"code_stamp": common.code_stamp(), "failures": FAILURES}, indent=2)
    )
    sys.exit(1 if FAILURES else 0)


if __name__ == "__main__":
    main()
