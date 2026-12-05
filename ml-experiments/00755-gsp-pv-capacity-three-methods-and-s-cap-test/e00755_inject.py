"""Experiment 755: recovery calibration by injecting a metered farm into the grid supply point.

Each method's recovery is re-measured at the grid supply point by adding a metered farm's output to
the readings: `y_inj = y - M * farm_norm(t)`, because solar lowers metered demand, with `M` of 20 MW
and 40 MW. The farm's normalised output is experiment 405's `farm_norm_series` (the farm's
power over its 99th percentile, NaN in a dropout). A half-hour where the farm has a gap is
dropped from the
injected run and from its uninjected twin, so the two fits read the same rows.

**Recovery** is `(C_inj - C_twin) / M` per farm, size, window, series, and (for the probe) seed. A
**placebo** replaces the farm's series by its smoothed day-of-year profile plus the anomaly of
another day of the same calendar month (experiments 474 and 621); it keeps the season and the time
of day and breaks the day-to-day weather link. **Energy recovery** is the capacity change times the
window's summed fleet shape, over the injected farm energy.

**Privacy.** The farms are NGED metered generators. An injected reading minus the published reading
equals `M * farm_norm`, so no series from an injected run may leave the private data folder. This
module therefore writes only scalars: one row per fit in `capacity/recoveries_<method>.parquet`
(private, with the farm label and the distance band) and pooled scalars in
`capacity/recovery_pooled.json`. `assert_scalar_columns` refuses a frame with a list column.

Usage: `python e00755_convex.py inject` or `python e00755_probe.py inject`.
"""

import json
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from typing import Final, Literal

import e00755_common as common
import e00755_convex as convex
import e00755_inputs as inputs
import numpy as np
import polars as pl

MethodType = Literal["convex", "probe"]
FARM_NIGHT_HOURS: Final[tuple[int, int]] = (5, 20)
"""A half-hour the farm file lacks, with the hour before 5 or after 20, is night and reads 0."""
EARTH_RADIUS_KM: Final[float] = 6371.0
DISTANCE_BANDS_KM: Final[tuple[float, float]] = (15.0, 30.0)
PLACEBO_MW: Final[float] = common.INJECTION_MW[0]


@dataclass(frozen=True)
class Job:
    """One fit of the injection grid.

    Attributes:
        method: `convex` or `probe`.
        series: 28 or 27.
        season_year: The window's season-year.
        farm: The farm's anonymous label.
        kind: `real`, `placebo`, or `twin`.
        mw: The injected size (0 for a twin).
        shuffle: The placebo shuffle (0 otherwise).
    """

    method: MethodType
    series: int
    season_year: int
    farm: str
    kind: Literal["real", "placebo", "twin"]
    mw: float
    shuffle: int


def farm_on_grid(*, site: inputs.SiteData, farm: str) -> np.ndarray:
    """Return a farm's normalised output at the site's half-hours: NaN in a gap, 0 at night.

    Args:
        site: The series' arrays (end-labelled stamps).
        farm: The farm's anonymous label.

    Returns:
        The farm's power over its 99th percentile on the site's grid.
    """
    import e00405_prep as prep  # ty: ignore[unresolved-import]

    # Timestamp convention (checked): experiment 39's `frame.parquet` stamps the farm power with
    # `half_hour_end_time`, the END of the half-hour, the same as this frame. Experiment 39's own
    # timestamp scan peaked at a shift of zero, and the correlation of each of the four farms'
    # normalised output with this frame's series 28 `s_ac` is highest at a shift of zero
    # (0.80 to 0.88, against at most 0.84 at plus or minus one half-hour). So no shift is applied.
    times_us, values = prep.farm_norm_series(farm=farm)
    query = site.time.astype("datetime64[us]").astype(np.int64)
    position = np.clip(np.searchsorted(times_us, query), 0, len(times_us) - 1)
    found = times_us[position] == query
    out = np.where(found, values[position], np.nan)
    hour = (query // 3_600_000_000) % 24
    night = (hour < FARM_NIGHT_HOURS[0]) | (hour > FARM_NIGHT_HOURS[1])
    return np.where(~found & night, 0.0, out)


def injected_target(*, site: inputs.SiteData, series: np.ndarray, mw: float) -> np.ndarray:
    """Return the readings minus `mw` times the farm series, NaN where the series is NaN."""
    return np.where(np.isfinite(series), site.y - mw * np.nan_to_num(series, nan=0.0), np.nan)


def twin_target(*, site: inputs.SiteData, norm: np.ndarray) -> np.ndarray:
    """Return the readings restricted to the half-hours where the farm has a value."""
    return np.where(np.isfinite(norm), site.y, np.nan)


def day_slot_arrays(*, site: inputs.SiteData) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return per-row day number (since the epoch), day of year, and slot (0 to 47)."""
    day = (site.time - np.timedelta64(30, "m")).astype("datetime64[D]").astype(np.int64)
    return day, np.minimum(site.day_of_year, 365), site.slot


def day_of_year_profile(*, site: inputs.SiteData, series: np.ndarray) -> np.ndarray:
    """Return the series' mean by day of year and slot, smoothed over 7 days either side.

    The profile reads only rows up to `SELECTION_END` (end-labelled stamps), because the placebo
    feeds the gate that sets the entering paths, and a later row would let data after the
    selection months choose the profile.
    """
    _, doy, slot = day_slot_arrays(site=site)
    total = np.zeros((366, 48))
    count = np.zeros((366, 48))
    ok = np.isfinite(series) & (site.time <= common.np_us(moment=common.SELECTION_END))
    np.add.at(total, (doy[ok], slot[ok]), series[ok])
    np.add.at(count, (doy[ok], slot[ok]), 1.0)
    kernel_total = np.zeros_like(total)
    kernel_count = np.zeros_like(count)
    for shift in range(-common.PROFILE_HALF_WINDOW_DAYS, common.PROFILE_HALF_WINDOW_DAYS + 1):
        kernel_total += np.roll(total, shift, axis=0)
        kernel_count += np.roll(count, shift, axis=0)
    table = np.divide(kernel_total, kernel_count, out=np.zeros_like(total), where=kernel_count > 0)
    return table[doy, slot]


def shuffled_placebo(
    *, site: inputs.SiteData, norm: np.ndarray, profile: np.ndarray, seed: int
) -> np.ndarray:
    """Return the profile plus the anomaly of another day of the same calendar month.

    Days are permuted within each calendar month, so the placebo keeps the season and the time of
    day and loses only the day-to-day weather link. A half-hour where `norm` is NaN stays NaN.
    """
    day_number, _, slot = day_slot_arrays(site=site)
    month = (site.time - np.timedelta64(30, "m")).astype("datetime64[M]").astype(np.int64)
    anomaly = norm - profile
    first = day_number.min()
    n_days = day_number.max() - first + 1
    grid_anomaly = np.full((n_days, 48), np.nan)
    grid_anomaly[day_number - first, slot] = anomaly
    day_month = np.full(n_days, -1)
    day_month[day_number - first] = month
    mapping = np.arange(n_days)
    rng = np.random.default_rng(seed)
    for value in np.unique(day_month[day_month >= 0]):
        members = np.flatnonzero(day_month == value)
        mapping[members] = rng.permutation(members)
    shuffled = grid_anomaly[mapping[day_number - first], slot]
    shuffled = np.where(np.isfinite(shuffled), shuffled, np.nan_to_num(anomaly, nan=0.0))
    return np.where(np.isfinite(norm), np.clip(profile + shuffled, 0.0, None), np.nan)


def distance_band(*, site_label: str, farm: str) -> str:
    """Return a coarse distance band between a grid supply point and a farm (private use only)."""
    from studies.pv_dataset import pv_sites

    latitude, longitude = inputs.coordinates()[site_label]
    row = next(r for r in pv_sites().to_dicts() if r["site"] == farm)
    p1, p2 = np.radians(latitude), np.radians(row["latitude"])
    dp = p2 - p1
    dl = np.radians(row["longitude"] - longitude)
    a = np.sin(dp / 2) ** 2 + np.cos(p1) * np.cos(p2) * np.sin(dl / 2) ** 2
    km = float(2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(a)))
    low, high = DISTANCE_BANDS_KM
    return "under 15 km" if km < low else "15 to 30 km" if km < high else "30 km or more"


def jobs_for(*, method: MethodType) -> list[Job]:
    """Return the injection grid of a method.

    The convex fit runs every farm, size, window, and series, plus `N_PLACEBO_CONVEX` placebo
    shuffles per farm, window, and series. The probe runs the same real grid, plus
    `N_PLACEBO_PROBE` placebo shuffles per window and series, each shuffle on the next farm in turn.
    Every farm, window, and series also has a twin.
    """
    jobs = []
    for series in common.SERIES:
        for season_year in common.INJECTION_WINDOWS:
            for farm in common.FARMS:
                jobs.append(Job(method, series, season_year, farm, "twin", 0.0, 0))
                jobs += [
                    Job(method, series, season_year, farm, "real", mw, 0)
                    for mw in common.INJECTION_MW
                ]
                if method == "convex":
                    jobs += [
                        Job(method, series, season_year, farm, "placebo", PLACEBO_MW, k)
                        for k in range(common.N_PLACEBO_CONVEX)
                    ]
            if method == "probe":
                jobs += [
                    Job(
                        method,
                        series,
                        season_year,
                        common.FARMS[k % len(common.FARMS)],
                        "placebo",
                        PLACEBO_MW,
                        k,
                    )
                    for k in range(common.N_PLACEBO_PROBE)
                ]
    return jobs


_SITES: dict[str, inputs.SiteData] = {}
_NORMS: dict[tuple[int, str], np.ndarray] = {}


def _site(*, series: int) -> inputs.SiteData:
    """Return the series' arrays, loading the frame once per process."""
    if not _SITES:
        frame = pl.read_parquet(common.FRAME_PATH)
        for s in common.SERIES:
            _SITES[str(s)] = inputs.site_data(frame=frame, series=s)
    return _SITES[str(series)]


def _norm(*, series: int, farm: str) -> np.ndarray:
    """Return a farm's normalised output on a series' grid, cached per process."""
    key = (series, farm)
    if key not in _NORMS:
        _NORMS[key] = farm_on_grid(site=_site(series=series), farm=farm)
    return _NORMS[key]


def run_job(job: Job) -> list[dict[str, object]]:
    """Run one fit and return its scalar result rows (one per seed for the probe)."""
    common.single_thread_environment()
    site = _site(series=job.series)
    start, end = common.season_year_window(season_year=job.season_year)
    rows = inputs.window_rows(site=site, start=start, end=end)
    norm = _norm(series=job.series, farm=job.farm)
    if job.kind == "twin":
        target = twin_target(site=site, norm=norm)
    elif job.kind == "real":
        target = injected_target(site=site, series=norm, mw=job.mw)
    else:
        profile = np.where(np.isfinite(norm), day_of_year_profile(site=site, series=norm), np.nan)
        placebo = shuffled_placebo(
            site=site, norm=norm, profile=profile, seed=1000 * job.shuffle + 7
        )
        target = injected_target(site=site, series=placebo, mw=job.mw)
    used = rows[np.isfinite(target[rows])]
    shape_sum = float(np.nansum(site.s_ac_mix[used]))
    farm_sum = float(np.nansum(norm[used]))
    base = {
        "method": job.method,
        "series": job.series,
        "season_year": job.season_year,
        "farm": job.farm,
        "kind": job.kind,
        "mw": job.mw,
        "shuffle": job.shuffle,
        "shape_sum": shape_sum,
        "farm_sum": farm_sum,
    }
    if job.method == "convex":
        fit = convex.fit_capacity(site=site, rows=rows, y=target)
        return [{**base, "seed": 0, "capacity_mw": fit.capacity_mw}]
    import e00755_probe as probe  # ty: ignore[unresolved-import]

    result = probe.probe_window(site=site, rows=rows, y=target)
    if result is None:
        return []
    return [
        {**base, "seed": seed, "capacity_mw": float(c)}
        for seed, c in zip(common.SURROGATE_SEEDS, result.capacity_mw, strict=True)
    ]


def recoveries(*, fits: pl.DataFrame) -> pl.DataFrame:
    """Return one row per injected or placebo fit, with its recovery against its twin.

    Args:
        fits: The scalar rows of `run_job`, twins included.

    Returns:
        The injected and placebo rows with `recovery` (capacity change over `mw`) and
        `energy_recovery` (capacity change times the summed fleet shape, over the injected farm
        energy `mw * farm_sum`).
    """
    keys = ["method", "series", "season_year", "farm", "seed"]
    twin = fits.filter(pl.col("kind") == "twin").select(*keys, twin_mw=pl.col("capacity_mw"))
    return (
        fits.filter(pl.col("kind") != "twin")
        .join(twin, on=keys, how="inner", validate="m:1")
        .with_columns(delta_mw=pl.col("capacity_mw") - pl.col("twin_mw"))
        .with_columns(
            recovery=pl.col("delta_mw") / pl.col("mw"),
            energy_recovery=pl.col("delta_mw")
            * pl.col("shape_sum")
            / (pl.col("mw") * pl.col("farm_sum")),
        )
    )


def pooled_summary(*, table: pl.DataFrame) -> dict[str, dict[str, dict[str, float]]]:
    """Return scalar pooled recoveries per method and series: the only numbers that may leave.

    Args:
        table: The output of `recoveries`.

    Returns:
        Per method and series: the median real recovery (the divisor), the farm spread (largest over
        smallest per-farm median), the placebo 95th percentile, the median energy recovery, and the
        minimum and maximum of the per-farm medians, without any farm label.
    """
    out: dict[str, dict[str, dict[str, float]]] = {}
    for method in table["method"].unique().sort().to_list():
        out[method] = {}
        for series in common.SERIES:
            part = table.filter((pl.col("method") == method) & (pl.col("series") == series))
            real = part.filter(pl.col("kind") == "real")
            placebo = part.filter(pl.col("kind") == "placebo")
            if real.is_empty():
                continue
            per_farm = real.group_by("farm").agg(m=pl.col("recovery").median())["m"].to_numpy()
            lowest, highest = float(per_farm.min()), float(per_farm.max())
            out[method][str(series)] = {
                "median_recovery": float(real["recovery"].median()),  # ty: ignore[invalid-argument-type]
                "farm_spread": highest / lowest if lowest > 0 else float("inf"),
                "per_farm_min": lowest,
                "per_farm_max": highest,
                "per_farm_sd": float(per_farm.std(ddof=1)) if len(per_farm) > 1 else 0.0,
                "placebo_p95": common.as_float(value=placebo["recovery"].quantile(0.95))
                if placebo.height
                else float("nan"),
                "median_energy_recovery": float(real["energy_recovery"].median()),  # ty: ignore[invalid-argument-type]
            }
    return out


def assert_scalar_columns(*, frame: pl.DataFrame) -> None:
    """Refuse a frame with a list, array, or struct column: no injected series may be written."""
    bad = [n for n, d in frame.schema.items() if d.is_nested()]
    if bad:
        msg = f"columns {bad} hold nested values; only scalar rows may be written from an injection"
        raise common.GateError(msg)


def smoke_jobs(*, method: MethodType) -> list[Job]:
    """Return the smoke jobs: convex gets a twin, a real job, and a placebo; probe one real job."""
    series, season_year, farm = common.SERIES[0], common.INJECTION_WINDOWS[0], common.FARMS[0]
    mw = common.INJECTION_MW[-1]
    if method == "probe":
        return [Job(method, series, season_year, farm, "real", mw, 0)]
    return [
        Job(method, series, season_year, farm, "twin", 0.0, 0),
        Job(method, series, season_year, farm, "real", mw, 0),
        Job(method, series, season_year, farm, "placebo", PLACEBO_MW, 0),
    ]


def run_smoke_jobs(*, method: MethodType) -> None:
    """Run the smoke jobs in this process and write `capacity/inject_smoke_<method>.parquet`."""
    results = [row for job in smoke_jobs(method=method) for row in run_job(job)]
    assert results, f"the {method} smoke jobs gave no rows"
    common.write_parquet_atomic(
        frame=pl.DataFrame(results),
        target=common.CAPACITY_DIR / f"inject_smoke_{method}.parquet",
    )
    print(f"{len(results)} smoke rows", flush=True)


def run_grid(*, method: MethodType) -> None:
    """Run the method's injection grid and write the private table and the pooled scalars."""
    jobs = jobs_for(method=method)
    if method == "convex":
        results = [row for job in jobs for row in run_job(job)]
    else:
        with ProcessPoolExecutor(max_workers=common.WORKERS) as pool:
            results = [row for rows in pool.map(run_job, jobs) for row in rows]
    fits = pl.DataFrame(results)
    table = recoveries(fits=fits).with_columns(
        distance_band=pl.struct("series", "farm").map_elements(
            lambda r: distance_band(site_label=common.SITE_OF_SERIES[r["series"]], farm=r["farm"]),
            return_dtype=pl.String,
        )
    )
    assert_scalar_columns(frame=table)
    common.write_parquet_atomic(
        frame=table, target=common.CAPACITY_DIR / f"recoveries_{method}.parquet"
    )
    path = common.CAPACITY_DIR / "recovery_pooled.json"
    previous = json.loads(path.read_text()) if path.exists() else {}
    previous.update(pooled_summary(table=table))
    common.write_text_atomic(target=path, text=json.dumps(previous, indent=1))
    print(json.dumps(previous, indent=1))
