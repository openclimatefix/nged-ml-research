# ruff: noqa: E402
"""The known-answer test of arm F's causal estimator, on the plan's time split.

The test reads each farm's update days at the known-answer threshold (fitted on the 730 days to
2022-12-31, `e00777_capacity.py --stage saturation`). It tunes on update days from 2019-09-01 to
2022-12-31 and tests on 2023-01-01 to 2025-10-31; a test-part run has the tuning part's unplanted
base series in front of it as history.

- **Base series.** A part's z_d minus the piecewise level `fit_levels` finds at experiment 618's
  base penalty of 12: the farm's own noise with its real steps removed, centred on 0.
- **Planted scenarios.** At every `--stride`-th start day (an update day with at least 10 update
  days before it in the run and at least 15 after it in the part): steps of +-4%, 8%, 12%, and
  20%; a slow 10% fall over 3 years; commissioning in three 5% rises 6 weeks apart (levels
  1.05, 1.10, 1.15); and a string outage of -8% for 3 weeks. A farm with fewer than 10 start days
  in a part is untested in that part.
- **Found.** A step is found within h update days when an as-of level read from the first j
  update days at and after the start (j from 1 to h) lies within half the step of the truth in
  log terms. Recall is printed at 5, 10, 15, 20, 30, and 45 update days; bar 1 reads 15.
- **Penalty.** The smallest of experiment 618's grid whose mean count of steps a year, over 20
  shuffles per farm of the tuning base in blocks of 7 update days, is at most 1.
- **k.** The value of experiment 618's inflation grid whose level-interval coverage of the truth,
  over the planted step scenarios of the tuning part and the 45 update days after each start, is
  closest to 90%.
- **Bars.** 1: recall of the 8% step (both signs) of at least 80% at 3 or more farms (test part).
  2: at most 1 false step a year over 40 test-part shuffles per farm. 3: level-interval coverage
  of 85% to 95% (test part; the winter-hold coverage of November to February is printed beside).
  4: on the real, unplanted series, experiment 618's 12.6% fall is found by at least half its
  size within 15 update days, and no consecutive as-of medians from the 10th update day on differ
  by more than 4% at 618's three no-step farms (C, D, and F). A negative control that cannot
  run is reported as untestable (null) and does not fail the bar; an untestable positive control
  fails it.

Writes `capacity/known_answer.parquet` (one row per farm, part, scenario, start, and horizon) and
`capacity/known_answer_summary.json`, which `e00777_capacity.py --stage gates` reads. With
`--synthetic`, the test runs on synthetic farms with known noise and writes nothing.

    PYTHONPATH=<618, 666, 742, 745, 775, and 777 folders> \
        systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
        .venv/bin/python ml-experiments/00777-*/e00777_capacity_known_answer.py \
        [--stride 3] [--synthetic] [--smoke]
"""

import argparse
import json
import os
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Final

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00618_common as e618
import e00618_known_answer as e618_ka
import e00745_common as e745_paths
import e00777_capacity as capacity
import e00777_common as paths
import numpy as np
import polars as pl

e745_paths.require_attributes(
    required={
        e618: ("fit_levels", "PENALTY_GRID", "Z90", "FARMS"),
        e618_ka: ("INFLATE_GRID", "BASE_PENALTY"),
    }
)

TUNE_START: Final[date] = date(2019, 9, 1)
TEST_START: Final[date] = date(2023, 1, 1)
TEST_END: Final[date] = date(2025, 11, 1)
"""The test part is [TEST_START, TEST_END)."""
STEP_SIZES: Final[tuple[float, ...]] = (-0.20, -0.12, -0.08, -0.04, 0.04, 0.08, 0.12, 0.20)
SLOW_FALL: Final[float] = -0.10
SLOW_FALL_YEARS: Final[float] = 3.0
COMMISSION_RISE: Final[float] = 0.05
COMMISSION_STAGES: Final[int] = 3
COMMISSION_GAP_DAYS: Final[int] = 42
OUTAGE: Final[float] = -0.08
OUTAGE_DAYS: Final[int] = 21
HORIZONS: Final[tuple[int, ...]] = (5, 10, 15, 20, 30, 45)
FOUND_HORIZON: Final[int] = 15
MIN_AFTER: Final[int] = 15
MIN_START_DAYS: Final[int] = 10
SHUFFLE_BLOCK: Final[int] = 7
TUNE_SHUFFLES: Final[int] = 20
TEST_SHUFFLES: Final[int] = 40
FALSE_STEPS_PER_YEAR: Final[float] = 1.0
COVERAGE_TARGET: Final[float] = 0.90
BAR1_STEP: Final[float] = 0.08
BAR1_RECALL: Final[float] = 0.80
BAR1_FARMS: Final[int] = 3
BAR3_RANGE: Final[tuple[float, float]] = (0.85, 0.95)
BAR4_NEGATIVE_MAX: Final[float] = 0.04
POSITIVE_CONTROL_CHANGE: Final[float] = -0.1261
NEGATIVE_CONTROLS: Final[tuple[str, ...]] = ("C", "D", "F")
WINTER_MONTHS: Final[tuple[int, ...]] = (11, 12, 1, 2)


@dataclass(frozen=True)
class Part:
    """One farm's update days in one part, with the history run in front of it."""

    farm: str
    name: str
    days: np.ndarray
    z: np.ndarray
    base: np.ndarray
    first: int
    """The index in `days` of the part's first update day (0 for the tuning part)."""


def base_of(*, z: np.ndarray) -> np.ndarray:
    """Return z minus the levels `fit_levels` finds at experiment 618's base penalty.

    The base of both parts sits at 0, so a test-part run with the tuning base in front of it
    holds no step at the boundary between the parts.
    """
    if len(z) < 2 * e618.MIN_SEGMENT_DAYS:
        return z - float(np.median(z))
    _, level, _ = e618.fit_levels(values=z, penalty=e618_ka.BASE_PENALTY)
    return z - level


def split(*, farm: str, days: np.ndarray, z: np.ndarray) -> dict[str, Part]:
    """Return the tuning and test parts of one farm's update days."""
    d = days.astype("datetime64[D]")
    tune = (d >= np.datetime64(TUNE_START)) & (d < np.datetime64(TEST_START))
    test = (d >= np.datetime64(TEST_START)) & (d < np.datetime64(TEST_END))
    tune_base = base_of(z=z[tune])
    test_base = base_of(z=z[test])
    return {
        "tune": Part(farm=farm, name="tune", days=d[tune], z=z[tune], base=tune_base, first=0),
        "test": Part(
            farm=farm,
            name="test",
            days=np.concatenate([d[tune], d[test]]),
            z=np.concatenate([z[tune], z[test]]),
            base=np.concatenate([tune_base, test_base]),
            first=int(tune.sum()),
        ),
    }


def start_indices(*, part: Part, stride: int) -> np.ndarray:
    """Return the start days of a part: 10 or more update days before, 15 or more after."""
    n = len(part.days)
    low = max(part.first, capacity.MIN_UPDATE_DAYS)
    return np.arange(low, n - MIN_AFTER + 1)[::stride]


def planted(*, part: Part, start: int, scenario: str) -> np.ndarray:
    """Return the truth in log terms of each update day (0 before the start) for a scenario."""
    elapsed = (part.days - part.days[start]).astype(float)
    after = elapsed >= 0
    if scenario.startswith("step"):
        size = float(scenario.removeprefix("step"))
        return np.where(after, np.log1p(size), 0.0)
    if scenario == "slow_fall":
        share = np.clip(elapsed / (SLOW_FALL_YEARS * 365.25), 0.0, 1.0)
        return np.log1p(SLOW_FALL * share)
    if scenario == "commissioning":
        stages = np.clip(np.floor(elapsed / COMMISSION_GAP_DAYS) + 1, 0, COMMISSION_STAGES)
        return np.where(after, np.log1p(COMMISSION_RISE * stages), 0.0)
    if scenario == "outage":
        return np.where(after & (elapsed < OUTAGE_DAYS), np.log1p(OUTAGE), 0.0)
    msg = f"unknown scenario {scenario}"
    raise ValueError(msg)


SCENARIOS: Final[tuple[str, ...]] = (
    *(f"step{s:+.2f}" for s in STEP_SIZES),
    "slow_fall",
    "commissioning",
    "outage",
)


def track(
    *, days: np.ndarray, z: np.ndarray, start: int, horizon: int, penalty: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the as-of level, last-segment count, and sigma after each of the next update days.

    Entry j (0-based) is the fit to update days 0 to start + j inclusive.
    """
    end = min(start + horizon, len(z))
    level, n_last, sigma = [], [], []
    for k in range(start + 1, end + 1):
        steps, fitted, noise = e618.fit_levels(values=z[:k], penalty=penalty)
        level.append(fitted[-1])
        n_last.append(k - (steps[-1] if steps else 0))
        sigma.append(noise)
    return np.array(level), np.array(n_last), np.array(sigma)


def run_part(*, part: Part, penalty: float, stride: int) -> pl.DataFrame:
    """Return one row per scenario, start, and update day after the start, with the truth."""
    starts = start_indices(part=part, stride=stride)
    rows: list[pl.DataFrame] = []
    if len(starts) < MIN_START_DAYS:
        return pl.DataFrame()
    horizon = max(HORIZONS)
    for scenario in SCENARIOS:
        for start in starts:
            truth = planted(part=part, start=int(start), scenario=scenario)
            z = part.base + truth
            level, n_last, sigma = track(
                days=part.days, z=z, start=int(start), horizon=horizon, penalty=penalty
            )
            j = np.arange(len(level))
            day = part.days[start + j]
            reference = np.median(part.base[:start])
            rows.append(
                pl.DataFrame(
                    {
                        "farm": part.farm,
                        "part": part.name,
                        "scenario": scenario,
                        "start": int(start),
                        "after": j + 1,
                        "day": day,
                        "error": level - reference - truth[start + j],
                        "step": np.full(
                            len(j), truth[start] if scenario.startswith("step") else np.nan
                        ),
                        "n_last": n_last,
                        "sigma": sigma,
                    }
                )
            )
    return pl.concat(rows)


def shuffled_steps(
    *, base: np.ndarray, penalty: float, shuffles: int, rng: np.random.Generator
) -> float:
    """Return the mean count of steps over shuffles of `base` in blocks of 7 update days."""
    counts = []
    for _ in range(shuffles):
        x = e618_ka.permute(x=base, rng=rng, block=SHUFFLE_BLOCK)
        counts.append(len(e618.fit_levels(values=x, penalty=penalty)[0]))
    return float(np.mean(counts))


def years_of(*, days: np.ndarray) -> float:
    """Return the span of a series of days in years."""
    return float((days[-1] - days[0]).astype(float) / 365.25) if len(days) > 1 else float("nan")


def recall_table(*, table: pl.DataFrame) -> pl.DataFrame:
    """Return the recall of each step size at each horizon per farm and part."""
    steps = table.filter(pl.col("step").is_not_nan())
    found = steps.with_columns(hit=pl.col("error").abs() <= pl.col("step").abs() / 2)
    out = [
        found.filter(pl.col("after") <= h)
        .group_by("farm", "part", "scenario", "start")
        .agg(found=pl.col("hit").any())
        .group_by("farm", "part", "scenario")
        .agg(recall=pl.col("found").mean(), starts=pl.len())
        .with_columns(horizon=pl.lit(h))
        for h in HORIZONS
    ]
    return pl.concat(out).sort("part", "farm", "scenario", "horizon")


def coverage(*, table: pl.DataFrame, widen: float, winter: bool = False) -> float:
    """Return the share of as-of levels whose 90% level interval holds the truth (step scenarios).

    The interval's drift term reads 3 days, the gap of the origin rule.
    """
    steps = table.filter(pl.col("step").is_not_nan())
    if winter:
        steps = steps.filter(pl.col("day").dt.month().is_in(WINTER_MONTHS))
    drift = capacity.DRIFT_PER_YEAR * capacity.ORIGIN_GAP_DAYS / 365.25
    half = e618.Z90 * ((widen * pl.col("sigma")) ** 2 / pl.col("n_last") + drift**2).sqrt()
    hit = steps.select((pl.col("error").abs() <= half).mean()).item()
    return float(hit) if hit is not None else float("nan")


def real_controls(
    *,
    series: dict[str, tuple[np.ndarray, np.ndarray]],
    penalty: float,
    first_dates: dict[str, date],
) -> dict[str, object]:
    """Return bar 4 on the real, unplanted update days to 2025-10-31."""
    steps = pl.read_csv(paths.E618_DIR / "real_steps.csv")
    positive = steps.filter((pl.col("change") - POSITIVE_CONTROL_CHANGE).abs() <= 0.001)
    if positive.height != 1:
        msg = f"expected one step of change {POSITIVE_CONTROL_CHANGE} in 618's real steps"
        raise AssertionError(msg)
    farm = str(positive["farm"].item())
    when = first_dates[farm] + timedelta(days=float(positive["years_since_first"].item()) * 365.25)
    result: dict[str, object] = {"positive_farm": farm, "positive_date": str(when)}
    positive_found: bool | None = None
    if farm in series:
        days, z = series[farm]
        keep = days < np.datetime64(TEST_END)
        days, z = days[keep], z[keep]
        start = int(np.searchsorted(days, np.datetime64(when), side="left"))
        if capacity.MIN_UPDATE_DAYS <= start < len(z):
            before, _, _ = track(days=days, z=z, start=start - 1, horizon=1, penalty=penalty)
            level, _, _ = track(days=days, z=z, start=start, horizon=FOUND_HORIZON, penalty=penalty)
            drop = level - before[0]
            positive_found = bool((drop <= POSITIVE_CONTROL_CHANGE / 2).any())
            result["positive_drop_by_update_day"] = drop.tolist()
    result["positive_found"] = positive_found
    negatives: dict[str, float | None] = {}
    for control in NEGATIVE_CONTROLS:
        if control not in series:
            negatives[control] = None
            continue
        days, z = series[control]
        keep = days < np.datetime64(TEST_END)
        days, z = days[keep], z[keep]
        if len(z) <= capacity.MIN_UPDATE_DAYS:
            negatives[control] = None
            continue
        fits = capacity.as_of_fits(days=days, z=z, penalty=penalty)
        medians = fits.level[capacity.MIN_UPDATE_DAYS :]
        negatives[control] = float(np.max(np.abs(np.expm1(np.diff(medians)))))
    result["negative_largest_change"] = negatives
    negative_ok = all(v is None or v <= BAR4_NEGATIVE_MAX for v in negatives.values())
    result["passes"] = bool(positive_found) and negative_ok
    return result


def first_dates_of_618() -> dict[str, date]:
    """Return each farm's first reading in experiment 618's rows (618's years count from it)."""
    rows = pl.read_parquet(paths.E618_FARM_ROWS_PATH, columns=["site", "time"])
    firsts = rows.group_by("site").agg(pl.col("time").min())
    return {str(r["site"]): r["time"].date() for r in firsts.iter_rows(named=True)}


def run(
    *, series: dict[str, tuple[np.ndarray, np.ndarray]], stride: int, real: bool
) -> tuple[pl.DataFrame, dict[str, object]]:
    """Run the whole test on update-day series keyed by farm; return the table and summary."""
    rng = np.random.default_rng(seed=777)
    parts = {farm: split(farm=farm, days=d, z=z) for farm, (d, z) in series.items()}
    tested = {farm: p for farm, p in parts.items() if len(p["tune"].days) >= 2 * SHUFFLE_BLOCK}
    rates: dict[float, float] = {}
    for penalty in e618.PENALTY_GRID:
        per_farm = [
            shuffled_steps(base=p["tune"].base, penalty=penalty, shuffles=TUNE_SHUFFLES, rng=rng)
            / years_of(days=p["tune"].days)
            for p in tested.values()
        ]
        rates[penalty] = float(np.mean(per_farm)) if per_farm else float("nan")
    eligible = [p for p, r in rates.items() if r <= FALSE_STEPS_PER_YEAR]
    penalty = min(eligible) if eligible else max(e618.PENALTY_GRID)
    tables = [run_part(part=p["tune"], penalty=penalty, stride=stride) for p in tested.values()]
    tables += [run_part(part=p["test"], penalty=penalty, stride=stride) for p in tested.values()]
    filled = [t for t in tables if t.height]
    if not filled:
        msg = f"no farm has {MIN_START_DAYS} start days in a part at stride {stride}"
        raise ValueError(msg)
    table = pl.concat(filled)
    tune = table.filter(pl.col("part") == "tune")
    test = table.filter(pl.col("part") == "test")
    tune_cover = {w: coverage(table=tune, widen=w) for w in e618_ka.INFLATE_GRID}
    widen = min(tune_cover, key=lambda w: abs(tune_cover[w] - COVERAGE_TARGET))
    recall = recall_table(table=table)
    bar1_rows = (
        recall.filter(
            (pl.col("part") == "test")
            & (pl.col("horizon") == FOUND_HORIZON)
            & pl.col("scenario").is_in([f"step{BAR1_STEP:+.2f}", f"step{-BAR1_STEP:+.2f}"])
        )
        .group_by("farm")
        .agg(recall=(pl.col("recall") * pl.col("starts")).sum() / pl.col("starts").sum())
    )
    bar1_farms = sorted(bar1_rows.filter(pl.col("recall") >= BAR1_RECALL)["farm"].to_list())
    test_rate = {
        farm: shuffled_steps(
            base=p["test"].base[p["test"].first :],
            penalty=penalty,
            shuffles=TEST_SHUFFLES,
            rng=rng,
        )
        / years_of(days=p["test"].days[p["test"].first :])
        for farm, p in tested.items()
        if len(p["test"].days) - p["test"].first >= 2 * SHUFFLE_BLOCK
    }
    test_cover = coverage(table=test, widen=widen)
    bars: dict[str, bool] = {
        "bar1": len(bar1_farms) >= BAR1_FARMS,
        "bar2": bool(test_rate)
        and float(np.mean(list(test_rate.values()))) <= FALSE_STEPS_PER_YEAR,
        "bar3": BAR3_RANGE[0] <= test_cover <= BAR3_RANGE[1],
    }
    summary: dict[str, object] = {
        "penalty": penalty,
        "tuning_false_steps_per_year": {str(k): v for k, v in rates.items()},
        "widen": widen,
        "tuning_coverage": {str(k): v for k, v in tune_cover.items()},
        "bar1_recall_8pct_test": dict(bar1_rows.iter_rows()),
        "bar1_farms": bar1_farms,
        "test_false_steps_per_year": test_rate,
        "test_coverage": test_cover,
        "test_winter_coverage": coverage(table=test, widen=widen, winter=True),
        "untested_farms": sorted(set(series) - set(tested)),
    }
    if real:
        controls = real_controls(series=series, penalty=penalty, first_dates=first_dates_of_618())
        summary["bar4"] = controls
        bars["bar4"] = bool(controls["passes"])
    summary["bars"] = bars
    with pl.Config(tbl_rows=400):
        print(recall.filter(pl.col("horizon") == FOUND_HORIZON))
    return table, summary


def synthetic_series() -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Return three synthetic farms with update days every 4 to 9 days and noise of 0.02 in logs."""
    rng = np.random.default_rng(seed=1)
    out = {}
    for farm in ("A", "B", "C"):
        gaps = rng.integers(4, 10, size=400)
        days = np.datetime64(TUNE_START) + np.cumsum(gaps).astype("timedelta64[D]")
        days = days[days < np.datetime64(TEST_END)]
        out[farm] = (days.astype("datetime64[D]"), rng.normal(0.0, 0.02, len(days)))
    return out


def main() -> None:
    """Run the known-answer test on the real update days, or on synthetic farms."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stride", type=int, default=3)
    parser.add_argument("--synthetic", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    if args.synthetic:
        _, summary = run(series=synthetic_series(), stride=args.stride * 5, real=False)
        print(json.dumps(summary, indent=2, default=str))
        return
    paths.require_marker(phase="known_answer")
    farms = (
        pl.read_parquet(capacity.UPDATE_DAYS_PATH)
        .filter((pl.col("version") == capacity.KNOWN_ANSWER_VERSION) & pl.col("update"))
        .sort("site", "day")
    )
    series = {
        str(site): (part["day"].to_numpy().astype("datetime64[D]"), part["z"].to_numpy())
        for (site,), part in farms.partition_by("site", as_dict=True).items()
    }
    table, summary = run(series=series, stride=args.stride, real=not args.smoke)
    paths.write_parquet(path=paths.CAPACITY_DIR / "known_answer.parquet", frame=table)
    paths.write_json(path=capacity.SUMMARY_PATH, payload=summary)
    print(json.dumps(summary, indent=2, default=str))


if __name__ == "__main__":
    paths.guarded_main(main)
