r"""Score experiment 791: the autumn error of the median for arms R, E0, A1, and A2.

Rows are experiment 788's scored rows (daylight half-hours with the sun at least 5 degrees up, at
the six farms, origin months 2025-09 to 2026-10, refit age 0), cut to valid times up to
`e00791_common.LAST_VALID`. Arm R is experiment 782's family N0 (20 seeds); arms A1, A2, and E0 are
this experiment's fits (seeds 300 to 309). Every arm is joined to the same rows, and an arm that
lacks a row raises. The error is `100 * (q50 / capacity - observed / capacity)` in points of the
stored effective capacity, positive when the median is too high, as in experiment 788.

The statistics are experiment 788's: `Blocks` resamples the 7-day blocks of origins within each
origin month with one set of draws for every column, so every contrast is paired. The two deciding
contrasts, M(A1, 2026) - M(E0, 2026) and the step contrast, use a 97.5% interval; every other
interval is descriptive at 95%. The printed facts go to `scores/facts_<part>.json`, with farms
shown only as counts and ranges.

    PYTHONPATH=<folders of experiments 666, 745, 782, 788, and 791> \
        .venv/bin/python ml-experiments/00791-*/e00791_score.py
"""

import argparse
import json
import os
from datetime import UTC, datetime
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00745_common as p745
import e00788_decompose as e788
import e00791_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={
        e788: ("Blocks", "build_rows", "month_of", "month_label", "N_MONTHS", "RNG_SEED"),
        common: ("QUANTILES",),
    }
)

KEYS: Final[list[str]] = ["time_series_id", "init_time", "time"]
ARMS_SCORED: Final[tuple[str, ...]] = ("R", "E0", "A1", "A2")
REPRO_LIMIT: Final[float] = 0.05
REPRO_LIMIT_LAST_MONTH: Final[float] = 0.3
HALF_SIZE: Final[float] = 0.5
AUTUMN: Final[dict[int, tuple[int, int]]] = {2025: (0, 1), 2026: (12, 13)}
"""Month indices (September, October) of each autumn."""


def served_arm(*, arm: str, index: int) -> pl.DataFrame:
    """Return the seed-averaged, row-sorted median and mixture mean of an arm for one origin month.

    Args:
        arm: `E0`, `A1`, or `A2`.
        index: The origin month's index; the refit is on its first day (refit age 0).

    Returns:
        One row per farm, run, and valid time with `q50_arm`, `mean_arm` (MW), and `new_mw`.

    Raises:
        ValueError: If a row is missing from some seed's table.
    """
    start = datetime.combine(e788.month_of(index=index), datetime.min.time(), tzinfo=UTC)
    end = datetime.combine(
        paths.month_add(start=e788.month_of(index=index), months=1), datetime.min.time(), tzinfo=UTC
    )
    pieces = [
        pl.scan_parquet(paths.fit_path(family=arm, refit=start, seed=seed))
        .filter((pl.col("init_time") >= start) & (pl.col("init_time") < end))
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            "init_time",
            "time",
            "new_mw",
            "mean_mw",
            *common.QUANTILES,
        )
        .collect()
        for seed in paths.SEEDS
    ]
    merged = (
        pl.concat(pieces)
        .group_by(KEYS)
        .agg(
            pl.col("new_mw").mean(),
            pl.col("mean_mw").mean(),
            *[pl.col(q).mean() for q in common.QUANTILES],
            n=pl.len(),
        )
    )
    if not (merged["n"] == len(paths.SEEDS)).all():
        msg = f"{arm} month index {index}: a row is missing from some seed's table"
        raise ValueError(msg)
    values = np.sort(merged.select(list(common.QUANTILES)).to_numpy(), axis=1)
    return merged.select(*KEYS, mean_arm="mean_mw").with_columns(
        q50_arm=pl.Series(values[:, common.QUANTILES.index("q50")])
    )


def build_all_rows(*, indices: list[int], sites: list[str] | None = None) -> pl.DataFrame:
    """Return arm R's rows (experiment 788's) with the three new arms' errors joined on."""
    rows = e788.build_rows(indices=indices).filter(pl.col("time") <= paths.LAST_VALID)
    if sites is not None:
        keep = pv_sites().filter(pl.col("site").is_in(sites))["time_series_id"].cast(pl.Int8)
        rows = rows.filter(pl.col("time_series_id").is_in(keep.to_list()))
    rows = rows.rename({"err": "err_R"}).with_columns(
        cap_pts=pl.col("cap_mw") / 100.0, act_pts=pl.col("obs_pts")
    )
    for arm in ("E0", "A1", "A2"):
        arm_rows = pl.concat([served_arm(arm=arm, index=i) for i in indices])
        rows = (
            rows.join(arm_rows, on=KEYS, how="left", validate="1:1")
            .with_columns(
                (100.0 * pl.col("q50_arm") / pl.col("cap_mw") - pl.col("obs_pts")).alias(
                    f"err_{arm}"
                ),
                (100.0 * (pl.col("q50_arm") - pl.col("mean_arm")) / pl.col("cap_mw")).alias(
                    f"gap_{arm}"
                ),
            )
            .drop("q50_arm", "mean_arm")
        )
        if rows[f"err_{arm}"].null_count():
            msg = f"arm {arm} lacks {rows[f'err_{arm}'].null_count()} of the scored rows"
            raise ValueError(msg)
    return rows.with_columns(*[pl.col(f"err_{a}").abs().alias(f"abs_{a}") for a in ARMS_SCORED])


def percentile_interval(*, draws: np.ndarray, level: float) -> list[float]:
    """Return the central `level`% interval of the draws along the first axis."""
    tail = (100.0 - level) / 2.0
    return [float(x) for x in np.percentile(draws, [tail, 100.0 - tail], axis=0)]


def gather_facts(*, rows: pl.DataFrame, months: list[int]) -> dict[str, Any]:
    """Return the error table, M(arm, y), the two deciding contrasts, and the verdict."""
    columns = [f"err_{a}" for a in ARMS_SCORED] + [f"abs_{a}" for a in ARMS_SCORED]
    columns += [f"gap_{a}" for a in ("E0", "A1", "A2")]
    stats = e788.Blocks(rows=rows, columns=columns)
    point = stats.point()
    draws = stats.resample()
    where = {m: i for i, m in enumerate(stats.months)}
    col = {c: j for j, c in enumerate(columns)}
    facts: dict[str, Any] = {"n_rows": rows.height, "rows_per_month": {}}
    table: dict[str, dict[str, Any]] = {}
    for arm in ARMS_SCORED:
        table[arm] = {
            e788.month_label(index=m): {
                "E": float(point[where[m], col[f"err_{arm}"]]),
                "interval": percentile_interval(
                    draws=draws[:, where[m], col[f"err_{arm}"]], level=95.0
                ),
                "MAE": float(point[where[m], col[f"abs_{arm}"]]),
            }
            for m in stats.months
        }
    facts["error_by_month"] = table
    facts["rows_per_month"] = {
        e788.month_label(index=m): int(stats.count[where[m]].sum()) for m in stats.months
    }

    def autumn_mean(arr: np.ndarray, arm: str, year: int) -> np.ndarray:
        a, b = AUTUMN[year]
        j = col[f"err_{arm}"]
        return (arr[..., where[a], j] + arr[..., where[b], j]) / 2.0

    m_point = {
        (a, y): float(autumn_mean(point, a, y))
        for a in ARMS_SCORED
        for y in AUTUMN
        if AUTUMN[y][1] in where
    }
    m_draws = {
        (a, y): autumn_mean(draws, a, y)
        for a in ARMS_SCORED
        for y in AUTUMN
        if AUTUMN[y][1] in where
    }
    facts["M"] = {
        f"{a}_{y}": {
            "point": m_point[a, y],
            "interval": percentile_interval(draws=m_draws[a, y], level=95.0),
        }
        for a, y in m_point
    }
    if ("A1", 2026) not in m_point:
        return facts  # a smoke test scores the first autumn only; the contrasts need both
    level = paths.DECIDING_LEVEL
    c1_draws = m_draws["A1", 2026] - m_draws["E0", 2026]
    c1 = {
        "point": m_point["A1", 2026] - m_point["E0", 2026],
        "interval": percentile_interval(draws=c1_draws, level=level),
    }
    step = {a: m_draws[a, 2026] - m_draws[a, 2025] for a in ARMS_SCORED if (a, 2025) in m_draws}
    c2 = None
    if step:
        c2_draws = step["A1"] - step["E0"]
        c2 = {
            "point": (m_point["A1", 2026] - m_point["A1", 2025])
            - (m_point["E0", 2026] - m_point["E0", 2025]),
            "interval": percentile_interval(draws=c2_draws, level=level),
        }
        facts["step"] = {
            a: {
                "point": float(m_point[a, 2026] - m_point[a, 2025]),
                "interval": percentile_interval(draws=step[a], level=95.0),
            }
            for a in step
        }
    facts["C1_A1_minus_E0_second_autumn"] = c1
    facts["C2_step_A1_minus_step_E0"] = c2
    facts["control_R_vs_E0_second_autumn"] = {
        "point": m_point["E0", 2026] - m_point["R", 2026],
        "interval": percentile_interval(draws=m_draws["E0", 2026] - m_draws["R", 2026], level=95.0),
    }
    facts["A2_minus_E0_second_autumn_descriptive"] = {
        "point": m_point["A2", 2026] - m_point["E0", 2026],
        "interval": percentile_interval(
            draws=m_draws["A2", 2026] - m_draws["E0", 2026], level=95.0
        ),
    }
    facts["median_minus_mean_pooled_points"] = {
        a: float(rows[f"gap_{a}"].to_numpy().mean()) for a in ("E0", "A1", "A2")
    }
    facts["farm_count"] = rows["time_series_id"].n_unique()
    facts["leave_one_farm_out_C1_point"] = leave_one_farm_out(rows=rows)
    facts["decision"] = decide(facts=facts, m_point=m_point)
    return facts


def leave_one_farm_out(*, rows: pl.DataFrame) -> dict[str, float]:
    """Return the range of C1's point value when each farm is dropped in turn (no farm IDs)."""
    values = []
    for farm in rows["time_series_id"].unique().to_list():
        sub = rows.filter(pl.col("time_series_id") != farm).filter(
            pl.col("month_index").is_in([12, 13])
        )
        means = sub.group_by("month_index").agg(pl.col("err_A1").mean(), pl.col("err_E0").mean())
        values.append(float((means["err_A1"] - means["err_E0"]).to_numpy().mean()))
    return {"min": min(values), "max": max(values)}


def decide(*, facts: dict[str, Any], m_point: dict[tuple[str, int], float]) -> dict[str, Any]:
    """Apply the pre-registered verdict mapping of the plan (controls are checked elsewhere)."""
    c1 = facts["C1_A1_minus_E0_second_autumn"]
    c2 = facts["C2_step_A1_minus_step_E0"]
    e0 = m_point["E0", 2026]
    toward_zero = -np.sign(e0)  # moving in this sign brings the (negative) error toward zero
    lo, hi = c1["interval"]
    excludes = (lo > 0) if toward_zero > 0 else (hi < 0)
    half = abs(m_point["A1", 2026]) <= HALF_SIZE * abs(e0) and np.sign(c1["point"]) == toward_zero
    step_ok = False
    if c2 is not None:
        slo, shi = c2["interval"]
        step_ok = ((slo > 0) if toward_zero > 0 else (shi < 0)) and np.sign(
            c2["point"]
        ) == toward_zero
    if excludes and half and step_ok:
        verdict = "supported"
    elif excludes and np.sign(c1["point"]) == toward_zero:
        verdict = "partly supported"
    else:
        verdict = "refuted"
    return {
        "verdict": verdict,
        "interval_excludes_zero_toward_zero": bool(excludes),
        "half_size_margin": bool(half),
        "step_interval_ok": bool(step_ok),
        "E0_second_autumn_M": e0,
    }


def control_reproduction(*, facts: dict[str, Any]) -> dict[str, Any]:
    """Compare arm R's monthly errors with experiment 788's printed monthly errors."""
    stored = json.loads((e788.FACTS_PATH_ALL).read_text())["error_by_month"]
    worst = 0.0
    detail: dict[str, float] = {}
    for label, entry in facts["error_by_month"]["R"].items():
        diff = abs(entry["E"] - stored[label]["E"])
        detail[label] = diff
        limit = REPRO_LIMIT_LAST_MONTH if label.startswith("October, second") else REPRO_LIMIT
        worst = max(worst, diff - limit)
    return {"max_excess_over_limit": worst, "passed": worst <= 0.0, "differences": detail}


def main() -> None:
    """Score all 14 origin months and write the facts."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--months", type=int, nargs="+", default=list(range(e788.N_MONTHS)))
    parser.add_argument("--smoke-sites", nargs="+", default=None, help="Keep only these farms.")
    args = parser.parse_args()
    e788.RESAMPLES = paths.RESAMPLES
    rows = build_all_rows(indices=args.months, sites=args.smoke_sites)
    print(f"rows: {rows.height:,}", flush=True)
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    path = paths.SCORE_DIR / "facts.json"
    try:
        facts = gather_facts(rows=rows, months=args.months)
    except ValueError as error:
        if "non-empty blocks" not in str(error):
            raise
        facts = {"decision": {"verdict": "inconclusive", "reason": f"{error}"}}
    else:
        controls_ok = (paths.DATA_DIR / "checks.json").exists()
        if len(args.months) == e788.N_MONTHS:
            facts["control_reproduction_R"] = control_reproduction(facts=facts)
            controls_ok = controls_ok and facts["control_reproduction_R"]["passed"]
        facts["controls_ok"] = controls_ok
        if not controls_ok and not args.smoke_sites:
            facts["decision"]["verdict_if_controls_had_passed"] = facts["decision"]["verdict"]
            facts["decision"]["verdict"] = "inconclusive"
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(facts, indent=2) + "\n")
    tmp.rename(path)
    print(json.dumps(facts, indent=2), flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
