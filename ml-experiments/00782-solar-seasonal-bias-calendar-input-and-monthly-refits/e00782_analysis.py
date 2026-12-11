"""Score experiment 782's four arms from the stored cells, with the pre-registered rule.

The arms are views of the cells that `e00782_cells.py` builds: Q0 (family N0, quarterly cadence),
M0 (N0, monthly), QC (NC, quarterly), MC (NC, monthly), and the placebo NP (monthly). The decision
rule is the `decision_rule` of the plan's front matter; this file holds no other threshold.

- **Seasonal bias.** E(m) is the pooled mean error of the median (points of capacity) over the
  half-hours with sun elevation of 5 degrees or more of origin month m; SB is the mean of |E(m)|
  over the block's months; SB_high is the same over the pre-registered high-bias months.
- **Intervals.** Origins fall in 4 blocks of 7 days per origin month (days 1 to 7, 8 to 14, 15 to
  21, and 22 to the end). Each resample draws 4 blocks with replacement inside every month, the
  same draws for every arm, rebuilds each month's mean from the resampled sums, and takes SB from
  them. A contrast is the difference of the two arms' statistics on the same draws. Row-mean
  statistics (CRPS, q01 pinball loss, T) resample the per-block sums of the paired row differences.
- **Parts.** `--part dev` scores the development origins and writes `scores/dev/`; `--part conf`
  needs the marker `development.ok`, reads the best arm named by the development verdict, and scores
  the confirmatory origins once at 95%.

```bash
PYTHONPATH=<folders of experiments 666, 742, 745, 775> \
    .venv/bin/python ml-experiments/00782-*/e00782_analysis.py \
    --part dev
```
"""

import argparse
import json
import math
import os
from datetime import UTC, date, datetime, timedelta
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00742_score as e742
import e00745_common as p745
import e00775_rows as rows775
import e00782_cells as cells
import e00782_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={e742: ("climatology",), rows775: ("arm_losses",), common: ("QUANTILES",)}
)

TREATMENTS: Final[tuple[str, ...]] = ("M0", "QC", "MC")
ARMS: Final[tuple[str, ...]] = ("Q0", "M0", "QC", "MC", "NP")
N_BLOCKS: Final[int] = paths.BLOCKS_PER_MONTH
RNG_SEED: Final[int] = 782


def col_mean(frame: pl.DataFrame, column: str) -> float:
    """Return the mean of a column as a float."""
    return float(np.mean(frame[column].to_numpy()))


def arm_cells(*, arm: str, months: tuple[date, ...]) -> list[tuple[str, date, int]]:
    """Return the cells (tag, origin month, age) that make an arm's served forecast."""
    out = []
    for month in months:
        q_age = cells.quarterly_age(month=month)
        out.append(
            {
                "Q0": ("N0", month, q_age),
                "M0": ("N0", month, 0),
                "QC": ("NC", month, q_age),
                "MC": ("NC", month, 0),
                "NP": ("NP", month, 0),
                "NC5": ("NC5", month, 0),
                "Q0h1": ("N0h1", month, q_age),
                "Q0h2": ("N0h2", month, q_age),
            }[arm]
        )
    return out


def read_cells(*, triples: list[tuple[str, date, int]], part: str) -> pl.DataFrame:
    """Return the rows of the cells, restricted to the part."""
    frames = [
        pl.read_parquet(cells.cell_path(tag=tag, month=month, age=age)).filter(
            pl.col("part") == part
        )
        for tag, month, age in triples
    ]
    return pl.concat(frames)


def grid(*, frame: pl.DataFrame, value: str | pl.Expr, mask: pl.Expr, months: tuple[date, ...]):  # noqa: ANN201
    """Return per-month, per-block sums and counts of a value over the masked rows.

    Args:
        frame: Rows with `month` and `block`.
        value: A column name or expression whose sum is wanted.
        mask: Rows that count.
        months: The month order of the first axis.

    Returns:
        The sums and the counts, each of shape (months, blocks).
    """
    expr = pl.col(value) if isinstance(value, str) else value
    grouped = (
        frame.filter(mask).group_by("month", "block").agg(total=expr.sum(), n=pl.len()).to_dicts()
    )
    sums = np.zeros((len(months), N_BLOCKS))
    counts = np.zeros((len(months), N_BLOCKS))
    index = {m: i for i, m in enumerate(months)}
    for row in grouped:
        sums[index[row["month"]], row["block"]] = row["total"]
        counts[index[row["month"]], row["block"]] = row["n"]
    return sums, counts


def calendar_layout(*, months: tuple[date, ...], part: str) -> np.ndarray:
    """Return which of each month's 4 blocks hold origin dates in the part, as (months, blocks)."""
    first = paths.DEV_FIRST_ORIGIN if part == "dev" else paths.CONF_FIRST_ORIGIN
    last = paths.DEV_LAST_ORIGIN if part == "dev" else date.max
    layout = np.zeros((len(months), N_BLOCKS), dtype=bool)
    for i, month in enumerate(months):
        end = date(month.year + month.month // 12, month.month % 12 + 1, 1) - timedelta(days=1)
        for day in range(max(month, first).day, min(end, last).day + 1):
            layout[i, min((day - 1) // 7, N_BLOCKS - 1)] = True
    return layout


def block_layout(*, months: tuple[date, ...], part: str) -> np.ndarray:
    """Return which blocks hold scored half-hours in Q0's cells, as (months, blocks) booleans.

    Args:
        months: The origin months scored.
        part: The part of the run, `dev` or `conf`.

    Returns:
        A boolean array, True where Q0 holds scored half-hours in the month's block.

    Raises:
        ValueError: If a block holds rows although the part's origin dates cannot reach it.
    """
    frame = read_cells(triples=arm_cells(arm="Q0", months=months), part=part)
    _, counts = error_grid(frame=frame, months=months)
    layout = counts > 0
    possible = calendar_layout(months=months, part=part)
    if (layout & ~possible).any():
        msg = "Q0 holds rows in a block that the part's origin dates cannot reach"
        raise ValueError(msg)
    return layout


def draws(*, valid: np.ndarray, resamples: int) -> np.ndarray:
    """Return the block indices of every resample: (resamples, months, 4) integers in -1..3.

    Each month draws as many blocks as it has non-empty blocks, with replacement, from its own
    non-empty blocks. The remaining slots hold -1, which `resum` reads as a zero block.
    """
    rng = np.random.default_rng(RNG_SEED)
    n_months = valid.shape[0]
    idx = np.full((resamples, n_months, N_BLOCKS), -1, dtype=np.int64)
    for i in range(n_months):
        own = np.flatnonzero(valid[i])
        idx[:, i, : own.size] = own[rng.integers(0, own.size, size=(resamples, own.size))]
    return idx


def resum(*, table: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Return each resample's per-month sum of a (months, blocks) table: (resamples, months)."""
    padded = np.concatenate([table, np.zeros((table.shape[0], 1))], axis=1)
    months = np.arange(table.shape[0])[None, :, None]
    return padded[months, idx].sum(axis=2)


def monthly_error(*, sums: np.ndarray, counts: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """Return the resampled E(m) of every month: (resamples, months)."""
    with np.errstate(invalid="ignore", divide="ignore"):
        return resum(table=sums, idx=idx) / resum(table=counts, idx=idx)


def seasonal_bias(*, error: np.ndarray, columns: list[int]) -> np.ndarray:
    """Return SB of each resample over the chosen month columns."""
    return np.abs(error[:, columns]).mean(axis=1)


def interval(*, values: np.ndarray, level: float) -> tuple[float, float]:
    """Return the two-sided percentile interval of the resampled values at the level (percent)."""
    tail = (100.0 - level) / 2.0
    lo, hi = np.nanpercentile(values, [tail, 100.0 - tail])
    return float(lo), float(hi)


def month_columns(*, months: tuple[date, ...], calendar_months: tuple[int, ...]) -> list[int]:
    """Return the positions of the origin months whose calendar month is in `calendar_months`."""
    return [i for i, m in enumerate(months) if m.month in calendar_months]


def error_grid(*, frame: pl.DataFrame, months: tuple[date, ...]) -> tuple[np.ndarray, np.ndarray]:
    """Return the sums of err and the counts of rows with the sun 5 degrees or more up."""
    return grid(
        frame=frame,
        value="err",
        mask=pl.col("elevation_deg") >= paths.MIN_ELEVATION_DEG,
        months=months,
    )


def point_error(*, sums: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Return E(m) of the full sample per month."""
    return sums.sum(axis=1) / counts.sum(axis=1)


def contrast_rows(
    *,
    arm: pl.DataFrame,
    reference: pl.DataFrame,
    column: str,
    months: tuple[date, ...],
    only_clear: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Return per-block sums of the paired row differences and the row counts.

    Args:
        arm: The scored rows of the arm.
        reference: The scored rows of the reference arm.
        column: The loss column to difference.
        months: The origin months scored.
        only_clear: Whether to keep only the rows forecast to be clear.

    Returns:
        The per-block sums of the differences and the per-block row counts.

    Raises:
        ValueError: If the two arms do not hold the same rows.
    """
    keys = ["time_series_id", "init_time", "time"]
    joined = arm.select(*keys, "month", "block", "clear", a=column).join(
        reference.select(*keys, b=column), on=keys, how="inner"
    )
    if joined.height != arm.height or joined.height != reference.height:
        msg = f"arms hold different rows: {arm.height}, {reference.height}, {joined.height} shared"
        raise ValueError(msg)
    mask = pl.col("clear") if only_clear else pl.lit(value=True)
    return grid(frame=joined, value=pl.col("a") - pl.col("b"), mask=mask, months=months)


def mean_interval(
    *, sums: np.ndarray, counts: np.ndarray, idx: np.ndarray, level: float
) -> dict[str, float]:
    """Return the point estimate and the interval of a ratio of block sums."""
    point = float(sums.sum() / counts.sum())
    values = resum(table=sums, idx=idx).sum(axis=1) / resum(table=counts, idx=idx).sum(axis=1)
    lo, hi = interval(values=values, level=level)
    return {"point": point, "lo": lo, "hi": hi}


def harm_guard(*, contrasts: dict[str, dict[str, float]], share_gt99: float) -> dict[str, Any]:
    """Return the harm-guard flags of an arm against Q0, from its contrast intervals."""
    limits = {
        "crps": (contrasts["crps"], paths.CRPS_LIMIT),
        "q01": (contrasts["pin01"], paths.Q01_LIMIT),
        "tail": (contrasts["tail"], paths.TAIL_LIMIT),
    }
    flags = {name: bool(c["hi"] < limit) for name, (c, limit) in limits.items()}
    undecided = {name: bool(c["hi"] - c["lo"] > limit) for name, (c, limit) in limits.items()}
    flags = {name: ok and not undecided[name] for name, ok in flags.items()}
    flags["q99_share"] = bool(share_gt99 >= paths.Q99_SHARE_MIN)
    return {**flags, "undecided": undecided, "passed": all(flags.values())}


def score_part(*, part: str, arms: tuple[str, ...], level: float) -> dict[str, Any]:
    """Return the facts of one part: SB per arm, contrasts against Q0, guards, and the age grid."""
    months = paths.DEV_MONTHS if part == "dev" else paths.CONF_MONTHS
    idx = draws(valid=block_layout(months=months, part=part), resamples=paths.RESAMPLES)
    high = month_columns(
        months=months,
        calendar_months=paths.HIGH_BIAS_DEV if part == "dev" else paths.HIGH_BIAS_CONF,
    )
    frames = {arm: read_cells(triples=arm_cells(arm=arm, months=months), part=part) for arm in arms}
    reference = frames["Q0"]
    facts: dict[str, Any] = {"part": part, "level": level, "months": [f"{m:%Y-%m}" for m in months]}
    errors = {arm: error_grid(frame=frames[arm], months=months) for arm in arms}
    sb = {
        arm: seasonal_bias(
            error=monthly_error(sums=s, counts=n, idx=idx), columns=list(range(len(months)))
        )
        for arm, (s, n) in errors.items()
    }
    sb_high = {
        arm: seasonal_bias(error=monthly_error(sums=s, counts=n, idx=idx), columns=high)
        for arm, (s, n) in errors.items()
    }
    point = {arm: point_error(sums=s, counts=n) for arm, (s, n) in errors.items()}
    facts["E_by_month"] = {arm: [float(x) for x in point[arm]] for arm in arms}
    facts["E_ci"] = {
        arm: [
            interval(values=monthly_error(sums=sums, counts=counts, idx=idx)[:, i], level=95.0)
            for i in range(len(months))
        ]
        for arm, (sums, counts) in errors.items()
    }
    facts["SB"] = {arm: float(np.abs(point[arm]).mean()) for arm in arms}
    facts["SB_high"] = {arm: float(np.abs(point[arm][high]).mean()) for arm in arms}
    facts["arms"] = {}
    for arm in arms:
        if arm == "Q0":
            continue
        entry: dict[str, Any] = {}
        diff = sb[arm] - sb["Q0"]
        entry["SB_diff"] = {
            "point": facts["SB"][arm] - facts["SB"]["Q0"],
            **dict(zip(("lo", "hi"), interval(values=diff, level=level), strict=True)),
        }
        entry["SB_reduction"] = float(1.0 - facts["SB"][arm] / facts["SB"]["Q0"])
        diff_high = sb_high[arm] - sb_high["Q0"]
        entry["SB_high_diff"] = {
            "point": facts["SB_high"][arm] - facts["SB_high"]["Q0"],
            **dict(zip(("lo", "hi"), interval(values=diff_high, level=level), strict=True)),
        }
        contrasts = {}
        for column in ("crps", "pin01", "tail", "mae"):
            sums, counts = contrast_rows(
                arm=frames[arm],
                reference=reference,
                column=column,
                months=months,
                only_clear=column == "tail",
            )
            contrasts[column] = mean_interval(sums=sums, counts=counts, idx=idx, level=level)
        entry["contrasts"] = contrasts
        entry["share_gt99"] = col_mean(frames[arm], "gt99")
        entry["harm_guard"] = harm_guard(contrasts=contrasts, share_gt99=entry["share_gt99"])
        removes = (
            entry["SB_reduction"] >= paths.REMOVE_SHARE
            and entry["SB_diff"]["hi"] < 0
            and entry["harm_guard"]["passed"]
        )
        entry["removes"] = bool(removes)
        entry["lowers"] = bool(entry["SB_diff"]["hi"] < 0)
        facts["arms"][arm] = entry
    facts["share_gt99"] = {arm: col_mean(frames[arm], "gt99") for arm in arms}
    facts["absolute"] = {
        arm: {
            "crps": col_mean(frames[arm], "crps"),
            "mae": col_mean(frames[arm], "mae"),
            "pin01": col_mean(frames[arm], "pin01"),
            "pin05": col_mean(frames[arm], "pin05"),
            "pin95": col_mean(frames[arm], "pin95"),
            "pin99": col_mean(frames[arm], "pin99"),
            "tail_clear": col_mean(frames[arm].filter(pl.col("clear")), "tail"),
            "coverage_q05_q95": col_mean(frames[arm], "le95") - col_mean(frames[arm], "le05"),
            "share_lt01": col_mean(frames[arm], "lt01"),
            "rows": frames[arm].height,
        }
        for arm in arms
    }
    return facts


def age_grid(*, part: str) -> dict[str, Any]:
    """Return E(m) by origin month and refit age for families N0 and NC, and contrast A."""
    months = paths.DEV_MONTHS if part == "dev" else paths.CONF_MONTHS
    idx = draws(valid=block_layout(months=months, part=part), resamples=paths.RESAMPLES)
    out: dict[str, Any] = {}
    old_age = paths.AGES[-1]
    for family in ("N0", "NC"):
        table = {}
        grids = {}
        for age in paths.AGES:
            frame = read_cells(triples=[(family, m, age) for m in months], part=part)
            grids[age] = error_grid(frame=frame, months=months)
            table[age] = [float(x) for x in point_error(sums=grids[age][0], counts=grids[age][1])]
        out[f"{family}_E_by_month_and_age"] = table
        if family == "N0":
            old = np.abs(
                monthly_error(sums=grids[old_age][0], counts=grids[old_age][1], idx=idx)
            ).mean(axis=1)
            new = np.abs(monthly_error(sums=grids[0][0], counts=grids[0][1], idx=idx)).mean(axis=1)
            diff = old - new
            point = float(
                np.abs(np.array(table[old_age])).mean() - np.abs(np.array(table[0])).mean()
            )
            out["A"] = {
                "point": point,
                **dict(
                    zip(
                        ("lo", "hi"),
                        interval(values=diff, level=paths.DEV_LEVEL if part == "dev" else 95.0),
                        strict=True,
                    )
                ),
            }
    return out


def interaction(*, part: str) -> dict[str, float]:
    """Return the interaction (MC - QC) - (M0 - Q0) in SB, as a point estimate and interval."""
    months = paths.DEV_MONTHS if part == "dev" else paths.CONF_MONTHS
    idx = draws(valid=block_layout(months=months, part=part), resamples=paths.RESAMPLES)
    sb = {}
    for arm in ("Q0", "M0", "QC", "MC"):
        frame = read_cells(triples=arm_cells(arm=arm, months=months), part=part)
        s, n = error_grid(frame=frame, months=months)
        sb[arm] = seasonal_bias(
            error=monthly_error(sums=s, counts=n, idx=idx), columns=list(range(len(months)))
        )
    values = (sb["MC"] - sb["QC"]) - (sb["M0"] - sb["Q0"])
    lo, hi = interval(values=values, level=95.0)
    return {"lo": lo, "hi": hi, "point_resample_mean": float(values.mean())}


def placebo(*, part: str) -> dict[str, Any]:
    """Return the seed placebo: Q0 from seeds 300-309 against 310-319, in SB and CRPS."""
    months = paths.DEV_MONTHS if part == "dev" else paths.CONF_MONTHS
    idx = draws(valid=block_layout(months=months, part=part), resamples=paths.RESAMPLES)
    h1 = read_cells(triples=arm_cells(arm="Q0h1", months=months), part=part)
    h2 = read_cells(triples=arm_cells(arm="Q0h2", months=months), part=part)
    s1, n1 = error_grid(frame=h1, months=months)
    s2, n2 = error_grid(frame=h2, months=months)
    cols = list(range(len(months)))
    sb1 = seasonal_bias(error=monthly_error(sums=s1, counts=n1, idx=idx), columns=cols)
    sb2 = seasonal_bias(error=monthly_error(sums=s2, counts=n2, idx=idx), columns=cols)
    lo, hi = interval(values=sb1 - sb2, level=paths.DEV_LEVEL)
    sums, counts = contrast_rows(
        arm=h1, reference=h2, column="crps", months=months, only_clear=False
    )
    return {
        "SB_diff": {"lo": lo, "hi": hi, "half_width": 0.5 * (hi - lo)},
        "SB_half1": float(np.abs(point_error(sums=s1, counts=n1)).mean()),
        "SB_half2": float(np.abs(point_error(sums=s2, counts=n2)).mean()),
        "crps": mean_interval(sums=sums, counts=counts, idx=idx, level=paths.DEV_LEVEL),
    }


def calendar_placebo(*, part: str) -> dict[str, Any]:
    """Return NP (permuted calendar, 5 seeds) minus NC (true calendar, the same 5 seeds) in SB."""
    months = paths.DEV_MONTHS if part == "dev" else paths.CONF_MONTHS
    idx = draws(valid=block_layout(months=months, part=part), resamples=paths.RESAMPLES)
    cols = list(range(len(months)))
    sb = {}
    point = {}
    for arm in ("NP", "NC5"):
        frame = read_cells(triples=arm_cells(arm=arm, months=months), part=part)
        s, n = error_grid(frame=frame, months=months)
        sb[arm] = seasonal_bias(error=monthly_error(sums=s, counts=n, idx=idx), columns=cols)
        point[arm] = float(np.abs(point_error(sums=s, counts=n)).mean())
    lo, hi = interval(values=sb["NP"] - sb["NC5"], level=paths.DEV_LEVEL)
    return {
        "SB_NP": point["NP"],
        "SB_NC_5_seeds": point["NC5"],
        "SB_diff_NP_minus_NC": {"point": point["NP"] - point["NC5"], "lo": lo, "hi": hi},
    }


def controls_passed() -> dict[str, bool]:
    """Return the fit identity check and the known-answer checks, which must have run and passed.

    Returns:
        Whether the identity check passed and whether every known-answer check ran.

    Raises:
        FileNotFoundError: If `controls.json` or `checks.json` does not exist.
    """
    identity = json.loads((paths.DATA_DIR / "controls.json").read_text())["identity"]["passed"]
    checks = json.loads((paths.DATA_DIR / "checks.json").read_text())
    needed = ("calendar", "bookkeeping", "bootstrap", "blocks", "lookahead")
    return {"identity": bool(identity), "checks": all(name in checks for name in needed)}


def reproduction(*, part: str) -> dict[str, Any]:
    """Return Q0 against experiment 745's PM30 (30 seeds) on the part's rows: CRPS and SB."""
    months = paths.DEV_MONTHS if part == "dev" else paths.CONF_MONTHS
    q0 = read_cells(triples=arm_cells(arm="Q0", months=months), part=part)
    if paths.SMOKE:
        print(
            "smoke test: experiment 745's PM30 starts on 2025-11-01, so no reproduction", flush=True
        )
        return {
            "crps_q0": col_mean(q0, "crps"),
            "crps_pm30": col_mean(q0, "crps"),
            "SB_q0": 0.0,
            "SB_pm30": 0.0,
            "rows": q0.height,
        }
    path = p745.export_path(arm="PM30")
    sites = pv_sites().select(
        pl.col("time_series_id").cast(pl.Int8), capacity_mw="effective_capacity_mw"
    )
    pm = (
        pl.scan_parquet(path)
        .select(
            pl.col("time_series_id").cast(pl.Int8),
            pl.col("valid_time").alias("time"),
            pl.col("nwp_init_time").alias("init_time"),
            *common.QUANTILES,
        )
        .collect()
        .join(sites, on="time_series_id")
    )
    joined = q0.select(
        "time_series_id", "init_time", "time", "month", "block", "actual", "elevation_deg", "crps"
    ).join(pm, on=["time_series_id", "init_time", "time"], how="inner")
    if joined.height != q0.height:
        msg = f"PM30 covers {joined.height} of Q0's {q0.height} rows"
        raise ValueError(msg)
    cap = joined["capacity_mw"].to_numpy()
    fractions = np.stack(
        [joined[q].to_numpy().astype(np.float64) / cap for q in common.QUANTILES], axis=1
    )
    actual = joined["actual"].to_numpy().astype(np.float64)
    losses = rows775.arm_losses(quantiles=fractions, actual=actual)
    joined = joined.with_columns(
        err=pl.Series(100.0 * (fractions[:, 5] - actual)), crps_pm30=pl.Series(losses["crps"])
    )
    s_pm, n_pm = error_grid(frame=joined, months=months)
    s_q, n_q = error_grid(frame=q0, months=months)
    return {
        "crps_q0": col_mean(q0, "crps"),
        "crps_pm30": col_mean(joined, "crps_pm30"),
        "SB_q0": float(np.abs(point_error(sums=s_q, counts=n_q)).mean()),
        "SB_pm30": float(np.abs(point_error(sums=s_pm, counts=n_pm)).mean()),
        "rows": joined.height,
    }


def believability(*, arm: str, part: str) -> dict[str, Any]:
    """Return the share of eligible forecast-clear day-ahead farm-days whose peak beats q99's."""
    months = paths.DEV_MONTHS if part == "dev" else paths.CONF_MONTHS
    pieces = [
        pl.read_parquet(cells.cell_path(tag=tag, month=month, age=age, farm_days=True))
        for tag, month, age in arm_cells(arm=arm, months=months)
    ]
    days = pl.concat(pieces).filter(
        (pl.col("part") == part)
        & pl.col("clear")
        & (pl.col("n_obs") >= cells.MIN_PRESENT_SHARE * pl.col("n_rows"))
    )
    beaten = days.filter(pl.col("obs_peak_mw") > pl.col("q99_peak_mw"))
    return {"farm_days": days.height, "share": beaten.height / max(days.height, 1)}


def strata_check(*, part: str) -> dict[str, Any]:
    """Return each origin month's count of non-empty 7-day blocks and the distinct resamples."""
    months = paths.DEV_MONTHS if part == "dev" else paths.CONF_MONTHS
    frame = read_cells(triples=arm_cells(arm="Q0", months=months), part=part)
    _, counts = error_grid(frame=frame, months=months)
    blocks = [int((counts[i] > 0).sum()) for i in range(len(months))]
    distinct = [math.comb(2 * n - 1, n) if n > 0 else 0 for n in blocks]
    joint = math.prod(distinct)
    return {
        "distinct_joint_resamples": joint,
        "months": [f"{m:%Y-%m}" for m in months],
        "blocks": blocks,
        "distinct_resamples": distinct,
        "ok": all(n >= paths.MIN_BLOCKS_PER_MONTH for n in blocks) if part == "dev" else True,
    }


def descriptive(*, part: str, arms: tuple[str, ...]) -> dict[str, Any]:
    """Return the tables that explain a result and decide nothing.

    The tables hold, per arm: the signed error by month for dawn and dusk (elevation under 5
    degrees), the error weighted by the sine of the elevation, the relative error, the error by
    valid month, the CRPS and normalised MAE by lead band, SB with each farm left out, the error
    by farm and origin month, the median minus the mixture mean by farm, and the climatology row.
    """
    months = paths.DEV_MONTHS if part == "dev" else paths.CONF_MONTHS
    out: dict[str, Any] = {}
    for arm in arms:
        frame = read_cells(triples=arm_cells(arm=arm, months=months), part=part)
        up = frame.filter(pl.col("elevation_deg") >= paths.MIN_ELEVATION_DEG)
        by_month = lambda f, expr: {  # noqa: E731 - a one-line table builder
            f"{k:%Y-%m}": float(v)
            for k, v in f.group_by("month").agg(expr.alias("v")).sort("month").iter_rows()
        }
        weight = np.sin(np.radians(frame["elevation_deg"].to_numpy()))
        weighted = frame.with_columns(w=pl.Series(weight), we=pl.Series(weight) * pl.col("err"))
        valid_month = (
            up.with_columns(v=(pl.col("time") - pl.duration(minutes=15)).dt.truncate("1mo"))
            .group_by("v")
            .agg(pl.col("err").mean())
            .sort("v")
        )
        leave_out = {}
        for farm in frame["time_series_id"].unique().sort().to_list():
            kept = up.filter(pl.col("time_series_id") != farm)
            leave_out[str(farm)] = float(
                np.abs(
                    np.array(list(by_month(kept, pl.col("err").mean()).values()), dtype=float)
                ).mean()
            )
        out[arm] = {
            "dawn_dusk_E": by_month(
                frame.filter(pl.col("elevation_deg") < paths.MIN_ELEVATION_DEG),
                pl.col("err").mean(),
            ),
            "weighted_E": by_month(weighted, pl.col("we").sum() / pl.col("w").sum()),
            "relative_E": by_month(up, pl.col("err").sum() / (100.0 * pl.col("actual").sum())),
            "E_by_valid_month": {f"{r[0]:%Y-%m}": float(r[1]) for r in valid_month.iter_rows()},
            "by_band": {
                r["band"]: {"crps": float(r["crps"]), "mae": float(r["mae"]), "rows": r["n"]}
                for r in frame.group_by("band")
                .agg(pl.col("crps").mean(), pl.col("mae").mean(), n=pl.len())
                .to_dicts()
            },
            "SB_leaving_one_farm_out": leave_out,
            "E_by_farm_and_month": {
                f"{r['time_series_id']}|{r['month']:%Y-%m}": float(r["err"])
                for r in up.group_by("time_series_id", "month").agg(pl.col("err").mean()).to_dicts()
            },
            "median_minus_mean_by_farm": {
                str(r["time_series_id"]): float(r["gap"])
                for r in frame.group_by("time_series_id").agg(pl.col("gap").mean()).to_dicts()
            },
        }
    out["climatology"] = climatology_row(part=part)
    return out


def climatology_row(*, part: str) -> dict[str, Any]:
    """Return the month-by-half-hour climatology's CRPS and normalised MAE on the part's rows."""
    months = paths.DEV_MONTHS if part == "dev" else paths.CONF_MONTHS
    rows = read_cells(triples=arm_cells(arm="M0", months=months), part=part)
    sites = pv_sites()
    forecast = rows.select(
        "time_series_id",
        nwp_init_time="init_time",
        valid_time="time",
        **{q: pl.lit(0.0) for q in common.QUANTILES},
    )
    clim = e742.climatology(sites=sites, forecast=forecast, refits=list(paths.QUARTERLY_REFITS))
    clim = clim.rename({"nwp_init_time": "init_time", "valid_time": "time"}).join(
        sites.select(pl.col("time_series_id").cast(pl.Int8), capacity_mw="effective_capacity_mw"),
        on="time_series_id",
    )
    joined = rows.select("time_series_id", "init_time", "time", "actual").join(
        clim.select("time_series_id", "init_time", "time", "capacity_mw", *common.QUANTILES),
        on=["time_series_id", "init_time", "time"],
        how="inner",
    )
    kept = joined.drop_nulls(list(common.QUANTILES))
    cap = kept["capacity_mw"].to_numpy()
    fractions = np.stack(
        [kept[q].to_numpy().astype(np.float64) / cap for q in common.QUANTILES], axis=1
    )
    losses = rows775.arm_losses(
        quantiles=fractions, actual=kept["actual"].to_numpy().astype(np.float64)
    )
    return {
        "rows": kept.height,
        "of_rows": rows.height,
        "crps": float(np.mean(losses["crps"])),
        "mae": float(np.mean(losses["mae"])),
    }


def verdict_of(*, dev: dict[str, Any], controls_ok: bool, strata_ok: bool) -> dict[str, Any]:
    """Apply the decision rule to the development facts and return the verdict before the block."""
    arms: dict[str, dict[str, Any]] = dev["arms"]
    if not (controls_ok and strata_ok):
        return {
            "dev_state": "inconclusive",
            "dev_removes": [],
            "dev_lowers": [],
            "best_arm": None,
            "reason": "a control failed",
        }
    removing = {a: e for a, e in arms.items() if a in TREATMENTS and e["removes"]}
    lowering = {a: e for a, e in arms.items() if a in TREATMENTS and e["lowers"]}
    sb: dict[str, float] = dev["SB"]
    pool = removing or lowering
    best = min(pool, key=lambda a: sb[a]) if pool else None
    return {
        "dev_removes": sorted(removing),
        "dev_lowers": sorted(lowering),
        "best_arm": best,
        "dev_state": "removes" if removing else "lowers" if lowering else "none",
    }


def final_verdict(*, dev_verdict: dict[str, Any], conf: dict[str, Any] | None) -> str:
    """Return the verdict word from the development state and the confirmatory block."""
    state = dev_verdict["dev_state"]
    if state == "inconclusive":
        return "inconclusive"
    if state == "none":
        return "not supported"
    best = dev_verdict["best_arm"]
    confirmed = False
    if conf is not None:
        entry = conf["arms"][best]
        confirmed = bool(
            entry["SB_reduction"] >= paths.CONF_SHARE
            and entry["SB_diff"]["hi"] < 0
            and entry["harm_guard"]["passed"]
        )
    if state == "removes" and confirmed:
        return "supported"
    return "partly supported"


def main() -> None:
    """Score a part and write its facts and report."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("dev", "conf"), required=True)
    parser.add_argument(
        "--post-hoc-all-arms",
        action="store_true",
        help="Score every arm in the confirmatory block when no arm lowered SB in development.",
    )
    args = parser.parse_args()
    out_dir = paths.SCORE_DIR / (args.part + ("_post_hoc" if args.post_hoc_all_arms else ""))
    out_dir.mkdir(parents=True, exist_ok=True)
    started = datetime.now(tz=UTC)
    if args.part == "dev":
        facts = score_part(part="dev", arms=ARMS, level=paths.DEV_LEVEL)
        facts["age"] = age_grid(part="dev")
        facts["placebo"] = placebo(part="dev")
        facts["calendar_placebo"] = calendar_placebo(part="dev")
        facts["controls"] = controls_passed()
        facts["interaction"] = interaction(part="dev")
        facts["reproduction"] = reproduction(part="dev")
        facts["believability"] = {arm: believability(arm=arm, part="dev") for arm in ARMS}
        facts["strata"] = strata_check(part="dev")
        facts["descriptive"] = descriptive(part="dev", arms=ARMS)
        repro: dict[str, Any] = facts["reproduction"]
        half: float = facts["placebo"]["SB_diff"]["half_width"]
        controls_ok = bool(
            all(facts["controls"].values())
            and abs(repro["crps_q0"] - repro["crps_pm30"]) <= paths.CRPS_REPRO_LIMIT
            and abs(repro["SB_q0"] - repro["SB_pm30"]) <= half
        )
        facts["controls_ok"] = controls_ok
        facts["verdict_state"] = verdict_of(
            dev=facts, controls_ok=controls_ok, strata_ok=facts["strata"]["ok"]
        )
        facts["verdict_before_confirmation"] = final_verdict(
            dev_verdict=facts["verdict_state"],
            conf=None,
        )
    else:
        paths.require_marker(name="development")
        dev = json.loads((paths.SCORE_DIR / "dev" / "facts.json").read_text())
        best = dev["verdict_state"]["best_arm"]
        if best is None and args.post_hoc_all_arms:
            facts = score_part(part="conf", arms=ARMS, level=paths.CONF_LEVEL)
            facts["post_hoc"] = "every arm scored in the confirmatory block; decides nothing"
            facts["strata"] = strata_check(part="conf")
            facts["descriptive"] = descriptive(part="conf", arms=ARMS)
            facts["written"] = f"{started}"
            (out_dir / "facts.json").write_text(json.dumps(facts, indent=2, default=float))
            print(json.dumps(facts, indent=2, default=float))
            return
        if best is None:
            print(f"development state {dev['verdict_state']['dev_state']}: no confirmatory block")
            return
        facts = score_part(part="conf", arms=("Q0", best), level=paths.CONF_LEVEL)
        facts["best_arm"] = best
        facts["strata"] = strata_check(part="conf")
        facts["descriptive"] = descriptive(part="conf", arms=("Q0", best))
        facts["verdict"] = final_verdict(dev_verdict=dev["verdict_state"], conf=facts)
    facts["written"] = f"{started}"
    (out_dir / "facts.json").write_text(json.dumps(facts, indent=2, default=float))
    print(json.dumps(facts, indent=2, default=float))


if __name__ == "__main__":
    paths.guarded_main(main)
