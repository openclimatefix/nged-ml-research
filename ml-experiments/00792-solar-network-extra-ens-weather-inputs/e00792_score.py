r"""Score experiment 792: arms C0 to C4 and the placebo C1p, development and confirmatory rows.

Rows are the daylight half-hours (sun at least 5 degrees up) of the six farms whose valid time has
observed power, from origins whose whole 348-hour horizon is observed, outside experiment 788's data
gap of origins 2026-06-17 to 2026-06-30. The development block is origin months 2026-03 to 2026-10
and the confirmatory block is origins 2026-11-01 to 2026-11-27; every arm is joined to the same rows
and an arm that lacks a row raises. Each arm's quantiles are the mean over seeds 300 to 305, sorted.

Per row, in points of the farm's effective capacity: the error of the median
`100 * (q50 / capacity) - 100 * (observed / capacity)` (positive when too high), its absolute value
(the metric), the pinball loss of each quantile level, the CRPS (twice the mean pinball loss over
the 11 levels), the upper-tail loss (the mean of the q95 and q99 losses), and whether the
observation lies above q99.

The statistics are experiment 788's: 7-day blocks of origins are resampled within each origin month
with one set of draws for every column, so every contrast is paired. A month's statistic is its
rows' mean; a block's statistic is the mean over its months. The eight deciding contrasts (arms C1
to C4, each on the development autumn and on all development months) use a 99.375% interval; the
confirmatory contrast of the best arm uses 95%. `--part dev` writes `scores/facts_dev.json`;
`--part confirm` refuses to run before it exists, and writes `scores/facts_confirm.json`.

    PYTHONPATH=<folders of experiments 666, 745, 782, 788, and 792> \
        .venv/bin/python ml-experiments/00792-*/e00792_score.py --part dev
"""

import argparse
import json
import os
from datetime import UTC, date, datetime, timedelta
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00745_common as p745
import e00788_decompose as e788
import e00792_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={
        e788: ("observed_power", "GAP_FIRST", "GAP_LAST", "HORIZON_HOURS"),
        common: ("QUANTILES",),
    }
)

KEYS: Final[list[str]] = ["time_series_id", "init_time", "time"]
CHALLENGERS: Final[tuple[str, ...]] = ("C1", "C2", "C3", "C4")
N_BLOCKS: Final[int] = 4
RNG_SEED: Final[int] = 792
DECIDING_LEVEL: Final[float] = 100.0 * (1.0 - 0.05 / 8)
CONFIRM_LEVEL: Final[float] = 95.0
STATS: Final[tuple[str, ...]] = (
    "abs",
    "crps",
    "q01",
    "q05",
    "q95",
    "q99",
    "uptail",
    "err",
    "above99",
)
BAR_SMALL: Final[float] = 0.05
BAR_LARGE: Final[float] = 0.10
ADDED_COLUMNS: Final[dict[str, int]] = {"C1": 3, "C2": 3, "C3": 8, "C4": 14}
GUARD_CRPS: Final[float] = 0.02
GUARD_TAIL: Final[float] = 0.05
GUARD_ABOVE99: Final[float] = 0.5
LEVELS: Final[dict[str, float]] = {q: int(q[1:]) / 100.0 for q in common.QUANTILES}


def bar_of(*, arm: str) -> float:
    """Return the porting bar of an arm: 0.05 for up to three added columns, else 0.10."""
    return BAR_SMALL if ADDED_COLUMNS[arm] <= 3 else BAR_LARGE


def served_arm(*, arm: str, refit: datetime) -> pl.DataFrame:
    """Return the seed-averaged, row-sorted quantiles and mixture mean of an arm for one month.

    Args:
        arm: The arm name, such as `C1`.
        refit: The first day of the refit month.

    Returns:
        One row per scored half-hour with the arm's quantiles and mixture mean.

    Raises:
        ValueError: If a row is missing from some seed's table.
    """
    end = datetime.combine(
        paths.month_add(start=refit.date(), months=1), datetime.min.time(), tzinfo=UTC
    )
    pieces = [
        pl.scan_parquet(paths.fit_path(arm=arm, refit=refit, seed=seed))
        .filter((pl.col("init_time") >= refit) & (pl.col("init_time") < end))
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
            pl.col("mean_mw").mean(),
            *[pl.col(q).mean() for q in common.QUANTILES],
            n=pl.len(),
        )
    )
    if not (merged["n"] == len(paths.SEEDS)).all():
        msg = f"{arm} refit {refit:%Y-%m}: a row is missing from some seed's table"
        raise ValueError(msg)
    values = np.sort(merged.select(list(common.QUANTILES)).to_numpy(), axis=1)
    return merged.select(*KEYS, "mean_mw").with_columns(
        **{q: pl.Series(values[:, i]) for i, q in enumerate(common.QUANTILES)}
    )


def base_rows(*, refits: list[datetime], sites: list[str]) -> pl.DataFrame:
    """Return the scored rows of the given refit months: keys, capacity, observed power, block."""
    meta = pv_sites().filter(pl.col("site").is_in(sites))
    capacity = meta.select(pl.col("time_series_id").cast(pl.Int8), cap_mw="effective_capacity_mw")
    observed = e788.observed_power().rename({"valid_time": "time"})
    last_observed = observed.select(pl.col("time").max()).item()
    inputs = pl.concat(
        [
            pl.read_parquet(
                paths.input_path(site=site),
                columns=["time_series_id", "init_time", "time", "elevation_deg"],
            )
            for site in sites
        ]
    ).with_columns(pl.col("time_series_id").cast(pl.Int8))
    pieces = []
    for refit in refits:
        end = datetime.combine(
            paths.month_add(start=refit.date(), months=1), datetime.min.time(), tzinfo=UTC
        )
        last_init = paths.LAST_INIT
        month = inputs.filter(
            (pl.col("init_time") >= refit)
            & (pl.col("init_time") < end)
            & (pl.col("init_time") <= last_init)
        )
        pieces.append(month.with_columns(month_start=pl.lit(refit.date())))
    frame = (
        pl.concat(pieces)
        .join(capacity, on="time_series_id")
        .join(observed, on=["time_series_id", "time"], how="inner")
        .filter(
            (pl.col("elevation_deg") >= paths.MIN_ELEVATION_DEG)
            & ~pl.col("init_time").dt.date().is_between(e788.GAP_FIRST, e788.GAP_LAST)
            & (pl.col("init_time") + pl.duration(hours=e788.HORIZON_HOURS) <= last_observed)
        )
    )
    return frame.with_columns(
        block=((pl.col("init_time").dt.day() - 1) // 7).clip(upper_bound=N_BLOCKS - 1),
        lead_hours=(pl.col("time") - pl.col("init_time")).dt.total_minutes() / 60.0,
    )


def pinball(*, y: pl.Expr, q_pts: pl.Expr, level: float) -> pl.Expr:
    """Return the pinball loss of one quantile level, in points of capacity."""
    return pl.max_horizontal(level * (y - q_pts), (level - 1.0) * (y - q_pts))


def arm_statistics(*, rows: pl.DataFrame, served: pl.DataFrame) -> pl.DataFrame:
    """Return the per-row statistics of one arm, named `<stat>`, joined on `rows`' keys."""
    joined = rows.select(*KEYS, "cap_mw", "actual").join(
        served, on=KEYS, how="left", validate="1:1"
    )
    if joined["q50"].null_count():
        msg = f"an arm lacks {joined['q50'].null_count()} of the scored rows"
        raise ValueError(msg)
    y = 100.0 * pl.col("actual")
    pins = {
        q: pinball(y=y, q_pts=100.0 * pl.col(q) / pl.col("cap_mw"), level=lv)
        for q, lv in LEVELS.items()
    }
    return joined.select(
        *KEYS,
        err=100.0 * (pl.col("q50") / pl.col("cap_mw") - pl.col("actual")),
        gap=100.0 * (pl.col("q50") - pl.col("mean_mw")) / pl.col("cap_mw"),
        crps=2.0 * pl.mean_horizontal(*pins.values()),
        q01=pins["q01"],
        q05=pins["q05"],
        q95=pins["q95"],
        q99=pins["q99"],
        uptail=pl.mean_horizontal(pins["q95"], pins["q99"]),
        above99=(100.0 * pl.col("actual") > 100.0 * pl.col("q99") / pl.col("cap_mw")).cast(
            pl.Float64
        )
        * 100.0,
    ).with_columns(abs=pl.col("err").abs())


class Blocks:
    """Per-month, per-block sums of statistics, resampled by drawing blocks within months."""

    def __init__(self, *, rows: pl.DataFrame, columns: list[str]) -> None:
        """Sum each column and the row count over (month, block).

        Args:
            rows: The scored rows with `month_start` and `block` columns.
            columns: The statistic columns to sum.

        Raises:
            ValueError: If a month has fewer than `MIN_BLOCKS_PER_MONTH` non-empty blocks.
        """
        self.columns = columns
        self.months = sorted(rows["month_start"].unique().to_list())
        grouped = rows.group_by("month_start", "block").agg(
            *[pl.col(c).sum().alias(c) for c in columns], n=pl.len()
        )
        self.sums = np.zeros((len(self.months), N_BLOCKS, len(columns)))
        self.count = np.zeros((len(self.months), N_BLOCKS))
        for row in grouped.iter_rows(named=True):
            i = self.months.index(row["month_start"])
            self.count[i, row["block"]] = row["n"]
            for j, column in enumerate(columns):
                self.sums[i, row["block"], j] = row[column]
        nonempty = (self.count > 0).sum(axis=1)
        if (nonempty < paths.MIN_BLOCKS_PER_MONTH).any():
            bad = [self.months[i] for i in np.flatnonzero(nonempty < paths.MIN_BLOCKS_PER_MONTH)]
            msg = f"months {bad} have fewer than {paths.MIN_BLOCKS_PER_MONTH} non-empty blocks"
            raise ValueError(msg)
        self.ids = [np.flatnonzero(self.count[i] > 0) for i in range(len(self.months))]

    def point(self) -> np.ndarray:
        """Return the pooled mean of every column per month, shape (months, columns)."""
        return self.sums.sum(axis=1) / self.count.sum(axis=1)[:, None]

    def resample(self) -> np.ndarray:
        """Return the month means of every resample, shape (resamples, months, columns)."""
        rng = np.random.default_rng(RNG_SEED)
        out = np.zeros((paths.RESAMPLES, len(self.months), len(self.columns)))
        for i, ids in enumerate(self.ids):
            picks = ids[rng.integers(0, len(ids), size=(paths.RESAMPLES, len(ids)))]
            out[:, i, :] = (
                self.sums[i][picks].sum(axis=1) / self.count[i][picks].sum(axis=1)[:, None]
            )
        return out


def interval(*, draws: np.ndarray, level: float) -> list[float]:
    """Return the central `level`% interval of the draws along the first axis."""
    tail = (100.0 - level) / 2.0
    return [float(x) for x in np.percentile(draws, [tail, 100.0 - tail], axis=0)]


def block_months(*, months: list[date], block: str) -> list[int]:
    """Return the positions of the months that make up one reporting block."""
    if block == "autumn":
        return [months.index(m) for m in paths.AUTUMN_MONTHS if m in months]
    return list(range(len(months)))


def gather(*, rows: pl.DataFrame, arms: tuple[str, ...], blocks: tuple[str, ...]) -> dict[str, Any]:
    """Return every arm's block statistics and every contrast against C0."""
    stats = [f"{s}_{a}" for a in arms for s in STATS]
    engine = Blocks(rows=rows, columns=stats)
    point = engine.point()
    draws = engine.resample()
    column = {name: j for j, name in enumerate(stats)}
    months = engine.months
    facts: dict[str, Any] = {"months": [f"{m:%Y-%m}" for m in months], "arms": {}, "contrasts": {}}
    for block in blocks:
        pick = block_months(months=months, block=block)
        if not pick:
            continue
        for arm in arms:
            facts["arms"].setdefault(arm, {})[block] = {
                s: float(point[pick, column[f"{s}_{arm}"]].mean()) for s in STATS
            }
        pairs = [(arm, "C0") for arm in arms if arm != "C0"] + [("C1", "C1p")]
        for arm, reference in pairs:
            entry: dict[str, Any] = {}
            for s_name in STATS:
                delta = (
                    draws[:, pick, column[f"{s_name}_{arm}"]]
                    - draws[:, pick, column[f"{s_name}_{reference}"]]
                ).mean(axis=1)
                level = CONFIRM_LEVEL if block == "confirm" else DECIDING_LEVEL
                entry[s_name] = {
                    "point": float(
                        point[pick, column[f"{s_name}_{arm}"]].mean()
                        - point[pick, column[f"{s_name}_{reference}"]].mean()
                    ),
                    "interval": interval(draws=delta, level=level),
                    "level": level,
                }
            key = arm if reference == "C0" else f"{arm}_vs_{reference}"
            facts["contrasts"].setdefault(key, {})[block] = entry
    facts["by_month"] = {
        arm: {
            f"{m:%Y-%m}": {s: float(point[i, column[f"{s}_{arm}"]]) for s in STATS}
            for i, m in enumerate(months)
        }
        for arm in arms
    }
    return facts


def gains(*, facts: dict[str, Any], arm: str, block: str) -> dict[str, Any]:
    """Return whether an arm gains in a block, with the three conditions of the decision rule."""
    if block not in facts["contrasts"][arm]:
        return {
            "excludes_zero": False,
            "size_ok": False,
            "guard_ok": False,
            "gain": False,
            "bar": 0.0,
            "block_absent": True,
        }
    contrast = facts["contrasts"][arm][block]
    mae = contrast["abs"]
    bar = bar_of(arm=arm) if arm in ADDED_COLUMNS else BAR_SMALL
    excludes_zero = mae["interval"][1] < 0.0
    size_ok = -mae["point"] >= bar
    guard = (
        contrast["crps"]["interval"][1] < GUARD_CRPS
        and contrast["q01"]["interval"][1] < GUARD_TAIL
        and contrast["uptail"]["interval"][1] < GUARD_TAIL
        and facts["arms"][arm][block]["above99"] >= GUARD_ABOVE99
    )
    return {
        "includes_zero": bool(mae["interval"][0] <= 0.0 <= mae["interval"][1]),
        "harm": bool(mae["interval"][0] > 0.0),
        "excludes_zero": bool(excludes_zero),
        "size_ok": bool(size_ok),
        "guard_ok": bool(guard),
        "gain": bool(excludes_zero and size_ok and guard),
        "bar": bar,
    }


def decide_dev(*, facts: dict[str, Any], controls_ok: bool) -> dict[str, Any]:
    """Return the development gains, the best arm, and the arms with a small gain."""
    per_arm = {
        arm: {block: gains(facts=facts, arm=arm, block=block) for block in ("autumn", "all")}
        for arm in CHALLENGERS
    }
    candidates = [
        a for a in CHALLENGERS if per_arm[a]["autumn"]["gain"] or per_arm[a]["all"]["gain"]
    ]
    best = min(candidates, key=lambda a: facts["arms"][a]["all"]["abs"]) if candidates else None
    small = [
        a
        for a in CHALLENGERS
        if any(
            per_arm[a][b]["excludes_zero"] and not per_arm[a][b]["size_ok"]
            for b in ("autumn", "all")
        )
    ]
    return {"per_arm": per_arm, "best": best, "small_gain_arms": small, "controls_ok": controls_ok}


def final_verdict(*, dev: dict[str, Any], confirm: dict[str, Any] | None) -> str:
    """Return the pre-registered verdict, the first match of the plan's rules (a) to (e).

    Args:
        dev: `decide_dev`'s result.
        confirm: The best arm's `gains` on the confirmatory block, or None before it is scored.

    Returns:
        The verdict word.
    """
    if not dev["controls_ok"]:
        return "inconclusive"
    best = dev["best"]
    if best is not None:
        both = dev["per_arm"][best]["autumn"]["gain"] and dev["per_arm"][best]["all"]["gain"]
        if confirm is not None and confirm["gain"] and both:
            return "supported"
        if confirm is not None and confirm["harm"]:
            return "not supported"
        return "partly supported"
    if dev["small_gain_arms"]:
        return "small gain"
    return "not supported"


def seed_spread(*, rows: pl.DataFrame, arm: str, refits: list[datetime]) -> dict[str, float]:
    """Return the range over seeds of one arm's mean absolute error on the rows (descriptive)."""
    values = []
    for seed in paths.SEEDS:
        pieces = [
            pl.read_parquet(
                paths.fit_path(arm=arm, refit=r, seed=seed),
                columns=["time_series_id", "init_time", "time", "q50"],
            ).with_columns(pl.col("time_series_id").cast(pl.Int8))
            for r in refits
        ]
        joined = rows.select(*KEYS, "cap_mw", "actual").join(
            pl.concat(pieces), on=KEYS, how="inner", validate="1:1"
        )
        values.append(
            float(
                joined.select(
                    (100.0 * (pl.col("q50") / pl.col("cap_mw") - pl.col("actual"))).abs().mean()
                ).item()
            )
        )
    return {"min": min(values), "max": max(values), "seeds": len(values)}


def climatology_mae(*, rows: pl.DataFrame, sites: list[str]) -> dict[str, float]:
    """Return the climatology's mean absolute error by block: the mean of earlier same months.

    The forecast of a farm's half-hour is the mean observed power of the same calendar month and
    half-hour of the day over the earlier months (valid times before the refit minus one day).
    """
    observed = e788.observed_power().rename({"valid_time": "time"})
    capacity = pv_sites().select(
        pl.col("time_series_id").cast(pl.Int8), cap_mw="effective_capacity_mw"
    )
    history = observed.with_columns(
        month=pl.col("time").dt.month(),
        slot=pl.col("time").dt.hour() * 2 + pl.col("time").dt.minute() // 30,
    )
    out: dict[str, float] = {}
    pieces = []
    for refit in sorted(rows["month_start"].unique().to_list()):
        cutoff = datetime.combine(refit, datetime.min.time(), tzinfo=UTC) - timedelta(
            days=paths.REFIT_GAP_DAYS
        )
        mean = (
            history.filter((pl.col("time") < cutoff) & (pl.col("month") == refit.month))
            .group_by("time_series_id", "slot")
            .agg(clim=pl.col("actual").mean())
        )
        month_rows = rows.filter(pl.col("month_start") == refit).with_columns(
            slot=pl.col("time").dt.hour() * 2 + pl.col("time").dt.minute() // 30
        )
        pieces.append(month_rows.join(mean, on=["time_series_id", "slot"], how="left"))
    joined = pl.concat(pieces).join(capacity.select("time_series_id"), on="time_series_id")
    scored = joined.filter(pl.col("clim").is_not_null())
    err = (100.0 * (pl.col("clim") - pl.col("actual"))).abs()
    for block, months in (("all", None), ("autumn", paths.AUTUMN_MONTHS)):
        sel = scored if months is None else scored.filter(pl.col("month_start").is_in(list(months)))
        out[block] = float(sel.select(err.mean()).item()) if sel.height else float("nan")
    out["rows_scored_share"] = scored.height / max(joined.height, 1)
    return out


def add_arm_statistics(
    *, rows: pl.DataFrame, arms: tuple[str, ...], refits: list[datetime]
) -> pl.DataFrame:
    """Join every arm's per-row statistics onto the rows; raise if an arm lacks a row."""
    for arm in arms:
        stat_frames = [
            arm_statistics(
                rows=rows.filter(pl.col("month_start") == r.date()),
                served=served_arm(arm=arm, refit=r),
            )
            for r in refits
        ]
        stats = pl.concat(stat_frames).select(*KEYS, *STATS, "gap")
        rows = rows.join(
            stats.rename({s: f"{s}_{arm}" for s in (*STATS, "gap")}),
            on=KEYS,
            how="left",
            validate="1:1",
        )
        if rows[f"abs_{arm}"].null_count():
            msg = f"arm {arm} lacks {rows[f'abs_{arm}'].null_count()} of the scored rows"
            raise ValueError(msg)
    return rows


def write_facts(*, part: str, facts: dict[str, Any]) -> None:
    """Write the facts file of one part atomically."""
    out = paths.SCORE_DIR / f"facts_{part}.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(facts, indent=2, default=str))
    tmp.rename(out)
    print(f"wrote {out}", flush=True)


def describe(*, rows: pl.DataFrame, arms: tuple[str, ...], sites: list[str]) -> dict[str, Any]:
    """Return the row counts, the median-minus-mean ranges, and the climatology benchmark."""
    gaps = {a: rows[f"gap_{a}"].to_numpy() for a in arms}
    return {
        "rows": {
            "scored": rows.height,
            "farms": len(sites),
            "origin_days": rows.select(pl.col("init_time").dt.date().n_unique()).item(),
        },
        "median_minus_mean": {a: [float(g.min()), float(g.max())] for a, g in gaps.items()},
        "climatology_mae": climatology_mae(rows=rows, sites=sites),
    }


def main() -> None:
    """Score the development or the confirmatory block and write its facts file."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("dev", "confirm"), required=True)
    parser.add_argument("--sites", nargs="+", default=None)
    args = parser.parse_args()
    sites = args.sites or pv_sites()["site"].to_list()
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    dev_path = paths.SCORE_DIR / "facts_dev.json"
    if args.part == "confirm":
        if not dev_path.exists():
            msg = "the confirmatory block is scored once the development report is committed"
            raise SystemExit(msg)
        refits = [paths.CONFIRM_FIRST]
        blocks: tuple[str, ...] = ("confirm",)
    else:
        refits = [r for r in paths.REFITS if r < paths.CONFIRM_FIRST]
        blocks = ("autumn", "all")
    controls_ok = (paths.DATA_DIR / "checks.json").exists()
    rows = base_rows(refits=refits, sites=sites)
    arms = paths.ARMS
    rows = add_arm_statistics(rows=rows, arms=arms, refits=refits)
    try:
        facts = gather(rows=rows, arms=arms, blocks=blocks)
    except ValueError as error:
        if "non-empty blocks" not in str(error):
            raise
        facts = {
            "verdict": "inconclusive",
            "reason": f"{error}",
            "decision": {"controls_ok": False, "best": None, "per_arm": {}, "small_gain_arms": []},
        }
        write_facts(part=args.part, facts=facts)
        print(f"inconclusive: {error}", flush=True)
        return
    facts |= describe(rows=rows, arms=arms, sites=sites)
    if args.part == "dev":
        dev = decide_dev(facts=facts, controls_ok=controls_ok)
        facts["decision"] = dev
        facts["verdict_if_no_confirmatory_gain"] = final_verdict(dev=dev, confirm=None)
        facts["seed_spread"] = {
            arm: seed_spread(rows=rows, arm=arm, refits=refits) for arm in ("C0", "C1")
        }
    else:
        dev = json.loads(dev_path.read_text())["decision"]
        best = dev["best"]
        confirm = None
        if best is not None:
            confirm = gains(facts=facts, arm=best, block="confirm")
            facts["confirm_gain"] = {"arm": best, **confirm}
        facts["verdict"] = final_verdict(dev=dev, confirm=confirm)
    write_facts(part=args.part, facts=facts)
    print(json.dumps({k: facts[k] for k in ("rows", "months")}, default=str), flush=True)


if __name__ == "__main__":
    paths.guarded_main(main)
