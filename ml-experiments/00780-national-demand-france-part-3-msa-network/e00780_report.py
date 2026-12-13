"""Experiment 780: print every number the write-up quotes, and draw its figures.

The report reads only what `e00780_score.py`, the chains, the launcher, and the look-ahead test
wrote: `scores/*.json`, the slice and decile tables, `scores/rows.parquet`, the chains'
`losses.json`, `summary.json`, and `attention.npz`, `logs/time_log.jsonl`, `lookahead/*.json`, and
experiment 779's K1 chain summaries. It prints, whichever of these its inputs allow:

- the screen, the planned contrasts and the verdict, and the ablation, as stored;
- each planned contrast and its interval half-widths as a percentage of its reference MAE;
- the GPU-process-hours by phase, split into finished and killed processes, and their total;
- each slice's metrics with the tails and the coverage of each tail quantile (the CRPS labelled as
  approximated from the 11 quantiles), and the error by temperature decile;
- per network, the share of chains whose kept fine-tune epoch is worse on the held-out weeks than
  the state entering the fine-tune, with the same share for experiment 779's K1;
- the look-ahead test's counts, or that its output is missing;
- from the scored rows at M's origin over the final months: each network's median minus an
  approximate mean integrated from the 11 quantiles; the seeds' disagreement, and the MAE and CRPS
  of the seed-averaged forecast beside the mean of the per-seed values; the spread of the
  month-by-seed mean error; C1, C3, and M minus K1 leaving out each meteorological season and on
  each season alone; M minus K1 on the CRPS with the scorer's month-block bootstrap at 95% (post
  hoc); and how often 4 of the final months show M minus K as large as the screen did (post hoc),
  with M's and K's MAE outside the screen months;
- the mean read-out weight and across-day attention by history age.

It draws, under `figures/`:

- `losses.svg`: each arm's training and held-out loss against the epoch, one panel per step, for
  the first screen month and seed 0 (the ablation arm: the first ablation month), with the kept
  epoch marked;
- `forecast_weeks.svg`: a winter week and a summer week of national demand against M's median and
  10% to 90% band, K1's median, and RTE's forecast, at the 08:00 UTC origin, seed 0;
- `attention_days.svg`: the target row's across-day attention in arm M's last block, averaged over
  the heads, over the 14 history rows and 25 hours, on a public holiday, a bridge day, and the
  coldest target day, seed 0;
- `readout_weights.svg`: arm M's mean read-out weight of each history age, by the target day's
  type, over every test month, seed 0;
- `error_by_hour_and_month.svg`: each system's MAE by local hour and by month, M and K1 as the
  mean of the per-seed MAEs.

With `--smoke` the report reads the smoke folder, so the figures show the held-out validation rows
of the smoke chains, and the forecast weeks fall back to the first held-out week, without K1 or
RTE. A printout whose inputs the smoke folder lacks, such as a second seed or K1, says so and is
skipped. Run every SVG through `npx svgo@4 --multipass --precision=1 --final-newline` before
committing a copy.
"""

import argparse
import json
from datetime import date, timedelta
from itertools import combinations
from pathlib import Path
from typing import Any, Final

import altair as alt
import numpy as np
import polars as pl
from e00779_gate import chain_dir, experiment_dir
from e00779_score import (
    C1_FACTOR,
    MEDIAN_COLUMN,
    QUANTILE_COLUMNS,
    SEASONS,
    SECONDARY_LEVEL,
    contrast,
    national_rows,
    print_contrast,
    quantile_losses,
)
from e00779_settings import QUANTILE_LEVELS
from e00779_settings import SETTINGS_BY_NAME as SETTINGS_779_BY_NAME
from e00780_gate import add_common_arguments, gate_or_smoke
from e00780_settings import N_COLUMNS, N_HISTORY, PLANNED_ARMS, SETTINGS_BY_NAME, MsaSettings
from e00780_world import DAY_TYPE_BRIDGE, DAY_TYPE_HOLIDAY
from plotting.ocf_theme import (
    BLACK_1,
    BRAND_ORANGE,
    BRAND_ORANGE_LIGHT,
    DATA_AMBER,
    DATA_BLUE,
    DATA_GREEN,
    DATA_PURPLE,
    DATA_SKY,
)
from studies.charts import CONTENT_WIDTH_PX

ARM_COLOURS: Final[dict[str, str]] = {
    "m": BRAND_ORANGE,
    "q": DATA_PURPLE,
    "p": DATA_SKY,
    "k": DATA_GREEN,
    "m-t-max": DATA_BLUE,
    "m-t-min": DATA_BLUE,
    "m-t-mean": DATA_BLUE,
    "m-no-doy": DATA_AMBER,
}
SYSTEM_COLOURS: Final[dict[str, str]] = {
    "m": BRAND_ORANGE,
    "k1": DATA_BLUE,
    "rte": DATA_SKY,
    "gk": DATA_GREEN,
}
SYSTEM_NAMES: Final[dict[str, str]] = {
    "m": "M (attention over 14 days)",
    "k1": "K1 (experiment 779)",
    "rte": "RTE day-ahead",
    "gk": "GAM with Kalman filter",
}
WEEK_SYSTEMS: Final[tuple[str, ...]] = ("m", "k1", "rte")
ACTUAL_NAME: Final[str] = "Measured demand"
BAND_NAME: Final[str] = "M 10% to 90%"
BAND_OPACITY: Final[float] = 0.35
CRPS_LABEL: Final[str] = (
    "crps_11q_mw: the CRPS approximated from 11 quantiles (twice the mean pinball loss), in MW."
)
HOUR_TICKS: Final[list[int]] = [0, 6, 12, 18, 24]
WEEK_DAYS: Final[int] = 7
PANEL_HEIGHT_PX: Final[int] = 180
WEEKDAY_NAMES: Final[tuple[str, ...]] = ("Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun")
DAY_TYPE_NAMES: Final[dict[int, str]] = {
    **dict(enumerate(WEEKDAY_NAMES)),
    DAY_TYPE_HOLIDAY: "holiday",
    DAY_TYPE_BRIDGE: "bridge",
}
DAY_GROUPS: Final[dict[str, tuple[int, ...]]] = {
    "Tuesday to Friday": (1, 2, 3, 4),
    "Monday": (0,),
    "Saturday": (5,),
    "Sunday": (6,),
    "Public holiday or bridge day": (DAY_TYPE_HOLIDAY, DAY_TYPE_BRIDGE),
}
DAY_GROUP_COLOURS: Final[tuple[str, ...]] = (
    BRAND_ORANGE,
    DATA_BLUE,
    DATA_SKY,
    DATA_GREEN,
    DATA_PURPLE,
)
DAY_GROUP_SHAPES: Final[tuple[str, ...]] = ("circle", "square", "triangle-up", "diamond", "cross")
DAY_GROUP_LEGEND_GLYPHS: Final[tuple[str, ...]] = tuple(
    f"M-1.2,0H1.2{shape}"
    for shape in (
        "M0.5,0A0.5,0.5,0,1,1,-0.5,0A0.5,0.5,0,1,1,0.5,0Z",
        "M-0.45,-0.45H0.45V0.45H-0.45Z",
        "M0,-0.55L0.6,0.5H-0.6Z",
        "M0,-0.6L0.6,0L0,0.6L-0.6,0Z",
        "M-0.2,-0.6H0.2V-0.2H0.6V0.2H0.2V0.6H-0.2V0.2H-0.6V-0.2H-0.2Z",
    )
)
"""The read-out legend's glyphs: a line through each of `DAY_GROUP_SHAPES`, as SVG paths."""
LEGEND_GLYPH_SIZE: Final[int] = 60
LEGEND_PER_LAYER: Final[alt.Resolve] = alt.Resolve(
    legend=alt.LegendResolveMap(color="independent", stroke="independent", shape="independent"),
    scale=alt.ScaleResolveMap(shape="independent"),
)
"""Keep a layer's legend, and its shape range, when another layer hides its legend."""
ATTENTION_ARM: Final[str] = "m"
K1_ARM: Final[str] = "k1"
"""Experiment 779's K1: its arm under 779's `chains/`, and its system name in the scored rows."""
PLANNED_SYSTEMS: Final[tuple[str, ...]] = (*PLANNED_ARMS, K1_ARM)
"""The networks of the final scoring, each with every seed."""
MIN_SEEDS: Final[int] = 2
SECONDS_PER_HOUR: Final[float] = 3600.0
TOLERANCE_MW: Final[float] = 1e-9
"""Rounding slack when a set of months is compared with the screen's own value."""
MONTH_SEASONS: Final[dict[int, str]] = {
    month: season for season, months in SEASONS.items() for month in months
}
"""Each calendar month's meteorological season (winter is December to February)."""


def top_legend(**symbol: Any) -> alt.Legend:
    """Return an untitled legend above the plot, with the glyph settings given."""
    return alt.Legend(orient="top", labelLimit=0, title=None, **symbol)


def print_json(*, path: Path, title: str) -> dict | None:
    """Print a scores file under a title, and return it, or None if it is missing."""
    if not path.exists():
        return None
    payload = json.loads(path.read_text())
    print(f"\n== {title} ({path.name}) ==")
    print(json.dumps(payload, indent=1, default=str))
    return payload


def print_tables(*, scores: Path) -> None:
    """Print the slice metrics and the temperature deciles."""
    with pl.Config(tbl_rows=-1, tbl_cols=-1, tbl_width_chars=200, float_precision=2):
        for name in ("slices", "temperature_deciles"):
            path = scores / f"{name}.parquet"
            if path.exists():
                print(f"\n== {name} ==")
                if name == "slices":
                    print(CRPS_LABEL)
                print(pl.read_parquet(path))


def epoch_caps(*, root: Path) -> dict[str, int]:
    """Count the chains, and the training steps of each name, that stopped at the epoch cap.

    Args:
        root: The output folder holding `chains/`.

    Returns:
        `chains`, `chains_hitting_a_cap`, and one count of capped steps per step name.
    """
    counts: dict[str, int] = {"chains": 0, "chains_hitting_a_cap": 0}
    for path in sorted((root / "chains").glob("*/*/s*/summary.json")):
        capped = json.loads(path.read_text()).get("hit_epoch_cap", {})
        counts["chains"] += 1
        counts["chains_hitting_a_cap"] += int(any(capped.values()))
        for step, hit in capped.items():
            counts[f"capped_{step}"] = counts.get(f"capped_{step}", 0) + int(hit)
    return counts


def print_maes(*, final: dict | None) -> None:
    """Print K1's and M's MAE as the mean of the per-seed MAEs and as the seed-averaged median's."""
    if final is None:
        return
    print("\n== MAE two ways ==")
    for system, pair in final["maes"].items():
        print(
            f"{system}: mean of {pair['seeds']} per-seed MAEs "
            f"{pair['mean_of_seed_maes_mw']:.0f} MW;"
            f" seed-averaged median {pair['seed_averaged_median_mae_mw']:.0f} MW"
        )


def print_gpu_hours(*, root: Path) -> None:
    """Print the GPU-process-hours of `logs/time_log.jsonl` by phase and by finished or killed.

    A chain process is finished when its exit code is 0, and killed otherwise (a non-zero exit, a
    negative code for a signal, or no code recorded).
    """
    path = root / "logs" / "time_log.jsonl"
    if not path.exists():
        print("\n== GPU-process-hours: logs/time_log.jsonl missing ==")
        return
    log = pl.read_ndjson(path, infer_schema_length=None).with_columns(
        status=pl.when(pl.col("exit_code").fill_null(-1) == 0)
        .then(pl.lit("finished"))
        .otherwise(pl.lit("killed")),
        hours=pl.col("seconds") / SECONDS_PER_HOUR,
    )
    phases = log["phase"].unique(maintain_order=True).to_list()
    table = (
        log.group_by("phase", "status")
        .agg(pl.col("hours").sum(), chains=pl.len())
        .sort(pl.col("phase").replace_strict(old=phases, new=list(range(len(phases)))), "status")
    )
    totals = log.group_by("status").agg(pl.col("hours").sum(), chains=pl.len()).sort("status")
    print("\n== GPU-process-hours from logs/time_log.jsonl (killed: non-zero exit or signal) ==")
    with pl.Config(tbl_rows=-1, float_precision=2):
        print(table)
        print(totals)
    killed = log.filter(pl.col("status") == "killed")
    print(
        f"Killed: {killed['hours'].sum():.2f} GPU-process-hours over {killed.height} "
        f"{'process' if killed.height == 1 else 'processes'}"
    )
    print(f"Grand total: {log['hours'].sum():.2f} GPU-process-hours over {log.height} processes")


def print_contrast_shares(*, final: dict | None) -> None:
    """Print each planned contrast and its interval half-widths as a percentage of its reference."""
    if final is None:
        return
    print(
        "\n== Planned contrasts as a percentage of the reference MAE "
        "(reference_mean of final.json; C1's reference is 0.98 x K1) =="
    )
    for name, result in final["contrasts"].items():
        reference = result["reference_mean"]
        boot_half = (result["bootstrap_upper"] - result["bootstrap_lower"]) / 2
        t_half = (result["t_upper"] - result["t_lower"]) / 2
        print(
            f"{name}: {result['estimate']:+.1f} MW = {100 * result['estimate'] / reference:+.2f}% "
            f"of {reference:.1f} MW; {result['level_pct']:.2f}% bootstrap half-width "
            f"{boot_half:.1f} MW ({100 * boot_half / reference:.2f}%), t half-width "
            f"{t_half:.1f} MW ({100 * t_half / reference:.2f}%)"
        )


def approximate_mean() -> pl.Expr:
    """Return the mean of each row's predictive distribution, integrated from its 11 quantiles.

    The integral of the quantile function over the levels 0 to 1 is the trapezoid rule between
    adjacent stored levels, plus a tail at each end that extends the outermost segment's straight
    line to level 0 and to level 1.
    """
    levels = QUANTILE_LEVELS
    q = [pl.col(column).cast(pl.Float64) for column in QUANTILE_COLUMNS]
    interior = pl.sum_horizontal(
        (levels[i + 1] - levels[i]) * (q[i] + q[i + 1]) / 2 for i in range(len(levels) - 1)
    )
    low_slope = (q[1] - q[0]) / (levels[1] - levels[0])
    high_slope = (q[-1] - q[-2]) / (levels[-1] - levels[-2])
    low_width = levels[0]
    high_width = 1 - levels[-1]
    lower_tail = low_width * q[0] - low_slope * low_width**2 / 2
    upper_tail = high_width * q[-1] + high_slope * high_width**2 / 2
    return interior + lower_tail + upper_tail


def print_median_minus_mean(*, rows: pl.DataFrame) -> None:
    """Print each arm's mean of the median minus the approximate mean, over hours and seeds."""
    table = (
        rows.group_by("system")
        .agg(
            median_minus_mean_mw=(pl.col(MEDIAN_COLUMN) - approximate_mean()).mean(), rows=pl.len()
        )
        .sort("system")
    )
    print(
        "\n== Median minus an approximate mean, MW (approximate: the mean integrated from the 11 "
        "stored quantiles by the trapezoid rule over the quantile levels, with linear tails "
        "extending the outermost segments to levels 0 and 1); mean over hours and seeds =="
    )
    with pl.Config(tbl_rows=-1, float_precision=1):
        print(table)


def seed_gaps(*, rows: pl.DataFrame) -> dict[str, float]:
    """Return one arm's mean absolute gap between two seeds' medians over the same hours.

    Args:
        rows: One arm's rows, two or more seeds.

    Returns:
        `seed_0_vs_1_mw`, the gap between the two lowest seeds, and `all_pairs_mw`, the mean of the
        gaps of every pair of seeds.
    """
    seeds = sorted(rows["seed"].unique().to_list())
    wide = rows.pivot(on="seed", index="time", values=MEDIAN_COLUMN)
    gaps = [
        wide.select((pl.col(str(a)) - pl.col(str(b))).abs().mean()).item()
        for a, b in combinations(seeds, 2)
    ]
    return {"seed_0_vs_1_mw": gaps[0], "all_pairs_mw": float(np.mean(gaps))}


def print_seed_disagreement(*, rows: pl.DataFrame) -> None:
    """Print, per arm, the seeds' disagreement and the seed-averaged forecast's MAE and CRPS."""
    print(
        "\n== Post hoc: seed disagreement: mean |median of one seed minus median of another| "
        "over the same hours, and the seed-averaged forecast (each quantile averaged over the "
        "seeds) beside the mean of the per-seed values =="
    )
    for system in PLANNED_SYSTEMS:
        own = rows.filter(pl.col("system") == system)
        if own["seed"].n_unique() < MIN_SEEDS:
            print(f"{system}: fewer than {MIN_SEEDS} seeds, skipped")
            continue
        gaps = seed_gaps(rows=own)
        averaged = quantile_losses(
            frame=own.group_by("time").agg(
                *[pl.col(column).mean() for column in QUANTILE_COLUMNS],
                pl.col("actual_mw").first(),
            )
        )
        print(
            f"{system}: seed 0 vs 1 gap {gaps['seed_0_vs_1_mw']:.0f} MW, mean over all pairs "
            f"{gaps['all_pairs_mw']:.0f} MW; MAE mean of per-seed {own['ae'].mean():.0f} MW, "
            f"seed-averaged median {averaged['ae'].mean():.0f} MW; CRPS (11 quantiles) mean of "
            f"per-seed {own['crps_11q'].mean():.0f} MW, seed-averaged quantiles "
            f"{averaged['crps_11q'].mean():.0f} MW"
        )


def print_mean_error_spread(*, rows: pl.DataFrame) -> None:
    """Print each arm's spread of the month-by-seed mean error (actual minus median)."""
    pairs = rows.group_by("system", "month", "seed").agg(mean_error_mw=pl.col("error").mean())
    print("\n== Post hoc: mean error (actual minus median) by month and seed, MW ==")
    for system in PLANNED_SYSTEMS:
        own = pairs.filter(pl.col("system") == system).sort("mean_error_mw")
        if own.height < MIN_SEEDS:
            print(f"{system}: fewer than {MIN_SEEDS} month-seed pairs, skipped")
            continue
        low, high = own.row(0, named=True), own.row(-1, named=True)
        print(
            f"{system}: {own.height} month-seed pairs, mean {own['mean_error_mw'].mean():+.1f}, "
            f"standard deviation {own['mean_error_mw'].std():.1f}, minimum "
            f"{low['mean_error_mw']:+.0f} ({low['month']}, seed {low['seed']}), maximum "
            f"{high['mean_error_mw']:+.0f} ({high['month']}, seed {high['seed']}), positive in "
            f"{100 * own.select((pl.col('mean_error_mw') > 0).mean()).item():.0f}% of pairs"
        )


def paired(*, rows: pl.DataFrame, metric: str) -> pl.DataFrame:
    """Return one row per hour and seed, with one column of the metric per planned arm.

    Args:
        rows: The planned arms' rows.
        metric: The loss column.

    Returns:
        Columns `time`, `seed`, `month`, `local_date`, and one Float64 column per arm present.
    """
    return rows.pivot(on="system", index=["time", "seed", "month", "local_date"], values=metric)


def season_contrasts(*, wide: pl.DataFrame) -> pl.DataFrame:
    """Return C1, C3, and M minus K1, leaving out each season and on each season alone.

    Args:
        wide: The output of `paired` on the absolute error, with `m`, `k`, and `k1`.

    Returns:
        Columns `season`, `scope` (`leave out` or `only`), `C1_mw`, `C3_mw`, and `m_minus_k1_mw`.
    """
    diffs = wide.with_columns(
        season=pl.col("local_date").dt.month().replace_strict(MONTH_SEASONS),
        C1_mw=pl.col("m") - C1_FACTOR * pl.col("k1"),
        C3_mw=pl.col("m") - pl.col("k"),
        m_minus_k1_mw=pl.col("m") - pl.col("k1"),
    )
    columns = ("C1_mw", "C3_mw", "m_minus_k1_mw")
    records = [
        {"season": season, "scope": scope, **subset.select(columns).mean().row(0, named=True)}
        for season in SEASONS
        for scope, subset in (
            ("leave out", diffs.filter(pl.col("season") != season)),
            ("only", diffs.filter(pl.col("season") == season)),
        )
    ]
    return pl.DataFrame(records)


def print_season_contrasts(*, rows: pl.DataFrame) -> None:
    """Print C1, C3, and M minus K1 leaving out each season and on each season alone."""
    wide = paired(rows=rows, metric="ae")
    if not {"m", "k", "k1"} <= set(wide.columns):
        print("\n== Season contrasts: M, K, or K1 missing, skipped ==")
        return
    print(
        "\n== Post hoc: point estimates by meteorological season (winter DJF, spring MAM, summer "
        "JJA, autumn SON), MW of absolute error; C1 = M - 0.98 x K1, C3 = M - K =="
    )
    with pl.Config(tbl_rows=-1, float_precision=1):
        print(season_contrasts(wide=wide))


def print_crps_contrast(*, rows: pl.DataFrame, origin: str) -> None:
    """Print M minus K1 on the CRPS, with the scorer's month-block bootstrap at 95%, post hoc."""
    if not {"m", "k1"} <= set(rows["system"].unique().to_list()):
        print("\n== CRPS contrast: M or K1 missing, skipped ==")
        return
    result = contrast(
        losses=rows,
        origin=origin,
        treatment="m",
        reference="k1",
        level=SECONDARY_LEVEL,
        block="month",
        metric="crps_11q",
    )
    print("\n== Post hoc: M minus K1 on the CRPS approximated from 11 quantiles, MW ==")
    print_contrast(name="CRPS m - k1 (post hoc)", result=result)


def fine_tune_worse(*, paths: list[Path]) -> dict[str, float | int] | None:
    """Count the chains whose kept fine-tune epoch is worse than the state entering the fine-tune.

    Args:
        paths: The chains' `summary.json` files.

    Returns:
        `chains`, `worse` (the kept epoch's held-out loss `best_val` above the held-out loss of the
        state entering the fine-tune, `initial_val`), and `median_change` (the median over the
        chains of `best_val` minus `initial_val`), or None when no chain has a fine-tune step.
    """
    changes = []
    for path in paths:
        steps = json.loads(path.read_text()).get("steps", [])
        changes += [
            step["best_val"] - step["initial_val"] for step in steps if step["step"] == "finetune"
        ]
    if not changes:
        return None
    return {
        "chains": len(changes),
        "worse": sum(change > 0 for change in changes),
        "median_change": float(np.median(changes)),
    }


def arm_summaries(*, settings: MsaSettings, root: Path, arm: str) -> list[Path]:
    """Return the `summary.json` of each chain of an arm over the final months that has one."""
    paths = [
        chain_dir(root=root, arm=arm, month=month, seed=seed) / "summary.json"
        for month in settings.country.dev_months
        for seed in settings.seeds
    ]
    return [path for path in paths if path.exists()]


def print_fine_tune_worse(*, settings: MsaSettings, root: Path, k1_root: Path) -> None:
    """Print, per arm and for experiment 779's K1, the share of chains with a worse fine-tune."""
    print(
        "\n== Post hoc: fine-tune epoch rule: chains whose kept fine-tune epoch has a worse "
        "held-out negative log-likelihood (summary.json best_val) than the state entering the "
        "fine-tune (initial_val); 780's arms over the final months, 779's K1 over all its "
        "chains =="
    )
    groups = {arm: arm_summaries(settings=settings, root=root, arm=arm) for arm in PLANNED_ARMS}
    groups["779 k1"] = sorted((k1_root / "chains" / K1_ARM).glob("*/s*/summary.json"))
    for name, paths in groups.items():
        counts = fine_tune_worse(paths=paths)
        if counts is None:
            print(f"{name}: no chain with a fine-tune step")
            continue
        print(
            f"{name}: {counts['worse']} of {counts['chains']} chains "
            f"({100 * counts['worse'] / counts['chains']:.0f}%) worse; median change in held-out "
            f"loss {counts['median_change']:+.3f}"
        )


def print_lookahead(*, root: Path) -> None:
    """Print the counts of every `lookahead/<origin>.json`, or say that none exists."""
    paths = sorted((root / "lookahead").glob("*.json"))
    print("\n== Look-ahead test ==")
    if not paths:
        print("look-ahead output missing")
        return
    for path in paths:
        print(f"{path.name}: {json.dumps(json.loads(path.read_text()), indent=1)}")


def print_screen_reversal(*, rows: pl.DataFrame, screen_months: tuple[str, ...]) -> None:
    """Print how often 4 of the 24 months show M minus K as large as the screen did, post hoc.

    Args:
        rows: The planned arms' rows over the final months.
        screen_months: The screen's months.
    """
    wide = paired(rows=rows, metric="ae")
    months = sorted(wide["month"].unique().to_list())
    if not {"m", "k"} <= set(wide.columns) or len(months) < len(screen_months):
        print("\n== Screen reversal: M, K, or enough months missing, skipped ==")
        return
    by_month = (
        wide.group_by("month")
        .agg(total=(pl.col("m") - pl.col("k")).sum(), hours=pl.len())
        .sort("month")
    )
    totals, hours = by_month["total"].to_numpy(), by_month["hours"].to_numpy()
    screen = by_month.filter(pl.col("month").is_in(screen_months))
    observed = screen.select(pl.col("total").sum() / pl.col("hours").sum()).item()
    subsets = np.array(list(combinations(range(len(months)), len(screen_months))))
    values = totals[subsets].sum(axis=1) / hours[subsets].sum(axis=1)
    rest = wide.filter(~pl.col("month").is_in(screen_months))
    print("\n== Post hoc: screen reversal (M minus K, MW of absolute error) ==")
    print(
        f"Screen months M - K = {observed:+.1f} MW. Of the {len(values)} sets of "
        f"{len(screen_months)} months out of {len(months)}, "
        f"{100 * (values >= observed - TOLERANCE_MW).mean():.1f}% give M - K at least that "
        f"large (K ahead by at least as much), and {100 * (values > 0).mean():.1f}% give "
        "M - K above zero."
    )
    print(
        f"On the {rest['month'].n_unique()} months outside the screen: M MAE "
        f"{rest['m'].mean():.1f} MW, K MAE {rest['k'].mean():.1f} MW."
    )


def print_final_rows(*, settings: MsaSettings, rows: pl.DataFrame) -> None:
    """Print every number drawn from the planned arms' scored rows at M's origin.

    Args:
        settings: The run settings, whose country names the final and screen months.
        rows: The scored rows (`scores/rows.parquet`).
    """
    origin = settings.arm(name="m").origin
    final = rows.filter(
        (pl.col("origin") == origin) & pl.col("month").is_in(settings.country.dev_months)
    )
    planned = final.filter(pl.col("system").is_in(PLANNED_SYSTEMS))
    print(
        f"\n== From scores/rows.parquet at the {origin} origin over "
        f"{planned['month'].n_unique()} final months =="
    )
    print_median_minus_mean(rows=planned)
    print_seed_disagreement(rows=planned)
    print_mean_error_spread(rows=planned)
    print_season_contrasts(rows=planned)
    print_crps_contrast(rows=final, origin=origin)
    print_screen_reversal(rows=planned, screen_months=settings.country.screen_months)


def chain_months(*, settings: MsaSettings, smoke: bool) -> list[str]:
    """Return the months whose attention the figures read: the first screen month when smoking."""
    return [settings.country.screen_months[0]] if smoke else list(settings.country.dev_months)


def read_attention(*, root: Path, months: list[str], seed: int) -> dict[str, np.ndarray] | None:
    """Concatenate arm M's `attention.npz` over the months that have one, or return None.

    Args:
        root: The output folder.
        months: The test months.
        seed: The seed whose chains stored attention.

    Returns:
        Each array concatenated along the samples, or None when no chain stored attention.
    """
    parts: dict[str, list[np.ndarray]] = {}
    for month in months:
        path = chain_dir(root=root, arm=ATTENTION_ARM, month=month, seed=seed) / "attention.npz"
        if not path.exists():
            continue
        with np.load(path) as stored:
            for name in stored.files:
                if name != "row_kind":
                    parts.setdefault(name, []).append(stored[name])
    if not parts:
        return None
    return {name: np.concatenate(values) for name, values in parts.items()}


def last_block(*, attention: dict[str, np.ndarray]) -> np.ndarray:
    """Return the target row's across-day attention in the last block, mean of heads (N, 25, 15)."""
    names = sorted(name for name in attention if name.startswith("across_"))
    return attention[names[-1]].mean(axis=2)


def print_attention(*, attention: dict[str, np.ndarray]) -> None:
    """Print the mean read-out weight and the mean across-day attention of each history age."""
    exists = attention["token_exists"][:, None, :]
    alpha = attention["alpha"]
    weight = (alpha * exists).sum(axis=(0, 2)) / exists.sum(axis=(0, 2))
    print(f"\n== Arm M's read-out weights and attention, {len(alpha)} national samples ==")
    print("Mean read-out weight by row (age in recent draw):", np.round(weight, 3).tolist())
    across = [name for name in attention if name.startswith("across_")]
    if across:
        block = last_block(attention=attention)
        mean = (block * attention["token_exists"][:, :, None]).sum(axis=(0, 1))
        mean /= attention["token_exists"].sum()
        print("Mean across-day attention of the last block, target row first:")
        print(np.round(mean, 3).tolist())


def losses_chart(*, settings: MsaSettings, root: Path) -> alt.VConcatChart | None:
    """Return each arm's loss curves for seed 0 on one month, or None."""
    month = settings.country.screen_months[0]
    ablation_month = settings.base.ablation_months[0]
    records = []
    for arm in ARM_COLOURS:
        path = chain_dir(root=root, arm=arm, month=month, seed=0) / "losses.json"
        if not path.exists():
            path = chain_dir(root=root, arm=arm, month=ablation_month, seed=0) / "losses.json"
        if not path.exists():
            continue
        for step, entry in json.loads(path.read_text()).items():
            for epoch in entry["log"]:
                for kind, key in (("training", "train_loss"), ("held-out", "val_nll")):
                    records.append(
                        {
                            "arm": arm,
                            "step": step,
                            "epoch": int(epoch["epoch"]),
                            "kind": kind,
                            "loss": float(epoch[key]),
                            "kept": int(epoch["epoch"]) == entry["best_epoch"],
                        }
                    )
    if not records:
        return None
    frame = pl.DataFrame(records)
    arms = [arm for arm in ARM_COLOURS if arm in frame["arm"].unique().to_list()]
    colour = alt.Color(
        "arm:N",
        scale=alt.Scale(domain=arms, range=[ARM_COLOURS[arm] for arm in arms]),
        legend=top_legend(symbolType="stroke"),
    )
    dash = alt.StrokeDash(
        "kind:N",
        scale=alt.Scale(domain=["training", "held-out"], range=[[1, 0], [5, 3]]),
        legend=top_legend(symbolType="stroke", symbolStrokeColor=BLACK_1, symbolStrokeWidth=2),
    )
    panels = []
    for step in ("ens", "finetune"):
        rows = frame.filter(pl.col("step") == step)
        if rows.is_empty():
            continue
        # The lines carry no per-epoch points: on a line mark with `point=True`, Vega-Lite gives
        # the line-style legend a transparent stroke, and a separate point layer would leave the
        # arm legend's line glyph unlike the marks.
        lines = alt.Chart(rows, mark=alt.MarkDef(type="line", strokeWidth=1.5)).encode(
            x=alt.X("epoch:Q", title="Epoch"),
            y=alt.Y("loss:Q", title="Loss (negative log-likelihood)", scale=alt.Scale(zero=False)),
            color=colour,
            strokeDash=dash,
            detail="kind:N",
        )
        kept = alt.Chart(
            rows.filter(pl.col("kept") & (pl.col("kind") == "held-out")).with_columns(
                marker=pl.lit("kept epoch")
            ),
            mark=alt.MarkDef(type="point", filled=True, size=80),
        ).encode(
            x="epoch:Q",
            y="loss:Q",
            color=alt.Color("arm:N", scale=alt.Scale(domain=arms), legend=None),
            shape=alt.Shape(
                "marker:N",
                scale=alt.Scale(domain=["kept epoch"], range=["diamond"]),
                legend=top_legend(symbolFillColor=BLACK_1),
            ),
        )
        panels.append(
            alt.layer(lines, kept).properties(
                title=f"Step: {step}", width=CONTENT_WIDTH_PX - 90, height=PANEL_HEIGHT_PX
            )
        )
    return alt.vconcat(*panels).properties(
        title=alt.TitleParams(
            text="Training and held-out loss of each arm (smaller is better)",
            subtitle=[
                (
                    f"Test month {month} (an ablation arm without a {month} chain: "
                    f"{ablation_month}), seed 0. Training loss is the weighted loss;"
                ),
                (
                    "held-out loss is the unweighted negative log-likelihood of the held-out "
                    "weeks. The diamond marks the stored epoch."
                ),
            ],
            anchor="start",
        )
    )


def week_panel(*, rows: pl.DataFrame, start: date, label: str) -> alt.LayerChart | alt.FacetChart:
    """Return one week of measured demand against M's band and median, K1, and RTE."""
    week = rows.filter(
        pl.col("local_date").is_between(start, start + timedelta(days=WEEK_DAYS - 1))
    ).with_columns(gw=pl.col("q50") / 1000)
    present = [s for s in WEEK_SYSTEMS if s in week["system"].unique().to_list()]
    lines = week.filter(pl.col("system").is_in(present)).select(
        "time", "gw", name=pl.col("system").replace_strict(SYSTEM_NAMES)
    )
    actual = (
        week.filter(pl.col("system") == "m")
        .select("time", gw=pl.col("actual_mw") / 1000)
        .with_columns(name=pl.lit(ACTUAL_NAME))
    )
    names = [ACTUAL_NAME, *[SYSTEM_NAMES[s] for s in present]]
    colours = [BLACK_1, *[SYSTEM_COLOURS[s] for s in present]]
    band = alt.Chart(
        week.filter(pl.col("system") == "m").with_columns(
            low=pl.col("q10") / 1000, high=pl.col("q90") / 1000, band=pl.lit(BAND_NAME)
        ),
        mark=alt.MarkDef(type="area", opacity=BAND_OPACITY),
    ).encode(
        x="time:T",
        y="low:Q",
        y2="high:Q",
        fill=alt.Fill(
            "band:N",
            scale=alt.Scale(domain=[BAND_NAME], range=[BRAND_ORANGE_LIGHT]),
            legend=top_legend(symbolType="square", symbolOpacity=BAND_OPACITY),
        ),
    )
    line = alt.Chart(
        pl.concat([actual, lines], how="diagonal_relaxed"),
        mark=alt.MarkDef(type="line", strokeWidth=1.5),
    ).encode(
        x=alt.X("time:T", title="Time (UTC)"),
        y=alt.Y("gw:Q", title="National demand (GW)", scale=alt.Scale(zero=False)),
        color=alt.Color(
            "name:N",
            scale=alt.Scale(domain=names, range=colours),
            legend=top_legend(symbolType="stroke"),
        ),
    )
    return alt.layer(band, line).properties(
        width=CONTENT_WIDTH_PX - 90,
        height=PANEL_HEIGHT_PX + 40,
        title=f"{label.capitalize()} week from {start}",
    )


def forecast_weeks_chart(*, settings: MsaSettings, rows: pl.DataFrame) -> alt.VConcatChart | None:
    """Return the winter and summer weeks of the forecast figure, or None.

    Args:
        settings: The run settings, whose country names the weeks.
        rows: The scored rows (`scores/rows.parquet`).

    Returns:
        One panel per week that the rows cover, or the first week of the rows when they cover none.
    """
    origin = settings.arm(name="m").origin
    rows = rows.filter(
        (pl.col("origin") == origin)
        & pl.col("seed").is_in([0, -1])
        & pl.col("system").is_in(list(WEEK_SYSTEMS))
    )
    if rows.is_empty():
        return None
    days = set(rows["local_date"].unique().to_list())
    weeks = [(label, day) for label, day in settings.country.figure_weeks if day in days]
    if not weeks:
        weeks = [("first held-out", min(days))]
    panels = [week_panel(rows=rows, start=day, label=label) for label, day in weeks]
    return alt.vconcat(*panels).properties(
        title=alt.TitleParams(
            text="French national demand and its day-ahead forecasts",
            subtitle=[
                (
                    "Forecasts made at 08:00 UTC the day before the target day; M and K1 seed 0. "
                    "The band is M's 10% to 90% quantiles."
                )
            ],
            anchor="start",
        )
    )


def chosen_days(
    *, attention: dict[str, np.ndarray], national: pl.DataFrame
) -> list[tuple[str, int]]:
    """Return the attention figure's days: a public holiday, a bridge day, and the coldest day.

    Args:
        attention: The output of `read_attention`.
        national: The output of `national_rows`, for the daily temperature.

    Returns:
        A label and a sample index for each day found.
    """
    dates = attention["target_date"].tolist()
    found: list[tuple[str, int]] = []
    for label, day_type in (("public holiday", DAY_TYPE_HOLIDAY), ("bridge day", DAY_TYPE_BRIDGE)):
        hits = np.nonzero(attention["day_type_top"] == day_type)[0]
        if hits.size:
            found.append((label, int(hits[0])))
    temperature = dict(
        national.group_by("local_date")
        .agg(pl.col("daily_temperature_c").first())
        .select(pl.col("local_date").cast(pl.String), "daily_temperature_c")
        .iter_rows()
    )
    known = [(temperature.get(day), k) for k, day in enumerate(dates)]
    known = [(value, k) for value, k in known if value is not None]
    if known:
        found.append(("coldest day", min(known)[1]))
    return found


def attention_chart(
    *, attention: dict[str, np.ndarray], national: pl.DataFrame
) -> alt.VConcatChart | None:
    """Return the target row's across-day attention on the chosen days, or None for arm K."""
    if not any(name.startswith("across_") for name in attention):
        return None
    block = last_block(attention=attention)
    panels = []
    for label, k in chosen_days(attention=attention, national=national):
        ages = attention["ages"][k]
        hist_types = attention["day_type_hist"][k]
        rows = ["target day"] + [
            f"age {age} ({DAY_TYPE_NAMES[int(kind)]})" if age >= 1 else f"row {r + 1}: absent"
            for r, (age, kind) in enumerate(zip(ages, hist_types, strict=True))
        ]
        exists = attention["token_exists"][k]
        records = [
            {"row": rows[r], "order": r, "hour": c, "weight": float(block[k, c, r])}
            for c in range(N_COLUMNS)
            if exists[c]
            for r in range(N_HISTORY + 1)
        ]
        target = attention["target_date"][k]
        kind = DAY_TYPE_NAMES[int(attention["day_type_top"][k])]
        panels.append(
            alt.Chart(pl.DataFrame(records), mark=alt.MarkDef(type="rect"))
            .encode(
                x=alt.X("hour:O", title="Local hour of the target day (column)"),
                y=alt.Y("row:N", title=None, sort=rows),
                color=alt.Color(
                    "weight:Q",
                    title="Attention weight",
                    scale=alt.Scale(range=["#FFFFFF", BRAND_ORANGE], domainMin=0),
                    legend=alt.Legend(orient="top", gradientLength=200),
                ),
            )
            .properties(
                title=f"{label.capitalize()}: {target} ({kind})",
                width=CONTENT_WIDTH_PX - 180,
                height=15 * (N_HISTORY + 1),
            )
        )
    if not panels:
        return None
    return alt.vconcat(
        *panels, resolve=alt.Resolve(scale=alt.ScaleResolveMap(color="independent"))
    ).properties(
        title=alt.TitleParams(
            text="Where the target day's tokens look across the 14 history days",
            subtitle=[
                "Arm M, seed 0, last attention block, mean of the heads. Each column sums to 1",
                "over the target row and the history rows. Each panel has its own colour scale.",
            ],
            anchor="start",
        )
    )


def readout_chart(*, attention: dict[str, np.ndarray]) -> alt.LayerChart | alt.FacetChart:
    """Return arm M's mean read-out weight of each history age, by the target day's type."""
    exists = attention["token_exists"][:, None, :]
    alpha = attention["alpha"]
    records = []
    for group, kinds in DAY_GROUPS.items():
        keep = np.isin(attention["day_type_top"], kinds)
        if not keep.any():
            continue
        weight = (alpha[keep] * exists[keep]).sum(axis=(0, 2)) / exists[keep].sum(axis=(0, 2))
        records += [
            {"group": group, "age": age, "weight": float(weight[age - 1]), "days": int(keep.sum())}
            for age in range(1, N_HISTORY + 1)
        ]
    frame = pl.DataFrame(records)
    groups = [g for g in DAY_GROUPS if g in frame["group"].unique().to_list()]
    colours = [DAY_GROUP_COLOURS[list(DAY_GROUPS).index(g)] for g in groups]
    shapes = [DAY_GROUP_SHAPES[list(DAY_GROUPS).index(g)] for g in groups]
    glyphs = [DAY_GROUP_LEGEND_GLYPHS[list(DAY_GROUPS).index(g)] for g in groups]
    x = alt.X("age:O", title="History row: days before the target day")
    y = alt.Y("weight:Q", title="Mean read-out weight")
    marks = alt.Chart(frame, mark=alt.MarkDef(type="line", point=True, strokeWidth=1.5)).encode(
        x=x,
        y=y,
        color=alt.Color("group:N", scale=alt.Scale(domain=groups, range=colours), legend=None),
        shape=alt.Shape("group:N", scale=alt.Scale(domain=groups, range=shapes), legend=None),
    )
    # A Vega legend draws one symbol per entry, so an invisible point layer carries the legend,
    # each glyph a custom path of a line through the group's point shape.
    legend = top_legend(
        symbolOpacity=1, symbolSize=LEGEND_GLYPH_SIZE, symbolStrokeWidth=1.5, labelOffset=14
    )
    key_colours = alt.Scale(domain=groups, range=colours)
    key = alt.Chart(frame, mark=alt.MarkDef(type="point", filled=True, opacity=0)).encode(
        x=x,
        y=y,
        color=alt.Color("group:N", scale=key_colours, legend=legend),
        stroke=alt.Stroke("group:N", scale=key_colours, legend=legend),
        shape=alt.Shape("group:N", scale=alt.Scale(domain=groups, range=glyphs), legend=legend),
    )
    return alt.layer(marks, key, resolve=LEGEND_PER_LAYER).properties(
        width=CONTENT_WIDTH_PX - 90,
        height=PANEL_HEIGHT_PX + 40,
        title=alt.TitleParams(
            text="How much of each history day arm M's read-out copies, by target day type",
            subtitle=[
                (
                    "Mean over the target day's hours of the weight the read-out puts on each "
                    "history row; the weights of one hour sum to 1. Seed 0."
                )
            ],
            anchor="start",
        ),
    )


def error_chart(*, rows: pl.DataFrame) -> alt.VConcatChart:
    """Return each system's MAE by local hour and by month."""
    systems = [s for s in SYSTEM_COLOURS if s in rows["system"].unique().to_list()]
    colour = alt.Color(
        "name:N",
        scale=alt.Scale(
            domain=[SYSTEM_NAMES[s] for s in systems], range=[SYSTEM_COLOURS[s] for s in systems]
        ),
        legend=top_legend(symbolType="stroke"),
    )
    kept = rows.filter(pl.col("system").is_in(systems))
    by_hour, by_month = (
        kept.group_by("system", key)
        .agg(mae_gw=pl.col("ae").mean() / 1000)
        .with_columns(name=pl.col("system").replace_strict(SYSTEM_NAMES))
        for key in ("local_hour", "month")
    )
    mark = alt.MarkDef(type="line")
    hour = alt.Chart(by_hour, mark=mark).encode(
        x=alt.X("local_hour:Q", title="Local hour", axis=alt.Axis(values=HOUR_TICKS)),
        y=alt.Y("mae_gw:Q", title="MAE (GW; smaller is better)"),
        color=colour,
    )
    month = alt.Chart(by_month, mark=mark).encode(
        x=alt.X("month:O", title="Target month"),
        y=alt.Y("mae_gw:Q", title="MAE (GW; smaller is better)"),
        color=colour,
    )
    size = {"width": CONTENT_WIDTH_PX - 90, "height": PANEL_HEIGHT_PX}
    return alt.vconcat(hour.properties(**size), month.properties(**size)).properties(
        title=alt.TitleParams(
            text="Mean absolute error of the median forecast by hour and by month",
            subtitle=[
                (
                    "French national demand; M and K1: the mean of the per-seed MAEs (each "
                    "seed's MAE, then the mean over the seeds)."
                )
            ],
            anchor="start",
        )
    )


def main() -> None:
    """Print the numbers and draw the figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    args = parser.parse_args()
    settings = SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir)
    scores = root / "scores"
    for name, title in (
        ("screen", "Screen, interim"),
        ("controls", "Calendar control, interim"),
        ("final", "Planned contrasts"),
        ("verdict", "Verdict"),
        ("ablation", "Daily temperature ablation"),
        ("validation", "Validation rows (smoke)"),
    ):
        payload = print_json(path=scores / f"{name}.json", title=title)
        if name == "final":
            print_maes(final=payload)
            print_contrast_shares(final=payload)
    print_gpu_hours(root=root)
    caps = epoch_caps(root=root)
    print(
        f"\n{caps['chains_hitting_a_cap']} of {caps['chains']} chains stopped at an epoch cap "
        f"in at least one step: {caps}"
    )
    print_tables(scores=scores)
    print_fine_tune_worse(
        settings=settings,
        root=root,
        k1_root=experiment_dir(settings=SETTINGS_779_BY_NAME[args.country]),
    )
    print_lookahead(root=root)
    figures = root / "figures"
    figures.mkdir(parents=True, exist_ok=True)
    written = []
    losses = losses_chart(settings=settings, root=root)
    if losses is not None:
        losses.save(str(figures / "losses.svg"))
        written.append("losses.svg")
    rows_path = scores / "rows.parquet"
    if rows_path.exists():
        rows = pl.read_parquet(rows_path)
        print_final_rows(settings=settings, rows=rows)
        weeks = forecast_weeks_chart(settings=settings, rows=rows)
        if weeks is not None:
            weeks.save(str(figures / "forecast_weeks.svg"))
            written.append("forecast_weeks.svg")
        error_chart(rows=rows).save(str(figures / "error_by_hour_and_month.svg"))
        written.append("error_by_hour_and_month.svg")
    attention = read_attention(
        root=root,
        months=chain_months(settings=settings, smoke=args.smoke),
        seed=settings.attention_seed,
    )
    if attention is not None:
        print_attention(attention=attention)
        national = national_rows(settings=settings.base, sealed=args.sealed)
        chart = attention_chart(attention=attention, national=national)
        if chart is not None:
            chart.save(str(figures / "attention_days.svg"))
            written.append("attention_days.svg")
        readout_chart(attention=attention).save(str(figures / "readout_weights.svg"))
        written.append("readout_weights.svg")
    print(f"\nWrote {written} to {figures}.")


if __name__ == "__main__":
    main()
