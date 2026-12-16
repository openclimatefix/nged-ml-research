r"""Score experiment 806: the calibrator arms against E0, A2, and A2S, with registered contrasts.

Rows, truth, blocks, and statistics are experiment 795's and 796's (`e00792_score.base_rows`,
`e00795_score.add_statistics`, `e00796_score.add_all_statistics`). The arms:

- **E0, A2, E0B** are experiment 795's seed-averaged stored tables.
- **A2S** is read from experiment 796's stored arm tables (`arms/A2S/refit=*.parquet`) directly.
  Experiment 796's `load_arm` refuses them, because its code stamp hashes 796's scripts and those
  scripts changed after the arms were built, so the known-answer check against 796's committed
  facts (B, MAE, and CRPS over D and Y to 0.001) stands in for the stamp. `e00796_arms.py` is never
  run, and its `build()` is never called, because `build()` writes to 796's data folder.
- **Cmed, Call, CmedNM, CallNM, CmedNS, CmedLate** are this experiment's `fits/<arm>/` tables.
  **Cmed3** and **Call3** are Cmed and Call averaged over their first three seeds only, because the
  ablations have three seeds and an ablation contrast must not be confounded by the seed count.

`--part dev` scores origin months 2025-09 to 2026-10 and writes `facts_dev.json`; `--part confirm`
scores 2026-11 once, refuses to run until `facts_dev.json` is committed, and writes
`facts_confirm.json` with the verdict.

    PYTHONPATH=<folders of experiments 666, 745, 788, 791, 792, 795, 796, and 806> \
        .venv/bin/python ml-experiments/00806-*/e00806_score.py --part dev
"""

import argparse
import json
import subprocess
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import e00666_common as common
import e00745_common as p745
import e00788_decompose as e788
import e00792_score as e792
import e00795_score as e795
import e00796_arms as arms796
import e00796_score as s796
import e00806_common as paths
import e00806_rows as rows_module
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={
        e795: ("ArmSource", "TableSet", "Contrasts", "finished_seeds", "INDEX_OF", "STATS"),
        s796: (
            "add_all_statistics",
            "arm_table",
            "contrast",
            "lead_band_shares",
            "head_sha",
            "BLOCKS",
            "EXTRA",
        ),
        arms796: ("arm_path",),
        e792: ("base_rows", "arm_statistics"),
        e788: ("Blocks", "RNG_SEED", "RESAMPLES"),
        common: ("QUANTILES",),
    }
)

KEYS: Final[list[str]] = paths.KEYS
CALIBRATOR_ARMS: Final[tuple[str, ...]] = tuple(paths.ARMS)
THREE_SEED_ARMS: Final[dict[str, str]] = {"Cmed3": "Cmed", "Call3": "Call"}
REFERENCE_ARMS: Final[tuple[str, ...]] = ("E0", "A2", "E0B", "A2S")
ALL_ARMS: Final[tuple[str, ...]] = (*REFERENCE_ARMS, *CALIBRATOR_ARMS, *THREE_SEED_ARMS)
VERDICT_ORDER: Final[tuple[str, ...]] = (
    "supported",
    "partly supported",
    "small gain",
    "not supported",
    "refuted",
    "inconclusive",
    "invalid",
)
BLOCKS: Final[dict[str, tuple[date, ...]]] = s796.BLOCKS
FACTS_796: Final[Path] = paths.REPO_DIR / "docs" / "ml-experiments"
EDGE_OFFSETS: Final[tuple[float, ...]] = (-1.0, -0.5, 0.5, 1.0)
HALF_HOUR: Final[timedelta] = timedelta(minutes=30)


def month_refit(*, month: date) -> datetime:
    """Return the refit datetime of an origin month."""
    return paths.month_start(month=month)


def read_table(*, path: Path) -> pl.DataFrame:
    """Read one stored table of an arm."""
    return pl.read_parquet(path)


def three_seed_table(*, arm: str, month: date) -> pl.DataFrame:
    """Return the table of `arm` averaged over its first three seeds, sorted along the levels."""
    spec = paths.ARMS[arm]
    pieces = [
        read_table(path=paths.seed_path(arm=arm, month=month, index=i))
        for i in range(min(spec.seeds, paths.SEED_COMPARE))
    ]
    values = np.sort(
        np.mean([p.select(list(paths.QUANTILES)).to_numpy() for p in pieces], axis=0), axis=1
    )
    base = pieces[0].select(*KEYS, "new_mw")
    mean_mw = np.mean([p["mean_mw"].to_numpy() for p in pieces], axis=0)
    return base.with_columns(
        mean_mw=pl.Series(mean_mw),
        **{q: pl.Series(values[:, i]) for i, q in enumerate(paths.QUANTILES)},
    )


def build_source(*, months: list[date]) -> e795.TableSet:
    """Return the tables of every arm for the given origin months."""
    seeds = e795.finished_seeds(families=("E0", "A2"))
    base = e795.ArmSource(seeds=seeds, with_e0s=False)
    tables: dict[str, dict[datetime, pl.DataFrame]] = {
        arm: {r: t for r, t in base.tables[arm].items() if r.date() in months}
        for arm in ("E0", "A2", "E0B")
    }
    refits = [month_refit(month=m) for m in months]
    tables["A2S"] = {r: read_table(path=arms796.arm_path(arm="A2S", refit=r)) for r in refits}
    for arm in CALIBRATOR_ARMS:
        for r in refits:
            assert paths.table_is_current(table=paths.arm_path(arm=arm, month=r.date())), (
                f"{arm} {r:%Y-%m}: the fit table is missing or was made by older fit scripts"
            )
        tables[arm] = {r: read_table(path=paths.arm_path(arm=arm, month=r.date())) for r in refits}
    for name, parent in THREE_SEED_ARMS.items():
        tables[name] = {r: three_seed_table(arm=parent, month=r.date()) for r in refits}
    return e795.TableSet(tables=tables)


class Contrasts806(s796.Contrasts796):
    """Experiment 795's block statistics and contrasts, with seed 806 and two more statistics."""

    def __init__(self, *, rows: pl.DataFrame, arms: tuple[str, ...]) -> None:
        """Run the bootstrap on `rows` over all the arms' statistics, with RNG seed 806."""
        e788.RNG_SEED = paths.RNG_SEED
        e788.RESAMPLES = paths.RESAMPLES
        self.columns = [f"{s}_{a}" for a in arms for s in (*e795.STATS, *s796.EXTRA)]
        indexed = rows.with_columns(
            month_index=pl.col("month_start").replace_strict(e795.INDEX_OF, return_dtype=pl.Int64)
        )
        self.engine = e788.Blocks(rows=indexed, columns=self.columns)
        self.point = self.engine.point()
        self.draws = self.engine.resample()
        self.where = {m: i for i, m in enumerate(self.engine.months)}
        self.col = {c: j for j, c in enumerate(self.columns)}
        assert e788.RNG_SEED == paths.RNG_SEED == 806


def step_statistics(
    *, rows: pl.DataFrame, tables: dict[datetime, pl.DataFrame], months: tuple[date, ...]
) -> dict[str, float]:
    """Return an arm's step statistics: the 99th percentile of d, and the edge ratio.

    d is the absolute change of the width q95 - q05 between two adjacent half-hours of one run,
    divided by the mean width of the pair, where both half-hours have the sun at least 5 degrees up
    (every scored row does) and the mean width is at least 0.5 points of capacity. The edge ratio
    is the mean d of the pairs ending at a lead of 36, 60, ... hours divided by the mean d of the
    pairs ending 1 and 0.5 hours before and 0.5 and 1 hours after the edge.
    """
    pieces = []
    for month in months:
        table = tables[month_refit(month=month)]
        sub = rows.filter(pl.col("month_start") == month).select(*KEYS, "cap_mw", "lead_hours")
        joined = sub.join(table.select(*KEYS, "q05", "q95"), on=KEYS, how="inner", validate="1:1")
        pieces.append(
            joined.with_columns(width=100.0 * (pl.col("q95") - pl.col("q05")) / pl.col("cap_mw"))
        )
    frame = pl.concat(pieces).sort("time_series_id", "init_time", "time")
    same_run = (pl.col("time_series_id") == pl.col("time_series_id").shift(1)) & (
        pl.col("init_time") == pl.col("init_time").shift(1)
    )
    adjacent = same_run & ((pl.col("time") - pl.col("time").shift(1)) == HALF_HOUR)
    pairs = (
        frame.with_columns(
            pair_ok=adjacent,
            mean_width=(pl.col("width") + pl.col("width").shift(1)) / 2.0,
            change=(pl.col("width") - pl.col("width").shift(1)).abs(),
        )
        .filter(pl.col("pair_ok") & (pl.col("mean_width") >= paths.STEP_MIN_WIDTH_POINTS))
        .with_columns(d=pl.col("change") / pl.col("mean_width"))
    )
    edges = (pairs["lead_hours"] >= 36.0) & ((pairs["lead_hours"] - 36.0) % 24.0 == 0.0)
    nearby = pl.Series(np.zeros(pairs.height, dtype=bool))
    for offset in EDGE_OFFSETS:
        nearby = nearby | (
            ((pairs["lead_hours"] - offset) >= 36.0)
            & ((pairs["lead_hours"] - offset - 36.0) % 24.0 == 0.0)
        )
    d = pairs["d"]
    return {
        "p99_d": float(np.percentile(d.to_numpy(), 99)),
        "mean_d_edge": e795.mean_of(d.filter(edges)),
        "mean_d_neighbours": e795.mean_of(d.filter(nearby)),
        "edge_ratio": e795.mean_of(d.filter(edges)) / e795.mean_of(d.filter(nearby)),
        "pairs": int(pairs.height),
        "edge_pairs": int(edges.sum()),
    }


def step_checks(
    *, rows: pl.DataFrame, source: e795.TableSet, months: tuple[date, ...]
) -> dict[str, Any]:
    """Return every arm's step statistics and whether it passes against A2's."""
    stats = {
        arm: step_statistics(rows=rows, tables=source.tables[arm], months=months)
        for arm in ("A2", "A2S", "E0", *CALIBRATOR_ARMS)
    }
    reference = stats["A2"]
    out: dict[str, Any] = {}
    for arm, s in stats.items():
        p99_ratio = s["p99_d"] / reference["p99_d"]
        edge_ratio = s["edge_ratio"] / reference["edge_ratio"]
        out[arm] = {
            **s,
            "p99_ratio_to_A2": p99_ratio,
            "edge_ratio_to_A2": edge_ratio,
            "passed": p99_ratio <= paths.STEP_P99_RATIO_MAX
            and edge_ratio <= paths.STEP_EDGE_RATIO_MAX,
        }
    return out


def median_checks(
    *, source: e795.TableSet, months: list[date], scored: pl.DataFrame
) -> dict[str, float]:
    """Return the largest |q50(x) - q50(A2)| over all rows of each arm that keeps A2's median.

    Args:
        source: The tables of every arm, by refit.
        months: The origin months to check.
        scored: The scored rows (`month_start` and the row keys). A2's stored table holds every
            half-hour of every run, so it is restricted to these rows before the comparison.

    Returns:
        The largest absolute median gap of each arm, in MW.
    """
    out: dict[str, float] = {}
    for arm in ("Cmed", "CmedNM", "CmedNS", "CmedLate", "Cmed3"):
        worst = 0.0
        for month in months:
            refit = month_refit(month=month)
            table, base = source.tables[arm][refit], source.tables["A2"][refit]
            both = table.select(*KEYS, "q50").join(
                base.select(*KEYS, a="q50"), on=KEYS, how="inner", validate="1:1"
            )
            assert both.height == table.height, f"{arm} {month}: a row has no A2 forecast"
            keys_of_month = scored.filter(pl.col("month_start") == month).select(*KEYS)
            base_scored = base.select(*KEYS).join(keys_of_month, on=KEYS, how="semi")
            assert base_scored.height == table.height, f"{arm} {month}: row count differs"
            for left, right in ((base_scored, table), (table, base_scored)):
                missing = left.select(*KEYS).join(right.select(*KEYS), on=KEYS, how="anti")
                assert missing.height == 0, f"{arm} {month}: {missing.height} rows are in one only"
            worst = max(worst, float(np.abs((both["q50"] - both["a"]).to_numpy()).max()))
        out[arm] = worst
    return out


def known_answer(*, table: dict[str, Any]) -> dict[str, Any]:
    """Compare B, MAE, and CRPS of E0, A2, E0B, and A2S over D and Y with experiment 796's facts."""
    reference = json.loads(
        (FACTS_796 / "00796-solar-a2-band-recalibration" / "facts_dev.json").read_text()
    )["arm_table"]
    out: dict[str, Any] = {}
    for arm in REFERENCE_ARMS:
        for block in ("D", "Y"):
            for label in ("B", "MAE", "CRPS"):
                ours = table[arm][block][label]["point"]
                theirs = reference[arm][block][label]["point"]
                out[f"{arm}_{block}_{label}"] = {
                    "ours": ours,
                    "796": theirs,
                    "passed": abs(ours - theirs) <= paths.KNOWN_ANSWER_TOLERANCE,
                }
    return out


def farm_leave_out(*, rows: pl.DataFrame, arm: str, months: tuple[date, ...]) -> dict[str, float]:
    """Return H over `months` (CRPS of `arm` minus E0's) with each farm left out in turn.

    The values are sorted and carry no farm identifier, so none traces to a metered farm.
    """
    sub = rows.filter(pl.col("month_start").is_in(list(months)))
    values: list[float] = []
    for farm in sorted(sub["time_series_id"].unique().to_list()):
        monthly = (
            sub.filter(pl.col("time_series_id") != farm)
            .group_by("month_start")
            .agg(h=(pl.col(f"crps_{arm}") - pl.col("crps_E0")).mean())
        )
        if monthly.height:
            values.append(e795.mean_of(monthly["h"]))
    return {f"leave_out_rank_{i + 1}": v for i, v in enumerate(sorted(values))}


def per_seed_h(*, rows: pl.DataFrame, arm: str, months: tuple[date, ...]) -> list[float]:
    """Return H over `months` (CRPS minus E0's, equal weight over months) for each seed table."""
    out = []
    spec = paths.ARMS[arm]
    for index in range(spec.seeds):
        monthly = []
        for month in months:
            sub = rows.filter(pl.col("month_start") == month)
            stats = e792.arm_statistics(
                rows=sub,
                served=read_table(path=paths.seed_path(arm=arm, month=month, index=index)),
            )
            joined = sub.select(*KEYS, "crps_E0").join(
                stats.select(*KEYS, "crps"), on=KEYS, how="inner", validate="1:1"
            )
            monthly.append(e795.mean_of(joined["crps"] - joined["crps_E0"]))
        out.append(float(np.mean(monthly)))
    return out


def loss_summary() -> dict[str, Any]:
    """Return the crossing shares, mean factors, and best epochs of every stored fit."""
    out: dict[str, Any] = {}
    for arm in CALIBRATOR_ARMS:
        histories = [
            json.loads(p.read_text()) for p in sorted((paths.LOSS_DIR / arm).glob("*.json"))
        ]
        if not histories:
            continue
        out[arm] = {
            "fits": len(histories),
            "crossing_share_mean": float(np.mean([h["crossing_share"] for h in histories])),
            "crossing_share_max": float(np.max([h["crossing_share"] for h in histories])),
            "mean_scale_factor_mean": float(np.mean([h["mean_scale_factor"] for h in histories])),
            "best_epoch_mean": float(np.mean([h["best_epoch"] for h in histories])),
            "n_parameters": int(histories[0]["n_parameters"]),
            "n_train_first_fold": int(min(h["n_train"] for h in histories)),
            "n_train_last_fold": int(max(h["n_train"] for h in histories)),
        }
    return out


def crossing_share(*, tables: list[pl.DataFrame]) -> float:
    """Return the share of rows (percent) whose stored quantiles are not in ascending order."""
    values = pl.concat([t.select(list(paths.QUANTILES)) for t in tables]).to_numpy()
    return float(100.0 * np.mean(np.any(np.diff(values, axis=1) < 0.0, axis=1)))


def extra_refit_facts(*, sites: list[str]) -> dict[str, Any]:
    """Return A2's mean absolute error and band width, in points of capacity, for each extra refit.

    The extra refits (2024-10 to 2025-07) train the calibrators' earliest folds, so the page can
    say whether A2's own accuracy changes with the history it had.
    """
    seeds = list(range(310, 320))
    out: dict[str, Any] = {}
    for refit in paths.EXTRA_REFITS:
        table = rows_module.calibration_rows(refits=[refit], sites=sites, seeds=seeds)
        cap = pl.col("cap_mw")
        out[f"{refit:%Y-%m}"] = {
            "mae_points": e795.mean_of(
                table.select(100.0 * (pl.col("q50") / cap - pl.col("actual")).abs()).to_series()
            ),
            "band_width_points": e795.mean_of(
                table.select(100.0 * (pl.col("q95") - pl.col("q05")) / cap).to_series()
            ),
        }
    return out


def descriptive_facts(
    *, rows: pl.DataFrame, source: e795.TableSet, months: list[date], sites: list[str]
) -> dict[str, Any]:
    """Return the descriptive readings the page quotes beside the verdict (no decision uses them).

    - `a2_by_refit_month`: A2's mean absolute error of the median and mean 5% to 95% band width,
      in points of capacity, by origin month.
    - `learning_curve`: each candidate's CRPS minus E0's by origin month, with the mean number of
      training rows of its fits, so the page can say whether the gain grows with history.
    - `median_minus_mean_by_farm`: the mean of q50 minus the mean forecast, in points of capacity,
      for A2 and each candidate. The farms are listed from the lowest gap to the highest and carry
      no identifier, so no value can be traced to a metered farm.
    - `crossing_share_reference_arms`: the share of rows whose stored quantiles cross, for A2, A2S,
      and E0 (the calibrators' own shares are in `fit_summary`).
    - `a2_extra_refits`: A2's mean absolute error and band width for the 10 extra refits.
    - `signed_error_by_block`: each arm's mean error (forecast minus observed, in points of
      capacity; positive means the forecast is too high) over each block.
    """
    out: dict[str, Any] = {"a2_by_refit_month": {}, "learning_curve": {}}
    for month in months:
        refit = month_refit(month=month)
        sub = rows.filter(pl.col("month_start") == month)
        a2 = source.tables["A2"][refit].join(
            sub.select(*KEYS, "cap_mw"), on=KEYS, how="inner", validate="1:1"
        )
        out["a2_by_refit_month"][f"{month:%Y-%m}"] = {
            "mae_points": e795.mean_of(sub["abs_A2"]),
            "band_width_points": e795.mean_of(100.0 * (a2["q95"] - a2["q05"]) / a2["cap_mw"]),
        }
    for arm in paths.CANDIDATES:
        histories: dict[str, list[int]] = {}
        for path in sorted((paths.LOSS_DIR / arm).glob("*.json")):
            history = json.loads(path.read_text())
            histories.setdefault(history["month"], []).append(int(history["n_train"]))
        out["learning_curve"][arm] = {
            f"{month:%Y-%m}": {
                "crps_minus_e0": e795.mean_of(
                    rows.filter(pl.col("month_start") == month)[f"crps_{arm}"]
                    - rows.filter(pl.col("month_start") == month)["crps_E0"]
                ),
                "n_train": float(np.mean(histories.get(f"{month:%Y-%m}", [0]))),
            }
            for month in months
        }
    out["median_minus_mean_by_farm"] = {}
    for arm in ("A2", *paths.CANDIDATES):
        pieces = [
            source.tables[arm][month_refit(month=m)].join(
                rows.filter(pl.col("month_start") == m).select(*KEYS, "cap_mw"),
                on=KEYS,
                how="inner",
                validate="1:1",
            )
            for m in months
        ]
        joined = pl.concat(pieces).with_columns(
            gap=100.0 * (pl.col("q50") - pl.col("mean_mw")) / pl.col("cap_mw")
        )
        by_farm = joined.group_by("time_series_id").agg(gap=pl.col("gap").mean()).sort("gap")
        out["median_minus_mean_by_farm"][arm] = {
            f"rank_{i + 1}": float(v) for i, v in enumerate(by_farm["gap"].to_list())
        }
    out["crossing_share_reference_arms"] = {
        arm: crossing_share(tables=[source.tables[arm][month_refit(month=m)] for m in months])
        for arm in ("A2", "A2S", "E0")
    }
    out["a2_extra_refits"] = {} if paths.SMOKE else extra_refit_facts(sites=sites)
    out["signed_error_by_block"] = {
        arm: {
            name: e795.mean_of(
                pl.Series(
                    [
                        e795.mean_of(rows.filter(pl.col("month_start") == m)[f"err_{arm}"])
                        for m in block
                        if m in months
                    ]
                )
            )
            for name, block in BLOCKS.items()
            if any(m in months for m in block)
        }
        for arm in ALL_ARMS
        if f"err_{arm}" in rows.columns
    }
    return out


def h_facts(*, stats: Contrasts806, part: str) -> dict[str, Any]:
    """Return the deciding and supporting contrasts of each candidate and the ablations."""
    out: dict[str, Any] = {}
    deciding = paths.DECIDING_LEVEL
    control = paths.CONTROL_LEVEL
    for x in paths.CANDIDATES:
        entry: dict[str, Any] = {}
        entry["Y"] = s796.contrast(
            stats=stats, x=x, ref="E0", months=paths.Y_MONTHS, level=deciding, stat="crps"
        )
        for name in ("Y10", "D", "K"):
            entry[name] = s796.contrast(
                stats=stats, x=x, ref="E0", months=BLOCKS[name], level=control, stat="crps"
            )
        entry["Y_vs_A2S"] = s796.contrast(
            stats=stats, x=x, ref="A2S", months=paths.Y_MONTHS, level=deciding, stat="crps"
        )
        for ref in ("E0B", "A2"):
            entry[f"Y_vs_{ref}"] = s796.contrast(
                stats=stats, x=x, ref=ref, months=paths.Y_MONTHS, level=control, stat="crps"
            )
        entry["bias_gain_D"] = s796.contrast(
            stats=stats, x="E0", ref=x, months=paths.D_MONTHS, level=deciding, stat="bias"
        )
        entry["bias_minus_A2_D"] = s796.contrast(
            stats=stats, x=x, ref="A2", months=paths.D_MONTHS, level=control, stat="bias"
        )
        entry["bias_gain_K"] = s796.contrast(
            stats=stats, x="E0", ref=x, months=paths.K_MONTHS, level=control, stat="bias"
        )
        three = f"{x}3"
        entry["month_ablation_Y"] = s796.contrast(
            stats=stats,
            x=paths.ABLATION_OF[x],
            ref=three,
            months=paths.Y_MONTHS,
            level=control,
            stat="crps",
        )
        out[x] = entry
    out["spread_ablation_Y"] = s796.contrast(
        stats=stats, x="Cmed3", ref="CmedNS", months=paths.Y_MONTHS, level=control, stat="crps"
    )
    out["late_vs_Cmed3_Y"] = s796.contrast(
        stats=stats, x="CmedLate", ref="Cmed3", months=paths.Y_MONTHS, level=control, stat="crps"
    )
    return out


def candidate_verdict(
    *, x: str, dev: dict[str, Any], confirm: dict[str, Any] | None, steps_pass: bool
) -> dict[str, Any]:
    """Apply the registered verdict mapping (rows c to g, the K demotion, the month cap)."""
    margin = paths.MARGIN_POINTS
    entry = dev["H"][x]
    deciding = entry["Y"]
    point, (low, high) = deciding["point"], deciding["interval"]
    gain = entry["bias_gain_D"]
    table = dev["arm_table"][x]["Y"]
    conditions = {
        "H_Y_point_below_margin": point < margin,
        "H_D_point_below_margin": entry["D"]["point"] < margin,
        "inside90_85_to_95": paths.INSIDE90_RANGE[0]
        <= table["inside90"]["point"]
        <= paths.INSIDE90_RANGE[1],
        "above_q99_at_most_2.5": table["share_above_q99"]["point"] <= paths.ABOVE99_MAX,
        "step_check": steps_pass,
    }
    bias_ok = gain["point"] >= paths.BIAS_BAR_POINTS and gain["interval"][0] > 0.0
    others_ok = all(conditions.values())
    if low > margin or gain["interval"][1] < 0.0:
        verdict, row = "refuted", "c"
    elif others_ok and bias_ok and high < margin:
        verdict, row = "supported", "d"
    elif others_ok and bias_ok:
        verdict, row = "partly supported", "e"
    elif others_ok:
        verdict, row = ("small gain" if high < 0.0 else "not supported"), "f"
    else:
        verdict, row = "not supported", "g"
    notes: list[str] = []
    if confirm is not None and verdict == "supported":
        k = confirm["H"][x]["K"]
        if k["interval"][0] > margin:
            verdict = "partly supported"
            notes.append("K demotion: the lower bound of H over K is above the margin")
    month_gap = entry["month_ablation_Y"]["point"]
    if abs(month_gap) > paths.MONTH_CAP_POINTS and verdict == "supported":
        verdict = "partly supported"
        notes.append(f"month cap: the month ablation differs by {month_gap:+.3f}")
    return {
        "verdict": verdict,
        "row": row,
        "notes": notes,
        "conditions": conditions,
        "bias_gain_ok": bias_ok,
        "H_Y_point": point,
        "H_Y_interval": [low, high],
        "H_Y_half_width": (high - low) / 2.0,
    }


def decide(
    *,
    dev: dict[str, Any],
    confirm: dict[str, Any] | None,
    controls_ok: bool,
    invalid: bool,
) -> dict[str, Any]:
    """Return the verdict of each candidate and the experiment's (rows a and b, then the best)."""
    if invalid:
        return {"verdict": "invalid", "reason": "a leakage, environment, or folder check failed"}
    if not controls_ok:
        return {"verdict": "inconclusive", "reason": "a control failed"}
    each = {
        x: candidate_verdict(x=x, dev=dev, confirm=confirm, steps_pass=dev["step"][x]["passed"])
        for x in paths.CANDIDATES
    }
    best = min(
        paths.CANDIDATES,
        key=lambda x: (VERDICT_ORDER.index(each[x]["verdict"]), each[x]["H_Y_point"]),
    )
    return {
        "verdict": each[best]["verdict"],
        "best_arm": best,
        "candidates": each,
        "confirmatory_scored": confirm is not None,
    }


def write_facts(*, part: str, facts: dict[str, Any]) -> None:
    """Write the facts file of one part atomically."""
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.SCORE_DIR / f"facts_{part}.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(facts, indent=2, default=str))
    tmp.rename(out)
    print(f"wrote {out}", flush=True)


def facts_dev_committed() -> bool:
    """Return True when a copy of `facts_dev.json` is tracked by git in the experiment's docs."""
    if paths.SMOKE:
        return True
    copy = paths.DOC_DIR / "facts_dev.json"
    stored = paths.SCORE_DIR / "facts_dev.json"
    if not copy.exists() or not stored.exists() or copy.read_text() != stored.read_text():
        return False
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(copy)],
        capture_output=True,
        check=False,
        cwd=paths.CODE_DIR,
    )
    if tracked.returncode != 0:
        return False
    changed = subprocess.run(
        ["git", "status", "--porcelain", str(copy)],
        capture_output=True,
        text=True,
        check=True,
        cwd=paths.CODE_DIR,
    ).stdout.strip()
    return not changed


def controls() -> tuple[bool, bool]:
    """Return (controls pass, an invalidating check failed) from `checks.json`."""
    if not paths.CHECKS_PATH.exists():
        return False, False
    checks = json.loads(paths.CHECKS_PATH.read_text())
    invalid_keys = ("look_ahead", "environment", "folders_unchanged")
    control_keys = (
        "synthetic_known_answer",
        "synthetic_null",
        "verdict_mapping",
        "step_oracle",
        "parameter_counts",
        "median_control",
    )
    invalid = any(k in checks and not checks[k]["passed"] for k in invalid_keys)
    ok = all(k in checks and checks[k]["passed"] for k in (*invalid_keys, *control_keys))
    return ok, invalid


def run_part(*, part: str, sites: list[str], months: list[date], full: bool = False) -> None:
    """Score the development or the confirmatory block and write its facts file."""
    paths.assert_environment()
    source = build_source(months=months)
    refits = [month_refit(month=m) for m in months]
    rows = e792.base_rows(refits=refits, sites=sites)
    rows, reliability = s796.add_all_statistics(rows=rows, source=source, months=months)
    arms = source.arms
    print(f"rows: {rows.height:,}; arms {arms}", flush=True)
    stats = Contrasts806(rows=rows, arms=arms)
    medians = median_checks(source=source, months=months, scored=rows)
    facts: dict[str, Any] = {
        "part": part,
        "head_sha": s796.head_sha(),
        "rng_seed": paths.RNG_SEED,
        "rows": rows.height,
        "months": [f"{m:%Y-%m}" for m in months],
        "per_month": e795.per_month(stats=stats, arms=arms),
        "median_max_abs_difference_mw": medians,
        "fit_summary": loss_summary(),
    }
    names = [*REFERENCE_ARMS, *CALIBRATOR_ARMS, *THREE_SEED_ARMS]
    y_months = tuple(m for m in paths.Y_MONTHS if m in months)
    y_months_list = list(y_months)
    if paths.SMOKE and not full:
        facts["arm_table"] = s796.arm_table(stats=stats, arms=tuple(names), blocks=[])
        write_facts(part=part, facts=facts)
        return
    block_names = ["Y", "Y10", "D"] if part == "dev" else ["K"]
    facts["arm_table"] = s796.arm_table(stats=stats, arms=tuple(names), blocks=block_names)
    facts["H"] = h_facts(stats=stats, part=part)
    ok, invalid = controls()
    if part == "dev":
        try:
            facts["known_answer"] = known_answer(table=facts["arm_table"])
        except KeyError:
            if not paths.SMOKE:
                raise
            facts["known_answer"] = {}
        facts["step"] = step_checks(rows=rows, source=source, months=y_months)
        facts["reliability_Y"] = reliability
        facts["lead_band_shares"] = {
            "D": s796.lead_band_shares(rows=rows, arms=tuple(names), months=paths.D_MONTHS),
            "Y10": s796.lead_band_shares(rows=rows, arms=tuple(names), months=paths.Y10_MONTHS),
        }
        facts["descriptive"] = descriptive_facts(
            rows=rows, source=source, months=y_months_list, sites=sites
        )
        facts["leave_one_farm_out"] = {
            x: farm_leave_out(rows=rows, arm=x, months=y_months) for x in paths.CANDIDATES
        }
        facts["per_seed_H_Y"] = {
            x: per_seed_h(rows=rows, arm=x, months=y_months) for x in paths.CANDIDATES
        }
        all_known = all(v["passed"] for v in facts["known_answer"].values())
        medians_ok = all(v <= paths.EQUALITY_TOLERANCE for v in medians.values())
        try:
            facts["decision_interim"] = decide(
                dev=facts,
                confirm=None,
                controls_ok=ok and all_known and medians_ok,
                invalid=invalid,
            )
        except KeyError, TypeError:
            if not paths.SMOKE:
                raise
            facts["decision_interim"] = "smoke: some blocks are not scored"
    else:
        dev = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
        facts["lead_band_shares_K"] = s796.lead_band_shares(
            rows=rows, arms=tuple(names), months=paths.K_MONTHS
        )
        all_known = all(v["passed"] for v in dev["known_answer"].values())
        medians_ok = all(v <= paths.EQUALITY_TOLERANCE for v in medians.values())
        facts["decision"] = decide(
            dev=dev, confirm=facts, controls_ok=ok and all_known and medians_ok, invalid=invalid
        )
    write_facts(part=part, facts=facts)


def main() -> None:
    """Parse the options and score one part."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("dev", "confirm"), required=True)
    parser.add_argument("--sites", nargs="+", default=None)
    parser.add_argument("--months", nargs="+", default=None, help="Origin months, YYYY-MM.")
    parser.add_argument("--full", action="store_true", help="A smoke test computes every fact.")
    args = parser.parse_args()
    sites = args.sites or pv_sites()["site"].to_list()
    if args.part == "confirm":
        if (paths.SCORE_DIR / "facts_confirm.json").exists() and not paths.SMOKE:
            msg = "the confirmatory block is scored once and facts_confirm.json exists"
            raise SystemExit(msg)
        if not facts_dev_committed():
            msg = "the confirmatory block is scored once facts_dev.json is committed"
            raise SystemExit(msg)
        months = [*paths.Y_MONTHS, *paths.K_MONTHS]
    elif args.months:
        months = [date.fromisoformat(f"{m}-01") for m in args.months]
    else:
        months = list(paths.Y_MONTHS)
    run_part(part=args.part, sites=sites, months=months, full=args.full)


if __name__ == "__main__":
    paths.guarded_main(main)
