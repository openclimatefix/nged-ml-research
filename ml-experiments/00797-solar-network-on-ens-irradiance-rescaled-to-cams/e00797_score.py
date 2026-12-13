r"""Score experiment 797: arms E0C, E0, A2, E0B, and E0CB with the registered contrasts.

Rows are experiment 792's scored rows (`e00792_score.base_rows`): the daylight half-hours (sun at
least 5 degrees up) of the six farms on 00 UTC runs, at refit age 0, for origin months 2025-09 to
2026-11. Each fitted arm's quantiles are the mean over its finished seeds, sorted. The error is
`100 * (q50 / capacity - observed / capacity)` in points of the stored effective capacity, positive
when the median is too high.

- **Arms.** E0C is this experiment's fit (`fits/E0C/`). E0 and A2 are experiment 795's stored fits
  (read only), averaged over the same seeds as E0C. E0B and E0CB are the trailing 28-day bias
  correction of E0 and E0C (experiment 795's `trailing_ratios` and `corrected`). E0Ca and E0Cb are
  the seed halves of E0C (the seed-split null).
- **Statistics.** Experiment 795's, plus inside90 (the share of rows with q05 <= observed <= q95).
  `e00788_decompose.Blocks` resamples the four origin blocks of each month with one set of draws
  for every arm, seed 797; each deciding and control interval inflates every draw's deviation from
  the point estimate by the square root of 4/3 and prints the uninflated interval beside it.
- **Parts.** `--part dev` scores origin months 2025-09 to 2026-10 and writes `facts_dev.json`;
  `--part confirm` scores 2026-11 once, refuses to run until `facts_dev.json` is committed, and
  writes `facts_confirm.json` with the verdict.

    PYTHONPATH=<folders of experiments 666, 745, 788, 791, 792, 795, and 797> \
        .venv/bin/python ml-experiments/00797-*/e00797_score.py --part dev
"""

import argparse
import json
import os
import subprocess
from datetime import UTC, date, datetime
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00788_decompose as e788
import e00792_score as e792
import e00795_score as s795
import e00797_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

KEYS: Final[list[str]] = s795.KEYS
STATS: Final[tuple[str, ...]] = (*s795.STATS, "inside90")
INDEX_OF: Final[dict[date, int]] = s795.INDEX_OF
LABELS: Final[tuple[tuple[str, str], ...]] = (
    ("B", "bias"),
    ("MAE", "abs"),
    ("CRPS", "crps"),
    ("E", "err"),
    ("q01", "q01"),
    ("q05", "q05"),
    ("q95", "q95"),
    ("q99", "q99"),
    ("share_above_q99", "above99"),
    ("inside90", "inside90"),
    ("median_minus_mean", "gap"),
)
Array = np.ndarray


def served_e0c(*, refit: datetime, seeds: list[int]) -> pl.DataFrame:
    """Return the seed-averaged table of E0C for one refit."""
    return s795.served(
        family=paths.FAMILY,
        refit=refit,
        seeds=seeds,
        root=paths.FIT_DIR,
        fit_path=lambda *, family, refit, seed, root: paths.fit_path(
            refit=refit, seed=seed, root=root
        ),
    )


def finished_seeds() -> list[int]:
    """Return the seeds whose E0C table exists at every refit."""
    return [
        seed
        for seed in paths.SEEDS
        if all(paths.fit_path(refit=refit, seed=seed).exists() for refit in paths.REFITS)
    ]


def seeds_per_refit() -> dict[str, int]:
    """Return how many seeds have an E0C table at each refit."""
    return {
        f"{refit:%Y-%m-%d}": sum(paths.fit_path(refit=refit, seed=s).exists() for s in paths.SEEDS)
        for refit in paths.REFITS
    }


class ArmSource(s795.TableSet):
    """The seed-averaged tables of the arms for every refit, built once."""

    def __init__(self, *, seeds: list[int]) -> None:
        """Read E0C, E0, and A2 for every refit; build E0B, E0CB, and the E0C seed halves."""
        self.seeds = seeds
        e0c = {r: served_e0c(refit=r, seeds=seeds) for r in paths.REFITS}
        self.tables: dict[str, dict[datetime, pl.DataFrame]] = {
            "E0C": e0c,
            "E0": {r: s795.served(family="E0", refit=r, seeds=seeds) for r in paths.REFITS},
            "A2": {r: s795.served(family="A2", refit=r, seeds=seeds) for r in paths.REFITS},
        }
        for base, name in (("E0", "E0B"), ("E0C", "E0CB")):
            ratios = s795.trailing_ratios(tables=list(self.tables[base].values()))
            self.tables[name] = {
                r: s795.corrected(table=t, ratios=ratios) for r, t in self.tables[base].items()
            }
        half = len(seeds) // 2
        for name, part in (("E0Ca", seeds[:half]), ("E0Cb", seeds[half : half * 2])):
            if part:
                self.tables[name] = {
                    r: served_e0c(refit=r, seeds=part) for r in paths.REFITS if r.date() in INDEX_OF
                }
        self.arms = tuple(self.tables)


def inside90(*, rows: pl.DataFrame, served: pl.DataFrame) -> pl.DataFrame:
    """Return, per row, 100 when q05 <= observed <= q95 and 0 otherwise (keys and `inside90`)."""
    joined = rows.select(*KEYS, "cap_mw", "actual").join(
        served.select(*KEYS, "q05", "q95"), on=KEYS, how="left", validate="1:1"
    )
    return joined.select(
        *KEYS,
        inside90=(
            100.0
            * (
                (pl.col("actual") * pl.col("cap_mw") >= pl.col("q05"))
                & (pl.col("actual") * pl.col("cap_mw") <= pl.col("q95"))
            ).cast(pl.Float64)
        ),
    )


def add_statistics(
    *, rows: pl.DataFrame, source: s795.TableSet, months: list[date]
) -> pl.DataFrame:
    """Join every arm's per-row statistics, named `<stat>_<arm>`, onto the rows."""
    for arm in source.arms:
        frames = []
        for month in months:
            month_rows = rows.filter(pl.col("month_start") == month)
            table = source.tables[arm][datetime.combine(month, datetime.min.time(), tzinfo=UTC)]
            stats = e792.arm_statistics(rows=month_rows, served=table)
            frames.append(
                stats.join(
                    inside90(rows=month_rows, served=table), on=KEYS, how="left", validate="1:1"
                )
            )
        stats = pl.concat(frames).select(*KEYS, *STATS)
        rows = rows.join(
            stats.rename({s: f"{s}_{arm}" for s in STATS}), on=KEYS, how="left", validate="1:1"
        )
    return rows


class Contrasts(s795.Contrasts):
    """Experiment 795's block bootstrap with inside90 added and RNG seed 797."""

    def __init__(self, *, rows: pl.DataFrame, arms: tuple[str, ...]) -> None:
        """Run the bootstrap on `rows` over all the arms' statistics."""
        e788.RNG_SEED = paths.RNG_SEED
        e788.RESAMPLES = paths.RESAMPLES
        self.columns = [f"{s}_{a}" for a in arms for s in STATS]
        indexed = rows.with_columns(
            month_index=pl.col("month_start").replace_strict(INDEX_OF, return_dtype=pl.Int64)
        )
        self.engine = e788.Blocks(rows=indexed, columns=self.columns)
        self.point = self.engine.point()
        self.draws = self.engine.resample()
        self.where = {m: i for i, m in enumerate(self.engine.months)}
        self.col = {c: j for j, c in enumerate(self.columns)}


def mean_of(series: pl.Series) -> float:
    """Return the mean of a series as a float."""
    return float(series.to_numpy().mean())


def arm_table(*, stats: Contrasts, arms: tuple[str, ...], blocks: dict[str, Any]) -> dict[str, Any]:
    """Return each arm's B, MAE, CRPS, tails, inside90, and mean error per block, with intervals."""
    out: dict[str, Any] = {}
    for arm in arms:
        out[arm] = {}
        for name, months in blocks.items():
            pos = stats.pos(months=months)
            if not pos:
                continue
            out[arm][name] = {
                label: stats.facts(
                    fn=lambda a, arm=arm, stat=stat, pos=pos: stats.stat(a, arm, stat, pos),
                    level=paths.CONTROL_LEVEL,
                )
                for label, stat in LABELS
            }
    return out


def contrast_of(
    *, stats: Contrasts, months: tuple[date, ...], first: str, second: str, stat: str, level: float
) -> dict[str, Any]:
    """Return the contrast `stat(first) - stat(second)` over a block's months."""
    pos = stats.pos(months=months)
    return stats.facts(fn=stats.diff(first, second, stat, pos), level=level)


def per_seed_readings(
    *, rows: pl.DataFrame, seeds: list[int], months: tuple[date, ...]
) -> dict[str, Any]:
    """Return, per seed, the D bias and error contrasts of E0C seed k against E0 seed k."""
    sub = rows.filter(pl.col("month_start").is_in(list(months)))
    out: dict[str, Any] = {}
    for seed in seeds:
        values: dict[str, dict[date, tuple[float, float]]] = {}
        for family in ("E0", "E0C"):
            per = {}
            for month in months:
                refit = datetime.combine(month, datetime.min.time(), tzinfo=UTC)
                table = (
                    served_e0c(refit=refit, seeds=[seed])
                    if family == "E0C"
                    else s795.served(family="E0", refit=refit, seeds=[seed])
                )
                stats = e792.arm_statistics(
                    rows=sub.filter(pl.col("month_start") == month), served=table
                )
                per[month] = (mean_of(stats["err"]), mean_of(stats["abs"]))
            values[family] = per
        bias = np.mean([abs(values["E0"][m][0]) - abs(values["E0C"][m][0]) for m in months])
        mae = np.mean([values["E0"][m][1] - values["E0C"][m][1] for m in months])
        out[str(seed)] = {"bias": float(bias), "mae": float(mae)}
    return out


def leave_one_farm_out(*, rows: pl.DataFrame, months: tuple[date, ...]) -> dict[str, Any]:
    """Return the range of the D point contrasts when each farm is dropped (no farm IDs)."""
    sub = rows.filter(pl.col("month_start").is_in(list(months)))
    bias, mae = [], []
    for farm in sub["time_series_id"].unique().to_list():
        grouped = (
            sub.filter(pl.col("time_series_id") != farm)
            .group_by("month_start")
            .agg(
                pl.col("err_E0").mean(),
                pl.col("err_E0C").mean(),
                pl.col("abs_E0").mean().alias("mae_E0"),
                pl.col("abs_E0C").mean().alias("mae_E0C"),
            )
        )
        bias.append(mean_of(grouped["err_E0"].abs() - grouped["err_E0C"].abs()))
        mae.append(mean_of(grouped["mae_E0"] - grouped["mae_E0C"]))
    return {
        "farms": len(bias),
        "farms_with_a_positive_bias_contrast": int(sum(b > 0 for b in bias)),
        "bias_range": [min(bias), max(bias)],
        "mae_range": [min(mae), max(mae)],
    }


def lead_bands(*, rows: pl.DataFrame, arms: tuple[str, ...], months: tuple[date, ...]) -> dict:
    """Return the mean error of each arm by lead-day band (1 is leads 12 to 35.5 hours)."""
    sub = rows.filter(pl.col("month_start").is_in(list(months))).with_columns(paths.band_expr())
    return {
        arm: {
            int(r["band"]): float(r["e"])
            for r in sub.group_by("band").agg(e=pl.col(f"err_{arm}").mean()).sort("band").to_dicts()
        }
        for arm in arms
    }


def reliability(*, rows: pl.DataFrame, source: s795.TableSet, months: tuple[date, ...]) -> dict:
    """Return, per arm, the share of observations at or below each quantile, pooled over months."""
    out: dict[str, Any] = {}
    for arm in ("E0C", "E0", "A2"):
        counts = np.zeros(len(common.QUANTILES))
        total = 0
        for month in months:
            month_rows = rows.filter(pl.col("month_start") == month)
            table = source.tables[arm][datetime.combine(month, datetime.min.time(), tzinfo=UTC)]
            joined = month_rows.select(*KEYS, "cap_mw", "actual").join(
                table, on=KEYS, how="left", validate="1:1"
            )
            observed = (joined["actual"] * joined["cap_mw"]).to_numpy()
            for i, q in enumerate(common.QUANTILES):
                counts[i] += float((observed <= joined[q].to_numpy()).sum())
            total += joined.height
        out[arm] = {q: float(counts[i] / total) for i, q in enumerate(common.QUANTILES)}
    return out


def rho_by_autumn() -> dict[str, Any]:
    """Return the mean rho of each lead-day band 1, 4, 7, and 14 in each autumn's two months."""
    rho = pl.read_parquet(paths.RHO_PATH).filter(pl.col("rows") >= paths.RHO_MIN_ROWS)
    out: dict[str, Any] = {}
    for label, months in (
        ("autumn_2024", (date(2024, 9, 1), date(2024, 10, 1))),
        ("year1", paths.YEAR1_MONTHS),
        ("year2", paths.YEAR2_MONTHS),
    ):
        sub = rho.filter(
            pl.col("init_time").dt.date().dt.truncate("1mo").is_in(list(months))
            & pl.col("band").is_in([1, 4, 7, 14])
        )
        out[label] = {
            int(r["band"]): float(r["rho"])
            for r in sub.group_by("band").agg(pl.col("rho").mean()).sort("band").to_dicts()
        }
    return out


def conditions(*, dev: dict[str, Any], confirm: dict[str, Any] | None) -> dict[str, bool]:
    """Return each condition of `supported`, true when it holds (the K ones only once scored)."""
    d = dev["D"]["E0C_vs_E0"]
    control = dev["D"]["E0C_vs_E0B"]
    seeds = dev["per_seed"]
    harm = dev["harm_guard"]
    out = {
        "mae_no_harm_D": d["mae"]["point"] >= -paths.MAE_NO_HARM_POINTS,
        "harm_guard": not any(v["interval"][0] > 0.0 for v in harm.values()),
        "both_autumns_bias_positive": all(
            dev["autumns"][y]["bias_contrast"]["point"] > 0 for y in ("year1", "year2")
        ),
        "beats_E0B": s795.gain(control["bias"]),
        "seeds_positive_at_least_8_of_10": (
            sum(v["bias"] > 0 for v in seeds.values()) >= paths.SEED_SHARE_NEEDED
        ),
    }
    if confirm is not None:
        out["K_bias_not_a_loss"] = not s795.loss(confirm["K"]["E0C_vs_E0"]["bias"])
    return out


def decide(*, dev: dict[str, Any], confirm: dict[str, Any] | None, checks: dict[str, Any]) -> dict:
    """Apply the registered verdict mapping (first match); `confirm` None gives the interim."""
    if checks.get("leakage_found"):
        return {"verdict": "invalid", "reasons": {"leakage found": True}}
    if dev.get("stop_line_reached") and dev.get("seeds_finished", 0) < dev.get("seeds_expected", 0):
        return {
            "verdict": "inconclusive",
            "reasons": {"the stop line was reached before every deciding fit existed": True},
        }
    if (
        not checks.get("passed")
        or dev.get("seeds_finished", 0) < paths.MIN_SEEDS_PER_REFIT
        or dev.get("sparse_blocks")
    ):
        return {"verdict": "inconclusive", "reasons": {"a control or the seed count failed": True}}
    d = dev["D"]["E0C_vs_E0"]
    gain_b = s795.gain(d["bias"])
    bias_bar = d["bias"]["point"] >= paths.BIAS_BAR_POINTS
    rest = conditions(dev=dev, confirm=confirm)
    k_loss = confirm is not None and s795.loss(confirm["K"]["E0C_vs_E0"]["bias"])
    reasons = {"gain_bias_D": gain_b, "bias_bar_met": bias_bar, **rest}
    others_ok = all(rest.values())
    if s795.loss(d["bias"]):
        verdict = "refuted"
    elif gain_b and others_ok and bias_bar:
        verdict = "supported"
    elif gain_b and others_ok:
        verdict = "small gain"
    elif gain_b and not k_loss:
        verdict = "partly supported"
    else:
        verdict = "not supported"
    failed = [k for k, v in rest.items() if not v]
    return {
        "verdict": verdict,
        "reasons": reasons,
        "conditions_failed": failed,
        "confirmatory_scored": confirm is not None,
    }


def verdict_mapping() -> dict[str, bool]:
    """Test each verdict row of the registered mapping on synthetic contrasts."""

    def entry(point: float, half: float = 0.65) -> dict[str, Any]:
        return {"point": point, "interval": [point - half, point + half]}

    def dev(**kw: Any) -> dict[str, Any]:
        n_bad = kw.get("n_bad_seeds", 0)
        seeds = {str(i): {"bias": -1.0 if i < n_bad else 1.0, "mae": 0.0} for i in range(10)}
        return {
            "seeds_finished": kw.get("seeds_finished", 10),
            "seeds_expected": 10,
            "stop_line_reached": kw.get("stop_line", False),
            "sparse_blocks": False,
            "D": {
                "E0C_vs_E0": {
                    "bias": entry(kw.get("bias", 3.5), kw.get("bias_half", 2.28)),
                    "mae": entry(kw.get("mae", 0.0)),
                },
                "E0C_vs_E0B": {"bias": entry(kw.get("control_bias", 3.0), 2.0)},
            },
            "autumns": {
                "year1": {"bias_contrast": {"point": kw.get("year1", 3.0)}},
                "year2": {"bias_contrast": {"point": 3.0}},
            },
            "per_seed": seeds,
            "harm_guard": {"a": {"interval": [kw.get("harm_low", -1.0), 1.0]}},
        }

    def k(*, bias: float, half: float = 1.0) -> dict[str, Any]:
        return {"K": {"E0C_vs_E0": {"bias": entry(bias, half)}}}

    ok = {"passed": True}

    def verdict(
        confirm: dict[str, Any] | None = None, checks: dict | None = None, **kw: Any
    ) -> str:
        return decide(dev=dev(**kw), confirm=confirm, checks=checks or ok)["verdict"]

    out = {
        "all_conditions_supported": verdict() == "supported",
        "bias_under_bar_small_gain": verdict(bias=0.9, bias_half=0.5) == "small gain",
        "bias_no_gain_not_supported": verdict(bias=1.0, bias_half=2.28) == "not supported",
        "bias_loss_refuted": verdict(bias=-3.0, bias_half=0.5) == "refuted",
        "mae_below_limit_partly": verdict(mae=-0.21) == "partly supported",
        "mae_exactly_limit_supported": verdict(mae=-0.20) == "supported",
        "control_loss_partly": verdict(control_bias=-3.0) == "partly supported",
        "control_tie_partly": verdict(control_bias=0.5) == "partly supported",
        "seeds_below_8_partly": verdict(n_bad_seeds=3) == "partly supported",
        "negative_autumn_partly": verdict(year1=-0.1) == "partly supported",
        "harm_guard_partly": verdict(harm_low=0.1) == "partly supported",
        "k_ok_supported": verdict(confirm=k(bias=1.0)) == "supported",
        "k_loss_not_supported": verdict(confirm=k(bias=-3.0)) == "not supported",
        "stop_line_before_all_seeds_inconclusive": verdict(stop_line=True, seeds_finished=8)
        == "inconclusive",
        "fewer_than_3_seeds_inconclusive": verdict(seeds_finished=2) == "inconclusive",
        "failed_control_inconclusive": verdict(checks={"passed": False}) == "inconclusive",
        "leakage_invalid": verdict(checks={"leakage_found": True, "passed": False}) == "invalid",
    }
    assert all(out.values()), f"verdict mapping test failed: {out}"
    return out


def head_sha() -> str:
    """Return the repository's current commit."""
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=paths.CODE_DIR
    ).stdout.strip()


def facts_dev_committed() -> bool:
    """Return True when a copy of `facts_dev.json` is tracked by git in the experiment's docs."""
    if paths.SMOKE:
        return True
    copy = paths.CODE_DIR.parents[1] / "docs" / "ml-experiments" / paths.SLUG / "facts_dev.json"
    stored = paths.SCORE_DIR / "facts_dev.json"
    if not copy.exists() or not stored.exists() or copy.read_text() != stored.read_text():
        return False
    tracked = subprocess.run(
        ["git", "ls-files", "--error-unmatch", str(copy)],
        capture_output=True,
        check=False,
        cwd=paths.CODE_DIR,
    )
    return tracked.returncode == 0


def checks_state() -> dict[str, Any]:
    """Return `leakage_found` and `passed` from `checks.json` (passed: every control is on file)."""
    if not paths.CHECKS_PATH.exists():
        return {"passed": False}
    checks = json.loads(paths.CHECKS_PATH.read_text())
    needed = (
        "rho_table",
        "look_ahead_rows",
        "training_rows",
        "known_answer",
        "verdict_mapping",
        "same_keys_e0c_e0",
    )
    farms = len(checks.get("look_ahead_rows", {}).get("scored_rows_per_farm", {}))
    passed = (
        all(k in checks for k in needed)
        and farms == len(pv_sites())
        and checks["known_answer"]["passed"]
        and all(checks["verdict_mapping"].values())
    )
    return {"passed": bool(passed), "leakage_found": bool(checks.get("leakage", {}).get("found"))}


def stop_line_reached() -> bool:
    """Return True when a fit process hit its budget or the logged hours reach the stop line."""
    if not paths.TIME_LOG_PATH.exists():
        return False
    log = pl.read_csv(paths.TIME_LOG_PATH)
    process = log.filter(pl.col("job").str.starts_with("process worker "))
    seconds = float(process["seconds"].sum()) if process.height else 0.0
    ended_at_budget = log.filter(pl.col("status") == f"failed({paths.BUDGET_EXIT_CODE})").height > 0
    return ended_at_budget or seconds >= paths.GPU_HOURS_STOP * 3600.0


def write_facts(*, part: str, facts: dict[str, Any]) -> None:
    """Write the facts file of one part atomically."""
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.SCORE_DIR / f"facts_{part}.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(facts, indent=2, default=str))
    tmp.rename(out)
    print(f"wrote {out}", flush=True)


def dev_facts(
    *, facts: dict[str, Any], stats: Contrasts, rows: pl.DataFrame, source: ArmSource
) -> None:
    """Add the development block's facts (block D, harm guard Y and Y10, autumns, seeds)."""
    arms = source.arms
    level, control = paths.DECIDING_LEVEL, paths.CONTROL_LEVEL
    y10 = tuple(m for m in paths.Y_MONTHS if m not in paths.D_MONTHS)
    facts["arm_table"] = arm_table(
        stats=stats,
        arms=arms,
        blocks={
            "D": paths.D_MONTHS,
            "Y": paths.Y_MONTHS,
            "year1": paths.YEAR1_MONTHS,
            "year2": paths.YEAR2_MONTHS,
            "Y10": y10,
        },
    )

    def block(*, months: tuple[date, ...], first: str, second: str, lv: float) -> dict[str, Any]:
        out: dict[str, Any] = {"months_scored": len(stats.pos(months=months))}
        for name, stat in (("bias", "bias"), ("mae", "abs"), ("crps", "crps")):
            out[name] = contrast_of(
                stats=stats, months=months, first=first, second=second, stat=stat, level=lv
            )
        out["inside90"] = contrast_of(
            stats=stats, months=months, first=second, second=first, stat="inside90", level=lv
        )
        return out

    facts["D"] = {
        "E0C_vs_E0": block(months=paths.D_MONTHS, first="E0", second="E0C", lv=level),
        "E0C_vs_E0B": block(months=paths.D_MONTHS, first="E0B", second="E0C", lv=control),
        "E0CB_vs_E0B": block(months=paths.D_MONTHS, first="E0B", second="E0CB", lv=control),
        "E0C_vs_A2": block(months=paths.D_MONTHS, first="A2", second="E0C", lv=control),
        "null_E0Ca_vs_E0Cb": block(months=paths.D_MONTHS, first="E0Ca", second="E0Cb", lv=level),
    }
    facts["Y"] = {
        "E0C_vs_E0": block(months=paths.Y_MONTHS, first="E0", second="E0C", lv=control),
        "E0C_vs_E0B": block(months=paths.Y_MONTHS, first="E0B", second="E0C", lv=control),
        "E0C_vs_A2": block(months=paths.Y_MONTHS, first="A2", second="E0C", lv=control),
    }

    def crps_gap(months: tuple[date, ...]) -> dict[str, Any]:
        pos = stats.pos(months=months)
        return stats.facts(
            fn=lambda a: stats.stat(a, "E0C", "crps", pos) - stats.stat(a, "E0", "crps", pos),
            level=control,
        )

    facts["harm_guard"] = {"crps_Y": crps_gap(paths.Y_MONTHS), "crps_Y10": crps_gap(y10)}
    facts["autumns"] = {}
    for label, months_y in (("year1", paths.YEAR1_MONTHS), ("year2", paths.YEAR2_MONTHS)):
        pos = stats.pos(months=months_y)
        facts["autumns"][label] = {
            "bias_contrast": stats.facts(fn=stats.diff("E0", "E0C", "bias", pos), level=control),
            "shift_S": stats.facts(
                fn=lambda a, pos=pos: (
                    stats.stat(a, "E0C", "err", pos) - stats.stat(a, "E0", "err", pos)
                ),
                level=control,
            ),
        }
    facts["per_seed"] = per_seed_readings(rows=rows, seeds=source.seeds, months=paths.D_MONTHS)
    facts["leave_one_farm_out"] = leave_one_farm_out(rows=rows, months=paths.D_MONTHS)
    facts["lead_bands"] = {
        label: lead_bands(rows=rows, arms=("E0C", "E0", "A2", "E0B"), months=months)
        for label, months in (("year1", paths.YEAR1_MONTHS), ("year2", paths.YEAR2_MONTHS))
    }
    facts["reliability_Y"] = reliability(rows=rows, source=source, months=paths.Y_MONTHS)
    facts["rho_by_autumn"] = rho_by_autumn()
    facts["climatology_mae"] = e792.climatology_mae(rows=rows, sites=pv_sites()["site"].to_list())
    facts["decision_interim"] = decide(dev=facts, confirm=None, checks=checks_state())


def confirm_facts(
    *, facts: dict[str, Any], stats: Contrasts, rows: pl.DataFrame, source: ArmSource
) -> None:
    """Add the confirmatory block's facts (block K) and the verdict."""
    arms = source.arms
    k = paths.K_MONTHS
    pos = stats.pos(months=k)
    facts["K"] = {
        "E0C_vs_E0": {
            "bias": contrast_of(
                stats=stats,
                months=k,
                first="E0",
                second="E0C",
                stat="bias",
                level=paths.CONTROL_LEVEL,
            ),
            "crps_E0C_minus_E0": stats.facts(
                fn=lambda a: stats.stat(a, "E0C", "crps", pos) - stats.stat(a, "E0", "crps", pos),
                level=paths.CONTROL_LEVEL,
            ),
        }
    }
    facts["arm_table"] = arm_table(stats=stats, arms=arms, blocks={"K": k})
    facts["lead_bands"] = lead_bands(rows=rows, arms=("E0C", "E0", "A2", "E0B"), months=k)
    dev = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
    facts["decision"] = decide(dev=dev, confirm=facts, checks=checks_state())


def run_part(*, part: str, sites: list[str], months: list[date]) -> None:
    """Score the development or the confirmatory block and write its facts file."""
    seeds = finished_seeds()
    if len(seeds) < len(paths.SEEDS) and not stop_line_reached():
        msg = (
            f"only {len(seeds)} of {len(paths.SEEDS)} seeds are finished and the stop line is open"
        )
        raise SystemExit(msg)
    source = ArmSource(seeds=seeds)
    refits = [datetime.combine(m, datetime.min.time(), tzinfo=UTC) for m in months]
    rows = e792.base_rows(refits=refits, sites=sites)
    rows = add_statistics(rows=rows, source=source, months=months)
    arms = source.arms
    print(f"rows: {rows.height:,}; seeds {seeds}; arms {arms}", flush=True)
    try:
        stats = Contrasts(rows=rows, arms=arms)
    except ValueError as error:
        if "non-empty blocks" not in str(error):
            raise
        write_facts(part=part, facts={"verdict": "inconclusive", "reason": f"{error}"})
        return
    facts: dict[str, Any] = {
        "part": part,
        "head_sha": head_sha(),
        "seeds_finished": len(seeds),
        "seeds_per_refit": seeds_per_refit(),
        "seeds_expected": len(paths.SEEDS),
        "stop_line_reached": stop_line_reached(),
        "rows": rows.height,
        "months": [f"{m:%Y-%m}" for m in months],
        "per_month": s795.per_month(stats=stats, arms=arms),
    }
    if paths.SMOKE:
        facts["arm_table"] = arm_table(stats=stats, arms=arms, blocks={"smoke": tuple(months)})
        write_facts(part=part, facts=facts)
        return
    if part == "dev":
        dev_facts(facts=facts, stats=stats, rows=rows, source=source)
    else:
        confirm_facts(facts=facts, stats=stats, rows=rows, source=source)
    write_facts(part=part, facts=facts)


def main() -> None:
    """Parse the options and score one part."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("dev", "confirm"), required=True)
    parser.add_argument("--sites", nargs="+", default=None)
    parser.add_argument("--months", nargs="+", default=None, help="Origin months, YYYY-MM.")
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
    run_part(part=args.part, sites=sites, months=months)


if __name__ == "__main__":
    paths.guarded_main(main)
