"""Score experiment 805: E0, E0B, the combiners, and the registered contrasts and verdict.

Rows, truth, blocks, statistics, and the month-block bootstrap are experiment 795's (with
experiment 796's two extra statistics, `inside90` and `below05`), imported unchanged, and the
bootstrap runs with RNG seed 805. Every contrast is the comparison arm minus L, so a positive value
favours L, for CRPS and for the bias statistic B alike.

- **Parts.** `--part dev` scores the 14 months of Y and writes `facts_dev.json`. `--part confirm`
  scores Y and K, refuses to run until `facts_dev.json` is committed, runs once, and writes
  `facts_confirm.json` with the verdict.
- **Arms.** E0 and E0B come from experiment 795's stored tables (E0B built by experiment 795's own
  `trailing_ratios`); L, Lbias, Lnocal, and Llate are this experiment's tables in `arms/`; E0R is
  experiment 796's stored table (a reference row that decides nothing).

    PYTHONPATH=<folders of experiments 666, 742, 744, 745, 782, 788, 791, 792, 795, 796, and 805> \
        .venv/bin/python ml-experiments/00805-*/e00805_score.py --part dev|confirm
"""

import argparse
import json
import subprocess
from datetime import date, datetime
from pathlib import Path
from typing import Any, Final

import e00788_decompose as e788
import e00792_score as e792
import e00795_common as p795
import e00795_score as e795
import e00796_score as e796
import e00805_common as paths
import polars as pl
from studies.pv_dataset import pv_sites
from studies.sources import ML_EXPERIMENTS_DATA_DIR

KEYS: Final[list[str]] = e795.KEYS
E0R_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00796-solar-a2-band-recalibration" / "arms" / "E0R"
)
ARMS: Final[tuple[str, ...]] = ("E0", "E0B", "L", "Lbias", "Lnocal", "Llate", "E0R")
LATE_MONTHS: Final[tuple[date, ...]] = tuple(
    m for m in paths.Y_MONTHS if m >= paths.LATE_FOLDS_FROM
)
BLOCKS: Final[dict[str, tuple[date, ...]]] = {
    "Y": paths.Y_MONTHS,
    "Y10": paths.Y10_MONTHS,
    "D": paths.D_MONTHS,
    "K": paths.K_MONTHS,
    "smoke": (paths.SMOKE_FOLD,),
}
ARM_STATS: Final[tuple[tuple[str, str], ...]] = (*e796.ARM_STATS, ("median_minus_mean", "gap"))
TABLE_ARMS: Final[tuple[str, ...]] = ("L", "Lbias", "Lnocal", "Llate")


class Contrasts805(e795.Contrasts):
    """Experiment 795's block statistics and contrasts with seed 805 and two more statistics."""

    def __init__(self, *, rows: pl.DataFrame, arms: tuple[str, ...]) -> None:
        """Run the bootstrap on `rows` over all the arms' statistics, with RNG seed 805."""
        e788.RNG_SEED = paths.RNG_SEED
        e788.RESAMPLES = paths.RESAMPLES
        self.columns = [f"{s}_{a}" for a in arms for s in (*e795.STATS, *e796.EXTRA)]
        indexed = rows.with_columns(
            month_index=pl.col("month_start").replace_strict(e795.INDEX_OF, return_dtype=pl.Int64)
        )
        self.engine = e788.Blocks(rows=indexed, columns=self.columns)
        self.point = self.engine.point()
        self.draws = self.engine.resample()
        self.where = {m: i for i, m in enumerate(self.engine.months)}
        self.col = {c: j for j, c in enumerate(self.columns)}
        assert e788.RNG_SEED == paths.RNG_SEED == 805


def gain(entry: dict[str, Any]) -> bool:
    """Return True when the inflated interval of a contrast lies wholly above zero (favours L)."""
    return entry["interval"][0] > 0.0


def loss(entry: dict[str, Any]) -> bool:
    """Return True when the inflated interval of a contrast lies wholly below zero (L is worse)."""
    return entry["interval"][1] < 0.0


def non_inferior(entry: dict[str, Any]) -> bool:
    """Return True when the lower bound of (comparison minus L) is above minus the margin."""
    return entry["interval"][0] > -paths.MARGIN_POINTS


def tables_of(*, months: list[date]) -> dict[str, dict[datetime, pl.DataFrame]]:
    """Return every arm's served table by refit month for the scored months."""
    seeds = list(paths.SEEDS_795)
    e0 = {r: e795.served(family="E0", refit=r, seeds=seeds) for r in p795.REFITS}
    ratios = e795.trailing_ratios(tables=list(e0.values()))
    refits = [paths.month_start(month=m) for m in months]
    tables: dict[str, dict[datetime, pl.DataFrame]] = {
        "E0": {r: e0[r] for r in refits},
        "E0B": {r: e795.corrected(table=e0[r], ratios=ratios) for r in refits},
    }
    for arm in TABLE_ARMS:
        tables[arm] = {
            r: pl.read_parquet(paths.ARM_DIR / arm / f"refit={r:%Y-%m-%d}.parquet") for r in refits
        }
    tables["E0R"] = {
        r: pl.read_parquet(E0R_DIR / f"refit={r:%Y-%m-%d}.parquet").select(
            *KEYS, "new_mw", "mean_mw", *e795.common.QUANTILES
        )
        for r in refits
    }
    return tables


def contrast(
    *, stats: Contrasts805, other: str, months: tuple[date, ...], level: float, stat: str
) -> dict[str, Any]:
    """Return the facts of `stat(other) - stat(L)` over `months`; empty when none is scored."""
    pos = stats.pos(months=months)
    if not pos:
        return {}
    return stats.facts(fn=stats.diff(other, "L", stat, pos), level=level)


def deciding(*, stats: Contrasts805) -> dict[str, Any]:
    """Return the four deciding contrasts at the deciding level (comparison minus L)."""
    level = paths.DECIDING_LEVEL
    return {
        "crps_E0_minus_L_Y": contrast(
            stats=stats, other="E0", months=paths.Y_MONTHS, level=level, stat="crps"
        ),
        "crps_E0B_minus_L_Y": contrast(
            stats=stats, other="E0B", months=paths.Y_MONTHS, level=level, stat="crps"
        ),
        "bias_E0_minus_L_D": contrast(
            stats=stats, other="E0", months=paths.D_MONTHS, level=level, stat="bias"
        ),
        "bias_E0B_minus_L_D": contrast(
            stats=stats, other="E0B", months=paths.D_MONTHS, level=level, stat="bias"
        ),
    }


def descriptive(*, stats: Contrasts805) -> dict[str, Any]:
    """Return the 95% contrasts that decide nothing, except the calendar control."""
    level = paths.CONTROL_LEVEL
    out: dict[str, Any] = {}
    for name, months in BLOCKS.items():
        for other in ("E0", "E0B", "Lbias", "Lnocal"):
            out[f"{other}_minus_L_{name}"] = {
                stat: contrast(stats=stats, other=other, months=months, level=level, stat=stat)
                for stat in ("crps", "abs", "bias", "inside90", "above99")
            }
    out["Llate_minus_L_late_months"] = {
        stat: contrast(stats=stats, other="Llate", months=LATE_MONTHS, level=level, stat=stat)
        for stat in ("crps", "abs", "bias")
    }
    return out


def decide(*, dev: dict[str, Any], confirm: dict[str, Any] | None, checks_ok: bool) -> dict:
    """Apply the registered verdict mapping (first match) and name every failed condition.

    Args:
        dev: The development facts (`deciding`, `descriptive`, and `arm_table`).
        confirm: The confirmatory facts (`deciding_K` and `arm_table`), or None before K is scored.
        checks_ok: Whether every control passed.

    Returns:
        The verdict, the branch that fired, and the boolean value of every condition.
    """
    d = dev["deciding"]
    c0, c0b = d["crps_E0_minus_L_Y"], d["crps_E0B_minus_L_Y"]
    b0, b0b = d["bias_E0_minus_L_D"], d["bias_E0B_minus_L_D"]
    table = dev["arm_table"]["L"]["Y"]
    k = (confirm or {}).get("deciding_K", {})
    k_ok = bool(k) and (
        k["crps_E0_minus_L"]["point"] > 0
        and k["crps_E0B_minus_L"]["point"] > 0
        and k["bias_E0_minus_L"]["point"] > 0
        and not loss(k["bias_E0B_minus_L"])
    )
    calendar = dev["descriptive"]["Lnocal_minus_L_Y"]["crps"]
    calendar_bias = dev["descriptive"]["Lnocal_minus_L_D"]["bias"]
    capped = (bool(calendar) and calendar["point"] > paths.CALENDAR_CAP_POINTS) or (
        bool(calendar_bias) and calendar_bias["point"] > paths.CALENDAR_CAP_BIAS_POINTS
    )
    lo, hi = paths.INSIDE90_RANGE
    calibrated = (
        lo <= table["inside90"]["point"] <= hi
        and table["share_above_q99"]["point"] <= paths.ABOVE99_MAX
    )
    conditions = {
        "crps_gain_vs_E0": gain(c0),
        "crps_gain_vs_E0_at_least_bar": c0["point"] >= paths.CRPS_BAR_POINTS,
        "crps_gain_vs_E0B": gain(c0b),
        "crps_non_inferior_vs_E0": non_inferior(c0),
        "crps_loss_vs_E0": loss(c0),
        "crps_loss_vs_E0B": loss(c0b),
        "bias_gain_vs_E0": gain(b0),
        "bias_gain_vs_E0_at_least_bar": b0["point"] >= paths.BIAS_BAR_POINTS,
        "bias_vs_E0B_point_non_negative": b0b["point"] >= 0.0,
        "bias_vs_E0B_not_a_loss": not loss(b0b),
        "K_conditions": k_ok,
        "calibrated": calibrated,
        "calendar_cap": capped,
    }
    bias_ok = (
        conditions["bias_gain_vs_E0"]
        and conditions["bias_gain_vs_E0_at_least_bar"]
        and conditions["bias_vs_E0B_point_non_negative"]
        and conditions["bias_vs_E0B_not_a_loss"]
    )
    supporting = bias_ok and k_ok and calibrated and not capped
    if not checks_ok:
        verdict, branch = "inconclusive", "b"
    elif conditions["crps_loss_vs_E0"]:
        verdict, branch = "refuted", "c"
    elif (
        supporting
        and conditions["crps_gain_vs_E0"]
        and conditions["crps_gain_vs_E0_at_least_bar"]
        and conditions["crps_gain_vs_E0B"]
    ):
        verdict, branch = "supported", "d"
    elif supporting and conditions["crps_gain_vs_E0"] and conditions["crps_gain_vs_E0B"]:
        verdict, branch = "small gain", "e"
    elif (
        conditions["crps_non_inferior_vs_E0"]
        and (conditions["bias_gain_vs_E0"] or conditions["crps_gain_vs_E0"])
        and not conditions["crps_loss_vs_E0B"]
    ):
        verdict, branch = "partly supported", "f"
    else:
        verdict, branch = "not supported", "g"
    wanted = (
        "crps_gain_vs_E0",
        "crps_gain_vs_E0_at_least_bar",
        "crps_gain_vs_E0B",
        "crps_non_inferior_vs_E0",
        "bias_gain_vs_E0",
        "bias_gain_vs_E0_at_least_bar",
        "bias_vs_E0B_point_non_negative",
        "bias_vs_E0B_not_a_loss",
        "K_conditions",
        "calibrated",
    )
    unwanted = ("crps_loss_vs_E0", "crps_loss_vs_E0B", "calendar_cap")
    failed = [name for name in wanted if not conditions[name]] + [
        name for name in unwanted if conditions[name]
    ]
    return {
        "verdict": verdict,
        "branch": branch,
        "conditions": conditions,
        "failed_conditions": failed,
        "interim": confirm is None,
    }


def head_sha() -> str:
    """Return the repository's current commit."""
    return subprocess.run(
        ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, cwd=paths.CODE_DIR
    ).stdout.strip()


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
    return tracked.returncode == 0


def checks_pass() -> bool:
    """Return True when every control recorded in `checks.json` passed."""
    if not paths.CHECKS_PATH.exists():
        return False
    checks = json.loads(paths.CHECKS_PATH.read_text())
    needed = (
        "look_ahead",
        "brute_force",
        "known_answer_e0b",
        "all_zero",
        "reused_fit",
        "signs",
        "train_mask",
        "reproduction",
    )
    return all(k in checks and checks[k].get("passed") is True for k in needed)


REPRODUCTION_TOLERANCE: Final[float] = 0.001
REPRODUCED: Final[tuple[str, ...]] = ("B", "MAE", "CRPS")


def reproduction(*, table: dict[str, Any], blocks: tuple[str, ...], part: str) -> dict[str, Any]:
    """Return the check that E0 and E0B reproduce experiment 795's published numbers.

    Args:
        table: This scorer's arm table (`arm_table` output).
        blocks: The blocks to compare (`Y` and `D` for development, `K` for confirmation).
        part: `dev` or `confirm`, naming the facts file of experiment 795 to read.

    Returns:
        The result with every difference in points of capacity; it passes when all are within
        0.001 points.
    """
    theirs = json.loads((p795.SCORE_DIR / f"facts_{part}.json").read_text())["arm_table"]
    worst = 0.0
    differences: dict[str, float] = {}
    for arm in ("E0", "E0B"):
        for block in blocks:
            for label in REPRODUCED:
                gap = abs(table[arm][block][label]["point"] - theirs[arm][block][label]["point"])
                differences[f"{arm}_{block}_{label}"] = gap
                worst = max(worst, gap)
    return {
        "passed": worst <= REPRODUCTION_TOLERANCE,
        "max_abs_difference": worst,
        "by_number": differences,
    }


def record_check(*, name: str, content: dict[str, Any]) -> None:
    """Merge one check's result into `checks.json`, keeping the others."""
    checks = json.loads(paths.CHECKS_PATH.read_text()) if paths.CHECKS_PATH.exists() else {}
    checks[name] = {**content, "passed": bool(content["passed"])}
    paths.CHECKS_PATH.parent.mkdir(parents=True, exist_ok=True)
    paths.CHECKS_PATH.write_text(json.dumps(checks, indent=2, default=str))


def write_facts(*, part: str, facts: dict[str, Any]) -> None:
    """Write the facts file of one part atomically."""
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.SCORE_DIR / f"facts_{part}.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(facts, indent=2, default=str))
    tmp.rename(out)
    print(f"wrote {out}", flush=True)


def run_part(*, part: str, months: list[date]) -> None:
    """Score the development or the confirmatory block and write its facts file."""
    sites = pv_sites()["site"].to_list()
    tables = tables_of(months=months)
    source = e795.TableSet(tables=tables)
    rows = e792.base_rows(refits=[paths.month_start(month=m) for m in months], sites=sites)
    rows, reliability = e796.add_all_statistics(rows=rows, source=source, months=months)
    stats = Contrasts805(rows=rows, arms=source.arms)
    facts: dict[str, Any] = {
        "part": part,
        "head_sha": head_sha(),
        "rows": rows.height,
        "months": [f"{m:%Y-%m}" for m in months],
        "arms": list(source.arms),
        "per_month": e795.per_month(stats=stats, arms=source.arms),
        "reliability": reliability,
    }
    if paths.SMOKE:
        facts["arm_table"] = arm_table(stats=stats, arms=source.arms, blocks=["smoke"])
        write_facts(part=part, facts=facts)
        return
    if part == "dev":
        facts["arm_table"] = arm_table(stats=stats, arms=source.arms, blocks=["Y", "Y10", "D"])
        facts["reproduction"] = reproduction(
            table=facts["arm_table"], blocks=("Y", "D"), part="dev"
        )
        record_check(name="reproduction", content=facts["reproduction"])
        facts["deciding"] = deciding(stats=stats)
        facts["descriptive"] = descriptive(stats=stats)
        facts["lead_band_shares"] = e796.lead_band_shares(
            rows=rows, arms=("E0", "E0B", "L"), months=paths.Y_MONTHS
        )
        facts["climatology_mae"] = e792.climatology_mae(rows=rows, sites=sites)
        facts["decision"] = decide(dev=facts, confirm=None, checks_ok=checks_pass())
    else:
        dev = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
        k = paths.K_MONTHS
        facts["arm_table"] = arm_table(stats=stats, arms=source.arms, blocks=["K"])
        facts["reproduction_K"] = reproduction(
            table=facts["arm_table"], blocks=("K",), part="confirm"
        )
        facts["deciding_K"] = {
            key: contrast(stats=stats, other=other, months=k, level=paths.DECIDING_LEVEL, stat=stat)
            for key, other, stat in (
                ("crps_E0_minus_L", "E0", "crps"),
                ("crps_E0B_minus_L", "E0B", "crps"),
                ("bias_E0_minus_L", "E0", "bias"),
                ("bias_E0B_minus_L", "E0B", "bias"),
            )
        }
        facts["decision"] = decide(
            dev=dev,
            confirm=facts,
            checks_ok=checks_pass() and facts["reproduction_K"]["passed"],
        )
    write_facts(part=part, facts=facts)


def arm_table(*, stats: Contrasts805, arms: tuple[str, ...], blocks: list[str]) -> dict[str, Any]:
    """Return each arm's statistics over each block, with 95% intervals."""
    out: dict[str, Any] = {}
    for arm in arms:
        out[arm] = {}
        for name in blocks:
            pos = stats.pos(months=BLOCKS[name])
            if not pos:
                continue
            out[arm][name] = {
                label: stats.facts(
                    fn=lambda a, arm=arm, stat=stat, pos=pos: stats.stat(a, arm, stat, pos),
                    level=paths.CONTROL_LEVEL,
                )
                for label, stat in ARM_STATS
            }
    return out


def main() -> None:
    """Parse the options and score one part."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("dev", "confirm"), required=True)
    args = parser.parse_args()
    if args.part == "confirm":
        if (paths.SCORE_DIR / "facts_confirm.json").exists() and not paths.SMOKE:
            msg = "the confirmatory block is scored once and facts_confirm.json exists"
            raise SystemExit(msg)
        if not facts_dev_committed():
            msg = "the confirmatory block is scored once facts_dev.json is committed"
            raise SystemExit(msg)
        months = [*paths.Y_MONTHS, *paths.K_MONTHS]
    elif paths.SMOKE:
        months = [paths.SMOKE_FOLD]
    else:
        months = list(paths.Y_MONTHS)
    run_part(part=args.part, months=months)


if __name__ == "__main__":
    paths.guarded_main(main)
