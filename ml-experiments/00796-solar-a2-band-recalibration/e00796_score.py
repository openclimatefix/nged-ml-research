r"""Score experiment 796: E0, A2, E0B, and the recalibrated arms, with the registered contrasts.

Rows, truth, and blocks are experiment 795's (`e00792_score.base_rows`). The seed-averaged tables of
E0, A2, and E0B come from `e00795_score.ArmSource`; the recalibrated arms (A2W, A2S, E0R, A2W-B, and
the seed halves of A2W) are read from `arms/`, whose stamp must match the current code.

- **Statistics.** `e00795_score.STATS` plus `inside90` (the share with q05 <= observed <= q95) and
  `below05`, all in one `e00788_decompose.Blocks` bootstrap with RNG seed 796, one set of draws for
  every arm, each draw's deviation inflated by the square root of 4/3.
- **Parts.** `--part dev` scores the 14 months of Y and writes `facts_dev.json`; `--part confirm`
  scores Y and K, refuses to run until `facts_dev.json` is committed, and writes
  `facts_confirm.json` with the verdict.

    PYTHONPATH=<folders of experiments 666, 745, 788, 791, 792, 795, and 796> \
        .venv/bin/python ml-experiments/00796-*/e00796_score.py --part dev
"""

import argparse
import json
import subprocess
from datetime import UTC, date, datetime
from typing import Any, Final

import e00666_common as common
import e00788_decompose as e788
import e00792_score as e792
import e00795_common as p795
import e00795_score as e795
import e00796_arms as arms_module
import e00796_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

KEYS: Final[list[str]] = e795.KEYS
CANDIDATES: Final[tuple[str, ...]] = ("A2W", "A2S")
MAIN_ARMS: Final[tuple[str, ...]] = ("E0", "A2", "E0B", "A2W", "A2S", "E0R", "A2WB", "A2Wa", "A2Wb")
EXTRA: Final[tuple[str, ...]] = ("inside90", "below05")
ARM_STATS: Final[tuple[tuple[str, str], ...]] = (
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
    ("below05", "below05"),
)
VERDICT_RANK: Final[tuple[str, ...]] = (
    "supported, gain",
    "supported",
    "partly supported",
    "not supported",
    "refuted",
    "invalid",
)
BLOCKS: Final[dict[str, tuple[date, ...]]] = {
    "Y": paths.Y_MONTHS,
    "Y10": paths.Y10_MONTHS,
    "D": paths.D_MONTHS,
    "K": paths.K_MONTHS,
}


def extra_statistics(*, rows: pl.DataFrame, served: pl.DataFrame) -> pl.DataFrame:
    """Return per-row `inside90`, `below05` (percent), and the 11 below-quantile indicators."""
    joined = rows.select(*KEYS, "cap_mw", "actual").join(
        served, on=KEYS, how="left", validate="1:1"
    )
    if joined["q50"].null_count():
        msg = f"an arm lacks {joined['q50'].null_count()} of the scored rows"
        raise ValueError(msg)
    y = pl.col("actual")
    below = {
        f"below_{q}": (y < pl.col(q) / pl.col("cap_mw")).cast(pl.Float64) * 100.0
        for q in common.QUANTILES
    }
    return joined.select(
        *KEYS,
        inside90=(
            (pl.col("q05") / pl.col("cap_mw") <= y) & (y <= pl.col("q95") / pl.col("cap_mw"))
        ).cast(pl.Float64)
        * 100.0,
        below05=below["below_q05"],
        **below,
    )


def add_all_statistics(
    *, rows: pl.DataFrame, source: e795.TableSet, months: list[date]
) -> tuple[pl.DataFrame, dict[str, dict[str, float]]]:
    """Join every arm's statistics onto the rows, and return the reliability shares over `months`.

    Args:
        rows: The scored rows of experiment 795's row set.
        source: The tables of every arm, by refit.
        months: The origin months to score.

    Returns:
        The rows with `<stat>_<arm>` columns including `inside90` and `below05`, and each arm's
        share of rows with the observation below each of the 11 quantiles, in percent.
    """
    rows = e795.add_statistics(rows=rows, source=source, months=months)
    reliability: dict[str, dict[str, float]] = {}
    for arm in source.arms:
        frames = [
            extra_statistics(
                rows=rows.filter(pl.col("month_start") == month),
                served=source.tables[arm][datetime.combine(month, datetime.min.time(), tzinfo=UTC)],
            )
            for month in months
        ]
        stats = pl.concat(frames)
        reliability[arm] = {
            q: float(stats[f"below_{q}"].to_numpy().mean()) for q in common.QUANTILES
        }
        rows = rows.join(
            stats.select(*KEYS, *EXTRA).rename({s: f"{s}_{arm}" for s in EXTRA}),
            on=KEYS,
            how="left",
            validate="1:1",
        )
    return rows, reliability


class Contrasts796(e795.Contrasts):
    """Experiment 795's block statistics and contrasts, with seed 796 and two more statistics."""

    def __init__(self, *, rows: pl.DataFrame, arms: tuple[str, ...]) -> None:
        """Run the bootstrap on `rows` over all the arms' statistics, with RNG seed 796."""
        e788.RNG_SEED = paths.RNG_SEED
        e788.RESAMPLES = paths.RESAMPLES
        self.columns = [f"{s}_{a}" for a in arms for s in (*e795.STATS, *EXTRA)]
        indexed = rows.with_columns(
            month_index=pl.col("month_start").replace_strict(e795.INDEX_OF, return_dtype=pl.Int64)
        )
        self.engine = e788.Blocks(rows=indexed, columns=self.columns)
        self.point = self.engine.point()
        self.draws = self.engine.resample()
        self.where = {m: i for i, m in enumerate(self.engine.months)}
        self.col = {c: j for j, c in enumerate(self.columns)}
        assert e788.RNG_SEED == paths.RNG_SEED == 796


def contrast(
    *, stats: Contrasts796, x: str, ref: str, months: tuple[date, ...], level: float, stat: str
) -> dict[str, Any]:
    """Return the facts of `stat(x) - stat(ref)` over `months`; empty when no month is scored."""
    pos = stats.pos(months=months)
    if not pos:
        return {}
    return stats.facts(fn=stats.diff(x, ref, stat, pos), level=level)


def arm_table(*, stats: Contrasts796, arms: tuple[str, ...], blocks: list[str]) -> dict[str, Any]:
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


def lead_band_shares(
    *, rows: pl.DataFrame, arms: tuple[str, ...], months: tuple[date, ...]
) -> dict:
    """Return each arm's inside90 and share above q99 by lead-day band over `months` (percent)."""
    sub = rows.filter(pl.col("month_start").is_in(list(months))).with_columns(
        band=arms_module.lead_band(lead_minutes=(pl.col("lead_hours") * 60).round().cast(pl.Int64))
    )
    return {
        arm: {
            int(r["band"]): {"inside90": float(r["i"]), "above99": float(r["a"])}
            for r in sub.group_by("band")
            .agg(i=pl.col(f"inside90_{arm}").mean(), a=pl.col(f"above99_{arm}").mean())
            .sort("band")
            .to_dicts()
        }
        for arm in arms
    }


def median_checks(*, source: e795.TableSet, months: list[date]) -> dict[str, float]:
    """Return the largest |q50(x) - q50(A2)| over all rows of each arm that keeps A2's median.

    Also asserts that every table's rows come from the init times of its own refit month.
    """
    out: dict[str, float] = {}
    for arm in (*CANDIDATES, "A2Wa", "A2Wb"):
        worst = 0.0
        for month in months:
            refit = datetime.combine(month, datetime.min.time(), tzinfo=UTC)
            if refit not in source.tables[arm]:
                continue
            table = source.tables[arm][refit]
            end = datetime.combine(
                p795.month_add(start=month, months=1), datetime.min.time(), tzinfo=UTC
            )
            inside = table.select(
                ((pl.col("init_time") >= refit) & (pl.col("init_time") < end)).all()
            ).item()
            assert inside, f"{arm} {month:%Y-%m}: a row has an init time outside its refit month"
            if arm in ("A2Wa", "A2Wb"):
                continue
            base = source.tables["A2"][refit]
            both = table.select(*KEYS, "q50").join(
                base.select(*KEYS, a="q50"), on=KEYS, how="inner", validate="1:1"
            )
            assert both.height == table.height == base.height
            worst = max(worst, float(np.abs((both["q50"] - both["a"]).to_numpy()).max()))
        out[arm] = worst
    return out


def factor_summary() -> dict[str, Any]:
    """Return the window rows of 2025-09 and the shares of factors at the grid edges."""
    out: dict[str, Any] = {}
    for name in ("A2S", "E0R"):
        table = pl.read_parquet(paths.ARM_DIR / f"factors_{name}.parquet")
        first = table.filter(
            pl.col("init_day").is_between(
                (date(2025, 9, 1) - date(1970, 1, 1)).days,
                (date(2025, 9, 30) - date(1970, 1, 1)).days,
            )
        )
        out[name] = {
            "window_rows_2025_09_by_band": {
                int(r["band"]): float(r["rows"])
                for r in first.group_by("band")
                .agg(rows=pl.col("window_rows").mean())
                .sort("band")
                .to_dicts()
            },
            "share_at_0.50": float(
                table.select(
                    ((pl.col("s_lo") == paths.GRID[0]) | (pl.col("s_hi") == paths.GRID[0])).mean()
                ).item()
            ),
            "share_at_4.00": float(
                table.select(
                    ((pl.col("s_lo") == paths.GRID[-1]) | (pl.col("s_hi") == paths.GRID[-1])).mean()
                ).item()
            ),
            "share_factor_1_from_row_floor": float(
                table.select((pl.col("window_rows") < paths.MIN_WINDOW_ROWS).mean()).item()
            ),
        }
    return out


def known_answer(*, table: dict[str, Any]) -> dict[str, Any]:
    """Compare B, MAE, and CRPS of E0, A2, and E0B over D and Y with experiment 795's facts."""
    reference = json.loads(paths.FACTS_795_DEV.read_text())["arm_table"]
    out: dict[str, Any] = {}
    for arm in ("E0", "A2", "E0B"):
        for block in ("D", "Y"):
            for label in ("B", "MAE", "CRPS"):
                ours = table[arm][block][label]["point"]
                theirs = reference[arm][block][label]["point"]
                out[f"{arm}_{block}_{label}"] = {
                    "ours": ours,
                    "795": theirs,
                    "passed": abs(ours - theirs) <= paths.KNOWN_ANSWER_TOLERANCE,
                }
    return out


def equalities(*, table: dict[str, Any]) -> dict[str, Any]:
    """Return whether B and MAE of A2W and A2S equal A2's over each scored block."""
    out: dict[str, Any] = {}
    for arm in CANDIDATES:
        for block, entry in table[arm].items():
            for label in ("B", "MAE"):
                gap = abs(entry[label]["point"] - table["A2"][block][label]["point"])
                out[f"{arm}_{block}_{label}"] = {
                    "gap": gap,
                    "passed": gap <= paths.EQUALITY_TOLERANCE,
                }
    return out


def candidate_verdict(
    *, x: str, dev: dict[str, Any], confirm: dict[str, Any] | None, invalid: bool
) -> dict[str, Any]:
    """Apply the registered verdict mapping to one candidate; `confirm` None gives the interim."""
    if invalid:
        return {"verdict": "invalid", "failed": ["a look-ahead or median check failed"]}
    margin = paths.MARGIN_POINTS
    deciding = dev["H"][x]["Y"]
    point, (low, high) = deciding["point"], deciding["interval"]
    inside = dev["arm_table"][x]["Y"]["inside90"]["point"]
    above = dev["arm_table"][x]["Y"]["share_above_q99"]["point"]
    conditions = {
        "H_D_at_most_margin": dev["H"][x]["D"]["point"] <= margin,
        "inside90_85_to_95": paths.INSIDE90_RANGE[0] <= inside <= paths.INSIDE90_RANGE[1],
        "above_q99_at_most_2.5": above <= paths.ABOVE99_MAX,
    }
    failed = [name for name, ok in conditions.items() if not ok]
    if high < 0.0 and not failed:
        verdict = "supported, gain"
    elif high < margin and not failed:
        verdict = "supported"
    elif point < margin:
        verdict = "partly supported"
        if high >= margin:
            failed = ["interval_upper_bound_not_below_margin", *failed]
    elif low <= margin:
        verdict = "not supported"
    else:
        verdict = "refuted"
    if confirm is not None and verdict.startswith("supported"):
        k = confirm["H"][x]["K"]
        if k["interval"][0] > margin:
            verdict = "partly supported"
            failed = ["the bands do not carry to November 2026 (K)"]
    return {
        "verdict": verdict,
        "failed": failed,
        "H_Y_point": point,
        "H_Y_interval": [low, high],
        "conditions": conditions,
    }


def decide(
    *,
    dev: dict[str, Any],
    confirm: dict[str, Any] | None,
    checks_ok: bool,
    invalid: dict[str, bool],
) -> dict[str, Any]:
    """Return the verdict of each candidate and the experiment's (the better of the two)."""
    if not checks_ok:
        return {"verdict": "inconclusive", "reason": "a shared control failed"}
    each = {
        x: candidate_verdict(x=x, dev=dev, confirm=confirm, invalid=invalid[x]) for x in CANDIDATES
    }
    best = min(
        CANDIDATES,
        key=lambda x: (VERDICT_RANK.index(each[x]["verdict"]), each[x].get("H_Y_point", 9e9)),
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


def checks_pass() -> bool:
    """Return True when every control recorded in `checks.json` passed."""
    if not paths.CHECKS_PATH.exists():
        return False
    checks = json.loads(paths.CHECKS_PATH.read_text())
    needed = ("look_ahead", "synthetic_known_answer", "verdict_mapping", "band_swap_known_answer")
    return all(k in checks and checks[k]["passed"] for k in needed)


def h_facts(*, stats: Contrasts796, part: str) -> dict[str, Any]:
    """Return the deciding and supporting contrasts of each candidate."""
    out: dict[str, Any] = {}
    for x in CANDIDATES:
        out[x] = {
            "Y": contrast(
                stats=stats,
                x=x,
                ref="E0",
                months=paths.Y_MONTHS,
                level=paths.DECIDING_LEVEL,
                stat="crps",
            ),
        }
        for name in ("Y10", "D", "K"):
            out[x][name] = contrast(
                stats=stats,
                x=x,
                ref="E0",
                months=BLOCKS[name],
                level=paths.CONTROL_LEVEL,
                stat="crps",
            )
        for ref in ("E0B", "A2"):
            out[x][f"Y_vs_{ref}"] = contrast(
                stats=stats,
                x=x,
                ref=ref,
                months=paths.Y_MONTHS,
                level=paths.CONTROL_LEVEL,
                stat="crps",
            )
    return out


def run_part(*, part: str, sites: list[str], months: list[date]) -> None:
    """Score the development or the confirmatory block and write its facts file."""
    seeds = e795.finished_seeds(families=("E0", "A2"))
    source = e795.ArmSource(seeds=seeds, with_e0s=False)
    for arm in ("A2W", "A2S", "E0R", "A2WB", "A2Wa", "A2Wb"):
        source.tables[arm] = {
            r: arms_module.load_arm(arm=arm, refit=r)
            for r in p795.REFITS
            if arm in ("A2W", "A2S", "E0R", "A2WB") or r.date() in e795.INDEX_OF
        }
    source.arms = tuple(a for a in MAIN_ARMS if a in source.tables)
    refits = [datetime.combine(m, datetime.min.time(), tzinfo=UTC) for m in months]
    rows = e792.base_rows(refits=refits, sites=sites)
    rows, reliability = add_all_statistics(rows=rows, source=source, months=months)
    arms = source.arms
    print(f"rows: {rows.height:,}; seeds {seeds}; arms {arms}", flush=True)
    try:
        stats = Contrasts796(rows=rows, arms=arms)
    except ValueError as error:
        if "non-empty blocks" not in str(error):
            raise
        write_facts(part=part, facts={"verdict": "inconclusive", "reason": f"{error}"})
        return
    medians = median_checks(source=source, months=months)
    facts: dict[str, Any] = {
        "part": part,
        "head_sha": head_sha(),
        "rng_seed": paths.RNG_SEED,
        "seeds_finished": len(seeds),
        "rows": rows.height,
        "months": [f"{m:%Y-%m}" for m in months],
        "per_month": e795.per_month(stats=stats, arms=arms),
        "median_max_abs_difference_mw": medians,
    }
    if paths.SMOKE:
        facts["arm_table"] = arm_table(stats=stats, arms=arms, blocks=[])
        facts["smoke_crps_all_months"] = {
            arm: float(
                np.mean([stats.point[i, stats.col[f"crps_{arm}"]] for i in range(len(stats.where))])
            )
            for arm in arms
        }
        write_facts(part=part, facts=facts)
        return
    block_names = ["Y", "Y10", "D"] if part == "dev" else ["K"]
    facts["arm_table"] = arm_table(stats=stats, arms=arms, blocks=block_names)
    facts["H"] = h_facts(stats=stats, part=part)
    facts["equalities"] = equalities(table=facts["arm_table"])
    invalid = {
        x: medians[x] > paths.EQUALITY_TOLERANCE
        or not all(v["passed"] for k, v in facts["equalities"].items() if k.startswith(x))
        for x in CANDIDATES
    }
    if part == "dev":
        facts["known_answer"] = known_answer(table=facts["arm_table"])
        facts["factor_summary"] = factor_summary()
        facts["reliability_Y"] = reliability
        facts["lead_band_shares"] = {
            "D": lead_band_shares(rows=rows, arms=arms, months=paths.D_MONTHS),
            "Y10": lead_band_shares(rows=rows, arms=arms, months=paths.Y10_MONTHS),
        }
        facts["null_A2Wa_vs_A2Wb"] = contrast(
            stats=stats,
            x="A2Wa",
            ref="A2Wb",
            months=paths.Y_MONTHS,
            level=paths.CONTROL_LEVEL,
            stat="crps",
        )
        facts["machinery"] = {
            "E0R_minus_E0": contrast(
                stats=stats,
                x="E0R",
                ref="E0",
                months=paths.Y_MONTHS,
                level=paths.CONTROL_LEVEL,
                stat="crps",
            ),
            "A2S_minus_A2": contrast(
                stats=stats,
                x="A2S",
                ref="A2",
                months=paths.Y_MONTHS,
                level=paths.CONTROL_LEVEL,
                stat="crps",
            ),
            "A2WB_minus_E0": contrast(
                stats=stats,
                x="A2WB",
                ref="E0",
                months=paths.Y_MONTHS,
                level=paths.CONTROL_LEVEL,
                stat="crps",
            ),
        }
        all_known = all(v["passed"] for v in facts["known_answer"].values())
        facts["decision_interim"] = decide(
            dev=facts, confirm=None, checks_ok=checks_pass() and all_known, invalid=invalid
        )
    else:
        dev = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
        facts["lead_band_shares_K"] = lead_band_shares(rows=rows, arms=arms, months=paths.K_MONTHS)
        all_known = all(v["passed"] for v in dev["known_answer"].values())
        facts["decision"] = decide(
            dev=dev, confirm=facts, checks_ok=checks_pass() and all_known, invalid=invalid
        )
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
