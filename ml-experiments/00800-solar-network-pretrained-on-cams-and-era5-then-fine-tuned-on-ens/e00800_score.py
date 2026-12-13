r"""Score experiment 800: arms F, FB, E0F, E0FB, M, MB, MF, and MFB, with the registered contrasts.

Rows, statistics, and the corrected arms are experiment 795's (`e00795_score`, imported and not
copied): the daylight half-hours (sun at least 5 degrees up) of the six farms on 00 UTC runs, at
refit age 0, for origin months 2025-09 to 2026-11. Each fitted arm's quantiles are the mean over its
finished seeds, sorted. The error is `100 * (q50 / capacity - observed / capacity)` in points of the
stored effective capacity, positive when the median is too high.

- **Arms.** F, E0F, M, and MF are this experiment's fits (`fits/<family>/`). E0 and A2 are
  experiment 795's stored fits (read only), averaged over the same seeds. FB, E0FB, MB, MFB, E0B,
  and A2B are the trailing 28-day correction of the arm named without `B` (experiment 795's
  `trailing_ratios` and `corrected`). Fa and Fb are the seed halves of F (seeds 310 to 314 and
  315 to 319), the seed-split null.
- **Sign convention.** Every contrast is written comparator minus subject, so a positive value
  favours the subject on bias B, MAE of the median, and CRPS. The signed error difference is written
  subject minus comparator and decides nothing.
- **Statistics.** `e00788_decompose.Blocks` resamples the four origin blocks of each month with one
  set of draws for every arm, seed 800; each interval inflates every draw's deviation from the
  point estimate by the square root of 4/3 and prints the uninflated interval beside it. Deciding
  contrasts (C1 bias E0 minus F on D, C2 CRPS A2 minus F on Y, C8 bias E0B minus F on D) are at
  97.5%, and reference contrasts at 95%. The draws of the first 14 months do not depend on whether
  month 15 is included, so `--part confirm` reproduces the development draws.
- **Parts and groups.** `--group first` covers F, FB, E0F, and E0FB (phases 4 and 5) and decides
  the verdict; `--group second` covers M, MB, MF, and MFB (phase 7) and reports reference
  contrasts only.
  `--part dev` scores origin months 2025-09 to 2026-10 and writes `facts_dev.json` (second group:
  `facts_dev_second.json`); `--part confirm` scores 2026-11 once, refuses to run until the matching
  `facts_dev` file is committed, and writes `facts_confirm.json` (the first group's carries the
  verdict). `--part power-check` writes `scores/facts_power_check.json` with the registered
  detectable bar h.

Every facts file records `code`, the fingerprint of this folder's `*.py` files; `--part confirm`
refuses to run when `facts_dev` came from other code, and the scorer refuses a fit table whose
history records another `fit_code` than the current fit files. With `E00800_STANDIN=1` (and
`E00800_DATA_DIR` set to a scratch folder) the scorer links experiment 795's stored tables in as
stand-ins for the fitted families and runs the whole deciding path, so that a dry run exercises it
on real tables before any fit; its facts files are marked `standin`.

    PYTHONPATH=<folders of experiments 666, 745, 788, 791, 792, 795, and 800> \
        .venv/bin/python ml-experiments/00800-*/e00800_score.py --part dev --group first
"""

import argparse
import json
import os
import subprocess
from datetime import UTC, date, datetime
from pathlib import Path
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00745_common as p745
import e00788_decompose as e788
import e00792_score as e792
import e00795_score as s795
import e00800_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={
        e788: ("Blocks", "observed_power", "RNG_SEED", "RESAMPLES"),
        e792: ("arm_statistics", "base_rows", "climatology_mae"),
        s795: (
            "Contrasts",
            "TableSet",
            "served",
            "trailing_ratios",
            "corrected",
            "add_statistics",
            "block_contrasts",
            "arm_table",
            "per_month",
            "lead_bands",
            "gain",
            "loss",
            "mean_of",
            "head_sha",
            "KEYS",
            "STATS",
            "INDEX_OF",
            "finished_seeds",
        ),
        common: ("QUANTILES",),
        p745: ("stamp_path", "write_stamp"),
    }
)

KEYS: Final[list[str]] = s795.KEYS
INDEX_OF: Final[dict[date, int]] = s795.INDEX_OF
Array = np.ndarray
Facts = dict[str, Any]

BLOCKS_97: Final[dict[str, tuple[date, ...]]] = {
    "D": paths.D_MONTHS,
    "Y": paths.Y_MONTHS,
    "Y_outside_D": paths.Y_OUTSIDE_D_MONTHS,
}
BLOCKS_95: Final[dict[str, tuple[date, ...]]] = {"D": paths.D_MONTHS, "Y": paths.Y_MONTHS}
BLOCKS_K: Final[dict[str, tuple[date, ...]]] = {"K": paths.K_MONTHS}
type Pair = tuple[str, str]
"""A contrast's (comparator, subject): the contrast is the comparator minus the subject."""
DECIDING_PAIRS: Final[tuple[Pair, ...]] = (("E0", "F"), ("A2", "F"), ("E0B", "F"))
"""Pairs read at 97.5%: C1 (E0 minus F, bias, D), C2 (A2 minus F, CRPS, Y), C8 (E0B minus F)."""
REFERENCE_PAIRS_FIRST: Final[tuple[Pair, ...]] = (
    ("E0", "F"),
    ("A2B", "FB"),
    ("E0B", "FB"),
    ("F", "FB"),
    ("E0F", "F"),
    ("E0FB", "FB"),
)
REFERENCE_PAIRS_SECOND: Final[tuple[Pair, ...]] = (
    ("F", "MF"),
    ("E0", "M"),
    ("E0", "MF"),
    ("A2", "MF"),
    ("E0B", "MB"),
    ("E0B", "MFB"),
    ("M", "MF"),
    ("MB", "MFB"),
    ("FB", "MFB"),
    ("E0F", "MF"),
)
AUTUMN_PAIRS_FIRST: Final[tuple[Pair, ...]] = (("E0", "F"), ("A2", "F"))
AUTUMN_PAIRS_SECOND: Final[tuple[Pair, ...]] = (("E0", "M"), ("E0", "MF"))
GROUP_FAMILIES: Final[dict[str, tuple[str, ...]]] = {
    "first": ("F", "E0F"),
    "second": ("F", "E0F", "M", "MF"),
}
"""The fitted families each group reads (the second group needs the first group's tables too)."""
SUFFIX: Final[dict[str, str]] = {"first": "", "second": "_second"}
NOT_FOR_PRODUCTION: Final[str] = "not-for-production"
SECOND_STAGE_SENTENCE: Final[str] = (
    "the gain over E0 comes from the second training stage, not from the pre-training"
)
TRAILING_CORRECTION_SENTENCE: Final[str] = "a trailing bias correction of E0 gets as much"


def pair_name(*, pair: Pair) -> str:
    """Return the key of a contrast, `<comparator>_vs_<subject>`."""
    return f"{pair[0]}_vs_{pair[1]}"


def served_arm(*, family: str, refit: datetime, seeds: list[int]) -> pl.DataFrame:
    """Return the seed-averaged table of a fitted family for one refit."""
    return s795.served(
        family=family, refit=refit, seeds=seeds, root=paths.fit_root_for(family=family)
    )


def require_current_table(*, path: Path) -> None:
    """Raise unless a fitted table is complete and was fitted by the current fit code.

    Args:
        path: The quantile table of one fit of this experiment.

    Raises:
        RuntimeError: If the table has no stamp sidecar (the fit did not finish), or its history
            records another `fit_code` than the one the current fit files give.
    """
    if not p745.stamp_path(path).exists():
        msg = f"{path} has no stamp sidecar: the fit did not finish; delete it and refit"
        raise RuntimeError(msg)
    history = json.loads(path.with_suffix(".json").read_text())
    if history.get("fit_code") != paths.fit_code_fingerprint():
        msg = f"{path} was fitted by other code than the current fit files; delete it and refit"
        raise RuntimeError(msg)


def seeds_with_tables(*, family: str) -> dict[datetime, list[int]]:
    """Return, for each refit, the seeds whose table of `family` exists.

    A table of this experiment's own families must be complete and from the current fit code
    (`require_current_table`); experiment 795's stored tables are read as they are.
    """
    root = paths.fit_root_for(family=family)
    found: dict[datetime, list[int]] = {}
    for refit in paths.REFITS:
        found[refit] = []
        for seed in paths.SEEDS:
            path = paths.fit_path(family=family, refit=refit, seed=seed, root=root)
            if not path.exists():
                continue
            if family in paths.FAMILIES:
                require_current_table(path=path)
            found[refit].append(seed)
    return found


def finished_seeds(*, families: tuple[str, ...]) -> list[int]:
    """Return the seeds whose table exists for every family at every refit."""
    per_family = [
        set.intersection(*(set(v) for v in seeds_with_tables(family=f).values())) for f in families
    ]
    return sorted(set.intersection(*per_family))


class ArmSource(s795.TableSet):
    """The seed-averaged tables of the arms for every refit, built once."""

    def __init__(self, *, seeds: list[int], group: str) -> None:
        """Read E0, A2, and the group's families; build the corrected arms and seed halves."""
        self.seeds = seeds
        families = ["E0", "A2", *GROUP_FAMILIES[group]]
        self.tables: dict[str, dict[datetime, pl.DataFrame]] = {
            f: {r: served_arm(family=f, refit=r, seeds=seeds) for r in paths.REFITS}
            for f in families
        }
        for name, base in paths.CORRECTED_OF.items():
            if base not in self.tables:
                continue
            ratios = s795.trailing_ratios(tables=list(self.tables[base].values()))
            self.tables[name] = {
                r: s795.corrected(table=t, ratios=ratios) for r, t in self.tables[base].items()
            }
        halves = [[s for s in seeds if s in part] for part in paths.SPLIT_SEEDS]
        for name, part in (("Fa", halves[0]), ("Fb", halves[1])):
            if part:
                self.tables[name] = {
                    r: served_arm(family="F", refit=r, seeds=part)
                    for r in paths.REFITS
                    if r.date() in INDEX_OF
                }
        self.arms = tuple(self.tables)


class Contrasts(s795.Contrasts):
    """Experiment 795's block bootstrap with RNG seed 800."""

    def __init__(self, *, rows: pl.DataFrame, arms: tuple[str, ...]) -> None:
        """Run the bootstrap on `rows` over all the arms' statistics."""
        e788.RNG_SEED = paths.RNG_SEED
        e788.RESAMPLES = paths.RESAMPLES
        self.columns = [f"{s}_{a}" for a in arms for s in s795.STATS]
        indexed = rows.with_columns(
            month_index=pl.col("month_start").replace_strict(INDEX_OF, return_dtype=pl.Int64)
        )
        self.engine = e788.Blocks(rows=indexed, columns=self.columns)
        self.point = self.engine.point()
        self.draws = self.engine.resample()
        self.where = {m: i for i, m in enumerate(self.engine.months)}
        self.col = {c: j for j, c in enumerate(self.columns)}


def has_arms(*, stats: Contrasts, pair: Pair) -> bool:
    """Return True when both arms of a pair were scored."""
    return all(f"err_{arm}" in stats.col for arm in pair)


def pair_facts(
    *,
    stats: Contrasts,
    pairs: tuple[Pair, ...],
    blocks: dict[str, tuple[date, ...]],
    level: float,
) -> Facts:
    """Return each block's bias, MAE, CRPS, and signed-difference contrasts of every scored pair."""
    return {
        name: {
            pair_name(pair=pair): s795.block_contrasts(
                stats=stats, months=months, first=pair[0], second=pair[1], level=level
            )
            for pair in pairs
            if has_arms(stats=stats, pair=pair)
        }
        for name, months in blocks.items()
    }


def sign_name(*, value: float) -> str:
    """Return `above`, `below`, or `at` zero."""
    return "above" if value > 0 else "below" if value < 0 else "at"


def autumn_facts(*, stats: Contrasts, pairs: tuple[Pair, ...]) -> Facts:
    """Return the per-autumn bias contrasts (95%) with S_y, the subject's shift from the first arm.

    Contrasts are comparator minus subject on the mean over the autumn's two origin months of the
    absolute monthly mean error. `shift_S` is M(subject, y) minus M(comparator, y), M the mean of
    the monthly mean errors, so that it is the signed shift the subject makes (a diagnostic).
    """
    out: Facts = {}
    for label, months in (("year1", paths.YEAR1_MONTHS), ("year2", paths.YEAR2_MONTHS)):
        pos = stats.pos(months=months)
        out[label] = {}
        for first, second in pairs:
            if not has_arms(stats=stats, pair=(first, second)):
                continue
            out[label][pair_name(pair=(first, second))] = {
                "bias_contrast": stats.facts(
                    fn=stats.diff(first, second, "bias", pos), level=paths.CONTROL_LEVEL
                ),
                "shift_S": stats.facts(
                    fn=lambda a, pos=pos, first=first, second=second: (
                        stats.stat(a, second, "err", pos) - stats.stat(a, first, "err", pos)
                    ),
                    level=paths.CONTROL_LEVEL,
                ),
                "M_comparator": float(stats.stat(stats.point, first, "err", pos)),
                "M_subject": float(stats.stat(stats.point, second, "err", pos)),
            }
    return out


def case_table(*, autumns: Facts) -> Facts:
    """Return which row of the plan's two-autumn case table applies to F against E0.

    The rows are those of experiment 795's table with A2 replaced by F and the verdict letters of
    this plan. Where the table and the verdict mapping disagree, the verdict mapping governs.
    """
    years = ("year1", "year2")
    closer = {y: autumns[y]["E0_vs_F"]["bias_contrast"]["point"] > 0 for y in years}
    shift = {y: autumns[y]["E0_vs_F"]["shift_S"]["point"] for y in years}
    changes_sign = {
        y: autumns[y]["E0_vs_F"]["M_comparator"] * autumns[y]["E0_vs_F"]["M_subject"] < 0
        for y in years
    }
    if all(closer.values()):
        effect = "F closer to zero than E0 in both autumns: allows (c)"
    elif any(closer.values()):
        effect = "F closer in one autumn only: blocks (c), at most (d), 'gain in one autumn only'"
    else:
        effect = (
            "F further from zero in both autumns: (b) if the refuted condition holds, otherwise "
            "the verdict follows the list"
        )
    return {
        "F_closer_to_zero_than_E0": closer,
        "S_y": shift,
        "S_opposite_signs": shift["year1"] * shift["year2"] < 0,
        "F_sign_differs_from_E0": changes_sign,
        "effect": effect,
        "note": "S of opposite signs is reported and changes nothing; the verdict mapping governs",
    }


def farm_ranges(*, rows: pl.DataFrame, months: tuple[date, ...], pair: Pair, stat: str) -> Facts:
    """Return the range of one contrast's point estimate when each farm is dropped (no farm IDs).

    Args:
        rows: The scored rows with every arm's statistics as `<stat>_<arm>`.
        months: The block's origin months.
        pair: The (comparator, subject) of the contrast.
        stat: `bias` (mean over months of the absolute monthly mean error) or a statistic name.

    Returns:
        The number of farms, how many keep the contrast positive, and the minimum and maximum.
    """
    sub = rows.filter(pl.col("month_start").is_in(list(months)))
    column = "err" if stat == "bias" else stat
    values = []
    for farm in sub["time_series_id"].unique().to_list():
        grouped = (
            sub.filter(pl.col("time_series_id") != farm)
            .group_by("month_start")
            .agg(pl.col(f"{column}_{pair[0]}").mean(), pl.col(f"{column}_{pair[1]}").mean())
        )
        first, second = grouped[f"{column}_{pair[0]}"], grouped[f"{column}_{pair[1]}"]
        if stat == "bias":
            first, second = first.abs(), second.abs()
        values.append(s795.mean_of(first - second))
    return {
        "farms": len(values),
        "farms_with_a_positive_contrast": int(sum(v > 0 for v in values)),
        "range": [min(values), max(values)],
    }


def per_seed_pair(
    *, rows: pl.DataFrame, seeds: list[int], months: tuple[date, ...], pair: Pair
) -> Facts:
    """Return, per seed, the D contrasts (bias, MAE, CRPS) of the comparator against the subject.

    Seed k of the comparator is compared with seed k of the subject, so that each reading is one
    pair of fitted networks.
    """
    sub = rows.filter(pl.col("month_start").is_in(list(months)))
    out: Facts = {}
    for seed in seeds:
        values: dict[str, dict[date, tuple[float, float, float]]] = {}
        for family in pair:
            per = {}
            for month in months:
                refit = datetime.combine(month, datetime.min.time(), tzinfo=UTC)
                table = served_arm(family=family, refit=refit, seeds=[seed])
                stats = e792.arm_statistics(
                    rows=sub.filter(pl.col("month_start") == month), served=table
                )
                per[month] = (
                    s795.mean_of(stats["err"]),
                    s795.mean_of(stats["abs"]),
                    s795.mean_of(stats["crps"]),
                )
            values[family] = per
        first, second = values[pair[0]], values[pair[1]]
        out[str(seed)] = {
            "bias": float(np.mean([abs(first[m][0]) - abs(second[m][0]) for m in months])),
            "mae": float(np.mean([first[m][1] - second[m][1] for m in months])),
            "crps": float(np.mean([first[m][2] - second[m][2] for m in months])),
        }
    return out


def seed_gate(*, seeds: list[int], group: str) -> Facts:
    """Return the seed counts that the verdict mapping reads."""
    per_refit = {
        f: min(len(v) for v in seeds_with_tables(family=f).values()) for f in GROUP_FAMILIES[group]
    }
    return {
        "seeds_finished": len(seeds),
        "seeds_expected": len(paths.SEEDS),
        "min_seeds_per_refit": per_refit,
        "stop_line_reached": stop_line_reached(),
    }


def development_criteria(*, dev: Facts) -> Facts:
    """Read the development facts the verdict mapping uses, and evaluate each condition.

    Args:
        dev: The first group's development facts (`facts_dev.json`).

    Returns:
        The bar, the no-harm limits against E0, criteria (a) and (b), the condition of (e), the
        refuted test, the per-autumn and per-seed conditions, and the E0F and C8 caps.
    """
    deciding, reference, gate = dev["deciding"], dev["reference"], dev["gate"]
    c1, c2 = deciding["D"]["E0_vs_F"]["bias"], deciding["Y"]["A2_vs_F"]["crps"]
    bar = max(paths.BIAS_BAR_POINTS, gate["h"])
    limits = {
        "mae_E0_minus_F_D": deciding["D"]["E0_vs_F"]["mae"]["point"],
        "mae_E0_minus_F_Y": deciding["Y"]["E0_vs_F"]["mae"]["point"],
        "crps_E0_minus_F_Y": deciding["Y"]["E0_vs_F"]["crps"]["point"],
        "crps_E0_minus_F_Y_outside_D": deciding["Y_outside_D"]["E0_vs_F"]["crps"]["point"],
    }
    no_harm = all(v >= -paths.NO_HARM_POINTS for v in limits.values())
    a2_bias_ok = deciding["D"]["A2_vs_F"]["bias"]["point"] >= paths.A2_BIAS_LIMIT_POINTS
    seeds = dev["per_seed"]
    e0f = reference["D"]["E0F_vs_F"]["bias"]
    return {
        "bar": bar,
        "limits": limits,
        "no_harm": no_harm,
        "a2_bias_ok": a2_bias_ok,
        "c1_point": c1["point"],
        "c1_gain": s795.gain(c1),
        "cond_e": s795.gain(c1) and c1["point"] <= bar and no_harm,
        "crit_a": c1["point"] > bar and s795.gain(c1) and no_harm,
        "crit_b": c2["point"] >= paths.C2_CRPS_GAIN_POINTS and s795.gain(c2) and a2_bias_ok,
        "refuted": s795.loss(reference["D"]["E0_vs_F"]["bias"])
        and s795.loss(reference["Y"]["E0_vs_F"]["crps"]),
        "positive": [
            dev["autumns"][y]["E0_vs_F"]["bias_contrast"]["point"] > 0 for y in ("year1", "year2")
        ],
        "seeds_ok": sum(v["bias"] > 0 for v in seeds.values())
        >= paths.ceil_share(count=len(seeds)),
        "e0f_low": e0f["point"] < paths.E0F_MIN_POINTS,
        "e0f_loss": s795.loss(e0f),
        "c8_cap": s795.loss(deciding["D"]["E0B_vs_F"]["bias"]),
    }


def decide(
    *, dev: Facts, confirm: Facts | None, checks_ok: bool, leakage_found: bool = False
) -> Facts:
    """Apply the registered verdict mapping (first match); `confirm` None gives the interim.

    Args:
        dev: The first group's development facts (`facts_dev.json`).
        confirm: The first group's confirmatory facts with block K, or None before K is scored.
        checks_ok: True when every control recorded in `checks.json` passed.
        leakage_found: True when leakage was found in any number the verdict uses.

    Returns:
        The verdict, the rule that matched, every condition read, and the verdict sentences that
        the plan requires.
    """
    if leakage_found:
        return {"verdict": "invalid", "rule": "a0", "reasons": {"leakage found": True}}
    if dev.get("sparse_blocks"):
        return {
            "verdict": "inconclusive",
            "rule": "a",
            "reasons": {"a block has too few non-empty origin months": True},
        }
    gate = dev["gate"]
    short_seeds = min(gate["min_seeds_per_refit"].values()) < paths.MIN_SEEDS_PER_REFIT
    unfinished = gate["stop_line_reached"] and gate["seeds_finished"] < gate["seeds_expected"]
    if not checks_ok or short_seeds or unfinished:
        return {
            "verdict": "inconclusive",
            "rule": "a",
            "reasons": {
                "a control or look-ahead check failed": not checks_ok,
                "fewer than 8 of 10 seeds of F or E0F at some refit": short_seeds,
                "stop line reached before F and E0F finished": unfinished,
            },
        }
    c = development_criteria(dev=dev)
    crit_a, crit_b, c8_cap, e0f_low = c["crit_a"], c["crit_b"], c["c8_cap"], c["e0f_low"]
    cond_e = c["cond_e"]
    k_scored = confirm is not None
    k_c1 = confirm["deciding"]["K"]["E0_vs_F"]["bias"] if confirm is not None else None
    k_ok = k_c1 is None or k_c1["point"] >= 0.0
    k_loss = k_c1 is not None and s795.loss(k_c1)
    positive = c["positive"]
    further = all(positive) and c["seeds_ok"] and not e0f_low
    reasons = {
        "C1_bar_h": c["bar"],
        "criterion_a": crit_a,
        "criterion_b": crit_b,
        "condition_of_e": cond_e,
        "no_harm_against_E0": c["no_harm"],
        "bias_limit_against_A2": c["a2_bias_ok"],
        "refuted_both_intervals_below_zero": c["refuted"],
        "K_scored": k_scored,
        "K_C1_at_least_zero": k_ok,
        "K_loss": k_loss,
        "both_autumns_bias_positive": all(positive),
        "seeds_at_least_80_percent": c["seeds_ok"],
        "E0F_minus_F_bias_at_least_0_5": not e0f_low,
        "E0F_minus_F_interval_below_zero": c["e0f_loss"],
        "C8_interval_below_zero": c8_cap,
    }
    sentences: list[str] = []
    if sum(positive) == 1:
        sentences.append("gain in one autumn only")
    verdict, rule = "not supported", "f"
    if c["refuted"]:
        verdict, rule = "refuted", "b"
    elif k_loss and (crit_a or crit_b or cond_e):
        verdict, rule = "not supported", "b2"
    elif crit_a and crit_b and k_scored and k_ok and further and not c8_cap:
        verdict, rule = "supported", "c"
    elif crit_a or crit_b:
        verdict, rule = "partly supported", "d"
        if (crit_a and e0f_low and not crit_b) or c["e0f_loss"]:
            verdict, rule = "not supported", "d2"
            sentences.append(SECOND_STAGE_SENTENCE)
        if c8_cap and verdict == "partly supported":
            sentences.append(TRAILING_CORRECTION_SENTENCE)
    elif cond_e:
        verdict, rule = "small gain", "e"
        if c["e0f_loss"]:
            verdict, rule = "not supported", "d2"
            sentences.append(SECOND_STAGE_SENTENCE)
    return {
        "verdict": verdict,
        "rule": rule,
        "reasons": reasons,
        "limits_against_E0": c["limits"],
        "sentences": sentences,
        "production_status": NOT_FOR_PRODUCTION,
        "confirmatory_scored": k_scored,
    }


def facts_committed(*, name: str) -> bool:
    """Return True when `facts_<name>.json` in the scores folder equals the copy committed at HEAD.

    The comparison is with `git show HEAD:<path>` and is between the parsed JSON, so a file that is
    only staged, or a committed copy that differs from the scored one, gives False, and a final
    newline or other whitespace that a pre-commit hook adds does not.
    """
    if paths.SMOKE or paths.STANDIN:
        return True
    stored = paths.SCORE_DIR / f"facts_{name}.json"
    if not stored.exists():
        return False
    top = subprocess.run(
        ["git", "rev-parse", "--show-toplevel"],
        capture_output=True,
        text=True,
        check=True,
        cwd=paths.CODE_DIR,
    ).stdout.strip()
    relative = (paths.DOCS_DIR / f"facts_{name}.json").relative_to(top)
    shown = subprocess.run(
        ["git", "show", f"HEAD:{relative.as_posix()}"],
        capture_output=True,
        text=True,
        check=False,
        cwd=paths.CODE_DIR,
    )
    if shown.returncode != 0:
        return False
    try:
        return json.loads(shown.stdout) == json.loads(stored.read_text())
    except json.JSONDecodeError:
        return False


def checks_pass() -> bool:
    """Return True when every control recorded in `checks.json` passed."""
    if not paths.CHECKS_PATH.exists():
        return False
    checks = json.loads(paths.CHECKS_PATH.read_text())
    needed = (
        "look_ahead_rows",
        "fit_rows",
        "known_answer",
        "verdict_mapping",
        "synthetic",
        "guards",
    )
    return (
        all(k in checks for k in needed)
        and all(v["passed"] for v in checks["known_answer"].values())
        and all(checks["verdict_mapping"].values())
        and all(checks["synthetic"].values())
        and all(v for k, v in checks["guards"].items() if k != "failed_chain_exit_code")
    )


def checks_ok_now() -> bool:
    """Return True when the verdict may treat the controls as passed.

    A smoke test never does; the stand-in dry run does, because its scratch folder holds no
    `checks.json` and the point of the run is to reach the verdict mapping.
    """
    return (checks_pass() or paths.STANDIN) and not paths.SMOKE


def stop_line_reached() -> bool:
    """Return True when a fit process hit its budget or the logged hours reach the stop line."""
    if not paths.TIME_LOG_PATH.exists():
        return False
    log = pl.read_csv(paths.TIME_LOG_PATH)
    process = log.filter(pl.col("job").str.starts_with("process worker "))
    seconds = float(process["seconds"].sum()) if process.height else 0.0
    ended_at_budget = log.filter(pl.col("status") == f"failed({paths.BUDGET_EXIT_CODE})").height > 0
    return ended_at_budget or seconds >= paths.GPU_HOURS_STOP * 3600.0


def leakage_found() -> bool:
    """Return True when a check or a review recorded leakage in a number the verdict uses.

    A `leakage_found.json` that names only arms of the second group leaves the verdict standing
    on F; a file with no `arms` list, or one naming any other arm, counts as leakage in F.
    """
    if paths.LEAKAGE_FOUND_PATH.exists():
        named = json.loads(paths.LEAKAGE_FOUND_PATH.read_text()).get("arms")
        only_second = (
            isinstance(named, list)
            and bool(named)
            and all(a in paths.SECOND_GROUP_ARMS for a in named)
        )
        if not only_second:
            return True
    if not paths.CHECKS_PATH.exists():
        return False
    return bool(json.loads(paths.CHECKS_PATH.read_text()).get("leakage_found", False))


def detectable_bar() -> float:
    """Read h from `scores/facts_power_check.json`.

    Returns:
        The registered detectable bar h, in points of capacity.

    Raises:
        FileNotFoundError: If the pre-fit measurement has not been run.
    """
    return float(json.loads(paths.POWER_CHECK_PATH.read_text())["h"])


def write_facts(*, part: str, facts: Facts) -> None:
    """Write the facts file of one part atomically."""
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    out = paths.SCORE_DIR / f"facts_{part}.json"
    tmp = out.with_suffix(".tmp")
    tmp.write_text(json.dumps(facts, indent=2, default=str) + "\n")
    tmp.rename(out)
    print(f"wrote {out}", flush=True)


def power_check(*, sites: list[str]) -> None:
    """Write h: the larger distance from the C1 point estimate to its inflated 97.5% lower bound.

    The two stand-ins for E0 minus F are E0 minus E0B and E0 minus E0S on the D bias contrast, read
    from experiment 795's stored forecasts with the registered bootstrap (seed 800, the draws of the
    14 development months).
    """
    if paths.H_COMMITTED_PATH.exists() and not paths.SMOKE:
        msg = f"{paths.H_COMMITTED_PATH} exists: h is committed and is not measured again"
        raise SystemExit(msg)
    seeds = s795.finished_seeds(families=("E0", "E0S"))
    if not seeds:
        msg = "experiment 795 has no seed with E0 and E0S tables at every refit"
        raise FileNotFoundError(msg)
    tables = {
        family: {r: s795.served(family=family, refit=r, seeds=seeds) for r in paths.REFITS}
        for family in ("E0", "E0S")
    }
    ratios = s795.trailing_ratios(tables=list(tables["E0"].values()))
    tables["E0B"] = {r: s795.corrected(table=t, ratios=ratios) for r, t in tables["E0"].items()}
    months = list(paths.Y_MONTHS)
    refits = [datetime.combine(m, datetime.min.time(), tzinfo=UTC) for m in months]
    rows = e792.base_rows(refits=refits, sites=sites)
    rows = s795.add_statistics(rows=rows, source=s795.TableSet(tables=tables), months=months)
    stats = Contrasts(rows=rows, arms=("E0", "E0B", "E0S"))
    result: Facts = {"seeds": seeds, "contrasts": {}}
    distances = {}
    for second in ("E0B", "E0S"):
        entry = s795.block_contrasts(
            stats=stats,
            months=paths.D_MONTHS,
            first="E0",
            second=second,
            level=paths.DECIDING_LEVEL,
        )
        result["contrasts"][f"E0_vs_{second}"] = entry
        bias = entry["bias"]
        distances[f"E0_vs_{second}"] = bias["point"] - bias["interval"][0]
    h = max(distances.values())
    bar = max(paths.BIAS_BAR_POINTS, h)
    predicted_c1 = 2.0
    result |= {
        "distance_point_to_lower_bound": distances,
        "h": h,
        "criterion_a_bar": bar,
        "predicted_verdict": "partly supported" if predicted_c1 > bar else "not supported",
        "predicted_verdict_basis": (
            "the plan's point predictions: C1 is +2.0, criterion (b) fails because A2 minus F on "
            "bias is -1.8, E0F minus F on bias is +1.5; the C8 cap applies if E0B minus F falls "
            "below zero with its interval"
        ),
    }
    write_facts(part="power_check", facts=result)
    print(json.dumps({"h": h, "bar": bar, "distances": distances}), flush=True)


def first_group_dev(
    *, facts: Facts, stats: Contrasts, rows: pl.DataFrame, source: ArmSource
) -> None:
    """Add the first group's development facts: contrasts, autumns, seeds, farms, and lead bands."""
    arms = source.arms
    blocks = {**BLOCKS_97, "year1": paths.YEAR1_MONTHS, "year2": paths.YEAR2_MONTHS}
    facts["arm_table"] = s795.arm_table(stats=stats, arms=arms, blocks=blocks)
    facts["deciding"] = pair_facts(
        stats=stats, pairs=DECIDING_PAIRS, blocks=BLOCKS_97, level=paths.DECIDING_LEVEL
    )
    facts["reference"] = pair_facts(
        stats=stats, pairs=REFERENCE_PAIRS_FIRST, blocks=BLOCKS_95, level=paths.CONTROL_LEVEL
    )
    facts["seed_split_null_Fa_vs_Fb"] = pair_facts(
        stats=stats, pairs=(("Fa", "Fb"),), blocks=BLOCKS_95, level=paths.CONTROL_LEVEL
    )
    facts["autumns"] = autumn_facts(stats=stats, pairs=AUTUMN_PAIRS_FIRST)
    facts["case_table"] = case_table(autumns=facts["autumns"])
    facts["per_seed"] = per_seed_pair(
        rows=rows, seeds=source.seeds, months=paths.D_MONTHS, pair=("E0", "F")
    )
    facts["leave_one_farm_out"] = {
        "C1_bias_E0_minus_F_D": farm_ranges(
            rows=rows, months=paths.D_MONTHS, pair=("E0", "F"), stat="bias"
        ),
        "C2_crps_A2_minus_F_Y": farm_ranges(
            rows=rows, months=paths.Y_MONTHS, pair=("A2", "F"), stat="crps"
        ),
    }
    shown = ("E0", "A2", "F", "E0F")
    facts["lead_bands"] = {
        "year1": s795.lead_bands(rows=rows, arms=shown, months=paths.YEAR1_MONTHS),
        "year2": s795.lead_bands(rows=rows, arms=shown, months=paths.YEAR2_MONTHS),
    }
    facts["climatology_mae"] = e792.climatology_mae(rows=rows, sites=list_sites())
    facts["gate"] |= {"h": detectable_bar()}
    facts["decision_interim"] = decide(dev=facts, confirm=None, checks_ok=checks_ok_now())


def second_group_dev(
    *, facts: Facts, stats: Contrasts, rows: pl.DataFrame, source: ArmSource
) -> None:
    """Add the second group's development facts: reference contrasts, autumns, and seeds."""
    blocks = {**BLOCKS_97, "year1": paths.YEAR1_MONTHS, "year2": paths.YEAR2_MONTHS}
    facts["arm_table"] = s795.arm_table(stats=stats, arms=source.arms, blocks=blocks)
    facts["reference"] = pair_facts(
        stats=stats, pairs=REFERENCE_PAIRS_SECOND, blocks=BLOCKS_95, level=paths.CONTROL_LEVEL
    )
    facts["autumns"] = autumn_facts(stats=stats, pairs=AUTUMN_PAIRS_SECOND)
    facts["per_seed_E0_vs_M"] = per_seed_pair(
        rows=rows, seeds=source.seeds, months=paths.D_MONTHS, pair=("E0", "M")
    )
    facts["per_seed_E0_vs_MF"] = per_seed_pair(
        rows=rows, seeds=source.seeds, months=paths.D_MONTHS, pair=("E0", "MF")
    )
    facts["note"] = "reference contrasts only; the verdict stands on F"


def confirm_facts(
    *, facts: Facts, stats: Contrasts, rows: pl.DataFrame, source: ArmSource, group: str
) -> None:
    """Add the confirmatory block's facts (block K) and, for the first group, the verdict."""
    first = group == "first"
    facts["arm_table"] = s795.arm_table(stats=stats, arms=source.arms, blocks=BLOCKS_K)
    if first:
        facts["deciding"] = pair_facts(
            stats=stats, pairs=DECIDING_PAIRS, blocks=BLOCKS_K, level=paths.DECIDING_LEVEL
        )
    facts["reference"] = pair_facts(
        stats=stats,
        pairs=REFERENCE_PAIRS_FIRST if first else REFERENCE_PAIRS_SECOND,
        blocks=BLOCKS_K,
        level=paths.CONTROL_LEVEL,
    )
    late = rows.filter(
        (pl.col("month_start") == paths.K_MONTHS[0]) & (pl.col("time") >= paths.K_LATE_VALID_AFTER)
    )
    facts["K_valid_from_2026_11_15"] = {
        arm: s795.mean_of(late[f"err_{arm}"]) for arm in source.arms if f"err_{arm}" in late.columns
    }
    shown = tuple(a for a in ("E0", "A2", "F", "E0F", "M", "MF") if a in source.arms)
    facts["lead_bands"] = s795.lead_bands(rows=rows, arms=shown, months=paths.K_MONTHS)
    if first:
        dev = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
        facts["decision"] = decide(
            dev=dev,
            confirm=facts,
            checks_ok=checks_ok_now(),
            leakage_found=leakage_found(),
        )


def list_sites() -> list[str]:
    """Return the identifiers of the six farms."""
    return pv_sites()["site"].to_list()


STANDIN_OF: Final[dict[str, str]] = {"F": "E0S", "E0F": "A2", "M": "E0S", "MF": "A2"}
"""The family of experiment 795 that stands in for each of this experiment's fitted families."""


def prepare_standin() -> None:
    """Link experiment 795's stored tables into the scratch folder as stand-ins (dry run only).

    Each fitted family of this experiment gets, for every refit and seed, a symlink to the stored
    table of its stand-in family, a history that carries the current `fit_code`, and a stamp
    sidecar, so that the scorer's own checks of fit code and stamp run on them. The pre-fit
    measurement of h is replaced by a placeholder of 1.0 that is marked as one.

    Raises:
        RuntimeError: If called outside the stand-in dry run.
    """
    if not paths.STANDIN:
        msg = "prepare_standin runs only with E00800_STANDIN=1"
        raise RuntimeError(msg)
    for family, source in STANDIN_OF.items():
        for refit in paths.REFITS:
            for seed in paths.SEEDS:
                stored = paths.fit_path(
                    family=source, refit=refit, seed=seed, root=paths.STORED_795_FIT_DIR
                )
                target = paths.fit_path(family=family, refit=refit, seed=seed)
                if not stored.exists() or target.is_symlink():
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                target.symlink_to(stored)
                history = json.loads(stored.with_suffix(".json").read_text())
                history |= {"fit_code": paths.fit_code_fingerprint(), "standin_of": source}
                target.with_suffix(".json").write_text(json.dumps(history))
                p745.write_stamp(path=target, stamp="standin")
    paths.SCORE_DIR.mkdir(parents=True, exist_ok=True)
    if not paths.POWER_CHECK_PATH.exists():
        placeholder = {"h": 1.0, "standin_placeholder": True}
        paths.POWER_CHECK_PATH.write_text(json.dumps(placeholder))


def require_dev_from_current_code(*, group: str) -> None:
    """Exit unless the group's `facts_dev` file was written by the current code.

    Args:
        group: `first` or `second`.

    Raises:
        SystemExit: If the file is missing or its `code` fingerprint differs from the current one.
    """
    path = paths.SCORE_DIR / f"facts_dev{SUFFIX[group]}.json"
    if not path.exists():
        msg = f"{path} is missing: score the development block first"
        raise SystemExit(msg)
    if json.loads(path.read_text()).get("code") != paths.code_fingerprint():
        msg = f"{path} was written by other code than the current files; score block D again"
        raise SystemExit(msg)


def run_part(*, part: str, group: str, sites: list[str], months: list[date]) -> None:
    """Score the development or the confirmatory block of one group and write its facts file."""
    name = f"{part}{SUFFIX[group]}"
    if paths.STANDIN:
        prepare_standin()
    families = ("E0", "A2", *GROUP_FAMILIES[group])
    seeds = finished_seeds(families=families)
    base: Facts = {
        "part": name,
        "group": group,
        "code": paths.code_fingerprint(),
        "standin": paths.STANDIN,
    }
    if not seeds:
        write_facts(
            part=name,
            facts=base
            | {
                "status": "not run: no seed has every table at every refit",
                "families": list(families),
            },
        )
        return
    source = ArmSource(seeds=seeds, group=group)
    refits = [datetime.combine(m, datetime.min.time(), tzinfo=UTC) for m in months]
    rows = e792.base_rows(refits=refits, sites=sites)
    rows = s795.add_statistics(rows=rows, source=source, months=months)
    print(f"rows: {rows.height:,}; seeds {seeds}; arms {source.arms}", flush=True)
    try:
        stats = Contrasts(rows=rows, arms=source.arms)
    except ValueError as error:
        if "non-empty blocks" not in str(error):
            raise
        write_facts(
            part=name,
            facts=base | {"verdict": "inconclusive", "reason": f"{error}", "sparse_blocks": True},
        )
        return
    facts: Facts = {
        **base,
        "head_sha": s795.head_sha(),
        "gate": seed_gate(seeds=seeds, group=group),
        "rows": rows.height,
        "months": [f"{m:%Y-%m}" for m in months],
        "per_month": s795.per_month(stats=stats, arms=source.arms),
    }
    if paths.SMOKE:
        facts["arm_table"] = s795.arm_table(
            stats=stats, arms=source.arms, blocks={"smoke": tuple(months)}
        )
        write_facts(part=name, facts=facts)
        return
    if part == "dev" and group == "first":
        first_group_dev(facts=facts, stats=stats, rows=rows, source=source)
    elif part == "dev":
        second_group_dev(facts=facts, stats=stats, rows=rows, source=source)
    else:
        confirm_facts(facts=facts, stats=stats, rows=rows, source=source, group=group)
    write_facts(part=name, facts=facts)


def main() -> None:
    """Parse the options and score one part of one group."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--part", choices=("dev", "confirm", "power-check"), required=True)
    parser.add_argument("--group", choices=("first", "second"), default="first")
    parser.add_argument("--sites", nargs="+", default=None)
    parser.add_argument("--months", nargs="+", default=None, help="Origin months, YYYY-MM.")
    args = parser.parse_args()
    sites = args.sites or (list_sites()[:3] if paths.STANDIN else list_sites())
    if args.part == "power-check":
        power_check(sites=sites)
        return
    if args.part == "confirm":
        if (
            paths.SCORE_DIR / f"facts_confirm{SUFFIX[args.group]}.json"
        ).exists() and not paths.SMOKE:
            msg = "the confirmatory block is scored once and its facts file exists"
            raise SystemExit(msg)
        if not facts_committed(name=f"dev{SUFFIX[args.group]}"):
            msg = "the confirmatory block is scored once the matching facts_dev file is committed"
            raise SystemExit(msg)
        require_dev_from_current_code(group=args.group)
        months = [*paths.Y_MONTHS, *paths.K_MONTHS]
    elif args.months:
        months = [date.fromisoformat(f"{m}-01") for m in args.months]
    else:
        months = list(paths.Y_MONTHS)
    run_part(part=args.part, group=args.group, sites=sites, months=months)


if __name__ == "__main__":
    paths.guarded_main(main)
