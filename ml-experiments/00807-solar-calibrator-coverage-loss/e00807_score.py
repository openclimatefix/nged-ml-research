r"""Score experiment 807: selection, V-trail, step 1, and the development and confirmatory blocks.

Truth and blocks are experiment 795's and 796's. The scored rows are R0, every row with the sun
above the horizon (`rows_module.scored_rows`); R5, 806's rows with the sun at least 5 degrees up,
is a secondary table. Statistics and contrasts are in `e00807_stats`. Parts:

- `--part step1`: diagnostics with no fit (A2's coverage on training and scored rows, exact-zero
  rows, the cloud run-days per fold and the list Tc, coverage of the reference arms under three
  clips, the count of R0 rows in the stored E0, A2, and A2S tables). Writes `scores/step1.json` and
  `scores/tc_months.json`.
- `--part select`: scores the five loss forms and C-med on block Z (three seeds, point estimates
  only), applies the selection rule, and writes `selected_form.json`. Reads no score outside Z.
- `--part trail`: builds V-trail from C-med's tables (experiment 796's rule at 13 levels), and
  reproduces A2S on A2's 11-level tables to 0.001.
- `--part dev`: scores origin months 2025-09 to 2026-10 and writes `facts_dev.json`.
- `--part confirm`: scores 2026-11 once, refuses to run until `facts_dev.json` is committed, and
  writes `facts_confirm.json` with the verdict.

    PYTHONPATH=<folders of experiments 666, 742, 745, 788, 791, 792, 795, 796, and 807> \
        .venv/bin/python ml-experiments/00807-*/e00807_score.py --part dev
"""

import argparse
import hashlib
import json
import subprocess
from datetime import date, datetime
from pathlib import Path
from typing import Any, Final

import e00745_common as p745
import e00788_decompose as e788
import e00792_score as e792
import e00795_score as e795
import e00796_arms as arms796
import e00796_common as paths796
import e00807_common as paths
import e00807_rows as rows_module
import e00807_stats as stats_module
import numpy as np
import polars as pl
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={
        e795: ("TableSet", "Contrasts", "finished_seeds", "INDEX_OF", "served", "mean_of"),
        arms796: ("arm_path", "daylight_rows", "factors", "Cubes", "lead_band", "days_since_epoch"),
        paths796: ("GRID", "N_BANDS"),
        e792: ("base_rows",),
        e788: ("Blocks", "RNG_SEED", "RESAMPLES"),
    }
)

KEYS: Final[list[str]] = paths.KEYS
FACTS_796: Final[Path] = (
    paths.REPO_DIR / "docs" / "ml-experiments" / paths.SLUG_796 / "facts_dev.json"
)
REFERENCE_ARMS: Final[tuple[str, ...]] = ("E0", "A2", "A2S")
FITTED_ARMS: Final[tuple[str, ...]] = (
    "Cmed",
    "Vcov",
    "Vrecent",
    "Vclean",
    "Vtcc",
    "VtccP",
    "VcovTcc",
    "VcovTccP",
    "VcovNM",
)
ALL_ARMS: Final[tuple[str, ...]] = (
    *REFERENCE_ARMS,
    *FITTED_ARMS,
    "Vcov3",
    "Vtrail",
)
REFERENCE_CAP_NOTE: Final[str] = (
    "The stored E0, A2, and A2S tables were capped at 1.0 times new_mw by experiments 795 and 796, "
    "so the 1.025 clip leaves them unchanged and their inside90 under the 1.025 clip equals their "
    "inside90 under the 1.0 clip; the re-predicted 13-level A2 (capped at 1.025) is the "
    "reference whose clip differs, and it is the base of every calibrator arm."
)
MEDIAN_KEEPING: Final[tuple[str, ...]] = (*FITTED_ARMS, "Vcov3", "Vtrail")
ROW_ORDER: Final[tuple[str, ...]] = ("d", "e", "f", "g", "c")
ROW_VERDICT: Final[dict[str, str]] = {
    "d": "supported",
    "e": "partly supported",
    "f": "small gain",
    "g": "not supported",
    "c": "refuted",
}
CONTRAST_REFS: Final[tuple[str, ...]] = ("E0", "A2S")


def month_refit(*, month: date) -> datetime:
    """Return the refit datetime of an origin month."""
    return paths.month_start(month=month)


def read_table(*, path: Path) -> pl.DataFrame:
    """Read one stored table of an arm."""
    return pl.read_parquet(path)


def seed_table(*, arm: str, month: date, seeds: int) -> pl.DataFrame:
    """Return the table of `arm` averaged over its first `seeds` seeds, sorted and capped."""
    pieces = [read_table(path=paths.seed_path(arm=arm, month=month, index=i)) for i in range(seeds)]
    values = np.sort(
        np.mean([p.select(list(paths.QUANTILES)).to_numpy() for p in pieces], axis=0), axis=1
    )
    base = pieces[0].select(*KEYS, "new_mw")
    values = np.minimum(values, (paths.CLIP_FACTOR * base["new_mw"].to_numpy())[:, None])
    mean_mw = np.mean([p["mean_mw"].to_numpy() for p in pieces], axis=0)
    return base.with_columns(
        mean_mw=pl.Series(mean_mw),
        **{q: pl.Series(values[:, i]) for i, q in enumerate(paths.QUANTILES)},
    )


def trail_path(*, month: date) -> Path:
    """Return the table of V-trail for one origin month."""
    return paths.FIT_DIR / "Vtrail" / f"refit={month:%Y-%m-01}.parquet"


def build_source(
    *, months: list[date], arms: tuple[str, ...] = ALL_ARMS
) -> dict[str, dict[datetime, pl.DataFrame]]:
    """Return the tables of the arms for the given origin months, keyed by refit."""
    refits = [month_refit(month=m) for m in months]
    tables: dict[str, dict[datetime, pl.DataFrame]] = {}
    seeds = e795.finished_seeds(families=("E0", "A2"))
    for arm in ("E0", "A2"):
        if arm in arms:
            tables[arm] = {r: e795.served(family=arm, refit=r, seeds=seeds) for r in refits}
    if "A2S" in arms:
        tables["A2S"] = {r: read_table(path=arms796.arm_path(arm="A2S", refit=r)) for r in refits}
    if "C806" in arms:
        tables["C806"] = {
            r: read_table(path=paths.DIR_806 / "fits" / "Cmed" / f"refit={r:%Y-%m-01}.parquet")
            for r in refits
        }
    for arm in FITTED_ARMS:
        if arm not in arms:
            continue
        spec = paths.ARMS[arm]
        extra = f"form={paths.form_of(spec=spec)}"
        for r in refits:
            assert paths.table_is_current(
                table=paths.arm_path(arm=arm, month=r.date()), extra=extra
            ), f"{arm} {r:%Y-%m}: the fit table is missing or was made by older fit scripts"
        tables[arm] = {r: read_table(path=paths.arm_path(arm=arm, month=r.date())) for r in refits}
    if "Vcov3" in arms:
        tables["Vcov3"] = {
            r: seed_table(arm="Vcov", month=r.date(), seeds=paths.SEED_COMPARE) for r in refits
        }
    if "Vtrail" in arms:
        tables["Vtrail"] = {r: read_table(path=trail_path(month=r.date())) for r in refits}
    return tables


# ---------------------------------------------------------------------------------------------
# Verdict mapping (pure functions of numbers).
# ---------------------------------------------------------------------------------------------


def candidate_row(*, inp: dict[str, Any]) -> dict[str, Any]:
    """Apply rows c to g of the registered verdict mapping to one candidate.

    Args:
        inp: `inside90` and `inside90_nm` (percent, 1.025 clip and 1.0 clip), `cmed_inside90` and
            `cmed_inside90_nm`, `crps_interval` (the 99.4% interval of CRPS(x) minus CRPS(C-med)),
            `margin` (points), `above99` (percent), `step_pass`, `k_inside90` and `k_inside90_nm`
            (percent or None while the confirmatory block is unscored), and `lofo_inside90` and
            `lofo_inside90_nm` (the inside90 values with each farm left out, under the 1.025 clip
            and the 1.0 clip).

    Returns:
        The row letter, the verdict, and the conditions.
    """
    lo, hi = paths.INSIDE90_RANGE
    tight_lo, tight_hi = paths.INSIDE90_TIGHT
    inside, inside_nm = inp["inside90"], inp["inside90_nm"]
    low, high = inp["crps_interval"]
    margin = inp["margin"]
    in_range = lo <= inside <= hi
    tight = tight_lo <= inside <= tight_hi
    nm_ok = lo <= inside_nm <= hi
    crps_ok = high <= margin
    above_ok = inp["above99"] <= paths.ABOVE99_MAX
    k = inp["k_inside90"]
    k_ok = k is None or lo <= k <= hi
    k_nm = inp.get("k_inside90_nm")
    k_nm_ok = k_nm is None or lo <= k_nm <= hi
    lofo_ok = all(lo <= v <= hi for v in inp["lofo_inside90"])
    lofo_nm_ok = all(lo <= v <= hi for v in inp.get("lofo_inside90_nm", []))
    conditions = {
        "inside90_in_85_to_95": in_range,
        "inside90_in_87_to_93": tight,
        "inside90_new_mw_clip_in_85_to_95": nm_ok,
        "crps_upper_bound_at_most_margin": crps_ok,
        "crps_lower_bound_above_margin": low > margin,
        "above_q99_at_most_2.5": above_ok,
        "step_check": bool(inp["step_pass"]),
        "confirmatory_inside90_in_85_to_95": k_ok,
        "confirmatory_inside90_new_mw_clip_in_85_to_95": k_nm_ok,
        "leave_one_farm_out_in_85_to_95": lofo_ok,
        "leave_one_farm_out_new_mw_clip_in_85_to_95": lofo_nm_ok,
    }
    if low > margin or not in_range:
        row = "c"
    elif tight and crps_ok and above_ok and nm_ok:
        row = "d" if (inp["step_pass"] and k_ok and k_nm_ok and lofo_ok and lofo_nm_ok) else "e"
    elif (
        crps_ok
        and not tight
        and (abs(inside - 90.0) < abs(inp["cmed_inside90"] - 90.0))
        and (abs(inside_nm - 90.0) < abs(inp["cmed_inside90_nm"] - 90.0))
    ):
        row = "f"
    else:
        row = "g"
    return {"row": row, "verdict": ROW_VERDICT[row], "conditions": conditions}


def decide(
    *, inputs: dict[str, dict[str, Any]], controls_ok: bool, invalid: bool
) -> dict[str, Any]:
    """Return the verdict of each candidate and the experiment's (rows a and b, then the best).

    The best candidate has the highest row reached in the order d, e, f, g, c, with ties broken by
    the distance of inside90 from 90% and then by CRPS.
    """
    if invalid:
        return {
            "verdict": "invalid",
            "row": "a",
            "reason": "a leakage, environment, or folder check failed",
        }
    if not controls_ok:
        return {"verdict": "inconclusive", "row": "b", "reason": "a control failed"}
    each = {x: candidate_row(inp=inp) for x, inp in inputs.items()}
    best = min(
        each,
        key=lambda x: (
            ROW_ORDER.index(each[x]["row"]),
            abs(inputs[x]["inside90"] - 90.0),
            inputs[x]["crps_point"],
        ),
    )
    out: dict[str, Any] = {
        "verdict": each[best]["verdict"],
        "row": each[best]["row"],
        "best_candidate": best,
        "candidates": each,
        "confirmatory_scored": all(i["k_inside90"] is not None for i in inputs.values()),
    }
    reached = {x for x, e in each.items() if e["row"] in ("d", "e")}
    if "Vcov" in each and each["Vcov"]["row"] not in ("d", "e") and reached - {"Vcov"}:
        names = ", ".join(sorted(reached - {"Vcov"}))
        out["cause_claim"] = (
            f"a coverage term did not close the gap and {names} did (scoped to these arms and "
            f"settings)"
        )
    return out


def cloud_verdict(
    *, contrast: dict[str, Any], crps_placebo: float, months_scored: int
) -> dict[str, Any]:
    """Return the verdict of one real-cloud arm against its permuted-cloud placebo over Tc.

    Args:
        contrast: CRPS(real) minus CRPS(placebo): its point and 99.4% interval.
        crps_placebo: The placebo's CRPS over the same months.
        months_scored: The number of Tc months scored.

    Returns:
        The verdict: `supported` (gain of at least 0.7% with the interval's upper bound below 0),
        `small gain` (the interval below 0 but the gain under 0.7%), `refuted` (the interval's lower
        bound above +0.7%), and `inconclusive` otherwise.
    """
    if months_scored == 0 or not contrast:
        return {"verdict": "inconclusive", "reason": "no Tc month is scored"}
    point = contrast["point"]
    low, high = contrast["interval"]
    threshold = paths.MARGIN_SHARE * crps_placebo
    if high < 0.0:
        verdict = "supported" if -point >= threshold else "small gain"
    elif low > threshold:
        verdict = "refuted"
    else:
        verdict = "inconclusive"
    return {
        "verdict": verdict,
        "gain_points": -point,
        "gain_share": -point / crps_placebo,
        "threshold_points": threshold,
        "interval": [low, high],
        "note": (
            "the interval lies above 0 but its lower bound is not above the margin; the plan maps "
            "no row to this case"
            if 0.0 < low <= threshold
            else ""
        ),
    }


def select_rule(*, table: dict[str, dict[str, float]]) -> dict[str, Any]:
    """Apply the selection rule to the forms' scores on block Z.

    Args:
        table: For each form, `crps_minus_cmed` (points), `inside90_mean_clamps`, and `crps`.

    Returns:
        The chosen form: the inside90 nearest 90% among forms whose CRPS minus C-med's is at most
        +0.05, ties to the lower CRPS. When no form is eligible the lowest-CRPS form is chosen and
        flagged.
    """
    eligible = [
        f for f, v in table.items() if v["crps_minus_cmed"] <= paths.SELECTION_CRPS_MARGIN_POINTS
    ]
    pool = eligible or list(table)
    key = (
        (lambda f: (abs(table[f]["inside90_mean_clamps"] - 90.0), table[f]["crps"]))
        if eligible
        else (lambda f: (table[f]["crps"], 0.0))
    )
    return {
        "form": min(pool, key=key),
        "eligible": eligible,
        "no_form_eligible": not eligible,
    }


# ---------------------------------------------------------------------------------------------
# Controls and checks.
# ---------------------------------------------------------------------------------------------


def median_checks(
    *, tables: dict[str, dict[datetime, pl.DataFrame]], months: list[date], scored: pl.DataFrame
) -> dict[str, float]:
    """Return the largest |q50(x) - q50(A2 at 13 levels)| in MW for each median-keeping arm.

    A2's 13-level table holds every half-hour of every run, so it is restricted to the scored rows.
    """
    out: dict[str, float] = {}
    for arm in MEDIAN_KEEPING:
        if arm not in tables:
            continue
        worst = 0.0
        for month in months:
            refit = month_refit(month=month)
            table = tables[arm][refit]
            base = rows_module.a2_table(refit=refit)
            both = table.select(*KEYS, "q50").join(
                base.select(*KEYS, a="q50"), on=KEYS, how="inner", validate="1:1"
            )
            assert both.height == table.height, f"{arm} {month}: a row has no A2 forecast"
            keys_of_month = scored.filter(pl.col("month_start") == month).select(*KEYS)
            unserved = keys_of_month.join(table.select(*KEYS), on=KEYS, how="anti")
            assert unserved.height == 0, f"{arm} {month}: {unserved.height} scored rows unserved"
            worst = max(worst, float(np.abs((both["q50"] - both["a"]).to_numpy()).max()))
        out[arm] = worst
    return out


def known_answer(*, table: dict[str, Any]) -> dict[str, Any]:
    """Compare B, MAE, and CRPS of E0, A2, and A2S over D and Y with experiment 796's facts."""
    reference = json.loads(FACTS_796.read_text())["arm_table"]
    out: dict[str, Any] = {}
    for arm in REFERENCE_ARMS:
        for block in ("D", "Y"):
            if block not in table[arm]:
                continue  # a smoke test scores one month
            for label in ("B", "MAE", "CRPS"):
                ours = table[arm][block][label]["point"]
                theirs = reference[arm][block][label]["point"]
                out[f"{arm}_{block}_{label}"] = {
                    "ours": ours,
                    "796": theirs,
                    "passed": abs(ours - theirs) <= paths.KNOWN_ANSWER_TOLERANCE,
                }
    return out


def step_statistics(
    *, rows: pl.DataFrame, tables: dict[datetime, pl.DataFrame], months: tuple[date, ...]
) -> dict[str, float]:
    """Return an arm's step statistics: the 99th percentile of d, and the edge ratio.

    d is the absolute change of the width q95 - q05 between two adjacent half-hours of one run
    divided by the mean width of the pair, where the mean width is at least 0.5 points of capacity.
    The edge ratio is the mean d of the pairs ending at a lead of 36, 60, ... hours divided by the
    mean d of the pairs ending 1 and 0.5 hours before and 0.5 and 1 hours after the edge.
    """
    half_hour = pl.duration(minutes=30)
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
    adjacent = same_run & ((pl.col("time") - pl.col("time").shift(1)) == half_hour)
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
    for offset in (-1.0, -0.5, 0.5, 1.0):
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
    *,
    rows: pl.DataFrame,
    tables: dict[str, dict[datetime, pl.DataFrame]],
    months: tuple[date, ...],
    arms: tuple[str, ...],
) -> dict[str, Any]:
    """Return every arm's step statistics and whether it passes experiment 806's rule."""
    stats = {
        arm: step_statistics(rows=rows, tables=tables[arm], months=months)
        for arm in ("A2", "A2S", "E0", *arms)
        if arm in tables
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


def controls() -> tuple[bool, bool]:
    """Return (controls pass, an invalidating check failed) from `checks.json`."""
    if not paths.CHECKS_PATH.exists():
        return False, False
    checks = json.loads(paths.CHECKS_PATH.read_text())
    invalid_keys = ("look_ahead", "environment", "folders_unchanged")
    control_keys = (
        "synthetic_known_answer",
        "synthetic_null",
        "positive_control",
        "q05_gradient",
        "verdict_mapping",
        "step_oracle",
        "parameter_counts",
        "median_control",
        "a2_known_answer",
    )
    invalid = any(k in checks and not checks[k]["passed"] for k in invalid_keys)
    ok = all(k in checks and checks[k]["passed"] for k in (*invalid_keys, *control_keys))
    return ok, invalid


# ---------------------------------------------------------------------------------------------
# Parts.
# ---------------------------------------------------------------------------------------------


def write_facts(*, name: str, facts: dict[str, Any]) -> None:
    """Write a facts file atomically."""
    paths.write_json_atomic(payload=facts, path=paths.SCORE_DIR / f"{name}.json")
    print(f"wrote {paths.SCORE_DIR / f'{name}.json'}", flush=True)


def file_sha(*, path: Path) -> str:
    """Return the SHA-256 of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def head_sha() -> str:
    """Return the git head of the code folder, or `unknown`."""
    result = subprocess.run(
        ["git", "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
        cwd=paths.CODE_DIR,
    )
    return result.stdout.strip() or "unknown"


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


def part_select(*, sites: list[str], months: list[date] | None = None) -> None:
    """Score the five loss forms and C-med on block Z and write the selected form.

    `months` is Z unless a smoke test names the one validation month it fitted.
    """
    months = months or list(paths.Z_MONTHS)
    refits = [month_refit(month=m) for m in months]
    rows = rows_module.scored_rows(refits=refits, sites=sites)
    arms = ("Cmed", *paths.SELECTION_ARMS)
    scores: dict[str, dict[str, float]] = {}
    for arm in arms:
        seeds = paths.SELECTION_SEEDS
        per_month = []
        for m in months:
            table = seed_table(arm=arm, month=m, seeds=seeds)
            stats = stats_module.arm_statistics(
                rows=rows.filter(pl.col("month_start") == m), served=table
            )
            per_month.append(
                {s: e795.mean_of(stats[s]) for s in ("crps", "inside90", "inside90_nm")}
            )
        scores[arm] = {
            s: float(np.mean([p[s] for p in per_month]))
            for s in ("crps", "inside90", "inside90_nm")
        }
    table = {
        arm.removeprefix("Sel"): {
            "crps": scores[arm]["crps"],
            "crps_minus_cmed": scores[arm]["crps"] - scores["Cmed"]["crps"],
            "inside90": scores[arm]["inside90"],
            "inside90_nm": scores[arm]["inside90_nm"],
            "inside90_mean_clamps": 0.5 * (scores[arm]["inside90"] + scores[arm]["inside90_nm"]),
        }
        for arm in paths.SELECTION_ARMS
    }
    choice = select_rule(table=table)
    payload = {
        "form": choice["form"],
        "rule": "inside90 nearest 90% (mean of the two clamps) among forms whose CRPS minus "
        "C-med's on Z is at most +0.05; ties to the lower CRPS",
        "block": [f"{m:%Y-%m}" for m in months],
        "seeds": paths.SELECTION_SEEDS,
        "table": table,
        "cmed_on_Z": scores["Cmed"],
        **{k: v for k, v in choice.items() if k != "form"},
    }
    paths.write_json_atomic(payload=payload, path=paths.SELECTED_FORM_PATH)
    print(f"selected form {choice['form']}; wrote {paths.SELECTED_FORM_PATH}", flush=True)


def part_trail(*, months: list[date] | None = None) -> None:
    """Build V-trail from C-med's tables.

    The factors are fitted on experiment 796's `daylight_rows` (the sun at least 5 degrees up) and
    applied to every R0 row.

    `months` is every fold unless a smoke test names the one validation month it fitted.
    """
    months = months or list(paths.FOLD_MONTHS)
    cmed = {
        month_refit(month=m): read_table(path=paths.arm_path(arm="Cmed", month=m)) for m in months
    }
    rebuilt, _ = stats_module.trail_tables(
        tables=cmed, names=paths.QUANTILES, clip_factor=paths.CLIP_FACTOR, first_fold=months[0]
    )
    for refit, table in rebuilt.items():
        paths.write_atomic(frame=table, path=trail_path(month=refit.date()), extra="trail")
    print(f"wrote V-trail for {len(rebuilt)} folds", flush=True)


def trail_reproduction(*, sites: list[str]) -> dict[str, Any]:
    """Rebuild A2S from A2's 11-level tables with the 13-level-capable code and compare CRPS over Y.

    Args:
        sites: The farms whose rows are scored.

    Returns:
        CRPS of the rebuilt tables and of experiment 796's stored A2S tables over Y, and whether
        they agree to 0.001.
    """
    seeds = e795.finished_seeds(families=("A2",))
    a2 = {r: e795.served(family="A2", refit=r, seeds=seeds) for r in paths.REFITS_795}
    rebuilt, _ = stats_module.trail_tables(
        tables=a2, names=paths.STORED_QUANTILES, clip_factor=1.0, first_fold=None
    )
    months = list(paths.Y_MONTHS)
    # The 7.13 check stays on R5 (experiment 796's rows) at the 11 stored levels.
    rows = e792.base_rows(refits=[month_refit(month=m) for m in months], sites=sites)
    values: dict[str, list[float]] = {"rebuilt": [], "stored": []}
    for m in months:
        refit = month_refit(month=m)
        sub = rows.filter(pl.col("month_start") == m)
        stored = read_table(path=arms796.arm_path(arm="A2S", refit=refit))
        for key, table in (("rebuilt", rebuilt[refit]), ("stored", stored)):
            stats = stats_module.arm_statistics(rows=sub, served=table)
            values[key].append(e795.mean_of(stats["crps"]))
    ours, theirs = float(np.mean(values["rebuilt"])), float(np.mean(values["stored"]))
    return {
        "crps_rebuilt": ours,
        "crps_stored_A2S": theirs,
        "passed": abs(ours - theirs) <= paths.KNOWN_ANSWER_TOLERANCE,
    }


def a2_rebuilt_tables() -> dict[datetime, pl.DataFrame]:
    """Return A2S rebuilt by experiment 796's rule from the re-predicted 11-level A2 tables."""
    a2 = {r: read_table(path=paths.a2_stored_levels_path(refit=r)) for r in paths.REFITS_795}
    rebuilt, _ = stats_module.trail_tables(
        tables=a2, names=paths.STORED_QUANTILES, clip_factor=1.0, first_fold=None
    )
    return rebuilt


def reference_missing(
    *, rows: pl.DataFrame, tables: dict[str, dict[datetime, pl.DataFrame]], months: list[date]
) -> dict[str, dict[str, dict[str, float]]]:
    """Return, per reference arm and month, the R0 rows its stored table lacks.

    Args:
        rows: The R0 rows.
        tables: The stored tables of the reference arms E0, A2, and A2S, keyed by refit.
        months: The origin months to count.

    Returns:
        By arm and month: the R0 rows, the rows with the sun 0 to 5 degrees up, the rows the table
        lacks, and the lacking share of R0.
    """
    out: dict[str, dict[str, dict[str, float]]] = {}
    for arm in REFERENCE_ARMS:
        if arm not in tables:
            continue
        out[arm] = {}
        for month in months:
            sub = rows.filter(pl.col("month_start") == month)
            table = tables[arm][month_refit(month=month)]
            low = sub.filter(pl.col("elevation_deg") < paths.R5_ELEVATION_DEG)
            lacking = stats_module.missing_share(rows=sub, table=table)
            out[arm][f"{month:%Y-%m}"] = {
                "r0_rows": float(sub.height),
                "r0_rows_below_5_degrees": float(low.height),
                "rows_below_5_degrees_present": float(
                    low.height
                    - round(stats_module.missing_share(rows=low, table=table) * low.height)
                ),
                "r0_rows_lacking": float(round(lacking * sub.height)),
                "r0_share_lacking": lacking,
            }
    return out


def complete_references(  # noqa: PLR0912
    *, rows: pl.DataFrame, tables: dict[str, dict[datetime, pl.DataFrame]], months: list[date]
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Return R0 rows that every reference table covers, and a report of what was replaced.

    A2's stored table lacks rows when the re-predicted 11-level table has them: the re-predicted
    table is used then. A2S is rebuilt by experiment 796's rule from the re-predicted A2 when its
    stored table lacks rows. E0 cannot be rebuilt: a month where E0 lacks more than
    `MAX_MISSING_R0_SHARE` of R0 raises, and a smaller lack drops those rows for every arm.

    Args:
        rows: The R0 rows.
        tables: Each reference arm's stored table per refit.
        months: The origin months to cover.

    Returns:
        The R0 rows that every reference table covers, and the report of what was replaced.

    Raises:
        ValueError: If the stored E0 table lacks more than 0.1% of R0 in some month.
    """
    report: dict[str, Any] = {"replaced": {}, "dropped_rows": 0}
    before = reference_missing(rows=rows, tables=tables, months=months)
    rebuilt: dict[datetime, pl.DataFrame] | None = None
    for arm in ("A2", "A2S"):
        if arm not in tables:
            continue
        for month in months:
            refit = month_refit(month=month)
            if before[arm][f"{month:%Y-%m}"]["r0_share_lacking"] <= 0.0:
                continue
            if arm == "A2":
                tables[arm][refit] = read_table(path=paths.a2_stored_levels_path(refit=refit))
            else:
                rebuilt = rebuilt or a2_rebuilt_tables()
                tables[arm][refit] = rebuilt[refit]
            report["replaced"].setdefault(arm, []).append(f"{month:%Y-%m}")
    for month in months:
        refit = month_refit(month=month)
        if "E0" not in tables:
            break
        share = before["E0"][f"{month:%Y-%m}"]["r0_share_lacking"]
        if share > paths.MAX_MISSING_R0_SHARE:
            msg = f"E0 {month:%Y-%m}: the stored table lacks {share:.3%} of R0 (limit 0.1%)"
            raise ValueError(msg)
    keep = rows
    for arm in tables:
        if arm not in REFERENCE_ARMS:
            continue
        for month in months:
            table = tables[arm][month_refit(month=month)].select(*KEYS).unique()
            sub = keep.filter(pl.col("month_start") == month)
            lacking = sub.join(table, on=KEYS, how="anti").select(*KEYS)
            if lacking.height:
                keep = keep.join(lacking, on=KEYS, how="anti")
    report["dropped_rows"] = rows.height - keep.height
    report["missing_before"] = before
    return keep, report


def reference_count_check(
    *, rows: pl.DataFrame, tables: dict[str, dict[datetime, pl.DataFrame]]
) -> dict[str, Any]:
    """Step 1 check: count R0 rows with the sun 0 to 5 degrees up in each stored reference table.

    The check fails for a reference whose stored table lacks more than 0.1% of R0 in any month.
    """
    months = [m for m in paths.Y_MONTHS if month_refit(month=m) in tables["A2"]]
    counts = reference_missing(rows=rows, tables=tables, months=months)
    failing = {
        arm: [m for m, v in per.items() if v["r0_share_lacking"] > paths.MAX_MISSING_R0_SHARE]
        for arm, per in counts.items()
    }
    return {
        "counts": counts,
        "limit_share_of_r0": paths.MAX_MISSING_R0_SHARE,
        "months_over_limit": failing,
        "passed": not any(failing.values()),
        "e0_passed": not failing.get("E0"),
    }


def part_step1(*, sites: list[str]) -> None:
    """Write the diagnostics that need no fit, and the cloud list Tc."""
    refits = list(paths.ALL_REFITS)
    rows = rows_module.calibration_rows(refits=refits, sites=sites)
    folds = paths.FOLD_MONTHS
    tc = rows_module.tc_months(rows=rows, folds=folds)
    paths.write_json_atomic(
        payload={"folds": tc, "tc": [m for m, v in tc.items() if v["in_tc"]]}, path=paths.TC_PATH
    )
    coverage: dict[str, Any] = {}
    for fold in folds:
        train, stop, test = rows_module.split_fold(rows=rows, fold_month=fold)
        pool = pl.concat([train, stop])
        entry: dict[str, float] = {}
        for name, frame in (("training_rows", pool), ("scored_rows", test)):
            stats = stats_module.arm_statistics(
                rows=frame,
                served=frame.select(*KEYS, "new_mw", "mean_mw", *paths.QUANTILES),
            )
            for clip_stat in ("inside90", "inside90_nm", "inside90_cap"):
                entry[f"A2_{name}_{clip_stat}"] = e795.mean_of(stats[clip_stat])
        coverage[f"{fold:%Y-%m}"] = entry
    months = list(paths.Y_MONTHS)
    tables = build_source(months=months, arms=("E0", "A2", "A2S"))
    scored = rows_module.scored_rows(refits=[month_refit(month=m) for m in months], sites=sites)
    count_check = reference_count_check(rows=scored, tables=tables)
    scored, replaced = complete_references(rows=scored, tables=tables, months=months)
    ref_coverage = {
        arm: {
            clip_stat: e795.mean_of(
                pl.concat(
                    [
                        stats_module.arm_statistics(
                            rows=scored.filter(pl.col("month_start") == m),
                            served=tables[arm][month_refit(month=m)],
                        )
                        for m in months
                    ]
                )[clip_stat]
            )
            for clip_stat in ("inside90", "inside90_nm", "inside90_cap")
        }
        for arm in tables
    }
    zero = rows_module.zero_report(rows=rows)
    by_month_and_band = (
        rows.with_columns(band=stats_module.band_expression(), r5_flag=pl.col("r5"))
        .group_by(pl.col("month_start").dt.strftime("%Y-%m").alias("month"), "band")
        .agg(rows=pl.len(), r5_rows=pl.col("r5_flag").sum())
        .sort("month", "band")
        .to_dicts()
    )
    write_facts(
        name="step1",
        facts={
            "tc": tc,
            "a2_coverage_by_fold": coverage,
            "reference_arm_coverage_over_Y_on_R0": ref_coverage,
            "reference_r0_count_check": count_check,
            "reference_completion": replaced,
            "exact_zero_rows": zero,
            "rows": rows.height,
            "r0_and_r5_rows_by_month_and_band": by_month_and_band,
            "code_head": head_sha(),
        },
    )
    if not count_check["e0_passed"]:
        print("step 1 check failed: the stored E0 table lacks over 0.1% of R0", flush=True)
        raise SystemExit(paths.FAILURE_EXIT_CODE)


def read_tc() -> list[date]:
    """Return the Tc months committed by step 1.

    Returns:
        The first day of each Tc month.

    Raises:
        FileNotFoundError: If step 1 has not written `tc_months.json`.
    """
    data = json.loads(paths.TC_PATH.read_text())
    return [date.fromisoformat(f"{m}-01") for m in data["tc"]]


def verdict_inputs(
    *,
    arm: str,
    block: tuple[date, ...],
    stats: stats_module.Contrasts807,
    rows: pl.DataFrame,
    table: dict[str, Any],
    contrasts: dict[str, Any],
    step_pass: bool,
) -> dict[str, Any]:
    """Return the numbers that `candidate_row` reads for one candidate on its block (K unscored)."""
    name = "YZ" if arm == "Vcov" else "Y"
    entry = table[arm][name]
    cmed = table["Cmed"][name]
    lofo = stats_module.farm_leave_out(rows=rows, arm=arm, ref="Cmed", months=block)
    return {
        "block": name,
        "inside90": entry["inside90"]["point"],
        "inside90_nm": entry["inside90_nm_clip"]["point"],
        "cmed_inside90": cmed["inside90"]["point"],
        "cmed_inside90_nm": cmed["inside90_nm_clip"]["point"],
        "crps_point": entry["CRPS"]["point"],
        "crps_interval": contrasts[arm]["crps_vs_Cmed"]["interval"],
        "margin": paths.MARGIN_SHARE * cmed["CRPS"]["point"],
        "above99": entry["share_above_q99"]["point"],
        "step_pass": step_pass,
        "k_inside90": None,
        "lofo_inside90": lofo["inside90_ranked"],
        "lofo_inside90_nm": lofo["inside90_nm_ranked"],
        "lofo": lofo,
    }


def candidate_contrasts(
    *, stats: stats_module.Contrasts807, tc: list[date], part: str
) -> dict[str, Any]:
    """Return the contrasts of every candidate and cloud arm (99.4% and descriptive intervals)."""
    out: dict[str, Any] = {}
    level = paths.CANDIDATE_LEVEL
    for arm in paths.CANDIDATES:
        block = paths.YZ_MONTHS if arm == "Vcov" else paths.Y_MONTHS
        entry: dict[str, Any] = {
            "crps_vs_Cmed": stats_module.contrast(
                stats=stats, x=arm, ref="Cmed", months=block, level=level, stat="crps"
            ),
            "inside90_vs_Cmed": stats_module.contrast(
                stats=stats, x=arm, ref="Cmed", months=block, level=level, stat="inside90"
            ),
            "crps_vs_Cmed_975": stats_module.contrast(
                stats=stats, x=arm, ref="Cmed", months=block, level=97.5, stat="crps"
            ),
            "bias_minus_Cmed_D": stats_module.contrast(
                stats=stats, x=arm, ref="Cmed", months=paths.D_MONTHS, level=95.0, stat="bias"
            ),
        }
        for ref in CONTRAST_REFS:
            entry[f"crps7_vs_{ref}_Y"] = stats_module.contrast(
                stats=stats, x=arm, ref=ref, months=paths.Y_MONTHS, level=95.0, stat="crps7"
            )
        out[arm] = entry
    out["Vcov_nm_month_ablation_Y"] = stats_module.contrast(
        stats=stats, x="VcovNM", ref="Vcov3", months=paths.Y_MONTHS, level=95.0, stat="crps"
    )
    out["cloud"] = {}
    for real, placebo in paths.CLOUD_PAIRS.items():
        months = tuple(m for m in tc if m in paths.Y_MONTHS or part == "confirm")
        crps = stats_module.contrast(
            stats=stats, x=real, ref=placebo, months=months, level=paths.CLOUD_LEVEL, stat="crps"
        )
        coverage = stats_module.contrast(
            stats=stats, x=real, ref=placebo, months=months, level=95.0, stat="inside90"
        )
        pos = stats.pos(months=months)
        crps_placebo = float(stats.stat(stats.point, placebo, "crps", pos)) if pos else float("nan")
        out["cloud"][real] = {
            "months": [f"{m:%Y-%m}" for m in months],
            "crps_real_minus_placebo": crps,
            "inside90_real_minus_placebo": coverage,
            "verdict": cloud_verdict(
                contrast=crps, crps_placebo=crps_placebo, months_scored=len(pos)
            ),
        }
    return out


def control_806(*, stats: stats_module.Contrasts807) -> dict[str, Any]:
    """Return the 13-level C-med against 806's stored C-med on their 7 shared levels."""
    out: dict[str, Any] = {}
    for name, months in (("Y", paths.Y_MONTHS), ("D", paths.D_MONTHS), ("K", paths.K_MONTHS)):
        pos = stats.pos(months=months)
        if not pos:
            continue
        ours = {
            "crps7_nm_clip": float(stats.stat(stats.point, "Cmed", "crps7_nm", pos)),
            "crps7_prod_clip": float(stats.stat(stats.point, "Cmed", "crps7", pos)),
            "inside90_nm_clip": float(stats.stat(stats.point, "Cmed", "inside90_nm", pos)),
            "inside90_prod_clip": float(stats.stat(stats.point, "Cmed", "inside90", pos)),
        }
        theirs = {
            "crps7": float(stats.stat(stats.point, "C806", "crps7", pos)),
            "inside90": float(stats.stat(stats.point, "C806", "inside90", pos)),
        }
        out[name] = {
            "807_Cmed": ours,
            "806_Cmed": theirs,
            "crps7_difference_nm_clip": ours["crps7_nm_clip"] - theirs["crps7"],
            "inside90_difference_nm_clip": ours["inside90_nm_clip"] - theirs["inside90"],
            "inside90_difference_prod_clip": ours["inside90_prod_clip"] - theirs["inside90"],
        }
    return out


def per_month_and_season(
    *, stats: stats_module.Contrasts807, arms: tuple[str, ...]
) -> dict[str, Any]:
    """Return each arm's inside90 and CRPS by origin month and by season."""
    out: dict[str, Any] = {"by_month": {}, "by_season": {}}
    for arm in arms:
        out["by_month"][arm] = {}
        for month in paths.FOLD_MONTHS:
            if e795.INDEX_OF[month] not in stats.where:
                continue
            i = stats.where[e795.INDEX_OF[month]]
            out["by_month"][arm][f"{month:%Y-%m}"] = {
                "inside90": float(stats.point[i, stats.col[f"inside90_{arm}"]]),
                "CRPS": float(stats.point[i, stats.col[f"crps_{arm}"]]),
                "MAE": float(stats.point[i, stats.col[f"abs_{arm}"]]),
            }
        out["by_season"][arm] = {}
        for season, month_numbers in paths.SEASONS.items():
            ms = tuple(m for m in paths.Y_MONTHS if m.month in month_numbers)
            pos = stats.pos(months=ms)
            if pos:
                out["by_season"][arm][season] = {
                    "inside90": float(stats.stat(stats.point, arm, "inside90", pos)),
                    "CRPS": float(stats.stat(stats.point, arm, "crps", pos)),
                }
    return out


def a2s_rebuild_check(
    *, stored: dict[datetime, pl.DataFrame], months: list[date]
) -> dict[str, Any]:
    """Compare A2S rebuilt by experiment 796's rule with the stored A2S on the rows both hold.

    The rebuilt tables come from the re-predicted 11-level A2 (factors fitted on 796's rows with
    the sun at least 5 degrees up, applied to every R0 row). A smoke test has only some A2
    refits, so its check is recorded and not enforced.

    Args:
        stored: The stored A2S table of each refit, before `complete_references` replaces any.
        months: The origin months scored.

    Returns:
        By month: the shared rows and the largest gap as a share of `new_mw`; and `passed`.
    """
    refits = [r for r in paths.REFITS_795 if paths.a2_stored_levels_path(refit=r).exists()]
    a2 = {r: read_table(path=paths.a2_stored_levels_path(refit=r)) for r in refits}
    rebuilt, _ = stats_module.trail_tables(
        tables=a2, names=paths.STORED_QUANTILES, clip_factor=1.0, first_fold=None
    )
    per_month: dict[str, Any] = {}
    for month in months:
        refit = month_refit(month=month)
        if refit not in rebuilt:
            continue
        joined = stored[refit].join(
            rebuilt[refit], on=KEYS, how="inner", suffix="_rebuilt", validate="1:1"
        )
        gap = max(
            float(
                joined.select(
                    ((pl.col(q) - pl.col(f"{q}_rebuilt")).abs() / pl.col("new_mw")).max()
                ).item()
            )
            for q in paths.STORED_QUANTILES
        )
        per_month[f"{month:%Y-%m}"] = {
            "shared_rows": joined.height,
            "stored_rows": stored[refit].height,
            "max_gap_share_of_new_mw": gap,
        }
    worst = max((v["max_gap_share_of_new_mw"] for v in per_month.values()), default=0.0)
    enforced = not paths.SMOKE
    return {
        "per_month": per_month,
        "tolerance": paths.A2S_REBUILD_TOLERANCE,
        "enforced": enforced,
        "passed": (worst <= paths.A2S_REBUILD_TOLERANCE) or not enforced,
    }


def clip_diagnostic(*, rows: pl.DataFrame, months: list[date]) -> dict[str, Any]:
    """Score C-med-806clip (1.0 times `new_mw` for bases and outputs) against C-med on its folds.

    The two arms are scored on the same R0 rows of each fold in `CLIP_FOLDS` that is among
    `months`. The difference separates the clip effect from the level-set effect: C-med-806clip
    reproduces 806's clip at 13 levels, C-med uses the 1.025 clip. Point estimates only.
    """
    out: dict[str, Any] = {}
    for month in paths.CLIP_FOLDS:
        if month not in months:
            continue
        path = paths.arm_path(arm="Cmed806clip", month=month)
        if not path.exists():
            continue
        sub = rows.filter(pl.col("month_start") == month).select(
            *KEYS, "cap_mw", "actual", "elevation_deg"
        )
        entry: dict[str, Any] = {}
        for arm, table in (
            ("Cmed", read_table(path=paths.arm_path(arm="Cmed", month=month))),
            ("Cmed806clip", read_table(path=path)),
        ):
            stats = stats_module.arm_statistics(rows=sub, served=table)
            entry[arm] = {
                s: e795.mean_of(stats[s])
                for s in ("crps", "crps7", "crps7_nm", "inside90", "inside90_nm", "above99")
            }
        out[f"{month:%Y-%m}"] = entry
    return out


def reference_cap_check(*, tables: dict[str, dict[datetime, pl.DataFrame]]) -> dict[str, float]:
    """Return the largest q99 / new_mw of each stored reference table (at most 1.0 if capped)."""
    out: dict[str, float] = {}
    for arm in REFERENCE_ARMS:
        if arm not in tables:
            continue
        out[arm] = max(
            float(t.select((pl.col("q99") / pl.col("new_mw")).max()).item())
            for t in tables[arm].values()
        )
    return out


def loaded_y_months(*, months: list[date]) -> tuple[date, ...]:
    """Return the Y months among `months` (a smoke test loads only its validation month)."""
    return tuple(m for m in paths.Y_MONTHS if m in months)


def run_part(*, part: str, sites: list[str], months: list[date]) -> None:  # noqa: PLR0915
    """Score the development or the confirmatory block and write its facts file."""
    paths.assert_environment()
    tc = read_tc()
    tc_sha = file_sha(path=paths.TC_PATH)
    tables = build_source(months=months)
    refits = [month_refit(month=m) for m in months]
    rows = rows_module.scored_rows(refits=refits, sites=sites)
    rebuild = a2s_rebuild_check(stored=tables["A2S"], months=months)
    reference_caps = reference_cap_check(tables=tables)
    rows, completion = complete_references(rows=rows, tables=tables, months=months)
    # The rebuild check decides the verdict only when a rebuilt A2S was used in scoring; otherwise
    # it is recorded alone, because a grid-search factor can flip on a tiny re-prediction gap.
    rebuild["decides_verdict"] = "A2S" in completion["replaced"]
    rebuild_ok = bool(rebuild["passed"] or not rebuild["decides_verdict"])
    rows = stats_module.add_statistics(rows=rows, tables=tables, months=months)
    arms = tuple(tables)
    print(f"R0 rows: {rows.height:,}; arms {arms}", flush=True)
    stats = stats_module.Contrasts807(rows=rows, arms=arms)
    # Experiment 806's stored C-med covers R5 rows only, so it is scored on R5 and never on R0.
    r5_rows = stats_module.add_statistics(
        rows=rows.filter(pl.col("r5")),
        tables=build_source(months=months, arms=("C806",)),
        months=months,
    )
    r5_arms = (*arms, "C806")
    r5_stats = stats_module.Contrasts807(rows=r5_rows, arms=r5_arms)
    blocks = {n: b for n, b in paths.BLOCKS.items() if n != "Z"}
    ok, invalid = controls()
    facts: dict[str, Any] = {
        "part": part,
        "head_sha": head_sha(),
        "rng_seed": paths.RNG_SEED,
        "rows": rows.height,
        "r5_rows": r5_rows.height,
        "row_set": "R0 (the sun above the horizon); the r5_* entries are R5 (806's rows)",
        "reference_completion": completion,
        "reference_clip_note": REFERENCE_CAP_NOTE,
        "reference_max_q99_over_new_mw": reference_caps,
        "a2s_rebuild_check": rebuild,
        "clip_diagnostic_Cmed_806clip": clip_diagnostic(rows=rows, months=months),
        "months": [f"{m:%Y-%m}" for m in months],
        "tc_months": [f"{m:%Y-%m}" for m in tc],
        "tc_file_sha256": tc_sha,
        "selected_form": paths.selected_form(),
        "clip_primary": "1.025 times new_mw; sensitivities 1.0 times new_mw and the stored "
        "effective capacity",
        "medians_max_abs_difference_mw": median_checks(tables=tables, months=months, scored=rows),
    }
    facts["arm_table"] = stats_module.arm_table(
        stats=stats,
        arms=arms,
        blocks={n: b for n, b in blocks.items() if n in ("Y", "Y10", "D", "YZ", "K")},
    )
    facts["r5_arm_table"] = stats_module.arm_table(
        stats=r5_stats,
        arms=r5_arms,
        blocks={n: b for n, b in blocks.items() if n in ("Y", "Y10", "D", "YZ", "K")},
    )
    facts["by_elevation_band"] = stats_module.band_table(rows=rows, arms=arms)
    facts["contrasts"] = candidate_contrasts(stats=stats, tc=tc, part=part)
    facts["r5_contrasts"] = candidate_contrasts(stats=r5_stats, tc=tc, part=part)
    facts["control_806"] = control_806(stats=r5_stats)
    facts.update(per_month_and_season(stats=stats, arms=arms))
    medians_ok = all(
        v <= paths.EQUALITY_TOLERANCE for v in facts["medians_max_abs_difference_mw"].values()
    )
    if part == "dev":
        facts["known_answer"] = known_answer(table=facts["r5_arm_table"])
        steps = step_checks(
            rows=rows,
            tables=tables,
            months=loaded_y_months(months=months),
            arms=(*paths.CANDIDATES, "Cmed"),
        )
        facts["step"] = steps
        facts["trail_reproduction"] = trail_reproduction(sites=sites)
        facts["clip_binding_A2_median"] = {
            f"{m:%Y-%m}": stats_module.clip_binding(
                table=rows_module.a2_table(refit=month_refit(month=m))
            )
            for m in months
        }
        if paths.SMOKE and not all(b in facts["arm_table"]["Cmed"] for b in ("Y", "YZ")):
            # A smoke test scores one validation month, so the blocks the verdict reads are absent.
            facts["smoke_note"] = "the verdict blocks are absent; no verdict is formed"
            write_facts(name="facts_dev", facts=facts)
            return
        inputs = {
            x: verdict_inputs(
                arm=x,
                block=paths.YZ_MONTHS if x == "Vcov" else paths.Y_MONTHS,
                stats=stats,
                rows=rows,
                table=facts["arm_table"],
                contrasts=facts["contrasts"],
                step_pass=bool(steps[x]["passed"]),
            )
            for x in paths.CANDIDATES
        }
        facts["verdict_inputs"] = inputs
        all_known = all(v["passed"] for v in facts["known_answer"].values())
        controls_ok = (
            ok and all_known and medians_ok and facts["trail_reproduction"]["passed"] and rebuild_ok
        )
        facts["decision_interim"] = decide(inputs=inputs, controls_ok=controls_ok, invalid=invalid)
    else:
        dev = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
        inputs = dev["verdict_inputs"]
        for x in paths.CANDIDATES:
            inputs[x]["k_inside90"] = facts["arm_table"][x]["K"]["inside90"]["point"]
            inputs[x]["k_inside90_nm"] = facts["arm_table"][x]["K"]["inside90_nm_clip"]["point"]
        facts["k_crps_vs_Cmed"] = {
            x: stats_module.contrast(
                stats=stats, x=x, ref="Cmed", months=paths.K_MONTHS, level=95.0, stat="crps"
            )
            for x in paths.CANDIDATES
        }
        all_known = all(v["passed"] for v in dev["known_answer"].values())
        controls_ok = (
            ok and all_known and medians_ok and dev["trail_reproduction"]["passed"] and rebuild_ok
        )
        facts["decision"] = decide(inputs=inputs, controls_ok=controls_ok, invalid=invalid)
    write_facts(name=f"facts_{'dev' if part == 'dev' else 'confirm'}", facts=facts)


def main() -> None:
    """Parse the options and run one part."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part",
        choices=("step1", "select", "trail", "dev", "confirm"),
        required=True,
    )
    parser.add_argument("--sites", nargs="+", default=None)
    parser.add_argument("--months", nargs="+", default=None, help="Origin months, YYYY-MM.")
    args = parser.parse_args()
    paths.assert_environment()
    sites = args.sites or pv_sites()["site"].to_list()
    if args.part == "step1":
        part_step1(sites=sites)
    elif args.part == "select":
        part_select(
            sites=sites,
            months=[date.fromisoformat(f"{m}-01") for m in args.months] if args.months else None,
        )
    elif args.part == "trail":
        part_trail(
            months=[date.fromisoformat(f"{m}-01") for m in args.months] if args.months else None
        )
    else:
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
