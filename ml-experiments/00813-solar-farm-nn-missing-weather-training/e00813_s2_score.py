r"""Score stage 2 of experiment 813 (EXPLORATORY): calibrated arm A on masked weather.

Every number this script writes is labelled EXPLORATORY: stage 2 is not part of the pre-registered
verdict. The scored forecast is arm A's five-seed mean, calibrated by the V-clean calibrator of
`e00813_s2_cal.py`, on the rows that stage 1 scored. The benchmark is the power-climatology fallback
F. The lines follow stage 1's judge (J1 and J2 against F per lead day on the whole-run, cut-off,
short-run, and cells patterns; the width ratio of the whole-run to the full-weather forecast), with
the J4 bound at 0.98 for lead days 8 to 14, and the coverage target of 85 to 95% inside the 5% to
95% band on the masked rows. The 14 decisive months and the confirmatory month 2026-11 are scored
separately. `--december` scores the December runs; `--reproduce-812` first checks that experiment
812's published December shares (96.449% inside and 1.888% below q01 over 9,801 rows and 14 valid
days) come back from its stored forecasts.

    PYTHONPATH=<as for e00813_s2_cal.py, plus the folders of experiments 808 and 812> \
        OMP_NUM_THREADS=1 .venv/bin/python e00813_s2_score.py [--december | --reproduce-812]
"""

import argparse
import json
import os
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00813_common as paths
import e00813_s2_cal as s2
import e00813_score as s1
import numpy as np
import polars as pl

LABEL: Final[str] = "EXPLORATORY (not part of the pre-registered verdict)"
J4_BOUND_LATE: Final[float] = 0.98
"""The stage 2 lower bound of the whole-run to full-weather width ratio at lead days 8 to 14."""
COVERAGE_RANGE: Final[tuple[float, float]] = (0.85, 0.95)
CONFIRMATORY: Final[datetime] = datetime(2026, 11, 1, tzinfo=UTC)
DECEMBER_FIRST_RUN: Final[datetime] = datetime(2026, 11, 28, tzinfo=UTC)
DECEMBER_FIRST_VALID: Final[datetime] = datetime(2026, 12, 1, tzinfo=UTC)
DECEMBER_LAST_VALID_812: Final[datetime] = datetime(2026, 12, 14, 14, 0, tzinfo=UTC)
"""The last valid time that experiment 812's December check scored.

Experiment 812 stored no cutoff, and its scorer reads observed power live, so the cutoff is the
valid time at which the rows of its scored runs number exactly its published 9,801 (14 valid
days). Valid times after it are scored separately, as a later December day.
"""
DECEMBER_MIN_DAYS: Final[int] = 10
DECEMBER_MIN_FARMS: Final[int] = 4
DECEMBER_MIN_SHARE: Final[float] = 0.5
SHARE_LIMIT: Final[float] = 1.5
"""Experiment 812's December limit on the share below q01 and above q99, in percent."""
TAIL_LIMIT: Final[float] = SHARE_LIMIT / 100.0
"""The same limit as a fraction, for the per-lead-day lines."""
DECISIVE_REFITS: Final[tuple[datetime, ...]] = tuple(s2.FOLD_REFITS[:14])
"""The 14 decisive refits, 2025-09 to 2026-10."""
STAGE1_JUDGE: Final[str] = "stage1_judge.json"
STAGE1_CONFIRMATORY: Final[str] = "stage1_confirmatory_2026-11.json"
PINNED_807_COMMIT: Final[str] = "cb90043ba8ba93d3efc36e5187969a513562ba9e"
SEED_NOTE: Final[str] = (
    "The December calibrator trains on five-seed means of arm A's forecasts (the 26 refit months) "
    "and is applied to the ten-seed means of the December refit."
)
COVERAGE_NOTE: Final[str] = (
    "COVERAGE_* summaries include the cells patterns; stage 1's COVERAGE excluded them. "
    "The *_excluding_cells summaries match stage 1's cell set."
)
REPRODUCTION: Final[dict[str, float]] = {"inside90": 96.449, "below01": 1.888, "rows": 9801.0}
REPRODUCTION_DAYS: Final[int] = 14
SYSTEMS: Final[tuple[str, ...]] = ("cal_whole", "A_raw_whole")
"""The two forecasts judged against F on the masked patterns: calibrated and uncalibrated arm A."""
SCORE_DIR: Final[Path] = s2.STAGE2_DIR / "scores"


def keep_mask(*, base: pl.DataFrame, december: bool, later: bool = False) -> np.ndarray:
    """Return the rows with an observed power (and, for December, experiment 812's scored runs).

    With `later` True (December only), return the rows after experiment 812's last valid time
    instead of the rows up to it.
    """
    keep = (base["y"].is_not_null() & base["y"].is_finite()).to_numpy()
    if december:
        window = (
            base["time"] > DECEMBER_LAST_VALID_812
            if later
            else (base["time"] <= DECEMBER_LAST_VALID_812)
        )
        keep &= (
            (base["init_time"] >= DECEMBER_FIRST_RUN)
            & (base["time"] >= DECEMBER_FIRST_VALID)
            & window
        ).to_numpy()
    return keep


def write_json_new(*, payload: Any, path: Path) -> None:
    """Write a JSON score file; refuse to overwrite one, so each month is scored once.

    Args:
        payload: The object to write as JSON.
        path: The file to write.

    Raises:
        FileExistsError: If `path` exists.
    """
    if path.exists():
        msg = f"{path} exists; a stage 2 score file is never overwritten"
        raise FileExistsError(msg)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=float))
    tmp.rename(path)


def load_fold(
    *,
    fold: datetime,
    a_seeds: tuple[int, ...],
    c_seeds: tuple[int, ...],
    december: bool = False,
    later: bool = False,
) -> s1.Rows:
    """Return one fold's rows with arm A raw and calibrated, control C, and the fallback F.

    Args:
        fold: The fold's refit.
        a_seeds: The arm A seeds.
        c_seeds: The control C seeds.
        december: True to keep only the rows that experiment 812's December check scores (runs of
            2026-11-28 onward, valid times from 2026-12-01).
        later: True (with `december`) to keep the valid times after experiment 812's last one
            instead of the rows up to it.

    Returns:
        The rows with `A_raw_<config>`, `cal_<config>`, `C_full`, and `F` quantiles (fractions of
        `new_mw`, sorted, capped).

    Raises:
        AssertionError: If the calibrated table covers other rows than the fits.
    """
    a_tables = [pl.read_parquet(s2.fit_table_path(refit=fold, seed=s)) for s in a_seeds]
    c_tables = [pl.read_parquet(s2.fit_table_path(refit=fold, seed=s, arm="C")) for s in c_seeds]
    calibrated = pl.read_parquet(s2.fold_path(fold=fold))
    base = a_tables[0].select("series", "init_time", "time", "lead_hours", "y", "new_mw")
    others = [(f"arm A seed {s}", t) for s, t in zip(a_seeds, a_tables, strict=True)]
    others += [(f"control C seed {s}", t) for s, t in zip(c_seeds, c_tables, strict=True)]
    for name, other in [("calibrated", calibrated), *others]:
        if not other.select("series", "init_time", "time").equals(
            base.select("series", "init_time", "time")
        ):
            msg = f"fold {fold:%Y-%m-%d}: the {name} table covers different rows than arm A"
            raise AssertionError(msg)
    keep = keep_mask(base=base, december=december, later=later)
    systems: dict[str, np.ndarray] = {}
    for config in paths.CONFIGS:
        systems[f"A_raw_{config}"] = s1.seed_mean(tables=a_tables, config=config)
        cols = [f"cal_{config}_{q}" for q in s2.QUANTILES]
        systems[f"cal_{config}"] = np.sort(
            np.minimum(calibrated.select(cols).to_numpy().astype(np.float64), paths.QUANTILE_CAP),
            axis=1,
        )
    systems["C_full"] = s1.seed_mean(tables=c_tables, config="full")
    if december:
        c_cols = [f"cal_{s2.CONTROL_CONFIG}_{q}" for q in s2.QUANTILES]
        systems[f"cal_{s2.CONTROL_CONFIG}"] = np.sort(
            np.minimum(calibrated.select(c_cols).to_numpy().astype(np.float64), paths.QUANTILE_CAP),
            axis=1,
        )
    systems["F"] = s1.fallback_quantiles(refit=fold, keys=base)
    series = base["series"].to_numpy()
    farm = np.searchsorted(np.unique(series), series)
    return s1.Rows(
        refit=fold,
        lead=base["lead_hours"].to_numpy()[keep],
        y=base["y"].to_numpy()[keep],
        valid_day=base["time"].dt.date().cast(pl.Int32).to_numpy()[keep],
        run_day=s1.masks.day_number(init_time=base["init_time"].to_numpy())[keep],
        farm=farm[keep],
        stale_valid=np.ones(int(keep.sum()), dtype=bool),
        systems={k: v[keep] for k, v in systems.items()},
    )


def judge_against_fallback(
    *,
    system: str,
    losses: dict[str, dict[str, np.ndarray]],
    patterns: dict[str, np.ndarray],
    lead_day: np.ndarray,
    blocks: np.ndarray,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Return J1, J2, and the coverage flag of one system against F, per pattern and lead day.

    J1 passes when the upper deciding bound of the paired CRPS difference to F is at most 1% of
    F's CRPS. J2 passes when the calibration error is at most F's plus 0.015. The coverage flag
    passes when the share inside the 5% to 95% band lies in 85% to 95%. Cells with fewer than
    `s1.MIN_ROWS` rows are listed and not judged.
    """
    out: dict[str, dict[str, Any]] = {}
    low: list[str] = []
    lo_cov, hi_cov = COVERAGE_RANGE
    for pattern, rows in patterns.items():
        for day in range(1, s1.N_LEAD_DAYS + 1):
            sel = rows & (lead_day == day)
            if sel.sum() < s1.MIN_ROWS:
                low.append(f"{pattern}|{day}")
                continue
            diff = losses[system]["crps"] - losses["F"]["crps"]
            point, deciding, _ = s1.block_bootstrap(
                blocks=blocks[sel], numerator=diff[sel], denominator=None
            )
            f_crps = float(losses["F"]["crps"][sel].mean())
            err_x = s1.calibration_error(below=losses[system]["below"][sel])
            err_f = s1.calibration_error(below=losses["F"]["below"][sel])
            inside = float(losses[system]["inside"][sel].mean())
            below01 = float(losses[system]["below01"][sel].mean())
            above99 = float(losses[system]["above99"][sel].mean())
            in_range = bool(lo_cov <= inside <= hi_cov)
            out[f"{pattern}|{day}"] = {
                "n": int(sel.sum()),
                "diff_crps": point,
                "upper_deciding": deciding[1],
                "f_crps": f_crps,
                "j1_pass": bool(deciding[1] <= s1.J1_MARGIN * f_crps),
                "cal_err_x": err_x,
                "cal_err_f": err_f,
                "j2_pass": bool(err_x <= err_f + s1.J2_MARGIN),
                "inside_x": inside,
                "inside_f": float(losses["F"]["inside"][sel].mean()),
                "coverage_in_range": in_range,
                "below01_x": below01,
                "above99_x": above99,
                "below01_pass": bool(below01 <= TAIL_LIMIT),
                "above99_pass": bool(above99 <= TAIL_LIMIT),
                "coverage_pass": bool(in_range and below01 <= TAIL_LIMIT and above99 <= TAIL_LIMIT),
                "width_x": float(losses[system]["width"][sel].mean()),
            }
    return out, low


def width_ratios(
    *,
    losses: dict[str, dict[str, np.ndarray]],
    patterns: dict[str, np.ndarray],
    lead_day: np.ndarray,
    blocks: np.ndarray,
) -> tuple[dict[str, dict[str, Any]], list[str]]:
    """Return the paired width ratio of the calibrated whole-run to the full-weather forecast."""
    out: dict[str, dict[str, Any]] = {}
    low: list[str] = []
    for pattern, rows in patterns.items():
        for band, (lo, hi) in s1.BANDS.items():
            sel = rows & (lead_day >= lo) & (lead_day <= hi)
            if sel.sum() < s1.MIN_ROWS:
                low.append(f"J4|{pattern}|{band}")
                continue
            point, deciding, report = s1.block_bootstrap(
                blocks=blocks[sel],
                numerator=losses["cal_whole"]["width"][sel],
                denominator=losses["cal_full"]["width"][sel],
            )
            bound = J4_BOUND_LATE if band == "8-14" else 1.0
            out[f"{pattern}|{band}"] = {
                "ratio": point,
                "deciding": deciding,
                "report95": report,
                "bound": bound,
                "pass": bool(deciding[0] > bound),
            }
    return out, low


def score_stage2(*, data: s1.Rows) -> dict[str, Any]:
    """Return every stage 2 table and line of a block of months.

    Args:
        data: The stacked rows of the months.

    Returns:
        The EXPLORATORY judge: J1, J2, and coverage of the calibrated and the uncalibrated arm A
        against F per pattern and lead day, the width ratios, the descriptive table of every
        system, and the calibration gain.

    Raises:
        AssertionError: If a scored row's lead day is outside 1 to 14.
    """
    lead_day = np.floor((data.lead - s1.FIRST_LEAD_HOURS) / 24.0).astype(int) + 1
    if lead_day.min() < 1 or lead_day.max() > s1.N_LEAD_DAYS:
        msg = f"scored rows fall outside lead days 1 to 14: {lead_day.min()} to {lead_day.max()}"
        raise AssertionError(msg)
    patterns = s1.pattern_rows(lead=data.lead, run_day=data.run_day, farm=data.farm)
    losses = {name: s1.row_losses(q=q, y=data.y) for name, q in data.systems.items()}
    blocks = data.valid_day
    result: dict[str, Any] = {
        "label": LABEL,
        "rows": len(data.y),
        "valid_days": len(np.unique(blocks)),
    }
    low: list[str] = []
    for system in SYSTEMS:
        judged, system_low = judge_against_fallback(
            system=system, losses=losses, patterns=patterns, lead_day=lead_day, blocks=blocks
        )
        result[f"vs_fallback|{system}"] = judged
        low += system_low
    ratios, ratio_low = width_ratios(
        losses=losses, patterns=patterns, lead_day=lead_day, blocks=blocks
    )
    result["width_ratio"] = ratios
    result["cells_under_minimum_rows"] = sorted(set(low + ratio_low))
    tables: dict[str, dict[str, float]] = {}
    for name, loss in losses.items():
        for band, (lo, hi) in {"pooled": (1, s1.N_LEAD_DAYS), **s1.BANDS}.items():
            sel = (lead_day >= lo) & (lead_day <= hi)
            tables[f"{name}|{band}"] = {
                "n": int(sel.sum()),
                **{
                    k: float(loss[k][sel].mean())
                    for k in ("crps", "width", "inside", "below01", "above99", "mae")
                },
            }
    result["tables"] = tables
    gain: dict[str, dict[str, Any]] = {}
    for config in paths.CONFIGS:
        diff = losses[f"cal_{config}"]["crps"] - losses[f"A_raw_{config}"]["crps"]
        point, deciding, report = s1.block_bootstrap(
            blocks=blocks, numerator=diff, denominator=None
        )
        gain[config] = {"cal_minus_raw_crps": point, "deciding": deciding, "report95": report}
    result["calibration_gain"] = gain
    whole_j1 = result["vs_fallback|cal_whole"]
    judged = {k: v for k, v in whole_j1.items() if not k.startswith("cells")}
    result["summary"] = {
        "J1": all(v["j1_pass"] for v in whole_j1.values()),
        "J2": all(v["j2_pass"] for v in judged.values()),
        "COVERAGE_85_95": all(v["coverage_in_range"] for v in whole_j1.values()),
        "COVERAGE_ALL_THREE_LINES": all(v["coverage_pass"] for v in whole_j1.values()),
        "COVERAGE_ALL_THREE_LINES_excluding_cells": all(
            v["coverage_pass"] for v in judged.values()
        ),
        "J4": all(v["pass"] for v in ratios.values()),
        "cells_judged": len(whole_j1),
        "note": COVERAGE_NOTE,
    }
    return result


def assert_against_stage1(*, result: dict[str, Any], name: str, folder: Path) -> None:
    """Assert that stage 2 scored the rows and valid days that stage 1's judge file records.

    Args:
        result: The stage 2 score, with `rows` and `valid_days`.
        name: The name of stage 1's judge file.
        folder: The folder that holds stage 1's judge file.

    Raises:
        AssertionError: If the row count or the number of valid days differs.
    """
    stage1 = json.loads((folder / name).read_text())
    for key in ("rows", "valid_days"):
        if result[key] != stage1[key]:
            msg = f"{name}: stage 2 has {result[key]} {key}, stage 1 had {stage1[key]}"
            raise AssertionError(msg)


def run_decisive(*, out_dir: Path, refits: list[datetime] | None = None) -> None:
    """Score the 14 decisive months pooled and the confirmatory month separately.

    Outside a smoke run, `refits` must be None, so the decisive months are exactly 2025-09 to
    2026-10 and the confirmatory month is 2026-11; the rows and valid days must equal stage 1's.

    Args:
        out_dir: The folder to write the score files to.
        refits: The first days of the origin months to score, or None for the fixed months.

    Raises:
        ValueError: If `refits` is given outside a smoke run.
    """
    if refits is not None and not paths.SMOKE:
        msg = "--refits is allowed only in a smoke run; the real run scores the 15 fixed months"
        raise ValueError(msg)
    todo = refits or list(s2.FOLD_REFITS)
    months = [load_fold(fold=r, a_seeds=paths.SEEDS, c_seeds=paths.SEEDS) for r in todo]
    decisive = [m for m in months if m.refit < CONFIRMATORY]
    confirm = [m for m in months if m.refit >= CONFIRMATORY]
    if not paths.SMOKE:
        assert [m.refit for m in decisive] == list(DECISIVE_REFITS)
        assert [m.refit for m in confirm] == [CONFIRMATORY]
    out_dir.mkdir(parents=True, exist_ok=True)
    for name, group, stage1_name in (
        ("stage2_judge", decisive, STAGE1_JUDGE),
        ("stage2_confirmatory_2026-11", confirm, STAGE1_CONFIRMATORY),
    ):
        if not group:
            continue
        result = score_stage2(data=s1.stack_months(months=group))
        result["refits"] = [f"{m.refit:%Y-%m-%d}" for m in group]
        if not paths.SMOKE:
            assert_against_stage1(result=result, name=stage1_name, folder=paths.SCORE_DIR)
        write_json_new(payload=result, path=out_dir / f"{name}.json")
        print(name, LABEL, json.dumps(result["summary"]), flush=True)


def farms_meeting_floor(
    *, farm: np.ndarray, time: np.ndarray, observed: np.ndarray, first: np.datetime64
) -> tuple[int, dict[int, float]]:
    """Return the number of farms observed on at least half the daylight half-hours, and the shares.

    The daylight half-hours that can exist run from `first` to the last valid time with observed
    power at any farm (one pooled date). A farm's share is the distinct valid times with observed
    power over the distinct daylight valid times in that window. Only daylight rows are passed in
    (the December fit tables hold daylight rows only), so a night half-hour never enters the
    expected count, which is what made experiment 812's floor unreachable.

    Args:
        farm: The farm index of each daylight row of the December target.
        time: The valid time of each row.
        observed: True where the row's power is observed.
        first: The first valid time counted.

    Returns:
        The count of farms whose share is at least `DECEMBER_MIN_SHARE`, and each farm's share.
    """
    if not observed.any():
        return 0, {}
    last = time[observed].max()
    window = (time >= first) & (time <= last)
    shares: dict[int, float] = {}
    for f in np.unique(farm):
        mine = window & (farm == f)
        expected = len(np.unique(time[mine]))
        seen = len(np.unique(time[mine & observed]))
        shares[int(f)] = seen / expected if expected else 0.0
    return sum(v >= DECEMBER_MIN_SHARE for v in shares.values()), shares


def december_floor() -> dict[str, Any]:
    """Return the December evidence floor from the scored runs' daylight rows of the fit table."""
    table = pl.read_parquet(s2.fit_table_path(refit=s2.DECEMBER_REFIT, seed=s2.DECEMBER_SEEDS[0]))
    table = table.filter(
        (pl.col("time") >= DECEMBER_FIRST_VALID) & (pl.col("init_time") >= DECEMBER_FIRST_RUN)
    )
    series = table["series"].to_numpy()
    observed = (table["y"].is_not_null() & table["y"].is_finite()).to_numpy()
    time = table["time"].dt.replace_time_zone(None).to_numpy().astype("datetime64[us]")
    n_farms, shares = farms_meeting_floor(
        farm=np.searchsorted(np.unique(series), series),
        time=time,
        observed=observed,
        first=np.datetime64("2026-12-01T00:00:00", "us"),
    )
    days = len(np.unique(time[observed].astype("datetime64[D]")))
    return {
        "distinct_valid_days_with_power": days,
        "farms_with_half_the_daylight": n_farms,
        "share_by_farm_index": shares,
        "floor_met": bool(days >= DECEMBER_MIN_DAYS and n_farms >= DECEMBER_MIN_FARMS),
    }


def shares_percent(*, losses: dict[str, np.ndarray]) -> dict[str, float]:
    """Return the share inside the 5% to 95% band and the shares below q01 and above q99, in %."""
    return {
        "inside90": 100.0 * float(losses["inside"].mean()),
        "below01": 100.0 * float(losses["below01"].mean()),
        "above99": 100.0 * float(losses["above99"].mean()),
    }


def check_pinned_807() -> None:
    """Fail early unless the pinned checkout of experiment 807 exists at its pinned commit.

    Experiment 812's loader imports experiment 807's modules from `E00812_807_DIR` (default
    `.claude/scratch/wt807` in the repository). Create it with
    `git worktree add --detach <dir> cb90043ba8ba93d3efc36e5187969a513562ba9e`.

    Raises:
        FileNotFoundError: If the checkout is missing.
        RuntimeError: If the checkout is at another commit.
    """
    import e00812_calibrator_release as release

    directory = release.PINNED_807_DIR
    if not directory.exists():
        msg = (
            f"the pinned checkout of experiment 807 is missing at {directory}; create it with "
            f"`git worktree add --detach {directory} {PINNED_807_COMMIT}` or set E00812_807_DIR"
        )
        raise FileNotFoundError(msg)
    done = subprocess.run(
        ["git", "-C", str(directory), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=False,
    )
    commit = done.stdout.strip()
    if commit != PINNED_807_COMMIT:
        msg = f"the checkout at {directory} is at {commit or 'no commit'}, not {PINNED_807_COMMIT}"
        raise RuntimeError(msg)


def reproduce_812() -> dict[str, Any]:
    """Return experiment 812's December shares recomputed from its stored forecasts.

    See `reproduce_812_with_keys`.
    """
    return reproduce_812_with_keys()[0]


def reproduce_812_with_keys() -> tuple[dict[str, Any], pl.DataFrame]:
    """Return experiment 812's December shares and the keys of the rows it scores.

    This runs experiment 812's own functions (`load_inputs`, `assemble_rows`, `calibrated_table`,
    `scoring_rows`, `row_statistics`, `summarise`) on its stored release A2 table and calibrator
    networks, and applies the same pipeline to the raw A2 table (no calibrator), so that control C
    can be compared with the raw shares.

    Returns:
        The pooled calibrated and raw shares, rows, and days, and the pass flag against
        `REPRODUCTION` (to 3 decimals); and the scored rows' `time_series_id`, `init_time`, and
        `time`, sorted.

    Raises:
        RuntimeError: If experiment 812's row count or valid days differ from the published ones,
            which means its stored inputs have moved.
    """
    check_pinned_807()
    import e00812_calibrator_release as release
    import e00812_scores as scores812

    modules = release.load_807()
    a2, side, capacity, observed = scores812.load_inputs(modules=modules)
    observed = observed.filter(pl.col("time") <= DECEMBER_LAST_VALID_812)
    assembled = scores812.assemble_rows(a2=a2, side=side, capacity=capacity, observed=observed)
    fitted = [release.load_seed(modules=modules, seed=s) for s in release.RELEASE_SEEDS]
    served = scores812.calibrated_table(rows=assembled, fitted_seeds=fitted, modules=modules)
    scored = scores812.scoring_rows(rows=assembled, first_run=scores812.RUN_FIRST_PREREGISTERED)
    stats = scores812.row_statistics(rows=scored, served=served, modules=modules)
    pooled = scores812.summarise(stats=stats, by=[]).row(0, named=True)
    if pooled["rows"] != int(REPRODUCTION["rows"]) or pooled["days"] != REPRODUCTION_DAYS:
        msg = (
            f"experiment 812 now scores {pooled['rows']} rows over {pooled['days']} valid days, "
            f"not {int(REPRODUCTION['rows'])} over {REPRODUCTION_DAYS}: its inputs have moved. "
            "Stop and tell the manager."
        )
        raise RuntimeError(msg)
    names = tuple(modules.common.QUANTILES)
    raw = (
        assembled.filter(pl.col("daylight"))
        .select(*scores812.KEYS, "new_mw", "mean_mw", *names)
        .with_columns(pl.col("new_mw").cast(pl.Float64))
    )
    raw_stats = scores812.row_statistics(rows=scored, served=raw, modules=modules)
    raw_pooled = scores812.summarise(stats=raw_stats, by=[]).row(0, named=True)
    passed = bool(
        abs(pooled["inside90"] - REPRODUCTION["inside90"]) < 5e-4
        and abs(pooled["below01"] - REPRODUCTION["below01"]) < 5e-4
    )
    result = {
        "calibrated_812": {
            k: pooled[k] for k in ("inside90", "below01", "above99", "rows", "days")
        },
        "raw_a2_812": {k: raw_pooled[k] for k in ("inside90", "below01", "above99")},
        "expected": REPRODUCTION,
        "passed": passed,
    }
    keys = scored.select(pl.col("time_series_id").cast(pl.Int64), "init_time", "time").sort(
        "time_series_id", "init_time", "time"
    )
    return result, keys


def december_key_check(*, fold: datetime, expected: pl.DataFrame) -> None:
    """Assert that the December rows scored here are exactly experiment 812's scored rows.

    Args:
        fold: The December refit.
        expected: The keys of experiment 812's scored rows, sorted.

    Raises:
        AssertionError: If the row count or any key differs.
    """
    base = pl.read_parquet(s2.fit_table_path(refit=fold, seed=s2.DECEMBER_SEEDS[0]))
    keep = keep_mask(base=base, december=True)
    mine = (
        base.filter(pl.Series(keep))
        .select(pl.col("time_series_id").cast(pl.Int64), "init_time", "time")
        .sort("time_series_id", "init_time", "time")
    )
    if mine.height != int(REPRODUCTION["rows"]) or not mine.equals(expected):
        msg = (
            f"the December rows scored here ({mine.height}) are not experiment 812's "
            f"{expected.height} scored rows"
        )
        raise AssertionError(msg)


def tail_lines_percent(*, shares: dict[str, float]) -> dict[str, bool]:
    """Return the three December coverage lines of a set of shares in percent."""
    return {
        "inside90_in_85_95": bool(85.0 <= shares["inside90"] <= 95.0),
        "below01_at_most_limit": bool(shares["below01"] <= SHARE_LIMIT),
        "above99_at_most_limit": bool(shares["above99"] <= SHARE_LIMIT),
    }


def store_reproduction(*, result: dict[str, Any], path: Path) -> None:
    """Write the reproduction file, or check that the file there holds the same numbers.

    Args:
        result: The reproduction of experiment 812's December shares.
        path: The reproduction file.

    Raises:
        AssertionError: If an existing file holds other shares.
    """
    if not path.exists():
        write_json_new(payload=result, path=path)
        return
    stored = json.loads(path.read_text())
    if stored["calibrated_812"] != json.loads(json.dumps(result["calibrated_812"], default=float)):
        msg = f"{path} holds other shares than the reproduction just computed"
        raise AssertionError(msg)


def run_december(*, out_dir: Path) -> None:
    """Score the December runs, after the reproduction of experiment 812's numbers.

    Args:
        out_dir: The folder to write the December score files to.

    Raises:
        RuntimeError: If experiment 812's published December shares do not come back.
    """
    reproduction, expected_keys = reproduce_812_with_keys()
    out_dir.mkdir(parents=True, exist_ok=True)
    store_reproduction(result=reproduction, path=out_dir / "december_reproduction_812.json")
    if not reproduction["passed"]:
        msg = f"experiment 812's December numbers did not reproduce: {reproduction}"
        raise RuntimeError(msg)
    december_key_check(fold=s2.DECEMBER_REFIT, expected=expected_keys)
    data = load_fold(
        fold=s2.DECEMBER_REFIT,
        a_seeds=s2.DECEMBER_SEEDS,
        c_seeds=s2.DECEMBER_SEEDS,
        december=True,
    )
    result = score_stage2(data=data)
    losses = {name: s1.row_losses(q=q, y=data.y) for name, q in data.systems.items()}
    result["december_shares_percent"] = {
        name: shares_percent(losses=loss) for name, loss in losses.items()
    }
    shares = result["december_shares_percent"]
    cal_c = shares[f"cal_{s2.CONTROL_CONFIG}"]
    cal_812 = reproduction["calibrated_812"]
    result["calibrated_control_c_against_812_calibrated"] = {
        "label": "control C through the stage 2 calibrator (w_missing 0) vs experiment 812's "
        "calibrated shares, on experiment 812's scored rows",
        "rows": len(data.y),
        "c_calibrated": cal_c,
        "calibrated_812": {k: cal_812[k] for k in ("inside90", "below01")},
        "gap_points": {k: abs(cal_c[k] - cal_812[k]) for k in ("inside90", "below01")},
        "within_half_point": bool(
            all(abs(cal_c[k] - cal_812[k]) <= 0.5 for k in ("inside90", "below01"))
        ),
    }
    c_raw = shares["C_full"]
    raw = reproduction["raw_a2_812"]
    result["uncalibrated_control_c_against_812_raw_a2"] = {
        "label": "uncalibrated C vs experiment 812's raw A2 shares (secondary comparison)",
        "c_full": c_raw,
        "raw_a2_812": raw,
        "gap_points": {k: abs(c_raw[k] - raw[k]) for k in ("inside90", "below01")},
        "within_half_point": bool(
            all(abs(c_raw[k] - raw[k]) <= 0.5 for k in ("inside90", "below01"))
        ),
    }
    result["coverage_lines"] = {
        **tail_lines_percent(shares=shares["cal_whole"]),
        "system": "cal_whole",
    }
    patterns = s1.pattern_rows(lead=data.lead, run_day=data.run_day, farm=data.farm)
    by_pattern: dict[str, dict[str, Any]] = {}
    for name, rows in patterns.items():
        if not rows.any():
            continue
        sub = {
            k: 100.0 * float(losses["cal_whole"][k][rows].mean())
            for k in ("inside", "below01", "above99")
        }
        sub_shares = {
            "inside90": sub["inside"],
            "below01": sub["below01"],
            "above99": sub["above99"],
        }
        by_pattern[name] = {
            "n": int(rows.sum()),
            **sub_shares,
            **tail_lines_percent(shares=sub_shares),
        }
    result["coverage_lines_by_pattern"] = by_pattern
    result["floor"] = december_floor()
    result["notes"] = [SEED_NOTE, COVERAGE_NOTE]
    write_json_new(payload=result, path=out_dir / "stage2_december.json")
    run_later_day(out_dir=out_dir)
    print("stage2_december", LABEL, json.dumps(result["summary"]), flush=True)
    print(json.dumps(result["floor"]), json.dumps(result["coverage_lines"]), flush=True)


def run_later_day(*, out_dir: Path) -> None:
    """Score the December valid times after experiment 812's last one, as a labelled later day."""
    base = pl.read_parquet(s2.fit_table_path(refit=s2.DECEMBER_REFIT, seed=s2.DECEMBER_SEEDS[0]))
    rows = int(keep_mask(base=base, december=True, later=True).sum())
    if rows == 0:
        return
    data = load_fold(
        fold=s2.DECEMBER_REFIT,
        a_seeds=s2.DECEMBER_SEEDS,
        c_seeds=s2.DECEMBER_SEEDS,
        december=True,
        later=True,
    )
    losses = {name: s1.row_losses(q=q, y=data.y) for name, q in data.systems.items()}
    result = {
        "label": "EXPLORATORY: December valid times after experiment 812's last scored one, "
        f"scored separately ({DECEMBER_LAST_VALID_812:%Y-%m-%d %H:%M} UTC), not in any pooled line",
        "rows": len(data.y),
        "december_shares_percent": {
            name: shares_percent(losses=loss) for name, loss in losses.items()
        },
    }
    write_json_new(payload=result, path=out_dir / "stage2_december_later_day.json")
    print("stage2_december_later_day", rows, flush=True)


def main() -> None:
    """Score the decisive months, or the December runs, or only the reproduction."""
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--december", action="store_true")
    group.add_argument("--reproduce-812", action="store_true")
    parser.add_argument("--refits", nargs="+", default=None)
    parser.add_argument("--out", type=Path, default=SCORE_DIR)
    args = parser.parse_args()
    if args.reproduce_812:
        args.out.mkdir(parents=True, exist_ok=True)
        result = reproduce_812()
        store_reproduction(result=result, path=args.out / "december_reproduction_812.json")
        print(json.dumps(result, default=float), flush=True)
        if not result["passed"]:
            sys.exit(paths.FAILURE_EXIT_CODE)
    elif args.december:
        run_december(out_dir=args.out)
    else:
        refits = (
            [datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits]
            if args.refits
            else None
        )
        run_decisive(out_dir=args.out, refits=refits)


if __name__ == "__main__":
    paths.guarded_main(main)
