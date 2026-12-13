r"""Experiment 800's look-ahead assertions, known-answer controls, verdict test, and guards.

Parts (`--part`):

- **inputs** (CPU, before any fit). Experiment 795's row checks run on every scored row (a 00 UTC
  run, lead from 12 to 347.5 hours, one row per key, and the 11 ENS columns equal to experiment
  792's table byte for byte). For every refit and every family, the fit set that the fit script
  builds is asserted: no fit row has a valid time inside the stopping window, no fit row has a run
  on or after the refit, every stopping row is an ENS row inside the stopping window, every
  analysis row of M has a valid time before the stopping window, M's ENS and analysis fit rows are
  equal in number, and MF's fit rows lie in the 365 days before the stopping window.
- **known-answer** (after the two control fits). F from A2 and E0F from E0, refit 2025-09-01, seed
  310, one fine-tune epoch at learning rate 0 and weight decay 0, must equal experiment 795's stored
  tables to within 1e-5 points on every quantile and the mixture mean.
- **keys** (after the fits). Each fitted family's tables hold the keys of experiment 795's E0
  tables, and the trailing-ratio windows of the fitted families end at least 1 day before their
  origins (experiment 795's `trailing_ratios` asserts it).
- **verdict**. Each row of the verdict mapping on synthetic contrasts, including the rule that
  matched.
- **synthetic**. Unit-style checks on tiny synthetic data: every registered constant against a
  literal, the stopping window against a literal 62 days, an origin placed mid-window, a negative
  control that the fit-set assertion catches a leaking mask, the source flag at forecast time, the
  fine-tune loop on a tiny network (learning rate 0 leaves the state unchanged, and at least one
  epoch is always taken), and the patience, the cap, and the epoch-0 rule with scripted stopping
  losses.
- **guards**. The three cheap guards of the `ml-experiment` skill: every attribute taken from an
  imported module exists, a failure record stores the message and the traceback, and a failed chain
  exits with a non-zero code that differs from the busy-GPU code. Also: the phases script's sha256
  equals `PHASES_SH_SHA256` and a changed copy exits 5, its registration pattern equals
  `REGISTRATION_PATTERN`, the script's registration test accepts one exact line and refuses prose,
  two lines, and a wrong h or verdict, `facts_committed` compares parsed JSON with `git show HEAD:`
  in a throwaway repository, a leakage file names the arms that leaked, `checks_pass` needs the
  synthetic section, `require_current_table` refuses another `fit_code` or no stamp, and
  `require_dev_from_current_code` refuses a `facts_dev` file of other code.
- **standin** (after the stand-in dry run of the smoke phase). The four facts files were written
  from experiment 795's stored tables, are marked as stand-ins, and carry a verdict from the
  registered mapping.

    PYTHONPATH=<folders of experiments 666, 742, 745, 791, 792, 795, and 800> \
        .venv/bin/python ml-experiments/00800-*/e00800_checks.py --part inputs
"""

import argparse
import hashlib
import importlib
import json
import math
import os
import re
import shutil
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final
from unittest import mock

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00666_network as network
import e00745_common as p745
import e00791_solar_fit as sf791
import e00795_checks as c795
import e00795_common as p795
import e00795_score as s795
import e00795_solar_fit as fit795
import e00800_common as paths
import e00800_score as score
import e00800_solar_fit as fit
import numpy as np
import polars as pl
import torch
from studies.pv_dataset import pv_sites

p745.require_attributes(
    required={
        common: ("QUANTILES",),
        network: ("DEVICE", "MixtureHead"),
        sf791: ("split_rows", "columns_of", "PREFIX", "design"),
        c795: ("check_rows", "merge_checks"),
        fit795: ("load_rows",),
        s795: ("trailing_ratios", "served", "KEYS"),
        fit: (
            "FitSet",
            "Settings",
            "build_fit_set",
            "fine_tune",
            "stop_start_of",
            "epoch_us",
            "EPOCH_ZERO_KEY",
            "target_inputs",
            "make_jobs",
        ),
        score: (
            "decide",
            "development_criteria",
            "facts_committed",
            "leakage_found",
            "require_current_table",
        ),
    }
)

KEYS: Final[list[str]] = list(s795.KEYS)
SCRIPT_NAMES: Final[tuple[str, ...]] = (
    "e00800_common",
    "e00800_solar_fit",
    "e00800_checks",
    "e00800_score",
)
OWN_EXIT_CODES: Final[tuple[int, ...]] = (
    paths.FAILURE_EXIT_CODE,
    paths.GPU_BUSY_EXIT_CODE,
    paths.MARKER_EXIT_CODE,
    paths.BUDGET_EXIT_CODE,
    paths.REGISTRATION_EXIT_CODE,
    paths.USAGE_EXIT_CODE,
    76,
)
SYNTHETIC_DAYS: Final[int] = 500
STOP_WINDOW_DAYS_LITERAL: Final[int] = 62
"""The registered stopping window starts 62 days before the refit: a 1-day gap plus 61 days.

Written here as a literal on purpose, so that a change which keeps the fit script and the
look-ahead assertion consistent with each other, and wrong together, is still caught.
"""
CUT_DAYS_LITERAL: Final[int] = 1
REGISTRATION_PATTERN: Final[str] = (
    r"^Registered before phase 3: h = (\d+\.\d{2}) points; predicted verdict: `([a-z ]+)`\.$"
)
"""The one line of the plan page that registers h and the predicted verdict (a multi-line regex).

The manager commits exactly one such line to the plan page, as `REGISTRATION_SAMPLE_LINE` shows: h
to two decimals, and the predicted verdict in backticks. The phases script holds a copy of this
pattern, and the guard checks keep the two equal.
"""
REGISTRATION_SAMPLE_LINE: Final[str] = (
    "Registered before phase 3: h = 1.65 points; predicted verdict: `partly supported`."
)
PHASES_SH_SHA256: Final[str] = "6acad2906c8667e60e7aa6f498c29e6c5f21d558e7d5ce036a239254320151a6"
"""The sha256 of `e00800_phases.sh`; the script refuses to run when its own bytes differ.

The constant lives here, not in `e00800_common.py`, because a fit's stamp and `fit_code` hash
`e00800_common.py` and an edit of the shell script must not void the fitted tables. The review
markers hash every `*.py` of this folder, so an edit of the shell script needs a new constant here,
and a new constant changes this file and makes every marker stale.
"""


def merge_checks(*, name: str, content: dict[str, Any]) -> None:
    """Add one named section to this experiment's `checks.json`, keeping the other sections."""
    paths.DATA_DIR.mkdir(parents=True, exist_ok=True)
    current = json.loads(paths.CHECKS_PATH.read_text()) if paths.CHECKS_PATH.exists() else {}
    current[name] = content
    tmp = paths.CHECKS_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(current, indent=2, default=str) + "\n")
    tmp.rename(paths.CHECKS_PATH)


def check_fit_set(
    *, fit_set: fit.FitSet, family: str, refit: datetime, init_max: datetime | None
) -> dict[str, Any]:
    """Assert the look-ahead rules of one family's fit set at one refit; return counts.

    Args:
        fit_set: The design matrix and masks built by the fit script.
        family: The family name.
        refit: The refit date.
        init_max: The latest run among the training rows, or None for a synthetic set.

    Returns:
        The counts of fit, stopping, and analysis rows and the extreme valid times.

    Raises:
        AssertionError: If a fit row has a valid time inside the stopping window, a stopping row is
            outside it or is an analysis row, an analysis row is not before the stopping window, M's
            two kinds of fit rows differ in number, MF's rows leave the 365 days, or a run is late.
    """
    stop_us = fit.epoch_us(moment=fit.stop_start_of(refit=refit))
    cut_us = fit.epoch_us(moment=refit - timedelta(days=paths.REFIT_GAP_DAYS))
    fit_times = fit_set.valid_us[fit_set.is_fit]
    stop_times = fit_set.valid_us[fit_set.is_stop]
    assert fit_times.max() < stop_us, (
        f"{family} {refit:%Y-%m-%d}: a fit row is in the stopping window"
    )
    assert stop_times.min() >= stop_us, f"{family} {refit:%Y-%m-%d}: a stopping row is too early"
    assert stop_times.max() < cut_us, f"{family} {refit:%Y-%m-%d}: a stopping row is after the cut"
    assert not (fit_set.is_fit & fit_set.is_stop).any(), f"{family}: a row is both fit and stop"
    assert not fit_set.is_analysis[fit_set.is_stop].any(), f"{family}: an analysis stopping row"
    analysis_times = fit_set.valid_us[fit_set.is_analysis]
    assert analysis_times.size == 0 or analysis_times.max() < stop_us, (
        f"{family} {refit:%Y-%m-%d}: an analysis row is not before the stopping window"
    )
    n_analysis = int((fit_set.is_fit & fit_set.is_analysis).sum())
    n_ens = int((fit_set.is_fit & ~fit_set.is_analysis).sum())
    if family == "M":
        assert n_analysis == n_ens, f"M {refit:%Y-%m-%d}: {n_analysis} analysis, {n_ens} ENS rows"
    else:
        assert n_analysis == 0, f"{family}: an analysis row among the fit rows"
    if family == "MF":
        first_us = fit.epoch_us(
            moment=fit.stop_start_of(refit=refit) - timedelta(days=paths.MF_WINDOW_DAYS)
        )
        assert fit_times.min() >= first_us, f"MF {refit:%Y-%m-%d}: a fit row is over 365 days old"
    if init_max is not None:
        assert init_max < refit, (
            f"{family} {refit:%Y-%m-%d}: a training run is on or after the refit"
        )
    return {
        "fit_rows": int(fit_set.is_fit.sum()),
        "stop_rows": int(fit_set.is_stop.sum()),
        "analysis_fit_rows": n_analysis,
        "last_fit_valid_time": f"{datetime.fromtimestamp(fit_times.max() / 1e6, tz=UTC)}",
        "stop_start": f"{fit.stop_start_of(refit=refit)}",
    }


def check_fit_rows() -> dict[str, Any]:
    """Assert the fit-set rules for every refit and every family, using all farms."""
    sites = pv_sites()
    frame = fit795.load_rows(
        sites=sites["site"].to_list(), init_to=None, analysis_dir=p795.ANALYSIS_DIR
    )
    out: dict[str, Any] = {}
    for refit in paths.REFITS:
        train, _target, _cap, _last = sf791.split_rows(frame=frame, refit=refit, sites=sites)
        init_max = train.select(pl.col("init_time").max()).item()
        out[f"{refit:%Y-%m-%d}"] = {
            family: check_fit_set(
                fit_set=fit.build_fit_set(family=family, train=train, refit=refit),
                family=family,
                refit=refit,
                init_max=init_max,
            )
            for family in paths.FAMILIES
        }
    return out


def known_answer() -> dict[str, Any]:
    """Compare the control fits with experiment 795's stored tables (A2 for F, E0 for E0F)."""
    out: dict[str, Any] = {}
    for family in paths.FINE_TUNE_FAMILIES:
        mine = pl.read_parquet(
            paths.fit_path(
                family=family,
                refit=paths.KNOWN_ANSWER_REFIT,
                seed=paths.KNOWN_ANSWER_SEED,
                root=paths.KNOWN_ANSWER_DIR,
            )
        )
        stored = pl.read_parquet(
            p795.fit_path(
                family=paths.START_FAMILY_795[family],
                refit=paths.KNOWN_ANSWER_REFIT,
                seed=paths.KNOWN_ANSWER_SEED,
                root=paths.STORED_795_FIT_DIR,
            )
        )
        columns = ["mean_mw", *common.QUANTILES]
        both = stored.select(*KEYS, "new_mw", *[pl.col(c).alias(f"{c}_old") for c in columns]).join(
            mine.select(*KEYS, *[pl.col(c).alias(f"{c}_new") for c in columns]),
            on=KEYS,
            how="inner",
        )
        same_keys = both.height == stored.height == mine.height
        worst = max(
            float(np.abs(100.0 * (both[f"{c}_new"] - both[f"{c}_old"]) / both["new_mw"]).max())
            for c in columns
        )
        ulp_points = 100.0 * float(np.finfo(np.float32).epsneg)
        out[family] = {
            "start_family": paths.START_FAMILY_795[family],
            "rows_795": stored.height,
            "rows_matched": both.height,
            "same_keys": same_keys,
            "largest_difference_points": worst,
            "largest_difference_float32_ulps_at_full_output": worst / ulp_points,
            "limit_points": paths.KNOWN_ANSWER_LIMIT_POINTS,
            "passed": same_keys and worst <= paths.KNOWN_ANSWER_LIMIT_POINTS,
        }
    return out


def table_keys() -> dict[str, Any]:
    """Assert each fitted family's tables hold E0's keys, and that the ratio windows are lawful."""
    out: dict[str, Any] = {}
    for family in paths.FAMILIES:
        seeds = score.finished_seeds(families=(family,))
        if not seeds:
            out[family] = "not run"
            continue
        for refit in paths.REFITS:
            for seed in seeds:
                mine = pl.read_parquet(
                    paths.fit_path(family=family, refit=refit, seed=seed), columns=KEYS
                ).sort(KEYS)
                e0 = pl.read_parquet(
                    p795.fit_path(
                        family="E0", refit=refit, seed=seed, root=paths.STORED_795_FIT_DIR
                    ),
                    columns=KEYS,
                ).sort(KEYS)
                assert mine.equals(e0), (
                    f"{family} {refit:%Y-%m-%d} seed {seed}: keys differ from E0"
                )
        tables = [score.served_arm(family=family, refit=r, seeds=seeds) for r in paths.REFITS]
        ratios = s795.trailing_ratios(tables=tables)
        out[family] = {
            "seeds": seeds,
            "ratio_rows": ratios.height,
            "ratio_windows_ok": True,
            "fewest_window_rows": int(ratios.select(pl.col("window_rows").min()).item()),
        }
    return out


def synthetic_train(*, refit: datetime) -> pl.DataFrame:
    """Return a tiny synthetic frame shaped like the training rows, with rows on the edges.

    The valid times run daily from 500 days before the refit to the cut. Rows sit one microsecond
    on each side of the stopping window's start and just before the cut, so that an origin placed
    mid-window and the window's two edges are all exercised.
    """
    rng = np.random.default_rng(800)
    stop_start = refit - timedelta(days=STOP_WINDOW_DAYS_LITERAL)
    cut = refit - timedelta(days=CUT_DAYS_LITERAL)
    edges = [
        stop_start - timedelta(microseconds=1),
        stop_start,
        stop_start + (cut - stop_start) / 2,
        cut - timedelta(microseconds=1),
    ]
    times = [cut - timedelta(days=d) for d in range(1, SYNTHETIC_DAYS)] + edges
    n = len(times)
    ens = sf791.columns_of(source="ens")
    analysis = sf791.columns_of(source="analysis")
    data: dict[str, Any] = {
        "time": pl.Series(times, dtype=pl.Datetime("us", "UTC")),
        "init_time": pl.Series(
            [t - timedelta(hours=36) for t in times], dtype=pl.Datetime("us", "UTC")
        ),
        "scaled": rng.uniform(0.0, 1.0, n),
    }
    for column in (*ens, *analysis):
        data[column] = rng.normal(size=n)
    return pl.DataFrame(data)


def synthetic_checks() -> dict[str, Any]:
    """Run the unit-style checks on tiny synthetic data; return which ones passed."""
    refit = datetime(2025, 9, 1, tzinfo=UTC)
    train = synthetic_train(refit=refit)
    out: dict[str, Any] = {}
    for family in paths.FAMILIES:
        fit_set = fit.build_fit_set(family=family, train=train, refit=refit)
        check_fit_set(fit_set=fit_set, family=family, refit=refit, init_max=None)
        out[f"fit_set_{family}"] = True
    stop_us = fit.epoch_us(moment=refit - timedelta(days=STOP_WINDOW_DAYS_LITERAL))
    ens_fit = fit.build_fit_set(family="F", train=train, refit=refit)
    times = ens_fit.valid_us
    out["row_one_microsecond_before_window_is_fit"] = bool(
        ens_fit.is_fit[times == stop_us - 1].all() and (times == stop_us - 1).any()
    )
    out["row_at_window_start_is_stop"] = bool(
        ens_fit.is_stop[times == stop_us].all() and (times == stop_us).any()
    )
    leaking = ens_fit._replace(is_fit=ens_fit.is_fit | (times == stop_us))
    try:
        check_fit_set(fit_set=leaking, family="F", refit=refit, init_max=None)
    except AssertionError:
        out["negative_control_catches_a_leaking_mask"] = True
    else:
        out["negative_control_catches_a_leaking_mask"] = False
    m_set = fit.build_fit_set(family="M", train=train, refit=refit)
    out["m_has_no_analysis_stopping_row"] = not bool(m_set.is_analysis[m_set.is_stop].any())
    out["m_flags"] = bool(
        (m_set.x[~m_set.is_analysis, -1] == paths.SOURCE_FLAG_ENS).all()
        and (m_set.x[m_set.is_analysis, -1] == paths.SOURCE_FLAG_ANALYSIS).all()
    )
    out.update(registered_constants())
    out.update(missing_analysis_checks(train=train, refit=refit))
    out.update(stopping_window_and_flag_checks(train=train))
    out.update(fine_tune_checks(fit_set=ens_fit))
    out.update(patience_checks(fit_set=ens_fit))
    assert all(out.values()), f"synthetic checks failed: {out}"
    return out


def missing_analysis_checks(*, train: pl.DataFrame, refit: datetime) -> dict[str, bool]:
    """Check that family M counts missing analysis inputs on the non-stopping rows only.

    Args:
        train: The synthetic training rows.
        refit: The refit date.

    Returns:
        Whether a null analysis input inside the stopping window leaves `build_fit_set` working,
        and whether a null on a non-stopping row raises `ValueError`.
    """
    column = sf791.columns_of(source="analysis")[0]
    stop_start = fit.stop_start_of(refit=refit)
    in_stop = (train["time"] >= stop_start).to_numpy()
    stop_index = int(np.flatnonzero(in_stop)[0])
    fit_index = int(np.flatnonzero(~in_stop)[0])

    def with_null(index: int) -> pl.DataFrame:
        return train.with_columns(
            pl.when(pl.int_range(pl.len()) == index)
            .then(None)
            .otherwise(pl.col(column))
            .alias(column)
        )

    out: dict[str, bool] = {}
    try:
        fit.build_fit_set(family="M", train=with_null(stop_index), refit=refit)
    except ValueError:
        out["m_ignores_a_null_analysis_input_in_the_stopping_window"] = False
    else:
        out["m_ignores_a_null_analysis_input_in_the_stopping_window"] = True
    try:
        fit.build_fit_set(family="M", train=with_null(fit_index), refit=refit)
    except ValueError:
        out["m_refuses_a_null_analysis_input_outside_the_stopping_window"] = True
    else:
        out["m_refuses_a_null_analysis_input_outside_the_stopping_window"] = False
    return out


def registered_constants() -> dict[str, bool]:
    """Compare every registered value with a literal, and the fine-tune jobs with the registration.

    Each value is written here as the plan states it, not read from the module that holds it, so
    that a change to the module alone is caught.
    """
    args = argparse.Namespace(
        known_answer=False, epochs=None, refits=["2025-09-01"], seeds=None, families=["F"]
    )
    job = fit.make_jobs(args=args)[0]
    resamples = 2_000 if p795.SMOKE else 20_000
    values = {
        "learning_rate_2e-4": paths.FINE_TUNE_LEARNING_RATE == 2e-4,
        "weight_decay_1e-4": paths.FINE_TUNE_WEIGHT_DECAY == 1e-4,
        "epoch_cap_8": paths.FINE_TUNE_EPOCH_CAP == 8,
        "patience_2": paths.FINE_TUNE_PATIENCE == 2,
        "at_least_1_epoch": paths.FINE_TUNE_MIN_EPOCHS == 1,
        "jobs_use_the_registered_settings": job.settings
        == fit.Settings(learning_rate=2e-4, weight_decay=1e-4, epoch_cap=8, patience=2),
        "mf_window_365_days": paths.MF_WINDOW_DAYS == 365,
        "refit_gap_1_day": paths.REFIT_GAP_DAYS == CUT_DAYS_LITERAL,
        "validation_61_days": paths.VALIDATION_DAYS == STOP_WINDOW_DAYS_LITERAL - CUT_DAYS_LITERAL,
        "bias_bar_1_0": paths.BIAS_BAR_POINTS == 1.0,
        "no_harm_0_20": paths.NO_HARM_POINTS == 0.20,
        "a2_bias_limit_minus_1_0": paths.A2_BIAS_LIMIT_POINTS == -1.0,
        "c2_gain_0_20": paths.C2_CRPS_GAIN_POINTS == 0.20,
        "e0f_minimum_0_5": paths.E0F_MIN_POINTS == 0.5,
        "seed_share_0_8": paths.MIN_SEED_SHARE == 0.8,
        "minimum_seeds_8": paths.MIN_SEEDS_PER_REFIT == 8,
        "ceil_share_of_10_is_8": paths.ceil_share(count=10) == 8,
        "rng_seed_800": paths.RNG_SEED == 800,
        "resamples": resamples == paths.RESAMPLES,
        "deciding_level_97_5": paths.DECIDING_LEVEL == 97.5,
        "control_level_95": paths.CONTROL_LEVEL == 95.0,
        "inflation_sqrt_4_3": math.isclose(paths.INFLATION, math.sqrt(4 / 3), rel_tol=1e-12),
        "correction_window_28_days": paths.E0B_WINDOW_DAYS == 28,
        "correction_lag_1_day": paths.E0B_LAG_DAYS == 1,
        "correction_minimum_50_rows": paths.E0B_MIN_ROWS == 50,
        "correction_clip_0_5_to_2_0": tuple(paths.E0B_CLIP) == (0.5, 2.0),
        "known_answer_limit_1e-5": paths.KNOWN_ANSWER_LIMIT_POINTS == 1e-5,
        "bar_follows_h": score.development_criteria(dev=synthetic_dev(h=0.5))["bar"] == 1.0
        and score.development_criteria(dev=synthetic_dev(h=1.5))["bar"] == 1.5,
    }
    assert all(values.values()), f"registered constants differ: {values}"
    return values


def stopping_window_and_flag_checks(*, train: pl.DataFrame) -> dict[str, bool]:
    """Check the stopping window against a literal, and the source flag of the forecast rows."""
    out: dict[str, bool] = {}
    window_ok = True
    for refit in paths.REFITS:
        window_ok &= fit.stop_start_of(refit=refit) == refit - timedelta(days=62)
    out["stopping_window_starts_62_days_before_the_refit"] = bool(window_ok)
    for family in paths.FAMILIES:
        x, _mu = fit.target_inputs(family=family, target=train)
        width = 12 if family in ("M", "MF") else 11
        flag_ok = bool((x[:, -1] == 1.0).all()) if width == 12 else True
        out[f"forecast_inputs_{family}"] = x.shape[1] == width and flag_ok
    return out


def patience_checks(*, fit_set: fit.FitSet) -> dict[str, bool]:
    """Run the real fine-tune loop with scripted stopping losses (epoch 0 first, then each epoch).

    The registered patience is 2 epochs counted from the best epoch, the cap is 8 epochs, epoch 0
    is never a candidate for the best epoch, and at least one epoch is always taken.
    """
    torch.manual_seed(0)
    start = network.MixtureHead(fit_set.x.shape[1]).to(network.DEVICE)
    state = {k: v.detach().clone() for k, v in start.state_dict().items()}
    mean, std = fit_set.x.mean(axis=0), np.maximum(fit_set.x.std(axis=0), 1e-6)
    settings = fit.Settings(
        learning_rate=paths.FINE_TUNE_LEARNING_RATE,
        weight_decay=paths.FINE_TUNE_WEIGHT_DECAY,
        epoch_cap=paths.FINE_TUNE_EPOCH_CAP,
        patience=paths.FINE_TUNE_PATIENCE,
    )

    def run(losses: list[float]) -> tuple[int, int]:
        _, _, history = fit.fine_tune(
            state=state,
            fit_set=fit_set,
            mean=mean,
            std=std,
            seed=1,
            settings=settings,
            scripted_stopping_losses=[*losses, *[1e9] * paths.FINE_TUNE_EPOCH_CAP],
        )
        epochs_run, best_epoch = history["epochs_run"], history["best_epoch"]
        assert isinstance(epochs_run, int)
        assert isinstance(best_epoch, int)
        return epochs_run, best_epoch

    return {
        "patience_stops_2_epochs_after_the_best_epoch": run([1.0, 2.0, 1.5, 1.6, 1.7, 0.1, 0.1])
        == (4, 2),
        "epoch_zero_is_never_the_best_epoch": run([0.1, 2.0, 3.0, 4.0, 5.0, 0.0]) == (3, 1),
        "an_improving_run_stops_at_the_cap_of_8": run([9.0 - 0.5 * k for k in range(9)]) == (8, 8),
        "a_tie_does_not_reset_patience": run([1.0, 1.5, 1.5, 1.5, 0.1]) == (3, 1),
    }


def fine_tune_checks(*, fit_set: fit.FitSet) -> dict[str, bool]:
    """Check the fine-tune loop on a tiny network: learning rate 0 keeps the state; one epoch."""
    torch.manual_seed(0)
    start_model = network.MixtureHead(fit_set.x.shape[1]).to(network.DEVICE)
    with torch.no_grad():
        for parameter in start_model.parameters():
            parameter.add_(0.05 * torch.randn_like(parameter))
    state = {k: v.detach().clone() for k, v in start_model.state_dict().items()}
    mean, std = fit_set.x.mean(axis=0), np.maximum(fit_set.x.std(axis=0), 1e-6)
    zero = fit.Settings(
        learning_rate=0.0, weight_decay=0.0, epoch_cap=1, patience=paths.FINE_TUNE_PATIENCE
    )
    _, kept, history = fit.fine_tune(
        state=state, fit_set=fit_set, mean=mean, std=std, seed=1, settings=zero
    )
    unchanged = all(torch.equal(kept[k], state[k]) for k in state)
    normal = fit.Settings(
        learning_rate=paths.FINE_TUNE_LEARNING_RATE,
        weight_decay=paths.FINE_TUNE_WEIGHT_DECAY,
        epoch_cap=paths.FINE_TUNE_EPOCH_CAP,
        patience=paths.FINE_TUNE_PATIENCE,
    )
    _, _, run = fit.fine_tune(
        state=state, fit_set=fit_set, mean=mean, std=std, seed=1, settings=normal
    )
    epochs_run = run["epochs_run"]
    best_epoch = run["best_epoch"]
    assert isinstance(epochs_run, int)
    assert isinstance(best_epoch, int)
    return {
        "lr_zero_keeps_the_state": unchanged,
        "lr_zero_takes_one_epoch": history["epochs_run"] == 1 and history["best_epoch"] == 1,
        "epoch_zero_recorded": isinstance(run[fit.EPOCH_ZERO_KEY], float),
        "fine_tune_takes_1_to_8_epochs": 1 <= epochs_run <= paths.FINE_TUNE_EPOCH_CAP,
        "best_epoch_is_at_least_1": best_epoch >= 1,
    }


def entry(point: float, half: float = 0.5) -> dict[str, Any]:
    """Return a synthetic contrast with a symmetric interval of the given half-width."""
    return {"point": point, "interval": [point - half, point + half]}


def contrast(*, bias: float, mae: float = 0.1, crps: float = 0.1, half: float = 0.5) -> dict:
    """Return a synthetic block contrast of bias, MAE, and CRPS."""
    return {"bias": entry(bias, half), "mae": entry(mae, half), "crps": entry(crps, half)}


def synthetic_dev(**kw: Any) -> dict[str, Any]:
    """Return synthetic development facts that satisfy `supported`, with keyword overrides."""
    n_bad = kw.get("n_bad_seeds", 0)
    return {
        "gate": {
            "seeds_finished": kw.get("seeds_finished", 10),
            "seeds_expected": 10,
            "min_seeds_per_refit": {"F": kw.get("min_seeds", 10), "E0F": 10},
            "stop_line_reached": kw.get("stop_line", False),
            "h": kw.get("h", 1.0),
        },
        "deciding": {
            "D": {
                "E0_vs_F": contrast(
                    bias=kw.get("c1", 3.0), mae=kw.get("mae_d", 0.1), half=kw.get("c1_half", 1.5)
                ),
                "A2_vs_F": contrast(bias=kw.get("a2_bias", -0.5)),
                "E0B_vs_F": contrast(bias=kw.get("c8", 1.0), half=kw.get("c8_half", 0.8)),
            },
            "Y": {
                "E0_vs_F": contrast(bias=1.0, mae=kw.get("mae_y", 0.1), crps=kw.get("crps_y", 0.1)),
                "A2_vs_F": contrast(bias=0.0, crps=kw.get("c2", 0.5), half=kw.get("c2_half", 0.3)),
            },
            "Y_outside_D": {"E0_vs_F": contrast(bias=0.0, crps=kw.get("crps_out", 0.1))},
        },
        "reference": {
            "D": {
                "E0_vs_F": {"bias": kw.get("ref_d", entry(3.0, 1.0))},
                "E0F_vs_F": {"bias": kw.get("e0f", entry(1.0, 0.5))},
            },
            "Y": {"E0_vs_F": {"crps": kw.get("ref_y", entry(0.1, 0.05))}},
        },
        "autumns": {
            "year1": {"E0_vs_F": {"bias_contrast": {"point": kw.get("year1", 3.0)}}},
            "year2": {"E0_vs_F": {"bias_contrast": {"point": 3.0}}},
        },
        "per_seed": {str(i): {"bias": -1.0 if i < n_bad else 1.0} for i in range(10)},
    }


def synthetic_confirm(*, bias: float, half: float = 0.5) -> dict[str, Any]:
    """Return synthetic confirmatory facts with the K contrast C1."""
    return {"deciding": {"K": {"E0_vs_F": contrast(bias=bias, half=half)}}}


def verdict_mapping() -> dict[str, bool]:
    """Test each row of the verdict mapping on synthetic contrasts; raise if any fails."""
    ok = synthetic_confirm(bias=1.0)
    second_stage = score.SECOND_STAGE_SENTENCE

    def verdict(confirm: dict[str, Any] | None = ok, *, checks: bool = True, **kw: Any) -> dict:
        return score.decide(dev=synthetic_dev(**kw), confirm=confirm, checks_ok=checks)

    def name(confirm: dict[str, Any] | None = ok, **kw: Any) -> str:
        return str(verdict(confirm, **kw)["verdict"])

    out = {
        "supported": name() == "supported",
        "interim_is_never_supported": name(None) == "partly supported",
        "c1_equal_to_bar_is_small_gain": name(c1=1.0, c1_half=0.4, c2=0.0) == "small gain",
        "c1_equal_to_raised_bar_is_small_gain": name(c1=1.5, c1_half=0.4, c2=0.0, h=1.5)
        == "small gain",
        "c1_just_above_bar_is_partly": name(c1=1.01, c1_half=0.4, c2=0.0) == "partly supported",
        "h_above_c1_fails_criterion_a": name(h=3.5) == "partly supported",
        "small_gain": name(c1=0.8, c1_half=0.4, c2=0.0) == "small gain",
        "e0f_loss_overrides_small_gain": verdict(c1=0.8, c1_half=0.4, c2=0.0, e0f=entry(-1.0, 0.5))[
            "verdict"
        ]
        == "not supported",
        "e0f_loss_over_small_gain_records_d2": verdict(
            c1=0.8, c1_half=0.4, c2=0.0, e0f=entry(-1.0, 0.5)
        )["rule"]
        == "d2",
        "e0f_loss_over_small_gain_sentence": second_stage
        in verdict(c1=0.8, c1_half=0.4, c2=0.0, e0f=entry(-1.0, 0.5))["sentences"],
        "e0f_loss_through_criterion_b_only_has_the_sentence": second_stage
        in verdict(c1=0.5, c1_half=0.2, e0f=entry(-1.0, 0.5))["sentences"],
        "e0f_loss_through_criterion_b_only_is_d2": verdict(
            c1=0.5, c1_half=0.2, e0f=entry(-1.0, 0.5)
        )["rule"]
        == "d2",
        "e0f_low_with_b_keeps_partly_and_has_no_sentence": second_stage
        not in verdict(e0f=entry(0.2, 0.1))["sentences"],
        "e0f_low_without_b_has_the_sentence": second_stage
        in verdict(e0f=entry(0.2, 0.1), c2=0.0)["sentences"],
        "k_loss_with_only_the_condition_of_e_is_b2": verdict(
            synthetic_confirm(bias=-3.0), c1=0.8, c1_half=0.4, c2=0.0
        )["rule"]
        == "b2",
        "k_loss_with_only_the_condition_of_e_not_supported": name(
            synthetic_confirm(bias=-3.0), c1=0.8, c1_half=0.4, c2=0.0
        )
        == "not supported",
        "k_loss_without_any_gain_is_f": verdict(
            synthetic_confirm(bias=-3.0), c1=0.8, c1_half=1.5, c2=0.0
        )["rule"]
        == "f",
        "k_loss_with_harm_and_a_small_c1_is_f": verdict(
            synthetic_confirm(bias=-3.0), c1=0.8, c1_half=0.4, c2=0.0, mae_d=-0.3
        )["rule"]
        == "f",
        "sparse_blocks_inconclusive": score.decide(
            dev={"sparse_blocks": True}, confirm=None, checks_ok=True
        )["verdict"]
        == "inconclusive",
        "no_gain_not_supported": name(c1=0.8, c1_half=1.5, c2=0.0) == "not supported",
        "refuted": name(ref_d=entry(-1.0, 0.5), ref_y=entry(-0.5, 0.2)) == "refuted",
        "refuted_needs_both": name(ref_d=entry(-1.0, 0.5)) == "supported",
        "k_loss_not_supported": name(synthetic_confirm(bias=-3.0)) == "not supported",
        "k_below_zero_without_loss_blocks_supported": name(synthetic_confirm(bias=-0.5, half=2.0))
        == "partly supported",
        "e0f_low_without_b_not_supported": name(e0f=entry(0.2, 0.1), c2=0.0) == "not supported",
        "e0f_low_with_b_partly": name(e0f=entry(0.2, 0.1)) == "partly supported",
        "e0f_loss_not_supported_with_b": name(e0f=entry(-1.0, 0.5)) == "not supported",
        "c8_loss_caps_at_partly": name(c8=-2.0, c8_half=0.5) == "partly supported",
        "c8_loss_sentence": "a trailing bias correction of E0 gets as much"
        in verdict(c8=-2.0, c8_half=0.5)["sentences"],
        "c8_loss_sentence_is_absent_when_d2_turns_partly_into_not_supported": (
            verdict(e0f=entry(0.2, 0.1), c2=0.0, c8=-2.0, c8_half=0.5)["rule"] == "d2"
            and score.TRAILING_CORRECTION_SENTENCE
            not in verdict(e0f=entry(0.2, 0.1), c2=0.0, c8=-2.0, c8_half=0.5)["sentences"]
        ),
        "a2_bias_limit_blocks_b": name(a2_bias=-1.5, c2=0.5, c1=0.5, c1_half=0.2) != "supported",
        "mae_harm_blocks_a": name(mae_d=-0.3, c2=0.0) != "partly supported",
        "crps_outside_d_harm_blocks_a": name(crps_out=-0.3, c2=0.0) == "not supported",
        "one_autumn_blocks_supported": name(year1=-0.1) == "partly supported",
        "one_autumn_sentence": "gain in one autumn only" in verdict(year1=-0.1)["sentences"],
        "seeds_below_80_percent": name(n_bad_seeds=3) == "partly supported",
        "seeds_exactly_80_percent": name(n_bad_seeds=2) == "supported",
        "few_seeds_inconclusive": name(min_seeds=7) == "inconclusive",
        "stop_line_before_finish_inconclusive": name(stop_line=True, seeds_finished=8)
        == "inconclusive",
        "stop_line_after_finish_supported": name(stop_line=True) == "supported",
        "failed_check_inconclusive": verdict(checks=False)["verdict"] == "inconclusive",
        "leakage_invalid": score.decide(
            dev=synthetic_dev(), confirm=ok, checks_ok=True, leakage_found=True
        )["verdict"]
        == "invalid",
    }
    assert all(out.values()), f"verdict mapping test failed: {out}"
    return out


def phases_script_guards(*, phases_path: Path, phases: str) -> dict[str, bool]:
    """Check that the phases script's hash is recorded and enforced, and its registration test.

    Args:
        phases_path: The phases script.
        phases: Its text.

    Returns:
        Whether `PHASES_SH_SHA256` equals the script's hash, whether a copy of the script that
        differs by one byte exits with code 5, and whether the script's registration regex equals
        `REGISTRATION_PATTERN` and accepts and rejects the right lines.
    """
    out: dict[str, bool] = {}
    out["phases_sha256_constant_equals_the_script"] = (
        hashlib.sha256(phases_path.read_bytes()).hexdigest() == PHASES_SH_SHA256
    )
    with tempfile.TemporaryDirectory() as folder:
        inner = Path(folder) / "a" / "b"
        inner.mkdir(parents=True)
        shutil.copy(paths.CODE_DIR / "e00800_checks.py", inner / "e00800_checks.py")
        (inner / "e00800_phases.sh").write_text(phases + "\n# one byte more\n")
        run = subprocess.run(
            ["bash", str(inner / "e00800_phases.sh")],
            env=os.environ | {"DATA_PATH_INTERNAL": folder},
            capture_output=True,
            check=False,
        )
    out["phases_script_with_another_hash_exits_5"] = run.returncode == paths.MARKER_EXIT_CODE
    out["phases_script_holds_the_registration_pattern"] = REGISTRATION_PATTERN in phases
    pattern = re.compile(REGISTRATION_PATTERN, flags=re.MULTILINE)
    good = pattern.search(REGISTRATION_SAMPLE_LINE)
    out["registration_pattern_accepts_the_sample_line"] = bool(
        good and good.groups() == ("1.65", "partly supported")
    )
    unregistered = "A page that says 1.65 and partly supported, and 11.65 points, in prose."
    out["registration_pattern_rejects_prose"] = pattern.search(unregistered) is None
    out.update(registration_test_guards(phases=phases))
    return out


def registration_test_guards(*, phases: str) -> dict[str, bool]:
    """Run the Python of the script's `need_registration` against a throwaway repository.

    Args:
        phases: The text of the phases script.

    Returns:
        Whether the script's test exits 0 for one exact registration line and 1 for prose that
        holds the same numbers, two registration lines, a line whose h differs, and a line whose
        predicted verdict differs.
    """
    start = phases.index("need_registration()")
    body = phases[start:].split("<<'PYEOF'\n", maxsplit=1)[1].split("\nPYEOF", maxsplit=1)[0]
    slug = "check-slug"
    pages = {
        "exact": f"Intro.\n\n{REGISTRATION_SAMPLE_LINE}\n\nMore.\n",
        "prose": "The page says 1.65 and partly supported, and 11.65 points, in prose.\n",
        "two_lines": f"{REGISTRATION_SAMPLE_LINE}\n\n{REGISTRATION_SAMPLE_LINE}\n",
        "other_h": REGISTRATION_SAMPLE_LINE.replace("1.65", "11.65") + "\n",
        "other_verdict": REGISTRATION_SAMPLE_LINE.replace("partly supported", "supported") + "\n",
    }
    out: dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as folder:
        top = Path(folder).resolve()
        scores = top / "scores"
        scores.mkdir()
        (scores / "power.json").write_text('{"h": 1.65}')

        def git(*arguments: str) -> str:
            return subprocess.run(
                ["git", "-c", "user.name=check", "-c", "user.email=check@example.com", *arguments],
                cwd=top,
                check=True,
                capture_output=True,
                text=True,
            ).stdout.strip()

        git("init", "-q")
        page_path = top / "docs" / "ml-experiments" / slug / "result.md"
        page_path.parent.mkdir(parents=True)
        for case, page in pages.items():
            page_path.write_text(page)
            git("add", "docs")
            git("commit", "-q", "-m", case)
            claim = top / f"{case}.json"
            claim.write_text(
                json.dumps(
                    {
                        "h": 1.65,
                        "predicted_verdict": "partly supported",
                        "commit": git("rev-parse", "HEAD"),
                    }
                )
            )
            run = subprocess.run(
                [
                    sys.executable,
                    "-c",
                    body,
                    str(claim),
                    str(scores / "power.json"),
                    str(top),
                    slug,
                ],
                check=False,
                capture_output=True,
            )
            out[f"registration_test_{case}_exits_{0 if case == 'exact' else 1}"] = (
                run.returncode == (0 if case == "exact" else 1)
            )
    return out


def facts_and_leakage_guards() -> dict[str, bool]:
    """Check `facts_committed` against a throwaway git repository, and the leakage file's arms."""
    out: dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as folder:
        top = Path(folder).resolve()
        code, docs, scores = top / "code", top / "docs", top / "scores"
        for directory in (code, docs, scores):
            directory.mkdir()

        def git(*arguments: str) -> None:
            subprocess.run(
                ["git", "-c", "user.name=check", "-c", "user.email=check@example.com", *arguments],
                cwd=top,
                check=True,
                capture_output=True,
            )

        git("init", "-q")
        (docs / "facts_dev.json").write_text('{"a": 1}')
        (scores / "facts_dev.json").write_text('{"a": 1}')
        git("add", "docs")
        git("commit", "-q", "-m", "one")
        with (
            mock.patch.object(paths, "CODE_DIR", code),
            mock.patch.object(paths, "DOCS_DIR", docs),
            mock.patch.object(paths, "SCORE_DIR", scores),
            mock.patch.object(paths, "SMOKE", False),
            mock.patch.object(paths, "STANDIN", False),
        ):
            out["facts_committed_when_equal_to_head"] = score.facts_committed(name="dev")
            (docs / "facts_dev.json").write_text('{"a": 2}')
            (scores / "facts_dev.json").write_text('{"a": 2}')
            git("add", "docs")
            out["facts_staged_but_not_committed_is_not_committed"] = not score.facts_committed(
                name="dev"
            )
            git("commit", "-q", "-m", "two")
            out["facts_committed_after_the_commit"] = score.facts_committed(name="dev")
            (scores / "facts_dev.json").write_text('{"a": 3}')
            out["facts_differing_from_head_are_not_committed"] = not score.facts_committed(
                name="dev"
            )
            out["facts_missing_are_not_committed"] = not score.facts_committed(name="confirm")
            (scores / "facts_dev.json").write_text('{"a": 4}')
            (docs / "facts_dev.json").write_text('{"a": 4}\n')
            git("add", "docs")
            git("commit", "-q", "-m", "three")
            out["facts_committed_with_a_final_newline_added_by_a_hook"] = score.facts_committed(
                name="dev"
            )
        leaking = top / "leakage_found.json"
        with (
            mock.patch.object(paths, "LEAKAGE_FOUND_PATH", leaking),
            mock.patch.object(paths, "CHECKS_PATH", top / "no_checks.json"),
        ):
            out["no_leakage_file_is_no_leakage"] = not score.leakage_found()
            leaking.write_text('{"arms": ["M", "MF"]}')
            out["leakage_only_in_m_or_mf_leaves_f_standing"] = not score.leakage_found()
            leaking.write_text('{"arms": ["M", "F"]}')
            out["leakage_naming_f_is_leakage"] = score.leakage_found()
            leaking.write_text("{}")
            out["leakage_file_without_arms_is_leakage"] = score.leakage_found()
    return out


def table_and_checks_guards() -> dict[str, bool]:
    """Test `checks_pass`, `require_current_table`, and `require_dev_from_current_code`.

    Each case would pass if the guard it tests were deleted, so each asserts the refusal.

    Returns:
        Whether each guard refuses what it must and accepts a good input.
    """
    out: dict[str, bool] = {}
    with tempfile.TemporaryDirectory() as folder:
        top = Path(folder)
        sections = {
            "look_ahead_rows": {},
            "fit_rows": {},
            "known_answer": {"control": {"passed": True}},
            "verdict_mapping": {"case": True},
            "synthetic": {"case": True},
            "guards": {"case": True},
        }
        checks_path = top / "checks.json"
        with mock.patch.object(paths, "CHECKS_PATH", checks_path):
            checks_path.write_text(json.dumps(sections))
            out["checks_pass_accepts_all_sections_passing"] = score.checks_pass()
            checks_path.write_text(json.dumps(sections | {"synthetic": {"case": False}}))
            out["checks_pass_refuses_a_failed_synthetic_check"] = not score.checks_pass()
        table = top / "table.parquet"
        table.write_text("table")
        history = table.with_suffix(".json")
        history.write_text(json.dumps({"fit_code": paths.fit_code_fingerprint()}))

        def refused() -> bool:
            try:
                score.require_current_table(path=table)
            except RuntimeError:
                return True
            return False

        out["table_without_a_stamp_is_refused"] = refused()
        p745.write_stamp(path=table, stamp="check")
        out["table_with_current_fit_code_is_accepted"] = not refused()
        history.write_text(json.dumps({"fit_code": "another"}))
        out["table_with_another_fit_code_is_refused"] = refused()
        history.write_text(json.dumps({}))
        out["table_with_no_fit_code_is_refused"] = refused()
        with mock.patch.object(paths, "SCORE_DIR", top):
            facts = top / "facts_dev.json"

            def dev_refused() -> bool:
                try:
                    score.require_dev_from_current_code(group="first")
                except SystemExit:
                    return True
                return False

            out["missing_facts_dev_is_refused"] = dev_refused()
            facts.write_text(json.dumps({"code": "another"}))
            out["facts_dev_from_other_code_is_refused"] = dev_refused()
            facts.write_text(json.dumps({"code": paths.code_fingerprint()}))
            out["facts_dev_from_current_code_is_accepted"] = not dev_refused()
    return out


def guard_checks() -> dict[str, Any]:
    """Run the three cheap guards of the `ml-experiment` skill."""
    out: dict[str, Any] = {}
    for module_name in SCRIPT_NAMES:
        importlib.import_module(module_name)
    out["imports_resolve_and_attributes_exist"] = True
    try:
        msg = "synthetic failure for the guard"
        raise RuntimeError(msg)  # noqa: TRY301
    except RuntimeError as error:
        with tempfile.TemporaryDirectory() as folder:
            record_path = paths.write_failure(error=error, folder=Path(folder))
            record = json.loads(record_path.read_text())
    out["failure_record_stores_message_and_traceback"] = (
        "synthetic failure for the guard" in record["message"]
        and "RuntimeError" in record["traceback"]
        and "guard_checks" in record["traceback"]
    )
    codes = OWN_EXIT_CODES
    out["exit_codes_are_distinct_and_non_zero"] = len(set(codes)) == len(codes) and 0 not in codes
    phases_path = paths.CODE_DIR / "e00800_phases.sh"
    phases = phases_path.read_text()
    out["phases_script_names_every_exit_code"] = all(f"{code}" in phases for code in codes)
    out.update(phases_script_guards(phases_path=phases_path, phases=phases))
    out.update(facts_and_leakage_guards())
    out.update(table_and_checks_guards())
    with tempfile.TemporaryDirectory() as folder:
        run = subprocess.run(
            [
                sys.executable,
                "-c",
                "import e00800_common as p; p.guarded_main(lambda: 1 / 0)",
            ],
            env=os.environ | {"E00800_DATA_DIR": folder},
            capture_output=True,
            check=False,
        )
        records = list((Path(folder) / "failures").glob("*.json"))
    out["failed_chain_exit_code"] = run.returncode
    out["failed_chain_exits_with_failure_code_not_busy_code"] = (
        run.returncode == paths.FAILURE_EXIT_CODE != paths.GPU_BUSY_EXIT_CODE and len(records) == 1
    )
    assert all(v for k, v in out.items() if k != "failed_chain_exit_code"), f"guards failed: {out}"
    return out


def standin_check() -> dict[str, Any]:
    """Check the facts files of the stand-in dry run on experiment 795's stored tables.

    The dry run's job is to run the deciding code on real tables, so this part asserts that every
    facts file exists, is marked `standin`, carries the code fingerprint, and that both groups
    produced a verdict from the registered mapping (not `inconclusive` or `invalid`, which the
    stand-in tables cannot cause). The numbers themselves are not read.

    Returns:
        The files found and the interim verdict, the verdict, and the rule that matched.

    Raises:
        AssertionError: If a file is missing or marked wrongly, or no verdict was produced.
    """
    allowed = {"supported", "partly supported", "small gain", "not supported", "refuted"}
    out: dict[str, Any] = {}
    for name in ("dev", "confirm", "dev_second", "confirm_second"):
        facts = json.loads((paths.SCORE_DIR / f"facts_{name}.json").read_text())
        assert facts["standin"] is True, f"facts_{name}.json is not marked as a stand-in"
        assert facts["code"] == paths.code_fingerprint(), f"facts_{name}.json: stale code"
        out[name] = "written"
    dev = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
    interim = dev["decision_interim"]["verdict"]
    decision = json.loads((paths.SCORE_DIR / "facts_confirm.json").read_text())["decision"]
    assert interim in allowed, f"the interim verdict is {interim!r}"
    assert decision["verdict"] in allowed, f"the verdict is {decision['verdict']!r}"
    for key in ("per_seed", "leave_one_farm_out", "autumns", "case_table", "deciding"):
        assert dev[key], f"facts_dev.json holds no {key}"
    out |= {"interim_verdict": interim, "verdict": decision["verdict"], "rule": decision["rule"]}
    return out


def main() -> None:
    """Run one part of the checks and write its section of `checks.json`."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part",
        choices=["inputs", "known-answer", "keys", "verdict", "synthetic", "guards", "standin"],
        required=True,
    )
    parser.add_argument("--sites", nargs="+", default=None)
    args = parser.parse_args()
    if args.part == "inputs":
        sites = args.sites or pv_sites()["site"].to_list()
        rows = {site: c795.check_rows(site=site) for site in sites}
        merge_checks(
            name="look_ahead_rows",
            content={
                "examples_first_farm": next(iter(rows.values()))["examples"],
                "scored_rows_per_farm": {site: r["scored_rows"] for site, r in rows.items()},
                "largest_difference_to_792_table": max(
                    r["largest_difference_to_792_table"] for r in rows.values()
                ),
            },
        )
        merge_checks(name="fit_rows", content=check_fit_rows())
    elif args.part == "known-answer":
        result = known_answer()
        merge_checks(name="known_answer", content=result)
        if not all(v["passed"] for v in result.values()):
            msg = f"known-answer control failed: {result}"
            raise AssertionError(msg)
    elif args.part == "keys":
        merge_checks(name="table_keys", content=table_keys())
    elif args.part == "verdict":
        merge_checks(name="verdict_mapping", content=verdict_mapping())
    elif args.part == "standin":
        merge_checks(name="standin", content=standin_check())
    elif args.part == "synthetic":
        merge_checks(name="synthetic", content=synthetic_checks())
    else:
        merge_checks(name="guards", content=guard_checks())
    print(json.dumps(json.loads(paths.CHECKS_PATH.read_text()), indent=1, default=str)[:4000])


if __name__ == "__main__":
    paths.guarded_main(main)
