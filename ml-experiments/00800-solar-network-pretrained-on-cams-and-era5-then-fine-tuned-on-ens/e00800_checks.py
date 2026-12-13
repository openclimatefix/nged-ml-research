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
- **verdict**. Each row of the verdict mapping on synthetic contrasts.
- **synthetic**. Unit-style checks on tiny synthetic data: an origin placed mid-window, a negative
  control that the fit-set assertion catches a leaking mask, and the fine-tune loop on a tiny
  network (learning rate 0 leaves the state unchanged, and at least one epoch is always taken).
- **guards**. The three cheap guards of the `ml-experiment` skill: every attribute taken from an
  imported module exists, a failure record stores the message and the traceback, and a failed chain
  exits with a non-zero code that differs from the busy-GPU code.

    PYTHONPATH=<folders of experiments 666, 742, 745, 791, 792, 795, and 800> \
        .venv/bin/python ml-experiments/00800-*/e00800_checks.py --part inputs
"""

import argparse
import importlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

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
        ),
        score: ("decide",),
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
        out[family] = {
            "start_family": paths.START_FAMILY_795[family],
            "rows_795": stored.height,
            "rows_matched": both.height,
            "same_keys": same_keys,
            "largest_difference_points": worst,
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
    stop_start = fit.stop_start_of(refit=refit)
    cut = refit - timedelta(days=paths.REFIT_GAP_DAYS)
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
    stop_us = fit.epoch_us(moment=fit.stop_start_of(refit=refit))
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
    out.update(fine_tune_checks(fit_set=ens_fit))
    assert all(out.values()), f"synthetic checks failed: {out}"
    return out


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

    def verdict(confirm: dict[str, Any] | None = ok, *, checks: bool = True, **kw: Any) -> dict:
        return score.decide(dev=synthetic_dev(**kw), confirm=confirm, checks_ok=checks)

    def name(confirm: dict[str, Any] | None = ok, **kw: Any) -> str:
        return str(verdict(confirm, **kw)["verdict"])

    out = {
        "supported": name() == "supported",
        "interim_is_never_supported": name(None) == "partly supported",
        "c1_equal_to_bar_is_not_above": name(c1=1.0, c1_half=0.4, c2=0.0) != "partly supported",
        "h_above_c1_fails_criterion_a": name(h=3.5) == "partly supported",
        "small_gain": name(c1=0.8, c1_half=0.4, c2=0.0) == "small gain",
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
    phases = (paths.CODE_DIR / "e00800_phases.sh").read_text()
    out["phases_script_names_every_exit_code"] = all(f"{code}" in phases for code in codes)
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


def main() -> None:
    """Run one part of the checks and write its section of `checks.json`."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--part",
        choices=["inputs", "known-answer", "keys", "verdict", "synthetic", "guards"],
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
    elif args.part == "synthetic":
        merge_checks(name="synthetic", content=synthetic_checks())
    else:
        merge_checks(name="guards", content=guard_checks())
    print(json.dumps(json.loads(paths.CHECKS_PATH.read_text()), indent=1, default=str)[:4000])


if __name__ == "__main__":
    paths.guarded_main(main)
