# ruff: noqa: E501, PLR0915
"""Experiment 770: the checks that run before and between the fits.

Usage: python e00770_checks.py SUBCOMMAND [--fold FOLD] [--device cpu|cuda] [--fresh]

Each subcommand writes `checks/<name>.json` under the data root and exits 4 on failure.

CPU only, no closure: `storage`, `flagged`.
CPU, with the installed power grid: `inputs`.
One fold per process (the closure installs once per process; building a fold's data uploads a table
to the GPU, so the plan runs these with `--device cuda` under the GPU lock): `adapter`, `origin`,
`ens-fallback`, `synthetic`, `poison`, `poison-train`, `hidden-power`.
After the hidden fits: `hidden-compare`.

`--fresh` builds M0f's sources (history ages 1 to 14, power cap of 3.5 hours) instead of the default
sources, for `adapter`, `origin`, `ens-fallback`, and `poison-train`.
"""

import argparse
import json
import os
import sys
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import e00740_common as k740  # ty: ignore[unresolved-import]
import e00770_common as mine
import e00770_level as level
import numpy as np
import polars as pl

STEP_US: Final[int] = 1_800_000_000
GRID_START_US: Final[int] = 1_567_296_000_000_000
"""2019-09-01 00:00 UTC, experiment 422's grid start (the adapter asserts it equals `lay.GRID_START_US`)."""
DAY_STEPS: Final[int] = 48
NATIVE_OFFSET: Final[int] = 6
HOUR_US: Final[int] = 3_600_000_000
DENSE_SAMPLE_KEYS: Final[int] = 50
POISON_VALUE: Final[float] = 1e6
MAX_FALLBACK_SHARE: Final[float] = mine.MAX_FALLBACK_SHARE
"""The fallback limit; `e00770_common.MAX_FALLBACK_SHARE` gives its reasoning."""


def checks_dir() -> Path:
    """Return the folder of the check records."""
    return mine.DATA_DIR / "checks"


def write_check(*, name: str, record: dict[str, Any]) -> None:
    """Write `checks/<name>.json`."""
    text = json.dumps(record, indent=1, default=str)
    mine.write_text_atomic(path=checks_dir() / f"{name}.json", text=text)
    print(text, flush=True)


def fail(*, message: str) -> None:
    """Raise the exception that ends the process with exit code 4."""
    raise mine.CheckFailedError(message)


# --- shared data ------------------------------------------------------------------------------


def observed_of_chain(*, arm: str) -> Path:
    """Return the observed-power file of this experiment's chain, whatever the arm."""
    return mine.observed_path()


def install_truth() -> None:
    """Install arm R's power as the fits do: experiment 760's grid, flags, and grid end."""
    import e00410_stale_predict as stale  # ty: ignore[unresolved-import]
    import e00633_common as k633  # ty: ignore[unresolved-import]

    os.environ["E00740_ROOT"] = str(mine.chain_root())
    os.environ["E00669_HIDE"] = "0"
    k633.GRID_END = mine.GRID_END  # ty: ignore[invalid-assignment]
    k740.observed_path = observed_of_chain
    mine.link_chain(root=mine.chain_root())
    k740.install_arm(arm="R")
    stale.FLAGGED_KEYS = mine.FLAGGED_KEYS


def truth_arrays() -> tuple[dict[str, np.ndarray], dict[int, float]]:
    """Install arm R under the chain root and return the cleaned truth per site and the capacities."""
    install_truth()
    clean, capacity, _ = k740.cleaned_truth()
    return clean, capacity


# --- inputs --------------------------------------------------------------------------------------


def missing_stored_files() -> dict[str, list[str]]:
    """Return the stored files of experiments 760 that the arms read, grouped by kind, that are missing.

    The fits read arm R's pre-trained encoders (22 folds, seeds 0 to 3) and B1 statistics, the
    scorer reads arm R's forecasts (22 folds, seeds 0 to 9), the baselines, and the truth.
    """
    wanted: dict[str, list[Path]] = {
        "pretrained encoders": [
            mine.E760_PRETRAINED / f"{fold}_s{seed}.pt"
            for fold in mine.FOLDS_ALL
            for seed in mine.SEEDS
        ],
        "B1 statistics": [mine.E760_STATS / f"{fold}.npz" for fold in mine.FOLDS_ALL],
        "arm R forecasts": [
            mine.control_path(fold=fold, seed=seed)
            for fold in mine.FOLDS_ALL
            for seed in mine.CONTROL_SEEDS
        ],
        "baselines": [
            mine.E760_BASELINES / name / f"{fold}.parquet"
            for name in ("climatology", "manual_heuristic")
            for fold in mine.FOLDS_ALL
        ],
        "inputs": [
            mine.OBSERVED, mine.FLAGGED_KEYS, mine.E760_TRUTH, mine.E760_CAPACITY,
            mine.E760_INPUTS / "raw_test", mine.E760_W560 / "expected" / "expected_ft_cols.npy",
            mine.E760_INPUTS / "ens_summary_nodes", mine.E760_INPUTS / "trailing437_nodes",
            mine.E760_INPUTS / "raw",
        ],
    }  # fmt: skip
    return {
        kind: [str(p) for p in paths if not p.exists()]
        for kind, paths in wanted.items()
        if any(not p.exists() for p in paths)
    }


def flagged_per_fold() -> dict[str, dict[str, int]]:
    """Return, per fold, the `substation_zero` half-hours that the cleaning drops at each series.

    A flagged half-hour is a missing reading in the cleaned power, so it leaves the training window
    (flags before the cutoff) and the scored rows (flags in the month and the 15 days after it).
    """
    import e00770_inputs as inputs

    out: dict[str, dict[str, int]] = {}
    for fold in mine.FOLDS_ALL:
        year, mon = (int(part) for part in fold.split("-"))
        cutoff = datetime(year, mon, 1, tzinfo=UTC)
        out[fold] = inputs.flagged_counts(cutoff_us=int(cutoff.timestamp() * 1e6), month=fold)
    return out


def inputs_check() -> None:
    """Check experiment 760's stored files, capacities, flags, truth, and the sign of series 28."""
    missing = missing_stored_files()
    if missing:
        fail(
            message=f"files of experiment 760 are missing: { {k: v[:3] for k, v in missing.items()} }"
        )
    capacity_760 = {int(k): float(v) for k, v in json.loads(mine.E760_CAPACITY.read_text()).items()}
    for series, value in mine.CAPACITY_MW.items():
        if abs(capacity_760[series] - value) > 0.05:
            fail(message=f"series {series}: capacity {capacity_760[series]}, plan {value}")
    flags = pl.read_parquet(mine.FLAGGED_KEYS)
    counts = {int(k): int(v) for k, v in flags.group_by("time_series_id").len().iter_rows()}
    if counts != mine.FLAG_COUNTS_ALL:
        fail(message=f"flag counts {counts}, expected {mine.FLAG_COUNTS_ALL}")
    clean, capacity = truth_arrays()
    sign = float(np.nanmean(clean["D1"]))
    if sign <= 0:
        fail(message=f"series 28's mean cleaned reading is {sign}")
    for series, value in mine.CAPACITY_MW.items():
        if abs(capacity[series] - value) > 0.05:
            fail(message=f"series {series}: capacity {capacity[series]}, plan {value}")
    truth = pl.read_parquet(mine.E760_TRUTH)
    mean_28 = truth.filter(pl.col("time_series_id") == mine.SERIES_28)["observed"].mean()
    if mean_28 is None or float(mean_28) <= 0:  # ty: ignore[invalid-argument-type]
        fail(message=f"the stored truth of series 28 has mean {mean_28}")
    per_fold = flagged_per_fold()
    write_check(name="flagged_per_fold", record=per_fold)
    write_check(
        name="inputs",
        record={
            "flag_counts": counts,
            "series_28_mean_share": sign,
            "capacity_mw": capacity,
            "stage_1_encoders": f"{len(mine.FOLDS_ALL)} folds x {len(mine.SEEDS)} seeds present",
            "arm_r_forecasts": f"{len(mine.FOLDS_ALL)} folds x {len(mine.CONTROL_SEEDS)} seeds present",
            "folds": list(mine.FOLDS_ALL),
        },
    )


# --- checks that need the closure (one fold per process) -------------------------------------------


def with_fold(
    *, fold: str, phase: str, device: str, fresh: bool = False, hidden: bool = False,
    keep_rows: bool = False,
) -> Any:  # fmt: skip
    """Install the closure for one fold and return the pipeline and the fold data."""
    import e00770_inputs as inputs

    pipe = inputs.load_closure(month=fold, phase=phase, hidden=hidden)
    data = inputs.build_fold_data(
        pipe=pipe, device=device, fresh=fresh, hidden=hidden, keep_rows=keep_rows
    )
    return pipe, data


def fallback_shares(
    *, found: np.ndarray, c_all: np.ndarray, wanted: np.ndarray, first_age: int
) -> dict[str, Any]:  # fmt: skip
    """Return the wanted and fallback history cells per series and pooled, for the given contract origins.

    Args:
        found: Shape (series, grid); whether each half-hour has its stored ENS row.
        c_all: The contract-origin grid index of every origin counted.
        wanted: Shape (14, 48, N_ENS_COLUMNS); True where the live rule reads the ENS.
        first_age: The age in days of the newest history row.

    Returns:
        The wanted and fallback cell counts per series and pooled, with their shares.
    """
    ages = np.arange(first_age, first_age + 14)
    idx = c_all[:, None, None] - 48 * ages[None, :, None] + np.arange(48)[None, None, :]
    per_token = wanted.sum(axis=-1)  # ENS features wanted at each token slot
    wanted_total = fallback = 0
    per_series = {}
    for row, series in enumerate(mine.SERIES):
        miss = ~found[row][idx]  # (N, 14, 48)
        w_series = int(len(c_all) * wanted.sum())
        f_series = int((miss * per_token[None]).sum())
        per_series[str(series)] = {
            "wanted": w_series, "fallback": f_series, "share": f_series / w_series,
        }  # fmt: skip
        wanted_total += w_series
        fallback += f_series
    return {
        "origins": len(c_all), "per_series": per_series, "wanted_cells": wanted_total,
        "fallback_cells": fallback, "share": fallback / wanted_total,
    }  # fmt: skip


def scored_pass(*, fold: str, device: str, fresh: bool, out: Path) -> None:
    """Count the fallback cells at the scored origins of one fold and write them to `out` (own process).

    The training pass and this pass need different closures (the train phase hides power), and
    `k740.install_arm` may run once per process, so `ens_fallback` runs this pass in a child
    process through the hidden subcommand `ens-scored`.
    """
    import e00713_layout as lay  # ty: ignore[unresolved-import]
    import e00770_inputs as inputs

    _pipe, data = with_fold(fold=fold, phase="predict", device=device, fresh=fresh)
    first_age = mine.FRESH_FIRST_AGE if fresh else mine.DEFAULT_FIRST_AGE
    table = inputs.cell_sources(rule_name="L", first_age=first_age)
    wanted = table[..., : inputs.N_ENS_COLUMNS] == 2  # experiment 725's SRC_ENS
    scored_c = np.asarray(data.test_origin_idx) + lay.NATIVE_OFFSET_STEPS
    shares = fallback_shares(
        found=data.ens_found, c_all=scored_c, wanted=wanted, first_age=first_age
    )
    out.write_text(json.dumps(shares))


def run_scored_pass(*, fold: str, device: str, fresh: bool) -> dict[str, Any]:
    """Run `scored_pass` in a child process and return its shares."""
    import subprocess
    import tempfile

    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "scored.json"
        command = [
            sys.executable, str(Path(__file__).resolve()), "ens-scored", "--fold", fold,
            "--device", device, "--out", str(out),
        ]  # fmt: skip
        if fresh:
            command.append("--fresh")
        subprocess.run(command, check=True)
        return json.loads(out.read_text())


def day_set(*, ranges: tuple[tuple[str, str], ...]) -> set[str]:
    """Return the ISO dates of inclusive date ranges."""
    days: set[str] = set()
    for first, last in ranges:
        day = datetime.fromisoformat(first).date()
        end = datetime.fromisoformat(last).date()
        while day <= end:
            days.add(day.isoformat())
            day += timedelta(days=1)
    return days


def ens_gap_day_findings(*, found: np.ndarray, lo: int, cut: int) -> dict[str, Any]:
    """Compare the days with a missing ENS row in the stage 2 window with the disclosed gap days.

    Args:
        found: Shape (series, grid); whether each half-hour has its stored ENS row.
        lo: The first grid index of the window.
        cut: The first grid index after the window.

    Returns:
        Per series, the observed days (those wholly inside the window with a half-hour missing),
        the expected days (the disclosed ranges inside the window), and whether they are equal.
    """
    first_day = -(-lo // DAY_STEPS)
    last_day = cut // DAY_STEPS  # exclusive
    start = datetime.fromtimestamp(GRID_START_US / 1e6, tz=UTC).date()
    window_days = {(start + timedelta(days=d)).isoformat(): d for d in range(first_day, last_day)}
    out: dict[str, Any] = {}
    for row, series in enumerate(mine.SERIES):
        observed = {
            iso
            for iso, d in window_days.items()
            if not bool(found[row, d * DAY_STEPS : (d + 1) * DAY_STEPS].all())
        }
        ranges = mine.ENS_GAP_DAYS_BY_SERIES.get(series, ())
        expected = day_set(ranges=ranges) & set(window_days)
        out[str(series)] = {
            "observed": sorted(observed), "expected": sorted(expected),
            "match": observed == expected,
        }  # fmt: skip
    return out


def ens_fallback(*, fold: str, device: str, fresh: bool) -> None:
    """Count the history cells that fall back from ENS to analysis weather, in training and at scored origins.

    The limit `MAX_FALLBACK_SHARE` gates the training-window share, pooled and for each series
    alone. The scored-origin share is recorded and printed without a gate; it is counted in a
    child process, because one process can install arm R once. The days with a missing ENS row
    in the training window must equal the disclosed gap days, per series.
    """
    import e00713_layout as lay  # ty: ignore[unresolved-import]
    import e00770_inputs as inputs

    _pipe, data = with_fold(fold=fold, phase="train", device=device, fresh=fresh)
    first_age = mine.FRESH_FIRST_AGE if fresh else mine.DEFAULT_FIRST_AGE
    table = inputs.cell_sources(rule_name="L", first_age=first_age)
    wanted = table[..., : inputs.N_ENS_COLUMNS] == 2  # experiment 725's SRC_ENS
    cut = data.cutoff_idx
    lo = cut - mine.STAGE2_WINDOW_DAYS * lay.STEPS_PER_DAY
    c_all = np.arange(lo // 48 * 48 + 24, cut + 1, 48)
    c_all = c_all[c_all >= lo]
    out: dict[str, Any] = {
        "fold": fold, "fresh": fresh, "cells_per_origin": int(wanted.sum()),
        "flagged_dropped": data.dropped_per_fold,
    }  # fmt: skip
    train = fallback_shares(found=data.ens_found, c_all=c_all, wanted=wanted, first_age=first_age)
    out.update(train)
    gaps = ens_gap_day_findings(found=data.ens_found, lo=lo, cut=cut)
    out["ens_gap_days"] = gaps
    del data
    scored = run_scored_pass(fold=fold, device=device, fresh=fresh)
    out["scored"] = scored
    suffix = " (fresh)" if fresh else ""
    for label, part in (("training", train), ("scored origins", scored)):
        by_series = {k: f"{v['share']:.3%}" for k, v in part["per_series"].items()}
        print(
            f"{fold}{suffix}: {part['fallback_cells']:,} of {part['wanted_cells']:,} {label} history"
            f" cells fall back ({part['share']:.4%}; by series {by_series})",
            flush=True,
        )
    write_check(name=f"ens_fallback_{fold}{'_fresh' if fresh else ''}", record=out)
    for message in fallback_failures(fold=fold, training=train):
        fail(message=message)
    for series, found_gaps in gaps.items():
        if not found_gaps["match"]:
            fail(
                message=f"{fold}: series {series} has ENS rows missing on days {found_gaps['observed']},"
                f" not the disclosed gap days {found_gaps['expected']}"
            )


def fold_cutoff_idx(*, fold: str) -> int:
    """Return the grid index of the first half-hour of the fold's month (the fold's training cutoff)."""
    year, month = (int(x) for x in fold.split("-"))
    start = datetime.fromtimestamp(GRID_START_US / 1e6, tz=UTC).date()
    return (datetime(year, month, 1, tzinfo=UTC).date() - start).days * DAY_STEPS


def all_folds_fallback(*, device: str) -> None:
    """Check the training-window fallback share of every fold, from one build of the stored ENS table.

    The `found` mask does not depend on the fold, so one closure serves all folds. Each fold's
    window and shares are those of `ens_fallback` (the same `fallback_shares`), for the default
    first age (2) and the fresh first age (1). The check fails where a fold breaks the limit, and
    the record holds each fold's shares and the maxima.
    """
    import e00713_layout as lay  # ty: ignore[unresolved-import]
    import e00770_inputs as inputs

    _pipe, data = with_fold(fold=mine.TIMING_FOLD, phase="train", device=device)
    if data.cutoff_idx != fold_cutoff_idx(fold=mine.TIMING_FOLD):
        fail(message="the cutoff of the timing fold differs from its month start")
    found = data.ens_found
    record: dict[str, Any] = {}
    problems: list[str] = []
    for label, first_age in (("default", mine.DEFAULT_FIRST_AGE), ("fresh", mine.FRESH_FIRST_AGE)):
        table = inputs.cell_sources(rule_name="L", first_age=first_age)
        wanted = table[..., : inputs.N_ENS_COLUMNS] == 2  # experiment 725's SRC_ENS
        per_fold: dict[str, Any] = {}
        for fold in mine.FOLDS_ALL:
            cut = fold_cutoff_idx(fold=fold)
            lo = cut - mine.STAGE2_WINDOW_DAYS * lay.STEPS_PER_DAY
            c_all = np.arange(lo // 48 * 48 + 24, cut + 1, 48)
            c_all = c_all[c_all >= lo]
            part = fallback_shares(found=found, c_all=c_all, wanted=wanted, first_age=first_age)
            per_fold[fold] = part
            problems += [
                f"{label} first age: {m}" for m in fallback_failures(fold=fold, training=part)
            ]
        record[label] = {
            "per_fold": per_fold,
            "max_pooled": max(p["share"] for p in per_fold.values()),
            "max_series_28": max(p["per_series"]["28"]["share"] for p in per_fold.values()),
            "max_series_27": max(p["per_series"]["27"]["share"] for p in per_fold.values()),
        }  # fmt: skip
        print(
            f"{label} first age: max pooled {record[label]['max_pooled']:.3%}, max series 28"
            f" {record[label]['max_series_28']:.3%}, max series 27 {record[label]['max_series_27']:.3%}",
            flush=True,
        )
    write_check(name="all_folds_fallback", record=record)
    for message in problems:
        fail(message=message)


def fallback_failures(*, fold: str, training: dict[str, Any]) -> list[str]:
    """Return why a fold's training-window fallback share breaks the limit (empty when it does not).

    Only the training window is gated. The share at the scored origins is recorded and reported
    but never fails the check, because the gaps in series 28's stored ENS table fall on scored
    origins as well and the limit would stop every run.
    """
    problems = []
    if training["share"] > MAX_FALLBACK_SHARE:
        problems.append(
            f"{fold}: {training['share']:.2%} of the training history cells fall back to analysis weather"
        )
    problems.extend(
        f"{fold}: series {series} has {v['share']:.2%} of its training history cells fall back to analysis weather"
        for series, v in training["per_series"].items()
        if v["share"] > MAX_FALLBACK_SHARE
    )
    return problems


def adapter(*, fold: str, device: str, fresh: bool) -> None:
    """Check the adapter on one fold: finite arrays, arm R's encoders, the weather tables, the grid."""
    import e00713_layout as lay  # ty: ignore[unresolved-import]
    import e00725_rule as rule  # ty: ignore[unresolved-import]
    import e00770_inputs as inputs
    import e00770_model as model_module
    import torch  # ty: ignore[unresolved-import]

    _pipe, data = with_fold(fold=fold, phase="predict", device=device, fresh=fresh, keep_rows=False)
    record: dict[str, Any] = {"fold": fold, "fresh": fresh, "fingerprint": data.fingerprint}
    source = data.source
    if lay.GRID_START_US != GRID_START_US:
        fail(message="the grid start differs from experiment 422's")
    for name, array in (
        ("dense_weather", source.dense_weather),
        ("dense_datetime", source.dense_datetime),
    ):
        bad = 0
        for c in data.test_origin_idx + lay.NATIVE_OFFSET_STEPS:
            lo, hi = int(c) - 48 * lay.MAX_AGE, int(c) + 48 * lay.N_LEAD_DAYS
            bad += int((~torch.isfinite(array[:, lo:hi].float())).sum())
        record[f"{name}_non_finite_around_scored_origins"] = bad
        if bad:
            fail(message=f"{name} holds {bad} non-finite values around scored origins")
    # the weather table at age 2 equals experiment 725's, and the fresh table is its own
    same = bool(
        np.array_equal(inputs.cell_sources(rule_name="L", first_age=2), rule.cell_sources(rule="L"))
    )
    record["table_at_first_age_2_equals_experiment_725"] = same
    if not same:
        fail(message="cell_sources(first_age=2) differs from experiment 725's table")
    # arm R's encoder file loads, and the MSA's encoder output equals arm R's encoders on a batch
    net = model_module.GspMsaNet(arm="M0")
    path = mine.E760_PRETRAINED / f"{fold}_s0.pt"
    net.load_encoders_from_arm_r(path=path)
    state = torch.load(path, map_location="cpu")
    b = source.assemble(
        primary=torch.tensor([0, 1], device=device),
        c_idx=torch.tensor(data.test_origin_idx[:2] + lay.NATIVE_OFFSET_STEPS, device=device),
        lead_day=torch.tensor([0, 0], device=device), ensemble=True,
    )  # fmt: skip
    net = net.to(device).eval()
    emb = net.embedding(b.inputs.primary)
    w_in = torch.cat(
        [
            b.inputs.top_weather[..., :7],
            emb[:, None, :].expand(-1, 48, -1),
            b.inputs.top_weather[..., 7:],
        ],
        dim=-1,
    )
    ours = net.weather(w_in)
    w0, b0, w3, b3 = (
        state[k].to(device)
        for k in ("weather.0.weight", "weather.0.bias", "weather.3.weight", "weather.3.bias")
    )
    ref_emb = state["embedding.weight"].to(device)[b.inputs.primary]
    ref_in = torch.cat(
        [
            b.inputs.top_weather[..., :7],
            ref_emb[:, None, :].expand(-1, 48, -1),
            b.inputs.top_weather[..., 7:],
        ],
        dim=-1,
    )
    ref = torch.nn.functional.linear(
        torch.nn.functional.gelu(torch.nn.functional.linear(ref_in, w0, b0)), w3, b3
    )
    diff = float((ours - ref).abs().max())
    record["encoder_output_max_difference"] = diff
    if diff > 1e-6:
        fail(message=f"the encoder output differs from arm R's by {diff}")
    # experiment 581's generator at 2 series shifts both
    import e00581_bank as bank  # ty: ignore[unresolved-import]

    cutoff = data.cutoff_idx
    first, last = cutoff - 60 * 48, cutoff - 7
    fixed, _ = bank.synthetic_clean(
        clean=data.clean, first=first, last=last, seed=int(fold.replace("-", ""))
    )
    changed = [
        int(
            (
                np.isfinite(fixed[r, first:last])
                & (np.nan_to_num(fixed[r, first:last]) != np.nan_to_num(data.clean[r, first:last]))
            ).sum()
        )
        for r in range(2)
    ]
    record["shift_generator_changed_half_hours_per_series"] = changed
    if min(changed) == 0:
        fail(message=f"experiment 581's generator shifted nothing at a series: {changed}")
    # every scored origin has an ensemble row, issued 9 hours before the native origin
    run = source.ens.run_us.cpu().numpy()
    native_us = GRID_START_US + data.test_origin_idx * STEP_US
    day = (data.test_origin_idx + NATIVE_OFFSET) // 48 - source.ens.first_day
    ok = all(
        int(run[p, d]) == int(n - 9 * HOUR_US)
        for p in range(2)
        for d, n in zip(day, native_us, strict=True)
    )
    record["ens_run_is_native_origin_minus_9h_for_every_scored_origin"] = ok
    if not ok:
        fail(message="an ensemble run is not the native origin minus 9 hours")
    write_check(name=f"adapter_{fold}{'_fresh' if fresh else ''}", record=record)


def origin(*, fold: str, device: str, fresh: bool) -> None:
    """Run the origin-time tests of the plan over every scored origin of one fold.

    The newest visible history reading must be at most the native origin minus the arm's cap (48
    half-hours by default, 7 for M0f), the target-row weather run must be the native origin minus
    9 hours, and the history weather table must equal the datetime reference of its first age (2 or 1).
    """
    import e00713_layout as lay  # ty: ignore[unresolved-import]
    import e00725_rule as rule  # ty: ignore[unresolved-import]
    import e00770_inputs as inputs
    import torch  # ty: ignore[unresolved-import]

    _pipe, data = with_fold(fold=fold, phase="predict", device=device, fresh=fresh)
    source = data.source
    native_idx = data.test_origin_idx
    contract_idx = native_idx + lay.NATIVE_OFFSET_STEPS
    cap = mine.FRESH_CAP_STEPS if fresh else mine.POWER_CAP_STEPS
    record: dict[str, Any] = {
        "fold": fold, "fresh": fresh, "scored_origins": len(native_idx), "cap_steps": cap,
    }  # fmt: skip
    run = source.ens.run_us.cpu().numpy()
    day = contract_idx // 48 - source.ens.first_day
    native_us = GRID_START_US + native_idx * STEP_US
    for p in range(2):
        if not np.array_equal(run[p, day], native_us - 9 * HOUR_US):
            fail(message=f"series row {p}: an ensemble run is not the native origin minus 9 hours")
    first_age = mine.FRESH_FIRST_AGE if fresh else mine.DEFAULT_FIRST_AGE
    table = inputs.cell_sources(rule_name="L", first_age=first_age)
    for c in contract_idx:
        contract = datetime.fromtimestamp((GRID_START_US + int(c) * STEP_US) / 1e6, tz=UTC)
        if not np.array_equal(
            inputs.reference_table(contract=contract, rule_name="L", first_age=first_age), table
        ):
            fail(
                message=f"the history weather table differs from the datetime reference at {contract}"
            )
        if not fresh and not np.array_equal(
            rule.reference_table(contract=contract, rule="L"), table
        ):
            fail(message=f"the history weather table differs from experiment 725's at {contract}")
    newest_gap = []
    for p in range(2):
        for start in range(0, len(contract_idx), 64):
            c_t = torch.from_numpy(contract_idx[start : start + 64]).to(device)
            b = source.assemble(
                primary=torch.full_like(c_t, p), c_idx=c_t, lead_day=torch.zeros_like(c_t),
                ensemble=True,
            )  # fmt: skip
            native = (c_t - lay.NATIVE_OFFSET_STEPS).cpu().numpy()
            idx = b.hist_idx.cpu().numpy()
            vis = b.inputs.hist_visible.cpu().numpy()
            newest = np.where(vis, idx, -1).max(axis=(1, 2))
            if bool((newest > native - cap).any()):
                fail(message=f"history power newer than the native origin minus {cap} half-hours")
            newest_gap.extend((native - newest).tolist())
    record["history_power"] = (
        f"newest visible token is at most the native origin minus {cap} half-hours for every scored origin"
    )
    record["smallest_age_of_newest_visible_reading_half_hours"] = int(min(newest_gap))
    write_check(name=f"origin_{fold}{'_fresh' if fresh else ''}", record=record)


def poisoned_source(*, source: Any, power_from: int) -> Any:
    """Return a copy of a source whose power from `power_from` on (standardised and raw) is 1e6.

    Args:
        source: A source of experiment 713 or 725 (or the fresh variants).
        power_from: The first grid index whose power is poisoned.

    Returns:
        A source over copies of the power arrays; the original is unchanged.
    """
    power_in = source.power_in.clone()
    power_in[:, power_from:] = POISON_VALUE
    bad = source.with_power_in(power_in=power_in)
    bad.power_z = source.power_z.clone()
    bad.power_z[:, power_from:] = POISON_VALUE
    return bad


def poison(*, fold: str, device: str, fresh: bool) -> None:
    """Poison test of the prediction path: younger readings change no input and no forecast.

    Each of 3 origins is poisoned alone: every power reading younger than the source's cap is set
    to 1e6, and no input of the batch and no forecast of any arm that reads this source may
    change. The forecasts come from the states of the smoke run (`smoke_state_path`), which are
    trained for one pass per stage, so that the networks are not at their initial weights. The
    negative control moves the poison one half-hour earlier, onto the newest visible reading, and
    every arm's forecast must then change. The default sources serve every arm but M0f; `--fresh`
    serves M0f.
    """
    import e00713_layout as lay  # ty: ignore[unresolved-import]
    import e00770_model as model_module
    import torch  # ty: ignore[unresolved-import]

    _pipe, data = with_fold(fold=fold, phase="predict", device=device, fresh=fresh)
    cap = mine.FRESH_CAP_STEPS if fresh else mine.POWER_CAP_STEPS
    arms = mine.FRESH_ARMS if fresh else tuple(a for a in mine.ARMS if a not in mine.FRESH_ARMS)
    c_all = data.test_origin_idx + lay.NATIVE_OFFSET_STEPS
    pick = c_all[np.linspace(0, len(c_all) - 1, 3).astype(int)]
    differences: dict[str, float] = dict.fromkeys(arms, 0.0)
    control_differences: dict[str, float] = dict.fromkeys(arms, 0.0)
    nets: dict[str, list[tuple[Any, int | None]]] = {}
    for arm in arms:
        nets[arm] = []
        for unit, rows in mine.units_of(arm=arm):
            path = mine.smoke_state_path(arm=unit, fold=fold, seed=0, stage=3)
            if not path.exists():
                fail(message=f"{path} is missing; run the smoke run (run_phases.sh P1) first")
            net = model_module.GspMsaNet(arm=arm)
            net.load_stage(state=torch.load(path, map_location="cpu"))
            nets[arm].append((net.to(device).eval(), None if rows is None else rows[0]))
    for c in pick:
        c_t = torch.full((2,), int(c), device=device)
        p_t = torch.tensor([0, 1], device=device)
        lead = torch.zeros_like(c_t)
        before = data.source.assemble(primary=p_t, c_idx=c_t, lead_day=lead, ensemble=True)
        native = int(c) - lay.NATIVE_OFFSET_STEPS
        # the first reading after the newest visible one (native - cap)
        poisoned = poisoned_source(source=data.source, power_from=native - cap + 1)
        after = poisoned.assemble(primary=p_t, c_idx=c_t, lead_day=lead, ensemble=True)
        for name, value in before.inputs.__dict__.items():
            if not torch.equal(value, after.inputs.__dict__[name]):
                fail(message=f"poisoned readings changed the input {name} at origin {int(c)}")
        loose = poisoned_source(source=data.source, power_from=native - cap)
        reached = loose.assemble(primary=p_t, c_idx=c_t, lead_day=lead, ensemble=True)
        if torch.equal(reached.inputs.hist_power, before.inputs.hist_power):
            fail(message="the negative control of the poison test did not change the inputs")
        for arm, units in nets.items():
            for net, row in units:
                with torch.no_grad():
                    a, b, control = (net(x.inputs).out for x in (before, after, reached))
                keep = slice(None) if row is None else slice(row, row + 1)
                a, b, control = a[keep], b[keep], control[keep]
                differences[arm] = max(differences[arm], float((a - b).abs().max()))
                control_differences[arm] = max(
                    control_differences[arm], float((a - control).abs().max())
                )
                if not torch.equal(a, b):
                    fail(message=f"arm {arm}: forecasts changed under poison ({differences[arm]})")
    silent = [arm for arm, d in control_differences.items() if d == 0.0]
    if silent:
        fail(message=f"the negative control changed no forecast of arm {silent}")
    write_check(
        name=f"poison_predict_{fold}{'_fresh' if fresh else ''}",
        record={
            "fold": fold, "fresh": fresh, "cap_steps": cap, "origins": len(pick),
            "states": "the smoke run's stage 3 states, seed 0",
            "forecast_max_difference_per_arm": differences,
            "negative_control_max_difference_per_arm": control_differences,
        },
    )  # fmt: skip


def batch_difference(*, a: Any, b: Any) -> str | None:
    """Return the name of the first input or target that differs between two batches, or None."""
    import torch  # ty: ignore[unresolved-import]

    for name, value in a.inputs.__dict__.items():
        other = b.inputs.__dict__[name]
        if not torch.equal(torch.nan_to_num(value.float()), torch.nan_to_num(other.float())):
            return name
    if not torch.equal(torch.nan_to_num(a.target), torch.nan_to_num(b.target)) or not torch.equal(
        torch.isnan(a.target), torch.isnan(b.target)
    ):
        return "target"
    return None


def poison_train(*, fold: str, device: str, fresh: bool) -> None:
    """Training poison for one fold: power from the cutoff set to 1e6 leaves every batch identical.

    The poison covers the standardised and raw power of the source and `data.clean` (which the
    sample selection and stage 3's synthetic shifts read). Stage 1 reads the stage 1 source, and
    stage 3 reads experiment 713's `synthetic_source`, as `train_stage` does. The sample set must
    also be identical. The negative control poisons from 4 days before the stage's target limit and
    must change at least one batch.
    """
    import e00713_layout as lay  # ty: ignore[unresolved-import]
    import e00713_train as tr  # ty: ignore[unresolved-import]
    import e00770_inputs as inputs

    _pipe, data = with_fold(fold=fold, phase="train", device=device, fresh=fresh)
    cutoff = data.cutoff_idx
    stages_checked: dict[int, int] = {}
    control_changed: dict[int, bool] = {}

    def world_of(*, source: Any, clean: np.ndarray) -> Any:
        return tr.World(
            source=source, cutoff_idx=cutoff, clean=clean, target_mean=data.target_mean,
            target_std=data.target_std, month=fold,
        )  # fmt: skip

    def stage_source(*, stage: int, source: Any, clean: np.ndarray, samples: Any) -> Any:
        if stage == 1:
            return inputs.stage_one_source(source=source, fresh=fresh)
        if stage == 3:
            return tr.synthetic_source(world=world_of(source=source, clean=clean), samples=samples)
        return source

    for stage in (1, 2, 3):
        good_world = world_of(
            source=inputs.stage_one_source(source=data.source, fresh=fresh)
            if stage == 1
            else data.source,
            clean=data.clean,
        )
        samples = tr.make_samples(world=good_world, stage=stage, placebo=False)
        cut = tr.target_end(world=good_world, stage=stage)
        good_src = stage_source(stage=stage, source=data.source, clean=data.clean, samples=samples)
        for start, expect_change in ((cutoff, False), (cut - 4 * lay.STEPS_PER_DAY, True)):
            bad_source = poisoned_source(source=data.source, power_from=start)
            bad_clean = data.clean.copy()
            bad_clean[:, start:] = POISON_VALUE
            bad_world = world_of(
                source=inputs.stage_one_source(source=bad_source, fresh=fresh)
                if stage == 1
                else bad_source,
                clean=bad_clean,
            )
            bad_samples = tr.make_samples(world=bad_world, stage=stage, placebo=False)
            same_samples = all(
                np.array_equal(getattr(samples, f), getattr(bad_samples, f))
                for f in ("primary", "c_idx", "is_val")
            )
            if not expect_change and not same_samples:
                fail(message=f"stage {stage}: the sample set changed under poison")
            bad_src = stage_source(
                stage=stage, source=bad_source, clean=bad_clean, samples=bad_samples
            )
            order = np.arange(len(samples))
            if expect_change:
                order = order[np.argsort(samples.c_idx)[-512:]]  # the origins nearest the limit
            changed = False
            n = 0
            for lead_day in (0, 6, 13):
                for first in range(0, len(order), 512):
                    sel = order[first : first + 512]
                    kwargs = {
                        "samples": samples, "index": sel, "lead": np.full(len(sel), lead_day),
                        "ensemble": stage >= 2, "cut": cut, "dropout": None,
                    }  # fmt: skip
                    a = tr.batch_for(source=good_src, **kwargs)
                    b = tr.batch_for(source=bad_src, **kwargs)
                    name = batch_difference(a=a, b=b)
                    if name is not None:
                        changed = True
                        if not expect_change:
                            fail(message=f"stage {stage}: the batch's {name} changed under poison")
                    n += len(sel)
            if expect_change:
                control_changed[stage] = changed
                if not (changed or not same_samples):
                    fail(message=f"stage {stage}: the negative control changed no batch")
            else:
                stages_checked[stage] = n
    write_check(
        name=f"poison_train_{fold}{'_fresh' if fresh else ''}",
        record={
            "fold": fold, "fresh": fresh, "samples_compared_per_stage": stages_checked,
            "negative_control_changed_a_batch": control_changed,
        },
    )  # fmt: skip


SHARE_TOLERANCE_SIGMAS: Final[float] = 4.0
"""The tolerance of a binomial share, in standard errors: a correct stream fails about once in 16,000 runs.

The two-sided normal tail beyond 4 standard errors is 6.3e-5 (1 in 15,800); at 256 samples the exact binomial tail is smaller still."""


def injectable_count(*, hist_visible: np.ndarray) -> int:
    """Return the number of samples with at least one visible history token (the only ones a step can enter)."""
    flat = np.asarray(hist_visible, dtype=bool).reshape(len(hist_visible), -1)
    return int(flat.any(axis=1).sum())


def injected_share_is_off(*, share: float, n: int) -> bool:
    """Return whether the share of injected samples differs from `STEP_PROB` by more than 4 standard errors.

    The standard error of a share at probability p over n samples is `sqrt(p * (1 - p) / n)`, so the
    tolerance falls as the sample count rises.
    """
    p = mine.STEP_PROB
    return abs(share - p) > SHARE_TOLERANCE_SIGMAS * (p * (1 - p) / n) ** 0.5


def synthetic(*, fold: str, device: str) -> None:
    """Check the injected steps of the three step arms in the real stream of one fold.

    Seed 0, stage 2, pass 0. For each batch, M1's target carries the history's step, MH's target is
    unshifted, and M1P's history steps are M1's (same draws) while its target depth is independent
    of the history's: the two differ for most injected samples and both signs occur.
    """
    import e00713_layout as lay  # ty: ignore[unresolved-import]
    import e00713_train as tr  # ty: ignore[unresolved-import]
    import torch  # ty: ignore[unresolved-import]

    _pipe, data = with_fold(fold=fold, phase="train", device=device)
    world = tr.World(
        source=data.source, cutoff_idx=data.cutoff_idx, clean=data.clean,
        target_mean=data.target_mean, target_std=data.target_std, month=fold,
    )  # fmt: skip
    samples = tr.make_samples(world=world, stage=2, placebo=False)
    cut = tr.target_end(world=world, stage=2)
    rng = np.random.default_rng([0, 2, 0])
    order = rng.permutation(np.nonzero(~samples.is_val)[0])
    lead_all = rng.integers(0, lay.N_LEAD_DAYS, size=len(order))
    stats: dict[str, dict[str, Any]] = {
        arm: {"injected": 0, "total": 0, "injectable": 0, "signs": set(), "depths": []}
        for arm in level.STEP_MODE_OF_ARM
    }
    independent_differs = independent_total = 0
    for arm, mode in level.STEP_MODE_OF_ARM.items():
        step_rng = np.random.default_rng([0, 2, 0, 770])
        target_rng = np.random.default_rng([0, 2, 0, 771])
        for start in range(0, len(order), tr.BATCH * 4):
            sel = order[start : start + tr.BATCH]
            b = tr.batch_for(
                source=data.source, samples=samples, index=sel,
                lead=lead_all[start : start + tr.BATCH], ensemble=True, cut=cut, dropout=None,
            )  # fmt: skip
            draw = level.draw_steps(
                rng=step_rng, hist_visible=b.inputs.hist_visible.cpu().numpy(),
                target_std=data.target_std[b.inputs.primary.cpu().numpy()], mode=mode,
                target_rng=target_rng if mode == "independent" else None,
            )  # fmt: skip
            power, target = level.apply_steps(
                hist_power=b.inputs.hist_power, hist_visible=b.inputs.hist_visible,
                target=b.target, draw=draw,
            )  # fmt: skip
            diff = (power - b.inputs.hist_power).cpu().numpy()
            vis = b.inputs.hist_visible.cpu().numpy()
            pos = level.time_position()
            for i in np.nonzero(draw.inject)[0]:
                before = diff[i][vis[i] & (pos < draw.onset[i])]
                if before.size and np.abs(before).max() > 0:
                    fail(message="a step is nonzero before its onset")
                tgt_ok = torch.isfinite(b.target[i])
                shift = (target[i] - b.target[i])[tgt_ok]
                want = {
                    "joint": draw.depth[i],
                    "history_only": 0.0,
                    "independent": draw.target_depth[i],
                }[mode]
                if not torch.allclose(shift, torch.full_like(shift, float(want))):
                    fail(message=f"{arm}: a target does not carry its shift")
                if mode == "independent":
                    independent_total += 1
                    independent_differs += int(abs(draw.target_depth[i] - draw.depth[i]) > 1e-6)
                stats[arm]["signs"].add(int(np.sign(draw.share[i])))
                stats[arm]["depths"].append(abs(float(draw.share[i])))
            stats[arm]["injected"] += int(draw.inject.sum())
            stats[arm]["total"] += len(sel)
            stats[arm]["injectable"] += injectable_count(hist_visible=vis)
    lo, hi = mine.STEP_DEPTH_RANGE
    record: dict[str, Any] = {"fold": fold}
    for arm, s in stats.items():
        if s["injectable"] == 0:
            fail(message=f"{arm}: no sample has a visible history token, so none can be injected")
        share = s["injected"] / s["injectable"]
        record[arm] = {
            "samples": s["total"], "injectable_samples": s["injectable"], "injected_share": share, "signs": sorted(s["signs"]),
            "depth_min": min(s["depths"]), "depth_max": max(s["depths"]),
        }  # fmt: skip
        if (
            injected_share_is_off(share=share, n=s["injectable"])
            or s["signs"] != {-1, 1}
            or min(s["depths"]) < lo - 1e-6
            or max(s["depths"]) > hi + 1e-6
        ):
            fail(message=f"{arm}: the injected stream is off: {record[arm]}")
    record["placebo_target_differs_from_history_share"] = independent_differs / max(
        independent_total, 1
    )
    if record["placebo_target_differs_from_history_share"] < 0.99:
        fail(message="the placebo's target depth equals the history's depth too often")
    write_check(name=f"synthetic_{fold}", record=record)


def hidden_power(*, device: str) -> None:
    """Build the hidden chain: the power file with every reading from the cutoff set to null.

    Only the fit reads this chain (`e00770_fit.py --hidden`); the forecasts read the normal chain.
    The check then builds the timing fold's training data from the hidden chain, so that a broken
    hidden closure fails here, in minutes, and not in the P3H fit.

    Args:
        device: The torch device that the fold data is built on.
    """
    fold = mine.TIMING_FOLD
    cut = datetime.fromisoformat(f"{fold}-01").replace(tzinfo=UTC)
    frame = pl.read_parquet(mine.OBSERVED)
    power = [c for c in frame.columns if c.startswith("power")]
    hidden = frame.with_columns(
        [
            pl.when(pl.col("valid_time") >= cut).then(None).otherwise(pl.col(c)).alias(c)
            for c in power
        ]
    )
    target = mine.observed_path(hidden=True)
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_name(target.name + ".tmp")
    hidden.write_parquet(temporary)
    temporary.replace(target)
    mine.link_chain(root=mine.chain_root(hidden=True))
    with_fold(fold=fold, phase="train", device=device, hidden=True)
    write_check(
        name="hidden_power",
        record={
            "fold": fold,
            "rows": hidden.height,
            "hidden_from": str(cut),
            "power_columns": power,
        },
    )


def hidden_compare() -> None:
    """Compare the hidden and normal forecasts of the hidden-gate arms on the timing fold, seed 0."""
    out: dict[str, Any] = {}
    for arm in mine.HIDDEN_ARMS:
        a = pl.read_parquet(mine.forecast_path(arm=arm, fold=mine.TIMING_FOLD, seed=0))
        b = pl.read_parquet(mine.forecast_path(arm=arm, fold=mine.TIMING_FOLD, seed=0, hidden=True))
        keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
        joined = a.join(b, on=keys, how="inner", suffix="_hidden")
        if joined.height != a.height or joined.height != b.height:
            fail(message=f"{arm}: the hidden and normal forecasts hold different keys")
        diff = max(
            float((joined[c] - joined[f"{c}_hidden"]).abs().max())  # ty: ignore[invalid-argument-type]
            for c in (*mine.DELIVERY_COLUMNS, "mean")
        )
        out[arm] = diff
        if diff > 1e-3:
            fail(message=f"{arm}: hidden and normal forecasts differ by {diff} of capacity")
    write_check(name="hidden_compare", record={"max_absolute_difference_share_of_capacity": out})


def real_bytes(*, root: Path) -> int:
    """Return the bytes of the real files under `root`: symlinks are not followed, and a file counts once."""
    if not root.exists():
        return 0
    seen: set[tuple[int, int]] = set()
    total = 0
    for folder, _dirs, names in os.walk(root, followlinks=False):
        for name in names:
            path = Path(folder) / name
            if path.is_symlink():
                continue
            info = path.lstat()
            if (info.st_dev, info.st_ino) in seen:
                continue
            seen.add((info.st_dev, info.st_ino))
            total += info.st_size
    return total


def storage() -> None:
    """Print the size of the data root; warn above `STORAGE_WARN_GB` and fail above `STORAGE_STOP_GB`."""
    gb = real_bytes(root=mine.DATA_DIR) / 1e9
    write_check(
        name="storage",
        record={"gb": gb, "warn_gb": mine.STORAGE_WARN_GB, "stop_gb": mine.STORAGE_STOP_GB},
    )
    if gb > mine.STORAGE_WARN_GB:
        print(f"WARNING: the data root holds {gb:.2f} GB", flush=True)
    if gb > mine.STORAGE_STOP_GB:
        fail(message=f"the data root holds {gb:.2f} GB, over {mine.STORAGE_STOP_GB} GB")


def main() -> None:
    """Parse the subcommand and run it under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "command",
        choices=(
            "inputs", "adapter", "origin", "poison", "poison-train", "hidden-power",
            "hidden-compare", "synthetic", "ens-fallback", "ens-fallback-all", "ens-scored", "storage",
        ),
    )  # fmt: skip
    parser.add_argument("--fold", default=mine.TIMING_FOLD)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()
    if args.command == "ens-scored":
        scored_pass(fold=args.fold, device=args.device, fresh=args.fresh, out=args.out)
        return
    table = {
        "inputs": inputs_check,
        "storage": storage,
        "hidden-power": lambda: hidden_power(device=args.device),
        "hidden-compare": hidden_compare,
        "adapter": lambda: adapter(fold=args.fold, device=args.device, fresh=args.fresh),
        "origin": lambda: origin(fold=args.fold, device=args.device, fresh=args.fresh),
        "poison": lambda: poison(fold=args.fold, device=args.device, fresh=args.fresh),
        "poison-train": lambda: poison_train(fold=args.fold, device=args.device, fresh=args.fresh),
        "synthetic": lambda: synthetic(fold=args.fold, device=args.device),
        "ens-fallback-all": lambda: all_folds_fallback(device=args.device),
        "ens-fallback": lambda: ens_fallback(fold=args.fold, device=args.device, fresh=args.fresh),
    }  # fmt: skip
    suffix = " fresh" if args.fresh else ""
    sys.exit(
        mine.run_guarded(phase=f"checks {args.command}{suffix}", arm="-", main=table[args.command])
    )


if __name__ == "__main__":
    main()
