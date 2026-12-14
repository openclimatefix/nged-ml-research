"""Experiment 799, stage D1: run the weather-ceiling ("cheat") arms (needs torch).

Option A fits no model.

Both options need `--allow-post-origin-weather`, the named look-ahead waiver, which is off by
default; the normal chain, launcher, and scoring paths never pass it. Every output lives under
`cheat/<option>/<arm>/<month>/s<seed>/` in the experiment's data folder, written with the data root
passed explicitly. After every chain the stored chain's `predictions.parquet`, `summary.json`,
`done.json`, and `model_*.pt` are checked byte-identical to their hashes from before the run.

- `--option a --mode reproduce`: the substitution-off path on one stored chain of each `K1`
  fingerprint and one `K1-P` chain; each stored quantile must be reproduced within 1 MW. Writes
  `cheat/a/reproduction.json`, and option A refuses a fingerprint that has not been reproduced.
- `--option a --mode run --arm k1|k1-p`: score the stored `model_finetune.pt` of every chain on
  cheat rows, shift-corrected (folder `k1`, `k1-p`) and uncorrected (`k1-uncorrected`,
  `k1-p-uncorrected`). Stop line 2.0 GPU-process-hours.
- `--option b --mode run --arm k1|k1-p`: the ENS step and the fine-tune on cheat rows (`K1-P` also
  runs step 0 as `K1-P` does). Stop line 1.5 for `K1` and 3.5 for `K1-P`; `K1-P` runs only when
  `scores/cheat_b.json` has `K1-cheat` minus `K1` below -15 MW.
- `--limit-chains N` runs only the first N chains, which is how one chain is timed first.

Scoring is `e00799_d1_cheat.score_cheat` through `--mode score`, which writes
`scores/cheat_<option>.json` and no other file.
"""

import argparse
import json
import os
import shutil
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import asdict
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any, Final

import numpy as np
import polars as pl
import torch
from e00799_chain import QUANTILE_COLUMNS, _finish, _frames, _predict
from e00799_d1_chain import ens_frame, fit_chain
from e00799_d1_cheat import (
    CHEAT_ARM_FOLDERS,
    WEATHER_COLUMNS,
    ShiftCorrection,
    apply_shift_correction,
    assert_unchanged,
    cheat_destination,
    cheat_frame,
    cheat_history,
    cheat_stop_reason,
    file_hashes,
    fit_shift_correction,
    last_label_needed,
    log_cheat_chain,
    option_b_k1p_allowed,
    reproduction_report,
    require_waiver,
    score_cheat,
)
from e00799_d1_settings import (
    D1_SETTINGS_BY_NAME,
    EXIT_WEATHER_TABLES_ABSENT,
    K1_ARM,
    P_ARM,
    RERUN_ARM,
    D1Arm,
)
from e00799_d1_step0 import build_step0
from e00799_d1_weather import read_hourly_weather, weather_tables_problem
from e00799_gate import (
    D1_MARKERS,
    EXIT_CHAIN_FAILED,
    EXIT_GATE,
    EXIT_GPU_BUSY,
    EXIT_STOP_LINE,
    add_common_arguments,
    chain_dir,
    chain_fingerprint,
    code_fingerprint,
    experiment_dir,
    foreign_chains,
    gate_or_smoke,
)
from e00799_launch import MAX_OTHER_GPU_PROCESSES, gpu_is_busy, gpu_processes
from e00799_model import GbK1, Widths
from e00799_settings import STEP_FINETUNE, Arm, RunSettings
from e00799_world import (
    Layout,
    Standardiser,
    TargetScale,
    layout_for,
    select_rows,
    series_ids,
    source_dir,
    test_rows,
)

MODES: Final[tuple[str, ...]] = ("run", "reproduce", "score")
REPRODUCTION_FILE: Final[str] = "reproduction.json"
MAX_FAILED_CHAINS: Final[int] = 3
"""A cheat stage stops after this many failed chains in one invocation."""
VARIANTS_A: Final[tuple[tuple[str, bool], ...]] = (("", True), ("-uncorrected", False))
"""Option A's folder suffix and whether the shift correction is applied."""


def stored_arm(*, settings: RunSettings, name: str) -> Arm:
    """Return the arm of a stored chain (`k1`, or the D1 arm `k1-p`)."""
    return settings.arm(name=name)


def normal_frame(*, settings: RunSettings, arm: Arm, month: str, root: Path) -> pl.DataFrame:
    """Return the normal ENS rows of the arm's fold, as the stored chain read them."""
    if isinstance(arm, D1Arm):
        return ens_frame(settings=settings, arm=arm, month=month, root=root, sealed=False)
    return _frames(settings=settings, arm=arm, month=month, root=root, sealed=False)


def month_weather(*, settings: RunSettings, month: str) -> pl.DataFrame:
    """Return hourly ERA5 and CAMS weather through the end of the test month (no sealed month)."""
    end = last_label_needed(month=month) + timedelta(hours=1)
    return read_hourly_weather(settings=settings, end=end, sealed=False)


def paired_rows(
    *, settings: RunSettings, arm: Arm, ens: pl.DataFrame, weather: pl.DataFrame, month: str
) -> pl.DataFrame:
    """Return the ENS-step training rows paired with the table's value of the same series and hour.

    Args:
        settings: The run settings.
        arm: The stored chain's arm.
        ens: The normal ENS rows.
        weather: The hourly ERA5 and CAMS weather.
        month: The test month.

    Returns:
        `time` and each weather column (ENS) beside `<column>__table`, for rows where both exist.
    """
    step = next(candidate for candidate in arm.steps if candidate.rows == "ens_all")
    layout = layout_for(settings=settings, arm=arm, step=step)
    train, _ = select_rows(settings=settings, frame=ens, step=step, month=month, layout=layout)
    table = weather.select(
        "series_id", "time", *[pl.col(name).alias(f"{name}__table") for name in WEATHER_COLUMNS]
    )
    return train.select("series_id", "time", *WEATHER_COLUMNS).join(
        table, on=["series_id", "time"], how="inner"
    )


def build_cheat_ens(
    *,
    settings: RunSettings,
    ens: pl.DataFrame,
    weather: pl.DataFrame,
    month: str,
    correction: ShiftCorrection | None,
    allow_post_origin_weather: bool,
) -> tuple[pl.DataFrame, dict[str, Any]]:
    """Return the cheat rows from the normal ENS rows, applying the correction if given."""
    require_waiver(allow_post_origin_weather=allow_post_origin_weather)
    used = (
        weather
        if correction is None
        else apply_shift_correction(weather=weather, correction=correction)
    )
    history = cheat_history(settings=settings, weather=used, frame=ens)
    return cheat_frame(
        settings=settings,
        frame=ens,
        weather=used,
        history=history,
        month=month,
        allow_post_origin_weather=allow_post_origin_weather,
    )


def load_stored_model(
    *, settings: RunSettings, arm: Arm, folder: Path, device: str
) -> tuple[GbK1, Layout, Standardiser, TargetScale]:
    """Rebuild a stored chain's network from its `summary.json` and `model_finetune.pt`.

    The old monthly knots are frozen before the weights load, as they were before the fine-tune.

    Args:
        settings: The run settings.
        arm: The stored chain's arm.
        folder: The stored chain's folder.
        device: The torch device.

    Returns:
        The network (in evaluation mode), its layout, the stored standardiser, and the target scale.
    """
    summary = json.loads((folder / "summary.json").read_text())
    layout = layout_for(settings=settings, arm=arm, step=STEP_FINETUNE)
    ids = series_ids(settings=settings)
    stored_scale = summary["target_scale"]
    scale = TargetScale(
        series_ids=ids,
        mean_mw=np.array([stored_scale[series]["mean_mw"] for series in ids]),
        std_mw=np.array([stored_scale[series]["std_mw"] for series in ids]),
    )
    standardiser = {
        name: (float(pair[0]), float(pair[1])) for name, pair in summary["standardiser"].items()
    }
    model = GbK1(
        n_series=len(ids), n_knots=int(summary["n_knots"]), widths=Widths.of(layout=layout)
    )
    model.freeze_old_knots()
    state = torch.load(folder / "model_finetune.pt", map_location=device)
    model.load_state_dict(state)
    model.to(device)
    model.eval()
    return model, layout, standardiser, scale


def predict_cheat(
    *,
    settings: RunSettings,
    month: str,
    model: GbK1,
    layout: Layout,
    standardiser: Standardiser,
    scale: TargetScale,
    rows: pl.DataFrame,
    device: str,
) -> pl.DataFrame:
    """Forecast the test month on the given rows, with the expected-input table built from them."""
    (predictions,) = _predict(
        settings=settings,
        model=model,
        ens=rows,
        pieces=[("test", test_rows(frame=rows, month=month))],
        layout=layout,
        standardiser=standardiser,
        scale=scale,
        device=device,
        counts={},
    )
    return predictions


def write_cheat_chain(
    *, destination: Path, predictions: pl.DataFrame, summary: dict[str, Any]
) -> None:
    """Write a cheat chain's folder: predictions, summary, and `done.json` last."""
    staging = destination.with_name(f".{destination.name}.{os.getpid()}.tmp")
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    predictions.write_parquet(staging / "predictions.parquet")
    (staging / "summary.json").write_text(json.dumps(summary, indent=1, default=str))
    _finish(staging=staging, destination=destination)


def correction_summary(*, correction: ShiftCorrection | None) -> dict[str, Any] | None:
    """Return the mean additive shift per column and the range of the ratios, for the summary."""
    if correction is None:
        return None
    additive = correction.additive.group_by("column").agg(mean_shift=pl.col("shift").mean())
    ratio = correction.ratio.group_by("column").agg(
        min_ratio=pl.col("ratio").min(), max_ratio=pl.col("ratio").max()
    )
    return {
        "additive_mean_shift": dict(additive.iter_rows()),
        "ratio_range": {row[0]: [row[1], row[2]] for row in ratio.iter_rows()},
    }


def run_option_a_chain(
    *,
    settings: RunSettings,
    arm_name: str,
    month: str,
    seed: int,
    root: Path,
    device: str,
    allow_post_origin_weather: bool,
    reproduce: bool = False,
) -> dict[str, Any] | None:
    """Score one stored chain on cheat rows, corrected and uncorrected, or reproduce it.

    Args:
        settings: The run settings.
        arm_name: `k1` or `k1-p`.
        month: The test month.
        seed: The seed.
        root: The experiment's data folder, passed explicitly.
        device: The torch device.
        allow_post_origin_weather: The named waiver (needed for the cheat rows; the substitution-off
            reproduction reads no ERA5 value, so it needs none).
        reproduce: Whether to run the substitution-off reproduction instead of the cheat rows.

    Returns:
        The reproduction report when `reproduce`, otherwise None.
    """
    torch.set_num_threads(1)
    folder = chain_dir(root=root, arm=arm_name, month=month, seed=seed)
    if not (folder / "done.json").exists():
        msg = f"the stored chain {folder} has not finished"
        raise FileNotFoundError(msg)
    before = file_hashes(folder=folder)
    arm = stored_arm(settings=settings, name=arm_name)
    ens = normal_frame(settings=settings, arm=arm, month=month, root=root)
    model, layout, standardiser, scale = load_stored_model(
        settings=settings, arm=arm, folder=folder, device=device
    )
    fingerprint = chain_fingerprint(folder=folder)
    if reproduce:
        new = predict_cheat(
            settings=settings,
            month=month,
            model=model,
            layout=layout,
            standardiser=standardiser,
            scale=scale,
            rows=ens,
            device=device,
        )
        stored = pl.read_parquet(folder / "predictions.parquet").filter(
            pl.col("row_kind") == "test"
        )
        report = reproduction_report(stored=stored, new=new, quantile_columns=QUANTILE_COLUMNS)
        assert_unchanged(folder=folder, before=before)
        return {"arm": arm_name, "month": month, "seed": seed, "fingerprint": fingerprint, **report}
    require_waiver(allow_post_origin_weather=allow_post_origin_weather)
    weather = month_weather(settings=settings, month=month)
    pairs = paired_rows(settings=settings, arm=arm, ens=ens, weather=weather, month=month)
    correction = fit_shift_correction(paired=pairs)
    for suffix, corrected in VARIANTS_A:
        destination = cheat_destination(
            root=root,
            option="a",
            arm=CHEAT_ARM_FOLDERS[("a", arm_name)] + suffix,
            month=month,
            seed=seed,
        )
        if (destination / "done.json").exists():
            continue
        used = correction if corrected else None
        rows, report = build_cheat_ens(
            settings=settings,
            ens=ens,
            weather=weather,
            month=month,
            correction=used,
            allow_post_origin_weather=allow_post_origin_weather,
        )
        predictions = predict_cheat(
            settings=settings,
            month=month,
            model=model,
            layout=layout,
            standardiser=standardiser,
            scale=scale,
            rows=rows,
            device=device,
        )
        write_cheat_chain(
            destination=destination,
            predictions=predictions,
            summary={
                "option": "a",
                "arm": arm_name,
                "variant": "corrected" if corrected else "uncorrected",
                "source_chain": str(folder),
                "source_fingerprint": fingerprint,
                "correction": correction_summary(correction=used),
                "paired_rows": pairs.height,
                "rows_report": report,
                "post_origin_weather_by_design": True,
                "fingerprint": code_fingerprint(),
            },
        )
    assert_unchanged(folder=folder, before=before)
    return None


def run_option_b_chain(
    *,
    settings: RunSettings,
    arm_name: str,
    month: str,
    seed: int,
    root: Path,
    device: str,
    allow_post_origin_weather: bool,
) -> None:
    """Fit one option-B chain on cheat rows and write it under `cheat/`.

    Args:
        settings: The run settings.
        arm_name: `k1` (fitted as `k1-rerun`, K1's own steps under the D1 code) or `k1-p`.
        month: The test month.
        seed: The seed.
        root: The experiment's data folder, passed explicitly.
        device: The torch device.
        allow_post_origin_weather: The named waiver.
    """
    require_waiver(allow_post_origin_weather=allow_post_origin_weather)
    started = time.monotonic()
    torch.set_num_threads(1)
    arm = settings.arm(name=RERUN_ARM if arm_name == K1_ARM else arm_name)
    if not isinstance(arm, D1Arm):
        msg = f"{arm.name} is not a D1 arm"
        raise TypeError(msg)
    ens = normal_frame(settings=settings, arm=arm, month=month, root=root)
    weather = month_weather(settings=settings, month=month)
    rows, report = build_cheat_ens(
        settings=settings,
        ens=ens,
        weather=weather,
        month=month,
        correction=None,
        allow_post_origin_weather=allow_post_origin_weather,
    )
    step0 = (
        build_step0(settings=settings, arm=arm, month=month, root=root, sealed=False)
        if arm.step0_source != "ens"
        else None
    )
    destination = cheat_destination(
        root=root, option="b", arm=CHEAT_ARM_FOLDERS[("b", arm_name)], month=month, seed=seed
    )
    staging_for_models = destination.with_name(f".{destination.name}.{os.getpid()}.models")
    shutil.rmtree(staging_for_models, ignore_errors=True)
    staging_for_models.mkdir(parents=True)
    fitted = fit_chain(
        settings=settings,
        arm=arm,
        month=month,
        seed=seed,
        device=device,
        ens=rows,
        step0=step0,
        max_epochs=None,
        limit_days=None,
        staging=staging_for_models,
    )
    pieces = [("val", fitted.val_rows), ("test", test_rows(frame=rows, month=month))]
    predictions = pl.concat(
        _predict(
            settings=settings,
            model=fitted.model,
            ens=rows,
            pieces=pieces,
            layout=fitted.layout,
            standardiser=fitted.standardiser,
            scale=fitted.scale,
            device=device,
            counts=fitted.counts,
        )
    )
    shutil.rmtree(staging_for_models, ignore_errors=True)
    write_cheat_chain(
        destination=destination,
        predictions=predictions,
        summary={
            "option": "b",
            "arm": arm_name,
            "fitted_as": arm.name,
            "month": month,
            "seed": seed,
            "layout": asdict(fitted.layout),
            "standardiser": fitted.standardiser,
            "standardiser_shift_by_step": fitted.shift,
            "counts": fitted.counts,
            "steps": [
                {key: value for key, value in asdict(result).items() if key != "log"}
                for result in fitted.results
            ],
            "step0": fitted.step0 or None,
            "rows_report": report,
            "post_origin_weather_by_design": True,
            "fingerprint": code_fingerprint(),
            "seconds": time.monotonic() - started,
        },
    )


# ---------------------------------------------------------------------------------------------
# The stage loop
# ---------------------------------------------------------------------------------------------


def reproduction_path(*, root: Path) -> Path:
    """Return `cheat/a/reproduction.json`."""
    return root / "cheat" / "a" / REPRODUCTION_FILE


def reproduced_fingerprints(*, root: Path) -> dict[tuple[str, str], bool]:
    """Return, for each (arm, stored fingerprint), whether every reproduction of it passed."""
    path = reproduction_path(root=root)
    if not path.exists():
        return {}
    outcome: dict[tuple[str, str], bool] = {}
    for record in json.loads(path.read_text()):
        key = (record["arm"], record["fingerprint"])
        outcome[key] = outcome.get(key, True) and bool(record["passed"])
    return outcome


def option_a_refusal(*, root: Path, arm_name: str, fingerprint: str | None) -> str | None:
    """Return why option A may not score a stored chain of this fingerprint, or None."""
    outcome = reproduced_fingerprints(root=root)
    key = (arm_name, fingerprint or "")
    if key not in outcome:
        return f"{arm_name} chains of fingerprint {fingerprint} have no reproduction record"
    if not outcome[key]:
        return f"{arm_name} chains of fingerprint {fingerprint} failed their reproduction"
    return None


def reproduction_chains(*, settings: RunSettings, root: Path) -> list[tuple[str, str, int]]:
    """Return one stored chain per fingerprint of `K1` and one `K1-P` chain, to reproduce."""
    chosen: list[tuple[str, str, int]] = []
    seen: set[tuple[str, str]] = set()
    for arm_name in (K1_ARM, P_ARM):
        for month in settings.country.dev_months:
            for seed in settings.seeds:
                folder = chain_dir(root=root, arm=arm_name, month=month, seed=seed)
                fingerprint = chain_fingerprint(folder=folder)
                if fingerprint is None or (arm_name, fingerprint) in seen:
                    continue
                if arm_name == P_ARM and any(item[0] == P_ARM for item in chosen):
                    continue
                seen.add((arm_name, fingerprint))
                chosen.append((arm_name, month, seed))
    return chosen


def stage_key(*, option: str, arm_name: str) -> str:
    """Return the key of the stage's stop line in `STOP_LINES`."""
    if option == "a":
        return "a"
    return "b-k1" if arm_name == K1_ARM else "b-k1p"


def option_a_done(*, root: Path, arm_name: str, month: str, seed: int) -> bool:
    """Return whether both of option A's outputs (corrected and uncorrected) have a `done.json`."""
    return all(
        (
            cheat_destination(
                root=root,
                option="a",
                arm=CHEAT_ARM_FOLDERS[("a", arm_name)] + suffix,
                month=month,
                seed=seed,
            )
            / "done.json"
        ).exists()
        for suffix, _ in VARIANTS_A
    )


def gpu_refusal(*, device: str) -> str | None:
    """Return why the GPU is busy (more than `MAX_OTHER_GPU_PROCESSES` other processes), or None."""
    if not device.startswith("cuda"):
        return None
    try:
        busy = gpu_processes()
    except RuntimeError as error:
        return str(error)
    if gpu_is_busy(processes=busy):
        return f"the GPU is busy (more than {MAX_OTHER_GPU_PROCESSES} other processes): {busy}"
    return None


def timed(
    *, root: Path, key: str, arm: str, month: str, seed: int, device: str, work: Callable[[], Any]
) -> Any:
    """Run one cheat chain and append its time, and its exit code, to the launcher's time log."""
    start = datetime.now(tz=UTC)
    code = 1
    try:
        result = work()
        code = 0
    finally:
        log_cheat_chain(
            root=root,
            key=key,
            arm=arm,
            month=month,
            seed=seed,
            device=device,
            start=start,
            end=datetime.now(tz=UTC),
            exit_code=code,
        )
    return result


def chain_finished(*, root: Path, option: str, arm_name: str, month: str, seed: int) -> bool:
    """Return whether a cheat chain's outputs all have a `done.json`."""
    if option == "a":
        return option_a_done(root=root, arm_name=arm_name, month=month, seed=seed)
    folder = cheat_destination(
        root=root, option=option, arm=CHEAT_ARM_FOLDERS[(option, arm_name)], month=month, seed=seed
    )
    return (folder / "done.json").exists()


def stage_refusal(*, root: Path, key: str, device: str) -> tuple[int, str] | None:
    """Return the exit code and reason that stop a cheat stage before its first chain, or None."""
    if key == "b-k1p" and not option_b_k1p_allowed(root=root):
        return EXIT_GATE, "option B for K1-P needs K1-cheat minus K1 below -15 MW (cheat_b.json)"
    busy = gpu_refusal(device=device)
    if busy is not None:
        return EXIT_GPU_BUSY, busy
    return None


def run_one_chain(
    *,
    settings: RunSettings,
    root: Path,
    option: str,
    arm_name: str,
    month: str,
    seed: int,
    device: str,
    allow: bool,
) -> None:
    """Run and time one cheat chain of either option."""
    runner = run_option_a_chain if option == "a" else run_option_b_chain

    def work() -> None:
        runner(
            settings=settings,
            arm_name=arm_name,
            month=month,
            seed=seed,
            root=root,
            device=device,
            allow_post_origin_weather=allow,
        )

    timed(
        root=root,
        key=stage_key(option=option, arm_name=arm_name),
        arm=CHEAT_ARM_FOLDERS[(option, arm_name)],
        month=month,
        seed=seed,
        device=device,
        work=work,
    )


def run_stage(
    *,
    settings: RunSettings,
    root: Path,
    option: str,
    arm_name: str,
    device: str,
    allow: bool,
    limit_chains: int | None,
) -> int:
    """Run the chains of one cheat stage until done, a stop line, too many failures, or the limit.

    Every chain is appended to `logs/time_log.jsonl` under the phase `cheat-<key>`. Before each
    chain the stage's logged hours (across restarts) are checked against its stop line, and every
    phase's logged hours against the part's 42 hours.

    Returns:
        The process exit code.
    """
    key = stage_key(option=option, arm_name=arm_name)
    refusal = stage_refusal(root=root, key=key, device=device)
    if refusal is not None:
        print(f"Refused: {refusal[1]}.", file=sys.stderr)
        return refusal[0]
    ran = 0
    failed = 0
    for month in settings.country.dev_months:
        for seed in settings.seeds:
            if chain_finished(root=root, option=option, arm_name=arm_name, month=month, seed=seed):
                continue
            if limit_chains is not None and ran >= limit_chains:
                return 0
            reason = cheat_stop_reason(root=root, key=key)
            if reason is None and failed >= MAX_FAILED_CHAINS:
                reason = f"{failed} chains failed in this run"
            if reason is not None:
                print(f"Stopped after {ran} chains: {reason}.", file=sys.stderr)
                return EXIT_CHAIN_FAILED if failed else EXIT_STOP_LINE
            if option == "a":
                stored = chain_dir(root=root, arm=arm_name, month=month, seed=seed)
                refused = option_a_refusal(
                    root=root, arm_name=arm_name, fingerprint=chain_fingerprint(folder=stored)
                )
                if refused is not None:
                    print(f"Refused: {refused}", file=sys.stderr)
                    return EXIT_GATE
            try:
                run_one_chain(
                    settings=settings,
                    root=root,
                    option=option,
                    arm_name=arm_name,
                    month=month,
                    seed=seed,
                    device=device,
                    allow=allow,
                )
            except PermissionError:
                raise
            except Exception:  # noqa: BLE001 - recorded, then the stage goes on
                failed += 1
                print(traceback.format_exc(), file=sys.stderr, flush=True)
            ran += 1
            print(f"{key} {month} s{seed}: {ran} chains this run, {failed} failed", flush=True)
    return EXIT_CHAIN_FAILED if failed else 0


def run_reproduction(*, settings: RunSettings, root: Path, device: str) -> int:
    """Run the substitution-off reproduction on the chosen stored chains and write the record.

    Each reproduction chain is logged under the phase `cheat-a` and counts against option A's line.
    """
    refusal = gpu_refusal(device=device)
    if refusal is not None:
        print(f"Refused: {refusal}", file=sys.stderr)
        return EXIT_GPU_BUSY
    records = []
    for arm_name, month, seed in reproduction_chains(settings=settings, root=root):
        reason = cheat_stop_reason(root=root, key="a")
        if reason is not None:
            print(f"Stop line before the reproduction of {arm_name} {month} s{seed}: {reason}.")
            return EXIT_STOP_LINE

        def work(arm_name: str = arm_name, month: str = month, seed: int = seed) -> Any:
            return run_option_a_chain(
                settings=settings,
                arm_name=arm_name,
                month=month,
                seed=seed,
                root=root,
                device=device,
                allow_post_origin_weather=False,
                reproduce=True,
            )

        record = timed(
            root=root,
            key="a",
            arm=f"reproduce-{arm_name}",
            month=month,
            seed=seed,
            device=device,
            work=work,
        )
        print(f"Reproduction {record}", flush=True)
        records.append(record)
    path = reproduction_path(root=root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(records, indent=1, default=str))
    failed = [record for record in records if record and not record["passed"]]
    if failed:
        print(f"Not reproduced within 1 MW: {failed}", file=sys.stderr)
        return EXIT_CHAIN_FAILED
    return 0


def main() -> None:
    """Run one cheat mode."""
    parser = argparse.ArgumentParser(description=__doc__)
    add_common_arguments(parser=parser)
    parser.add_argument("--option", choices=["a", "b"], required=True)
    parser.add_argument("--mode", choices=MODES, required=True)
    parser.add_argument("--arm", choices=[K1_ARM, P_ARM], default=K1_ARM)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--limit-chains", type=int, default=None)
    parser.add_argument("--accept-fingerprint", action="append", default=[])
    parser.add_argument(
        "--allow-post-origin-weather",
        action="store_true",
        help="the look-ahead waiver: the cheat rows read weather valid after the forecast origin",
    )
    args = parser.parse_args()
    settings = D1_SETTINGS_BY_NAME[args.country]
    root = gate_or_smoke(
        settings=settings, smoke=args.smoke, smoke_dir=args.smoke_dir, markers=D1_MARKERS
    )
    if args.smoke or root != experiment_dir(settings=settings):
        print("The cheat arms have no smoke run.", file=sys.stderr)
        sys.exit(EXIT_GATE)
    torch.set_num_threads(1)
    if args.mode == "score":
        foreign = foreign_chains(root=root, accepted=frozenset(args.accept_fingerprint))
        if foreign:
            print(
                f"Refused: {len(foreign)} stored chains finished under other code, e.g. "
                f"{dict(list(foreign.items())[:3])}; pass --accept-fingerprint <sha>.",
                file=sys.stderr,
            )
            sys.exit(EXIT_GATE)
        score_cheat(
            settings=settings, root=root, source=source_dir(settings=settings), option=args.option
        )
        return
    problem = weather_tables_problem()
    if problem is not None and args.mode != "reproduce":
        print(f"Refused: {problem}.", file=sys.stderr)
        sys.exit(EXIT_WEATHER_TABLES_ABSENT)
    if args.mode == "reproduce":
        sys.exit(run_reproduction(settings=settings, root=root, device=args.device))
    started = datetime.now(tz=UTC).isoformat()
    print(f"Cheat stage option {args.option} arm {args.arm} started {started}", flush=True)
    sys.exit(
        run_stage(
            settings=settings,
            root=root,
            option=args.option,
            arm_name=args.arm,
            device=args.device,
            allow=args.allow_post_origin_weather,
            limit_chains=args.limit_chains,
        )
    )


if __name__ == "__main__":
    main()
