# ruff: noqa: E402
"""Score the released widening constant on experiment 814's held-out rows (experiment 818, step 5).

Stage `forecast` reads experiment 814's 100 stored arm A held-out fits (5 refits, seeds 100 to
119), recomputes the masked-row forecast `F1` at the chosen `k_masked` (the whole run's weather
masked, the fill value of each weather column), and checks the recomputation at k = 1.20 against
experiment 814's stored `F1_A.npy` on the first refit. The full-weather forecast `F0` is experiment
814's stored `F0_A.npy` (k = 1.20, which is `k_full_weather`). Stage `report` scores every scenario
once against the power climatology and experiment 811's stored forecast, and writes `report.json`.
Both stages need `k_choice_amended.json`, so no held-out row is read before k is fixed.

```bash
PYTHONPATH=<the 00666, 00742, 00745, 00785, 00811, 00814, and 00818 folders> OMP_NUM_THREADS=1 \
    taskset -c 8-13 .venv/bin/python ml-experiments/00818-*/e00818_score.py --stage forecast
```
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00811_common as base  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00811_data as data  # ty: ignore[import-not-found]
import e00811_readout as readout  # ty: ignore[import-not-found]
import e00811_scoring as s811  # ty: ignore[import-not-found]
import e00814_common as e814  # ty: ignore[import-not-found]
import e00814_masking as masking  # ty: ignore[import-not-found]
import e00814_score as s814  # ty: ignore[import-not-found]
import e00814_scoring as scoring  # ty: ignore[import-not-found]
import e00818_common as paths
import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]

STORED_TOLERANCE = 1e-6
"""The recomputed `F1` at k = 1.20 must equal experiment 814's stored `F1_A` to this."""


def read_k() -> float:
    """Return the chosen k; raise when `k_choice_amended.json` is absent or holds no k."""
    path = paths.DATA_DIR / "k_choice_amended.json"
    k = json.loads(path.read_text())["k"]
    if k is None:
        msg = f"{path} holds no k"
        raise ValueError(msg)
    return float(k)


def state_path_of(*, refit: datetime, seed: int, smoke: bool) -> Path:
    """Return a network's state file: a smoke test's dev fit, else experiment 814's arm A fit."""
    if smoke:
        return paths.dev_state_path(refit=refit, seed=seed)
    return paths.held_out_state_path(refit=refit, seed=seed)


def check_fill(*, state_path: Path, fill: np.ndarray) -> None:
    """Raise unless the fill stored in a state file equals the recomputed training mean."""
    stored = np.array(torch.load(state_path, weights_only=True, map_location="cpu")["fill"])
    if not np.allclose(stored, fill):
        msg = f"{state_path.name}: the stored fill differs from the recomputed one"
        raise AssertionError(msg)


def forecast_stage(*, k_masked: float, smoke: bool) -> None:
    """Write `F1_A_new.npy`, the masked-row forecast at `k_masked`, in the rows' order.

    A smoke test scores the development refit of `s814.SMOKE_REFIT` from this experiment's own
    development fit of seed 100, reads no held-out row, and also writes `F0_A_new.npy`.
    """
    rows, _, frame, sites, sites_frame = s814.held_out_rows(smoke=smoke)
    refits = (s814.SMOKE_REFIT,) if smoke else paths.HELD_OUT_REFITS
    seeds = (paths.DEV_SEEDS[0],) if smoke else paths.SEEDS
    out = paths.DATA_DIR / "scored"
    out.mkdir(parents=True, exist_ok=True)
    stored_f1 = None if smoke else np.load(e814.DATA_DIR / "scored" / "F1_A.npy")
    f0_pieces, f1_pieces = [], []
    for number, refit in enumerate(refits):
        sel = (rows["refit"] == refit).to_numpy()
        part = rows.filter(pl.Series(sel))
        train, _, _ = data.refit_frames(frame=frame, sites=sites_frame, refit=refit)
        fill = paths.fit_fill(train=train, refit=refit)
        check_fill(state_path=state_path_of(refit=refit, seed=seeds[0], smoke=smoke), fill=fill)
        states = [
            readout.load_state(path=state_path_of(refit=refit, seed=s, smoke=smoke)) for s in seeds
        ]
        x = masking.design(
            frame=part,
            sites=sites,
            arm="A",
            masked=np.ones(part.height, dtype=bool),
            fill=fill,
            clim=None,
        )
        if smoke:
            x0 = masking.design(
                frame=part,
                sites=sites,
                arm="A",
                masked=np.zeros(part.height, dtype=bool),
                fill=fill,
                clim=None,
            )
            f0_pieces.append(
                readout.forecast(
                    states=states, x=x0, levels=base.LEVELS, k=paths.K_FULL_WEATHER, cap=base.CAP
                )
            )
        elif number == 0 and stored_f1 is not None:
            gate = readout.forecast(states=states, x=x, levels=base.LEVELS, k=e814.K, cap=base.CAP)
            worst = float(np.abs(gate - stored_f1[sel]).max())
            if worst > STORED_TOLERANCE:
                msg = f"the recomputed F1 differs from experiment 814's by {worst:.2e}"
                raise AssertionError(msg)
            print(f"gate passed: largest difference {worst:.2e}", flush=True)
        f1_pieces.append(
            readout.forecast(states=states, x=x, levels=base.LEVELS, k=k_masked, cap=base.CAP)
        )
        print(f"refit {refit:%Y-%m-%d}: {part.height:,} rows forecast", flush=True)
    joined = np.concatenate(f1_pieces)
    if joined.shape != (rows.height, len(base.LEVELS)) or not np.isfinite(joined).all():
        msg = f"F1 has shape {joined.shape} or a non-finite value"
        raise AssertionError(msg)
    np.save(out / "F1_A_new.npy", joined)
    if smoke:
        np.save(out / "F0_A_new.npy", np.concatenate(f0_pieces))


def report_stage(*, k_masked: float, smoke: bool) -> None:  # noqa: PLR0915 - one linear driver
    """Score every scenario once and write `report.json` (a smoke test: a development refit)."""
    out_path = paths.DATA_DIR / ("report_smoke.json" if smoke else "report.json")
    if out_path.exists():
        msg = f"{out_path} exists; the held-out block is scored once"
        raise FileExistsError(msg)
    rows, _, _, _, sites_frame = s814.held_out_rows(smoke=smoke)
    fallback = s814.fallback_forecast(rows=rows, sites_frame=sites_frame)
    f1 = np.load(paths.DATA_DIR / "scored" / "F1_A_new.npy")
    if smoke:
        gate: dict[str, Any] = {"smoke": True}
        f0 = np.load(paths.DATA_DIR / "scored" / "F0_A_new.npy")
        widened = f0
    else:
        gate = s814.reproduction_gate(rows=rows, fallback=fallback)
        widened = np.load(e814.EXP811_DIR / "scored" / "widened.npy")
        f0 = np.load(e814.DATA_DIR / "scored" / "F0_A.npy")
    actual = rows["actual"].to_numpy()
    lead = rows["lead_run_hours"].to_numpy()
    day = scoring.lead_day(lead_hours=lead)
    band = rows["band"].to_numpy()
    blocks = s811.week_blocks(
        valid_days=rows["valid_time"].dt.epoch("d").to_numpy().astype(np.int64)
    )
    run_key = rows["power_fcst_init_time"].dt.epoch("s").to_numpy()
    unique, inverse = np.unique(run_key, return_inverse=True)
    uniform = np.random.default_rng(e814.SCENARIO_SEED).random(len(unique))[inverse]
    masks = scoring.scenario_masks(lead_hours=lead, run_uniform=uniform)
    loss_fallback = scoring.row_loss(actual=actual, forecast=fallback)
    report: dict[str, Any] = {
        "gate": gate,
        "k_masked": k_masked,
        "k_full_weather": paths.K_FULL_WEATHER,
        "k_choice_at_grid_edge": bool(
            json.loads((paths.DATA_DIR / "k_choice_amended.json").read_text()).get(
                "at_grid_edge", False
            )
        ),
        "scenarios": {},
    }
    for name, mask in masks.items():
        fc = np.where(mask[:, None], f1, f0)
        loss = scoring.row_loss(actual=actual, forecast=fc)
        per_day = []
        for d in range(1, scoring.N_DAYS + 1):
            sel = mask & (day == d)
            if not sel.any():
                continue
            diff, low, upper = scoring.paired_upper(
                diff=loss[sel] - loss_fallback[sel], blocks=blocks[sel]
            )
            per_day.append(
                {
                    "day": d,
                    "arm": scoring.stats(actual=actual[sel], forecast=fc[sel]).__dict__,
                    "fallback": scoring.stats(actual=actual[sel], forecast=fallback[sel]).__dict__,
                    "arm_minus_fallback": diff,
                    "low95": low,
                    "upper95": upper,
                }
            )
        by_band = [
            {
                "band": b,
                **scoring.stats(
                    actual=actual[mask & (band == b)], forecast=fc[mask & (band == b)]
                ).__dict__,
            }
            for b in range(4)
            if (mask & (band == b)).any()
        ]
        diff, low, upper = (
            scoring.paired_upper(diff=(loss - loss_fallback)[mask], blocks=blocks[mask])
            if mask.any()
            else (np.nan, np.nan, np.nan)
        )
        report["scenarios"][name] = {
            "masked_rows": int(mask.sum()),
            "pooled_masked_rows": scoring.stats(actual=actual[mask], forecast=fc[mask]).__dict__
            if mask.any()
            else None,
            "fallback_masked_rows": scoring.stats(
                actual=actual[mask], forecast=fallback[mask]
            ).__dict__
            if mask.any()
            else None,
            "masked_minus_fallback": {"mean": diff, "low": low, "high": upper},
            "all_rows": scoring.stats(actual=actual, forecast=fc).__dict__,
            "per_day": per_day,
            "by_band": by_band,
        }
    loss0 = scoring.row_loss(actual=actual, forecast=f0)
    loss811 = scoring.row_loss(actual=actual, forecast=widened)
    diff, low, high = scoring.paired_upper(diff=loss0 - loss811, blocks=blocks)
    st0 = scoring.stats(actual=actual, forecast=f0)
    st811 = scoring.stats(actual=actual, forecast=widened)
    s1 = report["scenarios"]["S1"]
    pooled = s1["pooled_masked_rows"]
    cutoffs = [report["scenarios"][f"S2_{c:.0f}h"]["pooled_masked_rows"] for c in paths.CUTOFFS_H]
    bands = [b["inside"] for b in s1["by_band"]]
    lines = {
        "full_weather_vs_811": scoring.p4(
            upper=high,
            coverage_diff=st0.inside - st811.inside,
            q99_diff=st0.above_q99 - st811.above_q99,
        ),
        "masked_vs_fallback": bool(s1["masked_minus_fallback"]["high"] <= paths.P1_MARGIN),
        "tails": bool(
            pooled["below_q01"] <= paths.LOWER_TAIL_LIMIT
            and pooled["above_q99"] <= paths.UPPER_TAIL_LIMIT
        ),
        "floor_in_every_band_and_cutoff": bool(
            min(bands) >= paths.HELD_OUT_FLOOR
            and min(c["inside"] for c in cutoffs) >= paths.HELD_OUT_FLOOR
        ),
        "coverage_in_window": bool(
            paths.HELD_OUT_WINDOW[0] <= pooled["inside"] <= paths.HELD_OUT_WINDOW[1]
        ),
    }
    report["S0_minus_control811"] = {
        "mean": diff,
        "low": low,
        "high": high,
        "S0": st0.__dict__,
        "control811": st811.__dict__,
    }
    report["lines"] = lines
    failed = [name for name, ok in lines.items() if not ok]
    report["failed_lines"] = failed
    report["scores_verdict"] = (
        "supported"
        if not failed
        else "partly supported"
        if failed == ["coverage_in_window"]
        else "not supported"
    )
    out_path.write_text(json.dumps(report, indent=2, default=float))
    print(f"scores {report['scores_verdict']}; lines {lines}; wrote {out_path}", flush=True)


def main() -> None:
    """Run one stage."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("forecast", "report"), required=True)
    args = parser.parse_args()
    smoke = "E00818_DATA_DIR" in os.environ
    k_masked = read_k()
    if args.stage == "forecast":
        forecast_stage(k_masked=k_masked, smoke=smoke)
    else:
        report_stage(k_masked=k_masked, smoke=smoke)


if __name__ == "__main__":
    paths.guarded_main(main)
