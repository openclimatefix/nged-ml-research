# ruff: noqa: E402
"""Score experiment 814's arms once: forecasts, gates, scenarios, pass lines, and the verdict.

Stage `forecast` reads every stored network of arms A and B and writes, per arm, the seed-mean
13-level forecast of the 289,569 rows of experiment 811's held-out block with weather present
(`F0`) and with weather masked (`F1`), at k = 1.20 and cap 1.025. A scenario's forecast is `F1` on
its masked rows and `F0` elsewhere, because a row's forecast depends on its own inputs only.

Stage `report` runs the reproduction gate against experiment 811's stored forecasts, scores every
scenario against the fallback (Control F), and writes `report.json`. Run it once.

```bash
PYTHONPATH=<the 00666, 00742, 00745, 00785, 00811 and 00814 folders> OMP_NUM_THREADS=1 \
    taskset -c 14-19 .venv/bin/python ml-experiments/00814-*/e00814_score.py --stage forecast
```
"""

import argparse
import json
import os
from datetime import UTC, datetime, timedelta
from typing import Any

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00811_calibration as calibration  # ty: ignore[import-not-found]  # folder on PYTHONPATH
import e00811_climatology as climatology  # ty: ignore[import-not-found]
import e00811_common as base  # ty: ignore[import-not-found]
import e00811_data as data  # ty: ignore[import-not-found]
import e00811_readout as readout  # ty: ignore[import-not-found]
import e00811_scoring as s811  # ty: ignore[import-not-found]
import e00814_common as paths
import e00814_masking as masking
import e00814_scoring as scoring
import numpy as np
import polars as pl
from studies.pv_dataset import wind_sites

CONTROL_811: dict[str, float] = {"score": 2.8111, "inside": 0.951, "above_q99": 0.0061}
"""Experiment 811's stored pooled figures for "widened" (two decimals of rounding allowed)."""


def held_out_rows() -> tuple[pl.DataFrame, dict[Any, dict], pl.DataFrame, list[str], pl.DataFrame]:
    """Return the scored rows, capacities, the case frame, the farm names, and the farms table."""
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    frame = data.load_cases(sites=sites_frame, folder=base.features_dir(inputs="WS"))
    pieces, caps = [], {}
    for refit in paths.HELD_OUT_REFITS:
        rows, cap = calibration.refit_rows(
            frame=frame, sites=sites_frame, refit=refit, end=base.HELD_OUT_END, dev=False
        )
        new_mw = calibration.new_mw_of(rows=rows, cap=cap)
        pieces.append(
            rows.with_columns(
                refit=pl.lit(refit),
                new_mw=pl.Series(new_mw),
                actual=pl.Series(rows["power"].to_numpy() / new_mw),
            )
        )
        caps[refit] = cap
    rows = pl.concat(pieces)
    stored = pl.read_parquet(paths.EXP811_DIR / "scored" / "rows.parquet")
    if rows.height != paths.EXPECTED_ROWS or stored.height != paths.EXPECTED_ROWS:
        msg = f"{rows.height} rows scored; experiment 811 stored {stored.height}"
        raise AssertionError(msg)
    same = (
        (rows["site"] == stored["site"]).all()
        and (rows["valid_time"] == stored["valid_time"]).all()
        and np.allclose(rows["actual"].to_numpy(), stored["actual"].to_numpy(), atol=1e-12)
    )
    if not same:
        msg = "the rows differ from experiment 811's rows.parquet"
        raise AssertionError(msg)
    return rows, caps, frame, sites, sites_frame


def forecast_stage(
    *, seeds: tuple[int, ...], refits: tuple[datetime, ...], arms: tuple[paths.ArmType, ...]
) -> None:
    """Write each arm's `F0` and `F1` for the refits; a smoke test passes fewer."""
    rows, _, frame, sites, sites_frame = held_out_rows()
    out = paths.DATA_DIR / "scored"
    out.mkdir(parents=True, exist_ok=True)
    for arm in arms:
        f0, f1 = [], []
        for refit in refits:
            sel = (rows["refit"] == refit).to_numpy()
            part = rows.filter(pl.Series(sel))
            train, _, _ = data.refit_frames(frame=frame, sites=sites_frame, refit=refit)
            fill_fit = _fit_fill(train=train, refit=refit)
            clim = (
                masking.build_climatology(train=train, sites=sites, leave_out_year=None)
                if arm == "B"
                else None
            )
            states = [
                readout.load_state(path=paths.state_path(arm=arm, refit=refit, seed=s))
                for s in seeds
            ]
            for masked_flag, bucket in ((False, f0), (True, f1)):
                masked = np.full(part.height, masked_flag)
                x = masking.design(
                    frame=part, sites=sites, arm=arm, masked=masked, fill=fill_fit, clim=clim
                )
                bucket.append(
                    readout.forecast(
                        states=states, x=x, levels=base.LEVELS, k=paths.K, cap=base.CAP
                    )
                )
            print(f"arm {arm} refit {refit:%Y-%m-%d}: {part.height:,} rows forecast", flush=True)
        np.save(out / f"F0_{arm}.npy", np.concatenate(f0))
        np.save(out / f"F1_{arm}.npy", np.concatenate(f1))


def _fit_fill(*, train: pl.DataFrame, refit: datetime) -> np.ndarray:
    """Return arm A's fill: the mean of each weather column over the refit's fit rows."""
    cutoff = refit - timedelta(days=masking.old.STOP_WINDOW_DAYS)
    is_fit = ((train["power_fcst_init_time"] < cutoff) & (train["valid_time"] < cutoff)).to_numpy()
    return train.filter(pl.Series(is_fit)).select(list(masking.old.WEATHER)).mean().to_numpy()[0]


def fallback_forecast(*, rows: pl.DataFrame, sites_frame: pl.DataFrame) -> np.ndarray:
    """Return Control F: each farm's month-by-half-hour power climatology, as fractions."""
    out = np.full((rows.height, len(base.LEVELS)), np.nan)
    for refit in paths.HELD_OUT_REFITS:
        for farm in sites_frame.iter_rows(named=True):
            mask = ((rows["refit"] == refit) & (rows["site"] == farm["site"])).to_numpy()
            table = climatology.farm_table(time_series_id=farm["time_series_id"], refit=refit)
            part = rows.filter(pl.Series(mask))
            new_mw = float(part["new_mw"][0])
            out[mask] = climatology.fractions(frame=part, table=table, new_mw=new_mw)
    return out


def reproduction_gate(*, rows: pl.DataFrame, fallback: np.ndarray) -> dict[str, Any]:
    """Check the scoring code against experiment 811's stored forecasts; raise on a mismatch."""
    stored = paths.EXP811_DIR / "scored"
    widened = np.load(stored / "widened.npy")
    clim811 = np.load(stored / "climatology.npy")
    actual = rows["actual"].to_numpy()
    st = scoring.stats(actual=actual, forecast=widened)
    if abs(st.score - CONTROL_811["score"]) > 5e-4 or abs(st.inside - CONTROL_811["inside"]) > 5e-4:
        msg = f"the widened figures {st} differ from experiment 811's stored ones"
        raise AssertionError(msg)
    if abs(st.above_q99 - CONTROL_811["above_q99"]) > 5e-4:
        msg = f"the share above q99 is {st.above_q99:.4f}, not experiment 811's 0.0061"
        raise AssertionError(msg)
    worst = float(np.nanmax(np.abs(fallback - clim811)))
    if worst > 1e-6:
        msg = f"the fallback differs from experiment 811's climatology arm by {worst:.2e}"
        raise AssertionError(msg)
    return {"widened": st.__dict__, "fallback_largest_difference": worst}


def report_stage() -> None:  # noqa: PLR0915 - one linear driver
    """Score every scenario once and write `report.json`."""
    out_path = paths.DATA_DIR / "report.json"
    if out_path.exists():
        msg = f"{out_path} exists; the held-out block is scored once"
        raise FileExistsError(msg)
    rows, _, _, _, sites_frame = held_out_rows()
    fallback = fallback_forecast(rows=rows, sites_frame=sites_frame)
    gate = reproduction_gate(rows=rows, fallback=fallback)
    widened = np.load(paths.EXP811_DIR / "scored" / "widened.npy")
    actual = rows["actual"].to_numpy()
    lead = rows["lead_run_hours"].to_numpy()
    day = scoring.lead_day(lead_hours=lead)
    band = rows["band"].to_numpy()
    blocks = s811.week_blocks(
        valid_days=rows["valid_time"].dt.epoch("d").to_numpy().astype(np.int64)
    )
    run_key = rows["power_fcst_init_time"].dt.epoch("s").to_numpy()
    unique, inverse = np.unique(run_key, return_inverse=True)
    uniform = np.random.default_rng(paths.SCENARIO_SEED).random(len(unique))[inverse]
    masks = scoring.scenario_masks(lead_hours=lead, run_uniform=uniform)
    loss_fallback = scoring.row_loss(actual=actual, forecast=fallback)
    report: dict[str, Any] = {"gate": gate, "k": paths.K, "arms": {}, "fallback": {}}
    forecasts = {}
    for arm in ("A", "B"):
        f0 = np.load(paths.DATA_DIR / "scored" / f"F0_{arm}.npy")
        f1 = np.load(paths.DATA_DIR / "scored" / f"F1_{arm}.npy")
        forecasts[arm] = (f0, f1)
    passes: dict[str, bool] = {}
    p2_ok: dict[str, bool] = {}
    p4_ok: dict[str, bool] = {}
    pooled_masked: dict[str, float] = {}
    for arm, (f0, f1) in forecasts.items():
        arm_report: dict[str, Any] = {"scenarios": {}}
        p1_all, p2_all, p3_all = True, True, True
        widths_axis = {}
        masked_loss_sum, masked_n = 0.0, 0
        for name, mask in masks.items():
            fc = np.where(mask[:, None], f1, f0)
            loss = scoring.row_loss(actual=actual, forecast=fc)
            per_day = []
            for d in range(1, scoring.N_DAYS + 1):
                sel = mask & (day == d)
                if not sel.any():
                    continue
                arm_stats = scoring.stats(actual=actual[sel], forecast=fc[sel])
                fb_stats = scoring.stats(actual=actual[sel], forecast=fallback[sel])
                diff, _, upper = scoring.paired_upper(
                    diff=loss[sel] - loss_fallback[sel], blocks=blocks[sel]
                )
                ok1 = name == "S0" or scoring.p1_day(upper=upper)
                ok2 = name == "S0" or scoring.p2_day(arm=arm_stats, fallback=fb_stats)
                if name != "S0":
                    p1_all, p2_all = p1_all and ok1, p2_all and ok2
                per_day.append(
                    {
                        "day": d,
                        "arm": arm_stats.__dict__,
                        "fallback": fb_stats.__dict__,
                        "arm_minus_fallback": diff,
                        "upper95": upper,
                        "p1": ok1,
                        "p2": ok2,
                    }
                )
            widths_axis[name] = float(100.0 * (fc[:, scoring.Q95] - fc[:, scoring.Q05]).mean())
            by_band = []
            for b in range(4):
                sel = mask & (band == b)
                if sel.any() and name != "S0":
                    w_masked = 100.0 * (fc[sel, scoring.Q95] - fc[sel, scoring.Q05]).mean()
                    w_full = 100.0 * (f0[sel, scoring.Q95] - f0[sel, scoring.Q05]).mean()
                    wider = bool(w_masked > w_full)
                    p3_all = p3_all and wider
                    by_band.append(
                        {
                            "band": b,
                            "width_masked": float(w_masked),
                            "width_full": float(w_full),
                            "wider": wider,
                        }
                    )
            if name == "S1" or name.startswith(("S2", "S3")):
                masked_loss_sum += float(loss[mask].sum())
                masked_n += int(mask.sum())
            arm_report["scenarios"][name] = {
                "pooled": scoring.stats(actual=actual[mask], forecast=fc[mask]).__dict__,
                "fallback_pooled": scoring.stats(
                    actual=actual[mask], forecast=fallback[mask]
                ).__dict__,
                "per_day": per_day,
                "by_band_width": by_band,
                "mean_width_all_rows": widths_axis[name],
            }
        axis = [widths_axis[n] for n in ("S0", "S3_25", "S3_50", "S3_75", "S1")]
        p3_axis_ok = scoring.p3_axis(widths=axis)
        loss0 = scoring.row_loss(actual=actual, forecast=f0)
        loss811 = scoring.row_loss(actual=actual, forecast=widened)
        diff, low, high = scoring.paired_upper(diff=loss0 - loss811, blocks=blocks)
        st0 = scoring.stats(actual=actual, forecast=f0)
        st811 = scoring.stats(actual=actual, forecast=widened)
        ok4 = scoring.p4(
            upper=high,
            coverage_diff=st0.inside - st811.inside,
            q99_diff=st0.above_q99 - st811.above_q99,
        )
        arm_report["P1"], arm_report["P2"] = p1_all, p2_all
        arm_report["P3"] = bool(p3_all and p3_axis_ok)
        arm_report["P3_axis_widths"] = axis
        arm_report["P4"] = ok4
        arm_report["S0_minus_control811"] = {
            "mean": diff,
            "low": low,
            "high": high,
            "S0": st0.__dict__,
            "control811": st811.__dict__,
        }
        passes[arm] = bool(p1_all and p2_all and arm_report["P3"] and ok4)
        p2_ok[arm], p4_ok[arm] = p2_all, ok4
        pooled_masked[arm] = masked_loss_sum / masked_n
        report["arms"][arm] = arm_report
    difference = pooled_masked["A"] - pooled_masked["B"]
    word, winner = scoring.verdict(
        gates_ok=True, passes=passes, p2_ok=p2_ok, p4_ok=p4_ok, difference_a_minus_b=difference
    )
    report.update(
        {
            "pooled_masked_score": pooled_masked,
            "A_minus_B": difference,
            "verdict": word,
            "winner": winner,
            "passes": passes,
        }
    )
    out_path.write_text(json.dumps(report, indent=2, default=float))
    print(f"verdict {word}, winner {winner}; wrote {out_path}", flush=True)


def main() -> None:
    """Run one stage."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage", choices=("forecast", "report"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", help="A smoke test's seeds.")
    parser.add_argument("--refits", nargs="+", help="A smoke test's refits.")
    parser.add_argument("--arms", nargs="+", choices=("A", "B"), default=["A", "B"])
    args = parser.parse_args()
    if args.stage == "report":
        report_stage()
        return
    seeds = tuple(args.seeds) if args.seeds else paths.SEEDS
    refits = (
        tuple(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits)
        if args.refits
        else paths.HELD_OUT_REFITS
    )
    forecast_stage(seeds=seeds, refits=refits, arms=tuple(args.arms))  # ty: ignore[invalid-argument-type]


if __name__ == "__main__":
    paths.guarded_main(main)
