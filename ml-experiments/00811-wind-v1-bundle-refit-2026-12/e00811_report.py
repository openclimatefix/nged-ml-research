"""Score experiment 811's held-out block once, with k fixed by `k_choice.json`.

The forecasts compared, all as the mean of the seeds read at the 13 delivery levels:

- `widened`: arm WS, 20 seeds, k from `k_choice.json`, cap 1.025 (the release recipe);
- `unwidened`: the same networks at k = 1;
- `cap_1`: the widened network with cap 1.0 (a diagnostic only);
- `climatology`: experiment 785's month-by-half-hour climatology, cut off at the refit;
- `previous`: experiment 745's arm WS20 at k = 1, on its refits 2026-07-01 to 2026-10-01;
- `ws_5` and `wl_5`: arms WS and WL on seeds 100 to 104 at k = 1, for the interpolation contrast.

The verdict reads the widened network's pooled point estimates, readings clipped at 0, against the
map in the plan; intervals (week blocks of valid time) are printed beside them.
"""

import json
import os
import random
import secrets
from datetime import UTC, datetime
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00811_calibration as calibration
import e00811_climatology as climatology
import e00811_common as paths
import e00811_data as data
import e00811_scoring as scoring
import numpy as np
import polars as pl
from studies.pv_dataset import wind_sites

PREVIOUS_REFITS: Final[tuple[datetime, ...]] = tuple(
    datetime(2026, m, 1, tzinfo=UTC) for m in (7, 8, 9, 10)
)
HIGH_OUTPUT: Final[float] = 0.5
"""A high-output half-hour has a reading or median forecast of at least this share of `new_mw`."""


def farm_labels(*, sites: list[str]) -> dict[str, str]:
    """Return anonymous labels A, B, C for the farms, from a private seed in the data folder."""
    seed_file = paths.DATA_DIR / "private_label_seed.txt"
    if not seed_file.exists():
        seed_file.write_text(secrets.token_hex(16))
    order = sorted(sites)
    random.Random(seed_file.read_text()).shuffle(order)
    return {site: chr(ord("A") + i) for i, site in enumerate(order)}


def collect(*, k: float) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
    """Return the held-out rows and each forecast's (rows, 13) fractions over all refits."""
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    frame = data.load_cases(sites=sites_frame, folder=paths.features_dir(inputs="WS"))
    frame_wl = data.load_cases(sites=sites_frame, folder=paths.features_dir(inputs="WC"))
    pieces: list[pl.DataFrame] = []
    forecasts: dict[str, list[np.ndarray]] = {}
    for refit in paths.HELD_OUT_REFITS:
        rows, cap = calibration.refit_rows(
            frame=frame, sites=sites_frame, refit=refit, end=paths.HELD_OUT_END, dev=False
        )
        rows_wl, _ = calibration.refit_rows(
            frame=frame_wl, sites=sites_frame, refit=refit, end=paths.HELD_OUT_END, dev=False
        )
        if rows.select(*scoring_keys()).equals(rows_wl.select(*scoring_keys())) is False:
            msg = f"refit {refit:%Y-%m-%d}: arms WS and WL score different rows"
            raise AssertionError(msg)
        new_mw = calibration.new_mw_of(rows=rows, cap=cap)
        states = calibration.load_states(arm="WS", refit=refit, seeds=paths.SEEDS)
        five = states[:5]
        out = {
            "widened": calibration.forecast_rows(
                rows=rows, cap=cap, states=states, k=k, cap_multiple=paths.CAP, sites=sites
            ),
            "unwidened": calibration.forecast_rows(
                rows=rows, cap=cap, states=states, k=1.0, cap_multiple=paths.CAP, sites=sites
            ),
            "cap_1": calibration.forecast_rows(
                rows=rows, cap=cap, states=states, k=k, cap_multiple=1.0, sites=sites
            ),
            "ws_5": calibration.forecast_rows(
                rows=rows, cap=cap, states=five, k=1.0, cap_multiple=paths.CAP, sites=sites
            ),
            "wl_5": calibration.forecast_rows(
                rows=rows_wl,
                cap=cap,
                states=calibration.load_states(arm="WL", refit=refit, seeds=paths.WL_SEEDS),
                k=1.0,
                cap_multiple=paths.CAP,
                sites=sites,
            ),
        }
        clim = np.full((rows.height, len(paths.LEVELS)), np.nan)
        for row in sites_frame.iter_rows(named=True):
            mask = (rows["site"] == row["site"]).to_numpy()
            table = climatology.farm_table(time_series_id=row["time_series_id"], refit=refit)
            clim[mask] = climatology.fractions(
                frame=rows.filter(pl.Series(mask)), table=table, new_mw=cap[row["site"]]["new_mw"]
            )
        out["climatology"] = clim
        previous = np.full((rows.height, len(paths.LEVELS)), np.nan)
        if refit in PREVIOUS_REFITS:
            previous = calibration.forecast_rows(
                rows=rows,
                cap=cap,
                states=calibration.load_states(
                    arm="WS", refit=refit, seeds=paths.SEEDS, previous=True
                ),
                k=1.0,
                cap_multiple=paths.CAP,
                sites=sites,
            )
        out["previous"] = previous
        for name, values in out.items():
            forecasts.setdefault(name, []).append(values)
        pieces.append(
            rows.select(
                "site",
                "valid_time",
                "band",
                "lead_run_hours",
                refit=pl.lit(refit),
                month=pl.lit(f"{refit:%Y-%m}"),
                actual=pl.Series(rows["power"].to_numpy() / new_mw),
            )
        )
        print(f"held-out refit {refit:%Y-%m-%d}: {rows.height:,} rows scored", flush=True)
    return pl.concat(pieces), {name: np.concatenate(parts) for name, parts in forecasts.items()}


def scoring_keys() -> tuple[str, ...]:
    """Return the columns that identify a scored row."""
    return ("time_series_id", "power_fcst_init_time", "valid_time")


def summarise(*, rows: pl.DataFrame, forecast: np.ndarray, select: np.ndarray) -> dict[str, object]:
    """Return coverage, misses, score, and the median's error on the selected rows."""
    actual = rows["actual"].to_numpy()[select]
    f = forecast[select]
    m = scoring.misses(actual=actual, forecast=f)
    raw = scoring.misses(actual=actual, forecast=f, clip_actual=False)
    return {
        "rows": m.count,
        "inside": m.inside,
        "below_q05": m.below_q05,
        "above_q95": m.above_q95,
        "above_q99": m.above_q99,
        "inside_raw_reading": raw.inside,
        "below_q05_raw_reading": raw.below_q05,
        "quantile_score": float(scoring.pinball(actual=actual, forecast=f).mean())
        if m.count
        else None,
        "median_mae": float(scoring.median_error(actual=actual, forecast=f).mean())
        if m.count
        else None,
    }


def held_out() -> None:
    """Score the held-out block once and write `held_out_report.json`."""
    out = paths.DATA_DIR / "held_out_report.json"
    if out.exists():
        msg = f"{out} exists; the held-out block is scored once"
        raise FileExistsError(msg)
    choice = json.loads((paths.DATA_DIR / "k_choice.json").read_text())
    gates = [paths.DATA_DIR / "readout_gate.json"]
    gates_passed = (
        all(p.exists() for p in gates)
        and (paths.fit_dir(arm="WS") / "refit=2026-06-01_seed=100.parquet").exists()
    )
    k = float(choice["k"])
    rows, forecasts = collect(k=k)
    labels = farm_labels(sites=rows["site"].unique().to_list())
    blocks = scoring.week_blocks(
        valid_days=(rows["valid_time"].dt.epoch("d")).to_numpy().astype(np.int64)
    )
    everything = np.ones(rows.height, dtype=bool)
    bands = rows["band"].to_numpy()
    report: dict[str, object] = {"k": k, "gates_passed": gates_passed, "arms": {}}
    for name, forecast in forecasts.items():
        base = ~np.isnan(forecast).any(axis=1)
        arm: dict[str, object] = {"pooled": summarise(rows=rows, forecast=forecast, select=base)}
        arm["by_band"] = [
            summarise(rows=rows, forecast=forecast, select=base & (bands == b)) for b in range(4)
        ]
        arm["by_month"] = {
            month: summarise(
                rows=rows, forecast=forecast, select=base & (rows["month"] == month).to_numpy()
            )
            for month in sorted(rows["month"].unique().to_list())
        }
        arm["by_farm"] = {
            labels[site]: summarise(
                rows=rows, forecast=forecast, select=base & (rows["site"] == site).to_numpy()
            )
            for site in labels
        }
        actual = rows["actual"].to_numpy()
        arm["high_output_observed"] = summarise(
            rows=rows, forecast=forecast, select=base & (actual >= HIGH_OUTPUT)
        )
        arm["high_output_forecast"] = summarise(
            rows=rows,
            forecast=forecast,
            select=base & (np.nan_to_num(forecast[:, scoring.Q50]) >= HIGH_OUTPUT),
        )
        y = np.maximum(actual, 0.0)
        for label, indicator in (
            ("inside", ~((y < forecast[:, scoring.Q05]) | (y > forecast[:, scoring.Q95]))),
            ("above_q99", y > forecast[:, scoring.Q99]),
        ):
            point, low, high = scoring.block_interval(
                values=indicator[base].astype(float), blocks=blocks[base]
            )
            arm[f"{label}_interval"] = [point, low, high]
        report["arms"][name] = arm  # ty: ignore[invalid-assignment]
    widened = report["arms"]["widened"]  # ty: ignore[invalid-argument-type]
    pooled = scoring.Misses(
        inside=widened["pooled"]["inside"],
        below_q05=widened["pooled"]["below_q05"],
        above_q95=widened["pooled"]["above_q95"],
        above_q99=widened["pooled"]["above_q99"],
        count=widened["pooled"]["rows"],
    )
    band_inside = [b["inside"] for b in widened["by_band"]]
    beats = all(
        w["quantile_score"] < c["quantile_score"]
        for w, c in zip(
            widened["by_band"],
            report["arms"]["climatology"]["by_band"],
            strict=True,  # ty: ignore[invalid-argument-type]
        )
    )
    gap = (
        widened["pooled"]["quantile_score"]
        - report["arms"]["unwidened"]["pooled"]["quantile_score"]
    )  # ty: ignore[invalid-argument-type]
    report["criteria"] = {
        "b_beats_climatology_every_band": beats,
        "c_score_gap_points": gap,
        "c_holds": gap <= scoring.SCORE_LOSS_LIMIT,
    }
    report["verdict"] = scoring.verdict(
        pooled=pooled,
        band_inside=band_inside,
        beats_climatology_every_band=beats,
        score_gap_within_limit=gap <= scoring.SCORE_LOSS_LIMIT,
        gates_passed=gates_passed,
    )
    both = ~np.isnan(forecasts["wl_5"]).any(axis=1)
    contrast = {}
    for b in [-1, 0, 1, 2, 3]:
        sel = both & (everything if b < 0 else bands == b)
        diff = scoring.pinball(
            actual=rows["actual"].to_numpy()[sel], forecast=forecasts["wl_5"][sel]
        ) - scoring.pinball(actual=rows["actual"].to_numpy()[sel], forecast=forecasts["ws_5"][sel])
        contrast["pooled" if b < 0 else f"band_{b}"] = scoring.block_interval(
            values=diff, blocks=blocks[sel]
        )
    report["interpolation_contrast_wl_minus_ws"] = contrast
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"verdict: {report['verdict']}", flush=True)
    scored = paths.DATA_DIR / "scored"
    scored.mkdir(parents=True, exist_ok=True)
    rows.write_parquet(scored / "rows.parquet")
    for name, forecast in forecasts.items():
        np.save(scored / f"{name}.npy", forecast)
