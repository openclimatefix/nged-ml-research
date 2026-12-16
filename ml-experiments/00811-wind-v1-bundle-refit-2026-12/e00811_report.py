"""Score experiment 811's held-out block once, with k fixed by `k_choice.json`.

The forecasts compared, all as the mean of the seeds read at the 13 delivery levels:

- `widened`: arm WS, 20 seeds, k from `k_choice.json`, cap 1.025 (the release recipe);
- `unwidened`: the same networks at k = 1;
- `cap_1`: the widened network with cap 1.0 (a diagnostic only);
- `climatology`: experiment 785's month-by-half-hour climatology, cut off at the refit;
- `previous`: experiment 745's arm WS20 at k = 1, on its refits 2026-07-01 to 2026-10-01;
- `wl`: arm WL, 20 seeds, k = 1, cap 1.025, paired with `unwidened` for the interpolation contrast.

The verdict reads the widened network's pooled point estimates, readings clipped at 0, against the
map in the plan; intervals (week blocks of valid time) are printed beside them.
"""

import json
import os
from datetime import UTC, datetime
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00811_calibration as calibration
import e00811_climatology as climatology
import e00811_common as paths
import e00811_data as data
import e00811_scoring as scoring
import numpy as np
import polars as pl
from studies.anonymise import WIND_SITE_LABELS, site_labels_for
from studies.pv_dataset import wind_sites

PREVIOUS_REFITS: Final[tuple[datetime, ...]] = tuple(
    datetime(2026, m, 1, tzinfo=UTC) for m in (7, 8, 9, 10)
)
HIGH_OUTPUT: Final[float] = 0.5
"""A high-output half-hour has a reading or median forecast of at least this share of `new_mw`."""
PCHIP_NO_WORSE_POINTS: Final[float] = 0.001
"""The pre-registered limit: the upper end of the WS-minus-WL interval, in points of capacity."""
LABEL_SEED_ENV: Final[str] = "E00784_LABEL_SEED"
"""The environment variable that holds experiment 784's private seed for the farm labels."""
INTERNAL_SITE_NUMBER: Final[dict[int, int]] = {6: 1, 4: 2, 5: 3}
"""Experiment 784's number for each wind farm, keyed by `time_series_id`."""
LEAKAGE_CHECKS: Final[tuple[str, ...]] = (
    "every training case has a run stamp before the refit (asserted in e00811_data.refit_frames)",
    "every training case has a valid time before the refit (asserted in e00811_data.refit_frames)",
)


def farm_labels(*, sites_frame: pl.DataFrame) -> dict[str, str]:
    """Return each farm's anonymised label, the same as experiment 784's.

    Args:
        sites_frame: The wind farms, with `site` and `time_series_id`.

    Returns:
        The label of each `site`.

    Raises:
        RuntimeError: If `E00784_LABEL_SEED` is not set.
    """
    seed = os.environ.get(LABEL_SEED_ENV)
    if seed is None:
        msg = f"Set {LABEL_SEED_ENV} to experiment 784's private seed for the farm labels."
        raise RuntimeError(msg)
    by_number = site_labels_for(
        eligible_ids=sorted(INTERNAL_SITE_NUMBER.values()),
        labels=WIND_SITE_LABELS,
        seed=int(seed),
    )
    return {
        row["site"]: by_number[INTERNAL_SITE_NUMBER[int(row["time_series_id"])]]
        for row in sites_frame.iter_rows(named=True)
    }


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
            "wl": calibration.forecast_rows(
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


def leakage_checks(
    *, frames: dict[str, pl.DataFrame], sites_frame: pl.DataFrame
) -> dict[str, dict[str, object]]:
    """Return, for each feature set and refit, the latest training dates and whether both are early.

    Args:
        frames: The feature tables by name (`WS` and `WC`, the inputs of arms WS and WL).
        sites_frame: The wind farms.

    Returns:
        For each `<inputs> <refit>`, the latest training valid time and run stamp, and `ok`, which
        is true when both are before the refit.
    """
    found: dict[str, dict[str, object]] = {}
    for name, frame in frames.items():
        for refit in (*paths.DEV_REFITS, *paths.HELD_OUT_REFITS, paths.RELEASE_REFIT):
            train, _, _ = data.refit_frames(frame=frame, sites=sites_frame, refit=refit)
            last_valid = train.select(pl.col("valid_time").max()).item()
            last_stamp = train.select(pl.col("power_fcst_init_time").max()).item()
            found[f"{name} {refit:%Y-%m-%d}"] = {
                "latest_training_valid_time": str(last_valid),
                "latest_training_run_stamp": str(last_stamp),
                "ok": bool(last_valid < refit and last_stamp < refit),
            }
    return found


def paired_contrast(
    *, rows: pl.DataFrame, first: np.ndarray, second: np.ndarray, blocks: np.ndarray
) -> dict[str, list[float]]:
    """Return the mean paired quantile-score difference, first minus second, with its interval.

    The rows that either forecast lacks (NaN) are left out. The result holds `pooled` and
    `band_0` to `band_3`, each `[mean, low, high]` of a 95% week-block interval.
    """
    both = ~(np.isnan(first).any(axis=1) | np.isnan(second).any(axis=1))
    bands = rows["band"].to_numpy()
    actual = rows["actual"].to_numpy()
    out = {}
    for b in (-1, 0, 1, 2, 3):
        sel = both if b < 0 else both & (bands == b)
        diff = scoring.pinball(actual=actual[sel], forecast=first[sel]) - scoring.pinball(
            actual=actual[sel], forecast=second[sel]
        )
        out["pooled" if b < 0 else f"band_{b}"] = list(
            scoring.block_interval(values=diff, blocks=blocks[sel])
        )
    return out


def pchip_verdicts(*, contrast: dict[str, list[float]]) -> dict[str, str]:
    """Return "no worse" or "worse" for the pooled and each band's WS-minus-WL interval.

    "PCHIP is no worse than linear" holds when the upper end of the 95% interval of the paired
    quantile-score difference (arm WS minus arm WL) is at most `PCHIP_NO_WORSE_POINTS`.
    """
    return {
        name: "no worse" if interval[2] <= PCHIP_NO_WORSE_POINTS else "worse"
        for name, interval in contrast.items()
    }


def held_out() -> None:
    """Score the held-out block once and write `held_out_report.json`."""
    out = paths.DATA_DIR / "held_out_report.json"
    if out.exists():
        msg = f"{out} exists; the held-out block is scored once"
        raise FileExistsError(msg)
    choice = json.loads((paths.DATA_DIR / "k_choice.json").read_text())
    sites_frame = wind_sites().sort("site")
    frame = data.load_cases(sites=sites_frame, folder=paths.features_dir(inputs="WS"))
    frame_wl = data.load_cases(sites=sites_frame, folder=paths.features_dir(inputs="WC"))
    leakage = leakage_checks(frames={"WS": frame, "WC": frame_wl}, sites_frame=sites_frame)
    gates_passed = (
        (paths.DATA_DIR / "readout_gate.json").exists()
        and (paths.fit_dir(arm="WS") / "refit=2026-06-01_seed=100.parquet").exists()
        and all(entry["ok"] for entry in leakage.values())
    )
    k = float(choice["k"])
    rows, forecasts = collect(k=k)
    labels = farm_labels(sites_frame=sites_frame)
    blocks = scoring.week_blocks(
        valid_days=(rows["valid_time"].dt.epoch("d")).to_numpy().astype(np.int64)
    )
    bands = rows["band"].to_numpy()
    actual = rows["actual"].to_numpy()
    condition = forecasts["widened"][:, scoring.Q50]
    report: dict[str, Any] = {
        "k": k,
        "gates_passed": gates_passed,
        "leakage_checks": {"checks": list(LEAKAGE_CHECKS), "found": leakage},
        "high_output_forecast_condition": (
            "half-hours whose median in the widened network is at least 50% of new_mw, the same "
            "rows for every arm"
        ),
        "arms": {},
    }
    for name, forecast in forecasts.items():
        base = ~np.isnan(forecast).any(axis=1)
        arm: dict[str, Any] = {"pooled": summarise(rows=rows, forecast=forecast, select=base)}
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
        arm["high_output_observed"] = summarise(
            rows=rows, forecast=forecast, select=base & (actual >= HIGH_OUTPUT)
        )
        arm["high_output_forecast"] = summarise(
            rows=rows, forecast=forecast, select=base & (condition >= HIGH_OUTPUT)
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
        report["arms"][name] = arm
    widened = report["arms"]["widened"]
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
        for w, c in zip(widened["by_band"], report["arms"]["climatology"]["by_band"], strict=True)
    )
    gap = (
        widened["pooled"]["quantile_score"]
        - report["arms"]["unwidened"]["pooled"]["quantile_score"]
    )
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
    contrast = paired_contrast(
        rows=rows, first=forecasts["unwidened"], second=forecasts["wl"], blocks=blocks
    )
    report["interpolation_contrast_ws_minus_wl"] = contrast
    report["pchip_no_worse_than_linear"] = {
        "rule": (
            "the upper end of the 95% week-block interval of the paired quantile-score "
            f"difference, WS minus WL, is at most +{PCHIP_NO_WORSE_POINTS} points of capacity"
        ),
        "verdict": pchip_verdicts(contrast=contrast),
    }
    report["widened_minus_previous_on_shared_refits"] = paired_contrast(
        rows=rows, first=forecasts["widened"], second=forecasts["previous"], blocks=blocks
    )
    out.write_text(json.dumps(report, indent=2, default=float))
    print(f"verdict: {report['verdict']}", flush=True)
    for name, text in report["pchip_no_worse_than_linear"]["verdict"].items():
        point, low, high = contrast[name]
        print(
            f"PCHIP versus linear, {name}: WS minus WL {point:+.4f} [{low:+.4f}, {high:+.4f}] "
            f"points of capacity: PCHIP is {text} than linear",
            flush=True,
        )
    scored = paths.DATA_DIR / "scored"
    scored.mkdir(parents=True, exist_ok=True)
    rows.write_parquet(scored / "rows.parquet")
    for name, forecast in forecasts.items():
        np.save(scored / f"{name}.npy", forecast)
