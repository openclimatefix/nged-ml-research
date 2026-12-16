# ruff: noqa: E402
"""Choose arm Z's widening constant on the development refits, then score the held-out block once.

- `--stage gates`: the read-out gate (experiment 784's stored arm Z network, refit 2026-06-01,
  seed 100, read at k = 1 and cap 1.0, against its stored table to 1e-4 MW) and the leakage checks
  of every arm Z refit. The refit gate is `e00816_fit.py --phase gate`.
- `--stage choose-k`: reads the eight development refits' 20-seed means of arm Z at every k on
  experiment 811's grid and writes `k_choice_z.json` with the smallest k that reaches 91.5% of
  readings clipped at 0 inside the band and at most 0.8% above q99. Written once.
- `--stage held-out`: scores the five held-out refits once, for arm R (experiment 811's networks)
  at k = 1.00 and 1.20, and for arm Z at k = 1.00, 1.20, and its own k, against three targets:
  RAW (the reading over `new_mw`, unclipped), CLIPPED (RAW clipped at 0, experiment 811's verdict
  target), and CLEANED-ZERO (experiment 784's target: flagged half-hours at or below the farm's
  idle-band 95% value set to 0, `outage_suspected` half-hours dropped). Writes
  `held_out_report.json`, the rows, and the forecasts.
- `--stage smoke`: scores one development refit from smoke fits, validation rows only.
"""

import argparse
import json
import os
from datetime import datetime
from typing import Any, Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00784_score as score784  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00811_calibration as calibration  # ty: ignore[import-not-found]
import e00811_common as common_811  # ty: ignore[import-not-found]
import e00811_data as data  # ty: ignore[import-not-found]
import e00811_readout as readout  # ty: ignore[import-not-found]
import e00811_report as report_811  # ty: ignore[import-not-found]
import e00811_scoring as scoring  # ty: ignore[import-not-found]
import e00816_common as paths
import numpy as np
import polars as pl
from studies.pv_dataset import wind_sites

TARGETS: Final[tuple[str, ...]] = ("raw", "clipped", "cleaned_zero")
N_RESAMPLES: Final[int] = 2000


def load_states_z(*, refit: datetime, seeds: tuple[int, ...]) -> list[readout.SavedState]:
    """Return arm Z's stored networks at a refit, one per seed."""
    return [readout.load_state(path=paths.state_path(refit=refit, seed=s)) for s in seeds]


def load_states(*, arm: str, refit: datetime, seeds: tuple[int, ...]) -> list[readout.SavedState]:
    """Return arm R's (experiment 811's) or arm Z's networks at a refit."""
    if arm == "Z":
        return load_states_z(refit=refit, seeds=seeds)
    return calibration.load_states(arm="WS", refit=refit, seeds=seeds)


def forecast(
    *,
    arm: str,
    rows: pl.DataFrame,
    refit: datetime,
    sites: list[str],
    k: float,
    seeds: tuple[int, ...],
) -> np.ndarray:
    """Return an arm's seed-mean quantile fractions of `new_mw` for `rows`, at widening `k`."""
    return calibration.forecast_rows(
        rows=rows,
        cap={},
        states=load_states(arm=arm, refit=refit, seeds=seeds),
        k=k,
        cap_multiple=common_811.CAP,
        sites=sites,
    )


def readout_gate() -> float:
    """Read experiment 784's stored arm Z network at k = 1; raise above 1e-4 MW from its table."""
    refit = paths.GATE_REFIT
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    frame = data.load_cases(sites=sites_frame, folder=common_811.features_dir(inputs="WS"))
    _, target, cap = data.refit_frames(frame=frame, sites=sites_frame, refit=refit)
    stored = pl.read_parquet(
        paths.EXP784_DIR / "fits" / "Z" / f"refit={refit:%Y-%m-%d}_seed=100.parquet"
    )
    saved = readout.load_state(path=paths.state_path(refit=refit, seed=100))
    x = readout.design(frame=target, sites=sites)
    fractions = readout.clamp_and_sort(
        quantiles=saved["constant"]
        + readout.offsets(saved=saved, x=x, levels=calibration.SHARED_LEVELS, k=1.0),
        cap=1.0,
    )
    new_mw = calibration.new_mw_of(rows=target, cap=cap)
    names = dict(zip(calibration.common.LEVELS, calibration.common.QUANTILES, strict=True))
    keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
    worst = 0.0
    for column, level in enumerate(calibration.SHARED_LEVELS):
        table = target.select(*keys).with_columns(mine_mw=pl.Series(fractions[:, column] * new_mw))
        table = table.join(stored.select(*keys, names[level]), on=keys, how="inner")
        if table.height != stored.height:
            msg = f"level {level}: {table.height} of {stored.height} stored rows matched"
            raise AssertionError(msg)
        worst = max(
            worst,
            float(table.select((pl.col("mine_mw") - pl.col(names[level])).abs().max()).item()),
        )
    if worst > calibration.READOUT_TOLERANCE_MW:
        msg = f"the read-out gate failed: largest difference {worst:.2e} MW"
        raise AssertionError(msg)
    return worst


def leakage() -> dict[str, dict[str, object]]:
    """Return, per refit, the latest training dates and the last flag of arm Z's as-of mask."""
    sites_frame = wind_sites().sort("site")
    frame = data.load_cases(sites=sites_frame, folder=common_811.features_dir(inputs="WS"))
    found: dict[str, dict[str, object]] = {}
    for refit in (*paths.DEV_REFITS, *paths.HELD_OUT_REFITS):
        train, _, _ = data.refit_frames(frame=frame, sites=sites_frame, refit=refit)
        last_valid = train.select(pl.col("valid_time").max()).item()
        last_stamp = train.select(pl.col("power_fcst_init_time").max()).item()
        last_flag = pl.read_parquet(paths.mask_path(refit=refit))["valid_time"].max()
        found[f"{refit:%Y-%m-%d}"] = {
            "latest_training_valid_time": str(last_valid),
            "latest_training_run_stamp": str(last_stamp),
            "last_mask_flag": str(last_flag),
            "ok": bool(last_valid < refit and last_stamp < refit and last_flag < refit),
        }
    return found


def choose_k_z() -> dict[str, object]:
    """Read arm Z's development refits at every k, and return the choice and the table behind it."""
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    frame = data.load_cases(sites=sites_frame, folder=common_811.features_dir(inputs="WS"))
    counts = {k: np.zeros(5) for k in common_811.K_GRID}
    for refit in paths.DEV_REFITS:
        rows, cap = calibration.refit_rows(
            frame=frame, sites=sites_frame, refit=refit, end=paths.DEV_END, dev=True
        )
        states = load_states_z(refit=refit, seeds=paths.SEEDS)
        actual = rows["power"].to_numpy() / calibration.new_mw_of(rows=rows, cap=cap)
        for k in common_811.K_GRID:
            fcst = calibration.forecast_rows(
                rows=rows,
                cap=cap,
                states=states,
                k=k,
                cap_multiple=common_811.CAP,
                sites=sites,
            )
            m = scoring.misses(actual=actual, forecast=fcst)
            counts[k] += np.array(
                [
                    m.count,
                    m.inside * m.count,
                    m.below_q05 * m.count,
                    m.above_q95 * m.count,
                    m.above_q99 * m.count,
                ]
            )
        print(f"development refit {refit:%Y-%m-%d}: {rows.height:,} rows read", flush=True)
    by_k = {
        k: scoring.Misses(
            inside=c[1] / c[0],
            below_q05=c[2] / c[0],
            above_q95=c[3] / c[0],
            above_q99=c[4] / c[0],
            count=int(c[0]),
        )
        for k, c in counts.items()
    }
    for k, m in by_k.items():
        print(
            f"k {k:.2f}: inside {m.inside:.2%}, below q05 {m.below_q05:.2%}, "
            f"above q95 {m.above_q95:.2%}, above q99 {m.above_q99:.2%}",
            flush=True,
        )
    chosen = scoring.choose_k(by_k=by_k)
    if chosen is None:
        msg = "no k reaches 91.5% inside the band and at most 0.8% above q99; ask the manager"
        raise RuntimeError(msg)
    return {
        "k": chosen,
        "development": {f"{k:.2f}": vars(m) for k, m in by_k.items()},
        "basis": "20-seed mean, cap 1.025, readings clipped at 0, 8 development refits",
    }


def summarise(
    *, actual: np.ndarray, fcst: np.ndarray, select: np.ndarray, clip: bool
) -> dict[str, Any]:
    """Return the shares, quantile score (13 levels), and median error on the selected rows."""
    a, f = actual[select], fcst[select]
    m = scoring.misses(actual=a, forecast=f, clip_actual=clip)
    y = np.maximum(a, 0.0) if clip else a
    return {
        "rows": m.count,
        "inside": m.inside,
        "below_q05": m.below_q05,
        "above_q95": m.above_q95,
        "above_q99": m.above_q99,
        "quantile_score": float(scoring.pinball(actual=y, forecast=f).mean()) if m.count else None,
        "median_mae": float(scoring.median_error(actual=y, forecast=f).mean()) if m.count else None,
    }


def distance_contrast(
    *, inside_r: np.ndarray, inside_z: np.ndarray, blocks: np.ndarray, seed: int = 816
) -> list[float]:
    """Return arm Z's distance of the share inside from 90%, minus arm R's, with a 95% interval.

    Both arms are resampled together, in whole blocks. Negative means arm Z is closer to 90%.
    """
    ids, inverse = np.unique(blocks, return_inverse=True)
    n = np.bincount(inverse).astype(float)
    sums = {
        "r": np.bincount(inverse, weights=inside_r.astype(float)),
        "z": np.bincount(inverse, weights=inside_z.astype(float)),
    }
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(ids), size=(N_RESAMPLES, len(ids)))
    total = n[draws].sum(axis=1)
    share_r = sums["r"][draws].sum(axis=1) / total
    share_z = sums["z"][draws].sum(axis=1) / total
    stat = np.abs(share_z - paths.NOMINAL_INSIDE) - np.abs(share_r - paths.NOMINAL_INSIDE)
    point_r = inside_r.mean()
    point_z = inside_z.mean()
    point = abs(point_z - paths.NOMINAL_INSIDE) - abs(point_r - paths.NOMINAL_INSIDE)
    return [float(point), float(np.percentile(stat, 2.5)), float(np.percentile(stat, 97.5))]


def verdict(*, contrast: list[float], guards_hold: bool, gates_passed: bool) -> str:
    """Return the pre-registered verdict, in the plan's order (contrast in points, not shares)."""
    if not gates_passed:
        return "invalid"
    point, low, high = (100.0 * c for c in contrast)
    limit = paths.PRIMARY_THRESHOLD_POINTS
    if point >= limit and low > 0.0:
        return "refuted"
    if not guards_hold:
        return "not supported"
    if point <= -limit and high < 0.0:
        return "supported"
    if high < 0.0 and point < 0.0:
        return "small gain"
    return "inconclusive"


def m_final_flags(*, rows: pl.DataFrame) -> pl.DataFrame:
    """Return `rows` with `flagged`, `outage`, and `cleaned_mw` from experiment 784's M_final."""
    mask, idle = score784.m_final()
    actuals = score784.actuals(mask=mask, idle=idle).select(
        "time_series_id", "valid_time", "flagged", "outage", "cleaned"
    )
    typed = rows.with_columns(pl.col("time_series_id").cast(pl.Int32))
    joined = typed.join(actuals, on=["time_series_id", "valid_time"], how="left", validate="m:1")
    return joined.with_columns(pl.col("time_series_id").cast(rows["time_series_id"].dtype))


def collect(*, k_z: float, smoke: bool = False) -> tuple[pl.DataFrame, dict[str, np.ndarray]]:
    """Return the scored rows (with the three targets) and each forecast's (rows, 13) fractions."""
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    frame = data.load_cases(sites=sites_frame, folder=common_811.features_dir(inputs="WS"))
    refits = (paths.DEV_REFITS[4],) if smoke else paths.HELD_OUT_REFITS
    pieces: list[pl.DataFrame] = []
    forecasts: dict[str, list[np.ndarray]] = {}
    for refit in refits:
        rows, cap = calibration.refit_rows(
            frame=frame,
            sites=sites_frame,
            refit=refit,
            end=paths.DEV_END if smoke else paths.HELD_OUT_END,
            dev=smoke,
        )
        new_mw = calibration.new_mw_of(rows=rows, cap=cap)
        seeds = (
            tuple(
                sorted(
                    int(p.stem.split("seed")[1])
                    for p in paths.model_dir().glob(f"wind_S_Z_{refit:%Y-%m-%d}_seed*.pt")
                )
            )
            if smoke
            else paths.SEEDS
        )
        out = (
            {
                "R_k1": forecast(
                    arm="R", rows=rows, refit=refit, sites=sites, k=1.0, seeds=common_811.SEEDS
                ),
                "R_k120": forecast(
                    arm="R",
                    rows=rows,
                    refit=refit,
                    sites=sites,
                    k=paths.R_K,
                    seeds=common_811.SEEDS,
                ),
                "Z_k1": forecast(arm="Z", rows=rows, refit=refit, sites=sites, k=1.0, seeds=seeds),
                "Z_k120": forecast(
                    arm="Z", rows=rows, refit=refit, sites=sites, k=paths.R_K, seeds=seeds
                ),
                "Z_kown": forecast(
                    arm="Z", rows=rows, refit=refit, sites=sites, k=k_z, seeds=seeds
                ),
            }
            if not smoke
            else {
                "Z_k1": forecast(arm="Z", rows=rows, refit=refit, sites=sites, k=1.0, seeds=seeds),
                "Z_kown": forecast(
                    arm="Z", rows=rows, refit=refit, sites=sites, k=k_z, seeds=seeds
                ),
            }
        )
        for name, values in out.items():
            forecasts.setdefault(name, []).append(values)
        flagged = m_final_flags(rows=rows)
        pieces.append(
            flagged.select(
                "site",
                "valid_time",
                "band",
                "lead_run_hours",
                "flagged",
                "outage",
                refit=pl.lit(refit),
                month=pl.lit(f"{refit:%Y-%m}"),
                raw=pl.Series(rows["power"].to_numpy() / new_mw),
                cleaned_zero=pl.Series(flagged["cleaned"].to_numpy() / new_mw),
            )
        )
        print(f"refit {refit:%Y-%m-%d}: {rows.height:,} rows scored", flush=True)
    return pl.concat(pieces), {name: np.concatenate(parts) for name, parts in forecasts.items()}


def held_out() -> None:
    """Score the held-out block once and write `held_out_report.json`."""
    out = paths.DATA_DIR / "held_out_report.json"
    if out.exists():
        msg = f"{out} exists; the held-out block is scored once"
        raise FileExistsError(msg)
    k_z = float(json.loads((paths.DATA_DIR / "k_choice_z.json").read_text())["k"])
    gate = json.loads((paths.DATA_DIR / "gates.json").read_text())
    gates_passed = bool(gate["passed"])
    sites_frame = wind_sites().sort("site")
    labels = report_811.farm_labels(sites_frame=sites_frame)
    rows, forecasts = collect(k_z=k_z)
    keep = {"raw": np.ones(rows.height, dtype=bool)}
    outage = rows["outage"].fill_null(value=False).to_numpy()
    keep["clipped"] = keep["raw"]
    keep["cleaned_zero"] = ~outage
    actual_of = {
        "raw": rows["raw"].to_numpy(),
        "clipped": rows["raw"].to_numpy(),
        "cleaned_zero": rows["cleaned_zero"].to_numpy(),
    }
    clip_of = {"raw": False, "clipped": True, "cleaned_zero": False}
    blocks = scoring.week_blocks(
        valid_days=rows["valid_time"].dt.epoch("d").to_numpy().astype(np.int64)
    )
    bands = rows["band"].to_numpy()
    flagged = rows["flagged"].fill_null(value=False).to_numpy()
    slices: dict[str, np.ndarray] = {"pooled": np.ones(rows.height, dtype=bool)}
    for b in range(4):
        slices[f"band_{b}"] = bands == b
    for month in sorted(rows["month"].unique().to_list()):
        slices[f"month_{month}"] = (rows["month"] == month).to_numpy()
    for site, label in labels.items():
        slices[f"farm_{label}"] = (rows["site"] == site).to_numpy()
    slices["flagged"] = flagged
    slices["unflagged"] = ~flagged
    report: dict[str, Any] = {"k_z": k_z, "k_r": paths.R_K, "gates": gate, "forecasts": {}}
    for name, fcst in forecasts.items():
        report["forecasts"][name] = {
            target: {
                label: summarise(
                    actual=actual_of[target],
                    fcst=fcst,
                    select=sel & keep[target],
                    clip=clip_of[target],
                )
                for label, sel in slices.items()
            }
            for target in TARGETS
        }
    raw = actual_of["raw"]
    inside = {
        name: ~((raw < fcst[:, scoring.Q05]) | (raw > fcst[:, scoring.Q95]))
        for name, fcst in forecasts.items()
    }
    contrast = distance_contrast(
        inside_r=inside["R_k120"], inside_z=inside["Z_kown"], blocks=blocks
    )
    report["primary_contrast_distance_from_90_z_minus_r"] = contrast
    clipped = report["forecasts"]["Z_kown"]["clipped"]
    score_gap = (
        report["forecasts"]["Z_kown"]["raw"]["pooled"]["quantile_score"]
        - report["forecasts"]["R_k120"]["raw"]["pooled"]["quantile_score"]
    )
    guards = {
        "above_q99_at_most_1pct": clipped["pooled"]["above_q99"] <= paths.GUARD_ABOVE_Q99,
        "every_band_inside_at_least_88pct": all(
            clipped[f"band_{b}"]["inside"] >= paths.GUARD_BAND_INSIDE for b in range(4)
        ),
        "score_gap_points": score_gap,
        "score_gap_at_most_0_05": score_gap <= paths.GUARD_SCORE_POINTS,
    }
    report["guards"] = guards
    guards_hold = bool(
        guards["above_q99_at_most_1pct"]
        and guards["every_band_inside_at_least_88pct"]
        and guards["score_gap_at_most_0_05"]
    )
    report["verdict"] = verdict(
        contrast=contrast, guards_hold=guards_hold, gates_passed=gates_passed
    )
    out.write_text(json.dumps(report, indent=2, default=float))
    scored = paths.DATA_DIR / "scored"
    scored.mkdir(parents=True, exist_ok=True)
    rows.write_parquet(scored / "rows.parquet")
    for name, values in forecasts.items():
        np.save(scored / f"{name}.npy", values)
    print(f"primary contrast (Z minus R, distance of raw share inside from 90%): {contrast}")
    print(f"guards: {guards}\nverdict: {report['verdict']}", flush=True)


def smoke() -> None:
    """Score one development refit from smoke fits: the whole scoring path, validation rows only."""
    if "E00816_DATA_DIR" not in os.environ:
        msg = "the smoke stage needs E00816_DATA_DIR set"
        raise RuntimeError(msg)
    rows, forecasts = collect(k_z=1.2, smoke=True)
    blocks = scoring.week_blocks(
        valid_days=rows["valid_time"].dt.epoch("d").to_numpy().astype(np.int64)
    )
    raw = rows["raw"].to_numpy()
    inside = {
        n: ~((raw < f[:, scoring.Q05]) | (raw > f[:, scoring.Q95])) for n, f in forecasts.items()
    }
    contrast = distance_contrast(inside_r=inside["Z_k1"], inside_z=inside["Z_kown"], blocks=blocks)
    print("smoke contrast (a path test only):", contrast)
    print("smoke verdict map:", verdict(contrast=contrast, guards_hold=True, gates_passed=True))
    for name, fcst in forecasts.items():
        for target, act, clip in (
            ("raw", rows["raw"].to_numpy(), False),
            ("clipped", rows["raw"].to_numpy(), True),
            ("cleaned_zero", rows["cleaned_zero"].to_numpy(), False),
        ):
            sel = (
                np.ones(rows.height, dtype=bool)
                if target != "cleaned_zero"
                else ~rows["outage"].fill_null(value=False).to_numpy()
            )
            print(name, target, summarise(actual=act, fcst=fcst, select=sel, clip=clip))
        if not (np.diff(fcst, axis=1) >= 0).all() or not np.isfinite(fcst).all():
            msg = "a smoke forecast is unsorted or not finite"
            raise AssertionError(msg)


def main() -> None:
    """Run the chosen stage."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=("gates", "choose-k", "held-out", "smoke"), required=True
    )
    args = parser.parse_args()
    paths.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "gates":
        worst = readout_gate()
        found = leakage()
        passed = all(entry["ok"] for entry in found.values())
        refit_gate = (paths.fit_dir() / "refit=2026-06-01_seed=100.parquet").exists()
        (paths.DATA_DIR / "gates.json").write_text(
            json.dumps(
                {
                    "readout_largest_difference_mw": worst,
                    "refit_gate_fit_exists": refit_gate,
                    "leakage": found,
                    "passed": bool(passed and refit_gate),
                },
                indent=2,
            )
        )
        print(
            f"read-out gate passed ({worst:.2e} MW); leakage ok: {passed}; refit fit: {refit_gate}"
        )
    elif args.stage == "smoke":
        smoke()
    elif args.stage == "choose-k":
        out = paths.DATA_DIR / "k_choice_z.json"
        if out.exists():
            msg = f"{out} exists; k is chosen once"
            raise FileExistsError(msg)
        choice = choose_k_z()
        out.write_text(json.dumps(choice, indent=2))
        print(f"chosen k = {choice['k']}", flush=True)
    else:
        held_out()


if __name__ == "__main__":
    paths.guarded_main(main)
