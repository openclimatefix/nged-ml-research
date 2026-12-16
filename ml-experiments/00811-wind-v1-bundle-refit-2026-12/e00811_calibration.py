# ruff: noqa: E402
"""Choose the widening constant k on the development block, then score the held-out block once.

- `--stage readout-gate`: reads experiment 784's stored arm R network (refit 2026-06-01, seed 100)
  at k = 1 and cap 1.0 and compares the seven delivery levels that the 11 stored levels share with
  the stored table, to 1e-4 MW. The gate runs before k is chosen.
- `--stage choose-k`: reads the eight development refits' 20-seed means at every k on the grid and
  writes `k_choice.json` with the smallest k that reaches the plan's targets.
- `--stage held-out`: reads `k_choice.json` and scores the five held-out refits once: the
  unwidened and widened networks, the climatology, the previous candidate (experiment 745's arm
  WS20 at k = 1, refits 2026-07-01 to 2026-10-01), arm WL, and cap 1.0 as a diagnostic.

```bash
PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00745-<slug>:ml-experiments/00785-<slug> \
    OMP_NUM_THREADS=1 .venv/bin/python ml-experiments/00811-*/e00811_calibration.py \
    --stage choose-k
```
"""

import argparse
import json
import os
from datetime import datetime
from pathlib import Path
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00811_climatology as climatology
import e00811_common as paths
import e00811_data as data
import e00811_readout as readout
import e00811_scoring as scoring
import numpy as np
import polars as pl
from studies.pv_dataset import wind_sites

paths.require_attributes(required={common: ("QUANTILES", "LEVELS")})

READOUT_TOLERANCE_MW: Final[float] = 1e-4
"""The read-out gate's tolerance, equal to the refit gate's.

Experiment 784's tables were made on the GPU and the read-out runs on the CPU, so a float32 forward
pass can differ in the last bits. 1e-4 MW is 0.1 kW, far below any forecast error. A difference
above 1e-4 MW fails the gate, and the worker stops and asks the manager.
"""
GATE_SEED: Final[int] = 100
SHARED_LEVELS: Final[tuple[float, ...]] = tuple(
    level for level in common.LEVELS if level in paths.LEVELS
)
"""The delivery levels among the 11 levels of experiment 666."""


def state_path(*, arm: str, refit: datetime, seed: int, previous: bool = False) -> Path:
    """Return the stored network of an arm, refit, and seed.

    Experiment 784's stored arm R networks (seeds 100 to 104 at the development refits) are the
    development block's arm WS for those seeds, and the path is explicit: this experiment's own gate
    fit of the same refit and seed never replaces them.

    Args:
        arm: The arm, `WS` or `WL`.
        refit: The refit time.
        seed: The seed.
        previous: Whether to return experiment 745's network of the previous refit instead.

    Returns:
        The path of the stored network file.

    Raises:
        FileNotFoundError: If a required stored network is missing.
    """
    if previous:
        path = paths.EXP745_DIR / "models" / "WS20" / f"wind_S_WS20_{refit:%Y-%m-%d}_seed{seed}.pt"
    elif arm == "WS" and refit in paths.DEV_REFITS and seed in paths.DEV_STORED_SEEDS:
        path = paths.EXP784_DIR / "models" / "R" / f"wind_S_R_{refit:%Y-%m-%d}_seed{seed}.pt"
    else:
        path = paths.model_dir(arm=arm) / f"wind_S_{arm}_{refit:%Y-%m-%d}_seed{seed}.pt"
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def refit_rows(
    *, frame: pl.DataFrame, sites: pl.DataFrame, refit: datetime, end: datetime, dev: bool
) -> tuple[pl.DataFrame, dict[str, dict[str, float]]]:
    """Return a refit's scored rows: the target cases with readings, in lead 12 to 347.5 h.

    Args:
        frame: The output of `e00811_data.load_cases`.
        sites: The wind farms.
        refit: The refit time.
        end: The last valid time scored (inclusive for the held-out block).
        dev: Whether valid times must be before 2026-07-01, the development end.

    Returns:
        The rows with `site`, `valid_time`, `power`, `lead_run_hours`, and `band`, and the
        capacities.
    """
    _, target, cap = data.refit_frames(frame=frame, sites=sites, refit=refit, max_valid=None)
    rows = target.with_columns(
        lead_run_hours=pl.col("lead_hours") + paths.RUN_START_BEFORE_STAMP.total_seconds() / 3600.0
    ).filter(pl.col("power").is_not_null())
    rows = (
        rows.filter(pl.col("valid_time") < end) if dev else rows.filter(pl.col("valid_time") <= end)
    )
    band = scoring.band_of(lead_hours=rows["lead_run_hours"].to_numpy())
    return rows.with_columns(band=pl.Series(band)).filter(pl.col("band") >= 0), cap


def load_states(
    *, arm: str, refit: datetime, seeds: tuple[int, ...], previous: bool = False
) -> list[readout.SavedState]:
    """Return the stored networks of an arm at a refit, one per seed."""
    return [
        readout.load_state(path=state_path(arm=arm, refit=refit, seed=s, previous=previous))
        for s in seeds
    ]


def forecast_rows(
    *,
    rows: pl.DataFrame,
    cap: dict[str, dict[str, float]],
    states: list[readout.SavedState],
    k: float,
    cap_multiple: float,
    sites: list[str],
) -> np.ndarray:
    """Return the seed-mean quantiles of `rows` as fractions of each farm's `new_mw`."""
    del cap
    x = readout.design(frame=rows, sites=sites)
    return readout.forecast(states=states, x=x, levels=paths.LEVELS, k=k, cap=cap_multiple)


def readout_gate() -> float:
    """Return the largest MW difference from experiment 784's stored table; raise above 1e-4."""
    refit = paths.DEV_REFITS[-1]
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    frame = data.load_cases(sites=sites_frame, folder=paths.features_dir(inputs="WS"))
    _, target, cap = data.refit_frames(frame=frame, sites=sites_frame, refit=refit)
    stored = pl.read_parquet(
        paths.EXP784_DIR / "fits" / "R" / f"refit={refit:%Y-%m-%d}_seed=100.parquet"
    )
    saved = readout.load_state(path=state_path(arm="WS", refit=refit, seed=GATE_SEED))
    x = readout.design(frame=target, sites=sites)
    offsets = readout.offsets(saved=saved, x=x, levels=SHARED_LEVELS, k=1.0)
    fractions = readout.clamp_and_sort(quantiles=saved["constant"] + offsets, cap=1.0)
    new_mw = (
        target["site"]
        .replace_strict({f: cap[f]["new_mw"] for f in sites}, return_dtype=pl.Float64)
        .to_numpy()
    )
    mine = target.select("time_series_id", "power_fcst_init_time", "valid_time")
    worst = 0.0
    names = dict(zip(common.LEVELS, common.QUANTILES, strict=True))
    for column, level in enumerate(SHARED_LEVELS):
        table = mine.with_columns(mine_mw=pl.Series(fractions[:, column] * new_mw)).join(
            stored.select("time_series_id", "power_fcst_init_time", "valid_time", names[level]),
            on=["time_series_id", "power_fcst_init_time", "valid_time"],
            how="inner",
        )
        if table.height != stored.height:
            msg = f"level {level}: {table.height} of {stored.height} stored rows matched"
            raise AssertionError(msg)
        worst = max(
            worst,
            float(table.select((pl.col("mine_mw") - pl.col(names[level])).abs().max()).item()),
        )
    if worst > READOUT_TOLERANCE_MW:
        msg = f"the read-out gate failed: largest difference {worst:.2e} MW"
        raise AssertionError(msg)
    return worst


def new_mw_of(*, rows: pl.DataFrame, cap: dict[str, dict[str, float]]) -> np.ndarray:
    """Return each row's farm capacity scale `new_mw`."""
    return (
        rows["site"]
        .replace_strict({f: c["new_mw"] for f, c in cap.items()}, return_dtype=pl.Float64)
        .to_numpy()
    )


def choose_k() -> dict[str, object]:
    """Read the development refits at every k, and return the choice and the table behind it."""
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    frame = data.load_cases(sites=sites_frame, folder=paths.features_dir(inputs="WS"))
    counts = {k: np.zeros(5) for k in paths.K_GRID}
    for refit in paths.DEV_REFITS:
        rows, cap = refit_rows(
            frame=frame, sites=sites_frame, refit=refit, end=paths.DEV_END, dev=True
        )
        states = load_states(arm="WS", refit=refit, seeds=paths.SEEDS)
        actual = rows["power"].to_numpy() / new_mw_of(rows=rows, cap=cap)
        for k in paths.K_GRID:
            fcst = forecast_rows(
                rows=rows, cap=cap, states=states, k=k, cap_multiple=paths.CAP, sites=sites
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
        print(
            f"development refit {refit:%Y-%m-%d}: {rows.height:,} rows read at "
            f"{len(paths.K_GRID)} values of k",
            flush=True,
        )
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
    chosen = scoring.choose_k(by_k=by_k)
    for k, m in by_k.items():
        print(
            f"k {k:.2f}: inside {m.inside:.2%}, below q05 {m.below_q05:.2%}, "
            f"above q95 {m.above_q95:.2%}, above q99 {m.above_q99:.2%}",
            flush=True,
        )
    if chosen is None:
        msg = (
            "no k on the grid reaches 91.5% inside the band and at most 0.8% above q99; "
            "stop and ask the manager"
        )
        raise RuntimeError(msg)
    return {
        "k": chosen,
        "development": {f"{k:.2f}": vars(m) for k, m in by_k.items()},
        "targets": {
            "inside_at_least": paths.K_TARGET_COVERAGE,
            "above_q99_at_most": paths.K_TARGET_ABOVE_Q99,
        },
        "basis": (
            "20-seed mean, cap 1.025, development refits 2025-11-01 to 2026-06-01, "
            "valid times before 2026-07-01"
        ),
    }


def smoke() -> None:
    """Score one development month from smoke fits: the whole scoring path on validation rows.

    Reads `E00811_DATA_DIR` smoke fits (arm WS, the seeds found there, and arm WL) of one
    development refit, reads them at three values of k, and runs the metrics, the climatology, the
    bootstrap, the verdict map, and the WS-minus-WL contrast with its "no worse" verdicts. It never
    reads a held-out month, and raises if the refit is one.
    """
    import e00811_report as report

    if "E00811_DATA_DIR" not in os.environ:
        msg = "the smoke stage needs E00811_DATA_DIR set"
        raise RuntimeError(msg)
    refit = paths.DEV_REFITS[4]
    if refit in paths.HELD_OUT_REFITS:
        msg = "the smoke refit is a held-out month"
        raise AssertionError(msg)
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    frame = data.load_cases(sites=sites_frame, folder=paths.features_dir(inputs="WS"))
    frame_wl = data.load_cases(sites=sites_frame, folder=paths.features_dir(inputs="WC"))
    rows, cap = refit_rows(frame=frame, sites=sites_frame, refit=refit, end=paths.DEV_END, dev=True)
    rows_wl, _ = refit_rows(
        frame=frame_wl, sites=sites_frame, refit=refit, end=paths.DEV_END, dev=True
    )
    keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
    if not rows.select(keys).equals(rows_wl.select(keys)):
        msg = "the smoke rows of arms WS and WL differ"
        raise AssertionError(msg)
    seeds = tuple(
        sorted(
            int(p.stem.split("seed")[1])
            for p in paths.model_dir(arm="WS").glob(f"wind_S_WS_{refit:%Y-%m-%d}_seed*.pt")
        )
    )
    if not seeds:
        msg = "no smoke fit found; run e00811_fit.py --phase dev with the smoke settings first"
        raise FileNotFoundError(msg)
    states = load_states(arm="WS", refit=refit, seeds=seeds)
    actual = rows["power"].to_numpy() / new_mw_of(rows=rows, cap=cap)
    clim = np.full((rows.height, len(paths.LEVELS)), np.nan)
    for row in sites_frame.iter_rows(named=True):
        mask = (rows["site"] == row["site"]).to_numpy()
        table = climatology.farm_table(time_series_id=row["time_series_id"], refit=refit)
        clim[mask] = climatology.fractions(
            frame=rows.filter(pl.Series(mask)), table=table, new_mw=cap[row["site"]]["new_mw"]
        )
    blocks = scoring.week_blocks(
        valid_days=rows["valid_time"].dt.epoch("d").to_numpy().astype(np.int64)
    )
    scored = rows.select("band").with_columns(actual=pl.Series(actual))
    forecasts = {}
    for k in (1.0, 1.2, 1.5):
        fcst = forecast_rows(
            rows=rows, cap=cap, states=states, k=k, cap_multiple=paths.CAP, sites=sites
        )
        forecasts[k] = fcst
        summary = report.summarise(
            rows=scored, forecast=fcst, select=np.ones(rows.height, dtype=bool)
        )
        _, low, high = scoring.block_interval(
            values=scoring.pinball(actual=actual, forecast=fcst), blocks=blocks
        )
        print(
            f"smoke k {k:.2f}: {summary['rows']:,} rows, inside {summary['inside']:.1%}, "
            f"above q99 {summary['above_q99']:.2%}, score {summary['quantile_score']:.3f} "
            f"[{low:.3f}, {high:.3f}]; climatology score "
            f"{scoring.pinball(actual=actual, forecast=clim).mean():.3f}",
            flush=True,
        )
        if not (np.diff(fcst, axis=1) >= 0).all() or not np.isfinite(fcst).all():
            msg = "a smoke forecast is unsorted or not finite"
            raise AssertionError(msg)
    band_ids = rows["band"].to_numpy()
    band_inside = [
        scoring.misses(actual=actual[band_ids == b], forecast=forecasts[1.2][band_ids == b]).inside
        for b in range(4)
    ]
    pooled = scoring.misses(actual=actual, forecast=forecasts[1.2])
    print(
        "smoke verdict map (a path test only: the gates and criteria are stand-ins):",
        scoring.verdict(
            pooled=pooled,
            band_inside=band_inside,
            beats_climatology_every_band=True,
            score_gap_within_limit=True,
            gates_passed=True,
        ),
        flush=True,
    )
    wl_states = load_states(arm="WL", refit=refit, seeds=paths.WL_SEEDS[:1])
    wl = forecast_rows(
        rows=rows_wl, cap=cap, states=wl_states, k=1.0, cap_multiple=paths.CAP, sites=sites
    )
    contrast = report.paired_contrast(rows=scored, first=forecasts[1.0], second=wl, blocks=blocks)
    print("smoke WS minus WL:", contrast, report.pchip_verdicts(contrast=contrast), flush=True)
    print(f"smoke bands: {np.bincount(rows['band'].to_numpy(), minlength=4).tolist()}", flush=True)


def main() -> None:
    """Run the chosen stage."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=("readout-gate", "choose-k", "held-out", "smoke"), required=True
    )
    args = parser.parse_args()
    paths.DATA_DIR.mkdir(parents=True, exist_ok=True)
    if args.stage == "readout-gate":
        worst = readout_gate()
        (paths.DATA_DIR / "readout_gate.json").write_text(
            json.dumps({"largest_difference_mw": worst})
        )
        print(f"read-out gate passed: largest difference {worst:.2e} MW", flush=True)
    elif args.stage == "smoke":
        smoke()
    elif args.stage == "choose-k":
        if not (paths.DATA_DIR / "readout_gate.json").exists():
            msg = "run --stage readout-gate first"
            raise FileNotFoundError(msg)
        out = paths.DATA_DIR / "k_choice.json"
        if out.exists():
            msg = f"{out} exists; k is chosen once"
            raise FileExistsError(msg)
        choice = choose_k()
        out.write_text(json.dumps(choice, indent=2))
        print(f"chosen k = {choice['k']}", flush=True)
    else:
        import e00811_report as report

        report.held_out()


if __name__ == "__main__":
    paths.guarded_main(main)
