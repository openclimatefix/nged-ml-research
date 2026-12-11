# ruff: noqa: E402
"""Score experiment 785's solar fits with the quantile cap at 1.0 and at 1.025, on the CPU.

The quantile cap bounds each quantile of the network's output, a fraction of the refit's capacity
scale `new_mw` (the 99.9th percentile of cleaned power over the 730 days before the refit). The
stored fit tables use a cap of 1.0. This script reloads each seed's stored network state, predicts
the same rows with experiment 775's `predict_capped` at a cap of 1.0 and at a cap of 1.025, checks
that the cap of 1.0 reproduces the stored table to 1e-5 of the scale, and scores both on the
daylight half-hours with observed power. A served forecast is the mean over the seeds of each
seed's sorted quantiles, sorted again. The metrics are in points of the scale: the mean pinball
loss over the 11 quantile levels (the CRPS, as in `e00785_repro_score.py`), the mean absolute error
of the median, and the share of scored rows whose observed power is above q99 and above q95
(nominally 1% and 5%).

    PYTHONPATH=<666, 742, 743, 745, 775, and 785 folders> uv run --no-sync python \
        e00785_cap_scores.py --set release
"""

import argparse
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

os.environ["CUDA_VISIBLE_DEVICES"] = ""  # the prediction runs on the CPU, before any network import
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_network as network
import e00666_solar_fit as old_fit
import e00775_predict as predict  # ty: ignore[import-not-found]
import numpy as np
import polars as pl
import torch
from studies.pv_dataset import pv_sites
from studies.sources import ML_EXPERIMENTS_DATA_DIR

EXPERIMENT_DIR: Final[Path] = ML_EXPERIMENTS_DATA_DIR / "00785-solar-release-refit-2026-12"
RUN_DIR: Final[Path] = EXPERIMENT_DIR / "runs" / f"torch-{os.environ['E00785_TORCH']}"
OLD_DIR: Final[Path] = (
    ML_EXPERIMENTS_DATA_DIR / "00745-ens-interpolation-fast-path-for-shipping-models"
)
SEEDS: Final[tuple[int, ...]] = tuple(range(100, 120))
CAPS: Final[tuple[float, ...]] = (1.0, 1.025)
SCORED_BEFORE: Final[datetime] = datetime(2026, 7, 1, tzinfo=UTC)
SETS: Final[dict[str, tuple[Path, str]]] = {
    "release": (RUN_DIR / "release", "2026-12-01"),
    "reproduction": (RUN_DIR / "repro", "2026-05-01"),
}
"""Set name to the data folder that holds its `fits` and `models`, and the refit date."""
LEVELS: Final[np.ndarray] = np.asarray(common.LEVELS, dtype=np.float64)
Q99: Final[int] = common.QUANTILES.index("q99")
Q95: Final[int] = common.QUANTILES.index("q95")


def inputs_for(*, set_name: str, refit: datetime) -> pl.DataFrame:
    """Return every farm's fit rows with the 18 inputs and `actual`, in the fit tables' order."""
    folder, _ = SETS[set_name]
    sites = pv_sites()
    frames = []
    for site in sites["site"].to_list():
        source = folder / "solar_inputs" / "PM" / f"{site}.parquet"
        fit = pl.read_parquet(
            folder / "fits" / "PM30" / f"refit={refit:%Y-%m-%d}_seed={SEEDS[0]}.parquet"
        ).filter(pl.col("series") == site)
        inputs = pl.read_parquet(
            source if source.exists() else OLD_DIR / "solar_inputs" / "PM" / f"{site}.parquet"
        )
        frames.append(
            fit.select("series", "init_time", "time", "new_mw").join(
                inputs.select("series", "init_time", "time", "actual", *old_fit.COLUMNS),
                on=["series", "init_time", "time"],
                how="left",
                validate="1:1",
                maintain_order="left",
            )
        )
    return pl.concat(frames)


def predicted(
    *, set_name: str, refit: datetime, rows: pl.DataFrame, seed: int
) -> dict[float, np.ndarray]:
    """Return the sorted (rows, 11) fractions of one seed at each cap in `CAPS`."""
    folder, _ = SETS[set_name]
    payload = torch.load(
        folder / "models" / "PM30" / f"solar_PLP_PM30_{refit:%Y-%m-%d}_seed{seed}.pt",
        map_location="cpu",
        weights_only=True,
    )
    model = network.MixtureHead(len(old_fit.COLUMNS))
    model.load_state_dict(payload["state"])
    model.eval()
    x = rows.select(list(old_fit.COLUMNS)).to_numpy().astype(np.float64)
    mu = rows["pl_mean"].to_numpy().astype(np.float64)
    norm = {"mean": np.array(payload["mean"]), "std": np.array(payload["std"])}
    return {
        cap: predict.predict_capped(
            model=model, x=x, mu=mu, norm=norm, ceiling=np.full(len(x), cap)
        )
        for cap in CAPS
    }


def metrics(*, served: np.ndarray, actual: np.ndarray) -> dict[str, float]:
    """Return CRPS, MAE of the median, and the exceedance shares, in points of the scale."""
    d = actual[:, None] - served
    crps = 100.0 * np.maximum(LEVELS * d, (LEVELS - 1.0) * d).mean(axis=1)
    return {
        "crps": float(crps.mean()),
        "mae_median": float(100.0 * np.abs(d[:, 5]).mean()),
        "share_above_q99": float((actual > served[:, Q99]).mean()),
        "share_above_q95": float((actual > served[:, Q95]).mean()),
    }


def main() -> None:
    """Print and store the cap scores of one set of fits."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--set", choices=tuple(SETS), required=True)
    args = parser.parse_args()
    folder, refit_text = SETS[args.set]
    refit = datetime.fromisoformat(refit_text).replace(tzinfo=UTC)
    rows = inputs_for(set_name=args.set, refit=refit)
    capacity = pv_sites().select("site", "effective_capacity_mw")
    rows = rows.join(capacity, left_on="series", right_on="site", how="left", maintain_order="left")
    cubes: dict[float, list[np.ndarray]] = {cap: [] for cap in CAPS}
    for seed in SEEDS:
        stored = (
            pl.concat(
                [
                    pl.read_parquet(
                        folder / "fits" / "PM30" / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"
                    ).filter(pl.col("series") == s)
                    for s in pv_sites()["site"].to_list()
                ]
            )
            .select(common.QUANTILES)
            .to_numpy()
            / rows["new_mw"].to_numpy()[:, None]
        )
        for cap, fraction in predicted(
            set_name=args.set, refit=refit, rows=rows, seed=seed
        ).items():
            cubes[cap].append(fraction)
            if cap == 1.0 and np.abs(fraction - stored).max() > 1e-5:
                worst = np.abs(fraction - stored).max()
                msg = f"seed {seed}: the cap of 1.0 differs from the stored table by {worst:.2e}"
                raise AssertionError(msg)
    scored_until = SCORED_BEFORE if args.set == "reproduction" else datetime(2100, 1, 1, tzinfo=UTC)
    observed = (
        (rows["actual"].is_finite() & (rows["time"] < scored_until))
        .fill_null(value=False)
        .to_numpy()
    )
    actual = (
        rows["actual"].to_numpy()
        * rows["effective_capacity_mw"].to_numpy()
        / rows["new_mw"].to_numpy()
    )[observed]
    result: dict[str, object] = {"set": args.set, "scored_rows": int(observed.sum())}
    for cap in CAPS:
        served = np.sort(np.stack(cubes[cap]), axis=2).mean(axis=0)[observed]
        result[f"cap_{cap}"] = metrics(served=served, actual=actual)
    print(json.dumps(result, indent=2), flush=True)
    target = folder / f"cap_scores_{args.set}.json"
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(result, indent=2))
    tmp.rename(target)


if __name__ == "__main__":
    main()
