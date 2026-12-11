"""Check that family N0's fit code reproduces experiment 745's stored fit of arm PM30.

Family N0 at the refit 2025-11-01 with seed 100 uses experiment 745's recipe, so its quantile table
must equal experiment 745's `fits/PM30/refit=2025-11-01_seed=100.parquet` row by row. The check
trains the network twice with this experiment's code (to measure how much two runs of one seed
differ on the GPU) and once compares the first with the stored table. It scores no observed power
and writes nothing to experiment 745's folder; the result goes to `controls.json` in this
experiment's folder (`identity` key).

The check passes when the largest difference between this run and the stored table, as a share of
the refit's capacity, is at most 1e-4, or, when the GPU is not deterministic, when it is at most
twice the largest difference between this experiment's two runs.

    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00742-<slug>:ml-experiments/00745-<slug> \
        .venv/bin/python ml-experiments/00782-*/e00782_identity.py [--epochs 20]
"""

import argparse
import json
import os
from datetime import UTC, datetime
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import e00666_common as common
import e00745_common as p745
import e00745_fitting as fitting
import e00782_common as paths
import e00782_solar_fit as fit
import numpy as np
import polars as pl
import torch
from studies.pv_dataset import pv_sites

SEED: Final[int] = 100
REFIT: Final[datetime] = datetime(2025, 11, 1, tzinfo=UTC)
TOLERANCE: Final[float] = 1e-4
KEYS: Final[list[str]] = ["series", "init_time", "time"]


def largest_gap(*, a: pl.DataFrame, b: pl.DataFrame) -> float:
    """Return the largest quantile difference of two tables as a share of the refit's capacity."""
    both = a.join(b, on=KEYS, suffix="_b", validate="1:1")
    if both.height != a.height or both.height != b.height:
        msg = f"row sets differ: {a.height} and {b.height} rows, {both.height} shared"
        raise ValueError(msg)
    gaps = [
        float(np.max(((both[q] - both[f"{q}_b"]).abs() / both["new_mw"]).to_numpy()))
        for q in common.QUANTILES
    ]
    return max(gaps)


def main() -> None:
    """Run the check and write its result."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=paths.EPOCHS)
    args = parser.parse_args()
    sites = pv_sites()
    frame = fit.load_rows(sites=sites["site"].to_list(), init_to=None)
    train, target, cap, _ = fit.split_rows(frame=frame, refit=REFIT, sites=sites)
    new_mw = target["series"].replace_strict(
        {f: v["new_mw"] for f, v in cap.items()}, return_dtype=pl.Float64
    )
    tables = []
    for _ in range(2):
        quantiles, _, _, _ = fit.train_and_forecast(
            family="N0", train=train, target=target, refit=REFIT, seed=SEED, epochs=args.epochs
        )
        tables.append(
            target.select(KEYS).with_columns(
                new_mw=new_mw,
                **{
                    q: pl.Series(quantiles[:, i] * new_mw.to_numpy())
                    for i, q in enumerate(common.QUANTILES)
                },
            )
        )
    stored_path = p745.fit_dir(arm="PM30") / f"refit={REFIT:%Y-%m-%d}_seed={SEED}.parquet"
    stored_time = datetime.fromtimestamp(stored_path.stat().st_mtime, tz=UTC)
    stored = pl.read_parquet(stored_path)
    stored = stored.filter(pl.col("series").is_in(sites["site"].to_list())).select(
        KEYS, "new_mw", *common.QUANTILES
    )
    to_stored = largest_gap(a=tables[0], b=stored)
    between_runs = largest_gap(a=tables[0], b=tables[1])
    passed = bool(to_stored <= TOLERANCE or to_stored <= 2.0 * between_runs)
    result = {
        "epochs": args.epochs,
        "sites": sites["site"].to_list(),
        "largest_gap_to_experiment_745": to_stored,
        "largest_gap_between_two_runs": between_runs,
        "tolerance": TOLERANCE,
        "torch_version": torch.__version__,
        "stored_fit_modified_utc": f"{stored_time}",
        "host_peak_gb": fitting.peak_host_gb(),
        "passed": passed,
    }
    print(json.dumps(result, indent=2), flush=True)
    paths.DATA_DIR.mkdir(parents=True, exist_ok=True)
    controls = paths.DATA_DIR / "controls.json"
    existing = json.loads(controls.read_text()) if controls.exists() else {}
    controls.write_text(json.dumps(existing | {"identity": result}, indent=2))
    if not passed:
        msg = "fit identity check failed"
        raise AssertionError(msg)


if __name__ == "__main__":
    paths.guarded_main(main)
