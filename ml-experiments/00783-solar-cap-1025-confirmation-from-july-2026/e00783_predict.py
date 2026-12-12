# ruff: noqa: E402
"""Write arm R0 (cap 1.0) and arm PB (cap 1.025) from experiment 745's stored PM30 networks.

For each refit and seed the script loads the stored network, predicts the block's daylight rows
twice with experiment 775's `predict_capped` (the cap `CAPS[arm]` times `capacity_before` on every
row), and writes both tables in MW. `capacity_before` is the `new_mw` column of experiment 745's
stored table of the same refit and seed. R0 is checked against that stored table: the keys must be
equal and every quantile must agree to 1e-4 of `capacity_before`.

    PYTHONPATH=<618, 666, 742, 745, 775, and 783 folders> \
        systemd-run --user --scope -p MemoryMax=8G -p MemorySwapMax=0 \
        .venv/bin/python ml-experiments/00783-*/e00783_predict.py [--seeds 100] [--sites a b]
"""

import argparse
import json
import os
from datetime import datetime

os.environ["CUDA_VISIBLE_DEVICES"] = ""
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_network as network
import e00666_solar_fit as old_fit
import e00745_common as e745_paths  # ty: ignore[import-not-found]
import e00775_common as e775_paths  # ty: ignore[import-not-found]  # 775 is not in extra-paths
import e00775_predict as e775_predict  # ty: ignore[import-not-found]  # 775 is not in extra-paths
import e00783_common as paths
import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]
from studies.pv_dataset import pv_sites

e745_paths.require_attributes(
    required={
        e775_predict: ("predict_capped", "target_rows"),
        e775_paths: ("FILES", "QUANTILES"),
        old_fit: ("COLUMNS",),
    }
)
KEYS = ["series", "init_time", "time"]


def run_one(*, refit: datetime, seed: int, sites: tuple[str, ...]) -> dict[str, float]:
    """Write both arms for one refit and seed and return the reproduction error of R0."""
    spec = e775_paths.FILES["PM30"]
    first, last = paths.origin_window(refit=refit)
    rows = e775_predict.target_rows(
        file="PM30", refit=refit, sites=sites, first=first, last=last
    ).filter(pl.col("time") < paths.VALID_END)
    stored = (
        pl.scan_parquet(spec.fit_dir / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet")
        .filter(
            pl.col("series").is_in(list(sites))
            & (pl.col("init_time") >= first)
            & (pl.col("init_time") < last)
            & (pl.col("time") < paths.VALID_END)
        )
        .sort(KEYS)
        .collect()
    )
    if not rows.select(KEYS).equals(stored.select(KEYS)):
        msg = f"refit {refit:%Y-%m-%d} seed {seed}: input rows differ from the stored table's rows"
        raise AssertionError(msg)
    payload = torch.load(spec.model_path(refit, seed), map_location="cpu", weights_only=True)
    model = network.MixtureHead(len(old_fit.COLUMNS))
    model.load_state_dict(payload["state"])
    model.eval()
    norm = {"mean": np.asarray(payload["mean"]), "std": np.asarray(payload["std"])}
    x = rows.select(list(old_fit.COLUMNS)).to_numpy().astype(np.float64)
    mu = rows["pl_mean"].to_numpy().astype(np.float64)
    new_mw = stored["new_mw"].to_numpy()
    errors = {}
    for arm, cap in paths.CAPS.items():
        fraction = e775_predict.predict_capped(
            model=model, x=x, mu=mu, norm=norm, ceiling=np.full(len(x), cap)
        )
        table = stored.select(*KEYS, "time_series_id", "new_mw").with_columns(
            refit=pl.lit(refit),
            seed=pl.lit(seed, dtype=pl.Int32),
            **{q: pl.Series(fraction[:, i] * new_mw) for i, q in enumerate(e775_paths.QUANTILES)},
        )
        if arm == "R0":
            diff = np.abs(
                table.select(list(e775_paths.QUANTILES)).to_numpy()
                - stored.select(list(e775_paths.QUANTILES)).to_numpy()
            )
            errors[arm] = float((diff / new_mw[:, None]).max())
            if errors[arm] > paths.REPRODUCTION_TOLERANCE:
                msg = f"R0 refit {refit:%Y-%m-%d} seed {seed}: reproduction error {errors[arm]:.2e}"
                raise AssertionError(msg)
        paths.write_parquet(path=paths.table_path(arm=arm, refit=refit, seed=seed), frame=table)
    return errors


def main() -> None:
    """Write both arms for every refit and seed."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(paths.SEEDS))
    parser.add_argument("--sites", nargs="+", default=None)
    args = parser.parse_args()
    sites = pv_sites()["site"].to_list() if args.sites is None else args.sites
    worst = 0.0
    for refit in paths.REFITS:
        for seed in args.seeds:
            worst = max(worst, run_one(refit=refit, seed=seed, sites=tuple(sorted(sites)))["R0"])
            print(
                f"refit {refit:%Y-%m-%d} seed {seed}: worst R0 error so far {worst:.2e}", flush=True
            )
    print(f"largest R0 reproduction error: {worst:.3e} of capacity_before")
    check = paths.DATA_DIR / "checks" / "reproduction.json"
    check.parent.mkdir(parents=True, exist_ok=True)
    check.write_text(
        json.dumps({"worst": worst, "tolerance": paths.REPRODUCTION_TOLERANCE, "seeds": args.seeds})
    )


if __name__ == "__main__":
    paths.guarded_main(main)
