# ruff: noqa: E402
"""Write the no-fit arms PA and PB from R2's stored fits, on the CPU.

- **PA** is R2's quantiles times part 1's margin m_r = 1.025, read from R2's tables.
- **PB** is R2's stored networks with the cap raised to m_r `capacity_before`: the mixture's
  quantiles clamped to [0, m_r] by experiment 775's `predict_capped`, times `capacity_before`.

Importing `e00775_predict` hides the GPU from this process, so PB runs on the CPU. Each table
follows the fit layout of `e00777_fit.py`, with `unit_mw` the unit of the quantiles' cap
(m_r `capacity_before`), under `fits/PA` and `fits/PB`.

    PYTHONPATH=<618, 666, 742, 745, 775, and 777 folders> \
        systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
        .venv/bin/python ml-experiments/00777-*/e00777_predict_pb.py [--smoke] [--seeds 100]
"""

import argparse
import os
from pathlib import Path

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00745_common as e745_paths
import e00775_predict as e775_predict
import e00777_common as paths
import e00777_fit as fit
import numpy as np
import polars as pl
import torch
from studies.pv_dataset import pv_sites

e745_paths.require_attributes(required={e775_predict: ("predict_capped",)})


def main() -> None:
    """Write PA and PB for every refit and seed of R2."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(paths.ARM_SEEDS["R2"]))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--sites", nargs="+", default=None)
    args = parser.parse_args()
    if args.smoke != paths.IS_SMOKE:
        parser.error("--smoke needs E00777_DATA_DIR set to the scratch folder, and only then")
    paths.require_marker(phase="smoke" if args.smoke else "predict_pb")
    refits = [paths.SMOKE_REFIT] if args.smoke else list(paths.REFITS)
    margins = paths.margins_of(refits=refits)
    sites = pv_sites()
    if args.sites is not None:
        sites = sites.filter(pl.col("site").is_in(args.sites))
    farms = sorted(sites["site"].to_list())
    frame = fit.load_frame(sites=farms, smoke=args.smoke)
    r2 = fit.outputs_of(arm="R2", variant=None)
    for refit in refits:
        margin = margins[refit]
        caps = paths.capacity_table(refit=refit, sites=sites)
        _, target = fit.split_rows(frame=frame, refit=refit, caps=caps, plants={}, smoke=args.smoke)
        new_mw = {s: c.new_mw for s, c in caps.items()}
        unit = {s: c.new_mw * margin for s, c in caps.items()}
        x = target.select(list(fit.old.COLUMNS)).to_numpy().astype(np.float64)
        mu = target["pl_mean"].to_numpy().astype(np.float64)
        for seed in args.seeds:
            stored = pl.read_parquet(r2.table(refit=refit, seed=seed))
            keys = ["series", "init_time", "time"]
            if not stored.select(keys).equals(target.select(keys)):
                msg = f"R2 refit {refit:%Y-%m-%d} seed {seed}: its rows differ from the target"
                raise AssertionError(msg)
            pa = stored.with_columns(
                [pl.col(q) * margin for q in paths.QUANTILES],
                unit_mw=pl.col("unit_mw") * margin,
            )
            paths.write_parquet(path=paths.table_path(arm="PA", refit=refit, seed=seed), frame=pa)
            payload = torch.load(
                r2.state(refit=refit, seed=seed), map_location="cpu", weights_only=True
            )
            model = fit.network.MixtureHead(x.shape[1])
            model.load_state_dict(payload["state"])
            model.eval()
            fraction = e775_predict.predict_capped(
                model=model,
                x=x,
                mu=mu,
                norm={"mean": np.array(payload["mean"]), "std": np.array(payload["std"])},
                ceiling=np.full(len(x), margin),
            )
            table = fit.mw_table(
                target=target, fraction=fraction, unit=new_mw, new_mw=new_mw, refit=refit, seed=seed
            ).with_columns(unit_mw=target["series"].replace_strict(unit, return_dtype=pl.Float64))
            paths.write_parquet(
                path=paths.table_path(arm="PB", refit=refit, seed=seed), frame=table
            )
            print(
                f"PA and PB refit {refit:%Y-%m-%d} seed {seed}: {table.height:,} rows", flush=True
            )
            for arm in ("TA", "PA", "PB"):
                check_cap(path=paths.table_path(arm=arm, refit=refit, seed=seed))


def check_cap(*, path: Path) -> None:
    """Assert that no quantile of a table exceeds its `unit_mw` (m_r `capacity_before`).

    Raises:
        AssertionError: If a quantile lies above the unit by more than a relative 1e-6.
    """
    if not path.exists():
        return
    table = pl.read_parquet(path)
    worst = table.select(
        pl.max_horizontal([pl.col(q) / pl.col("unit_mw") for q in paths.QUANTILES]).max()
    ).item()
    print(f"{path.parent.name} {path.name}: largest quantile over its unit {worst:.6f}", flush=True)
    if worst > 1 + 1e-6:
        msg = f"{path}: a quantile is {worst:.6f} times its unit"
        raise AssertionError(msg)


if __name__ == "__main__":
    paths.guarded_main(main)
