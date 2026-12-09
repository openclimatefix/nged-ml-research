# ruff: noqa: E402
"""Write the no-fit arms PA and PB from R2's stored fits, on the CPU.

- **PA** is R2's quantiles times part 1's margin m_r = 1.025, read from R2's tables.
- **PB** is R2's stored networks with the cap raised to m_r `capacity_before`: the mixture's
  quantiles clamped to [0, m_r] by experiment 775's `predict_capped`, times `capacity_before`.

Importing `e00775_predict` hides the GPU from this process, so PB runs on the CPU. Each table
follows the fit layout of `e00777_fit.py`, with `unit_mw` the unit of the quantiles' cap
(m_r `capacity_before`), under `fits/PA` and `fits/PB`. Each pair of tables is claimed and
stamped with this folder's code, the margin, and the hashes of R2's table and network it reads;
a pair that exists with the same stamp is skipped, and one with another stamp stops the run.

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
            outputs = [paths.table_path(arm=a, refit=refit, seed=seed) for a in ("PA", "PB")]
            stamp = e745_paths.code_stamp(
                scripts=[
                    paths.CODE_DIR / "e00777_predict_pb.py",
                    paths.CODE_DIR / "e00777_common.py",
                    paths.CODE_DIR / "e00777_fit.py",
                    Path(e775_predict.__file__),
                ],
                options=f"smoke={args.smoke} margin={margin!r} inputs="
                + paths.inputs_digest(
                    files=[r2.table(refit=refit, seed=seed), r2.state(refit=refit, seed=seed)]
                ),
            )
            if not paths.claim_outputs(outputs=outputs, stamp=stamp):
                print(f"PA and PB refit {refit:%Y-%m-%d} seed {seed} exist; skipped", flush=True)
                continue
            stored = pl.read_parquet(r2.table(refit=refit, seed=seed))
            keys = ["series", "init_time", "time"]
            if not stored.select(keys).equals(target.select(keys)):
                msg = f"R2 refit {refit:%Y-%m-%d} seed {seed}: its rows differ from the target"
                raise AssertionError(msg)
            pa = stored.with_columns(
                [pl.col(q) * margin for q in paths.QUANTILES],
                unit_mw=pl.col("unit_mw") * margin,
            )
            fit.check_cap(table=pa, name=f"PA refit {refit:%Y-%m-%d} seed {seed}")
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
            fit.check_cap(table=table, name=f"PB refit {refit:%Y-%m-%d} seed {seed}")
            paths.write_parquet(path=outputs[0], frame=pa)
            paths.write_parquet(path=outputs[1], frame=table)
            paths.stamp_outputs(outputs=outputs, stamp=stamp)
            print(
                f"PA and PB refit {refit:%Y-%m-%d} seed {seed}: {table.height:,} rows", flush=True
            )


if __name__ == "__main__":
    paths.guarded_main(main)
