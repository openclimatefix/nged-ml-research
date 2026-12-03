# ruff: noqa: E402
"""Fit solar network PLP quarterly on arm S's inputs and forecast every daily origin.

Experiment 742's `e00742_solar_fit.py` with the arm fixed to S and every path in experiment 743's
data folder. The training loop is experiment 742's `fit_network_with_history` (imported), which
repeats experiment 666's `fit_network` line for line and records each epoch's training and
stopping-window losses. Everything else is unchanged: the refits (2025-11-01, 2026-02-01,
2026-05-01, 2026-08-01), the seeds 0, 1, and 2, the 18 inputs, the network, the 20 epochs, the
61-day stopping window, and the capacity rule. Each fit writes its network state, its quantile
table, and a JSON history holding the two loss lists, the kept epoch, the fit's seconds, and a
SHA-256 fingerprint of arm S's input files and of the fit's options; a finished fit is skipped only
when its fingerprint matches, so no fit on older inputs survives.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-*:ml-experiments/00743-* \
        OMP_NUM_THREADS=1 <python> ml-experiments/00743-*/e00743_solar_fit.py [--seeds 0 1 2] \
        [--refits 2025-11-01] [--init-from 2025-07-01 --init-to 2025-10-03] [--sites F]
"""

import argparse
import hashlib
import json
import os
import resource
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_network as network
import e00666_solar_fit as old
import e00742_solar_fit as e742  # ty: ignore[unresolved-import]
import e00743_common as paths
import numpy as np
import polars as pl
import torch  # ty: ignore[unresolved-import]
from studies.pv_dataset import pv_sites


def load_rows(
    *, sites: list[str], init_from: datetime | None, init_to: datetime | None
) -> pl.DataFrame:
    """Return the farms' daylight half-hours that have all 18 inputs, with lead below 348 h."""
    keep = pl.col("daylight") & (pl.col("lead_hours") < old.MAX_LEAD_HOURS)
    if init_from is not None:
        keep &= pl.col("init_time") >= init_from
    if init_to is not None:
        keep &= pl.col("init_time") <= init_to
    frame = pl.concat([pl.read_parquet(paths.INPUTS_DIR / f"{s}.parquet") for s in sites]).filter(
        keep
    )
    missing = frame.select(pl.col(list(old.COLUMNS)).null_count()).row(0)
    if any(missing):
        msg = f"daylight rows with missing inputs: {missing}"
        raise ValueError(msg)
    return frame.sort("series", "init_time", "time")


def fit_and_predict(
    *, train: pl.DataFrame, target: pl.DataFrame, refit: datetime, seed: int, epochs: int
) -> tuple[np.ndarray, dict[str, object]]:
    """Train one network, save its state, and return `target`'s quantiles and the loss history."""
    cutoff = refit - timedelta(days=old.REFIT_GAP_DAYS)
    is_stop = (train["time"] >= cutoff - timedelta(days=old.VALIDATION_DAYS)).to_numpy()
    is_fit = ~is_stop
    x = train.select(list(old.COLUMNS)).to_numpy().astype(np.float64)
    mean, std = x[is_fit].mean(axis=0), np.maximum(x[is_fit].std(axis=0), 1e-6)
    model, state, history = e742.fit_network_with_history(
        x=x,
        mu=train["pl_mean"].to_numpy().astype(np.float64),
        y=train["scaled"].to_numpy(),
        is_fit=is_fit,
        is_stop=is_stop,
        mean=mean,
        std=std,
        epochs=epochs,
        seed=seed,
    )
    paths.MODEL_DIR.mkdir(parents=True, exist_ok=True)
    tmp = paths.MODEL_DIR / f"solar_PLP_{refit:%Y-%m-%d}_seed{seed}.tmp"
    torch.save({"state": state, "mean": mean.tolist(), "std": std.tolist()}, tmp)
    tmp.rename(tmp.with_suffix(".pt"))
    quantiles = network.predict_quantiles(
        model=model,
        x=target.select(list(old.COLUMNS)).to_numpy().astype(np.float64),
        mu=target["pl_mean"].to_numpy().astype(np.float64),
        mean=mean,
        std=std,
    )
    return quantiles, history


def inputs_fingerprint(*, sites: list[str], options: str) -> str:
    """Return the SHA-256 of arm S's input files for `sites` and of the fit's options."""
    digest = hashlib.sha256(options.encode())
    for site in sorted(sites):
        digest.update(site.encode())
        with (paths.INPUTS_DIR / f"{site}.parquet").open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 24), b""):
                digest.update(block)
    return digest.hexdigest()


def finished(*, path: Path, fingerprint: str) -> bool:
    """Return whether a fit's table and history exist and the history's fingerprint matches."""
    history_path = path.with_suffix(".json")
    if not (path.exists() and history_path.exists()):
        return False
    if json.loads(history_path.read_text()).get("inputs_sha256") == fingerprint:
        return True
    print(f"{path.name}: the inputs changed since this fit; refitting", flush=True)
    return False


def main() -> None:
    """Fit every refit and seed, skipping finished parts whose inputs have not changed."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--seeds", type=int, nargs="+", default=list(common.SEEDS))
    parser.add_argument(
        "--refits",
        type=str,
        nargs="+",
        default=[f"{r:%Y-%m-%d}" for r in old.REFITS],
        help="Refit dates (a smoke test passes one date before 2025-11-01).",
    )
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--init-to", type=str, default=None)
    parser.add_argument("--epochs", type=int, default=old.EPOCHS)
    parser.add_argument("--sites", nargs="+", default=None, help="Farms (a smoke test passes one).")
    args = parser.parse_args()

    def parse(text: str | None) -> datetime | None:
        return None if text is None else datetime.fromisoformat(text).replace(tzinfo=UTC)

    paths.FIT_DIR.mkdir(parents=True, exist_ok=True)
    sites = pv_sites()
    if args.sites is not None:
        sites = sites.filter(pl.col("site").is_in(args.sites))
    names = sites["site"].to_list()
    frame = load_rows(sites=names, init_from=parse(args.init_from), init_to=parse(args.init_to))
    fingerprint = inputs_fingerprint(
        sites=names,
        options=f"init_from={args.init_from} init_to={args.init_to} epochs={args.epochs}",
    )
    print(
        f"arm S: {frame.height:,} daylight rows on device {network.DEVICE}; "
        f"inputs fingerprint {fingerprint[:12]}",
        flush=True,
    )
    started = time.time()
    for refit in sorted(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits):
        end = old.month_add(start=refit, months=old.REFIT_MONTHS)
        cutoff = refit - timedelta(days=old.REFIT_GAP_DAYS)
        cap = {
            row["site"]: common.capacity_before(
                time_series_id=row["time_series_id"],
                refit=refit,
                old_mw=row["effective_capacity_mw"],
            )
            for row in sites.iter_rows(named=True)
        }
        ratio = pl.col("series").replace_strict(
            {f: v["ratio"] for f, v in cap.items()}, return_dtype=pl.Float64
        )
        train = frame.filter(
            (pl.col("time") < cutoff) & (pl.col("init_time") < refit) & pl.col("actual").is_finite()
        ).with_columns(scaled=pl.col("actual").cast(pl.Float64) / ratio)
        assert train.select(pl.col("time").max()).item() < refit, (
            "a training row is valid after the refit"
        )
        target = frame.filter((pl.col("init_time") >= refit) & (pl.col("init_time") < end))
        if train.height == 0 or target.height == 0:
            msg = f"refit {refit:%Y-%m-%d}: {train.height} training rows, {target.height} target"
            raise ValueError(msg)
        for seed in args.seeds:
            path = paths.FIT_DIR / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"
            if finished(path=path, fingerprint=fingerprint):
                continue
            fit_started = time.time()
            fraction, history = fit_and_predict(
                train=train, target=target, refit=refit, seed=seed, epochs=args.epochs
            )
            history["seconds"] = time.time() - fit_started
            history["train_rows"] = train.height
            history["target_rows"] = target.height
            history["inputs_sha256"] = fingerprint
            new_mw = target["series"].replace_strict(
                {f: v["new_mw"] for f, v in cap.items()}, return_dtype=pl.Float64
            )
            table = target.select("series", "time_series_id", "init_time", "time").with_columns(
                refit=pl.lit(refit),
                seed=pl.lit(seed),
                new_mw=new_mw,
                **{
                    q: pl.Series(fraction[:, i] * new_mw.to_numpy())
                    for i, q in enumerate(common.QUANTILES)
                },
            )
            history_tmp = path.with_suffix(".json.tmp")
            history_tmp.write_text(json.dumps(history))
            history_tmp.rename(path.with_suffix(".json"))
            table.write_parquet(path.with_suffix(".tmp"))
            path.with_suffix(".tmp").rename(path)
            print(
                f"arm S solar PLP refit {refit:%Y-%m-%d} seed {seed}: {table.height:,} rows, "
                f"{history['seconds']:.0f} s the fit, {time.time() - started:.0f} s in all, "
                f"best epoch {history['best_epoch']}, peak memory "
                f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB",
                flush=True,
            )


if __name__ == "__main__":
    main()
