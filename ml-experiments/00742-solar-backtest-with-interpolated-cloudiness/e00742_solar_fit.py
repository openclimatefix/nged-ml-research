# ruff: noqa: E402
"""Fit solar network PLP quarterly on one arm's inputs and forecast every daily origin.

Copied from experiment 666's `e00666_solar_fit.py`, which holds the full description. The refits
(2025-11-01, 2026-02-01, 2026-05-01, 2026-08-01), the 3 seeds, the 18 inputs, the network (imported
from experiment 666's `e00666_network.py`), the 20 epochs, the 61-day stopping window, and the
capacity rule are unchanged. Three things differ. The script reads the inputs of one arm: the
files of `e00742_solar_inputs.py` for arms I and IX, and experiment 666's stored inputs for the
placebo arm P. It writes the network states, the quantile tables, and the per-epoch losses to that
arm's folders in experiment 742's data folder. And the training loop, which repeats
`e00666_network.fit_network` line for line (same random draws, same updates), also records the
mean training loss of each epoch and the stopping-window loss, so a loss plot needs no refit. Each
history is a JSON file next to the fit's quantile table, holding the two loss lists, the epoch
whose weights were kept (1-based), and the fit's seconds. The history is written (atomically)
before the quantile table is renamed into place. Each history also records a SHA-256 fingerprint of
the arm's input files and of the fit's options (sites, run slice, epochs); a fit is skipped only
when both files exist and the stored fingerprint matches, and is refitted otherwise.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-* OMP_NUM_THREADS=1 \
        systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
        <python> ml-experiments/00742-*/e00742_solar_fit.py --arm I [--seeds 0 1 2] \
        [--refits 2025-11-01] [--init-from 2025-07-01 --init-to 2025-10-03]

`--init-from` and `--init-to` (inclusive) keep only the 00 UTC runs of a slice, which a smoke test
uses to fit on validation-period rows only.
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
import e00742_common as paths
import numpy as np
import polars as pl
import torch  # ty: ignore[unresolved-import]
from studies.pv_dataset import pv_sites


def load_rows(
    *,
    arm: paths.ArmType,
    sites: list[str],
    init_from: datetime | None,
    init_to: datetime | None,
) -> pl.DataFrame:
    """Return the farms' daylight half-hours that have all 18 inputs, with lead below 348 h."""
    keep = pl.col("daylight") & (pl.col("lead_hours") < old.MAX_LEAD_HOURS)
    if init_from is not None:
        keep &= pl.col("init_time") >= init_from
    if init_to is not None:
        keep &= pl.col("init_time") <= init_to
    folder = paths.inputs_dir(arm=arm)
    frame = pl.concat([pl.read_parquet(folder / f"{s}.parquet") for s in sites]).filter(keep)
    missing = frame.select(pl.col(list(old.COLUMNS)).null_count()).row(0)
    if any(missing):
        msg = f"daylight rows with missing inputs: {missing}"
        raise ValueError(msg)
    return frame.sort("series", "init_time", "time")


def fit_network_with_history(
    *,
    x: np.ndarray,
    mu: np.ndarray,
    y: np.ndarray,
    is_fit: np.ndarray,
    is_stop: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    epochs: int,
    seed: int,
) -> tuple[network.MixtureHead, dict[str, torch.Tensor], dict[str, object]]:
    """Train as `e00666_network.fit_network` does, and also return the per-epoch losses.

    Args:
        x: The input columns, one row per training or stopping-window row.
        mu: The mean physics-lite power of each row, the centre of the mixture.
        y: The capacity-scaled target of each row.
        is_fit: True on the rows the network trains on.
        is_stop: True on the stopping-window rows.
        mean: The per-column mean used to standardise `x`.
        std: The per-column standard deviation used to standardise `x`.
        epochs: The number of epochs.
        seed: The seed of the weights and of the batch order.

    Returns:
        The network with the best epoch's weights loaded, those weights, and a history with the
        mean training loss per epoch (`train`, over the epoch's batches, as the weights changed),
        the stopping-window loss per epoch (`stop`), and the 1-based `best_epoch`.
    """
    device = network.DEVICE
    torch.manual_seed(seed)
    x_t = torch.tensor((x - mean) / std, dtype=torch.float32, device=device)
    mu_t = torch.tensor(mu, dtype=torch.float32, device=device)
    y_t = torch.tensor(y, dtype=torch.float32, device=device)
    model = network.MixtureHead(x.shape[1]).to(device)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=network.LEARNING_RATE, weight_decay=network.WEIGHT_DECAY
    )
    fit_i = torch.tensor(np.flatnonzero(is_fit), device=device)
    stop_i = torch.tensor(np.flatnonzero(is_stop), device=device)
    generator = torch.Generator().manual_seed(seed)
    best, best_state, best_epoch = float("inf"), None, 0
    train_losses: list[float] = []
    stop_losses: list[float] = []
    for epoch in range(epochs):
        model.train()
        order = fit_i[torch.randperm(len(fit_i), generator=generator).to(device)]
        total = torch.zeros((), device=device)
        batches = 0
        for start in range(0, len(order), network.BATCH):
            i = order[start : start + network.BATCH]
            loss = model.nll({"x": x_t[i], "mu": mu_t[i], "actual": y_t[i]})
            optimiser.zero_grad()
            loss.backward()
            optimiser.step()
            total += loss.detach()
            batches += 1
        model.eval()
        with torch.no_grad():
            score = float(model.nll({"x": x_t[stop_i], "mu": mu_t[stop_i], "actual": y_t[stop_i]}))
        train_losses.append(float(total) / batches)
        stop_losses.append(score)
        if score < best:
            best, best_epoch = score, epoch + 1
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    return model, best_state, {"train": train_losses, "stop": stop_losses, "best_epoch": best_epoch}


def fit_and_predict(
    *,
    arm: paths.ArmType,
    train: pl.DataFrame,
    target: pl.DataFrame,
    refit: datetime,
    seed: int,
    epochs: int,
) -> tuple[np.ndarray, dict[str, object]]:
    """Train one network, save its state, and return `target`'s quantiles and the loss history."""
    cutoff = refit - timedelta(days=old.REFIT_GAP_DAYS)
    is_stop = (train["time"] >= cutoff - timedelta(days=old.VALIDATION_DAYS)).to_numpy()
    is_fit = ~is_stop
    x = train.select(list(old.COLUMNS)).to_numpy().astype(np.float64)
    mean, std = x[is_fit].mean(axis=0), np.maximum(x[is_fit].std(axis=0), 1e-6)
    model, state, history = fit_network_with_history(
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
    models = paths.model_dir(arm=arm)
    models.mkdir(parents=True, exist_ok=True)
    tmp = models / f"solar_PLP_{refit:%Y-%m-%d}_seed{seed}.tmp"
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


def inputs_fingerprint(*, arm: paths.ArmType, sites: list[str], options: str) -> str:
    """Return the SHA-256 of the arm's input files for `sites` and of the fit's options."""
    digest = hashlib.sha256(options.encode())
    for site in sorted(sites):
        path = paths.inputs_dir(arm=arm) / f"{site}.parquet"
        digest.update(site.encode())
        with path.open("rb") as handle:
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
    parser.add_argument("--arm", choices=paths.ARMS, required=True)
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
    parser.add_argument(
        "--sites", nargs="+", default=None, help="Farms to fit on (a smoke test passes one)."
    )
    args = parser.parse_args()

    def parse(text: str | None) -> datetime | None:
        return None if text is None else datetime.fromisoformat(text).replace(tzinfo=UTC)

    out_dir = paths.fit_dir(arm=args.arm)
    out_dir.mkdir(parents=True, exist_ok=True)
    sites = pv_sites()
    if args.sites is not None:
        sites = sites.filter(pl.col("site").is_in(args.sites))
    frame = load_rows(
        arm=args.arm,
        sites=sites["site"].to_list(),
        init_from=parse(args.init_from),
        init_to=parse(args.init_to),
    )
    fingerprint = inputs_fingerprint(
        arm=args.arm,
        sites=sites["site"].to_list(),
        options=f"init_from={args.init_from} init_to={args.init_to} epochs={args.epochs}",
    )
    print(
        f"arm {args.arm}: {frame.height:,} daylight rows on device {network.DEVICE}; "
        f"inputs fingerprint {fingerprint[:12]}",
        flush=True,
    )
    started = time.time()
    refits = sorted(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in args.refits)
    for refit in refits:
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
            path = out_dir / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"
            history_path = path.with_suffix(".json")
            if finished(path=path, fingerprint=fingerprint):
                continue
            fit_started = time.time()
            fraction, history = fit_and_predict(
                arm=args.arm,
                train=train,
                target=target,
                refit=refit,
                seed=seed,
                epochs=args.epochs,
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
            history_tmp.rename(history_path)
            table.write_parquet(path.with_suffix(".tmp"))
            path.with_suffix(".tmp").rename(path)
            print(
                f"arm {args.arm} solar PLP refit {refit:%Y-%m-%d} seed {seed}: "
                f"{table.height:,} rows, "
                f"{history['seconds']:.0f} s the fit, {time.time() - started:.0f} s in all, "
                f"best epoch {history['best_epoch']}, peak memory "
                f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB",
                flush=True,
            )


if __name__ == "__main__":
    main()
