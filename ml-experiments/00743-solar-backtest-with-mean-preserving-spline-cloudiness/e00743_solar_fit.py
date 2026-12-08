# ruff: noqa: E402
"""Fit solar network PLP quarterly on arm S's or arm I's inputs and forecast every daily origin.

Experiment 742's `e00742_solar_fit.py` with every output path in experiment 743's data folder.
`--arm S` fits on arm S's inputs into `fits/S` and `models/S`. `--arm I` fits arm I's extra seeds
on experiment 742's arm I inputs (read only) into `fits/I_extra` and `models/I_extra`; nothing is
written to experiment 742's folder. `--reproduce` refits arm I's seed 0 at the first refit given
into `fits/I_repro`, compares its quantiles with experiment 742's stored seed-0 file of that
refit, prints the largest difference, and writes it to `reproducibility_I.json`; a difference is
reported, never raised. `--budget-seconds` stops before the next fit once the script's fits have
taken that long, and exits with code 8.

The training loop is experiment 742's `fit_network_with_history` (imported), which repeats
experiment 666's `fit_network` line for line and records each epoch's training and stopping-window
losses. Everything else is unchanged: the refits (2025-11-01, 2026-02-01, 2026-05-01, 2026-08-01),
the 18 inputs, the network, the 20 epochs, the 61-day stopping window, and the capacity rule; the
seeds are 0 to 9 (`e00743_common.SEEDS`). Each fit writes its network state, its quantile table,
and a JSON history holding the two loss lists, the kept epoch, the fit's seconds, and a SHA-256
fingerprint of the arm's input files and of the fit's options; a finished fit is skipped only when
its fingerprint matches, so no fit on older inputs survives.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-*:ml-experiments/00743-* \
        OMP_NUM_THREADS=1 <python> ml-experiments/00743-*/e00743_solar_fit.py --arm S \
        [--seeds 0 1 2] [--refits 2025-11-01] [--init-from 2025-07-01 --init-to 2025-10-03] \
        [--sites F] [--reproduce] [--budget-seconds 5400]
"""

import argparse
import hashlib
import json
import os
import resource
import sys
import time
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_network as network
import e00666_solar_fit as old
import e00742_common as e742_paths  # ty: ignore[unresolved-import]
import e00742_solar_fit as e742  # ty: ignore[unresolved-import]
import e00743_common as paths
import numpy as np
import polars as pl
import torch  # ty: ignore[unresolved-import]
from studies.pv_dataset import pv_sites


@dataclass(frozen=True)
class Folders:
    """Where one kind of fit reads its inputs and writes its fits and network states."""

    inputs: Path
    fits: Path
    models: Path


def folders(*, arm: str, reproduce: bool) -> Folders:
    """Return the folders of arm S, of arm I's extra seeds, or of the reproducibility check."""
    if arm == "S":
        return Folders(inputs=paths.INPUTS_DIR, fits=paths.FIT_DIR, models=paths.MODEL_DIR)
    if reproduce:
        return Folders(
            inputs=e742_paths.inputs_dir(arm="I"),
            fits=paths.I_REPRO_FIT_DIR,
            models=paths.I_REPRO_MODEL_DIR,
        )
    return Folders(
        inputs=e742_paths.inputs_dir(arm="I"),
        fits=paths.I_EXTRA_FIT_DIR,
        models=paths.I_EXTRA_MODEL_DIR,
    )


def load_rows(
    *, inputs: Path, sites: list[str], init_from: datetime | None, init_to: datetime | None
) -> pl.DataFrame:
    """Return the farms' daylight half-hours that have all 18 inputs, with lead below 348 h."""
    keep = pl.col("daylight") & (pl.col("lead_hours") < old.MAX_LEAD_HOURS)
    if init_from is not None:
        keep &= pl.col("init_time") >= init_from
    if init_to is not None:
        keep &= pl.col("init_time") <= init_to
    frame = pl.concat([pl.read_parquet(inputs / f"{s}.parquet") for s in sites]).filter(keep)
    missing = frame.select(pl.col(list(old.COLUMNS)).null_count()).row(0)
    if any(missing):
        msg = f"daylight rows with missing inputs: {missing}"
        raise ValueError(msg)
    return frame.sort("series", "init_time", "time")


def fit_and_predict(
    *,
    models: Path,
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


def inputs_fingerprint(*, inputs: Path, sites: list[str], options: str) -> str:
    """Return the SHA-256 of the input files in `inputs` for `sites` and of the fit's options."""
    digest = hashlib.sha256(options.encode())
    for site in sorted(sites):
        digest.update(site.encode())
        with (inputs / f"{site}.parquet").open("rb") as handle:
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


def parse_args() -> argparse.Namespace:
    """Return the command-line options, refusing to refit experiment 742's seeds of arm I."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--arm", choices=("S", "I"), required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(paths.SEEDS))
    parser.add_argument(
        "--reproduce",
        action="store_true",
        help="Refit arm I's seed 0 at the first refit and compare it with experiment 742's file.",
    )
    parser.add_argument("--budget-seconds", type=float, default=float("inf"))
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
    if args.reproduce and args.arm != "I":
        parser.error("--reproduce needs --arm I")
    stored = paths.e742_arm_i_seeds()
    if args.arm == "I" and not args.reproduce and set(args.seeds) & stored:
        parser.error(f"arm I's seeds {sorted(stored)} are experiment 742's; never refit them")
    return args


def save_fit(
    *,
    path: Path,
    target: pl.DataFrame,
    refit: datetime,
    seed: int,
    fraction: np.ndarray,
    history: dict[str, object],
    new_mw: pl.Series,
) -> int:
    """Write one fit's quantile table (MW) and history atomically; return the table's rows."""
    table = target.select("series", "time_series_id", "init_time", "time").with_columns(
        refit=pl.lit(refit),
        seed=pl.lit(seed),
        new_mw=new_mw,
        **{
            q: pl.Series(fraction[:, i] * new_mw.to_numpy()) for i, q in enumerate(common.QUANTILES)
        },
    )
    history_tmp = path.with_suffix(".json.tmp")
    history_tmp.write_text(json.dumps(history))
    history_tmp.rename(path.with_suffix(".json"))
    table.write_parquet(path.with_suffix(".tmp"))
    path.with_suffix(".tmp").rename(path)
    return table.height


def main() -> None:
    """Fit every refit and seed, skipping finished parts whose inputs have not changed."""
    args = parse_args()

    def parse(text: str | None) -> datetime | None:
        return None if text is None else datetime.fromisoformat(text).replace(tzinfo=UTC)

    where = folders(arm=args.arm, reproduce=args.reproduce)
    seeds = [0] if args.reproduce else args.seeds
    refit_texts = args.refits[:1] if args.reproduce else args.refits
    where.fits.mkdir(parents=True, exist_ok=True)
    sites = pv_sites()
    if args.sites is not None:
        sites = sites.filter(pl.col("site").is_in(args.sites))
    names = sites["site"].to_list()
    frame = load_rows(
        inputs=where.inputs,
        sites=names,
        init_from=parse(args.init_from),
        init_to=parse(args.init_to),
    )
    fingerprint = inputs_fingerprint(
        inputs=where.inputs,
        sites=names,
        options=f"init_from={args.init_from} init_to={args.init_to} epochs={args.epochs}",
    )
    print(
        f"arm {args.arm}: {frame.height:,} daylight rows on device {network.DEVICE}; "
        f"inputs fingerprint {fingerprint[:12]}",
        flush=True,
    )
    started = time.time()
    fit_seconds = 0.0
    for refit in sorted(datetime.fromisoformat(r).replace(tzinfo=UTC) for r in refit_texts):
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
        for seed in seeds:
            path = where.fits / f"refit={refit:%Y-%m-%d}_seed={seed}.parquet"
            if finished(path=path, fingerprint=fingerprint):
                continue
            if fit_seconds >= args.budget_seconds:
                print(
                    f"GPU budget: the fits took {fit_seconds:.0f} s, at or over the budget of "
                    f"{args.budget_seconds:.0f} s; stopping before refit {refit:%Y-%m-%d} seed "
                    f"{seed}",
                    flush=True,
                )
                sys.exit(8)
            fit_started = time.time()
            fraction, history = fit_and_predict(
                models=where.models,
                train=train,
                target=target,
                refit=refit,
                seed=seed,
                epochs=args.epochs,
            )
            history["seconds"] = time.time() - fit_started
            fit_seconds += history["seconds"]
            history["train_rows"] = train.height
            history["target_rows"] = target.height
            history["inputs_sha256"] = fingerprint
            rows = save_fit(
                path=path,
                target=target,
                refit=refit,
                seed=seed,
                fraction=fraction,
                history=history,
                new_mw=target["series"].replace_strict(
                    {f: v["new_mw"] for f, v in cap.items()}, return_dtype=pl.Float64
                ),
            )
            print(
                f"arm {args.arm} solar PLP refit {refit:%Y-%m-%d} seed {seed}: {rows:,} rows, "
                f"{history['seconds']:.0f} s the fit, {time.time() - started:.0f} s in all, "
                f"best epoch {history['best_epoch']}, peak memory "
                f"{resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1e6:.1f} GB",
                flush=True,
            )

    print(f"fits took {fit_seconds:.0f} s in all", flush=True)
    if args.reproduce:
        compare_with_742(path=where.fits / f"refit={refit_texts[0]}_seed=0.parquet")


def compare_with_742(*, path: Path) -> None:
    """Print and store the largest difference between a refit of arm I seed 0 and 742's file.

    Args:
        path: The reproducibility check's fit file.
    """
    stored = e742_paths.fit_dir(arm="I") / path.name
    keys = ["time_series_id", "init_time", "time"]
    ours = pl.read_parquet(path)
    theirs = pl.read_parquet(stored)
    joined = ours.join(theirs, on=keys, how="full", suffix="_742", coalesce=True)
    unmatched = joined.filter(pl.col("q50").is_null() | pl.col("q50_742").is_null()).height
    differences = np.abs(
        joined.drop_nulls(["q50", "q50_742"])
        .select([pl.col(q) - pl.col(f"{q}_742") for q in common.QUANTILES])
        .to_numpy()
    )
    capacity = joined.drop_nulls(["q50", "q50_742"])["new_mw"].to_numpy()
    report = {
        "file": path.name,
        "rows": len(differences),
        "unmatched_rows": int(unmatched),
        "max_abs_mw": float(differences.max()) if len(differences) else float("nan"),
        "max_abs_share_of_capacity": float((differences / capacity[:, None]).max())
        if len(differences)
        else float("nan"),
        "identical": bool(unmatched == 0 and len(differences) and differences.max() == 0.0),
    }
    paths.REPRO_PATH.write_text(json.dumps(report, indent=2))
    print(
        f"reproducibility of arm I seed 0 ({path.name}) against experiment 742's file: "
        f"{report['rows']:,} rows, {report['unmatched_rows']:,} unmatched, largest difference "
        f"{report['max_abs_mw']:.3g} MW ({100 * report['max_abs_share_of_capacity']:.3g}% of "
        f"capacity); identical: {report['identical']}",
        flush=True,
    )
    if not report["identical"]:
        print("NOTE: the refit does not reproduce experiment 742's file exactly", flush=True)


if __name__ == "__main__":
    main()
