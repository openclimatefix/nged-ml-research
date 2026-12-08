# ruff: noqa: E402
"""Check that arm B repeats experiment 742's stored arm IX fits (the reproducibility gate).

Arm B is the constant run's raw weights at the best epoch, fitted by `e00746_fit.py` with the
moving-average bookkeeping and the extra evaluations switched on. For each refit (2025-11-01,
2026-02-01, 2026-05-01) and each seed 0 to 2, the script joins arm B's quantile table with
experiment 742's stored arm IX table of the same refit and seed on (`time_series_id`, `init_time`,
`time`) and reports the largest absolute difference over the 11 quantiles, as a share of the
refit's capacity (`new_mw`). The gate passes when every pair has the same rows, the same capacity,
and a largest difference of at most 1e-5 of capacity. Otherwise the script exits with code 10.
The report goes to stdout and to `gate.json`, with the fingerprint of arm B's fits, which
`e00746_fit.py` checks before every later fit.

`--recompute` is the smoke test's form of the gate. Experiment 742 stored no fit on a smoke test's
rows, so the script fits experiment 742's own loop (`e00742_solar_fit.fit_network_with_history`)
on the same rows, refits, seeds, and epochs that the smoke test passed to `e00746_fit.py`, and
compares arm B's table with that reference in the same way.

Both forms refuse an arm B fit whose history's `inputs_sha256` differs from the fingerprint that
`e00746_fit.py` would compute now, so a fit made before a change to the inputs, the settings, or
the fit scripts never passes the gate.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-*:ml-experiments/00746-* \
        <python> e00746_gate.py [--recompute --refits 2025-10-01 --seeds 0 --epochs 2 \
        --sites F --init-from 2025-07-01 --init-to 2025-10-03]
"""

import argparse
import json
import os
import sys
import traceback
from dataclasses import replace
from datetime import UTC, datetime

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00666_common as common
import e00666_network as network
import e00666_solar_fit as old
import e00742_common as e742_paths  # ty: ignore[unresolved-import]
import e00742_solar_fit as e742  # ty: ignore[unresolved-import]
import e00746_common as paths
import e00746_fit as fit
import numpy as np
import polars as pl
import torch  # ty: ignore[unresolved-import]

KEYS = ["time_series_id", "init_time", "time"]


def compare(*, ours: pl.DataFrame, theirs: pl.DataFrame, label: str) -> dict[str, object]:
    """Return the gate's comparison of two quantile tables of one refit and seed.

    Args:
        ours: Arm B's table.
        theirs: The reference table, in the same layout.
        label: The pair's name in the report.

    Returns:
        The row counts, the unmatched rows, the largest difference in MW and as a share of
        capacity, the largest difference of capacity, and whether the pair passes.
    """
    joined = ours.join(theirs, on=KEYS, how="full", suffix="_ref", coalesce=True)
    unmatched = joined.filter(pl.col("q50").is_null() | pl.col("q50_ref").is_null()).height
    matched = joined.drop_nulls(["q50", "q50_ref"])
    differences = np.abs(
        matched.select([pl.col(q) - pl.col(f"{q}_ref") for q in common.QUANTILES]).to_numpy()
    )
    capacity = matched["new_mw_ref"].to_numpy()
    capacity_gap = float(np.abs(matched["new_mw"].to_numpy() - capacity).max(initial=0.0))
    share = float((differences / capacity[:, None]).max(initial=0.0))
    passed = bool(
        unmatched == 0
        and matched.height > 0
        and capacity_gap == 0.0
        and share <= paths.GATE_TOLERANCE
    )
    return {
        "pair": label,
        "rows": matched.height,
        "unmatched_rows": unmatched,
        "max_abs_mw": float(differences.max(initial=0.0)),
        "max_abs_share_of_capacity": share,
        "capacity_gap_mw": capacity_gap,
        "passed": passed,
    }


def stored_reference(*, refit: str, seed: int) -> pl.DataFrame:
    """Return experiment 742's stored arm IX table of one refit and seed."""
    path = e742_paths.fit_dir(arm=paths.INPUTS_ARM) / f"refit={refit}_seed={seed}.parquet"
    if not path.exists():
        msg = f"experiment 742's fit {path} does not exist"
        raise FileNotFoundError(msg)
    return pl.read_parquet(path)


def recomputed_reference(
    *, data: fit.RefitData, seed: int, epochs: int
) -> tuple[pl.DataFrame, float]:
    """Return a table from experiment 742's own loop on the same rows, and that fit's seconds."""
    train, refit = data.train, data.refit
    is_stop = fit.stop_mask(train=train, refit=refit)
    is_fit = ~is_stop
    x = train.select(list(old.COLUMNS)).to_numpy().astype(np.float64)
    mean, std = x[is_fit].mean(axis=0), np.maximum(x[is_fit].std(axis=0), 1e-6)
    started = datetime.now(tz=UTC)
    model, _, _ = e742.fit_network_with_history(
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
    fraction = network.predict_quantiles(
        model=model,
        x=data.target.select(list(old.COLUMNS)).to_numpy().astype(np.float64),
        mu=data.target["pl_mean"].to_numpy().astype(np.float64),
        mean=mean,
        std=std,
    )
    new_mw = data.target["series"].replace_strict(
        {f: v["new_mw"] for f, v in data.capacity.items()}, return_dtype=pl.Float64
    )
    table = data.target.select(KEYS).with_columns(
        new_mw=new_mw,
        **{
            q: pl.Series(fraction[:, i] * new_mw.to_numpy()) for i, q in enumerate(common.QUANTILES)
        },
    )
    return table, (datetime.now(tz=UTC) - started).total_seconds()


def current_fingerprint(*, args: argparse.Namespace) -> str:
    """Return the fingerprint `e00746_fit.py` would store now for the gate's constant-run fits.

    Args:
        args: The gate's parsed arguments: `recompute`, `epochs`, `sites`, `init_from`, and
            `init_to`.

    Returns:
        The fingerprint as hexadecimal text.
    """
    settings = paths.RUNS["constant"]
    if args.recompute:
        settings = replace(settings, epochs=args.epochs)
    sites = fit.pv_sites()
    if args.sites is not None:
        sites = sites.filter(pl.col("site").is_in(args.sites))
    return fit.fit_fingerprint(args=args, settings=settings, names=sites["site"].to_list())


def read_arm_b(*, refit: str, seed: int, fingerprint: str) -> pl.DataFrame:
    """Return arm B's table of one refit and seed, refusing a fit made with another fingerprint."""
    path = paths.fit_path(
        arm="B", refit=datetime.fromisoformat(refit).replace(tzinfo=UTC), seed=seed
    )
    if not path.exists():
        msg = f"arm B's fit {path} does not exist; run the constant run's seeds first"
        raise FileNotFoundError(msg)
    stored = json.loads(path.with_suffix(".json").read_text()).get("inputs_sha256")
    if stored != fingerprint:
        msg = (
            f"arm B's fit {path} has fingerprint {str(stored)[:12]}, not the current "
            f"{fingerprint[:12]}: its inputs, settings, or code changed; refit it first"
        )
        raise ValueError(msg)
    return pl.read_parquet(path)


def main() -> None:
    """Run the gate and exit with code 10 if any pair fails."""
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--refits", type=str, nargs="+", default=[f"{r:%Y-%m-%d}" for r in paths.REFITS]
    )
    parser.add_argument("--seeds", type=int, nargs="+", default=list(paths.GATE_SEEDS))
    parser.add_argument("--recompute", action="store_true", help="The smoke test's gate.")
    parser.add_argument("--epochs", type=int, default=old.EPOCHS)
    parser.add_argument("--sites", nargs="+", default=None)
    parser.add_argument("--init-from", type=str, default=None)
    parser.add_argument("--init-to", type=str, default=None)
    args = parser.parse_args()
    if not args.recompute and (
        sorted(args.refits) != [f"{r:%Y-%m-%d}" for r in paths.REFITS]
        or sorted(args.seeds) != list(paths.GATE_SEEDS)
    ):
        parser.error("the full gate compares seeds 0 to 2 at the three refits")
    results = []
    fingerprint = current_fingerprint(args=args)
    if args.recompute:
        sites, frame, _ = fit.load(args)
        if torch.cuda.is_available():
            total = torch.cuda.get_device_properties(0).total_memory
            torch.cuda.set_per_process_memory_fraction(
                min(1.0, paths.GPU_MEMORY_CAP_GB * 1e9 / total)
            )
    for refit in sorted(args.refits):
        data = None
        if args.recompute:
            data = fit.refit_data(
                frame=frame, sites=sites, refit=datetime.fromisoformat(refit).replace(tzinfo=UTC)
            )
        for seed in args.seeds:
            ours = read_arm_b(refit=refit, seed=seed, fingerprint=fingerprint)
            if data is not None:
                theirs, seconds = recomputed_reference(data=data, seed=seed, epochs=args.epochs)
                print(f"refit {refit} seed {seed}: experiment 742's loop took {seconds:.1f} s")
            else:
                theirs = stored_reference(refit=refit, seed=seed)
            result = compare(ours=ours, theirs=theirs, label=f"refit {refit} seed {seed}")
            results.append(result)
            print(
                f"{result['pair']}: {result['rows']:,} rows, {result['unmatched_rows']:,} "
                f"unmatched, largest difference {result['max_abs_mw']:.3g} MW = "
                f"{result['max_abs_share_of_capacity']:.3g} of capacity, capacity gap "
                f"{result['capacity_gap_mw']:.3g} MW: {'pass' if result['passed'] else 'FAIL'}",
                flush=True,
            )
    passed = all(r["passed"] for r in results)
    report = {
        "reference": "recomputed with experiment 742's loop"
        if args.recompute
        else "experiment 742's stored arm IX fits",
        "tolerance_share_of_capacity": paths.GATE_TOLERANCE,
        "fit_fingerprint": fingerprint,
        "passed": passed,
        "pairs": results,
    }
    paths.GATE_PATH.parent.mkdir(parents=True, exist_ok=True)
    tmp = paths.GATE_PATH.with_suffix(".tmp")
    tmp.write_text(json.dumps(report, indent=2))
    tmp.rename(paths.GATE_PATH)
    print(f"reproducibility gate ({report['reference']}): {'PASSED' if passed else 'FAILED'}")
    if not passed:
        sys.exit(paths.EXIT_GATE)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        fit.record_failure(label="gate", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)
