# ruff: noqa: E501
"""Experiment 770: forecast the scored origins of one arm and fold (GPU, a process of its own).

Usage: python e00770_predict.py --arm M0 --fold 2026-01 --seeds 0 1 2 3
       [--rows test|validation] [--hidden]

The process builds the predict-phase fold data, forecasts every scored origin at lead days 1 to 14,
reads the 13 delivery levels from the 3-component mixture by bisection, rescales them to shares of
capacity, adds the mixture mean, and writes experiment 750's layout: the native 09:00 UTC
`power_fcst_init_time`, 672 valid times from 12:00 UTC, and the columns `q01` to `q99` and `mean`.
Arm M0g has two networks per seed, one per grid supply point; each forecasts its own series, and the
two forecasts are concatenated. The forecasts are not stitched here: the scorer stitches.
It asserts that the quantiles are finite and sorted after sorting, and that its keys equal
`scored_window` of arm R's forecast of the same fold (an anti-join both ways). Origins that lack
ensemble rows are listed and dropped; the run fails if they exceed 1% of arm R's rows.

`--rows validation` forecasts held-out origin days of the training window (smoke runs only).
`--hidden` reads the hidden-power gate's states and writes under `hidden/`; the forecasts read the
normal power file.
"""

import argparse
import json
import sys
from pathlib import Path

import e00397_models as base_models  # ty: ignore[unresolved-import]
import e00713_layout as lay  # ty: ignore[unresolved-import]
import e00713_model as mdl  # ty: ignore[unresolved-import]
import e00713_train as tr  # ty: ignore[unresolved-import]
import e00740_score as k740score  # ty: ignore[unresolved-import]
import e00770_common as mine
import e00770_inputs as inputs
import e00770_patch  # noqa: F401
import numpy as np
import polars as pl
import torch  # ty: ignore[unresolved-import]
from e00770_model import GspMsaNet

BATCH: int = 256
VALIDATION_ORIGINS: int = 28
KEYS: list[str] = ["time_series_id", "power_fcst_init_time", "valid_time"]


def mixture_quantiles_at(
    *, log_w: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, levels: tuple[float, ...]
) -> torch.Tensor:
    """Return mixture quantiles at any levels, as `e00397_models.mixture_quantiles` does at 11.

    A copy of experiment 740's function (a test compares the two), so that no command-line module
    is imported. The bisection bounds and step count are experiment 397's.
    """
    target = torch.tensor(levels, dtype=mean.dtype, device=mean.device)
    w = log_w.exp()
    lo = torch.full(
        (len(w), len(levels)), -base_models.Z_LIMIT, dtype=mean.dtype, device=mean.device
    )
    hi = torch.full_like(lo, base_models.Z_LIMIT)
    for _ in range(base_models.BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        zz = (mid[..., None] - mean[:, None, :]) / (std[:, None, :] * float(np.sqrt(2.0)))
        cdf = (w[:, None, :] * 0.5 * (1.0 + torch.erf(zz))).sum(-1)
        below = cdf < target
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    return 0.5 * (lo + hi)


def read_out(*, out: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the 13 standardised quantiles (B, 48, 13) and the standardised mean (B, 48)."""
    shape = out.shape[:-1]
    log_w, mean, std = base_models.mixture_parts(
        out=out.reshape(-1, out.shape[-1]), components=mdl.m559.COMPONENTS
    )
    q = mixture_quantiles_at(log_w=log_w, mean=mean, std=std, levels=mine.DELIVERY_LEVELS)
    mixture_mean = (torch.softmax(log_w, dim=-1) * mean).sum(dim=-1)
    return q.view(*shape, len(mine.DELIVERY_LEVELS)), mixture_mean.view(*shape)


def origins_for(*, data: inputs.FoldData, rows: str, samples: tr.SampleSet | None) -> np.ndarray:
    """Return the contract-origin grid indices to forecast."""
    if rows == "test":
        if data.test_origin_idx is None:
            msg = "the predict phase holds no test origins"
            raise mine.CheckFailedError(msg)
        return data.test_origin_idx + lay.NATIVE_OFFSET_STEPS
    assert samples is not None
    held = np.unique(samples.c_idx[samples.is_val])
    return held[:: max(1, len(held) // VALIDATION_ORIGINS)][:VALIDATION_ORIGINS]


def forecast_frame(
    *,
    model: GspMsaNet,
    data: inputs.FoldData,
    c_origins: np.ndarray,
    device: str,
    series_rows: tuple[int, ...] | None = None,
) -> tuple[pl.DataFrame, list[int]]:
    """Return the forecast of every (series, origin) at 14 lead days, and the origins that lack ensemble rows.

    Args:
        model: The network, which forecasts the series rows named below.
        data: The predict-phase fold data.
        c_origins: The contract-origin grid indices to forecast.
        device: The device.
        series_rows: The embedding rows to forecast (0 is series 28); None for both.

    Returns:
        The forecast frame and the contract origins without ensemble rows.
    """
    ens = data.source.ens
    rows = []
    for series_row in range(len(mine.SERIES)) if series_rows is None else series_rows:
        for c in c_origins:
            rows.extend((series_row, int(c), lead) for lead in range(lay.N_LEAD_DAYS))
    primary, c_idx, lead = (np.array(a, dtype=np.int64) for a in zip(*rows, strict=True))
    day = c_idx // lay.STEPS_PER_DAY - ens.first_day
    has = ens.filled.any(dim=2).cpu().numpy()  # (series, day, ...)
    filled = ens.filled.cpu().numpy()
    rel_ok = np.array(
        [
            filled[p, d, ld * lay.STEPS_PER_DAY : (ld + 1) * lay.STEPS_PER_DAY].all()
            for p, d, ld in zip(primary, day, lead, strict=True)
        ]
    )
    del has
    origin_ok = {int(c): bool(rel_ok[(c_idx == c)].all()) for c in c_origins}
    missing = [c for c, ok in origin_ok.items() if not ok]
    keep = np.array([origin_ok[int(c)] for c in c_idx])
    primary, c_idx, lead = primary[keep], c_idx[keep], lead[keep]
    qs, means = [], []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(primary), BATCH):
            sl = slice(start, start + BATCH)
            p_t, c_t, l_t = (torch.from_numpy(a[sl]).to(device) for a in (primary, c_idx, lead))
            b = data.source.assemble(
                primary=p_t, c_idx=c_t, lead_day=l_t, ensemble=True
            )  # fmt: skip
            q, m = read_out(out=model(b.inputs).out)
            mu = torch.from_numpy(data.target_mean[primary[sl]]).to(device)[:, None]
            sd = torch.from_numpy(data.target_std[primary[sl]]).to(device)[:, None]
            qs.append((q * sd[..., None] + mu[..., None]).cpu().numpy())
            means.append((m * sd + mu).cpu().numpy())
    quantiles = np.concatenate(qs).astype(np.float64)
    mean = np.concatenate(means).astype(np.float64)
    quantiles = np.sort(quantiles, axis=-1)
    if not (np.isfinite(quantiles).all() and np.isfinite(mean).all()):
        msg = "a forecast quantile or mean is not finite"
        raise mine.CheckFailedError(msg)
    target_idx = c_idx[:, None] + lay.STEPS_PER_DAY * lead[:, None] + np.arange(lay.STEPS_PER_DAY)
    valid_us = lay.GRID_START_US + target_idx * lay.STEP_US
    native_us = lay.GRID_START_US + (c_idx - lay.NATIVE_OFFSET_STEPS) * lay.STEP_US
    series_ids = np.array(mine.SERIES, dtype=np.int32)[primary]
    n = lay.STEPS_PER_DAY
    frame = pl.DataFrame(
        {
            "time_series_id": np.repeat(series_ids, n),
            "power_fcst_init_time": np.repeat(native_us, n),
            "valid_time": valid_us.reshape(-1),
            **{
                name: quantiles[:, :, i].reshape(-1).astype(np.float32)
                for i, name in enumerate(mine.DELIVERY_COLUMNS)
            },
            "mean": mean.reshape(-1).astype(np.float32),
        }
    ).with_columns(
        pl.col("power_fcst_init_time").cast(pl.Datetime("us", "UTC")),
        pl.col("valid_time").cast(pl.Datetime("us", "UTC")),
    )
    return frame, missing


def check_keys_against_control(
    *, frame: pl.DataFrame, fold: str, missing_origins: list[int]
) -> dict:
    """Return the key comparison with the control, and raise if more than 1% of its rows are missing."""
    control_path = mine.control_path(fold=fold, seed=0)
    control = k740score.scored_window(frame=pl.read_parquet(control_path)).select(KEYS)
    ours = k740score.scored_window(frame=frame).select(KEYS)
    lacking = control.join(ours, on=KEYS, how="anti")
    extra = ours.join(control, on=KEYS, how="anti")
    selection = pl.col("valid_time") < pl.lit(mine.valid_end_of(fold=fold))
    n_selection = control.filter(selection).height
    n_lacking = lacking.filter(selection).height
    report = {
        "control_rows": control.height,
        "rows_missing_from_ours": lacking.height,
        "rows_extra_in_ours": extra.height,
        "selection_rows_missing": n_lacking,
        "origins_without_ensemble_rows": [int(c) for c in missing_origins],
    }
    if extra.height or n_lacking > mine.MAX_MISSING_ORIGIN_SHARE * max(n_selection, 1):
        msg = f"the keys differ from the control's: {report}"
        raise mine.CheckFailedError(msg)
    return report


def forecast_current(*, args: argparse.Namespace, seed: int) -> bool:
    """Return whether the seed's forecast is newer than its stage 3 states and from this code.

    The forecast's `.counters.json` records the hash of this script's import closure, so a change
    to the predict script or to a module it imports makes the forecast stale.
    """
    states = [
        mine.state_path(arm=unit, fold=args.fold, seed=seed, stage=3, hidden=args.hidden)
        for unit, _rows in mine.units_of(arm=args.arm)
    ]
    out = mine.forecast_path(
        arm=args.arm, fold=args.fold, seed=seed, rows="test" if args.rows == "test" else "val",
        hidden=args.hidden,
    )  # fmt: skip
    if not (
        out.exists() and all(s.exists() and out.stat().st_mtime > s.stat().st_mtime for s in states)
    ):
        return False
    record = out.with_suffix(".counters.json")
    if not record.exists():
        return False
    return json.loads(record.read_text()).get("code_hash") == predict_code_hash()


def predict_code_hash() -> str:
    """Return the hash of the files that this script runs, recorded beside every forecast."""
    return mine.closure_hash(script="e770/e00770_predict.py")


def forecast_arm(
    *, arm: str, fold: str, seed: int, data: inputs.FoldData, origins: np.ndarray,
    device: str, hidden: bool,
) -> tuple[pl.DataFrame, list[int]]:  # fmt: skip
    """Return an arm's forecast of one fold and seed (M0g: two networks, one per series)."""
    frames = []
    missing: set[int] = set()
    for unit, rows in mine.units_of(arm=arm):
        model = GspMsaNet(arm=arm).to(device)
        state = mine.state_path(arm=unit, fold=fold, seed=seed, stage=3, hidden=hidden)
        model.load_stage(state=torch.load(state, map_location=device))
        frame, miss = forecast_frame(
            model=model, data=data, c_origins=origins, device=device, series_rows=rows
        )
        frames.append(frame)
        missing |= set(miss)
    keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
    return pl.concat(frames).sort(keys), sorted(missing)


def check_against_fit_log(
    *, arm: str, fold: str, seed: int, data: inputs.FoldData, hidden: bool
) -> None:
    """Raise unless the fold data of this process equals the data that the fit used.

    The fit log records the fold fingerprint and the hash of the B1 statistics; a forecast from
    states fitted on other data would be silently wrong.

    Args:
        arm: The arm.
        fold: The fold.
        seed: The seed.
        data: The fold data of this process.
        hidden: Whether the fit read the hidden power file.

    Raises:
        CheckFailedError: If the fit log is missing or either value differs.
    """
    log_path = mine.fit_log_path(arm=arm, fold=fold, seed=seed, hidden=hidden)
    if not log_path.exists():
        msg = f"{log_path} is missing: fit {arm} {fold} seed {seed} first"
        raise mine.CheckFailedError(msg)
    log = json.loads(log_path.read_text())
    if (log["fingerprint"], log["stats_hash"]) != (data.fingerprint, data.stats_hash):
        msg = (
            f"{arm} {fold} s{seed}: the fold fingerprint or the B1 statistics differ from the fit's"
        )
        raise mine.CheckFailedError(msg)


def run(*, args: argparse.Namespace) -> None:
    """Gate, build the predict-phase data, and forecast every seed."""
    mine.require_marker(
        marker="code_review" if mine.is_smoke() else "smoke_review", script="e770/e00770_predict.py"
    )
    mine.assert_under_gpu_stop()
    device = args.device
    phase = "predict" if args.rows == "test" else "train"
    # `--hidden` only selects the states and the output folder: the hidden-power gate asks whether
    # states fitted without the power after the cutoff forecast as the normal states do, so the
    # forecasts read the normal power file and the normal chain.
    pending = [seed for seed in args.seeds if not forecast_current(args=args, seed=seed)]
    if not pending:
        print(f"{args.arm} {args.fold}: every forecast is current, skipped", flush=True)
        return
    pipe = inputs.load_closure(month=args.fold, phase=phase)
    data = inputs.build_fold_data(pipe=pipe, device=device, fresh=args.arm in mine.FRESH_ARMS)
    samples = None
    if args.rows == "validation":
        world = tr.World(
            source=data.source, cutoff_idx=data.cutoff_idx, clean=data.clean,
            target_mean=data.target_mean, target_std=data.target_std, month=args.fold,
        )  # fmt: skip
        samples = tr.make_samples(world=world, stage=2, placebo=False)
    origins = origins_for(data=data, rows=args.rows, samples=samples)
    for seed in pending:
        mine.assert_under_gpu_stop()
        if args.rows == "test":
            check_against_fit_log(
                arm=args.arm, fold=args.fold, seed=seed, data=data, hidden=args.hidden
            )
        frame, missing = forecast_arm(
            arm=args.arm, fold=args.fold, seed=seed, data=data, origins=origins, device=device,
            hidden=args.hidden,
        )  # fmt: skip
        if args.rows == "test":
            report = check_keys_against_control(
                frame=frame, fold=args.fold, missing_origins=missing
            )
            print(f"{args.arm} {args.fold} s{seed}: keys {report}", flush=True)
        out = mine.forecast_path(
            arm=args.arm, fold=args.fold, seed=seed, rows="test" if args.rows == "test" else "val",
            hidden=args.hidden,
        )  # fmt: skip
        out.parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(out) + ".tmp")
        frame.write_parquet(tmp)
        tmp.replace(out)
        counters = inputs.counters(data=data)
        mine.write_text_atomic(
            path=out.with_suffix(".counters.json"),
            text=json.dumps(
                {
                    "stats_hash": data.stats_hash,
                    "code_hash": predict_code_hash(),
                    "live_source_counters": counters,
                    "fallback_cells_note": "counted over every batch assembled in this process",
                }
            ),
        )
        print(f"wrote {out} ({frame.height:,} rows); live source counters {counters}", flush=True)


def main() -> None:
    """Parse the arguments and run under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=mine.ARMS, required=True)
    parser.add_argument("--fold", required=True)
    parser.add_argument("--seeds", nargs="+", type=int, required=True)
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--hidden", action="store_true")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    phase = f"predict {args.arm} {args.fold}"
    sys.exit(mine.run_guarded(phase=phase, arm=args.arm, main=lambda: run(args=args)))


if __name__ == "__main__":
    main()
