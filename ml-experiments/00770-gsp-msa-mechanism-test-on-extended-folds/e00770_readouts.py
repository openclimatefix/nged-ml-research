# ruff: noqa: E501
"""Experiment 770: the follow share of the injected-step bank (GPU, prediction only, no scored forecast).

Usage: python e00770_readouts.py follow [--fold FOLD] [--device cuda]

On the scored origins of each fold of `FOLLOW_FOLDS`, with seeds `FOLLOW_SEEDS`, every arm forecasts
the history as it is and with a step of plus and minus `FOLLOW_DEPTH` of capacity added to the
history. A persistent step starts at 13:30 UTC `age` days before the origin day (ages
`FOLLOW_ONSET_AGES`) and stays on to the newest visible token. A temporary move starts at the same
time of day `FOLLOW_TEMPORARY_ONSET_AGE` days before the origin and ends `FOLLOW_TEMPORARY_END_DAYS`
days before it. The follow share per lead day is the change of the median forecast divided by the
step, averaged over the origins and the 48 half-hours of the lead day; the ideal is 1 for a
persistent step and 0 for a temporary move. Arms that read the default sources (every arm but M0f)
and M0f (history ages 1 to 14) are built from separate fold data. Writes
`readouts/follow_<fold>.parquet`; without `--fold` the subcommand merges them into
`readouts/follow.parquet`, which the report reads.
"""

import argparse
import dataclasses
import sys
from pathlib import Path
from typing import Any, Final

import e00713_layout as lay  # ty: ignore[unresolved-import]
import e00770_common as mine
import e00770_inputs as inputs
import e00770_level as level
import e00770_patch  # noqa: F401
import e00770_predict as predict
import numpy as np
import polars as pl
import torch  # ty: ignore[unresolved-import]
from e00770_model import GspMsaNet

BATCH: Final[int] = 256
MEDIAN_INDEX: Final[int] = mine.DELIVERY_COLUMNS.index("q50")


def readouts_dir() -> Path:
    """Return the folder of the read-outs."""
    return mine.DATA_DIR / "readouts"


@dataclasses.dataclass(frozen=True)
class Condition:
    """One injected condition: `persistent` or `temporary`, the onset age in days, and the sign."""

    kind: str
    age: int
    sign: int


def conditions() -> list[Condition]:
    """Return the conditions of the bank: four persistent onset ages and one temporary move, both signs."""
    out = [
        Condition(kind="persistent", age=age, sign=sign)
        for age in mine.FOLLOW_ONSET_AGES
        for sign in (1, -1)
    ]
    out.extend(
        Condition(kind="temporary", age=mine.FOLLOW_TEMPORARY_ONSET_AGE, sign=sign)
        for sign in (1, -1)
    )
    return out


def onset_position(*, age: int, first_age: int) -> int:
    """Return the time-ordered position of the step's first token: 13:30 UTC `age` days before the origin day.

    The history row of age `a` is row `a - first_age` (row 0 is the newest), and column `j` holds
    the half-hour stamped 12:00 UTC plus `j` half-hours, so 13:30 UTC is column 3.
    """
    hour, minute = (int(part) for part in mine.FOLLOW_ONSET_TIME.split(":"))
    column = ((hour - 12) * 60 + minute) // 30
    return (level.N_ROWS - 1 - (age - first_age)) * level.N_COLS + column


def end_position(*, kind: str, first_age: int) -> int:
    """Return the first time-ordered position after the step: the history's end, or `END_DAYS` before the origin."""
    if kind == "persistent":
        return level.N_TOKENS
    return (level.N_ROWS - (mine.FOLLOW_TEMPORARY_END_DAYS - first_age + 1)) * level.N_COLS


def stepped_inputs(*, batch_inputs: Any, depth: torch.Tensor, onset: int, end: int) -> Any:
    """Return a batch whose visible history tokens in `[onset, end)` carry the step `depth` (B,).

    The history power is clipped as the network clips it, and a token that is not visible stays 0.
    """
    position = torch.from_numpy(level.time_position()).to(batch_inputs.hist_power.device)
    shifted = batch_inputs.hist_visible & (position[None] >= onset) & (position[None] < end)
    power = (batch_inputs.hist_power + depth[:, None, None] * shifted).clamp(
        -level.POWER_CLIP, level.POWER_CLIP
    )
    power = torch.where(batch_inputs.hist_visible, power, torch.zeros_like(power))
    return dataclasses.replace(batch_inputs, hist_power=power)


def usable_origins(*, data: inputs.FoldData) -> np.ndarray:
    """Return the contract-origin indices whose 14 lead days have ensemble rows at both series."""
    ens = data.source.ens
    filled = ens.filled.cpu().numpy()
    if data.test_origin_idx is None:
        msg = "the predict phase holds no test origins"
        raise mine.CheckFailedError(msg)
    keep = []
    for c in data.test_origin_idx + lay.NATIVE_OFFSET_STEPS:
        day = int(c) // lay.STEPS_PER_DAY - ens.first_day
        if 0 <= day < filled.shape[1] and bool(filled[:, day].all()):
            keep.append(int(c))
    return np.array(keep, dtype=np.int64)


def median_forecasts(
    *, nets: list[tuple[GspMsaNet, int | None]], data: inputs.FoldData, series_row: np.ndarray,
    c_idx: np.ndarray, lead: np.ndarray, step: tuple[float, int, int] | None, device: str,
) -> np.ndarray:  # fmt: skip
    """Return the median forecast (share of capacity) of each (series row, origin, lead day) triple.

    Args:
        nets: The arm's networks, each with the series row it serves (None for both).
        data: The predict-phase fold data.
        series_row: (n,) the row of each triple's series (0 is series 28).
        c_idx: (n,) the contract-origin grid index.
        lead: (n,) the zero-based lead day.
        step: None for the history as it is, else `(signed share of capacity, onset, end)`.
        device: The device.

    Returns:
        An array of shape (n, 48).
    """
    out = np.zeros((len(series_row), 48))
    with torch.no_grad():
        for net, serves in nets:
            net.eval()
            use = np.ones(len(series_row), dtype=bool) if serves is None else series_row == serves
            idx = np.nonzero(use)[0]
            for start in range(0, len(idx), BATCH):
                sel = idx[start : start + BATCH]
                p, c, ld = (torch.from_numpy(a[sel]).to(device) for a in (series_row, c_idx, lead))
                b = data.source.assemble(primary=p, c_idx=c, lead_day=ld, ensemble=True)
                batch_inputs = b.inputs
                std = torch.from_numpy(data.target_std[series_row[sel]]).to(device).float()
                if step is not None:
                    share, onset, end = step
                    batch_inputs = stepped_inputs(
                        batch_inputs=batch_inputs, depth=share / std, onset=onset, end=end
                    )
                q, _ = predict.read_out(out=net(batch_inputs).out)
                mu = torch.from_numpy(data.target_mean[series_row[sel]]).to(device)[:, None]
                out[sel] = (q[..., MEDIAN_INDEX] * std[:, None] + mu).cpu().numpy()
    return out


def load_nets(*, arm: str, fold: str, seed: int, device: str) -> list[tuple[GspMsaNet, int | None]]:
    """Return the stage 3 networks of an arm (M0g has one per series)."""
    nets = []
    for unit, rows in mine.units_of(arm=arm):
        net = GspMsaNet(arm=arm).to(device)
        state = mine.state_path(arm=unit, fold=fold, seed=seed, stage=3)
        net.load_stage(state=torch.load(state, map_location=device))
        nets.append((net, None if rows is None else rows[0]))
    return nets


def follow_rows(
    *, arm: str, fold: str, seed: int, data: inputs.FoldData, device: str
) -> list[dict[str, Any]]:  # fmt: skip
    """Return the follow shares of one arm, fold, and seed, one row per series, condition, and lead day."""
    nets = load_nets(arm=arm, fold=fold, seed=seed, device=device)
    first_age = mine.FRESH_FIRST_AGE if data.fresh else mine.DEFAULT_FIRST_AGE
    origins = usable_origins(data=data)
    grid = np.meshgrid(
        np.arange(len(mine.SERIES)), origins, np.arange(lay.N_LEAD_DAYS), indexing="ij"
    )
    rows_idx, c_all, lead_all = (a.reshape(-1).astype(np.int64) for a in grid)
    kwargs = {
        "nets": nets,
        "data": data,
        "series_row": rows_idx,
        "c_idx": c_all,
        "lead": lead_all,
        "device": device,
    }
    clean = median_forecasts(step=None, **kwargs)
    out: list[dict[str, Any]] = []
    for cond in conditions():
        share = cond.sign * mine.FOLLOW_DEPTH
        step = (
            share, onset_position(age=cond.age, first_age=first_age),
            end_position(kind=cond.kind, first_age=first_age),
        )  # fmt: skip
        stepped = median_forecasts(step=step, **kwargs)
        for row, series in enumerate(mine.SERIES):
            for lead in range(lay.N_LEAD_DAYS):
                pick = (rows_idx == row) & (lead_all == lead)
                follow = level.follow_share(
                    median_step=stepped[pick], median_clean=clean[pick], depth=share
                )
                out.append(
                    {
                        "arm": arm, "fold": fold, "seed": seed, "time_series_id": series,
                        "kind": cond.kind, "onset_age_days": cond.age, "sign": cond.sign,
                        "lead_day": lead + 1, "follow": float(follow.mean()),
                        "ideal": level.ideal_follow(kind=cond.kind), "origins": int(pick.sum()),
                    }
                )  # fmt: skip
    return out


def follow(*, fold: str, device: str) -> None:
    """Compute the follow shares of every arm and seed in one fold and write `readouts/follow_<fold>.parquet`."""
    pipe = inputs.load_closure(month=fold, phase="predict")
    rows: list[dict[str, Any]] = []
    for fresh in (False, True):
        arms = [a for a in mine.ARMS if (a in mine.FRESH_ARMS) == fresh]
        data = inputs.build_fold_data(pipe=pipe, device=device, fresh=fresh)
        for arm in arms:
            for seed in mine.FOLLOW_SEEDS:
                if not mine.state_path(
                    arm=mine.units_of(arm=arm)[0][0], fold=fold, seed=seed, stage=3
                ).exists():
                    print(f"follow {arm} {fold} s{seed}: no state, skipped", flush=True)
                    continue
                rows.extend(follow_rows(arm=arm, fold=fold, seed=seed, data=data, device=device))
                print(f"follow {arm} {fold} s{seed}: done", flush=True)
    target = readouts_dir() / f"follow_{fold}.parquet"
    target.parent.mkdir(parents=True, exist_ok=True)
    pl.DataFrame(rows, schema_overrides={"time_series_id": pl.Int32}).write_parquet(target)


def merge_follow() -> None:
    """Concatenate the per-fold follow files into `readouts/follow.parquet`."""
    parts = [readouts_dir() / f"follow_{fold}.parquet" for fold in mine.FOLLOW_FOLDS]
    missing = [p for p in parts if not p.exists()]
    if missing:
        msg = f"follow files are missing: {missing}"
        raise mine.CheckFailedError(msg)
    pl.concat([pl.read_parquet(p) for p in parts]).write_parquet(readouts_dir() / "follow.parquet")


def main() -> None:
    """Parse the arguments and run under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["follow"])
    parser.add_argument("--fold", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    def go() -> None:
        mine.require_marker(marker="smoke_review", script="e770/e00770_readouts.py")
        mine.assert_under_gpu_stop()
        if args.fold is None:
            merge_follow()
        else:
            follow(fold=args.fold, device=args.device)

    sys.exit(mine.run_guarded(phase=f"readouts {args.command}", arm="-", main=go))


if __name__ == "__main__":
    main()
