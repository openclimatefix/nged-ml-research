# ruff: noqa: E501
"""Experiment 756: read-outs of the fitted networks (GPU, prediction only, no scored forecast).

Usage: python e00756_readouts.py {follow|attention|camszero} [--fold FOLD] [--device cuda]

- `follow`: the injected bank. On the scored origins of each fold of `FOLLOW_FOLDS`, with seeds
  `FOLLOW_SEEDS`, every arm forecasts the history as it is and with a step of plus and minus
  `FOLLOW_DEPTH` of capacity added to the history. A persistent step starts at 13:30 UTC `age` days
  before the origin day (ages `FOLLOW_ONSET_AGES`) and stays on to the newest visible token. A
  temporary move starts at the same time of day `FOLLOW_TEMPORARY_ONSET_AGE` days before the origin
  and ends `FOLLOW_TEMPORARY_END_DAYS` days before it. The follow share per lead day is the change of
  the median forecast divided by the step, averaged over the origins and the 48 half-hours of the
  lead day; the ideal is 1 for a persistent step and 0 for a temporary move. M2's `[Δ, flag]` is
  recomputed from the changed history, as the network would see it live. Writes
  `readouts/follow.parquet`.
- `attention`: the across-day attention of the last block (per head, from each target-row token to
  the target row and the 14 history rows) and the read-out weights over the 14 history ages, for
  `ATTENTION_ARMS` at seed `ATTENTION_SEED`, on a quiet origin and on origins 1, 3, and 7 days after
  each detected onset that falls in a scored origin. The cases are chosen from the hindsight onsets
  for display only. Every forward pass is checked to equal the same pass without
  `return_attention`. Writes `readouts/attention/<arm>_<fold>_s0.npz` and `cases_<fold>.json`.
- `camszero`: runs `e00756_predict.py --variant camszero` for M0 and the arm of the lowest counted
  contrast in `scores/verdict.json`, on every fold, all seeds.

Without `--fold`, `follow` and `attention` run one subprocess per fold, because the closure installs
once per process.
"""

import argparse
import dataclasses
import json
import subprocess
import sys
from pathlib import Path
from typing import Any, Final

import e00713_layout as lay  # ty: ignore[unresolved-import]
import e00756_common as mine
import e00756_inputs as inputs
import e00756_level as level
import e00756_patch  # noqa: F401
import e00756_predict as predict
import numpy as np
import polars as pl
import torch  # ty: ignore[unresolved-import]
from e00756_model import GspInputs, GspMsaNet

BATCH: Final[int] = 256
QUIET_DAYS: Final[int] = 21
"""A quiet origin has no detected onset within this many days either side."""
MEDIAN_INDEX: Final[int] = mine.DELIVERY_COLUMNS.index("q50")


def readouts_dir() -> Path:
    """Return the folder of the read-outs."""
    return mine.DATA_DIR / "readouts"


# --- the injected bank ------------------------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class Condition:
    """One injected condition.

    Attributes:
        kind: `persistent` or `temporary`.
        age: Days before the origin day at which the step starts (13:30 UTC).
        sign: +1 or -1.
    """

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


def onset_position(*, age: int) -> int:
    """Return the time-ordered position of the step's first token: 13:30 UTC `age` days before the origin day.

    The history row of age `a` is row `a - 2` (row 0 is the newest), and column `j` holds the
    half-hour stamped 12:00 UTC plus `j` half-hours, so 13:30 UTC is column 3.
    """
    hour, minute = (int(part) for part in mine.FOLLOW_ONSET_TIME.split(":"))
    column = ((hour - 12) * 60 + minute) // 30
    return (level.N_ROWS - 1 - (age - lay.MIN_AGE)) * level.N_COLS + column


def end_position(*, kind: str) -> int:
    """Return the first time-ordered position after the step.

    The position is the end of the history, or `END_DAYS` before the origin.
    """
    if kind == "persistent":
        return level.N_TOKENS
    return (level.N_ROWS - (mine.FOLLOW_TEMPORARY_END_DAYS - lay.MIN_AGE + 1)) * level.N_COLS


def stepped_inputs(
    *, batch_inputs: GspInputs, hist_idx: torch.Tensor, depth: torch.Tensor, onset: int, end: int
) -> GspInputs:
    """Return a batch whose visible history tokens in `[onset, end)` carry the step `depth` (B,).

    The history power is clipped as the network clips it, a token that is not visible stays 0, and
    M2's `[Δ, flag]` is recomputed from the stepped history.
    """
    position = torch.from_numpy(level.time_position()).to(batch_inputs.hist_power.device)
    shifted = batch_inputs.hist_visible & (position[None] >= onset) & (position[None] < end)
    power = (batch_inputs.hist_power + depth[:, None, None] * shifted).clamp(
        -level.POWER_CLIP, level.POWER_CLIP
    )
    power = torch.where(batch_inputs.hist_visible, power, torch.zeros_like(power))
    night = level.night_mask(
        token_end_us=lay.GRID_START_US + hist_idx.to(torch.int64) * lay.STEP_US
    )
    delta, flag = level.delta_input(
        hist_power=power, hist_visible=batch_inputs.hist_visible, night=night
    )
    changed = batch_inputs.with_power(power=power, visible=batch_inputs.hist_visible)
    return dataclasses.replace(changed, delta=torch.stack([delta, flag], dim=1))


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
    *,
    model: GspMsaNet,
    data: inputs.FoldData,
    series_row: np.ndarray,
    c_idx: np.ndarray,
    lead: np.ndarray,
    step: tuple[float, int, int] | None,
    device: str,
) -> np.ndarray:
    """Return the median forecast (share of capacity) of each (series row, origin, lead day) triple.

    Args:
        model: The network, in evaluation mode.
        data: The predict-phase fold data.
        series_row: (n,) the row of each triple's series (0 is series 28).
        c_idx: (n,) the contract-origin grid index.
        lead: (n,) the zero-based lead day.
        step: None for the history as it is, else `(signed share of capacity, onset, end)` with the
            positions of `onset_position` and `end_position`.
        device: The device.

    Returns:
        An array of shape (n, 48).
    """
    out = []
    model.eval()
    with torch.no_grad():
        for start in range(0, len(series_row), BATCH):
            sl = slice(start, start + BATCH)
            p, c, ld = (torch.from_numpy(a[sl]).to(device) for a in (series_row, c_idx, lead))
            b = data.source.assemble(primary=p, c_idx=c, lead_day=ld, ensemble=True)
            batch_inputs = b.inputs
            if step is not None:
                share, onset, end = step
                std = torch.from_numpy(data.target_std[series_row[sl]]).to(device).float()
                depth = share / std
                batch_inputs = stepped_inputs(
                    batch_inputs=batch_inputs,
                    hist_idx=b.hist_idx,
                    depth=depth,
                    onset=onset,
                    end=end,
                )
            q, _ = predict.read_out(out=model(batch_inputs).out)
            sd = torch.from_numpy(data.target_std[series_row[sl]]).to(device)[:, None]
            mu = torch.from_numpy(data.target_mean[series_row[sl]]).to(device)[:, None]
            out.append((q[..., MEDIAN_INDEX] * sd + mu).cpu().numpy())
    return np.concatenate(out).astype(np.float64)


def follow_rows(
    *, arm: str, fold: str, seed: int, data: inputs.FoldData, device: str
) -> list[dict[str, Any]]:
    """Return the follow shares of one arm, fold, and seed, one row per series, condition, and lead day."""
    model = GspMsaNet(arm=arm, seed=seed).to(device)
    state = mine.state_path(arm=arm, fold=fold, seed=seed, stage=3)
    model.load_stage(state=torch.load(state, map_location=device))
    origins = usable_origins(data=data)
    rows_idx, c_all, lead_all = (
        a.reshape(-1)
        for a in np.meshgrid(
            np.arange(len(mine.SERIES)), origins, np.arange(lay.N_LEAD_DAYS), indexing="ij"
        )
    )
    rows_idx, c_all, lead_all = (a.astype(np.int64) for a in (rows_idx, c_all, lead_all))
    clean = median_forecasts(
        model=model,
        data=data,
        series_row=rows_idx,
        c_idx=c_all,
        lead=lead_all,
        step=None,
        device=device,
    )
    out: list[dict[str, Any]] = []
    for cond in conditions():
        share = cond.sign * mine.FOLLOW_DEPTH
        stepped = median_forecasts(
            model=model, data=data, series_row=rows_idx, c_idx=c_all, lead=lead_all,
            step=(share, onset_position(age=cond.age), end_position(kind=cond.kind)), device=device,
        )  # fmt: skip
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
                        "lead_day": lead + 1, "follow_share": float(follow.mean()),
                        "ideal": level.ideal_follow(kind=cond.kind), "origins": int(pick.sum()),
                    }
                )  # fmt: skip
    return out


def follow(*, fold: str, device: str) -> None:
    """Compute the follow shares of every arm and seed in one fold and write `readouts/follow_<fold>.parquet`."""
    pipe = inputs.load_closure(month=fold, phase="predict")
    data = inputs.build_fold_data(pipe=pipe, device=device, with_pv=True)
    rows: list[dict[str, Any]] = []
    for arm in mine.ARMS:
        for seed in mine.FOLLOW_SEEDS:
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


# --- attention ---------------------------------------------------------------------------------


def onset_days(*, series: int) -> list[int]:
    """Return the day numbers of the detected onsets of one series that lie in the selection months."""
    path = mine.DATA_DIR / "checks" / "onsets.parquet"
    if not path.exists():
        return []
    frame = pl.read_parquet(path).filter(pl.col("time_series_id") == series)
    return sorted({int(d) for d in frame["onset_day"].to_list()})


def origin_day(*, c_idx: int) -> int:
    """Return the day number (days since 1970-01-01) of the native origin of a contract origin."""
    return int(
        (lay.GRID_START_US + (c_idx - lay.NATIVE_OFFSET_STEPS) * lay.STEP_US) // level.DAY_US
    )


def case_origins(
    *,
    onsets: list[int],
    origins: np.ndarray,
    days_after: tuple[int, ...] = mine.ATTENTION_DAYS_AFTER_ONSET,
) -> dict[str, int]:
    """Choose the attention cases of one series among the scored origins.

    Args:
        onsets: The onset day numbers of the series.
        origins: The contract-origin indices of the scored origins.
        days_after: The days after an onset whose origins are cases.

    Returns:
        A map from the case name to the contract-origin index: `quiet` (the origin farthest from any
        onset, when one lies at least `QUIET_DAYS` away or there is no onset), and
        `onset<day>_plus<k>` for each onset and each day count whose origin is a scored origin.
    """
    by_day = {origin_day(c_idx=int(c)): int(c) for c in origins}
    out: dict[str, int] = {}
    if by_day:
        distance = {d: (min(abs(d - o) for o in onsets) if onsets else 10**6) for d in by_day}
        quiet = max(by_day, key=lambda d: distance[d])
        if distance[quiet] >= QUIET_DAYS:
            out["quiet"] = by_day[quiet]
    for onset in onsets:
        for k in days_after:
            if onset + k in by_day:
                out[f"onset{onset}_plus{k}"] = by_day[onset + k]
    return out


def attention_folds() -> list[str]:
    """Return the folds that hold an attention case: the timing fold and each fold of a detected onset's cases."""
    folds = {mine.TIMING_FOLD}
    for series in mine.SERIES:
        for onset in onset_days(series=series):
            for k in mine.ATTENTION_DAYS_AFTER_ONSET:
                stamp = np.datetime64(onset + k, "D")
                month = str(stamp.astype("datetime64[M]"))
                if month in mine.FOLDS:
                    folds.add(month)
    return sorted(folds)


def attention(*, fold: str, device: str) -> None:
    """Extract the attention of `ATTENTION_ARMS` on the cases of one fold."""
    pipe = inputs.load_closure(month=fold, phase="predict")
    data = inputs.build_fold_data(pipe=pipe, device=device, with_pv=False)
    origins = usable_origins(data=data)
    cases: dict[str, dict[str, int]] = {
        str(series): case_origins(onsets=onset_days(series=series), origins=origins)
        for series in mine.SERIES
    }
    folder = readouts_dir() / "attention"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / f"cases_{fold}.json").write_text(json.dumps(cases, indent=1))
    for arm in mine.ATTENTION_ARMS:
        model = GspMsaNet(arm=arm, seed=mine.ATTENTION_SEED).to(device).eval()
        state = mine.state_path(arm=arm, fold=fold, seed=mine.ATTENTION_SEED, stage=3)
        model.load_stage(state=torch.load(state, map_location=device))
        arrays: dict[str, np.ndarray] = {}
        for row, series in enumerate(mine.SERIES):
            for name, c in cases[str(series)].items():
                b = data.source.assemble(
                    primary=torch.tensor([row], device=device),
                    c_idx=torch.tensor([c], device=device),
                    lead_day=torch.tensor([0], device=device),
                    ensemble=True,
                )  # fmt: skip
                with torch.no_grad():
                    result = model(b.inputs, return_attention=True)
                    plain = model(b.inputs)
                if not (
                    torch.equal(plain.out, result.out) and torch.equal(plain.alpha, result.alpha)
                ):
                    msg = f"return_attention changed the forecast of {arm} {fold} {series} {name}"
                    raise mine.CheckFailedError(msg)
                assert result.attention is not None
                last = max(
                    int(key.split("_")[1]) for key in result.attention if key.startswith("across_")
                )
                prefix = f"{series}__{name}"
                arrays[f"{prefix}__across"] = result.attention[f"across_{last}"][0].cpu().numpy()
                arrays[f"{prefix}__alpha"] = result.alpha[0].cpu().numpy()
                arrays[f"{prefix}__visible"] = b.inputs.hist_visible[0].cpu().numpy()
        np.savez(folder / f"{arm}_{fold}_s{mine.ATTENTION_SEED}.npz", **arrays)  # ty: ignore[invalid-argument-type]
        print(f"attention {arm} {fold}: {len(arrays) // 3} cases", flush=True)


# --- CAMS zero ---------------------------------------------------------------------------------


def best_arm(*, counted: dict[str, dict[str, float]]) -> str:
    """Return the arm (M1 to M3) of the lowest counted contrast point in `verdict.json`'s `counted`."""
    points = {f"M{k}": float(counted[str(k)]["point"]) for k in (1, 2, 3)}
    return min(points, key=lambda arm: points[arm])


def camszero(*, device: str) -> None:
    """Forecast every fold again with the CAMS columns set to zero, for M0 and the best arm."""
    verdict = mine.DATA_DIR / "scores" / "verdict.json"
    if not verdict.exists():
        msg = f"{verdict} is missing: the report names the arm of the CAMS-zero read-out"
        raise mine.CheckFailedError(msg)
    arm = best_arm(counted=json.loads(verdict.read_text())["counted"])
    for name in ("M0", arm):
        for fold in mine.FOLDS:
            command = [
                sys.executable, str(mine.CODE_DIR / "e00756_predict.py"), "--arm", name, "--fold", fold,
                "--seeds", *(str(s) for s in mine.SEEDS), "--variant", "camszero", "--device", device,
            ]  # fmt: skip
            code = subprocess.run(command, check=False).returncode
            if code:
                msg = f"CAMS-zero forecast of {name} {fold} exited with {code}"
                raise mine.CheckFailedError(msg)


# --- entry point -------------------------------------------------------------------------------


def run_per_fold(*, command: str, folds: list[str], device: str) -> None:
    """Run this script once per fold, because the closure installs once per process."""
    for fold in folds:
        code = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                command,
                "--fold",
                fold,
                "--device",
                device,
            ],
            check=False,
        ).returncode
        if code:
            msg = f"{command} for fold {fold} exited with {code}"
            raise mine.CheckFailedError(msg)


def run(*, args: argparse.Namespace) -> None:
    """Gate and run one read-out."""
    mine.require_marker(marker="smoke_review", script="e756/e00756_readouts.py")
    if args.command == "camszero":
        camszero(device=args.device)
    elif args.fold is None:
        folds = list(mine.FOLLOW_FOLDS) if args.command == "follow" else attention_folds()
        run_per_fold(command=args.command, folds=folds, device=args.device)
        if args.command == "follow":
            merge_follow()
    elif args.command == "follow":
        follow(fold=args.fold, device=args.device)
    else:
        attention(fold=args.fold, device=args.device)


def main() -> None:
    """Parse the arguments and run under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("follow", "attention", "camszero"))
    parser.add_argument("--fold", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    sys.exit(
        mine.run_guarded(phase=f"readouts {args.command}", arm="-", main=lambda: run(args=args))
    )


if __name__ == "__main__":
    main()
