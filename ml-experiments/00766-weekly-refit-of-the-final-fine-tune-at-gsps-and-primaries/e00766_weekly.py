# ruff: noqa: E501
"""Experiment 766: the weekly cut-off patch and the fit and read-out loops that both networks share.

The only science change of the experiment is the cut-off schedule. Experiment 669 (grid supply
points) and experiment 677 (Primaries) replace `e00511_common.cutoffs` so that each fold has one
cut-off, the first of the month. `install_weekly_cutoffs` puts the weekly schedule back after
those patches ran, so that:

- `e00511_common.build_month` extends the month's rows to the last weekly cut-off (it calls the
  module's `cutoffs` and experiment 510's `_extension`);
- `e00511_common.window_of` tiles the month by week;
- experiment 574's `fine_tune` selects each cut-off's rows with `select_rows`, which keeps a row
  only if its origin is at or before the cut-off and its valid time is at least 3.5 hours before it.

Two further wrappers serve the arms. `install_embargo_recorder` records what the embargo leaves of
each fit's rows (the fit log of experiment 574 reports the rows before the embargo). `install_step2_seed_map`
lets the placebo train week `i` with seed plus 1,000 times `i` while it starts from the step-2 network
of the plain seed.

`fit_month` fits stage 3 at every weekly cut-off after day 0 (day 0 is the stored control fit) and
saves each network and its log. `readout_windows` reads saved networks out at the 13 delivery levels
on the test rows of each window. Both functions take the loaded experiment 574 module `e`.
"""

import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import e00766_common as mine
import numpy as np

STATE: dict[str, Any] = {"month": "", "embargo_days": mine.GSP_EMBARGO_DAYS, "after_embargo": None}
"""The month being fitted and the last embargo record, written by the wrappers below."""
SAVED: dict[str, Any] = {}
"""Original functions saved by the install functions, for the tests and the gates."""
EDGE_KEYS: Final[list[str]] = ["time_series_id", "power_fcst_init_time", "valid_time"]


def install_weekly_cutoffs(*, e: Any) -> None:
    """Replace experiment 669's and 677's one-cut-off schedule by the weekly schedule.

    Run after the closure's fold patch (`e00669_fold.install` or `e00677_fold.install`) ran. The
    cadence argument is ignored on purpose, as it is in those patches: `build_month` asks for the
    daily cadence to find the last cut-off, and the weekly schedule answers with its own last cut-off.
    """

    def cutoffs(*, month: str, cadence: str) -> list[datetime]:
        _ = cadence
        return mine.weekly_cutoffs(month=month)

    SAVED["cutoffs_before"] = e.k.cutoffs
    e.k.cutoffs = e.cutoffs = cutoffs


def install_embargo_recorder(*, e: Any, embargo_days: int) -> None:
    """Wrap `e.embargoed` so that the rows left after the embargo are recorded in `STATE`.

    The record holds the row count, the newest target's valid time, the newest origin, and the
    number of rows whose target is newer than what the day-0 fit could read (valid time after the
    month's first instant minus the embargo).
    """
    original = e.embargoed
    STATE["embargo_days"] = embargo_days

    def embargoed(*, mr: Any, refit: Any, cut: datetime) -> Any:
        """Apply the embargo, then record what it left."""
        out = original(mr=mr, refit=refit, cut=cut)
        valid = mr.valid_us[out.index]
        origin = mr.origin_us[out.index]
        floor = e.c.us(t=mine.month_start(month=STATE["month"])) - embargo_days * e.c.DAY_US
        train = ~out.is_val
        STATE["after_embargo"] = {
            "rows": len(out.index),
            "train_rows": int(train.sum()),
            "latest_valid": datetime.fromtimestamp(valid.max() / 1e6, UTC).isoformat(),
            "latest_origin": datetime.fromtimestamp(origin.max() / 1e6, UTC).isoformat(),
            "rows_newer_than_day0": int((valid > floor).sum()),
            "train_rows_newer_than_day0": int(((valid > floor) & train).sum()),
        }
        return out

    SAVED["embargoed"] = original
    e.embargoed = embargoed


def install_step2_seed_map(*, e: Any) -> None:
    """Wrap `e.step2_file` so that a placebo seed (seed plus 1,000 times the week) finds its step-2 file."""
    original = e.step2_file

    def step2_file(*, month: str, seed: int) -> Path:
        return original(month=month, seed=mine.control_seed(seed=seed))

    SAVED["step2_file"] = original
    e.step2_file = step2_file


def last_embargo() -> dict[str, Any] | None:
    """Return the embargo record of the most recent fit (None before the first)."""
    return STATE["after_embargo"]


def model_path(*, e: Any, month: str, day: int, seed: int) -> Path:
    """Return the saved weights of the fit at `day` of `month` for `seed` (experiment 574's naming)."""
    return Path(e.model_file(tag=e.SPEC.tag, month=month, day=day, seed=seed))


def log_path(*, e: Any, month: str, day: int, seed: int) -> Path:
    """Return the JSON log of a fit, beside experiment 574's own logs."""
    return Path(e.W) / "logs" / e.SPEC.tag / f"{month}_d{day}_s{seed}.json"


def fit_month(
    *, e: Any, month: str, seeds: list[int], arm: mine.ArmType, device: str,
    include_day0: bool = False, only_days: list[int] | None = None,
    before_fit: Callable[..., None] | None = None, after_fit: Callable[..., dict[str, Any]] | None = None,
    clean: np.ndarray | None = None,
) -> dict[str, Any]:  # fmt: skip
    """Fit stage 3 at the month's weekly cut-offs and save each network and its log.

    Arm W fits at cut-off `c` from the stored stage-2 network of the same seed, on the rows
    available at `c`. Arm P fits week `i` on the rows available at the month's first instant, with
    seed plus 1,000 times `i`; it differs from arm W only in which cut-off `fit_tune` is given and
    in the seed. Day 0 is the stored control fit and is skipped unless `include_day0` is set (the
    reproduction gate refits it under the weekly row build).

    Args:
        e: Experiment 574's module, with the closure's patches and the weekly cut-offs installed.
        month: The fold.
        seeds: The seeds.
        arm: `W` or `P`.
        device: The torch device.
        include_day0: Also fit the day-0 cut-off.
        only_days: If given, fit only the cut-offs at these days (the hidden-power gate fits day 14).
        before_fit: Called with `month`, `day`, `seed` before each fit (the GSP driver names the
            loss-history file here).
        after_fit: Called with `month`, `day`, `seed`, and the log after each fit; returns extra
            log fields (the Primary driver copies the loss history here).
        clean: The cleaned power stack; defaults to `e.c.clean_stack()`.

    Returns:
        The fold's timing record: build seconds, row counts, and the seconds of each fit.
    """
    import torch  # ty: ignore[unresolved-import]

    started = time.monotonic()
    STATE["month"] = month
    stack = e.c.clean_stack() if clean is None else clean
    mr = e.k.build_month(month=month, clean=stack)
    g = e.k.GpuMonth(mr=mr, device=device)
    cuts = e.k.cutoffs(month=month, cadence=e.CADENCE)
    if cuts != mine.weekly_cutoffs(month=month):
        msg = f"{month}: the installed cut-offs are {cuts}, not the weekly ones"
        raise mine.IsolationError(msg)
    start = mine.month_start(month=month)
    record: dict[str, Any] = {
        "month": month, "arm": arm, "build_seconds": round(time.monotonic() - started, 2),
        "rows_built": len(mr.y), "n_base": int(mr.n_base), "cuts": [str(c) for c in cuts],
        "fits": [],
    }  # fmt: skip
    for seed in seeds:
        for i, cut in enumerate(cuts):
            day = mine.day_of(month=month, cut=cut)
            if (i == 0 and not include_day0) or (only_days is not None and day not in only_days):
                continue
            target = model_path(e=e, month=month, day=day, seed=seed)
            log_file = log_path(e=e, month=month, day=day, seed=seed)
            if target.exists() and log_file.exists():
                continue
            mine.assert_writable(path=target)
            fit_cut = start if arm == "P" else cut
            fit_seed = mine.placebo_seed(seed=seed, week=i) if arm == "P" else seed
            if before_fit is not None:
                before_fit(month=month, day=day, seed=fit_seed)
            t0 = time.monotonic()
            STATE["after_embargo"] = None
            model, log = e.fine_tune(g=g, month=month, cut=fit_cut, seed=fit_seed, device=device)
            seconds = round(time.monotonic() - t0, 2)
            target.parent.mkdir(parents=True, exist_ok=True)
            tmp = target.with_suffix(".tmp")
            torch.save(model.state_dict(), tmp)
            tmp.rename(target)
            after = last_embargo()
            extra = (
                {} if after_fit is None else after_fit(month=month, day=day, seed=fit_seed, log=log)
            )
            train_rows = max(after["train_rows"], 1) if after else 1
            log.update(
                {
                    "arm": arm,
                    "month": month,
                    "week": i,
                    "day": day,
                    "seed": seed,
                    "fit_seed": fit_seed,
                    "cut": cut.isoformat(),
                    "fit_cut": fit_cut.isoformat(),
                    "after_embargo": after,
                    "seconds": seconds,
                    "device": device,
                    "rows_newer_than_month_start": after["rows_newer_than_day0"] if after else None,
                    "share_train_rows_newer": (
                        after["train_rows_newer_than_day0"] / train_rows if after else None
                    ),
                    **extra,
                }
            )
            mine.atomic_json(obj=log, path=log_file)
            record["fits"].append({"seed": seed, "day": day, "seconds": seconds})
            print(
                f"{month} d{day} s{seed} (fit seed {fit_seed}): {log.get('epochs')} epochs, "
                f"{seconds} s, {log.get('rows')} rows, newest target {log.get('latest_valid')}",
                flush=True,
            )
    record["total_seconds"] = round(time.monotonic() - started, 2)
    del g, mr
    torch.cuda.empty_cache()
    return record


def selected_rows(*, test: Any, lo: int, hi: int) -> np.ndarray:
    """Return the positions of the test rows whose origin lies in `[lo, hi)` (microseconds)."""
    return np.nonzero((test.origin >= lo) & (test.origin < hi))[0]


def readout_windows(
    *, e: Any, f740: Any, month: str, seeds: list[int], windows: list[int],
    model_file_of: Callable[..., Path], out_dir: Path, device: str,
    whole_month_day: int | None = None, clean: np.ndarray | None = None, rows: str = "test",
) -> dict[str, Any]:  # fmt: skip
    """Read saved networks out at the 13 delivery levels on the rows of weekly windows.

    For each seed one Parquet file holds the keys, the 13 levels, the mixture mean, and `fit_day`
    (the day index of the fit that forecast the row), over the rows of the listed windows.

    Args:
        e: Experiment 574's module, with the closure's patches and the weekly cut-offs installed.
        f740: Experiment 740's fit module (`read_out`, `keys_frame`, `write_frame`).
        month: The fold.
        seeds: The seeds.
        windows: Window indices to read out (0 is the first week).
        model_file_of: Maps a keyword `day` index and `seed` to a saved network's path.
        out_dir: The folder of the output files, named `<month>_s<seed>.parquet`.
        device: The torch device.
        whole_month_day: If set, read the network of this day out on every origin of the month (the
            monthly control's read-out at day 0) instead of on weekly windows.
        clean: The cleaned power stack; defaults to `e.c.clean_stack()`.
        rows: `test` reads each window's test rows. `validation` (the smoke run) reads every network
            on the same early-stopping rows of the base fit, so that no test month is read.

    Returns:
        A record of the rows read out per window and seed.
    """
    import e00740_common as k740  # ty: ignore[unresolved-import]
    import polars as pl
    import torch  # ty: ignore[unresolved-import]

    STATE["month"] = month
    stack = e.c.clean_stack() if clean is None else clean
    mr = e.k.build_month(month=month, clean=stack)
    test = (
        e.data.build_test(month=month, standardiser=mr.base.standardiser)
        if rows == "test"
        else None
    )
    cuts = mine.weekly_cutoffs(month=month)
    spans: list[tuple[int, int, int]]
    if whole_month_day is not None:
        spans = [(whole_month_day, e.c.us(t=cuts[0]), e.c.us(t=mine.month_stop(month=month)))]
    else:
        spans = []
        for i in windows:
            lo, hi = e.k.window_of(month=month, cadence=e.CADENCE, index=i)
            spans.append((mine.day_of(month=month, cut=cuts[i]), lo, hi))
    record: dict[str, Any] = {"month": month, "rows": rows, "windows": {}}
    inputs = {}
    for day, lo, hi in spans:
        if test is not None:
            sel = selected_rows(test=test, lo=lo, hi=hi)
            x, primary, origin, valid = (
                test.x[sel],
                test.primary[sel],
                test.origin[sel],
                test.valid[sel],
            )
        else:
            sel = np.nonzero(mr.is_val[: mr.n_base])[0]
            x, primary = mr.x[sel], mr.primary[sel]
            origin, valid = mr.origin_us[sel], mr.valid_us[sel]
        inputs[day] = (
            x,
            primary,
            f740.keys_frame(e=e, primary=primary, origin=origin, valid=valid),
        )
    for seed in seeds:
        parts = []
        for day, _lo, _hi in spans:
            x, primary, keys = inputs[day]
            model = e.new_model(n_primaries=len(mr.base.target_mean)).to(device)
            model.load_state_dict(
                torch.load(model_file_of(day=day, seed=seed), map_location=device)
            )
            model.eval()
            model.table = e.CTX["table_ft"]
            q13, _q11, mixture_mean = f740.read_out(
                e=e, model=model, x=x, primary=primary, rows=mr.base, device=device
            )
            frame = keys.hstack(
                pl.DataFrame(q13, schema=list(k740.DELIVERY_COLUMNS), orient="row")
            ).with_columns(mean=pl.Series(mixture_mean), fit_day=pl.lit(day, dtype=pl.Int8))
            parts.append(frame)
            record["windows"][f"{day}_s{seed}"] = int(frame.height)
            del model
        f740.write_frame(frame=pl.concat(parts), target=out_dir / f"{month}_s{seed}.parquet")
        torch.cuda.empty_cache()
    del mr, test
    return record
