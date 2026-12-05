# ruff: noqa: E501, PLR0915
"""Experiment 759: the persistent-step bank, a prediction-only run on saved models (GPU).

Step `bankp` of `e00759_chain.sh`, run through `e00759_k1.py` in the predict phase, a copy of the
structure of experiment 591's `run_inject`. For each saved fit (refit and seed) it builds the
month's test rows once. Then, for each of `BANK_PASSES` passes, it adds a persistent step to the
cleaned readings of every Primary from the onset (day 7 of the refit month, 13:30 UTC) to the end of
the grid, rebuilds the 8 lag columns, checks that the lag times did not move, and forecasts. The
depth of Primary `p` in pass `r` is `BANK_DEPTHS[(p + r) % 3]` of capacity, with sign + for passes 0
to 2 and sign - for passes 3 to 5.

Each file `banks/persistent/<arm>/<refit>_r<r>_s<seed>.parquet` holds, per test row with at least one
shifted lag, the shift (share of capacity), whether the day lag and the week lag are at or after the
onset, and the median forecast from the observed lags and from the shifted lags. The model reads no
target, so the bank needs no truth. `e00759_banks.py` reads the files.
"""

import dataclasses
import os
from datetime import UTC, datetime
from typing import Any, Final

import e00759_common as paths
import numpy as np
import polars as pl
import torch  # ty: ignore[unresolved-import]
from e00667_export import KEYS  # ty: ignore[unresolved-import]

LAG_FIRST: Final[int] = 37
LAG_WIDTH: Final[int] = 8
MEDIAN_COLUMN: Final[str] = "q50"


def onset_index(*, e: Any, month: str) -> int:
    """Return the grid index of the bank's onset: day 7 of `month` at 13:30 UTC."""
    year, number = (int(v) for v in month.split("-"))
    moment = datetime(
        year, number, paths.BANK_ONSET_DAY, paths.BANK_ONSET_MINUTE // 60,
        paths.BANK_ONSET_MINUTE % 60, tzinfo=UTC,
    )  # fmt: skip
    return int((e.c.us(t=moment) - e.c.prep422.GRID_START_US) // e.c.prep422.STEP_US)


def pass_depths(*, pass_index: int, n_primaries: int) -> np.ndarray:
    """Return the signed depth of every Primary in a pass, as shares of capacity."""
    sign = 1.0 if pass_index < paths.BANK_PASSES // 2 else -1.0
    choice = (np.arange(n_primaries) + pass_index) % len(paths.BANK_DEPTHS)
    return sign * np.asarray(paths.BANK_DEPTHS)[choice]


def stepped_clean(*, clean: np.ndarray, onset: int, depths: np.ndarray) -> np.ndarray:
    """Return a copy of `clean` with each Primary's step added from `onset` to the end of the grid."""
    fixed = clean.copy()
    fixed[:, onset:] += depths[:, None]
    return fixed


def run(*, e: Any, arm: Any, passes: list[int] | None, device: str) -> None:
    """Forecast every pass of the persistent-step bank with the saved models of one arm.

    Args:
        e: Experiment 574's module (patched by `e00759_k1.py`).
        arm: Experiment 591's module (supplies `new_model`).
        passes: The passes to run; all `BANK_PASSES` when None.
        device: The torch device.
    """
    import e00578_common as k578  # ty: ignore[unresolved-import]

    assert os.environ.get("E00677_PHASE") == "predict", "the bank needs the scored window open"
    arm_name = os.environ["E00759_ARM"]
    todo_passes = list(range(paths.BANK_PASSES)) if not passes else list(passes)
    clean = e.c.clean_stack()
    sites = k578.sites()
    ts_of = dict(zip(sites["primary"].to_list(), sites["time_series_id"].to_list(), strict=True))
    for month in e.ARGS.months:
        cuts = e.k.cutoffs(month=month, cadence=e.CADENCE)
        assert len(cuts) == 1, f"the bank expects one cut-off day per month, found {len(cuts)}"
        mr = e.k.build_month(month=month, clean=clean)
        test = e.build_test(month=month, standardiser=mr.base.standardiser)
        e.CTX["on"] = False
        onset = onset_index(e=e, month=month)
        day_idx = test.x[:, 43].astype(np.int64)
        week_idx = test.x[:, 44].astype(np.int64)
        day_ok = test.x[:, 38] < 0.5
        week_ok = test.x[:, 41] < 0.5
        day_shifted = day_ok & (day_idx >= onset)
        week_shifted = week_ok & (week_idx >= onset)
        keep = day_shifted | week_shifted
        print(
            f"{month}: onset index {onset}; {int(keep.sum()):,} of {len(keep):,} test rows "
            f"have a shifted lag ({int(day_shifted.sum()):,} day, {int(week_shifted.sum()):,} week)",
            flush=True,
        )
        n_primaries = len(mr.base.target_mean)
        keys = pl.DataFrame(
            {
                "time_series_id": np.array([ts_of[int(i)] for i in test.primary], dtype=np.int64),
                "power_fcst_init_time": test.origin,
                "valid_time": test.valid,
                "day_shifted": day_shifted,
                "week_shifted": week_shifted,
                "primary_index": test.primary,
            }
        ).with_columns(
            pl.col("power_fcst_init_time").cast(pl.Datetime("us", "UTC")),
            pl.col("valid_time").cast(pl.Datetime("us", "UTC")),
        )
        keys = keys.filter(pl.Series(keep))
        for seed in e.ARGS.seeds:
            for i, cut in enumerate(cuts):
                day = e.f.day_of(month=month, cut=cut)
                model = arm.new_model(n_primaries=n_primaries).to(device)
                if paths.reads_stored_models(arm=arm_name, refit=month):
                    model_path = paths.stored_754_model_path(
                        tag=e.SPEC.tag, refit=month, day=day, seed=seed
                    )
                else:
                    model_path = e.model_file(tag=e.SPEC.tag, month=month, day=day, seed=seed)
                model.load_state_dict(torch.load(model_path, map_location=device))
                model.eval()
                lo, hi = e.k.window_of(month=month, cadence=e.CADENCE, index=i)
                base = e.window_frame(
                    model=model, test=test, mr=mr, lo=lo, hi=hi, flag=False, device=device
                )
                if base is None:
                    continue
                base_median = base.select(*KEYS, pl.col(MEDIAN_COLUMN).alias("median_base"))
                for r in todo_passes:
                    target = paths.persistent_bank_path(
                        arm=arm_name, refit=month, pass_index=r, seed=seed
                    )
                    if target.exists():
                        continue
                    depths = pass_depths(pass_index=r, n_primaries=n_primaries)
                    fixed = stepped_clean(clean=clean, onset=onset, depths=depths)
                    block = e.block_of(
                        clean=fixed, primary=test.primary, target_idx=test.target_idx,
                        origin_idx=test.origin_idx,
                    )  # fmt: skip
                    x = test.x.copy()
                    x[:, LAG_FIRST : LAG_FIRST + LAG_WIDTH] = block
                    assert np.array_equal(x[:, 43:45], test.x[:, 43:45]), (
                        "the step moved a lag time"
                    )
                    frame = e.window_frame(
                        model=model, test=dataclasses.replace(test, x=x), mr=mr, lo=lo, hi=hi,
                        flag=False, device=device,
                    )  # fmt: skip
                    assert frame is not None
                    stepped = frame.select(*KEYS, pl.col(MEDIAN_COLUMN).alias("median_step"))
                    shift = pl.Series("shift", depths[keys["primary_index"].to_numpy()])
                    out = (
                        keys.with_columns(shift)
                        .join(base_median, on=list(KEYS), how="inner")
                        .join(stepped, on=list(KEYS), how="inner")
                        .drop("primary_index")
                    )
                    paths.persistent_bank_path(
                        arm=arm_name, refit=month, pass_index=r, seed=seed
                    ).parent.mkdir(parents=True, exist_ok=True)
                    tmp = target.with_suffix(".tmp")
                    out.write_parquet(tmp)
                    tmp.rename(target)
                    print(f"{arm_name} bankp {month} r{r} s{seed}: {out.height:,} rows", flush=True)
                del model
        del mr, test
        torch.cuda.empty_cache()
