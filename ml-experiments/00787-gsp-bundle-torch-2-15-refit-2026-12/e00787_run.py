# ruff: noqa: ANN001, ANN202, D103, E501
"""Experiment 787: run experiment 740's arm R fit and export code, refitted at a later time (GPU or CPU).

Experiment 740's scripts are imported unchanged (they are hashed by gates, so no file of theirs is
edited). This wrapper patches module-level state at run time, after `e00740_common.install_arm` has
installed arm R and before experiment 669's closure is imported:

- the output root: `E00740_ROOT` becomes this experiment's data folder, so arm R's root is
  `data/ml-experiments/00787-*/arm_R` and nothing under experiment 740's folder is written;
- the observed power: `arm_R/inputs/observed.parquet` is a link to experiment 774's grid, rebuilt from
  the cleaned table with series 28 right-signed (equal to experiment 740's arm R grid on every shared
  key; checked by `e00787_inputs.py check-observed`), and it runs to 2026-12-08 02:00 UTC;
- the inputs: experiment 633's root, frames folder, and extended-input folder (`E607`) point at
  `e00787_inputs.py`'s outputs and experiment 774's ERA5 table, and the grid ends 2026-12-31;
- the refit: `e00397_prep.refit_of` and `e00669_fold.month_start` return `E00787_REFIT_TIME` for the
  month 2026-12 (the first of the month for every other month), and the fold's month list is
  ("2026-12",);
- `E00787_TEST_FROM` (an ISO date, required; 2026-12-01), opens the scored window of the fold at
  that date, so the prediction pass of the export reaches origins before the refit time (as
  experiment 774 does);
- the manifest names experiment 787 and `model_release` is 2; the refit time and cut-off in the
  manifest are rewritten afterwards by `e00787_finalise.py`;
- `e00740_fit.stored_difference` returns 0.0, because experiment 669 stored no forecast for 2026-12.

Usage: python e00787_run.py {fit|bundle|mark} [the arguments of e00740_fit.py or
e00740_bundle.py]

Environment: `E00787_TEST_FROM`, `E00787_ROOT` (a scratch folder for a smoke run),
`E00787_REFIT_TIME` (e.g. 2026-12-08T00:00:00+00:00), `DATA_PATH_INTERNAL`.
"""

import os
import sys
from datetime import UTC, datetime
from pathlib import Path

from studies.sources import ML_EXPERIMENTS_DATA_DIR

ROOT = next(ML_EXPERIMENTS_DATA_DIR.glob("00787-*"))
E774_WORK = next(ML_EXPERIMENTS_DATA_DIR.glob("00774-*")) / "work"
GRID_END = datetime(2026, 12, 31, 23, 30, tzinfo=UTC)
MONTH = "2026-12"
REFIT_TIME = datetime.fromisoformat(os.environ["E00787_REFIT_TIME"])
assert REFIT_TIME.tzinfo is not None, REFIT_TIME
assert REFIT_TIME.strftime("%Y-%m") == MONTH, REFIT_TIME

ARM_ROOT = Path(os.environ.get("E00787_ROOT") or ROOT)
"""Where arm R's own files go: this experiment's data folder, or a scratch folder in a smoke run."""
os.environ["E00740_ROOT"] = str(ARM_ROOT)
import e00740_common as mine  # noqa: E402  # ty: ignore[import-not-found]

mine.MONTHS = (MONTH,)
mine.SMOKE_MONTH = MONTH
mine.REVIEWS_DIR = ROOT / "reviews"
"""Experiment 787's own review markers; experiment 740's hash scripts that edits since have changed."""
mine.NAME = "00787-gsp-bundle-torch-2-15-refit-2026-12"

_observed = mine.arm_root(arm="R") / "inputs" / "observed.parquet"
_observed.parent.mkdir(parents=True, exist_ok=True)
if not _observed.is_symlink():
    _observed.symlink_to(E774_WORK / "observed.parquet")
_raw_test = mine.arm_root(arm="R") / "inputs" / "raw_test"
if not _raw_test.exists():  # a smoke run under a scratch root reads the real test matrices
    _raw_test.symlink_to(ROOT / "arm_R" / "inputs" / "raw_test")

_original_install_arm = mine.install_arm


def _patch_closure() -> None:
    import e00397_prep as prep  # ty: ignore[import-not-found]
    import e00633_common as k633  # ty: ignore[import-not-found]
    import e00669_common as k  # ty: ignore[import-not-found]
    import e00669_fold as fold  # ty: ignore[import-not-found]

    k633.ROOT = ROOT
    k633.FRAMES = ROOT / "frames"
    k633.E607 = E774_WORK
    k633.GRID_END = GRID_END
    k633.redirect()
    k.MONTHS = (MONTH,)
    first_of_month_refit_of = prep.refit_of

    def refit_of(*, month: str) -> datetime:
        return REFIT_TIME if month == MONTH else first_of_month_refit_of(month=month)

    prep.refit_of = refit_of
    fold.month_start = lambda *, month: refit_of(month=month)  # ty: ignore[invalid-assignment]
    test_from = os.environ["E00787_TEST_FROM"]  # required: fit, readout, and export all read it
    if test_from:
        start = datetime.fromisoformat(test_from).replace(tzinfo=UTC)
        installed = fold.install

        def install(e, *, months, group):
            installed(e, months=months, group=group)
            inner_window = e.k.window_of
            inner_test = e._build_test

            def window_of(*, month, cadence, index):
                if month == MONTH:
                    return e.c.us(t=start), e.c.us(t=datetime(2027, 1, 1, tzinfo=UTC))
                return inner_window(month=month, cadence=cadence, index=index)

            def build_test(*, month, standardiser):
                # The test rows alone start at the first of the month, before the refit time.
                prep.refit_of = first_of_month_refit_of
                try:
                    return inner_test(month=month, standardiser=standardiser)
                finally:
                    prep.refit_of = refit_of

            e.k.window_of = window_of
            e._build_test = build_test

        fold.install = install  # ty: ignore[invalid-assignment]
    print("E00787 refit time", REFIT_TIME, "test from", test_from, flush=True)


def install_arm(*, arm, e00669_root=None) -> None:
    _original_install_arm(arm=arm, e00669_root=e00669_root)
    _patch_closure()


mine.install_arm = install_arm


def main() -> None:
    which, rest = sys.argv[1], sys.argv[2:]
    if which == "mark":  # python e00787_run.py mark MARKER VERDICT_FILE...
        import json

        for verdict in rest[1:]:
            assert Path(verdict).exists(), verdict
        mine.REVIEWS_DIR.mkdir(parents=True, exist_ok=True)
        body = {
            "scripts": mine.script_hashes(),
            "basis": rest[1:],
            "approved_by": "the maintainer, in chat on 2026-12-09",
            "written_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        }
        (mine.REVIEWS_DIR / f"{rest[0]}.json").write_text(json.dumps(body, indent=1))
        print("wrote marker", rest[0])
        return
    sys.argv = [f"e00740_{which}.py", *rest]
    if which == "fit":
        import e00740_fit as fit  # ty: ignore[import-not-found]

        fit.stored_difference = lambda **_: 0.0  # ty: ignore[invalid-assignment]
        fit.main()
    elif which == "bundle":
        import e00740_bundle as bundle  # ty: ignore[import-not-found]

        bundle.MODEL_RELEASE = 2
        bundle.main()
    else:
        msg = f"unknown command {which}"
        raise SystemExit(msg)


if __name__ == "__main__":
    main()
