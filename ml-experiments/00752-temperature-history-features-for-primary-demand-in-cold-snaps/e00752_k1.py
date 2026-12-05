# ruff: noqa: ANN001, ANN002, ANN003, ANN201, ANN202, D103, E402, E501, I001, PT018
"""Experiment 752: stages 1, 2, and 3 of the step-5 network with 16 temperature-history columns.

README. This script runs stage 1 ("pretrain"), stage 2 ("step2"), stage 3 ("fit": train phase, then
"pfit": predict phase), and the smoke test's validation-row forecast ("valpred") of one arm (R1, TH,
or THP) at one refit month. It follows experiment 735 part 2's runner `e00735b_k1.py` (a copy of
experiment 677's `e00677_k1.py`) and, like it, imports `e00591_arm` with its module state patched,
so it executes on import and is run as a script. It relies on experiments 677 (`e00677_fold`), 574,
581, 591, 510, 437, 560, 707 (through `e00752_longwindow`), and on this experiment's `e00752_arms`,
`e00752_features`, `e00752_model`, `e00752_rows`, and `e00752_stage1`.

PYTHONPATH: source `ml-experiments/00524*/env.sh` from the worktree root. Set `DATA_PATH_INTERNAL`,
`E00677_ROOT` (this experiment's folder under `data/ml-experiments/`, or a scratch folder whose name
contains `00752`), `E00677_MONTH`, `E00677_SPAN=1`, `E00677_PHASE` (train or predict), `STATS677`
(experiment 704's `arms/drop/chains/5/<month>/work`, read only: the stored B1 statistics of its
CAMS-free arm), `E00752_ARM`, `E00752_GATE` (1 for the replay gate: experiment 677's own 730-day
window and inputs, arm R1), and `E00752_SMOKE` (1 caps every stage at one epoch). Use
`e00752_run.sh`, which sets all of them.

**Every arm trains stage 1 itself.** The weather encoder of TH and THP has 16 more inputs than the
encoder of experiment 677's stored stage 1. Stage 1 writes
`arms/k1_<ARM>_sp1/work/pretrained_P2/<month>_s<seed>.pt` and `<month>_s<seed>.tag.json` (the arm,
the sha256 of the weather encoder's state, and of the TH statistics), stage 2 reads it and writes
`step2/P5`, and stage 3 reads stage 2's file. Stage 1 re-derives the B1 statistics and asserts that
they equal experiment 704's stored `drop` file where it has one. Stage 1 also fits the TH statistics
(the mean and standard deviation of the 16 real columns on the fold's stage-1 rows) and writes
`work/stats/TH/<month>.npz`, which stages 2 and 3 and the scorer read.

**Row layout.** The 16 TH columns are input index 60 to 75, after the 14 B1 columns, and stage 3's
label columns follow them. The lag path pads the 16 slots with zeros. Marked patch blocks (search for
`E752 PATCH`) hold every change to the code of experiment 677 and 735 part 2.

**CAMS-free inputs.** Every arm is CAMS-free, as experiment 704's `drop` arm is:
`e00752_longwindow.patch_cams_zero` makes the pre-training rows carry 0.0 in `cams_prev_day_mean`
and `cams_prev_day_csi`, and the trailing tables are experiment 704's `drop` tables (the 730-day
window and the gate) or this experiment's long tables (CAMS at 0.0).

**The ENS window.** Outside the gate, `e00752_longwindow.install` makes stages 2 and 3 read the merged
raw rows of experiment 707's back-fill and experiment 677 when `e00752_arms.uses_backfill` holds.

Usage: python e00752_k1.py NAME {pretrain|step2|fit|valpred|dryrun} --months M --seeds S...
(`dryrun` runs on the CPU: it builds the month's training rows and test rows through the patched
pipeline, with `E00677_PHASE=predict`, and prints their shapes; it fits nothing.)
"""

import argparse
import hashlib as _hashlib
import json as _json2
import os
import sys
from pathlib import Path
from typing import Final as _Final

_p = argparse.ArgumentParser()
_p.add_argument("name")
_p.add_argument("command", choices=("fit", "pretrain", "step2", "valpred", "dryrun"))
_p.add_argument("--months", nargs="+", required=True)
_p.add_argument("--seeds", nargs="+", type=int, default=[0, 1])
MINE = _p.parse_args()
sys.argv = [
    "e00591_arm.py", "A1", "fit" if MINE.command in {"valpred", "dryrun"} else MINE.command,
    "--months", *MINE.months, "--seeds", *map(str, MINE.seeds),
]  # fmt: skip

import e00591_arm as arm  # ty: ignore[unresolved-import]
import numpy as np
import torch  # ty: ignore[unresolved-import]
from studies.sources import ML_EXPERIMENTS_DATA_DIR

import e00677_fold as fold  # ty: ignore[unresolved-import]

assert list(MINE.months) == [fold.FINAL_MONTH], "one process per fold month: set E00677_MONTH"

ROOT = (
    Path(os.environ["E00677_ROOT"])
    if os.environ.get("E00677_ROOT")
    else ML_EXPERIMENTS_DATA_DIR
    / "00752-temperature-history-features-for-primary-demand-in-cold-snaps"
)
# >>> E752 PATCH BEGIN (A: root assertion, arm, and code hash)
import dataclasses as _dc
import datetime as _dt

import e00752_arms as _arms
import e00752_features as _f
import e00752_longwindow as _lw
import e00752_model as _model
import e00752_rows as _rows
import e00752_stage1 as _stage1

E752_ROOT_TEXT: _Final = str(ROOT)
assert "00752" in E752_ROOT_TEXT and "00677" not in E752_ROOT_TEXT, ("set E00677_ROOT to experiment 752's folder", E752_ROOT_TEXT)  # fmt: skip
assert MINE.command != "dryrun" or "00752-dryrun" in E752_ROOT_TEXT or "00752-smoke" in E752_ROOT_TEXT, (
    "the dry run builds the scored month's test rows and writes a code-hash marker: set E00677_ROOT to a scratch folder named 00752-dryrun",
    E752_ROOT_TEXT,
)  # fmt: skip
E752_ARM: _Final = os.environ.get("E00752_ARM", "")
assert E752_ARM in _arms.ARMS, ("set E00752_ARM", E752_ARM)
assert MINE.name == f"k1_{E752_ARM}", (MINE.name, E752_ARM)
GPU_CAP_GB: _Final = float(os.environ.get("E00752_GPU_CAP_GB", "12"))
if (
    torch.cuda.is_available() and MINE.command != "dryrun"
):  # no CUDA context for the CPU-only dry run; at most two processes of this experiment share the GPU, each capped at 12 GB
    torch.cuda.set_per_process_memory_fraction(
        min(1.0, GPU_CAP_GB * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    )
E752_SMOKE: _Final = os.environ.get("E00752_SMOKE", "") == "1"
E752_GATE: _Final = os.environ.get("E00752_GATE", "") == "1"
assert not E752_GATE or (E752_ARM == "R1" and MINE.months == [_arms.GATE_MONTH]), (
    "the gate is R1 at 2026-02"
)
N_NEW: _Final = _arms.N_NEW[E752_ARM]
HASHED_FILES: _Final = tuple(
    Path(__file__).parent / n
    for n in (
        "e00752_k1.py", "e00752_arms.py", "e00752_features.py", "e00752_longwindow.py",
        "e00752_model.py", "e00752_rows.py", "e00752_stage1.py",
    )
)  # fmt: skip
E752_CODE_HASH: _Final = _hashlib.sha256(b"".join(f.read_bytes() for f in HASHED_FILES)).hexdigest()
"""The sha256 of this file and the six modules it imports from this folder, in this order; `e00752_run.sh` computes the same hash."""
# <<< E752 PATCH END (A: root assertion, arm, and code hash)
OUT = ROOT / "arms" / f"{MINE.name}_sp{fold.SPAN_MONTHS}"
"""One folder per scored span, so the monthly pilot and the quarterly fold never share fits."""
DOWN_WEIGHT = 0.5
DOWN_WEIGHT_DAYS = 7
E3_EMBARGO_DAYS = 7

e = arm.e
assert arm.LAMBDA == 0.0, "A1 has no auxiliary loss"
assert e.EMBARGO_DAYS == 3, "the base embargo is experiment 574's 3 days"
# >>> E752 PATCH BEGIN (B: the chain is this arm's own folder; nothing is read from experiment 677's stage 1)
arm.CHAIN = OUT / "work"
assert "00752" in str(arm.CHAIN) and "00677" not in str(arm.CHAIN)
STATS_READ: _Final = Path(os.environ["STATS677"]) / "stats" / "B1"
"""Experiment 704's stored `drop`-arm B1 statistics of the month (CAMS columns zero), read only; the variable keeps its old name."""
# <<< E752 PATCH END (B: the chain is this arm's own folder; nothing is read from experiment 677's stage 1)
fold.install(e, months=MINE.months)
# >>> E752 PATCH BEGIN (C: every command writes to this arm's own folder; the ENS window; B1 statistics)
e.WORK = OUT
e.W = OUT / "work"
_OWN_STATS: _Final = e.W / "stats" / "B1"
TH_STATS_DIR: _Final = e.W / "stats" / "TH"
if _arms.uses_backfill(month=MINE.months[0], gate=E752_GATE):
    _lw.install(e=e, window_days=_arms.window_days(month=MINE.months[0]))
    print("ENS window", _arms.window_days(month=MINE.months[0]), "days before the refit, merged back-fill rows", flush=True)  # fmt: skip
else:
    _lw.use_drop_tables()
    print("ENS window of experiment 677 (730 days, its own rows); experiment 704's CAMS-free tables", flush=True)  # fmt: skip


def _has_677_stats(*, month: str) -> bool:
    """Return True if experiment 704 stored `drop`-arm B1 statistics for the month.

    The replicate months have none.
    """
    return (STATS_READ / f"{month}.npz").exists()


def _stats_file(*, month: str):
    """Return where the month's B1 statistics are read.

    Stage 1 writes its own. Later stages read experiment 704's where it stored them, and this arm's
    own (which stage 1 wrote with experiment 677's code) for the replicate months.
    """
    own = MINE.command == "pretrain" or not _has_677_stats(month=month)
    return (_OWN_STATS if own else STATS_READ) / f"{month}.npz"


e.stats_file = _stats_file
arm.check_stats = lambda: None
# <<< E752 PATCH END (C: every command writes to this arm's own folder; the ENS window; B1 statistics)

# >>> E752 PATCH BEGIN (D: the arm's columns, network, and smoke cap)
_GRID_FIRST_US: _Final = e.c.prep422.GRID_START_US
_GRID_STEP_US: _Final = e.c.prep422.STEP_US
assert int(_f.GRID_START.timestamp() * 1e6) == _GRID_FIRST_US and _GRID_STEP_US == 1_800_000_000
_SOURCES: dict[str, _rows.ThSource] = {}


def source_for(month: str):
    """Return the month's `ThSource` (None for R1); statistics are loaded on the first use after stage 1."""
    if E752_ARM == "R1":
        return None
    if month not in _SOURCES:
        _SOURCES[month] = _rows.ThSource(arm=E752_ARM, refit=_arms.month_start(month=month))
        stats = TH_STATS_DIR / f"{month}.npz"
        if (
            MINE.command == "dryrun" and not stats.exists()
        ):  # no stage 1 yet: fit the statistics on random stage-1 rows, in the scratch root
            _rng = np.random.default_rng(752)
            _n = 200_000
            _first = int(
                (_dt.datetime(2023, 10, 1, tzinfo=_dt.UTC) - _f.GRID_START).total_seconds() // 1800
            )
            _last = (
                int((_arms.month_start(month=month) - _f.GRID_START).total_seconds() // 1800)
                - 48 * 8
            )
            _SOURCES[month].fit(raw=_SOURCES[month].stage1_raw(primary=_rng.integers(0, 16, _n), target_idx=_rng.integers(_first, _last, _n), real=True))  # fmt: skip
            _SOURCES[month].save_stats(path=stats)
            print("dry run: fitted TH statistics on 200,000 random rows ->", stats, flush=True)
        elif MINE.command != "pretrain":
            assert stats.exists(), ("stage 1 has not written the TH statistics", str(stats))
            _SOURCES[month].load_stats(path=stats)
    return _SOURCES[month]


if E752_SMOKE:
    e.SPEC = _dc.replace(e.SPEC, max_epochs=1)
assert e.SPEC.sched == "3sE" and e.SPEC.half_life == 90.0 and e.SPEC.pretrain_from == "P2"
assert e.SPEC.frozen, "stages 2 and 3 freeze the weather encoder"


def new_model_752(*, n_primaries: int, stage: str = "ft") -> torch.nn.Module:
    """Return experiment 677's network (R1) or the network whose weather encoder takes the 16 columns."""
    model = _model.make_network(
        n_primaries=n_primaries, stage=stage, n_knots=e.KNOTS, n_b1=e.N_B1, n_new=N_NEW
    )
    model.table = e.CTX.get(f"table_{stage}")  # ty: ignore[invalid-assignment]
    return model


e.new_model = new_model_752


def _th_block(*, mr_or_test, month: str, origin_idx, valid_idx, primary):
    """Return the standardised TH block of ENS rows.

    Also record the share of non-zero values and the unfilled rows.
    """
    src = source_for(month)
    raw = src.ens_raw(primary=primary, origin_idx=origin_idx, valid_idx=valid_idx)
    return src.scale(raw=raw)


def _with_columns(inner):
    """Wrap a month builder so that its rows carry the 16 columns after the B1 columns."""

    def build_month_columns(*, month, clean):
        mr = inner(month=month, clean=clean)
        if not N_NEW or e.PRETRAINING["on"]:
            return mr
        assert mr.x.shape[1] == 60, mr.x.shape
        origin_idx = ((mr.origin_us - _GRID_FIRST_US) // _GRID_STEP_US).astype(np.int64)
        valid_idx = ((mr.valid_us - _GRID_FIRST_US) // _GRID_STEP_US).astype(np.int64)
        assert (valid_idx > origin_idx).all()
        block = _th_block(
            mr_or_test=mr,
            month=month,
            origin_idx=origin_idx,
            valid_idx=valid_idx,
            primary=mr.primary,
        )
        assert block.shape == (len(mr.x), _f.N_TH) and np.isfinite(block).all()
        mr.x = np.concatenate([mr.x, block], axis=1)
        assert mr.x.dtype == np.float32 and mr.x.shape[1] == 60 + N_NEW, mr.x.shape
        e.CHECK["months"][month]["th_train"] = {
            "non_zero_share": dict(zip(_f.TH_COLUMNS, (block != 0).mean(axis=0).round(4).tolist(), strict=True)),
            "unfilled": dict(source_for(month).unfilled),
        }  # fmt: skip
        print(month, "TH columns appended; unfilled", source_for(month).unfilled, flush=True)
        return mr

    return build_month_columns


e.k.build_month = _with_columns(e.k.build_month)
arm._build_month_p5 = _with_columns(arm._build_month_p5)
"""Stage 3 builds rows through `arm.build_month_syn`, which calls `_build_month_p5`, so this wrapper is the one that counts there."""
_inner_build_test = e.data.build_test


def build_test_columns(*, month, standardiser):
    """Return the month's test rows with the 16 columns appended; None while the scored window is closed."""
    test = _inner_build_test(month=month, standardiser=standardiser)
    e.CTX["variants"] = {}
    if test is None or not N_NEW:
        return test
    assert test.x.shape[1] == 60, test.x.shape
    block = _th_block(
        mr_or_test=test, month=month, origin_idx=np.asarray(test.origin_idx, dtype=np.int64),
        valid_idx=np.asarray(test.target_idx, dtype=np.int64), primary=test.primary,
    )  # fmt: skip
    assert np.isfinite(block).all()
    e.CHECK["months"].setdefault(month, {})["th_test"] = {
        "non_zero_share": dict(zip(_f.TH_COLUMNS, (block != 0).mean(axis=0).round(4).tolist(), strict=True)),
    }  # fmt: skip
    joined = np.concatenate([test.x, block], axis=1)
    assert joined.dtype == np.float32, joined.dtype
    return _dc.replace(test, x=joined)


e.data.build_test = build_test_columns
# <<< E752 PATCH END (D: the arm's columns, network, and smoke cap)

if MINE.command in {"fit", "valpred", "dryrun"}:
    e.EMBARGO_DAYS = E3_EMBARGO_DAYS
    _select_rows = e.c.select_rows

    def select_rows(**kwargs):
        """Return experiment 510's rows, with the weights of the newest 7 days left after the embargo halved."""
        refit = _select_rows(**kwargs)
        rows, cutoff = kwargs["rows"], kwargs["cutoff"]
        age_days = (e.c.us(t=cutoff) - rows.valid_us[refit.index]) / e.c.DAY_US
        window = (age_days >= E3_EMBARGO_DAYS) & (age_days < E3_EMBARGO_DAYS + DOWN_WEIGHT_DAYS)
        weight = np.where(window, refit.weight * DOWN_WEIGHT, refit.weight).astype(np.float32)
        report = {
            **refit.report,
            "downweighted_rows": int(window.sum()),
            "embargo_days": E3_EMBARGO_DAYS,
        }
        return e.c.Refit(refit.index, refit.y, weight, refit.is_val, report)

    e.c.select_rows = select_rows

# >>> E752 PATCH BEGIN (E: code-hash marker and per-epoch loss history)
_marker = OUT / "work" / f"code_hash_{MINE.months[0]}.txt"
_existing = [
    *(OUT / "work" / "pretrained_P2").glob(f"{MINE.months[0]}_s*.pt"),
    *(OUT / "work" / "step2" / "P5").glob(f"{MINE.months[0]}_s*.pt"),
    *(OUT / "work" / "models" / "P5").glob(f"{MINE.months[0]}_d0_s*.pt"),
    *(OUT / "work" / "fits" / "P5").glob(f"{MINE.months[0]}_d0_s*.parquet"),
]
if _marker.exists():
    assert _marker.read_text().strip() == E752_CODE_HASH, (
        "the experiment 752 code changed since this arm and month were fitted: delete its outputs first",
        str(_marker),
    )
else:
    assert not _existing, ("outputs without a code-hash marker: delete them", str(_marker))
    _marker.parent.mkdir(parents=True, exist_ok=True)
    _marker_tmp = _marker.with_name(_marker.name + ".tmp")
    _marker_tmp.write_text(E752_CODE_HASH + "\n")
    _marker_tmp.replace(_marker)
print(
    "CODE HASH", E752_CODE_HASH, "ARM", E752_ARM, "gate", E752_GATE, "smoke", E752_SMOKE, flush=True
)
HIST = _stage1.History()
_write_history = _stage1.write_json
# <<< E752 PATCH END (E: code-hash marker and per-epoch loss history)


def _check_b1_stats(month: str) -> None:
    """Raise unless stage 1's B1 statistics for the month equal experiment 704's stored ones.

    The comparison covers experiment 704's `drop` statistics, where it has them.
    """
    if not _has_677_stats(month=month):
        print(
            month, "no stored B1 statistics of experiment 704; this arm's own are used", flush=True
        )
        return
    mine, stored = np.load(_OWN_STATS / f"{month}.npz"), np.load(STATS_READ / f"{month}.npz")
    assert np.array_equal(mine["mean"], stored["mean"]) and np.array_equal(mine["std"], stored["std"]), (
        "stage 1's B1 statistics differ from experiment 704's stored statistics", month,
    )  # fmt: skip


# >>> E752 PATCH BEGIN (H: the real-run stage gate of stages 2 and 3)
def _gated(*, inner, stage: int):
    """Wrap `e.train` of stage 2 or 3 with the stage gate, the stage-1 tag check, and the frozen-encoder check."""

    def train_gated(**kwargs):
        model, x = kwargs["model"], kwargs["x"]
        month, seed = f"{e.CTX['cut']:%Y-%m}", e.CTX["seed"]
        tag = e.pretrained_dir() / f"{month}_s{seed}.tag.json"
        src = source_for(month)
        _stage1.check_stage_tag(
            path=tag, arm=E752_ARM, model=model, source=src
        )  # after the load, before training
        _stage1.gate_stage(
            model=model, x=x, primary=kwargs["p"], is_val=kwargs["is_val"], stage=stage, month=month,
            seed=seed, out_dir=OUT / "work" / "checks", arm=E752_ARM,
        )  # fmt: skip
        result = inner(**kwargs)
        _stage1.check_stage_tag(
            path=tag, arm=E752_ARM, model=model, source=src
        )  # the frozen encoder did not move
        return result

    return train_gated


# <<< E752 PATCH END (H: the real-run stage gate of stages 2 and 3)

if MINE.command == "pretrain":
    # >>> E752 PATCH BEGIN (F1: stage 1 trains the arm's own network on ERA5 rows)
    _stage1.pretrain_arm(
        e=e, months=e.ARGS.months, seeds=e.ARGS.seeds, device="cuda", arm=E752_ARM,
        history_dir=OUT / "work" / "history_pre", smoke=E752_SMOKE, code_hash=E752_CODE_HASH,
        checks_dir=OUT / "work" / "checks", stats_dir=TH_STATS_DIR, check_b1_stats=_check_b1_stats,
        source_for=source_for,
    )  # fmt: skip
    print("PRETRAIN DONE", {a: v for a, v in e.CHECK.items() if a != "months"}, flush=True)
    # <<< E752 PATCH END (F1)
elif MINE.command == "step2":
    # >>> E752 PATCH BEGIN (F: stage 2 records its per-epoch loss history)
    _inner_row_nll_s2 = e.row_nll

    def row_nll_recorded_s2(*, out, z, p):
        nll = _inner_row_nll_s2(out=out, z=z, p=p)
        HIST.add(nll=nll)
        return nll

    e.row_nll = row_nll_recorded_s2
    _inner_train = e.train

    def train_recorded(**kwargs):
        """Train as before, and save the per-epoch loss history of this stage-2 fit."""
        HIST.reset()
        epochs, best = _inner_train(**kwargs)
        rows, stored_epoch = HIST.finish()
        assert len(rows) == epochs, (len(rows), epochs)
        assert abs(rows[stored_epoch - 1]["val_nll"] - best) < 1e-4, (rows[stored_epoch - 1], best)
        month, seed = f"{e.CTX['cut']:%Y-%m}", e.CTX["seed"]
        _write_history(
            path=OUT / "work" / "history_step2" / f"{month}_s{seed}.json",
            payload={
                "arm": E752_ARM, "stage": 2, "code_hash": E752_CODE_HASH, "max_epochs": e.SPEC.max_epochs,
                "epochs_run": epochs, "stored_epoch": stored_epoch, "val_nll": best, "history": rows,
            },
        )  # fmt: skip
        return epochs, best

    e.train = _gated(inner=train_recorded, stage=2)
    # <<< E752 PATCH END (F)
    e.step2(months=e.ARGS.months, seeds=e.ARGS.seeds, device="cuda")
    print("STEP2 DONE", {a: v for a, v in e.CHECK.items() if a != "months"}, flush=True)
elif MINE.command == "fit":
    e.row_nll = arm.row_nll
    # >>> E752 PATCH BEGIN (G: diagnostics, loss history, and a time log of stage 3; no change to the fit)
    _outer_select_rows = e.c.select_rows

    def select_rows_report(**kwargs):
        """Return the rows of the wrapped `select_rows`, with the total weight and effective rows in the report."""
        refit = _outer_select_rows(**kwargs)
        w64 = refit.weight.astype(np.float64)
        refit.report["total_weight"] = float(w64.sum())
        refit.report["effective_rows"] = float(w64.sum() ** 2 / (w64**2).sum())
        refit.report["arm752"] = E752_ARM
        return refit

    e.c.select_rows = select_rows_report
    _inner_row_nll = e.row_nll

    def row_nll_recorded(*, out, z, p):
        nll = _inner_row_nll(out=out, z=z, p=p)
        HIST.add(nll=nll)
        return nll

    e.row_nll = row_nll_recorded
    _inner_fine_tune = e.fine_tune

    def fine_tune_recorded(**kwargs):
        """Fine-tune as before, and save the per-epoch loss history beside the fit's log."""
        HIST.reset()
        model, log = _inner_fine_tune(**kwargs)
        rows, stored_epoch = HIST.finish()
        assert len(rows) == log["epochs"], (len(rows), log["epochs"])
        assert abs(rows[stored_epoch - 1]["val_nll"] - log["val_nll"]) < 1e-4
        day = e.f.day_of(month=kwargs["month"], cut=kwargs["cut"])
        path = OUT / "work" / "history" / f"{kwargs['month']}_d{day}_s{kwargs['seed']}.json"
        _write_history(
            path=path,
            payload={
                "arm": E752_ARM, "stage": 3, "code_hash": E752_CODE_HASH, "max_epochs": e.SPEC.max_epochs,
                "epochs_run": len(rows), "epochs_in_log": log["epochs"], "stored_epoch": stored_epoch,
                "val_nll_in_log": log["val_nll"], "history": rows,
            },
        )  # fmt: skip
        log["history_file"] = str(path)
        log["code_hash"] = E752_CODE_HASH
        log["stored_epoch"] = stored_epoch
        return model, log

    e.fine_tune = fine_tune_recorded
    e.train = _gated(inner=e.train, stage=3)
    # <<< E752 PATCH END (G)
    e.k.build_month = arm.build_month_syn
    e.k.GpuMonth = arm.AuxGpuMonth
    e.fit_arm(months=e.ARGS.months, seeds=e.ARGS.seeds, stress=False, limit=None, device="cuda")
    _checks_dir = OUT / "work" / "checks"
    _checks_dir.mkdir(parents=True, exist_ok=True)
    for _month in e.ARGS.months:
        for _seed in e.ARGS.seeds:
            _name = f"checks_fit_{_month}_{E752_ARM}_s{_seed}_{os.environ.get('E00677_PHASE', 'train')}.json"
            _checks_tmp = _checks_dir / (_name + ".tmp")
            _checks_tmp.write_text(
                _json2.dumps(
                    {
                        "month": _month, "arm": E752_ARM, "seed": _seed, "code_hash": E752_CODE_HASH,
                        "checks": {a: v for a, v in e.CHECK.items() if a != "months"},
                        "month_checks": e.CHECK["months"].get(_month, {}),
                    },
                    indent=1, default=str,
                )
            )  # fmt: skip
            _checks_tmp.replace(_checks_dir / _name)
    print("CHECKS PASSED", {a: v for a, v in e.CHECK.items() if a != "months"})
elif MINE.command == "valpred":
    # >>> E752 PATCH BEGIN (H: the smoke test's forecast of the stage-3 validation rows; the scored month stays closed)
    import polars as _pl

    e.k.build_month = arm.build_month_syn
    _clean = e.c.clean_stack()
    _month = MINE.months[0]
    _mr = e.k.build_month(month=_month, clean=_clean)
    _cut = e.c.month_start(month=_month)
    _refit = e.c.select_rows(rows=_mr, cutoff=_cut, half_life_days=e.SPEC.half_life)
    _refit = e.embargoed(mr=_mr, refit=_refit, cut=_cut)
    _val = _refit.index[_refit.is_val]
    print(f"{_month}: {len(_val):,} validation rows of stage 3", flush=True)
    for _seed in e.ARGS.seeds:
        _model_net = e.new_model(n_primaries=len(_mr.base.target_mean)).to("cuda")
        _model_net.load_state_dict(
            torch.load(
                e.model_file(tag=e.SPEC.tag, month=_month, day=0, seed=_seed), map_location="cuda"
            )
        )
        _model_net.eval()
        _model_net.table = e.CTX["table_ft"]
        _q = []
        for _a in range(0, len(_val), 65_536):
            _s = _val[_a : _a + 65_536]
            _x = torch.from_numpy(_mr.x[_s]).to("cuda")
            _p = torch.from_numpy(_mr.primary[_s]).to("cuda")
            _raw = e.c.serving_quantiles(model=_model_net, x=_x, p=_p, outlier=False)
            _mu = torch.from_numpy(_mr.base.target_mean).to("cuda")[_p][:, None]
            _sd = torch.from_numpy(_mr.base.target_std).to("cuda")[_p][:, None]
            _q.append(torch.sort(_raw * _sd + _mu, dim=1).values.float().cpu().numpy())
        _q = np.concatenate(_q)
        _frame = _pl.DataFrame(
            {
                "primary": _mr.primary[_val], "origin_us": _mr.origin_us[_val], "valid_us": _mr.valid_us[_val],
                "y": _mr.y[_val],
                **{f"q{i:02d}": _q[:, j] for j, i in enumerate((1, 5, 10, 25, 40, 50, 60, 75, 90, 95, 99))},
            }
        )  # fmt: skip
        _path = OUT / "work" / "valpred" / f"{_month}_d0_s{_seed}.parquet"
        _path.parent.mkdir(parents=True, exist_ok=True)
        _tmp = _path.with_suffix(".tmp")
        _frame.write_parquet(_tmp)
        _tmp.rename(_path)
        print("wrote", _path, _frame.height, "rows", flush=True)
        del _model_net
    # <<< E752 PATCH END (H)
elif MINE.command == "dryrun":
    # >>> E752 PATCH BEGIN (I: CPU dry run of the row builders; no network is built)
    _tensor_to = torch.Tensor.to

    def _to_cpu(self, *args, **kwargs):
        """Send every `.to("cuda")` of the pipeline's table attachment to the CPU.

        The dry run then needs no GPU.
        """
        args = tuple("cpu" if x == "cuda" else x for x in args)
        if kwargs.get("device") == "cuda":
            kwargs["device"] = "cpu"
        return _tensor_to(self, *args, **kwargs)  # ty: ignore[no-matching-overload]

    torch.Tensor.to = _to_cpu  # ty: ignore[invalid-assignment]
    if not _stats_file(
        month=MINE.months[0]
    ).exists():  # a replicate month, whose stage 1 has not run: borrow another month's statistics, for this dry run only
        _borrowed = (
            STATS_READ.parent.parent.parent.parent
            / "2025-11"
            / "work"
            / "stats"
            / "B1"
            / "2025-11.npz"
        )
        e.stats_file = lambda **_: _borrowed
        print("dry run: no B1 statistics of this month yet; borrowing", _borrowed, flush=True)
    e.k.build_month = arm.build_month_syn
    _month = MINE.months[0]
    _clean = e.c.clean_stack()
    _mr = e.k.build_month(month=_month, clean=_clean)
    print(f"{_month}: training rows {_mr.x.shape}, dtype {_mr.x.dtype}, finite {bool(np.isfinite(_mr.x).all())}", flush=True)  # fmt: skip
    import e00574_model as _mod  # ty: ignore[unresolved-import]

    _b1 = _mr.x[:, _mod.b1_cols(n_b1=e.N_B1)]
    print(f"{_month}: B1 columns, standard deviation of each: {np.round(_b1.std(axis=0), 3).tolist()}", flush=True)  # fmt: skip
    _test = e.data.build_test(month=_month, standardiser=_mr.base.standardiser)
    print(f"{_month}: test rows {None if _test is None else _test.x.shape}", flush=True)
    # <<< E752 PATCH END (I)
if torch.cuda.is_available():
    torch.cuda.empty_cache()
