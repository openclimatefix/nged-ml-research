"""Experiment 740: the per-arm wrapper over experiment 669's fit and fold code (GPU).

Each process installs one arm before experiment 669's closure is imported (`e00740_common`):
`E00669_ROOT` becomes the arm's root, and `e00633_common.redirect` points the observed power at
the arm's file, so every work file and every cache that holds power is the arm's own. The wrapper
then imports `e00669_fit` (which runs experiment 669's module-level set-up, including
`e00669_fold.install`), applies three patches, asserts the isolation rules, and runs one command:

- `e00574_fit.W560`, the cache of `e00560_data.raw_table` (the expected-weather table of the lag
  encoder), moves to `arm_X/inputs/w560`, because `raw_table` loads any existing cache without
  checking its length;
- `e00574_fit.train` becomes `recording_train`, a copy of it that also saves each epoch's training
  and validation loss (`loss_history/`), and that stops after one epoch in a smoke run;
- `e00511_common.build_month` is wrapped to record each fold's `target_mean`, `target_std`, pooled
  lag statistics, the share of D1's lags clipped at plus or minus 5, and a hash of the 37-column
  standardiser, into the checks file.

Commands:

- `import-check` (CPU): imports the closure under the arm, checks every imported attribute
  exists, runs the isolation asserts, and prints D1's `clean_stack()` mean (positive in arm R,
  negative in arm W). It refuses to run unless `E00740_ROOT` points outside the experiment's data
  folder, because importing the closure makes `e00611_pool.install`'s links under the arm's root.
- `testrows` (CPU): experiment 669's test matrices (`inputs/raw_test`) of the two GSP sites only,
  built from the arm's power.
- `pretrain-wt`, `step2`, `fit`, `assemble`: experiment 669's commands for the GSP group. With
  `--hidden` (one fold, seed 0) they run under `arm_X/hidden_gate` with `E00669_HIDE=1`, so
  experiment 669's fold code sets every power reading from the cutoff on to NaN.
- `readout`: reads the saved fine-tuned networks out at NGED's 13 delivery levels (and the 11
  research levels, checked against the stored forecasts), by bisection on the mixture CDF as
  `e00397_models.mixture_quantiles` does, on the test month or on the fold's validation rows.
  `--variants camszero` also reads arm R out with the two previous-day CAMS columns set to a raw
  value of zero.
- `hidden-compare`: reads the hidden run's network out on the real test rows and compares it with
  the arm's stored forecast (the leakage gate), and compares the two runs' weights and B1 scales.
- `origin-test` (CPU): asserts, on every test row, that the ENS run used was issued at or before
  the native origin, that every lag reading is at or before the origin minus 3.5 hours, and that
  the expected-weather run at each lag time was issued at or before the lag time.

Usage: python e00740_fit.py --arm {R|W} COMMAND [--months ...] [--seeds 0 1] [--smoke] [--hidden]
    [--rows {test|validation}] [--variants base camszero]
"""

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from types import ModuleType
from typing import Any, Final

import e00740_common as mine
import numpy as np

COMMANDS: Final[tuple[str, ...]] = (
    "import-check", "testrows", "pretrain-wt", "step2", "fit", "assemble", "readout",
    "hidden-compare", "origin-test",
)  # fmt: skip
GPU_COMMANDS: Final[frozenset[str]] = frozenset(
    {"pretrain-wt", "step2", "fit", "assemble", "readout", "hidden-compare"}
)
"""Commands of the fit phase: a real run needs the smoke review, a smoke run the code review."""
STAGE_OF: Final[dict[str, str]] = {"pretrain-wt": "pretrain", "step2": "step2", "fit": "finetune"}
CAMS_COLUMNS: Final[tuple[str, str]] = ("cams_prev_day_mean", "cams_prev_day_csi")
READOUT_CHUNK: Final[int] = 65_536
"""Rows per forward pass, as in `e00510_common.forecast_frame`, so the 11 levels match exactly."""
READOUT_MATCH: Final[float] = 1e-5
"""The largest allowed difference between the readout's 11 levels and the stored forecast."""
STATE: dict[str, Any] = {"stage": "", "month": "", "smoke": False, "history": None}
"""The running stage, the fold built last, the smoke flag, and the loss-history folder."""
CHECKS: dict[str, Any] = {"months": {}}
WEATHER_SAMPLE_ORIGINS: Final[int] = 5
"""Origins per site whose test-row weather the origin test compares with the summary files."""
WEATHER_SAMPLE_STRIDE: Final[int] = 97
"""Every 97th test row of a sampled origin is compared (a stride prime to 48 half-hours)."""


def parse_args() -> argparse.Namespace:
    """Parse the command line."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=COMMANDS)
    parser.add_argument("--arm", choices=mine.ARMS, required=True)
    parser.add_argument("--months", nargs="+", default=None)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(mine.SEEDS))
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--hidden", action="store_true")
    parser.add_argument("--rows", choices=("test", "validation"), default="test")
    parser.add_argument("--variants", nargs="+", choices=("base", "camszero"), default=["base"])
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.months is None:
        args.months = [mine.SMOKE_MONTH] if args.smoke or args.hidden else list(mine.MONTHS)
    if not set(args.months) <= set(mine.MONTHS):
        parser.error(f"unknown months {args.months}")
    if args.hidden and (
        args.command not in {"pretrain-wt", "step2", "fit"}
        or args.months != [mine.SMOKE_MONTH]
        or args.seeds != [mine.HIDDEN_GATE_SEED]
    ):
        parser.error("--hidden runs pretrain-wt, step2, or fit on one fold with seed 0")
    if "camszero" in args.variants and args.arm != "R":
        parser.error("the CAMS-zero check reads out arm R only")
    return args


def gate(*, args: argparse.Namespace) -> None:
    """Apply the review gate of the command."""
    if args.smoke and not mine.experiment_root().is_relative_to(mine.CODE_DIR.parents[1]):
        msg = "a smoke run writes under the repository's .claude/scratch; set E00740_ROOT there"
        raise mine.IsolationError(msg)
    if args.smoke and mine.under_data_dir(path=mine.experiment_root()):
        msg = "a smoke run must not write into the experiment's data folder"
        raise mine.IsolationError(msg)
    if args.command == "import-check":
        if mine.under_data_dir(path=mine.experiment_root()):
            msg = "import-check makes links under the arm's root; set E00740_ROOT to a scratch path"
            raise mine.GateError(msg)
        print("import-check writes only links under the scratch root: no review gate", flush=True)
    elif args.command in GPU_COMMANDS or args.command == "testrows":
        mine.require_marker(marker="code_review" if args.smoke else "smoke_review")
    else:
        mine.gate_phase(marker="code_review", smoke=args.smoke, writes=mine.experiment_root())


def load_closure(*, args: argparse.Namespace) -> ModuleType:
    """Import experiment 669's fit module for the GSP group under the installed arm."""
    command = args.command if args.command in STAGE_OF or args.command == "assemble" else "fit"
    saved = sys.argv
    sys.argv = [
        "e00669_fit.py", command, "--group", mine.GROUP, "--months", *args.months,
        "--seeds", *map(str, args.seeds),
    ]  # fmt: skip
    try:
        import e00669_fit as f669  # ty: ignore[unresolved-import]
    finally:
        sys.argv = saved
    return f669


def check_isolation(*, f669: ModuleType, arm: mine.ArmType, hidden: bool) -> None:
    """Assert every isolation rule of the plan; raise `IsolationError` on the first broken one."""
    import e00418_prep as prep418  # ty: ignore[unresolved-import]
    import e00611_pool as pool  # ty: ignore[unresolved-import]
    import e00633_common as k633  # ty: ignore[unresolved-import]
    import e00669_common as k  # ty: ignore[unresolved-import]
    import e00669_fold as fold  # ty: ignore[unresolved-import]
    import e00669_testrows  # ty: ignore[unresolved-import]  # noqa: F401 - imported for the attribute check

    missing = mine.missing_attributes(
        modules={name: sys.modules.get(name) for name in mine.IMPORTED_ATTRIBUTES}
    )
    e = f669.e
    root = Path(os.environ["E00669_ROOT"])
    work = root / "work" / mine.GROUP
    rules = {
        "every imported attribute exists": not missing,
        "e00669_common.ROOT is the arm's root": Path(k.ROOT) == root,
        "the hidden run has its own root": (root.name == "hidden_gate") == hidden,
        "e00669_fold.HIDE matches --hidden": bool(fold.HIDE) == hidden,
        "the arm's root is under the experiment root": root.is_relative_to(mine.experiment_root()),
        "e00669_fit.W is the arm's GSP work folder": Path(f669.W) == work,
        "e00574_fit.W and WORK are the arm's": Path(e.W) == work and Path(e.WORK) == root,
        "e00611_pool.WORK is the arm's root": Path(pool.WORK) == root,
        "the months are experiment 669's": tuple(k.MONTHS) == mine.MONTHS,
        "the tag is experiment 669's": k.TAG == mine.TAG == e.SPEC.tag,
        "pre-training matrices are the arm's links": Path(prep418.RAW_DIR) == work / "raw_pretrain",
        "training matrices are experiment 633's (weather only)": Path(e.prep.RAW_DIR)
        == Path(k633.ROOT) / "inputs" / "raw",
        "raw_table's cache is the arm's": Path(e.W560).is_relative_to(mine.arm_root(arm=arm)),
        "pre-trained weights go under the arm's root": Path(e.pretrained_dir()).is_relative_to(
            work
        ),
        "step-2 weights go under the arm's root": Path(
            e.step2_file(month=mine.SMOKE_MONTH, seed=0)
        ).is_relative_to(work),
        "fine-tuned weights go under the arm's root": Path(
            e.model_file(tag=mine.TAG, month=mine.SMOKE_MONTH, day=0, seed=0)
        ).is_relative_to(work),
        "B1 scales go under the arm's root": Path(
            e.stats_file(month=mine.SMOKE_MONTH)
        ).is_relative_to(work),
        "SHARED is outside the arm's root": not Path(k.SHARED).is_relative_to(root)
        and not root.is_relative_to(Path(k.SHARED)),
        "the lag clip is 5": float(e.prep.INPUT_CLIP_SD) == mine.LAG_CLIP_SD,
        "the lag cap is 3.5 hours": e.SPEC.cap_steps == e.lg.CAP_3_5H == 7,
        "the group is D1 then D6": pool.group_table()["site"].to_list() == ["D1", "D6"]
        and pool.group_table()["time_series_id"].to_list() == [mine.SERIES_28, mine.SERIES_27],
    }
    for site in ("D1", "D6"):
        link = work / "raw_pretrain" / f"{site}.npz"
        rules[f"{site}'s pre-training link points at experiment 564"] = link.is_symlink() and (
            "00564-pooled-primary-bsp-gsp-m2-reduced" in str(link.resolve())
        )
    broken = [rule for rule, holds in rules.items() if not holds]
    if missing:
        print("missing attributes:", missing, flush=True)
    if broken:
        msg = f"arm {arm}: isolation rules broken: {broken}"
        raise mine.IsolationError(msg)
    mine.assert_installed(arm=arm)
    print(f"arm {arm}: {len(rules)} isolation rules hold", flush=True)


def hide_from_cap(*, e: ModuleType, month: str) -> None:
    """Set every power reading from the cutoff minus 3 hours on to NaN in the hidden run.

    Experiment 669's fold code hides readings from the cutoff (the month's start) on. The network
    claims to read nothing newer than the cutoff minus 3.5 hours, so this hides from grid index
    `cut - 6` (cutoff minus 3 hours) on and keeps the reading at exactly `cut - 7`, which makes the
    hidden-power gate test the 3.5-hour claim.
    """
    c = e.c
    cut = int((c.us(t=c.month_start(month=month)) - c.prep422.GRID_START_US) // c.prep422.STEP_US)
    _clean_stack = c.clean_stack

    def clean_stack() -> np.ndarray:
        """Return experiment 669's hidden power stack with the 3.5-hour window also hidden."""
        clean = _clean_stack().copy()
        clean[:, cut - 6 :] = np.nan
        return clean

    c.clean_stack = clean_stack
    print(
        f"hidden run: power from grid index {cut - 6} (cutoff minus 3 hours) on is NaN", flush=True
    )


def recording_train(  # noqa: PLR0912, PLR0915 - a line-for-line copy of `e00574_fit.train`
    *, model: Any, x: Any, z: Any, w: Any, p: Any, is_val: Any, seed: int, lr: float,
    max_epochs: int, fresh_lr: float | None, frozen: bool, anchor: dict | None, lam: float,
    device: str,
) -> tuple[int, float]:  # fmt: skip
    """Train as `e00574_fit.train` does, and save each epoch's training and validation loss.

    The body is `e00574_fit.train` line for line. The additions are a running sum of the batch
    losses (detached, so no gradient or random draw changes), the per-epoch record, and the
    one-epoch limit of a smoke run. The reproduction gate (arm W against experiment 669's stored
    forecasts) tests that the copy trains as the original does.

    Args:
        model: The network to train.
        x: The input matrix.
        z: The standardised targets.
        w: The per-row loss weights.
        p: The per-row series index.
        is_val: The mask of early-stopping rows.
        seed: The random seed.
        lr: The learning rate.
        max_epochs: The most epochs to run.
        fresh_lr: The learning rate of a fresh mixer, or None.
        frozen: Whether the encoders are frozen.
        anchor: The weights the L2 penalty pulls towards, or None.
        lam: The weight of the L2 penalty.
        device: The torch device.

    Returns:
        The number of epochs run and the best validation negative log-likelihood.
    """
    import torch  # ty: ignore[unresolved-import]

    e = sys.modules["e00574_fit"]
    c = e.c
    if STATE["smoke"]:
        max_epochs = 1
    torch.manual_seed(seed)
    train_idx = torch.nonzero(~is_val).squeeze(1)
    val_idx = torch.nonzero(is_val).squeeze(1)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if len(val_idx) > c.VALIDATION_ROWS:
        pick = torch.randperm(len(val_idx), generator=generator)[: c.VALIDATION_ROWS]
        val_idx = val_idx[pick.to(device)]
    encoder_ids = {id(q) for part in (model.weather, model.datetime) for q in part.parameters()}
    if frozen:
        for part in (model.weather, model.datetime):
            for q in part.parameters():
                q.requires_grad_(False)
    fresh = list(model.mixer_ft.parameters()) if fresh_lr is not None else []
    fresh_ids = {id(q) for q in fresh}
    normal = [
        q
        for q in model.parameters()
        if id(q) not in fresh_ids and not (frozen and id(q) in encoder_ids)
    ]
    groups = [{"params": normal, "lr": lr}]
    if fresh:
        groups.append({"params": fresh, "lr": fresh_lr})
    optimiser = torch.optim.AdamW(groups, weight_decay=c.WEIGHT_DECAY)
    anchors = (
        {a: v.to(device) for a, v in anchor.items()} if anchor is not None and lam > 0 else None
    )
    best, best_state, stale, epochs = float("inf"), None, 0, 0
    history: list[dict[str, float]] = []
    for epoch in range(max_epochs):
        model.train()
        if frozen:
            model.weather.eval()
            model.datetime.eval()
        order = train_idx[torch.randperm(len(train_idx), device=device)]
        order = order[: int(c.ROW_FRACTION * len(order))]
        running = torch.zeros((), device=device)
        batches = 0
        for start in range(0, len(order), c.BATCH):
            b = order[start : start + c.BATCH]
            nll = e.row_nll(out=model(x[b], p[b]), z=z[b], p=p[b])
            loss = (w[b] * nll).sum() / w[b].sum()
            if hasattr(model, "penalty"):
                loss = loss + model.penalty()
            if anchors is not None:
                loss = loss + lam * sum(
                    ((q - anchors[a]) ** 2).sum()
                    for a, q in model.named_parameters()
                    if q.requires_grad
                )
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), c.GRAD_CLIP)
            optimiser.step()
            running = running + loss.detach()
            batches += 1
        model.eval()
        with torch.no_grad():
            val = float(
                torch.cat(
                    [
                        e.row_nll(out=model(x[i], p[i]), z=z[i], p=p[i])
                        for i in val_idx.split(c.BATCH * 2)
                    ]
                ).mean()
            )
        history.append({"epoch": epoch + 1, "train": float(running) / max(batches, 1), "val": val})
        epochs = epoch + 1
        if val < best - 1e-5:
            best, stale = val, 0
            best_state = {a: v.detach().clone() for a, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= c.PATIENCE:
                break
    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()
    for q in model.parameters():
        q.requires_grad_(True)
    save_history(seed=seed, history=history, best=best)
    return epochs, best


def save_history(*, seed: int, history: list[dict[str, float]], best: float) -> None:
    """Write one fit's loss history, with the epoch of the stored weights, atomically."""
    best_epoch = min(history, key=lambda h: h["val"])["epoch"]
    target = STATE["history"] / STATE["stage"] / f"{STATE['month']}_s{seed}.json"
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    body = {"best_epoch": best_epoch, "best_val": best, "smoke": STATE["smoke"], "epochs": history}
    temporary.write_text(json.dumps(body, indent=1))
    temporary.replace(target)


def standardiser_sha256(*, standardiser: Any) -> str:
    """Return a hash of the 37-column standardiser's means and standard deviations."""
    digest = hashlib.sha256()
    for part in (standardiser.mean, standardiser.std):
        digest.update(np.ascontiguousarray(np.asarray(part, dtype=np.float64)).tobytes())
    return digest.hexdigest()


def d1_clip_shares(*, e: ModuleType, mr: Any, clean: np.ndarray) -> dict[str, float]:
    """Return the share of D1's training-row day and week lags whose z-score reaches 5 or -5."""
    rows = mr.base
    train = ~rows.is_val
    day, week = e.lg.lag_indices(
        target_idx=rows.target_idx[train],
        origin_idx=rows.origin_idx[train],
        cap_steps=e.SPEC.cap_steps,
    )
    primary = rows.primary[train]
    stats = e.CTX["stats"]
    out = {}
    for j, (name, idx) in enumerate((("day", day), ("week", week))):
        raw = np.where(idx >= 0, clean[primary, np.clip(idx, 0, None)], np.nan)
        score = (raw - stats[j, 0]) / stats[j, 1]
        use = np.isfinite(score) & (primary == 0)
        out[name] = float((np.abs(score[use]) >= mine.LAG_CLIP_SD).mean())
    return out


def install_build_month_recorder(*, e: ModuleType, arm: mine.ArmType) -> None:
    """Wrap `e00511_common.build_month` so each built fold's statistics go into the checks file."""
    original = e.k.build_month

    def build_month(*, month: str, clean: np.ndarray) -> Any:
        """Build the fold's rows with experiment 574's code, then record the fold's statistics."""
        mr = original(month=month, clean=clean)
        STATE["month"] = month
        base = mr.base
        mine.assert_d1_sign(
            arm=arm, d1_mean=float(base.target_mean[0]), what=f"{month} target_mean"
        )
        CHECKS["months"].setdefault(month, {}).update(
            target_mean=base.target_mean.tolist(),
            target_std=base.target_std.tolist(),
            lag_mean_std=np.asarray(e.CTX.get("stats", np.full((2, 2), np.nan))).tolist(),
            share_d1_lags_clipped=d1_clip_shares(e=e, mr=mr, clean=clean),
            standardiser_sha256=standardiser_sha256(standardiser=base.standardiser),
            standardiser_columns=len(base.columns),
            train_rows=len(mr.y),
            unusable_targets=int(base.dropped),
        )
        return mr

    e.k.build_month = build_month


def record_b1_scales(*, e: ModuleType, months: list[str]) -> None:
    """Copy each fold's B1 means and standard deviations (from pre-training) into the checks."""
    for month in months:
        path = Path(e.stats_file(month=month))
        if path.exists():
            scales = np.load(path)
            CHECKS["months"].setdefault(month, {}).update(
                b1_mean=scales["mean"].tolist(), b1_std=scales["std"].tolist()
            )


def mixture_quantiles_at(*, log_w: Any, mean: Any, std: Any, levels: tuple[float, ...]) -> Any:
    """Return mixture quantiles at any levels, as `e00397_models.mixture_quantiles` does at 11.

    The bisection bounds and step count are experiment 397's (`Z_LIMIT`, `BISECTION_STEPS`).
    """
    import torch  # ty: ignore[unresolved-import]

    base = sys.modules["e00397_models"]
    target = torch.tensor(levels, dtype=mean.dtype, device=mean.device)
    w = log_w.exp()
    lo = torch.full((len(w), len(levels)), -base.Z_LIMIT, dtype=mean.dtype, device=mean.device)
    hi = torch.full_like(lo, base.Z_LIMIT)
    for _ in range(base.BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        zz = (mid[..., None] - mean[:, None, :]) / (std[:, None, :] * float(np.sqrt(2.0)))
        cdf = (w[:, None, :] * 0.5 * (1.0 + torch.erf(zz))).sum(-1)
        below = cdf < target
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    return 0.5 * (lo + hi)


def read_out(
    *, e: ModuleType, model: Any, x: np.ndarray, primary: np.ndarray, rows: Any, device: str
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the 13 delivery quantiles, the 11 research quantiles, and the mixture mean.

    All three are shares of capacity, unstandardised with the fold's per-series target mean and
    standard deviation, and each quantile row is sorted, as `e00510_common.forecast_frame` does.
    """
    import torch  # ty: ignore[unresolved-import]
    from contracts.common import DELIVERY_QUANTILES  # ty: ignore[unresolved-import]

    if [f"q{round(q * 100):02d}" for q in DELIVERY_QUANTILES] != list(mine.DELIVERY_COLUMNS):
        msg = f"the delivery levels are {DELIVERY_QUANTILES}"
        raise mine.IsolationError(msg)
    if tuple(e.base.LEVELS) != mine.RESEARCH_LEVELS:
        msg = f"experiment 397's levels are {e.base.LEVELS}"
        raise mine.IsolationError(msg)
    mu_all = torch.from_numpy(rows.target_mean).to(device)
    sd_all = torch.from_numpy(rows.target_std).to(device)
    parts13, parts11, parts_mean = [], [], []
    for a in range(0, len(x), READOUT_CHUNK):
        xb = torch.from_numpy(x[a : a + READOUT_CHUNK]).to(device)
        pb = torch.from_numpy(primary[a : a + READOUT_CHUNK]).to(device)
        with torch.no_grad():
            out = model(xb, pb)
            log_w, mean, std = e.base.mixture_parts(out=out.double(), components=e.c.COMPONENTS)
            q11 = e.base.mixture_quantiles(log_w=log_w, mean=mean, std=std)
            if a == 0:
                mine_11 = mixture_quantiles_at(
                    log_w=log_w, mean=mean, std=std, levels=mine.RESEARCH_LEVELS
                )
                if not torch.equal(mine_11, q11):
                    msg = "the free-level bisection does not reproduce experiment 397's 11 levels"
                    raise mine.IsolationError(msg)
            q13 = mixture_quantiles_at(
                log_w=log_w, mean=mean, std=std, levels=tuple(DELIVERY_QUANTILES)
            )
            mixture_mean = (log_w.exp() * mean).sum(-1)
        mu, sd = mu_all[pb][:, None], sd_all[pb][:, None]
        parts11.append(torch.sort(q11 * sd + mu, dim=1).values.float().cpu().numpy())
        parts13.append(torch.sort(q13 * sd + mu, dim=1).values.float().cpu().numpy())
        parts_mean.append((mixture_mean * sd[:, 0] + mu[:, 0]).float().cpu().numpy())
    return np.concatenate(parts13), np.concatenate(parts11), np.concatenate(parts_mean)


def cams_zero(*, e: ModuleType, month: str, x: np.ndarray) -> np.ndarray:
    """Return `x` with the two previous-day CAMS columns set to a raw value of zero.

    A raw zero is standardised with the fold's B1 scale, as `e00569_columns.Extras.scale` does, so
    the network reads what it would read if the CAMS value were zero (experiment 704's `drop`).
    """
    names = list(e.cols569.COLUMNS[e.SPEC.b1])
    if e.SPEC.b1 != "B1" or len(names) != e.N_B1_COLUMNS:
        msg = f"the B1 block has {e.N_B1_COLUMNS} columns, not the {len(names)} named"
        raise mine.IsolationError(msg)
    scales = np.load(e.stats_file(month=month))
    start = e.mod.b1_cols(n_b1=e.N_B1).start
    out = x.copy()
    for name in CAMS_COLUMNS:
        j = names.index(name)
        out[:, start + j] = (0.0 - scales["mean"][j]) / scales["std"][j]
    return out


def keys_frame(*, e: ModuleType, primary: np.ndarray, origin: np.ndarray, valid: np.ndarray) -> Any:
    """Return the forecast keys (series id, native origin, valid time) of rows."""
    import polars as pl

    ids = e.prep.primaries().sort("primary")["time_series_id"].to_numpy()
    return pl.DataFrame(
        {
            "time_series_id": pl.Series(ids[primary], dtype=pl.Int32),
            "power_fcst_init_time": pl.Series(origin).cast(pl.Datetime("us", "UTC")),
            "valid_time": pl.Series(valid).cast(pl.Datetime("us", "UTC")),
        }
    )


def write_frame(*, frame: Any, target: Path) -> None:
    """Write a Parquet file atomically."""
    target.parent.mkdir(parents=True, exist_ok=True)
    temporary = target.with_suffix(".tmp")
    frame.write_parquet(temporary)
    temporary.replace(target)


def stored_difference(*, frame: Any, stored: Path) -> float:
    """Return the largest absolute difference of the 11 levels from a stored forecast file."""
    import polars as pl

    keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
    old = pl.read_parquet(stored).with_columns(pl.col("time_series_id").cast(pl.Int32))
    joined = frame.join(old, on=keys, how="inner", suffix="_stored", validate="1:1")
    if joined.height != frame.height or joined.height != old.height:
        msg = f"the readout's rows differ from {stored}"
        raise mine.IsolationError(msg)
    diffs = joined.select(
        *[(pl.col(q) - pl.col(f"{q}_stored")).abs().max() for q in mine.RESEARCH_COLUMNS]
    )
    return float(np.max(diffs.to_numpy()))


def readout(
    *, f669: ModuleType, args: argparse.Namespace, model_dir: Path, out_suffix: str
) -> dict[str, float]:
    """Read the saved networks out at 13 and 11 levels, per fold and seed, and write Parquet.

    Test rows are the fold's month of daily origins (as `fit_arm` forecasts them); validation rows
    are the fold's early-stopping rows, which the smoke run scores instead of the test month.

    Args:
        f669: Experiment 669's fold module, installed for the arm.
        args: The parsed command line, with the months, seeds, and row set.
        model_dir: The folder of the saved fine-tuned networks.
        out_suffix: The suffix of the output files' folder.

    Returns:
        Per fold and seed, the largest difference of the 11 levels from the stored forecast (test
        rows only).
    """
    import polars as pl
    import torch  # ty: ignore[unresolved-import]

    e = f669.e
    clean = e.c.clean_stack()
    work = Path(f669.W)
    differences = {}
    suffix = out_suffix + ("_val" if args.rows == "validation" else "")
    for month in args.months:
        mr = e.k.build_month(month=month, clean=clean)
        if args.rows == "test":
            test = e.data.build_test(month=month, standardiser=mr.base.standardiser)
            lo, hi = e.k.window_of(month=month, cadence=e.CADENCE, index=0)
            sel = np.nonzero((test.origin >= lo) & (test.origin < hi))[0]
            x, primary = test.x[sel], test.primary[sel]
            origin, valid = test.origin[sel], test.valid[sel]
        else:
            sel = np.nonzero(mr.is_val)[0]
            x, primary = mr.x[sel], mr.primary[sel]
            origin, valid = mr.origin_us[sel], mr.valid_us[sel]
        inputs = {"base": x}
        if "camszero" in args.variants:
            inputs["camszero"] = cams_zero(e=e, month=month, x=x)
        keys = keys_frame(e=e, primary=primary, origin=origin, valid=valid)
        for seed in args.seeds:
            model = e.new_model(n_primaries=len(mr.base.target_mean)).to(args.device)
            state = torch.load(model_dir / f"{month}_d0_s{seed}.pt", map_location=args.device)
            model.load_state_dict(state)
            model.eval()
            model.table = e.CTX["table_ft"]
            for variant in args.variants:
                q13, q11, mixture_mean = read_out(
                    e=e, model=model, x=inputs[variant], primary=primary, rows=mr.base,
                    device=args.device,
                )  # fmt: skip
                name = ("" if variant == "base" else f"_{variant}") + suffix
                frame13 = keys.hstack(
                    pl.DataFrame(q13, schema=list(mine.DELIVERY_COLUMNS), orient="row")
                ).with_columns(mean=pl.Series(mixture_mean))
                frame11 = keys.hstack(
                    pl.DataFrame(q11, schema=list(mine.RESEARCH_COLUMNS), orient="row")
                )
                file = f"{month}_s{seed}.parquet"
                write_frame(frame=frame13, target=work / f"seed_preds13{name}" / mine.TAG / file)
                if name:
                    write_frame(frame=frame11, target=work / f"seed_preds{name}" / mine.TAG / file)
                if variant == "base" and args.rows == "test":
                    stored = work / "seed_preds" / mine.TAG / file
                    differences[f"{month}_s{seed}"] = stored_difference(
                        frame=frame11, stored=stored
                    )
                print(f"read out {variant} {month} s{seed}: {frame13.height:,} rows", flush=True)
            del model
        del mr
        torch.cuda.empty_cache()
    return differences


def hidden_compare(*, f669: ModuleType, args: argparse.Namespace, arm: mine.ArmType) -> None:
    """Run the leakage gate: the hidden-power run's network must forecast as the arm's network does.

    The hidden run trained with every power reading from the cutoff on set to NaN. If training read
    no reading at or after the cutoff, its weights, B1 scales, and forecasts equal the real run's up
    to GPU arithmetic, so the gate is the reproduction tolerance (1e-3 of capacity).
    """
    import torch  # ty: ignore[unresolved-import]

    e = f669.e
    hidden_work = mine.arm_root(arm=arm) / "hidden_gate" / "work" / mine.GROUP
    month, seed = mine.SMOKE_MONTH, mine.HIDDEN_GATE_SEED
    args.months, args.seeds, args.rows, args.variants = [month], [seed], "test", ["base"]
    differences = readout(
        f669=f669, args=args, model_dir=hidden_work / "models" / mine.TAG, out_suffix="_hidden"
    )
    work = Path(f669.W)
    weights = {}
    for label, real, hidden in (
        ("pretrain", Path(e.pretrained_dir()), hidden_work / f"pretrained_{e.SPEC.pretrain_from}"),
        ("step2", work / "step2" / mine.TAG, hidden_work / "step2" / mine.TAG),
        ("finetune", work / "models" / mine.TAG, hidden_work / "models" / mine.TAG),
    ):
        name = f"{month}_s{seed}.pt" if label != "finetune" else f"{month}_d0_s{seed}.pt"
        a = torch.load(real / name, map_location="cpu")
        b = torch.load(hidden / name, map_location="cpu")
        weights[label] = max(float((a[n].double() - b[n].double()).abs().max()) for n in a)
    real_b1 = np.load(e.stats_file(month=month))
    hidden_b1 = np.load(hidden_work / "stats" / "B1" / f"{month}.npz")
    result = {
        "largest_quantile_difference": differences,
        "largest_weight_difference": weights,
        "b1_scales_equal": bool(
            np.array_equal(real_b1["mean"], hidden_b1["mean"])
            and np.array_equal(real_b1["std"], hidden_b1["std"])
        ),
        "tolerance": mine.GATE_TOLERANCE,
    }
    result["passed"] = bool(
        max(differences.values()) <= mine.GATE_TOLERANCE and result["b1_scales_equal"]
    )
    CHECKS["hidden_gate"] = result
    print("hidden-power gate:", result, flush=True)
    if not result["passed"] and not args.smoke:
        msg = f"arm {arm}: the hidden-power gate failed: {result}"
        raise mine.IsolationError(msg)


def compare_weather(
    *, z: Any, run_origin: int, summary: Any, series: int, names: list[str], site: str
) -> int:
    """Assert that a few test rows' ENS columns equal the summary file of the run's issue date.

    Args:
        z: One site's test arrays.
        run_origin: The origin of the rows to sample.
        summary: The ENS summary table of the run's issue date.
        series: The time series ID of the site.
        names: The input matrix's column names.
        site: The site's name, for the error message.

    Returns:
        The number of values compared.
    """
    import polars as pl

    columns = [n for n in names if n.startswith(("mean_", "std_"))]
    rows = np.nonzero(z["origin"] == run_origin)[0][::WEATHER_SAMPLE_STRIDE]
    valid = pl.Series(z["valid"][rows]).cast(pl.Datetime("us", "UTC"))
    table = summary.filter(pl.col("time_series_id") == series).select("valid_time", *columns)
    keyed = pl.DataFrame({"valid_time": valid}).join(table, on="valid_time", how="left")
    expected = keyed.select(columns).to_numpy().astype(np.float64)
    seen = z["x"][rows][:, [names.index(c) for c in columns]].astype(np.float64)
    if not np.allclose(seen, expected, rtol=1e-5, atol=1e-5, equal_nan=False):
        msg = f"{site}: test-row weather differs from the summary file of its run's issue date"
        raise mine.IsolationError(msg)
    return int(seen.size)


def origin_test(*, f669: ModuleType) -> None:
    """Assert on every test row that the weather and the lags were known at the native origin."""
    import polars as pl

    e = f669.e
    k = sys.modules["e00669_common"]
    _, origin_table = e.d560.raw_table(source="ft", cache=Path(e.W560) / "expected")
    grid_start, step = e.c.prep422.GRID_START_US, e.c.prep422.STEP_US
    cap_us = int(3.5 * 3_600_000_000)
    delay = int(e.common.PUBLICATION_DELAY.total_seconds() * 1_000_000)
    report: dict[str, Any] = {}
    names, _, _ = e.prep.feature_names(scheme="summary")
    for row in e.prep.primaries().iter_rows(named=True):
        z = np.load(Path(k.ROOT) / "inputs" / "raw_test" / "summary" / f"{row['site']}.npz")
        origin, valid = z["origin"], z["valid"]
        origin_idx = (origin - grid_start) // step
        target_idx = (valid - grid_start) // step
        runs = np.unique(origin)
        sampled = set(runs[np.linspace(0, len(runs) - 1, WEATHER_SAMPLE_ORIGINS).astype(int)])
        compared = 0
        for run_origin in runs:
            issued = datetime.fromtimestamp((run_origin - delay) / 1e6, UTC)
            summary = pl.read_parquet(Path(e.prep.SUMMARY_DIR) / f"init={issued:%Y-%m-%d}.parquet")
            native = datetime.fromtimestamp(run_origin / 1e6, UTC)
            if not (summary["power_fcst_init_time"] == native).all() or issued > native:
                msg = f"{row['site']}: the ENS run for origin {native} was not issued by then"
                raise mine.IsolationError(msg)
            if run_origin in sampled:
                compared += compare_weather(
                    z=z, run_origin=run_origin, summary=summary, series=row["time_series_id"],
                    names=names, site=row["site"],
                )  # fmt: skip
        lags = e.lg.lag_indices(
            target_idx=target_idx, origin_idx=origin_idx, cap_steps=e.SPEC.cap_steps
        )
        shares = {}
        for name, idx in zip(("day", "week"), lags, strict=True):
            ok = idx >= 0
            lag_us = grid_start + idx[ok] * step
            if not (lag_us <= origin[ok] - cap_us).all():
                msg = f"{row['site']}: a {name} lag is newer than the origin minus 3.5 hours"
                raise mine.IsolationError(msg)
            run = origin_table[row["primary"], idx[ok]]
            have = run > 0
            if not (run[have] <= lag_us[have]).all():
                msg = f"{row['site']}: a {name} lag's expected-weather run is after the lag time"
                raise mine.IsolationError(msg)
            shares[name] = {"rows": int(ok.sum()), "weather_run_found": float(have.mean())}
        report[row["site"]] = {
            "rows": len(origin), "origins": len(runs), "lags": shares,
            "weather_values_matched_to_summary": compared,
        }  # fmt: skip
    CHECKS["origin_test"] = report
    print("origin-time test passed:", report, flush=True)


def write_checks(*, args: argparse.Namespace) -> None:
    """Write the command's checks file under the root it ran in."""
    root = Path(os.environ["E00669_ROOT"])
    name = f"{args.command}{'_hidden' if args.hidden else ''}_{args.rows}"
    target = (
        root / "checks" / f"{name}_{'-'.join(args.months)}_s{'-'.join(map(str, args.seeds))}.json"
    )
    target.parent.mkdir(parents=True, exist_ok=True)
    CHECKS.update(
        arm=args.arm, command=args.command, smoke=args.smoke, hidden=args.hidden,
        observed=mine.INSTALLED["observed"], written_utc=datetime.now(tz=UTC).isoformat(),
    )  # fmt: skip
    target.write_text(json.dumps(CHECKS, indent=1, default=str))
    print("wrote", target, flush=True)


def run_testrows(*, arm: mine.ArmType) -> None:
    """Build the arm's test matrices with experiment 669's code and the arm's power."""
    import e00087_fit_demand as fd  # ty: ignore[unresolved-import]
    import e00669_testrows as testrows  # ty: ignore[unresolved-import]

    k = sys.modules["e00669_common"]
    gsp_sites = tuple(mine.SITE_OF_SERIES[s] for s in (mine.SERIES_28, mine.SERIES_27))
    if not set(gsp_sites) <= set(k.NODE_SITES):
        msg = f"experiment 669's node sites {k.NODE_SITES} lack {gsp_sites}"
        raise mine.IsolationError(msg)
    k.NODE_SITES = gsp_sites  # ty: ignore[unresolved-attribute]
    testrows.main()
    _, arrays = fd._series_and_arrays()
    mine.assert_d1_sign(arm=arm, d1_mean=float(np.nanmean(arrays["D1"].power)), what="power array")


def run(*, args: argparse.Namespace) -> None:  # noqa: PLR0912, PLR0915 - one branch per command
    """Install the arm, import the closure, and run the command."""
    arm: mine.ArmType = args.arm
    gate(args=args)
    STATE["smoke"] = args.smoke
    if os.environ.get("E00669_HIDE", "0") == "1" and not args.hidden:
        msg = "E00669_HIDE=1 is set outside the hidden run"
        raise mine.IsolationError(msg)
    os.environ["E00669_HIDE"] = "1" if args.hidden else "0"
    hidden_root = mine.arm_root(arm=arm) / "hidden_gate" if args.hidden else None
    mine.install_arm(arm=arm, e00669_root=hidden_root)
    before = mine.shared_listing()
    started = time.monotonic()
    if args.command == "testrows":
        run_testrows(arm=arm)
        mine.assert_shared_unchanged(before=before)
        return
    f669 = load_closure(args=args)
    e = f669.e
    e.W560 = mine.arm_root(arm=arm) / "inputs" / "w560"
    if args.hidden and not (Path(e.W560) / "expected" / "expected_ft_cols.npy").exists():
        msg = "the hidden run reads the arm's expected-weather cache; run the arm's fits first"
        raise mine.IsolationError(msg)
    e.train = recording_train
    if args.hidden:
        hide_from_cap(e=e, month=args.months[0])
    STATE["history"] = Path(f669.W) / "loss_history"
    STATE["stage"] = STAGE_OF.get(args.command, args.command)
    install_build_month_recorder(e=e, arm=arm)
    check_isolation(f669=f669, arm=arm, hidden=args.hidden)
    clean = e.c.clean_stack()
    mine.assert_d1_sign(arm=arm, d1_mean=float(np.nanmean(clean[0])), what="clean_stack() row")
    del clean
    if args.command == "import-check":
        print(f"arm {arm}: import check passed", flush=True)
        mine.assert_shared_unchanged(before=before)
        return
    command = args.command
    if command == "pretrain-wt":
        e.pretrain_wt(device=args.device)
    elif command == "step2":
        e.step2(months=args.months, seeds=args.seeds, device=args.device)
    elif command == "fit":
        e.fit_arm(
            months=args.months, seeds=args.seeds, stress=False, limit=None, device=args.device
        )
    elif command == "assemble":
        f669.assemble()
    elif command == "readout":
        differences = readout(
            f669=f669, args=args, model_dir=Path(f669.W) / "models" / mine.TAG, out_suffix=""
        )
        CHECKS["readout_largest_difference_from_stored_11_levels"] = differences
        if differences and max(differences.values()) > READOUT_MATCH:
            msg = f"the 11-level readout differs from the stored forecasts: {differences}"
            raise mine.IsolationError(msg)
    elif command == "hidden-compare":
        hidden_compare(f669=f669, args=args, arm=arm)
    else:
        origin_test(f669=f669)
    record_b1_scales(e=e, months=args.months)
    CHECKS["fit_checks_of_e00574"] = {a: v for a, v in e.CHECK.items() if a != "months"}
    CHECKS["seconds"] = round(time.monotonic() - started, 1)
    write_checks(args=args)
    mine.assert_shared_unchanged(before=before)


def main() -> None:
    """Parse the arguments and run the command under the failure guard."""
    args = parse_args()
    phase = f"fit {args.command}{' hidden' if args.hidden else ''} {' '.join(args.months)}"
    raise SystemExit(mine.run_guarded(phase=phase, arm=args.arm, main=lambda: run(args=args)))


if __name__ == "__main__":
    main()
