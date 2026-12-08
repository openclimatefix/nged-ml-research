# ruff: noqa: E501
"""Experiment 759: experiment 574's training loop with per-epoch persistent steps and a history.

Step of the plan: stages 2 and 3 of the training chain (`e00759_chain.sh` runs it through
`e00759_run.py`). `train_loop` is a copy of `e00754_train.train_loop` (itself a copy of
`e00574_fit.train`) with two changes:

- a `steps` argument. With `steps=None` the loop is bit-identical to experiment 574's (the selftest
  checks it with stage-1 settings). With a `StepPlan`, each epoch starts by drawing the steps of
  `e00759_level.draw_epoch` per forecast run, and every batch adds each row's step to the day-lag
  column (37), the week-lag column (40), and the standardised target. The stored tensors `x` and `z`
  are never changed, and validation batches never get a step;
- a history with one record per epoch: the mean training loss, the validation negative
  log-likelihood, the rate, the seconds spent drawing steps, and the step statistics.

`with_row_context(base=...)` returns a subclass of experiment 511's `GpuMonth` whose
`refit_tensors` also stores a `RowContext` (the Primary, origin, lag grid indices, and lag
visibility of each row) in `ROW_CONTEXT["current"]`. `install(arm=...)` wraps
`e00677_fold.install`, which `e00759_k1.py` calls with experiment 574's module, so that `e.train`
becomes the replacement of `make_train`, and `e.pretrain_wt`, `e.step2`, and `e.fine_tune` set the
stage tag. Stage `pre` never draws steps.

`E00759_SMOKE_EPOCHS=n` caps every stage at `n` epochs. `--selftest` runs on the CPU with
synthetic data.
"""

import dataclasses
import functools
import json
import os
import sys
import time
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import e00759_common as paths
import e00759_level as level
import numpy as np
import torch  # ty: ignore[import-not-found]

IMPORTED_FROM_574: Final[tuple[str, ...]] = (
    "train",
    "pretrain_wt",
    "step2",
    "fine_tune",
    "row_nll",
    "c",
    "W",
    "CTX",
)
STAGE_NUMBER: Final[dict[str, int]] = {"step2": 2, "ft": 3}
ROW_CONTEXT: dict[str, level.RowContext] = {}
"""The row context of the most recent `refit_tensors` call of a wrapped `GpuMonth`."""
ROW_AUX: dict[str, np.ndarray | None] = {}
"""The (rows, 2) shifts of the temporary bank's synthetic events at each returned row's day and week
lag (experiment 591's `AUX` labels; NaN where the lag is missing), or None where the month has none."""
PATTERN_REFIT: Final[str] = "2025-11"
PATTERN_ARM: Final[str] = "P1"


@dataclass(frozen=True)
class StepPlan:
    """Everything `train_loop` needs to draw and apply the steps of one training run."""

    table: level.RunTable
    context: level.RowContext
    stage: int
    seed: int
    kind: paths.StepKind


def context_of(
    *, mr: Any, index: np.ndarray, x: torch.Tensor, is_val: torch.Tensor, lag_std: np.ndarray
) -> level.RowContext:
    """Return the `RowContext` of the rows that `refit_tensors` returned.

    Args:
        mr: Experiment 510's month rows.
        index: The rows of `mr` that the refit selected (`refit.index`).
        x: The returned input tensor, after block dropout.
        is_val: The returned validation flags.
        lag_std: The standard deviation of the day lag and the week lag (`CTX["stats"][:, 1]`).

    Returns:
        The context, one entry per returned row.
    """
    import e00574_fit as e  # ty: ignore[import-not-found]

    primary = np.asarray(mr.primary[index], dtype=np.int64)
    origin_idx = (
        (np.asarray(mr.origin_us[index], dtype=np.int64) - e.c.prep422.GRID_START_US)
        // e.c.prep422.STEP_US
    ).astype(np.int64)
    indices = x[:, list(paths.LAG_INDEX_COLUMNS)].detach().cpu().numpy().astype(np.int64)
    missing = x[:, [paths.DAY_MISSING_COLUMN, paths.WEEK_MISSING_COLUMN]].detach().cpu().numpy()
    return level.RowContext(
        primary=primary,
        origin_idx=origin_idx,
        day_idx=indices[:, 0],
        week_idx=indices[:, 1],
        day_visible=missing[:, 0] < 0.5,
        week_visible=missing[:, 1] < 0.5,
        is_val=is_val.detach().cpu().numpy().astype(bool),
        lag_std=np.asarray(lag_std, dtype=np.float64),
        target_std=np.asarray(mr.base.target_std, dtype=np.float64)[primary],
    )


def with_row_context(*, base: type) -> type:
    """Return a subclass of `base` whose `refit_tensors` also stores a `RowContext`.

    The context is stored in `ROW_CONTEXT["current"]`, aligned with the returned tensors.
    """

    class WithRowContext(base):  # ty: ignore[unsupported-base]
        """`base` that records, for every `refit_tensors` call, what each returned row is."""

        def refit_tensors(self, *, refit: Any, shift_z: np.ndarray | None = None) -> Any:
            """Return `base`'s tensors, and store their row context."""
            import e00574_fit as e  # ty: ignore[import-not-found]

            tensors = super().refit_tensors(refit=refit, shift_z=shift_z)
            context = context_of(
                mr=self.mr,
                index=refit.index,
                x=tensors["x"],
                is_val=tensors["v"],
                lag_std=np.asarray(e.CTX["stats"])[:, 1],
            )
            assert len(context.primary) == tensors["x"].shape[0], "context and tensors differ"
            ROW_CONTEXT["current"] = context
            aux = sys.modules.get("e00591_arm")
            labels = getattr(aux, "AUX", {}).get(id(self.mr)) if aux is not None else None
            ROW_AUX["current"] = None if labels is None else np.asarray(labels)[refit.index]
            return tensors

    WithRowContext.__name__ = f"WithRowContext{base.__name__}"
    return WithRowContext


GUARD: dict[str, Any] = {"primaries": set()}
"""The Primaries of the month under construction whose training standardiser was patched."""
SHORT_HISTORY_TEST_CUT_US: Final[int] = int(datetime(2025, 3, 1, tzinfo=UTC).timestamp() * 1e6)
"""Test rows of a patched Primary before this instant are dropped (they are never scored)."""


def guard_build_month(*, build: Callable[..., Any]) -> Callable[..., Any]:
    """Return `build` wrapped so that a Primary with no usable standardiser is patched.

    At the early refits some Primary has no ENS training row, so its target mean and standard
    deviation may be missing. No training row reads them, so the wrapper sets a non-finite mean to 0
    and a non-finite or zero standard deviation to 1, and writes the Primaries it patched to
    `guard_<month>.json` beside the chain's logs.
    """

    def guarded(*, month: str, clean: np.ndarray) -> Any:
        mr = build(month=month, clean=clean)
        mean = np.asarray(mr.base.target_mean)
        std = np.asarray(mr.base.target_std)
        bad = ~np.isfinite(mean) | ~np.isfinite(std) | (std <= 0)
        train_rows = np.bincount(
            mr.primary[~np.asarray(mr.is_val, dtype=bool)], minlength=len(mean)
        )
        GUARD["primaries"] = {int(i) for i in np.flatnonzero(bad)}
        if bad.any():
            mean[bad] = 0.0
            std[bad] = 1.0
        root = os.environ.get("E00677_ROOT")
        if root is not None:
            target = Path(root) / f"guard_{month}.json"
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                json.dumps(
                    {
                        "month": month,
                        "patched_primaries": sorted(GUARD["primaries"]),
                        "training_rows_per_primary": train_rows.tolist(),
                    }
                )
            )
        print(
            f"{month}: guard patched Primaries {sorted(GUARD['primaries'])}; "
            f"training rows per Primary {train_rows.tolist()}",
            flush=True,
        )
        return mr

    return guarded


def guard_build_test(*, e: Any, build: Callable[..., Any]) -> Callable[..., Any]:
    """Return `build` wrapped so that no sibling forecast is made and patched Primaries drop early rows.

    Experiment 574's `window_frame` also forecasts every entry of `CTX["variants"]` (the lags
    removed or aged), which this experiment does not use, so the wrapper empties the dictionary after
    the original builds the test rows. Test rows of a Primary patched by `guard_build_month` with a
    valid time before 2025-03-01 are dropped, because they are never scored.
    """

    def guarded(*, month: str, standardiser: Any) -> Any:
        test = build(month=month, standardiser=standardiser)
        e.CTX["variants"] = {}
        if test is None or not GUARD["primaries"]:
            return test
        drop = np.isin(test.primary, sorted(GUARD["primaries"])) & (
            test.valid < SHORT_HISTORY_TEST_CUT_US
        )
        if not drop.any():
            return test
        print(
            f"{month}: guard drops {int(drop.sum()):,} test rows of patched Primaries", flush=True
        )
        return dataclasses.replace(
            test, **{f.name: getattr(test, f.name)[~drop] for f in dataclasses.fields(test)}
        )

    return guarded


def pattern_record(*, plan: StepPlan, aux: np.ndarray | None) -> dict[str, object]:
    """Return the lag patterns of the first epoch's persistent steps and of the temporary bank's shifts.

    Both are taken over the training rows. The persistent patterns come from the first epoch's draw;
    the temporary patterns come from the non-zero entries of experiment 591's synthetic-event labels
    (`aux`). The record also holds `pattern_overlap`, the share of persistent-step rows whose lag
    pattern the temporary shifts also produce (NaN when `aux` is None).
    """
    draw_shifts, _ = draw_for_epoch(plan=plan, epoch=0, device="cpu")
    train = ~plan.context.is_val
    persistent = level.lag_patterns(
        day_shifted=draw_shifts["add_day"].numpy()[train] != 0,
        week_shifted=draw_shifts["add_week"].numpy()[train] != 0,
    )
    record: dict[str, object] = {"lag_patterns_persistent": persistent}
    if aux is None:
        record["lag_patterns_temporary"] = None
        record["pattern_overlap"] = float("nan")
        return record
    temporary = level.lag_patterns(
        day_shifted=((np.nan_to_num(aux[:, 0]) != 0) & plan.context.day_visible)[train],
        week_shifted=((np.nan_to_num(aux[:, 1]) != 0) & plan.context.week_visible)[train],
    )
    record["lag_patterns_temporary"] = temporary
    record["pattern_overlap"] = level.pattern_overlap(persistent=persistent, temporary=temporary)
    return record


def make_plan(
    *, context: level.RowContext, stage: int, seed: int, kind: paths.StepKind
) -> StepPlan:
    """Return the `StepPlan` of a stage-2 or stage-3 run from its row context."""
    table = level.build_run_table(
        primary=context.primary,
        origin_idx=context.origin_idx,
        day_idx=context.day_idx,
        week_idx=context.week_idx,
        day_visible=context.day_visible,
        week_visible=context.week_visible,
        is_val=context.is_val,
    )
    return StepPlan(table=table, context=context, stage=stage, seed=seed, kind=kind)


def draw_for_epoch(
    *, plan: StepPlan, epoch: int, device: str
) -> tuple[dict[str, torch.Tensor], dict[str, float]]:
    """Draw one epoch's steps and return the row shifts on the device and the epoch's statistics.

    Args:
        plan: The run's step plan.
        epoch: The epoch's number.
        device: The torch device that receives the row shifts.

    Returns:
        The row shifts on the device, and the epoch's statistics.

    Raises:
        RuntimeError: In the predict phase, where no step may be drawn.
    """
    if os.environ.get("E00677_PHASE") == "predict":
        msg = "a step was drawn in the predict phase"
        raise RuntimeError(msg)
    started = time.perf_counter()
    base = [plan.seed, plan.stage, epoch]
    rng = np.random.default_rng([*base, paths.STEP_SEED_TAG])
    placebo_rng = (
        np.random.default_rng([*base, paths.PLACEBO_SEED_TAG]) if plan.kind == "placebo" else None
    )
    draw = level.draw_epoch(table=plan.table, rng=rng, placebo_rng=placebo_rng, kind=plan.kind)
    ctx = plan.context
    shifts = level.row_shifts(
        table=plan.table,
        draw=draw,
        day_idx=ctx.day_idx,
        week_idx=ctx.week_idx,
        day_visible=ctx.day_visible,
        week_visible=ctx.week_visible,
        is_val=ctx.is_val,
        lag_std=ctx.lag_std,
        target_std=ctx.target_std,
    )
    statistics = level.epoch_statistics(table=plan.table, draw=draw, shifts=shifts)
    on_device = {
        "add_day": torch.from_numpy(shifts.add_day).to(device),
        "add_week": torch.from_numpy(shifts.add_week).to(device),
        "add_z": torch.from_numpy(shifts.add_z).to(device),
    }
    statistics["step_draw_seconds"] = time.perf_counter() - started
    return on_device, statistics


def train_loop(  # noqa: PLR0912, PLR0915
    *,
    e: Any,
    model: torch.nn.Module,
    x: torch.Tensor,
    z: torch.Tensor,
    w: torch.Tensor,
    p: torch.Tensor,
    is_val: torch.Tensor,
    seed: int,
    lr: float,
    max_epochs: int,
    fresh_lr: float | None,
    frozen: bool,
    anchor: dict | None,
    lam: float,
    device: str,
    snapshots: list | None = None,
    steps: StepPlan | None = None,
) -> tuple[int, float, list[dict[str, float]]]:
    """Return `(epochs, kept validation NLL, history)` after training `model` in place.

    The arguments up to `device` are those of `e00574_fit.train`. With `steps=None` the model's
    final weights equal that function's bit for bit. Early stopping keeps the epoch with the lowest
    validation loss (patience `c.PATIENCE`).

    Args:
        e: Experiment 574's module (its `c` constants and `row_nll` are read at call time).
        model: The network; on return it holds the kept epoch's weights, in evaluation mode.
        x: Inputs.
        z: Standardised targets.
        w: Row weights.
        p: Primary index per row.
        is_val: Validation-row flags.
        seed: The seed of the batch order, validation subsample, and torch's global state.
        lr: The rate of every group but the fresh mixer's.
        max_epochs: The epoch cap.
        fresh_lr: The fresh mixer's rate, or None.
        frozen: Whether the weather and date-time encoders are frozen.
        anchor: Weights that an L2 penalty pulls toward, or None.
        lam: The penalty's weight.
        device: The torch device.
        snapshots: A test hook; if a list, each epoch's cloned weights are appended to it.
        steps: The persistent steps to inject into every training batch, or None for none.

    Returns:
        The number of epochs run, the validation loss of the kept epoch, and one record per epoch.
    """
    c = e.c
    torch.manual_seed(seed)
    train_idx = torch.nonzero(~is_val).squeeze(1)
    val_idx = torch.nonzero(is_val).squeeze(1)
    generator = torch.Generator(device="cpu").manual_seed(seed)
    if len(val_idx) > c.VALIDATION_ROWS:
        pick = torch.randperm(len(val_idx), generator=generator)[: c.VALIDATION_ROWS]
        val_idx = val_idx[pick.to(device)]
    encoder_ids = {id(q) for part in (model.weather, model.datetime) for q in part.parameters()}  # ty: ignore[missing-attribute, missing-union-attribute]
    if frozen:
        for part in (model.weather, model.datetime):
            for q in part.parameters():  # ty: ignore[missing-attribute, missing-union-attribute]
                q.requires_grad_(False)
    fresh = list(model.mixer_ft.parameters()) if fresh_lr is not None else []  # ty: ignore[missing-attribute, missing-union-attribute]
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
    clip = paths.INPUT_CLIP_SD
    best, best_state, best_epoch, stale, epochs = float("inf"), None, 0, 0, 0
    history: list[dict[str, float]] = []
    for epoch in range(max_epochs):
        model.train()
        if frozen:
            model.weather.eval()  # ty: ignore[missing-attribute, missing-union-attribute]
            model.datetime.eval()  # ty: ignore[missing-attribute, missing-union-attribute]
        shifts: dict[str, torch.Tensor] | None = None
        statistics: dict[str, float] = {}
        if steps is not None:
            shifts, statistics = draw_for_epoch(plan=steps, epoch=epoch, device=device)
        order = train_idx[torch.randperm(len(train_idx), device=device)]
        order = order[: int(c.ROW_FRACTION * len(order))]
        loss_sum = torch.zeros((), device=device)
        weight_sum = torch.zeros((), device=device)
        for start in range(0, len(order), c.BATCH):
            b = order[start : start + c.BATCH]
            if shifts is None:
                out = model(x[b], p[b])
                zb = z[b]
            else:
                xb = x[b]
                xb[:, paths.DAY_LAG_COLUMN] = (
                    xb[:, paths.DAY_LAG_COLUMN] + shifts["add_day"][b]
                ).clamp(-clip, clip)
                xb[:, paths.WEEK_LAG_COLUMN] = (
                    xb[:, paths.WEEK_LAG_COLUMN] + shifts["add_week"][b]
                ).clamp(-clip, clip)
                out = model(xb, p[b])
                zb = z[b] + shifts["add_z"][b]
            nll = e.row_nll(out=out, z=zb, p=p[b])
            batch_sum = (w[b] * nll).sum()
            loss = batch_sum / w[b].sum()
            loss_sum += batch_sum.detach()
            weight_sum += w[b].sum().detach()
            if hasattr(model, "penalty"):
                loss = loss + model.penalty()  # ty: ignore[not-callable]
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
        epochs = epoch + 1
        history.append(
            {
                "epoch": epochs,
                "train_loss": float(loss_sum / weight_sum.clamp_min(1e-30)),
                "val_nll": val,
                "rate_end": float(optimiser.param_groups[0]["lr"]),
                **statistics,
            }
        )
        if snapshots is not None:
            snapshots.append({a: v.detach().clone() for a, v in model.state_dict().items()})
        if val < best - 1e-5:
            best, stale, best_epoch = val, 0, epochs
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
    for record in history:
        record["kept"] = float(record["epoch"] == best_epoch)
    return epochs, best, history


def history_file(*, arm: paths.ArmName, stage: paths.StageName, seed: int) -> Path | None:
    """Return this process's history path for a stage and seed, or None outside a refit's chain."""
    refit = os.environ.get("E00677_MONTH")
    if refit is None:
        return None
    return paths.history_path(arm=arm, stage=stage, refit=refit, seed=seed)


def write_history(
    *,
    arm: paths.ArmName,
    stage: paths.StageName,
    seed: int,
    settings: dict[str, object],
    records: list[dict[str, float]],
    kept_val: float,
) -> None:
    """Write one run's history atomically; in the predict phase never overwrite an existing file."""
    target = history_file(arm=arm, stage=stage, seed=seed)
    if target is None:
        return
    if os.environ.get("E00677_PHASE") == "predict" and target.exists():
        return
    kept = [r["epoch"] for r in records if r["kept"]]
    body = {
        "arm": arm,
        "stage": stage,
        "refit": os.environ.get("E00677_MONTH"),
        "seed": seed,
        **settings,
        "epochs": len(records),
        "kept_epoch": int(kept[0]),
        "kept_val_nll": kept_val,
        "records": records,
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    tmp = target.with_suffix(".tmp")
    tmp.write_text(json.dumps(body, indent=1))
    tmp.rename(target)


class StageTag:
    """The stage that the wrapped experiment-574 function is running (None outside every stage)."""

    stage: paths.StageName | None = None


def make_train(*, e: Any, arm: paths.ArmName) -> Callable[..., tuple[int, float]]:
    """Return the replacement of `e.train` for an arm: same signature, returns `(epochs, best)`."""
    settings = paths.ARMS[arm]
    if settings.m2:
        msg = f"arm {arm} needs M2's input, which no network wiring supplies yet"
        raise NotImplementedError(msg)

    def train(*, seed: int, lr: float, max_epochs: int, **kwargs: Any) -> tuple[int, float]:
        stage = StageTag.stage
        if stage is None:
            msg = "train was called outside pretrain_wt, step2, and fine_tune"
            raise RuntimeError(msg)
        plan: StepPlan | None = None
        if stage != "pre" and settings.steps != "none":  # stage 1 never takes steps
            context = ROW_CONTEXT.get("current")
            if context is None:
                msg = "no row context: wrap the GpuMonth with `with_row_context` first"
                raise RuntimeError(msg)
            x = kwargs["x"]
            if len(context.primary) != x.shape[0]:
                msg = f"row context has {len(context.primary)} rows, the tensors {x.shape[0]}"
                raise AssertionError(msg)
            is_val = kwargs["is_val"].detach().cpu().numpy().astype(bool)
            assert np.array_equal(is_val, context.is_val), "validation flags differ from context"
            plan = make_plan(
                context=context, stage=STAGE_NUMBER[stage], seed=seed, kind=settings.steps
            )
        extra: dict[str, object] = {}
        if (
            plan is not None
            and arm == PATTERN_ARM
            and stage == "ft"
            and os.environ.get("E00677_MONTH") == PATTERN_REFIT
            and os.environ.get("E00677_PHASE") != "predict"
        ):
            extra = pattern_record(plan=plan, aux=ROW_AUX.get("current"))
        if os.environ.get("E00759_SMOKE_EPOCHS"):
            max_epochs = int(os.environ["E00759_SMOKE_EPOCHS"])  # the smoke run: few epochs
        epochs, kept_val, history = train_loop(
            e=e, seed=seed, lr=lr, max_epochs=max_epochs, steps=plan, **kwargs
        )
        write_history(
            arm=arm,
            stage=stage,
            seed=seed,
            settings={"rate": lr, "steps": settings.steps if plan is not None else "none", **extra},
            records=history,
            kept_val=kept_val,
        )
        return epochs, kept_val

    return train


def tagged(*, function: Callable[..., Any], stage: paths.StageName) -> Callable[..., Any]:
    """Return `function` run with the stage tag set to `stage`."""

    @functools.wraps(function)
    def wrapper(*args: Any, **kwargs: Any) -> Any:
        StageTag.stage = stage
        try:
            return function(*args, **kwargs)
        finally:
            StageTag.stage = None

    return wrapper


def install_into(*, e: Any, arm: paths.ArmName) -> None:
    """Patch experiment 574's module `e` for an arm (see the module docstring)."""
    missing = [name for name in IMPORTED_FROM_574 if not hasattr(e, name)]
    if missing:
        msg = f"experiment 574's module lacks {missing}"
        raise AttributeError(msg)
    e.train = make_train(e=e, arm=arm)
    e.pretrain_wt = tagged(function=e.pretrain_wt, stage="pre")
    e.step2 = tagged(function=e.step2, stage="step2")
    e.fine_tune = tagged(function=e.fine_tune, stage="ft")
    print(f"E00759 arm {arm}: {paths.ARMS[arm]}", flush=True)


def install(*, arm: paths.ArmName) -> None:
    """Arrange for `install_into` to run when `e00759_k1.py` calls `e00677_fold.install(e, ...)`.

    Experiment 574's module parses the command line when it is imported, so it cannot be imported
    here; `e00759_k1.py` imports it, then passes it to `e00677_fold.install`, which this wraps.
    """
    import e00677_fold as fold  # ty: ignore[import-not-found]

    original = fold.install

    def install_fold(e: Any, **kwargs: Any) -> None:
        original(e, **kwargs)
        install_into(e=e, arm=arm)

    fold.install = install_fold  # ty: ignore[invalid-assignment]


# ------------------------------------------------------------------------------ selftest

TOY_COLUMNS: Final[int] = 45


class Toy(torch.nn.Module):
    """A small network with the attributes the loop reads: `weather`, `datetime`, `mixer_ft`."""

    def __init__(self) -> None:
        """Build the layers."""
        super().__init__()
        self.weather = torch.nn.Linear(TOY_COLUMNS, 4)
        self.datetime = torch.nn.Linear(TOY_COLUMNS, 4)
        self.mixer_ft = torch.nn.Linear(8, 1)
        self.drop = torch.nn.Dropout(0.1)

    def forward(self, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Return one output per row."""
        h = torch.cat([self.weather(x), self.datetime(x)], dim=1)
        return self.mixer_ft(self.drop(torch.tanh(h))).squeeze(1)


def toy_data(
    *, rows: int = 3000, per_run: int = 5
) -> tuple[dict[str, torch.Tensor], level.RowContext]:
    """Return synthetic rows, a noisy linear target, and the matching row context.

    Every `per_run` consecutive rows are one forecast run; the last fifth of the rows validate.
    """
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(rows, TOY_COLUMNS, generator=generator)
    z = x[:, [0, 1, 2]] @ torch.tensor([0.5, -1.0, 0.25]) + 0.3 * torch.randn(
        rows, generator=generator
    )
    is_val = torch.zeros(rows, dtype=torch.bool)
    is_val[-rows // 5 :] = True
    run = np.arange(rows) // per_run
    origin_idx = 10_000 + run * 7
    within = np.arange(rows) % per_run
    context = level.RowContext(
        primary=(run % 3).astype(np.int64),
        origin_idx=origin_idx.astype(np.int64),
        day_idx=(origin_idx - paths.CAP_STEPS - within).astype(np.int64),
        week_idx=(origin_idx - paths.CAP_STEPS - 288 - within).astype(np.int64),
        day_visible=within != 4,
        week_visible=within % 2 == 0,
        is_val=is_val.numpy(),
        lag_std=np.array([0.2, 0.25]),
        target_std=np.full(rows, 0.2),
    )
    data = {
        "x": x,
        "z": z,
        "w": torch.ones(rows),
        "p": torch.zeros(rows, dtype=torch.long),
        "is_val": is_val,
    }
    return data, context


def selftest() -> None:  # noqa: PLR0912, PLR0915
    """Run every check on CPU and synthetic data; raise on any failure."""
    sys.argv = ["e00574_fit.py", "fit", "--arm", "P2"]
    import e00574_fit as e  # ty: ignore[import-not-found]

    missing = [name for name in IMPORTED_FROM_574 if not hasattr(e, name)]
    assert not missing, missing
    print(f"selftest: experiment 574's module has all of {IMPORTED_FROM_574}", flush=True)
    data, context = toy_data()

    def toy_nll(*, out: torch.Tensor, z: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return (out - z) ** 2

    def run(
        model: torch.nn.Module,
        *,
        max_epochs: int = 6,
        lr: float = 5e-4,
        steps: StepPlan | None = None,
        fresh_lr: float | None = None,
        frozen: bool = False,
    ) -> tuple[int, float, list[dict[str, float]]]:
        return train_loop(
            e=e, model=model, x=data["x"], z=data["z"], w=data["w"], p=data["p"],
            is_val=data["is_val"], seed=3, lr=lr, max_epochs=max_epochs, fresh_lr=fresh_lr,
            frozen=frozen, anchor=None, lam=0.0, device="cpu", steps=steps,
        )  # fmt: skip

    original_nll = e.row_nll
    e.row_nll = toy_nll  # ty: ignore[invalid-assignment]
    try:
        # 1. no steps: bit-identical to experiment 574's loop, on three settings
        for label, max_epochs, lr, fresh_lr, frozen in (
            ("stage-1 path", 6, 5e-4, None, False),
            ("stage-2 path", 6, 5e-4, 5e-4, True),
            ("early stop", 200, 5e-2, None, False),
        ):
            torch.manual_seed(1)
            first = Toy()
            second = Toy()
            second.load_state_dict(first.state_dict())
            ours = run(first, max_epochs=max_epochs, lr=lr, fresh_lr=fresh_lr, frozen=frozen)
            reference = e.train(
                model=second, x=data["x"], z=data["z"], w=data["w"], p=data["p"],
                is_val=data["is_val"], seed=3, lr=lr, max_epochs=max_epochs,
                fresh_lr=fresh_lr, frozen=frozen, anchor=None, lam=0.0, device="cpu",
            )  # fmt: skip
            assert ours[:2] == reference, (label, ours[:2], reference)
            for name, tensor in first.state_dict().items():
                assert torch.equal(tensor, second.state_dict()[name]), (label, name)
            if label == "early stop":
                assert ours[0] < max_epochs, "patience did not stop the run"
            print(
                f"selftest: {label} without steps is bit-identical ({ours[0]} epochs)", flush=True
            )
        # 2. with steps: stored tensors unchanged, one record per epoch with the step statistics
        x_before, z_before = data["x"].clone(), data["z"].clone()
        histories = {}
        for kind in ("linked", "placebo", "lag_only"):
            plan = make_plan(context=context, stage=2, seed=3, kind=kind)  # ty: ignore[invalid-argument-type]
            torch.manual_seed(1)
            model = Toy()
            epochs, _, history = run(model, max_epochs=4, lr=5e-3, steps=plan)
            assert torch.equal(data["x"], x_before), kind
            assert torch.equal(data["z"], z_before), kind
            assert len(history) == epochs, (kind, len(history), epochs)
            for record in history:
                for key in (
                    "injected_run_share",
                    "mean_abs_share",
                    "share_rows_day_shifted",
                    "share_rows_week_shifted",
                    "share_rows_target_shifted",
                    "step_draw_seconds",
                ):
                    assert key in record, (kind, key)
                assert 0.2 < record["injected_run_share"] < 0.4, record
                assert 0.12 < record["mean_abs_share"] < 0.21, record
                assert record["share_rows_day_shifted"] > 0, record
            if kind == "lag_only":
                assert all(r["share_rows_target_shifted"] == 0 for r in history)
            else:
                assert all(r["share_rows_target_shifted"] > 0 for r in history)
            histories[kind] = history
        assert (
            histories["linked"][0]["injected_run_share"]
            == histories["placebo"][0]["injected_run_share"]
        )
        assert (
            histories["linked"][1]["mean_abs_share"] == histories["lag_only"][1]["mean_abs_share"]
        )
        print(
            "selftest: with steps the stored tensors are unchanged; every epoch has one record "
            "with the step statistics; the three kinds share their runs and onsets",
            flush=True,
        )
        # 3. with steps the run differs from the run without
        torch.manual_seed(1)
        plain = Toy()
        run(plain, max_epochs=3, lr=5e-3)
        torch.manual_seed(1)
        stepped = Toy()
        plan = make_plan(context=context, stage=2, seed=3, kind="linked")
        run(stepped, max_epochs=3, lr=5e-3, steps=plan)
        differs = any(
            not torch.equal(t, stepped.state_dict()[n]) for n, t in plain.state_dict().items()
        )
        assert differs, "steps changed nothing"
        # 4. the predict phase refuses to draw a step
        os.environ["E00677_PHASE"] = "predict"
        try:
            try:
                run(Toy(), max_epochs=1, steps=plan)
            except RuntimeError as error:
                if "predict phase" not in str(error):
                    raise
            else:
                msg = "a step was drawn in the predict phase"
                raise AssertionError(msg)
        finally:
            del os.environ["E00677_PHASE"]
        print(
            "selftest: steps change the fit; the predict phase refuses to draw a step", flush=True
        )
    finally:
        e.row_nll = original_nll
    print("selftest passed", flush=True)


def main() -> None:
    """Run the selftest; record any failure and exit with the failure code."""
    if "--selftest" not in sys.argv:
        print("usage: e00759_train.py --selftest", file=sys.stderr)
        sys.exit(2)
    try:
        selftest()
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        paths.record_failure(label="train_selftest", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)


if __name__ == "__main__":
    main()
