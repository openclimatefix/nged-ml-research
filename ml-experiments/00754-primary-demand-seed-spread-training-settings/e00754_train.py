"""Experiment 754: experiment 574's training loop with a rate schedule, a keep rule, and a history.

`train_loop` is a copy of `e00574_fit.train` (experiment 510's loop with a separate rate for a fresh
mixer, frozen encoders, and an L2 penalty to an anchor) with three additions:

- a schedule, `constant` (the rate is never touched, so the loop is bit-identical to experiment
  574's) or `cosine` (the rate of every parameter group is set before each optimiser step to
  `learning_rate_at(...)`, a cosine from the peak at step 0 to the floor at the last step, scaled
  by each group's own base rate);
- a keep rule, `best` (the epoch with the lowest validation negative log-likelihood, early stopping
  with patience `c.PATIENCE`) or `last` (no early stopping; the final epoch's weights);
- a history with one record per epoch: the mean training loss (the weight-averaged negative
  log-likelihood of the epoch's batches, without any penalty), the validation negative
  log-likelihood, and the rate in force at the epoch's last optimiser step.

Setting `E00754_SMOKE_EPOCHS=n` caps every stage at `n` epochs (the smoke test).

`install(arm=...)` patches `e00677_fold.install`, which `e00677_k1.py` calls with experiment 574's
module `e`, so that after it `e.train` is `train_loop` with the arm's settings, and
`e.pretrain_wt`, `e.step2`, and `e.fine_tune` set the stage tag while they run. Only stage `pre`
takes the arm's schedule, rate, and keep rule; every stage writes its history to
`arms/<arm>/history/<stage>/<refit>_s<seed>.json` (the refit is `E00677_MONTH`).

`--selftest` runs on CPU with synthetic data: the copy with `constant`, 5e-4, and `best` returns a
state dictionary bit-identical to `e00574_fit.train`'s; the cosine rate is the peak at the first
step, the floor at the last, and never rises; `last` returns the final epoch's weights; and the
history has one entry per epoch.
"""

import functools
import itertools
import json
import math
import os
import sys
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

import e00754_common as paths
import torch  # ty: ignore[import-not-found]

IMPORTED_FROM_574: tuple[str, ...] = (
    "train",
    "pretrain_wt",
    "step2",
    "fine_tune",
    "row_nll",
    "c",
    "W",
)


def learning_rate_at(*, step: int, total: int, peak: float, floor: float) -> float:
    """Return the cosine schedule's rate at a 0-based step: `peak` at step 0, `floor` at the last.

    Args:
        step: The optimiser step, from 0 to `total - 1`.
        total: The run's number of optimiser steps.
        peak: The rate at step 0.
        floor: The rate at step `total - 1`.

    Returns:
        `floor + (peak - floor) * (1 + cos(pi * step / (total - 1))) / 2`; `floor` if `total <= 1`.
    """
    if total <= 1:
        return floor
    return floor + (peak - floor) * 0.5 * (1.0 + math.cos(math.pi * step / (total - 1)))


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
    schedule: paths.ScheduleKind = "constant",
    floor: float | None = None,
    keep: paths.KeepKind = "best",
    snapshots: list | None = None,
) -> tuple[int, float, list[dict[str, float]]]:
    """Return `(epochs, kept validation NLL, history)` after training `model` in place.

    The arguments before `schedule` are those of `e00574_fit.train`. With `constant` and `best` the
    model's final weights equal that function's bit for bit.

    Args:
        e: Experiment 574's module (its `c` constants and `row_nll` are read at call time).
        model: The network; on return it holds the kept epoch's weights, in evaluation mode.
        x: Inputs.
        z: Standardised targets.
        w: Row weights.
        p: Primary index per row.
        is_val: Validation-row flags.
        seed: The seed of the batch order, validation subsample, and torch's global state.
        lr: The rate of every group but the fresh mixer's (the peak, for `cosine`).
        max_epochs: The epoch cap.
        fresh_lr: The fresh mixer's rate, or None.
        frozen: Whether the weather and date-time encoders are frozen.
        anchor: Weights that an L2 penalty pulls toward, or None.
        lam: The penalty's weight.
        device: The torch device.
        schedule: `constant` or `cosine` (per optimiser step, over `max_epochs` epochs).
        floor: The cosine schedule's last rate; required for `cosine`.
        keep: `best` or `last`; `last` turns early stopping off.
        snapshots: A test hook; if a list, each epoch's cloned weights are appended to it.

    Returns:
        The number of epochs run, the validation loss of the kept epoch, and one record per epoch.
    """
    c = e.c
    if schedule == "cosine" and floor is None:
        msg = "a cosine schedule needs a floor"
        raise ValueError(msg)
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
    base_rates = [float(g["lr"]) for g in optimiser.param_groups]
    anchors = (
        {a: v.to(device) for a, v in anchor.items()} if anchor is not None and lam > 0 else None
    )
    steps_per_epoch = math.ceil(int(c.ROW_FRACTION * len(train_idx)) / c.BATCH)
    total_steps = max_epochs * steps_per_epoch
    step = 0
    best, best_state, best_epoch, stale, epochs = float("inf"), None, 0, 0, 0
    history: list[dict[str, float]] = []
    val = float("nan")
    for epoch in range(max_epochs):
        model.train()
        if frozen:
            model.weather.eval()  # ty: ignore[missing-attribute, missing-union-attribute]
            model.datetime.eval()  # ty: ignore[missing-attribute, missing-union-attribute]
        order = train_idx[torch.randperm(len(train_idx), device=device)]
        order = order[: int(c.ROW_FRACTION * len(order))]
        loss_sum = torch.zeros((), device=device)
        weight_sum = torch.zeros((), device=device)
        for start in range(0, len(order), c.BATCH):
            b = order[start : start + c.BATCH]
            if schedule == "cosine":
                assert floor is not None
                factor = learning_rate_at(step=step, total=total_steps, peak=lr, floor=floor) / lr
                for group, base in zip(optimiser.param_groups, base_rates, strict=True):
                    group["lr"] = base * factor
            nll = e.row_nll(out=model(x[b], p[b]), z=z[b], p=p[b])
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
            step += 1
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
            }
        )
        if snapshots is not None:
            snapshots.append({a: v.detach().clone() for a, v in model.state_dict().items()})
        if val < best - 1e-5:
            best, stale, best_epoch = val, 0, epochs
            if keep == "best":
                best_state = {a: v.detach().clone() for a, v in model.state_dict().items()}
        else:
            stale += 1
            if keep == "best" and stale >= c.PATIENCE:
                break
    if keep == "best":
        assert best_state is not None
        model.load_state_dict(best_state)
        kept_val = best
    else:
        kept_val = val
    model.eval()
    for q in model.parameters():
        q.requires_grad_(True)
    for record in history:
        record["kept"] = float(record["epoch"] == (best_epoch if keep == "best" else epochs))
    return epochs, kept_val, history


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

    def train(*, seed: int, lr: float, max_epochs: int, **kwargs: Any) -> tuple[int, float]:
        stage = StageTag.stage
        if stage is None:
            msg = "train was called outside pretrain_wt, step2, and fine_tune"
            raise RuntimeError(msg)
        schedule: paths.ScheduleKind = "constant"
        floor: float | None = None
        keep: paths.KeepKind = "best"
        if stage == "pre":
            assert math.isclose(lr, e.c.PRETRAIN_LR), (lr, e.c.PRETRAIN_LR)
            assert max_epochs == settings.max_epochs == e.c.MAX_EPOCHS, max_epochs
            lr, schedule, keep = settings.rate, settings.schedule, settings.keep
            floor = settings.floor if schedule == "cosine" else None
        if os.environ.get("E00754_SMOKE_EPOCHS"):
            max_epochs = int(os.environ["E00754_SMOKE_EPOCHS"])  # the smoke test: few epochs
        epochs, kept_val, history = train_loop(
            e=e,
            seed=seed,
            lr=lr,
            max_epochs=max_epochs,
            schedule=schedule,
            floor=floor,
            keep=keep,
            **kwargs,
        )
        write_history(
            arm=arm,
            stage=stage,
            seed=seed,
            settings={"schedule": schedule, "rate": lr, "floor": floor, "keep": keep},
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
    if arm == "PF":

        def no_pretraining(*_args: Any, **_kwargs: Any) -> None:
            msg = "arm PF copies arm C's stage-1 weights and never pre-trains"
            raise RuntimeError(msg)

        e.pretrain_wt = no_pretraining
    else:
        e.pretrain_wt = tagged(function=e.pretrain_wt, stage="pre")
    e.step2 = tagged(function=e.step2, stage="step2")
    e.fine_tune = tagged(function=e.fine_tune, stage="ft")
    print(f"E00754 arm {arm}: {paths.ARMS[arm]}", flush=True)


def install(*, arm: paths.ArmName) -> None:
    """Arrange for `install_into` to run when `e00677_k1.py` calls `e00677_fold.install(e, ...)`.

    Experiment 574's module parses the command line when it is imported, so it cannot be imported
    here; `e00677_k1.py` imports it, then passes it to `e00677_fold.install`, which this wraps.
    """
    import e00677_fold as fold  # ty: ignore[import-not-found]

    original = fold.install

    def install_fold(e: Any, **kwargs: Any) -> None:
        original(e, **kwargs)
        install_into(e=e, arm=arm)

    fold.install = install_fold  # ty: ignore[invalid-assignment]


# ------------------------------------------------------------------------------ selftest


class Toy(torch.nn.Module):
    """A small network with the attributes the loop reads: `weather`, `datetime`, `mixer_ft`."""

    def __init__(self) -> None:
        """Build the layers."""
        super().__init__()
        self.weather = torch.nn.Linear(3, 4)
        self.datetime = torch.nn.Linear(3, 4)
        self.mixer_ft = torch.nn.Linear(8, 1)
        self.drop = torch.nn.Dropout(0.1)

    def forward(self, x: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        """Return one output per row."""
        h = torch.cat([self.weather(x), self.datetime(x)], dim=1)
        return self.mixer_ft(self.drop(torch.tanh(h))).squeeze(1)


def toy_data(*, rows: int = 3000) -> dict[str, torch.Tensor]:
    """Return synthetic rows: a noisy linear target and a validation flag on the last fifth."""
    generator = torch.Generator().manual_seed(0)
    x = torch.randn(rows, 3, generator=generator)
    z = x @ torch.tensor([0.5, -1.0, 0.25]) + 0.3 * torch.randn(rows, generator=generator)
    is_val = torch.zeros(rows, dtype=torch.bool)
    is_val[-rows // 5 :] = True
    return {
        "x": x,
        "z": z,
        "w": torch.ones(rows),
        "p": torch.zeros(rows, dtype=torch.long),
        "is_val": is_val,
    }


def selftest() -> None:  # noqa: PLR0915
    """Run every check on CPU and synthetic data; raise on any failure."""
    sys.argv = ["e00574_fit.py", "fit", "--arm", "P2"]
    import e00574_fit as e  # ty: ignore[import-not-found]

    missing = [name for name in IMPORTED_FROM_574 if not hasattr(e, name)]
    assert not missing, missing
    print(f"selftest: experiment 574's module has all of {IMPORTED_FROM_574}", flush=True)
    data = toy_data()

    def toy_nll(*, out: torch.Tensor, z: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        return (out - z) ** 2

    def run(
        model: torch.nn.Module,
        *,
        max_epochs: int = 6,
        lr: float = 5e-4,
        schedule: paths.ScheduleKind = "constant",
        floor: float | None = None,
        keep: paths.KeepKind = "best",
        snapshots: list | None = None,
        fresh_lr: float | None = None,
        frozen: bool = False,
    ) -> tuple[int, float, list[dict[str, float]]]:
        return train_loop(
            e=e, model=model, x=data["x"], z=data["z"], w=data["w"], p=data["p"],
            is_val=data["is_val"], seed=3, lr=lr, max_epochs=max_epochs, fresh_lr=fresh_lr,
            frozen=frozen, anchor=None, lam=0.0, device="cpu", schedule=schedule, floor=floor,
            keep=keep, snapshots=snapshots,
        )  # fmt: skip

    original_nll = e.row_nll
    e.row_nll = toy_nll  # ty: ignore[invalid-assignment]
    try:
        # 1. constant, 5e-4, best: bit-identical to experiment 574's loop
        torch.manual_seed(1)
        first = Toy()
        second = Toy()
        second.load_state_dict(first.state_dict())
        ours = run(first)
        reference = e.train(
            model=second, x=data["x"], z=data["z"], w=data["w"], p=data["p"],
            is_val=data["is_val"], seed=3, lr=5e-4, max_epochs=6, fresh_lr=None, frozen=False,
            anchor=None, lam=0.0, device="cpu",
        )  # fmt: skip
        assert ours[:2] == reference, (ours[:2], reference)
        for name, tensor in first.state_dict().items():
            assert torch.equal(tensor, second.state_dict()[name]), name
        print(
            f"selftest: constant/best returns a state dictionary bit-identical to "
            f"e00574_fit.train's ({ours[0]} epochs, kept val {ours[1]:.6f})",
            flush=True,
        )
        # 1b. the stage-2 path (a fresh rate for the mixer, frozen encoders), and a run that
        # early stopping ends before the epoch limit
        for label, max_epochs, lr, fresh_lr, frozen in (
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
                f"selftest: {label} is bit-identical to e00574_fit.train ({ours[0]} epochs)",
                flush=True,
            )
        # 2. the cosine rate: peak at the first step, floor at the last, never rises
        total = 1000
        rates = [learning_rate_at(step=s, total=total, peak=5e-4, floor=5e-6) for s in range(total)]
        assert rates[0] == 5e-4, rates[0]
        assert math.isclose(rates[-1], 5e-6, rel_tol=1e-12), rates[-1]
        assert all(b <= a for a, b in itertools.pairwise(rates)), "the rate rose"
        assert learning_rate_at(step=0, total=1, peak=5e-4, floor=5e-6) == 5e-6
        torch.manual_seed(1)
        _, _, history = run(Toy(), max_epochs=4, schedule="cosine", floor=5e-6, keep="last")
        assert math.isclose(history[-1]["rate_end"], 5e-6, rel_tol=1e-9), history[-1]
        assert all(b["rate_end"] <= a["rate_end"] for a, b in itertools.pairwise(history))
        print(
            f"selftest: cosine rate {rates[0]:.1e} at the first step, {rates[-1]:.1e} at the last, "
            f"never rising; the loop's last epoch ends at {history[-1]['rate_end']:.2e}",
            flush=True,
        )
        # 3. `last` returns the final epoch's weights and runs every epoch; history length
        torch.manual_seed(1)
        fourth = Toy()
        snapshots: list = []
        epochs, kept, history = run(fourth, max_epochs=9, lr=5e-2, keep="last", snapshots=snapshots)
        assert epochs == 9 == len(history) == len(snapshots), (epochs, len(history))
        for name, tensor in fourth.state_dict().items():
            assert torch.equal(tensor, snapshots[-1][name]), name
        assert kept == history[-1]["val_nll"]
        assert [int(r["kept"]) for r in history] == [0] * 8 + [1]
        torch.manual_seed(1)
        fifth = Toy()
        snapshots_best: list = []
        epochs_b, _, history_b = run(
            fifth, max_epochs=9, lr=5e-2, keep="best", snapshots=snapshots_best
        )
        assert len(history_b) == epochs_b == len(snapshots_best)
        assert sum(r["kept"] for r in history_b) == 1
        kept_index = next(i for i, r in enumerate(history_b) if r["kept"])
        for name, tensor in fifth.state_dict().items():
            assert torch.equal(tensor, snapshots_best[kept_index][name]), name
        print(
            f"selftest: `last` kept epoch 9 of 9; `best` kept epoch {kept_index + 1} of "
            f"{epochs_b}; histories hold one record per epoch",
            flush=True,
        )
    finally:
        e.row_nll = original_nll
    print("selftest passed", flush=True)


def main() -> None:
    """Run the selftest; record any failure and exit with the failure code."""
    if "--selftest" not in sys.argv:
        print("usage: e00754_train.py --selftest", file=sys.stderr)
        sys.exit(2)
    try:
        selftest()
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        paths.record_failure(label="train_selftest", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)


if __name__ == "__main__":
    main()
