"""Experiment 799: the training loop of one step, and the quantile forecast.

`train_step` follows experiment 710's `e00710_net.train_stage` with flat learning rates, no
sampler, no averaging, and no step cap, which is the configuration of both stages of arm `FTh90d`:
AdamW, batches of `BATCH` rows drawn in a fresh random order each epoch, the weighted negative
log-likelihood `(w * nll).sum() / w.sum()`, gradients clipped to norm `GRAD_CLIP`, the unweighted
mean negative log-likelihood of the held-out rows after each epoch, the best epoch kept (an
improvement must exceed `MIN_IMPROVEMENT`), and a stop after `patience` epochs without one. Two
additions come from K1: the offset knots' penalty (experiment 572) is added to every batch's loss,
and frozen encoders are held in evaluation mode so that their dropout is off (experiment 574).
"""

import math
import time
from dataclasses import dataclass, field
from typing import Final

import numpy as np
import torch
from e00799_model import GbK1, mixture_nll, mixture_quantiles
from e00799_settings import BATCH, GRAD_CLIP, MIN_IMPROVEMENT, WEIGHT_DECAY, Step
from e00799_world import Arrays, TargetScale

PREDICT_BATCH: Final[int] = 65_536
"""Rows per forward pass when forecasting or validating."""


@dataclass
class Tensors:
    """One row set's arrays on a device.

    Attributes:
        x: The input rows.
        z: The standardised target.
        series: Each row's series index.
        weight: Each row's loss weight.
    """

    x: torch.Tensor
    z: torch.Tensor
    series: torch.Tensor
    weight: torch.Tensor

    @classmethod
    def of(cls, *, arrays: Arrays, device: str) -> Tensors:
        """Move a row set's arrays to the device.

        Args:
            arrays: The arrays.
            device: The torch device.

        Returns:
            The tensors.
        """
        return cls(
            x=torch.from_numpy(arrays.x).to(device),
            z=torch.from_numpy(arrays.z).to(device),
            series=torch.tensor(arrays.series, device=device),
            weight=torch.tensor(arrays.weight, device=device),
        )


@dataclass
class StepResult:
    """What one step reports.

    Attributes:
        step: The step's name.
        epochs: The epochs run.
        best_epoch: The 0-based epoch of the kept state.
        best_val: The held-out loss of the kept state.
        initial_val: The held-out loss before the first update.
        stopped_by: `patience` or `epoch_limit`.
        seconds: Wall-clock seconds.
        train_rows: The training rows.
        val_rows: The held-out rows.
        log: One record per epoch: `epoch`, `train_loss` (the weighted mean of the batch losses,
            penalty included), and `val_nll`.
    """

    step: str
    epochs: int
    best_epoch: int
    best_val: float
    initial_val: float
    stopped_by: str
    seconds: float
    train_rows: int
    val_rows: int
    log: list[dict[str, float]] = field(default_factory=list)


def held_out_loss(*, model: GbK1, data: Tensors, weighted: bool = False) -> float:
    """Return the mean negative log-likelihood of the held-out rows, unweighted unless asked.

    Every step and arm calls this with `weighted=False` except step 0 of a recency-weighted arm
    (`e00799_d1_settings.held_loss_weighted`).

    Args:
        model: The network.
        data: The held-out rows.
        weighted: Whether to weight each row by `data.weight`, as the training loss does.

    Returns:
        The loss.
    """
    model.eval()
    with torch.no_grad():
        losses = [
            mixture_nll(out=model(data.x[b], data.series[b]), z=data.z[b])
            for b in torch.arange(len(data.x), device=data.x.device).split(PREDICT_BATCH)
        ]
    nll = torch.cat(losses)
    if weighted:
        return float((data.weight * nll).sum() / data.weight.sum())
    return float(nll.mean())


def _parameter_groups(*, model: GbK1, step: Step) -> list[dict]:
    """Return the optimiser's groups: the fresh mixer at its own rate, the rest at the step's.

    Frozen encoders lose their gradients and join no group.

    Args:
        model: The network.
        step: The step.

    Returns:
        The groups.
    """
    frozen = {id(p) for module in (model.weather, model.datetime) for p in module.parameters()}
    for parameter in model.parameters():
        parameter.requires_grad_(not (step.frozen_encoders and id(parameter) in frozen))
    fresh = (
        {id(p) for p in model.mixer_ft.parameters()} if step.fresh_mixer_lr is not None else set()
    )
    rest = [p for p in model.parameters() if p.requires_grad and id(p) not in fresh]
    groups: list[dict] = [{"params": rest, "lr": step.lr}]
    if fresh:
        groups.append({"params": list(model.mixer_ft.parameters()), "lr": step.fresh_mixer_lr})
    return groups


def train_step(
    *,
    model: GbK1,
    step: Step,
    train: Tensors,
    val: Tensors,
    seed: int,
    max_epochs: int | None = None,
    weighted_held: bool = False,
) -> StepResult:
    """Train in place for one step and load the kept state back into `model`.

    Args:
        model: The network, changed in place.
        step: The step's rules.
        train: The training rows.
        val: The held-out rows.
        seed: The seed of the batch order.
        max_epochs: A cap below `step.max_epochs`, for a smoke run; None for the step's own.
        weighted_held: Whether the held-out loss that picks the kept epoch is weighted by the
            held-out rows' weights (step 0 of a recency-weighted arm only).

    Returns:
        The step's result.

    Raises:
        ValueError: If the step has no training or held-out rows.
    """
    if not len(train.x) or not len(val.x):
        msg = f"step {step.name} has {len(train.x)} training and {len(val.x)} held-out rows"
        raise ValueError(msg)
    started = time.monotonic()
    torch.manual_seed(seed)
    optimiser = torch.optim.AdamW(
        _parameter_groups(model=model, step=step), weight_decay=WEIGHT_DECAY
    )
    epochs_allowed = min(step.max_epochs, max_epochs or step.max_epochs)
    steps_per_epoch = math.ceil(len(train.x) / BATCH)
    initial = held_out_loss(model=model, data=val, weighted=weighted_held)
    best, best_state, best_epoch, stale = math.inf, None, -1, 0
    stopped_by = "epoch_limit"
    log: list[dict[str, float]] = []
    epochs = 0
    for epoch in range(epochs_allowed):
        model.train()
        if step.frozen_encoders:
            model.weather.eval()
            model.datetime.eval()
        order = torch.randperm(len(train.x), device=train.x.device)
        total = torch.zeros((), device=train.x.device, dtype=torch.float64)
        for batch in range(steps_per_epoch):
            b = order[batch * BATCH : (batch + 1) * BATCH]
            w = train.weight[b]
            nll = mixture_nll(out=model(train.x[b], train.series[b]), z=train.z[b])
            loss = (w * nll).sum() / w.sum() + model.penalty()
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimiser.step()
            total += loss.detach().double() * len(b)
        val_loss = held_out_loss(model=model, data=val, weighted=weighted_held)
        epochs = epoch + 1
        log.append({"epoch": epoch, "train_loss": float(total / len(train.x)), "val_nll": val_loss})
        if val_loss < best - MIN_IMPROVEMENT:
            best, best_epoch, stale = val_loss, epoch, 0
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}
        else:
            stale += 1
            if stale >= step.patience:
                stopped_by = "patience"
                break
    if best_state is None:
        msg = f"step {step.name} produced no finite held-out loss"
        raise ValueError(msg)
    model.load_state_dict(best_state)
    model.eval()
    return StepResult(
        step=step.name,
        epochs=epochs,
        best_epoch=best_epoch,
        best_val=best,
        initial_val=initial,
        stopped_by=stopped_by,
        seconds=time.monotonic() - started,
        train_rows=len(train.x),
        val_rows=len(val.x),
        log=log,
    )


def forecast(*, model: GbK1, data: Tensors, scale: TargetScale) -> np.ndarray:
    """Return each row's 11 quantiles in MW, sorted within the row.

    Args:
        model: The trained network.
        data: The rows.
        scale: The target scale that turns a standardised value into MW.

    Returns:
        An array (rows, 11), float32.
    """
    model.eval()
    with torch.no_grad():
        pieces = [
            mixture_quantiles(out=model(data.x[b], data.series[b])).cpu().numpy()
            for b in torch.arange(len(data.x), device=data.x.device).split(PREDICT_BATCH)
        ]
    z = np.concatenate(pieces) if pieces else np.zeros((0, 11))
    series = data.series.cpu().numpy()
    mw = z * scale.std_mw[series, None] + scale.mean_mw[series, None]
    return np.sort(mw, axis=1).astype(np.float32)
