"""Experiment 781: the summation network, its training loop, its forecast, and the scaled sum.

The summation network (arms `n` and `f`) is a multilayer perceptron with `hidden_layers` (2) hidden
layers of `hidden_width` (64) GELU units, built by experiment 397's `mlp`, and K1's output layer: a
mixture of three Gaussian components (experiment 397's head, initialised by `init_head`), read as
experiment 397's 11 quantiles by bisection on the mixture's distribution function. It trains on the
mixture's negative log-likelihood, the loss K1 trains on (`e00779_model.mixture_nll`).

`train_network` follows experiment 779's `train_step` without its K1-specific parts (the knot
penalty and the frozen encoders): AdamW, batches of `batch_rows` rows in a fresh random order each
epoch, gradients clipped to norm `grad_clip`, the mean negative log-likelihood of the held-out rows
after each epoch, the best epoch kept (an improvement must exceed `min_improvement`), and a stop
after `patience` epochs without one.

The scaled sum (arm `s`) is a closed form: for each hour of the French day, an ordinary
least-squares line from the sum of the 12 regional medians to France's actual load, fitted on the
fold's training and held-out rows together, since the scaled sum has nothing to stop early.
"""

import math
import time
from dataclasses import dataclass, field
from typing import Final

import e00397_models as base
import numpy as np
import polars as pl
import torch
from e00779_model import COMPONENTS, mixture_nll, mixture_quantiles
from e00781_rows import Layout, Scales
from e00781_settings import SumSettings
from torch import nn

PREDICT_BATCH: Final[int] = 65_536
"""Rows per forward pass when forecasting or validating."""


class SummationNetwork(nn.Module):
    """A multilayer perceptron with K1's mixture output layer (see the module docstring)."""

    def __init__(self, *, n_inputs: int, hidden_width: int, hidden_layers: int) -> None:
        """Build the layers and initialise the mixture head as K1 does.

        Args:
            n_inputs: The number of input columns.
            hidden_width: The width of each hidden layer.
            hidden_layers: The number of hidden layers.
        """
        super().__init__()
        self.body = base.mlp(
            n_in=n_inputs, hidden=hidden_width, layers=hidden_layers, n_out=3 * COMPONENTS
        )
        base.init_head(head=self.body, components=COMPONENTS)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the 9 raw mixture outputs (log weights, means, log standard deviations).

        Args:
            x: The standardised input rows.

        Returns:
            The raw outputs, one row per input row.
        """
        return self.body(x)


@dataclass
class FitResult:
    """What one network fit reports.

    Attributes:
        epochs: The epochs run.
        best_epoch: The 0-based epoch of the kept state.
        best_val: The held-out loss of the kept state.
        initial_val: The held-out loss before the first update.
        stopped_by: `patience` or `epoch_limit`.
        seconds: Wall-clock seconds.
        train_rows: The training rows.
        val_rows: The held-out rows.
        log: One record per epoch: `epoch`, `train_loss` (the mean of the batch losses, weighted
            by batch size), and `val_nll`.
    """

    epochs: int
    best_epoch: int
    best_val: float
    initial_val: float
    stopped_by: str
    seconds: float
    train_rows: int
    val_rows: int
    log: list[dict[str, float]] = field(default_factory=list)


def held_out_loss(*, model: SummationNetwork, x: torch.Tensor, z: torch.Tensor) -> float:
    """Return the mean negative log-likelihood of the held-out rows.

    Args:
        model: The network.
        x: The held-out inputs.
        z: The held-out standardised targets.

    Returns:
        The loss.
    """
    model.eval()
    with torch.no_grad():
        losses = [
            mixture_nll(out=model(x[b]), z=z[b])
            for b in torch.arange(len(x), device=x.device).split(PREDICT_BATCH)
        ]
    return float(torch.cat(losses).mean())


def train_network(
    *,
    model: SummationNetwork,
    settings: SumSettings,
    train: tuple[torch.Tensor, torch.Tensor],
    held: tuple[torch.Tensor, torch.Tensor],
    seed: int,
    max_epochs: int | None = None,
) -> FitResult:
    """Train the network in place and load the kept state back into it.

    Args:
        model: The network, changed in place.
        settings: The run settings, which hold the optimiser's and the early stopping's values.
        train: The training inputs and standardised targets.
        held: The held-out inputs and standardised targets.
        seed: The seed of the batch order.
        max_epochs: A cap below `settings.max_epochs`, for a smoke run; None for the settings'.

    Returns:
        The fit's result.

    Raises:
        ValueError: If there are no training or held-out rows, or no finite held-out loss.
    """
    x, z = train
    held_x, held_z = held
    if not len(x) or not len(held_x):
        msg = f"the fit has {len(x)} training and {len(held_x)} held-out rows"
        raise ValueError(msg)
    started = time.monotonic()
    torch.manual_seed(seed)
    optimiser = torch.optim.AdamW(
        model.parameters(), lr=settings.learning_rate, weight_decay=settings.weight_decay
    )
    epochs_allowed = min(settings.max_epochs, max_epochs or settings.max_epochs)
    steps = math.ceil(len(x) / settings.batch_rows)
    initial = held_out_loss(model=model, x=held_x, z=held_z)
    best, best_state, best_epoch, stale = math.inf, None, -1, 0
    stopped_by = "epoch_limit"
    log: list[dict[str, float]] = []
    epochs = 0
    for epoch in range(epochs_allowed):
        model.train()
        order = torch.randperm(len(x), device=x.device)
        total = torch.zeros((), device=x.device, dtype=torch.float64)
        for step in range(steps):
            b = order[step * settings.batch_rows : (step + 1) * settings.batch_rows]
            loss = mixture_nll(out=model(x[b]), z=z[b]).mean()
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=settings.grad_clip)
            optimiser.step()
            total += loss.detach().double() * len(b)
        val_loss = held_out_loss(model=model, x=held_x, z=held_z)
        epochs = epoch + 1
        log.append({"epoch": epoch, "train_loss": float(total / len(x)), "val_nll": val_loss})
        if val_loss < best - settings.min_improvement:
            best, best_epoch, stale = val_loss, epoch, 0
            best_state = {key: value.detach().clone() for key, value in model.state_dict().items()}
        else:
            stale += 1
            if stale >= settings.patience:
                stopped_by = "patience"
                break
    if best_state is None:
        msg = "the fit produced no finite held-out loss"
        raise ValueError(msg)
    model.load_state_dict(best_state)
    model.eval()
    return FitResult(
        epochs=epochs,
        best_epoch=best_epoch,
        best_val=best,
        initial_val=initial,
        stopped_by=stopped_by,
        seconds=time.monotonic() - started,
        train_rows=len(x),
        val_rows=len(held_x),
        log=log,
    )


def forecast_quantiles(*, model: SummationNetwork, x: torch.Tensor, scales: Scales) -> np.ndarray:
    """Return each row's 11 quantiles in MW, sorted within the row.

    Args:
        model: The trained network.
        x: The standardised inputs.
        scales: The fold's scales, which turn a standardised value back into MW.

    Returns:
        An array (rows, 11), float32.
    """
    model.eval()
    with torch.no_grad():
        pieces = [
            mixture_quantiles(out=model(x[b])).cpu().numpy()
            for b in torch.arange(len(x), device=x.device).split(PREDICT_BATCH)
        ]
    z = np.concatenate(pieces) if pieces else np.zeros((0, len(base.LEVELS)))
    mw = z * scales.target_std_mw + scales.target_mean_mw
    return np.sort(mw, axis=1).astype(np.float32)


def input_attributions(
    *, model: SummationNetwork, x: torch.Tensor, layout: Layout, groups: dict[str, list[str]]
) -> dict[str, float]:
    """Return each input group's share of the mean absolute gradient times input.

    The output differentiated is the mixture's mean, a smooth stand-in for its median. Each row's
    attribution of a column is the absolute value of the gradient times the standardised input. A
    group's attribution is the sum over its columns, averaged over the rows; the shares sum to 1.

    Args:
        model: The trained network.
        x: The standardised inputs.
        layout: The arm's layout, whose `columns` name the inputs.
        groups: Each group's name mapped to its columns, such as `FR` to France's 11 quantiles.

    Returns:
        Each group's share.
    """
    model.eval()
    rows = x.detach().clone()
    rows.requires_grad = True
    out = model(rows)
    weights = torch.softmax(out[:, :COMPONENTS], dim=-1)
    mean = (weights * out[:, COMPONENTS : 2 * COMPONENTS]).sum()
    (gradient,) = torch.autograd.grad(mean, rows)
    per_column = (gradient * rows).abs().mean(dim=0).detach().cpu().numpy()
    index = {column: position for position, column in enumerate(layout.columns)}
    totals = {
        name: float(sum(per_column[index[column]] for column in columns))
        for name, columns in groups.items()
    }
    whole = sum(totals.values()) or 1.0
    return {name: value / whole for name, value in totals.items()}


def fit_scaled_sum(*, rows: pl.DataFrame, medians: list[str]) -> pl.DataFrame:
    """Fit, per hour of the French day, a least-squares line from the regional sum to the load.

    Args:
        rows: The training rows, with `local_hour`, `actual_mw`, and the median columns.
        medians: The 12 regional median columns.

    Returns:
        Columns `local_hour`, `intercept_mw`, `slope`, and `rows`, one row per hour present.

    Raises:
        ValueError: If an hour has fewer than two rows or a constant regional sum.
    """
    total = pl.sum_horizontal(*[pl.col(column) for column in medians])
    fitted = (
        rows.with_columns(regional_sum_mw=total)
        .group_by("local_hour")
        .agg(
            slope=pl.cov("regional_sum_mw", "actual_mw") / pl.col("regional_sum_mw").var(),
            mean_sum=pl.col("regional_sum_mw").mean(),
            mean_actual=pl.col("actual_mw").mean(),
            rows=pl.len(),
        )
        .with_columns(intercept_mw=pl.col("mean_actual") - pl.col("slope") * pl.col("mean_sum"))
        .select("local_hour", "intercept_mw", "slope", "rows")
        .sort("local_hour")
    )
    bad = fitted.filter((pl.col("rows") < 2) | ~pl.col("slope").is_finite()).height
    if bad:
        msg = f"{bad} hours of the French day cannot fit the scaled sum's line"
        raise ValueError(msg)
    return fitted


def predict_scaled_sum(
    *, rows: pl.DataFrame, medians: list[str], coefficients: pl.DataFrame
) -> np.ndarray:
    """Return the scaled sum's national median of each row, in MW.

    Args:
        rows: Rows with `local_hour` and the median columns.
        medians: The 12 regional median columns.
        coefficients: The output of `fit_scaled_sum`.

    Returns:
        An array (rows,), float32, in the order of `rows`.

    Raises:
        ValueError: If a row's hour has no fitted line.
    """
    joined = rows.select(
        "local_hour", regional_sum_mw=pl.sum_horizontal(*[pl.col(column) for column in medians])
    ).join(coefficients, on="local_hour", how="left", maintain_order="left")
    if joined["slope"].null_count():
        msg = "a row's hour of the French day has no fitted line in the scaled sum"
        raise ValueError(msg)
    values = joined.select(pl.col("intercept_mw") + pl.col("slope") * pl.col("regional_sum_mw"))
    return values.to_series().to_numpy().astype(np.float32)
