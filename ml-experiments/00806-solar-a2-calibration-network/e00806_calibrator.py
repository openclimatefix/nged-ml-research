"""The calibrator of experiment 806: a small neural network that rescales A2's forecast ranges.

The network reads the standardised inputs of `e00806_rows` and outputs, for each quantile level
other than the median, a log-scale factor z_k. The forecast is

    q_k' = q50 + s_k * (q_k - q50),   s_k = 2 ** (3 * tanh(z_k)),

so each factor lies between 0.125 and 8 and equals 1 at initialisation (the last layer starts at
zero). The candidate `Call` has one more output, z_0, that shifts the whole band by
`0.15 * tanh(z_0)` of `new_mw`, median included. Quantiles are in units of `new_mw`, sorted along
the level axis, and clipped to [0, 1].
"""

import math
import time
from dataclasses import dataclass, field
from typing import Final

import e00806_common as paths
import numpy as np
import torch
from torch import nn

HIDDEN: Final[int] = 32
SCALE_RANGE_LOG2: Final[float] = 3.0
SHIFT_MAX: Final[float] = 0.15
LEARNING_RATE: Final[float] = 1e-3
WEIGHT_DECAY: Final[float] = 1e-4
BATCH_SIZE: Final[int] = 4_096
MAX_EPOCHS: Final[int] = 30
PATIENCE: Final[int] = 4
N_SCALED: Final[int] = len(paths.QUANTILES) - 1
LEVELS: Final[torch.Tensor] = torch.tensor(paths.LEVELS, dtype=torch.float32)
OFFSET_POSITIONS: Final[list[int]] = [i for i in range(len(paths.QUANTILES)) if i != 5]
DEVICE: Final[torch.device] = torch.device("cpu")


def count_parameters(*, n_inputs: int, shift: bool) -> int:
    """Return the number of parameters of the calibrator by arithmetic."""
    outputs = N_SCALED + int(shift)
    return (n_inputs * HIDDEN + HIDDEN) + (HIDDEN * HIDDEN + HIDDEN) + (HIDDEN * outputs + outputs)


class Calibrator(nn.Module):
    """Two hidden layers of 32 units with SiLU activations; the last layer starts at zero."""

    def __init__(self, *, n_inputs: int, shift: bool) -> None:
        """Build the layers."""
        super().__init__()
        self.shift = shift
        self.body = nn.Sequential(
            nn.Linear(n_inputs, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.SiLU(),
        )
        self.head = nn.Linear(HIDDEN, N_SCALED + int(shift))
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the raw outputs z, one row per input row."""
        return self.head(self.body(x))


def adjust(*, z: torch.Tensor, base: torch.Tensor, shift: bool, sort: bool = True) -> torch.Tensor:
    """Return A2's quantiles (in units of `new_mw`) rescaled by the outputs z.

    Args:
        z: The raw outputs, rows by (10 or 11).
        base: A2's 11 quantiles in units of `new_mw`, rows by 11.
        shift: True when z has a leading band-shift column.
        sort: True to sort along the level axis (False to read the crossings).

    Returns:
        The adjusted quantiles clipped to [0, 1], rows by 11.
    """
    median = base[:, paths.MEDIAN_INDEX : paths.MEDIAN_INDEX + 1]
    z_scale = z[:, 1:] if shift else z
    factor = torch.pow(2.0, SCALE_RANGE_LOG2 * torch.tanh(z_scale))
    out = base.clone()
    out[:, OFFSET_POSITIONS] = median + factor * (base[:, OFFSET_POSITIONS] - median)
    if shift:
        out = out + SHIFT_MAX * torch.tanh(z[:, :1])
    if sort:
        out, _ = torch.sort(out, dim=1)
    return out.clamp(0.0, 1.0)


def pinball(*, quantiles: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Return the mean pinball loss over rows and the 11 levels; `y` is in units of `new_mw`."""
    diff = y[:, None] - quantiles
    return torch.maximum(LEVELS * diff, (LEVELS - 1.0) * diff).mean()


@dataclass
class Fitted:
    """A trained calibrator with its standardisation and loss history."""

    model: Calibrator
    mean: np.ndarray
    std: np.ndarray
    history: dict[str, object] = field(default_factory=dict)


def standardise(*, x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> torch.Tensor:
    """Return `x` standardised by the training rows' mean and standard deviation, as float32."""
    return torch.from_numpy(((x - mean) / std).astype(np.float32))


def fit(
    *,
    x_train: np.ndarray,
    base_train: np.ndarray,
    y_train: np.ndarray,
    x_stop: np.ndarray,
    base_stop: np.ndarray,
    y_stop: np.ndarray,
    shift: bool,
    seed: int,
    max_epochs: int = MAX_EPOCHS,
) -> Fitted:
    """Train one calibrator with AdamW, stopping on the stopping rows.

    Args:
        x_train: Training inputs, rows by inputs (not yet standardised).
        base_train: A2's 11 quantiles in units of `new_mw`, rows by 11.
        y_train: Observed power in units of `new_mw`.
        x_stop: The stopping rows' inputs.
        base_stop: The stopping rows' A2 quantiles.
        y_stop: The stopping rows' observed power.
        shift: True for the candidate that also shifts the band.
        seed: The seed of the initialisation and the batch order.
        max_epochs: The most epochs to train.

    Returns:
        The calibrator at its best epoch, with the standardisation and the loss history.

    Raises:
        ValueError: If an input holds a NaN.
    """
    for name, array in (("x_train", x_train), ("x_stop", x_stop)):
        if not np.isfinite(array).all():
            msg = f"{name} holds a null or NaN"
            raise ValueError(msg)
    began = time.perf_counter()
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    mean = x_train.mean(axis=0)
    std = np.where(x_train.std(axis=0) > 0.0, x_train.std(axis=0), 1.0)
    xt = standardise(x=x_train, mean=mean, std=std)
    bt = torch.from_numpy(base_train.astype(np.float32))
    yt = torch.from_numpy(y_train.astype(np.float32))
    xs = standardise(x=x_stop, mean=mean, std=std)
    bs = torch.from_numpy(base_stop.astype(np.float32))
    ys = torch.from_numpy(y_stop.astype(np.float32))
    model = Calibrator(n_inputs=x_train.shape[1], shift=shift)
    optimiser = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    train_loss: list[float] = []
    stop_loss: list[float] = []
    best, best_epoch, best_state = (
        math.inf,
        0,
        {k: v.clone() for k, v in model.state_dict().items()},
    )
    for epoch in range(max_epochs):
        model.train()
        order = torch.randperm(xt.shape[0], generator=generator)
        total, count = 0.0, 0
        for start in range(0, xt.shape[0], BATCH_SIZE):
            index = order[start : start + BATCH_SIZE]
            optimiser.zero_grad()
            loss = pinball(
                quantiles=adjust(z=model(xt[index]), base=bt[index], shift=shift), y=yt[index]
            )
            loss.backward()
            optimiser.step()
            total += float(loss.detach()) * len(index)
            count += len(index)
        model.eval()
        with torch.no_grad():
            val = float(pinball(quantiles=adjust(z=model(xs), base=bs, shift=shift), y=ys))
        train_loss.append(total / count)
        stop_loss.append(val)
        if val < best:
            best, best_epoch = val, epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    model.eval()
    history = {
        "train": train_loss,
        "stop": stop_loss,
        "best_epoch": best_epoch,
        "n_train": int(xt.shape[0]),
        "n_stop": int(xs.shape[0]),
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "epochs_run": len(train_loss),
        "seconds": time.perf_counter() - began,
    }
    return Fitted(model=model, mean=mean, std=std, history=history)


def predict(*, fitted: Fitted, x: np.ndarray, base: np.ndarray) -> tuple[np.ndarray, float, float]:
    """Return the adjusted quantiles, the crossing share, and the mean scale factor.

    The crossing share is the share of rows whose quantiles cross before sorting.

    Args:
        fitted: The trained calibrator.
        x: The inputs, rows by inputs.
        base: A2's 11 quantiles in units of `new_mw`.

    Returns:
        The quantiles (units of `new_mw`, sorted, clipped), the crossing share, and the mean s_k.

    Raises:
        ValueError: If an input holds a NaN.
    """
    if not np.isfinite(x).all():
        msg = "the inputs of a scored row hold a null or NaN"
        raise ValueError(msg)
    xs = standardise(x=x, mean=fitted.mean, std=fitted.std)
    bs = torch.from_numpy(base.astype(np.float64))
    shift = fitted.model.shift
    with torch.no_grad():
        z = fitted.model(xs).double()
        raw = adjust(z=z, base=bs, shift=shift, sort=False)
        crossing = float((raw[:, 1:] < raw[:, :-1]).any(dim=1).float().mean())
        out = adjust(z=z, base=bs, shift=shift)
        scale = torch.pow(2.0, SCALE_RANGE_LOG2 * torch.tanh(z[:, 1:] if shift else z)).mean()
    return out.numpy(), crossing, float(scale)
