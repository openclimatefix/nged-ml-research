"""The calibrator of experiment 807: experiment 806's network with a 13-level output and new losses.

The network reads the standardised inputs of `e00807_rows` and outputs, for each of the 12 quantile
levels other than the median, a log-scale factor z_k. The forecast is

    q_k' = q50 + s_k * (q_k - q50),   s_k = 2 ** (3 * tanh(z_k)),

so each factor lies between 0.125 and 8 and equals 1 at initialisation (the last layer starts at
zero). The median keeps A2's value. Quantiles are in units of `new_mw`, sorted along the level axis,
and clipped to [0, `hi`], where `hi` is the row's upper clip in the same units (1.025 for the
production clip).

Loss forms (all on the pinball loss p, the mean over rows and the 13 levels, of the clipped
quantiles):

- `F0`: p (experiment 806's loss, arm C-med).
- `F1a`, `F1b`: p + lambda (s - target)^2 with lambda 10 and 30, where s is the batch mean of
  sigmoid((y - q05) / tau) * sigmoid((q95 - y) / tau) on the quantiles before the clip.
- `F2`: p + the interval score of the clipped 5% to 95% band (width plus 20 times the miss).
- `F3`: p + lambda (s - target)^2 + the interval score.
- `F4`: trained on p only and stopped on p + 10 (s - 0.90)^2 over the stopping rows.
"""

import math
import time
from dataclasses import dataclass, field
from typing import Final

import e00807_common as paths
import numpy as np
import torch
from torch import nn

HIDDEN: Final[int] = 32
SCALE_RANGE_LOG2: Final[float] = 3.0
LEARNING_RATE: Final[float] = 1e-3
WEIGHT_DECAY: Final[float] = 1e-4
BATCH_SIZE: Final[int] = 4_096
MAX_EPOCHS: Final[int] = 30
PATIENCE: Final[int] = 4
N_SCALED: Final[int] = paths.N_SCALED
LEVELS: Final[torch.Tensor] = torch.tensor(paths.LEVELS, dtype=torch.float32)
OFFSET_POSITIONS: Final[list[int]] = list(paths.OFFSET_POSITIONS)
MEDIAN_INDEX: Final[int] = paths.MEDIAN_INDEX
Q05_INDEX: Final[int] = paths.Q05_INDEX
Q95_INDEX: Final[int] = paths.Q95_INDEX
DEVICE: Final[torch.device] = torch.device("cpu")


@dataclass(frozen=True)
class LossSpec:
    """A loss: the pinball loss p plus optional coverage and interval-score terms.

    Attributes:
        lam: The weight of (s - target)^2, or 0.
        interval: The weight of the interval score, or 0.
    """

    lam: float = 0.0
    interval: float = 0.0


FORM_TRAIN: Final[dict[str, LossSpec]] = {
    "F0": LossSpec(),
    "F1a": LossSpec(lam=paths.LAMBDA["F1a"]),
    "F1b": LossSpec(lam=paths.LAMBDA["F1b"]),
    "F2": LossSpec(interval=paths.INTERVAL_WEIGHT["F2"]),
    "F3": LossSpec(lam=paths.LAMBDA["F3"], interval=paths.INTERVAL_WEIGHT["F3"]),
    "F4": LossSpec(),
}
FORM_STOP: Final[dict[str, LossSpec]] = {
    **FORM_TRAIN,
    "F4": LossSpec(lam=paths.LAMBDA["F4"]),
}


@dataclass(frozen=True)
class InputSpec:
    """Which input columns need special standardisation.

    Attributes:
        cloud: Indices of the cloud mean and spread: standardised on the rows that hold cloud
            (the others are NaN), and set to zero where the row holds none.
        flag: Indices of the presence flag, left unstandardised.
    """

    cloud: tuple[int, ...] = ()
    flag: tuple[int, ...] = ()


def count_parameters(*, n_inputs: int) -> int:
    """Return the number of parameters of the calibrator by arithmetic."""
    outputs = N_SCALED
    return (n_inputs * HIDDEN + HIDDEN) + (HIDDEN * HIDDEN + HIDDEN) + (HIDDEN * outputs + outputs)


class Calibrator(nn.Module):
    """Two hidden layers of 32 units with SiLU activations; the last layer starts at zero."""

    def __init__(self, *, n_inputs: int) -> None:
        """Build the layers."""
        super().__init__()
        self.body = nn.Sequential(
            nn.Linear(n_inputs, HIDDEN),
            nn.SiLU(),
            nn.Linear(HIDDEN, HIDDEN),
            nn.SiLU(),
        )
        self.head = nn.Linear(HIDDEN, N_SCALED)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Return the raw outputs z, one row per input row."""
        return self.head(self.body(x))


def adjust(
    *, z: torch.Tensor, base: torch.Tensor, hi: torch.Tensor, clip: bool = True, sort: bool = True
) -> torch.Tensor:
    """Return A2's quantiles (in units of `new_mw`) rescaled by the outputs z.

    Args:
        z: The raw outputs, rows by 12.
        base: A2's 13 quantiles in units of `new_mw`, rows by 13.
        hi: The upper clip of each row in units of `new_mw`, shape (rows,).
        clip: True to clip to [0, hi]; False returns the quantiles before the clip.
        sort: True to sort along the level axis (False to read the crossings).

    Returns:
        The adjusted quantiles, rows by 13.
    """
    median = base[:, MEDIAN_INDEX : MEDIAN_INDEX + 1]
    factor = torch.pow(2.0, SCALE_RANGE_LOG2 * torch.tanh(z))
    out = base.clone()
    out[:, OFFSET_POSITIONS] = median + factor * (base[:, OFFSET_POSITIONS] - median)
    if sort:
        out, _ = torch.sort(out, dim=1)
    if not clip:
        return out
    return torch.minimum(out.clamp(min=0.0), hi[:, None])


def pinball(
    *, quantiles: torch.Tensor, y: torch.Tensor, weights: torch.Tensor | None = None
) -> torch.Tensor:
    """Return the mean pinball loss over rows and the 13 levels; `y` is in units of `new_mw`.

    Args:
        quantiles: The quantiles, rows by 13.
        y: The observed power, shape (rows,).
        weights: Optional row weights of mean 1.

    Returns:
        The (weighted) mean pinball loss.
    """
    diff = y[:, None] - quantiles
    per_row = torch.maximum(LEVELS * diff, (LEVELS - 1.0) * diff).mean(dim=1)
    if weights is None:
        return per_row.mean()
    return (weights * per_row).mean()


def inside_share(*, raw: torch.Tensor, y: torch.Tensor, tau: float = paths.TAU) -> torch.Tensor:
    """Return the soft share of rows inside the 5% to 95% band, on the quantiles before the clip."""
    lower, upper = raw[:, Q05_INDEX], raw[:, Q95_INDEX]
    return (torch.sigmoid((y - lower) / tau) * torch.sigmoid((upper - y) / tau)).mean()


def interval_score(*, quantiles: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Return the mean interval score of the 5% to 95% band: its width plus 20 times the miss."""
    lower, upper = quantiles[:, Q05_INDEX], quantiles[:, Q95_INDEX]
    miss = torch.relu(lower - y) + torch.relu(y - upper)
    return ((upper - lower) + 20.0 * miss).mean()


def loss_value(
    *,
    spec: LossSpec,
    z: torch.Tensor,
    base: torch.Tensor,
    hi: torch.Tensor,
    y: torch.Tensor,
    weights: torch.Tensor | None = None,
    target: float = paths.TARGET_COVERAGE,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return the loss of one batch and its parts.

    Args:
        spec: The loss form.
        z: The raw outputs of the batch.
        base: A2's quantiles of the batch in units of `new_mw`.
        hi: The upper clip of each row.
        y: The observed power in units of `new_mw`.
        weights: Optional row weights of the pinball term.
        target: The coverage target of the inside share.

    Returns:
        The total loss and the pinball, share, and interval-score values (floats).
    """
    clipped = adjust(z=z, base=base, hi=hi)
    p = pinball(quantiles=clipped, y=y, weights=weights)
    total = p
    parts = {"p": float(p.detach())}
    if spec.lam > 0.0:
        raw = adjust(z=z, base=base, hi=hi, clip=False)
        share = inside_share(raw=raw, y=y)
        total = total + spec.lam * (share - target) ** 2
        parts["share"] = float(share.detach())
    if spec.interval > 0.0:
        score = interval_score(quantiles=clipped, y=y)
        total = total + spec.interval * score
        parts["interval"] = float(score.detach())
    return total, parts


@dataclass
class Fitted:
    """A trained calibrator with its standardisation and loss history."""

    model: Calibrator
    mean: np.ndarray
    std: np.ndarray
    spec: InputSpec = field(default_factory=InputSpec)
    history: dict[str, object] = field(default_factory=dict)


def input_statistics(*, x: np.ndarray, spec: InputSpec) -> tuple[np.ndarray, np.ndarray]:
    """Return the per-column mean and standard deviation of the training inputs.

    Cloud columns use the rows that hold cloud (non-NaN) only; a column with no such row gets mean 0
    and standard deviation 1. The presence flag gets mean 0 and standard deviation 1.
    """
    mean = np.zeros(x.shape[1])
    std = np.ones(x.shape[1])
    ordinary = [i for i in range(x.shape[1]) if i not in spec.cloud and i not in spec.flag]
    mean[ordinary] = x[:, ordinary].mean(axis=0)
    spread = x[:, ordinary].std(axis=0)
    std[ordinary] = np.where(spread > 0.0, spread, 1.0)
    for i in spec.cloud:
        column = x[:, i]
        present = column[np.isfinite(column)]
        if present.size >= 2:
            mean[i] = present.mean()
            std[i] = present.std() if present.std() > 0.0 else 1.0
    return mean, std


def standardise(
    *, x: np.ndarray, mean: np.ndarray, std: np.ndarray, spec: InputSpec
) -> torch.Tensor:
    """Return `x` standardised, with cloud NaNs set to zero, as float32.

    Args:
        x: The raw inputs, rows by input columns.
        mean: The per-column mean of the training rows.
        std: The per-column standard deviation of the training rows.
        spec: The arm's input specification, which names the cloud columns.

    Returns:
        The standardised inputs as a float32 tensor.

    Raises:
        ValueError: If a value is not finite after the cloud NaNs are set to zero, or a spread is 0.
    """
    z = (x - mean) / std
    if spec.cloud:
        cloud = list(spec.cloud)
        z[:, cloud] = np.where(np.isfinite(z[:, cloud]), z[:, cloud], 0.0)
    if not np.isfinite(z).all():
        msg = "a standardised input is NaN or infinite"
        raise ValueError(msg)
    if not (std > 0.0).all():
        msg = "an input has a zero standard deviation"
        raise ValueError(msg)
    return torch.from_numpy(z.astype(np.float32))


def fit(
    *,
    x_train: np.ndarray,
    base_train: np.ndarray,
    y_train: np.ndarray,
    hi_train: np.ndarray,
    x_stop: np.ndarray,
    base_stop: np.ndarray,
    y_stop: np.ndarray,
    hi_stop: np.ndarray,
    train_spec: LossSpec,
    stop_spec: LossSpec,
    seed: int,
    weights_train: np.ndarray | None = None,
    input_spec: InputSpec | None = None,
    target: float = paths.TARGET_COVERAGE,
    max_epochs: int = MAX_EPOCHS,
) -> Fitted:
    """Train one calibrator with AdamW, stopping on the stopping rows.

    Args:
        x_train: Training inputs, rows by inputs (not yet standardised).
        base_train: A2's 13 quantiles in units of `new_mw`, rows by 13.
        y_train: Observed power in units of `new_mw`.
        hi_train: The upper clip of each training row in units of `new_mw`.
        x_stop: The stopping rows' inputs.
        base_stop: The stopping rows' A2 quantiles.
        y_stop: The stopping rows' observed power.
        hi_stop: The stopping rows' upper clip.
        train_spec: The loss the network trains on.
        stop_spec: The loss the stopping rows are scored with (unweighted, one batch).
        seed: The seed of the initialisation and the batch order.
        weights_train: Optional recency weights of mean 1 for the pinball term of the training loss.
        input_spec: Which columns are cloud columns and which is the presence flag.
        target: The coverage target of the inside share.
        max_epochs: The most epochs to train.

    Returns:
        The calibrator at its best epoch, with the standardisation and the loss history.

    Raises:
        ValueError: If a non-cloud input holds a NaN.
    """
    spec = input_spec or InputSpec()
    non_cloud = [i for i in range(x_train.shape[1]) if i not in spec.cloud]
    for name, array in (("x_train", x_train), ("x_stop", x_stop)):
        if not np.isfinite(array[:, non_cloud]).all():
            msg = f"{name} holds a null or NaN outside the cloud columns"
            raise ValueError(msg)
    began = time.perf_counter()
    torch.manual_seed(seed)
    generator = torch.Generator().manual_seed(seed)
    mean, std = input_statistics(x=x_train, spec=spec)
    xt = standardise(x=x_train, mean=mean, std=std, spec=spec)
    bt = torch.from_numpy(base_train.astype(np.float32))
    yt = torch.from_numpy(y_train.astype(np.float32))
    ht = torch.from_numpy(hi_train.astype(np.float32))
    wt = None if weights_train is None else torch.from_numpy(weights_train.astype(np.float32))
    xs = standardise(x=x_stop, mean=mean, std=std, spec=spec)
    bs = torch.from_numpy(base_stop.astype(np.float32))
    ys = torch.from_numpy(y_stop.astype(np.float32))
    hs = torch.from_numpy(hi_stop.astype(np.float32))
    model = Calibrator(n_inputs=x_train.shape[1])
    optimiser = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    train_loss: list[float] = []
    stop_loss: list[float] = []
    stop_parts: list[dict[str, float]] = []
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
            loss, _ = loss_value(
                spec=train_spec,
                z=model(xt[index]),
                base=bt[index],
                hi=ht[index],
                y=yt[index],
                weights=None if wt is None else wt[index],
                target=target,
            )
            loss.backward()
            optimiser.step()
            total += float(loss.detach()) * len(index)
            count += len(index)
        model.eval()
        with torch.no_grad():
            val, parts = loss_value(
                spec=stop_spec, z=model(xs), base=bs, hi=hs, y=ys, target=target
            )
        train_loss.append(total / count)
        stop_loss.append(float(val))
        stop_parts.append(parts)
        if float(val) < best:
            best, best_epoch = float(val), epoch
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
        elif epoch - best_epoch >= PATIENCE:
            break
    model.load_state_dict(best_state)
    model.eval()
    history = {
        "train": train_loss,
        "stop": stop_loss,
        "stop_parts": stop_parts,
        "best_epoch": best_epoch,
        "n_train": int(xt.shape[0]),
        "n_stop": int(xs.shape[0]),
        "n_parameters": sum(p.numel() for p in model.parameters()),
        "epochs_run": len(train_loss),
        "seconds": time.perf_counter() - began,
        "train_spec": [train_spec.lam, train_spec.interval],
        "stop_spec": [stop_spec.lam, stop_spec.interval],
        "target": target,
        "weighted": weights_train is not None,
    }
    return Fitted(model=model, mean=mean, std=std, spec=spec, history=history)


def predict(
    *, fitted: Fitted, x: np.ndarray, base: np.ndarray, hi: np.ndarray
) -> tuple[np.ndarray, float, float]:
    """Return the adjusted quantiles, the crossing share, and the mean scale factor.

    The crossing share is the share of rows whose quantiles cross before sorting.

    Args:
        fitted: The trained calibrator.
        x: The inputs, rows by inputs.
        base: A2's 13 quantiles in units of `new_mw`.
        hi: The upper clip of each row in units of `new_mw`.

    Returns:
        The quantiles (units of `new_mw`, sorted, clipped), the crossing share, and the mean s_k.

    Raises:
        ValueError: If a non-cloud input holds a NaN.
    """
    non_cloud = [i for i in range(x.shape[1]) if i not in fitted.spec.cloud]
    if not np.isfinite(x[:, non_cloud]).all():
        msg = "the inputs of a scored row hold a null or NaN"
        raise ValueError(msg)
    xs = standardise(x=x, mean=fitted.mean, std=fitted.std, spec=fitted.spec)
    bs = torch.from_numpy(base.astype(np.float64))
    hs = torch.from_numpy(hi.astype(np.float64))
    with torch.no_grad():
        z = fitted.model(xs).double()
        raw = adjust(z=z, base=bs, hi=hs, sort=False)
        crossing = float((raw[:, 1:] < raw[:, :-1]).any(dim=1).float().mean())
        out = adjust(z=z, base=bs, hi=hs)
        scale = torch.pow(2.0, SCALE_RANGE_LOG2 * torch.tanh(z)).mean()
    return out.numpy(), crossing, float(scale)
