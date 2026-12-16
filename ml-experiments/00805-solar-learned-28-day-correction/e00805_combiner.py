"""The combiner of experiment 805: a log-linear model of three factors, fitted on the pinball loss.

For one row, E0 gives 11 quantiles q_1 to q_11 with median q_6, and the combiner outputs three
numbers, each a linear function of the scaled features plus an intercept:

    q'_k = clip(m * (q_6 + s_side(k) * (q_k - q_6)), 0, new_mw),   m = exp(z_0)
    s_lower = exp(z_1) for q01 to q40,  s_upper = exp(z_2) for q60 to q99.

The median is `m * q_6`. With all weights and intercepts zero the combiner returns E0 exactly. Arm
`Lbias` learns `z_0` only (both widening factors stay 1). The loss is the mean pinball loss over
the 11 levels in points of capacity, plus `lam` times the squared weights (intercepts excluded),
minimised by Adam from zero weights, so every fit is deterministic. Features are scaled by their
training standard deviation without centring, so a raw feature value of 0 stays 0.
"""

from dataclasses import dataclass
from typing import Final

import e00666_common as common
import e00792_score as e792
import e00805_common as paths
import numpy as np
import torch

LEVELS: Final[np.ndarray] = np.array([e792.LEVELS[q] for q in common.QUANTILES], dtype=np.float32)
Q50: Final[int] = common.QUANTILES.index("q50")
LOWER: Final[np.ndarray] = np.array([i < Q50 for i in range(len(common.QUANTILES))])
UPPER: Final[np.ndarray] = np.array([i > Q50 for i in range(len(common.QUANTILES))])


@dataclass(frozen=True)
class Fit:
    """One fitted combiner: scaled-feature weights, intercepts, the scale, and the fit's record."""

    weights: np.ndarray
    intercept: np.ndarray
    scale: np.ndarray
    record: dict[str, object]


def scale_of(*, x: np.ndarray) -> np.ndarray:
    """Return each feature's standard deviation over the rows, or 1 where it is constant."""
    sd = x.std(axis=0)
    return np.where(sd > 1e-9, sd, 1.0)


def factors(*, z: torch.Tensor, outputs: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return the multiplier and the widening factor of each quantile for the outputs z."""
    m = torch.exp(z[:, 0])
    if outputs == 1:
        ones = torch.ones_like(m)
        return m, ones, ones
    return m, torch.exp(z[:, 1]), torch.exp(z[:, 2])


def corrected(
    *, z: torch.Tensor, q: torch.Tensor, upper_bound: torch.Tensor, outputs: int
) -> torch.Tensor:
    """Return the corrected quantiles, shape (rows, 11), in the units of `q`.

    Args:
        z: The (rows, outputs) linear outputs.
        q: The (rows, 11) quantiles of E0.
        upper_bound: The (rows,) cap on every quantile.
        outputs: 1 for `Lbias`, 3 otherwise.

    Returns:
        The corrected quantiles, clipped to the range 0 to `upper_bound`.
    """
    m, s_lower, s_upper = factors(z=z, outputs=outputs)
    median = q[:, Q50 : Q50 + 1]
    lower = torch.as_tensor(LOWER, device=q.device)[None, :]
    upper = torch.as_tensor(UPPER, device=q.device)[None, :]
    s = torch.where(lower, s_lower[:, None], torch.where(upper, s_upper[:, None], 1.0))
    raw = m[:, None] * (median + s * (q - median))
    return torch.minimum(torch.clamp(raw, min=0.0), upper_bound[:, None])


def pinball(*, q: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
    """Return the mean pinball loss over the rows and the 11 levels."""
    levels = torch.as_tensor(LEVELS, device=q.device, dtype=q.dtype)[None, :]
    diff = y[:, None] - q
    return torch.maximum(levels * diff, (levels - 1.0) * diff).mean()


def fit(
    *,
    x: np.ndarray,
    q: np.ndarray,
    y: np.ndarray,
    upper_bound: np.ndarray,
    lam: float,
    outputs: int,
    validation: dict[str, np.ndarray] | None = None,
) -> Fit:
    """Fit the combiner by Adam on the penalised pinball loss, in points of capacity.

    Args:
        x: The (rows, features) unscaled features.
        q: The (rows, 11) quantiles of E0 in points of capacity.
        y: The (rows,) observed power in points of capacity.
        upper_bound: The (rows,) cap on every corrected quantile in points of capacity.
        lam: The ridge penalty on the squared weights.
        outputs: 1 for `Lbias`, 3 for the full combiner.
        validation: Optional held-out rows with the keys `x`, `q`, `y`, and `ub` (as the arguments
            above). Their unpenalised loss is logged every `HISTORY_EVERY` steps and never enters
            the fit.

    Returns:
        The fitted weights, intercepts, feature scale, and a record of the loss history (training
        and, when `validation` is given, validation loss every `HISTORY_EVERY` steps).

    Raises:
        ValueError: If there are no rows.
    """
    if x.shape[0] == 0:
        msg = "the combiner has no training rows"
        raise ValueError(msg)
    scale = scale_of(x=x)
    xs = torch.as_tensor((x / scale).astype(np.float32))
    qt = torch.as_tensor(q.astype(np.float32))
    yt = torch.as_tensor(y.astype(np.float32))
    ub = torch.as_tensor(upper_bound.astype(np.float32))
    weights = torch.zeros((x.shape[1], outputs), requires_grad=True)
    intercept = torch.zeros(outputs, requires_grad=True)
    optimiser = torch.optim.Adam([weights, intercept], lr=paths.LEARNING_RATE)
    held = None
    if validation is not None:
        held = (
            torch.as_tensor((validation["x"] / scale).astype(np.float32)),
            torch.as_tensor(validation["q"].astype(np.float32)),
            torch.as_tensor(validation["y"].astype(np.float32)),
            torch.as_tensor(validation["ub"].astype(np.float32)),
        )
    losses: list[float] = []
    validation_losses: list[float] = []
    for step in range(paths.STEPS):
        if held is not None and step % paths.HISTORY_EVERY == 0:
            with torch.no_grad():
                zv = held[0] @ weights + intercept
                validation_losses.append(
                    float(
                        pinball(
                            q=corrected(z=zv, q=held[1], upper_bound=held[3], outputs=outputs),
                            y=held[2],
                        )
                    )
                )
        optimiser.zero_grad()
        z = xs @ weights + intercept
        loss = pinball(q=corrected(z=z, q=qt, upper_bound=ub, outputs=outputs), y=yt)
        (loss + lam * (weights**2).sum()).backward()
        optimiser.step()
        losses.append(float(loss.detach()))
    last, earlier = losses[-1], losses[-1 - paths.CONVERGENCE_STEPS]
    change = abs(last - earlier) / max(abs(last), 1e-12)
    record: dict[str, object] = {
        "lambda": lam,
        "outputs": outputs,
        "rows": int(x.shape[0]),
        "train_loss_first": losses[0],
        "train_loss_last": last,
        "max_abs_weight": float(np.abs(weights.detach().numpy()).max()),
        "relative_change_last_50": change,
        "converged": bool(change <= paths.CONVERGENCE_TOLERANCE),
        "history_every": paths.HISTORY_EVERY,
        "train_loss_history": losses[:: paths.HISTORY_EVERY],
        "validation_loss_history": validation_losses,
    }
    return Fit(
        weights=weights.detach().numpy(),
        intercept=intercept.detach().numpy(),
        scale=scale,
        record=record,
    )


def predict(*, model: Fit, x: np.ndarray, q: np.ndarray, upper_bound: np.ndarray) -> np.ndarray:
    """Return the corrected quantiles of every row, shape (rows, 11), in the units of `q`."""
    outputs = model.weights.shape[1]
    xs = torch.as_tensor(x / model.scale, dtype=torch.float64)
    z = xs @ torch.as_tensor(model.weights, dtype=torch.float64) + torch.as_tensor(
        model.intercept, dtype=torch.float64
    )
    out = corrected(
        z=z,
        q=torch.as_tensor(q, dtype=torch.float64),
        upper_bound=torch.as_tensor(upper_bound, dtype=torch.float64),
        outputs=outputs,
    )
    return out.detach().numpy()


def validation_loss(
    *, model: Fit, x: np.ndarray, q: np.ndarray, y: np.ndarray, upper_bound: np.ndarray
) -> float:
    """Return the mean pinball loss of a fitted combiner on held-out rows (no penalty)."""
    out = predict(model=model, x=x, q=q, upper_bound=upper_bound)
    return float(pinball(q=torch.as_tensor(out), y=torch.as_tensor(y.astype(np.float64))))
