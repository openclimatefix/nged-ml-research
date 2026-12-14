"""Experiment 803: the summation network (stage 2), the ridge offset, and the two trainers.

Stage 2 reads, for each of the 14 groups, three moments of stage 1's mixture of three Gaussians:
the mean (already in the group's standardised units), the logarithm of the standard deviation, and
the skewness limited to `SKEW_LIMIT`. The three Gaussian components have no fixed order, so the
moments, which are symmetric sums over components, mean the same thing for every stage 1 network.
They are also differentiable in the mixture's parameters, so the national loss reaches stage 1 in
`H3` (quantiles found by bisection would not carry a gradient).

`SummationNet` adds the prediction of a ridge regression on the 14 mixture means to the three
component means of its national mixture. `train_stage2` trains stage 2 alone (stage 1's outputs are
inputs). `train_joint` trains stage 1 and stage 2 together on the national negative
log-likelihood plus a weighted group negative log-likelihood, starting from `H1`.
"""

import copy
import math
import time
from dataclasses import dataclass, field
from typing import Final, cast

import e00397_models as base
import numpy as np
import torch
from e00799_model import COMPONENTS, GbK1, mixture_nll
from e00799_settings import GRAD_CLIP, MIN_IMPROVEMENT
from e00803_settings import (
    H3_BATCH,
    H3_MAX_EPOCHS,
    H3_PATIENCE,
    H3_STAGE1_LR,
    H3_STAGE2_LR,
    MOMENTS,
    N_GROUPS,
    RIDGE_ALPHA,
    SKEW_LIMIT,
    STAGE2_BATCH,
    STAGE2_DROPOUT,
    STAGE2_HIDDEN,
    STAGE2_LR,
    STAGE2_MAX_EPOCHS,
    STAGE2_PATIENCE,
    STAGE2_WEIGHT_DECAY,
)
from torch import nn

N_LAG_INPUTS: Final[int] = 6
"""The day and week lags' value, missing flag, and age (the first 6 columns of the lag block)."""
N_OUT: Final[int] = 3 * COMPONENTS
MIN_VARIANCE: Final[float] = 1e-8
STD_FLOOR: Final[float] = 1e-6


def mixture_moments(*, out: torch.Tensor) -> torch.Tensor:
    """Return the mean, log standard deviation, and skewness of each mixture, in closed form.

    Args:
        out: Raw mixture outputs (..., 9): log weights, means, log standard deviations.

    Returns:
        Moments (..., 3). The skewness is clamped to +/- `SKEW_LIMIT`.
    """
    log_w, mean, std = base.mixture_parts(out=out, components=COMPONENTS)
    weight = log_w.exp()
    centre = (weight * mean).sum(dim=-1)
    deviation = mean - centre[..., None]
    variance = (weight * (std**2 + deviation**2)).sum(dim=-1).clamp(min=MIN_VARIANCE)
    third = (weight * (deviation**3 + 3 * deviation * std**2)).sum(dim=-1)
    skew = (third / variance**1.5).clamp(-SKEW_LIMIT, SKEW_LIMIT)
    return torch.stack([centre, 0.5 * torch.log(variance), skew], dim=-1)


assert len(MOMENTS) == 3


def fit_ridge(*, features: np.ndarray, target: np.ndarray) -> tuple[np.ndarray, float]:
    """Fit a ridge regression with an intercept, closed form.

    Args:
        features: The inputs (rows, columns).
        target: The target (rows,).

    Returns:
        The coefficients and the intercept.
    """
    if not len(features):
        msg = "the ridge fit has no rows"
        raise ValueError(msg)
    centre = features.mean(axis=0)
    y_centre = float(target.mean())
    x = features - centre
    gram = x.T @ x + RIDGE_ALPHA * len(x) * np.eye(x.shape[1])
    coef = np.linalg.solve(gram, x.T @ (target - y_centre))
    return coef, float(y_centre - centre @ coef)


@dataclass
class InputScale:
    """The mean and standard deviation of each of the 42 moment inputs over the training rows.

    Attributes:
        mean: Shape (14, 3).
        std: Shape (14, 3).
    """

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, *, moments: np.ndarray) -> InputScale:
        """Fit the scale on moments (rows, 14, 3)."""
        return cls(
            mean=moments.mean(axis=0),
            std=np.maximum(moments.std(axis=0), STD_FLOOR),
        )


class SummationNet(nn.Module):
    """Stage 2: moments of the 14 group forecasts, the national lags, and optionally weather."""

    ridge_coef: torch.Tensor
    ridge_intercept: torch.Tensor
    in_mean: torch.Tensor
    in_std: torch.Tensor

    def __init__(
        self,
        *,
        scale: InputScale,
        ridge_coef: np.ndarray,
        ridge_intercept: float,
        widths: tuple[int, int, int, int] | None,
    ) -> None:
        """Build the network.

        Args:
            scale: The moments' standardiser.
            ridge_coef: The ridge coefficients on the 14 mixture means.
            ridge_intercept: The ridge intercept.
            widths: The national row's (weather, history, datetime, mixer) widths where the
                encoders are read (`H1`), or None (`H2`).
        """
        super().__init__()
        self.register_buffer("in_mean", torch.tensor(scale.mean, dtype=torch.float32))
        self.register_buffer("in_std", torch.tensor(scale.std, dtype=torch.float32))
        self.register_buffer("ridge_coef", torch.tensor(ridge_coef, dtype=torch.float32))
        self.register_buffer("ridge_intercept", torch.tensor(ridge_intercept, dtype=torch.float32))
        self.widths = widths
        core = N_LAG_INPUTS + N_GROUPS * len(MOMENTS)
        if widths is not None:
            weather, history, datetime_, mixer = widths
            self.weather = _mlp(n_in=weather + history, hidden=STAGE2_HIDDEN, n_out=32)
            self.datetime = _mlp(n_in=datetime_, hidden=STAGE2_HIDDEN, n_out=32)
            core += 64 + mixer
        self.mixer = _mlp(n_in=core, hidden=STAGE2_HIDDEN, n_out=N_OUT, layers=2)
        last = cast("nn.Linear", self.mixer[-1])
        nn.init.zeros_(last.weight)
        nn.init.zeros_(last.bias)

    def offset(self, *, means: torch.Tensor) -> torch.Tensor:
        """Return the ridge prediction of the national target from the 14 mixture means."""
        return means @ self.ridge_coef + self.ridge_intercept

    def forward(
        self, *, group_out: torch.Tensor, lag: torch.Tensor, national: torch.Tensor | None
    ) -> torch.Tensor:
        """Return the national mixture's 9 raw outputs.

        Args:
            group_out: Stage 1's raw outputs (rows, 14, 9).
            lag: The national lag block's first 6 columns (rows, 6).
            national: The national row's standardised weather, history, date-time, and mixer
                columns (rows, columns) where the encoders are read, else None.

        Returns:
            The raw outputs, with the ridge offset added to the three means.
        """
        moments = mixture_moments(out=group_out)
        standard = (moments - self.in_mean) / self.in_std
        parts = [lag, standard.flatten(start_dim=1)]
        if self.widths is not None:
            if national is None:
                msg = "this network reads the national columns"
                raise ValueError(msg)
            weather, history, datetime_, _ = self.widths
            hw = nn.functional.gelu(self.weather(national[:, : weather + history]))
            hd = nn.functional.gelu(
                self.datetime(national[:, weather + history : weather + history + datetime_])
            )
            parts = [hw, hd, *parts, national[:, weather + history + datetime_ :]]
        out = self.mixer(torch.cat(parts, dim=-1))
        k = COMPONENTS
        shift = self.offset(means=moments[..., 0])[:, None]
        return torch.cat([out[:, :k], out[:, k : 2 * k] + shift, out[:, 2 * k :]], dim=-1)


def _mlp(*, n_in: int, hidden: int, n_out: int, layers: int = 1) -> nn.Sequential:
    """Return a GELU MLP with dropout and `layers` hidden layers."""
    modules: list[nn.Module] = []
    width = n_in
    for _ in range(layers):
        modules += [nn.Linear(width, hidden), nn.GELU(), nn.Dropout(STAGE2_DROPOUT)]
        width = hidden
    modules.append(nn.Linear(width, n_out))
    return nn.Sequential(*modules)


@dataclass
class Stage2Data:
    """One row set of stage 2.

    Attributes:
        group_out: Stage 1's raw outputs, (rows, 14, 9).
        lag: The national lag block's first 6 columns, (rows, 6).
        national: The national row's standardised columns, (rows, columns).
        z: The standardised national target, (rows,).
        group_z: The standardised group targets, (rows, 14); used by the joint training.
        group_x: The group rows' inputs, (rows, 14, columns); used by the joint training.
    """

    group_out: torch.Tensor
    lag: torch.Tensor
    national: torch.Tensor
    z: torch.Tensor
    group_z: torch.Tensor | None = None
    group_x: torch.Tensor | None = None

    def __len__(self) -> int:
        """Return the number of rows."""
        return len(self.z)

    def to(self, *, device: str) -> Stage2Data:
        """Return the data on a device."""
        return Stage2Data(
            group_out=self.group_out.to(device),
            lag=self.lag.to(device),
            national=self.national.to(device),
            z=self.z.to(device),
            group_z=None if self.group_z is None else self.group_z.to(device),
            group_x=None if self.group_x is None else self.group_x.to(device),
        )


@dataclass
class FitResult:
    """What one stage 2 or joint fit reports.

    Attributes:
        epochs: Epochs run.
        best_epoch: The 0-based kept epoch, or -1 where the starting weights were kept.
        best_val: The held-out loss of the kept state.
        initial_val: The held-out loss before the first update.
        fallback: Whether the starting weights were kept because no epoch improved on them.
        seconds: Wall-clock seconds.
        log: One record per epoch.
    """

    epochs: int
    best_epoch: int
    best_val: float
    initial_val: float
    fallback: bool
    seconds: float
    log: list[dict[str, float]] = field(default_factory=list)


def _national_args(*, net: SummationNet, data: Stage2Data, index: torch.Tensor) -> dict:
    """Return the keyword arguments of `SummationNet.forward` for a batch of rows."""
    return {
        "group_out": data.group_out[index],
        "lag": data.lag[index],
        "national": data.national[index] if net.widths is not None else None,
    }


def held_loss(*, net: SummationNet, data: Stage2Data) -> float:
    """Return the unweighted mean national negative log-likelihood of a row set."""
    net.eval()
    with torch.no_grad():
        pieces = [
            mixture_nll(out=net(**_national_args(net=net, data=data, index=b)), z=data.z[b])
            for b in torch.arange(len(data), device=data.z.device).split(8_192)
        ]
    return float(torch.cat(pieces).mean())


def train_stage2(
    *, net: SummationNet, train: Stage2Data, held: Stage2Data, seed: int, max_epochs: int | None
) -> FitResult:
    """Train stage 2 in place and load the kept state back (799's `train_step` rules).

    One step, flat weights, AdamW, the weighted loss with equal weights, gradient clipping, the best
    epoch kept (an improvement must exceed `MIN_IMPROVEMENT`), and a stop after
    `STAGE2_PATIENCE` epochs without one.

    Args:
        net: The network.
        train: The training rows (out of fold, except in `H1-ins`).
        held: The early-stopping rows.
        seed: The seed.
        max_epochs: A cap below `STAGE2_MAX_EPOCHS`, for a smoke run, or None.

    Returns:
        The fit's result.

    Raises:
        ValueError: If a row set is empty or no epoch gave a finite held-out loss.
    """
    if not len(train) or not len(held):
        msg = f"stage 2 has {len(train)} training and {len(held)} held-out rows"
        raise ValueError(msg)
    started = time.monotonic()
    torch.manual_seed(seed)
    optimiser = torch.optim.AdamW(net.parameters(), lr=STAGE2_LR, weight_decay=STAGE2_WEIGHT_DECAY)
    epochs_allowed = min(STAGE2_MAX_EPOCHS, max_epochs or STAGE2_MAX_EPOCHS)
    initial = held_loss(net=net, data=held)
    best, best_state, best_epoch, stale = math.inf, None, -1, 0
    log: list[dict[str, float]] = []
    epochs = 0
    for epoch in range(epochs_allowed):
        net.train()
        order = torch.randperm(len(train), device=train.z.device)
        total = 0.0
        for batch in order.split(STAGE2_BATCH):
            nll = mixture_nll(
                out=net(**_national_args(net=net, data=train, index=batch)), z=train.z[batch]
            ).mean()
            optimiser.zero_grad()
            nll.backward()
            nn.utils.clip_grad_norm_(net.parameters(), GRAD_CLIP)
            optimiser.step()
            total += float(nll.detach()) * len(batch)
        val = held_loss(net=net, data=held)
        epochs = epoch + 1
        log.append({"epoch": epoch, "train_loss": total / len(train), "val_nll": val})
        if val < best - MIN_IMPROVEMENT:
            best, best_epoch, stale = val, epoch, 0
            best_state = copy.deepcopy(net.state_dict())
        else:
            stale += 1
            if stale >= STAGE2_PATIENCE:
                break
    if best_state is None:
        msg = "stage 2 produced no finite held-out loss"
        raise ValueError(msg)
    net.load_state_dict(best_state)
    net.eval()
    return FitResult(epochs, best_epoch, best, initial, False, time.monotonic() - started, log)


def group_forward(
    *, stage1: GbK1, data: Stage2Data, index: torch.Tensor, series: torch.Tensor
) -> torch.Tensor:
    """Return stage 1's raw outputs (rows, 14, 9) for a batch of national hours.

    Args:
        stage1: Stage 1, with its expected-input table attached and widths set.
        data: The row set; `group_x` must be set.
        index: The batch's row indices.
        series: The 14 groups' series indices.

    Returns:
        The raw outputs.

    Raises:
        ValueError: If the row set holds no group inputs.
    """
    if data.group_x is None:
        msg = "the joint training needs the group inputs"
        raise ValueError(msg)
    x = data.group_x[index]
    flat = stage1(x.reshape(-1, x.shape[-1]), series.repeat(len(index)))
    return flat.reshape(len(index), N_GROUPS, -1)


def joint_loss(
    *,
    stage1: GbK1,
    net: SummationNet,
    data: Stage2Data,
    index: torch.Tensor,
    series: torch.Tensor,
    group_weight: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the joint objective and its national part for a batch of national hours.

    Args:
        stage1: Stage 1.
        net: Stage 2.
        data: The row set.
        index: The batch's row indices.
        series: The 14 groups' series indices.
        group_weight: The weight of the mean group negative log-likelihood.

    Returns:
        The objective (the national loss plus the weighted group loss) and the national loss.
    """
    group_out = group_forward(stage1=stage1, data=data, index=index, series=series)
    national = mixture_nll(
        out=net(
            group_out=group_out,
            lag=data.lag[index],
            national=data.national[index] if net.widths is not None else None,
        ),
        z=data.z[index],
    ).mean()
    if group_weight == 0.0 or data.group_z is None:
        return national, national
    group = mixture_nll(
        out=group_out.reshape(-1, group_out.shape[-1]), z=data.group_z[index].flatten()
    )
    return national + group_weight * group.mean(), national


def train_joint(
    *,
    stage1: GbK1,
    net: SummationNet,
    train: Stage2Data,
    held: Stage2Data,
    series: torch.Tensor,
    group_weight: float,
    seed: int,
    max_epochs: int | None,
) -> FitResult:
    """Train stage 1 and stage 2 together from `H1`, keeping `H1` if no epoch improves.

    Early stopping reads `held` (the held weeks, forecast with the knot clamped). The objective of
    the held rows is the same joint objective. If no epoch lowers it by more than
    `MIN_IMPROVEMENT`, both networks keep their starting weights, so the arm equals `H1`.

    Args:
        stage1: The all-rows stage 1 network, in place.
        net: `H1`'s stage 2 network, in place.
        train: The training rows, whose group inputs are in-sample for stage 1.
        held: The held-week rows.
        series: The 14 groups' series indices.
        group_weight: The weight of the group loss.
        seed: The seed.
        max_epochs: A cap below `H3_MAX_EPOCHS`, or None.

    Returns:
        The result; `fallback` says whether `H1`'s weights were kept.

    Raises:
        ValueError: If a row set is empty.
    """
    if not len(train) or not len(held):
        msg = f"the joint training has {len(train)} training and {len(held)} held-out rows"
        raise ValueError(msg)
    started = time.monotonic()
    torch.manual_seed(seed)
    parameters = [
        {"params": [p for p in stage1.parameters() if p.requires_grad], "lr": H3_STAGE1_LR},
        {"params": list(net.parameters()), "lr": H3_STAGE2_LR},
    ]
    optimiser = torch.optim.AdamW(parameters, weight_decay=STAGE2_WEIGHT_DECAY)

    def held_objective() -> float:
        stage1.eval()
        net.eval()
        with torch.no_grad():
            values = [
                joint_loss(
                    stage1=stage1,
                    net=net,
                    data=held,
                    index=b,
                    series=series,
                    group_weight=group_weight,
                )[0]
                * len(b)
                for b in torch.arange(len(held), device=held.z.device).split(H3_BATCH)
            ]
        return float(torch.stack(values).sum()) / len(held)

    initial = held_objective()
    start1 = copy.deepcopy(stage1.state_dict())
    start2 = copy.deepcopy(net.state_dict())
    best, best_state, best_epoch, stale = initial, None, -1, 0
    log: list[dict[str, float]] = []
    epochs = 0
    for epoch in range(min(H3_MAX_EPOCHS, max_epochs or H3_MAX_EPOCHS)):
        stage1.train()
        net.train()
        order = torch.randperm(len(train), device=train.z.device)
        total = 0.0
        for batch in order.split(H3_BATCH):
            loss, _ = joint_loss(
                stage1=stage1,
                net=net,
                data=train,
                index=batch,
                series=series,
                group_weight=group_weight,
            )
            optimiser.zero_grad()
            (loss + stage1.penalty()).backward()
            nn.utils.clip_grad_norm_(
                [
                    p
                    for g in cast("list[dict[str, list[torch.nn.Parameter]]]", parameters)
                    for p in g["params"]
                ],
                GRAD_CLIP,
            )
            optimiser.step()
            total += float(loss.detach()) * len(batch)
        val = held_objective()
        epochs = epoch + 1
        log.append({"epoch": epoch, "train_loss": total / len(train), "val_nll": val})
        if val < best - MIN_IMPROVEMENT:
            best, best_epoch, stale = val, epoch, 0
            best_state = (copy.deepcopy(stage1.state_dict()), copy.deepcopy(net.state_dict()))
        else:
            stale += 1
            if stale >= H3_PATIENCE:
                break
    fallback = best_state is None
    if fallback:
        stage1.load_state_dict(start1)
        net.load_state_dict(start2)
    else:
        stage1.load_state_dict(best_state[0])
        net.load_state_dict(best_state[1])
    stage1.eval()
    net.eval()
    return FitResult(epochs, best_epoch, best, initial, fallback, time.monotonic() - started, log)
