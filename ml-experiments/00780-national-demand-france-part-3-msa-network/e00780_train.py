"""Experiment 780: batch assembly on the device, the training loop of one step, and the forecast.

`Source` holds a chain's standardised dense arrays on the device, and `SampleTensors` one row set's
samples with their history index (`e00780_world.history_index`). `assemble` cuts one batch out of
them by index: the target row's columns, each history row's weather (row 1 from the target day's
row-1 array, every other row from its own day's array), date-time columns, and demand, which is
the raw demand times the target day's regional factor, standardised by the series' training mean
and standard deviation, and zero where the history index does not make it visible.
`e00780_world.history_inputs` is the same assembly in numpy, and a test holds the two equal.

`train_step` follows experiment 779's `train_step` (experiment 710's `train_stage` for arm
`FTh90d`), with samples in place of hourly rows: AdamW at the step's learning rate, batches of
`batch_samples` samples in a fresh random order each epoch, the weighted negative log-likelihood
`(w * nll).sum() / w.sum()` over every target token in the loss (a sample's weight on each of its
tokens), gradients clipped to norm `GRAD_CLIP`, the unweighted mean negative log-likelihood of the
held-out tokens after each epoch, the best epoch kept (an improvement must exceed
`MIN_IMPROVEMENT`), and a stop after `patience` epochs without one. The network has no offset
knots, so no knot penalty is added.
"""

import math
import time
from dataclasses import dataclass, field
from typing import Final

import numpy as np
import torch
from e00779_settings import GRAD_CLIP, MIN_IMPROVEMENT, WEIGHT_DECAY, Step
from e00779_world import TargetScale
from e00780_model import FranceMsaNet, GridInputs, per_token_nll, standardised_quantiles
from e00780_world import HistoryIndex, Samples, StandardArrays, World

PREDICT_BATCH: Final[int] = 512
"""Samples per forward pass when forecasting or validating."""


@dataclass
class Source:
    """One chain's standardised dense arrays on a device (S series, D days).

    Attributes:
        top_weather: (S, D, 25, W) float16.
        top_history: (S, D, 25, H) float16.
        top_mixer: (S, D, 25, X) float16.
        datetime: (S, D, 25, T) float16.
        own_weather: (S, D, 25, W) float16.
        row1_weather: (S, D, 25, W) float16.
        demand_mw: (S, D, 25) float32, NaN where missing.
        factor: (S, D) float32, the target day's regional factor.
        target_z: (S, D, 25) float32, NaN where unknown.
        token_exists: (D, 25) bool.
        day_type: (D,) long.
        mean_mw: (S,) float32, each series' training mean.
        std_mw: (S,) float32, each series' training standard deviation.
    """

    top_weather: torch.Tensor
    top_history: torch.Tensor
    top_mixer: torch.Tensor
    datetime: torch.Tensor
    own_weather: torch.Tensor
    row1_weather: torch.Tensor
    demand_mw: torch.Tensor
    factor: torch.Tensor
    target_z: torch.Tensor
    token_exists: torch.Tensor
    day_type: torch.Tensor
    mean_mw: torch.Tensor
    std_mw: torch.Tensor

    @classmethod
    def of(cls, *, world: World, arrays: StandardArrays, scale: TargetScale, device: str) -> Source:
        """Move a chain's arrays to the device.

        Args:
            world: The world, for the demand, the factors, the calendar, and the day types.
            arrays: The standardised arrays.
            scale: The target scale.
            device: The torch device.

        Returns:
            The source.
        """

        def half(values: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(values.astype(np.float16)).to(device)

        def single(values: np.ndarray) -> torch.Tensor:
            return torch.from_numpy(np.ascontiguousarray(values, dtype=np.float32)).to(device)

        return cls(
            top_weather=half(arrays.top_weather),
            top_history=half(arrays.top_history),
            top_mixer=half(arrays.top_mixer),
            datetime=half(arrays.datetime),
            own_weather=half(arrays.own_weather),
            row1_weather=half(arrays.row1_weather),
            demand_mw=single(world.demand_mw),
            factor=single(world.factor),
            target_z=single(arrays.target_z),
            token_exists=torch.from_numpy(np.array(world.token_exists)).to(device),
            day_type=torch.from_numpy(np.array(world.day_type)).to(device),
            mean_mw=single(scale.mean_mw),
            std_mw=single(scale.std_mw),
        )


@dataclass
class SampleTensors:
    """One row set's samples and history index on a device.

    Attributes:
        series: (N,) long.
        day: (N,) long.
        weight: (N,) float32.
        token_mask: (N, 25) bool, the tokens in the loss or the forecast.
        hist_day: (N, 14) long.
        row1: (N, 14) bool.
        row_exists: (N, 14) bool.
        visible: (N, 14, 25) bool.
    """

    series: torch.Tensor
    day: torch.Tensor
    weight: torch.Tensor
    token_mask: torch.Tensor
    hist_day: torch.Tensor
    row1: torch.Tensor
    row_exists: torch.Tensor
    visible: torch.Tensor

    @classmethod
    def of(cls, *, samples: Samples, index: HistoryIndex, device: str) -> SampleTensors:
        """Move a row set's samples and history index to the device.

        Args:
            samples: The samples.
            index: Their history index.
            device: The torch device.

        Returns:
            The tensors.
        """
        return cls(
            series=torch.from_numpy(np.array(samples.series)).to(device),
            day=torch.from_numpy(np.array(samples.day)).to(device),
            weight=torch.from_numpy(samples.weight.astype(np.float32)).to(device),
            token_mask=torch.from_numpy(np.array(samples.token_mask)).to(device),
            hist_day=torch.from_numpy(np.array(index.day)).to(device),
            row1=torch.from_numpy(np.array(index.row1)).to(device),
            row_exists=torch.from_numpy(np.array(index.row_exists)).to(device),
            visible=torch.from_numpy(np.array(index.visible)).to(device),
        )

    def __len__(self) -> int:
        """Return the number of samples."""
        return len(self.series)


def assemble(
    *, source: Source, samples: SampleTensors, idx: torch.Tensor
) -> tuple[GridInputs, torch.Tensor, torch.Tensor]:
    """Return one batch's inputs, its target (NaN outside the token mask), and its weights.

    Args:
        source: The chain's arrays.
        samples: The row set.
        idx: (B,) the samples of the batch.

    Returns:
        The inputs, the target (B, 25), and the weights (B,).
    """
    s = samples.series[idx]
    d = samples.day[idx]
    hd = samples.hist_day[idx]
    s2 = s[:, None]
    row1 = samples.row1[idx]
    own = source.own_weather[s2, hd].float()
    first = source.row1_weather[s, d].float()[:, None]
    row_exists = samples.row_exists[idx]
    weather = torch.where(row1[..., None, None], first, own)
    weather = torch.where(row_exists[..., None, None], weather, torch.zeros_like(weather))
    visible = samples.visible[idx]
    raw = source.demand_mw[s2, hd] * source.factor[s, d][:, None, None]
    z = (raw - source.mean_mw[s][:, None, None]) / source.std_mw[s][:, None, None]
    z = torch.where(visible, z, torch.zeros_like(z))
    inputs = GridInputs(
        series=s,
        top_weather=source.top_weather[s, d].float(),
        top_history=source.top_history[s, d].float(),
        top_datetime=source.datetime[s, d].float(),
        top_mixer=source.top_mixer[s, d].float(),
        top_exists=source.token_exists[d],
        hist_weather=weather,
        hist_datetime=source.datetime[s2, hd].float(),
        hist_power=z,
        hist_visible=visible,
        hist_exists=source.token_exists[hd],
        row_exists=row_exists,
        day_type_top=source.day_type[d],
        day_type_hist=source.day_type[hd],
    )
    mask = samples.token_mask[idx]
    target = torch.where(
        mask, source.target_z[s, d], torch.full_like(mask, torch.nan, dtype=torch.float32)
    )
    return inputs, target, samples.weight[idx]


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
        train_samples: The training samples.
        val_samples: The held-out samples.
        train_tokens: The training tokens in the loss.
        log: One record per epoch: `epoch`, `train_loss` (the weighted mean of the batch losses),
            `val_nll`, and `seconds`.
    """

    step: str
    epochs: int
    best_epoch: int
    best_val: float
    initial_val: float
    stopped_by: str
    seconds: float
    train_samples: int
    val_samples: int
    train_tokens: int
    log: list[dict[str, float]] = field(default_factory=list)


def batches(*, n: int, size: int, device: torch.device | str) -> list[torch.Tensor]:
    """Return the sample indices 0 to `n - 1` in order, split into batches of `size`."""
    return list(torch.arange(n, device=device).split(size))


def held_out_loss(*, model: FranceMsaNet, source: Source, data: SampleTensors) -> float:
    """Return the unweighted mean negative log-likelihood of the held-out tokens.

    Args:
        model: The network.
        source: The chain's arrays.
        data: The held-out samples.

    Returns:
        The loss.
    """
    model.eval()
    total = torch.zeros((), dtype=torch.float64, device=data.series.device)
    count = 0
    with torch.no_grad():
        for idx in batches(n=len(data), size=PREDICT_BATCH, device=data.series.device):
            inputs, target, _ = assemble(source=source, samples=data, idx=idx)
            ok = ~torch.isnan(target)
            nll = per_token_nll(out=model(inputs).out, target=torch.nan_to_num(target))
            total += nll[ok].double().sum()
            count += int(ok.sum())
    return float(total / max(count, 1))


def train_step(
    *,
    model: FranceMsaNet,
    step: Step,
    source: Source,
    train: SampleTensors,
    val: SampleTensors,
    seed: int,
    batch_samples: int,
    max_epochs: int | None = None,
) -> StepResult:
    """Train in place for one step and load the kept state back into `model`.

    Args:
        model: The network, changed in place.
        step: The step's rules (learning rate, epochs, patience).
        source: The chain's arrays.
        train: The training samples.
        val: The held-out samples.
        seed: The seed of the batch order.
        batch_samples: Samples per batch.
        max_epochs: A cap below `step.max_epochs`, for a smoke run; None for the step's own.

    Returns:
        The step's result.

    Raises:
        ValueError: If the step has no training or held-out samples, or no finite held-out loss.
    """
    if not len(train) or not len(val):
        msg = f"step {step.name} has {len(train)} training and {len(val)} held-out samples"
        raise ValueError(msg)
    started = time.monotonic()
    torch.manual_seed(seed)
    for parameter in model.parameters():
        parameter.requires_grad = True
    optimiser = torch.optim.AdamW(model.parameters(), lr=step.lr, weight_decay=WEIGHT_DECAY)
    epochs_allowed = min(step.max_epochs, max_epochs or step.max_epochs)
    initial = held_out_loss(model=model, source=source, data=val)
    best, best_state, best_epoch, stale = math.inf, None, -1, 0
    stopped_by = "epoch_limit"
    log: list[dict[str, float]] = []
    epochs = 0
    device = train.series.device
    tokens = int(train.token_mask.sum())
    for epoch in range(epochs_allowed):
        epoch_started = time.monotonic()
        model.train()
        order = torch.randperm(len(train), device=device)
        total = torch.zeros((), device=device, dtype=torch.float64)
        weight_total = torch.zeros((), device=device, dtype=torch.float64)
        for start in range(0, len(train), batch_samples):
            idx = order[start : start + batch_samples]
            inputs, target, weight = assemble(source=source, samples=train, idx=idx)
            ok = ~torch.isnan(target)
            w = weight[:, None].expand_as(target) * ok
            nll = per_token_nll(out=model(inputs).out, target=torch.nan_to_num(target))
            denominator = w.sum().clamp_min(1e-9)
            loss = (w * nll).sum() / denominator
            optimiser.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), GRAD_CLIP)
            optimiser.step()
            total += loss.detach().double() * denominator.detach().double()
            weight_total += denominator.detach().double()
        val_loss = held_out_loss(model=model, source=source, data=val)
        epochs = epoch + 1
        log.append(
            {
                "epoch": epoch,
                "train_loss": float(total / weight_total.clamp_min(1e-9)),
                "val_nll": val_loss,
                "seconds": time.monotonic() - epoch_started,
            }
        )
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
        train_samples=len(train),
        val_samples=len(val),
        train_tokens=tokens,
        log=log,
    )


@dataclass
class Forecast:
    """The forecast of one row set.

    Attributes:
        quantiles: (N, 25, 11) each token's quantiles in MW, sorted within the token.
        attention: With attention recorded: `across_<block>` (N, 25, heads, 15), `alpha`
            (N, 14, 25), and `base` (N, 25), as float32 arrays; otherwise empty.
    """

    quantiles: np.ndarray
    attention: dict[str, np.ndarray]


def forecast(
    *,
    model: FranceMsaNet,
    source: Source,
    data: SampleTensors,
    scale: TargetScale,
    attention: bool = False,
) -> Forecast:
    """Return each token's 11 quantiles in MW, and the attention weights if asked.

    Args:
        model: The trained network.
        source: The chain's arrays.
        data: The samples.
        scale: The target scale that turns a standardised value into MW.
        attention: Whether to record the attention weights and the read-out weights.

    Returns:
        The forecast.
    """
    model.eval()
    pieces: list[np.ndarray] = []
    recorded: dict[str, list[np.ndarray]] = {}
    with torch.no_grad():
        for idx in batches(n=len(data), size=PREDICT_BATCH, device=data.series.device):
            inputs, _, _ = assemble(source=source, samples=data, idx=idx)
            output = model(inputs, return_attention=attention)
            pieces.append(standardised_quantiles(out=output.out).cpu().numpy())
            if attention:
                parts = {"alpha": output.alpha, "base": output.base} | (output.attention or {})
                for name, values in parts.items():
                    recorded.setdefault(name, []).append(values.float().cpu().numpy())
    n_levels = 11
    z = np.concatenate(pieces) if pieces else np.zeros((0, 25, n_levels), dtype=np.float32)
    series = data.series.cpu().numpy()
    mw = z * scale.std_mw[series, None, None] + scale.mean_mw[series, None, None]
    return Forecast(
        quantiles=np.sort(mw, axis=-1).astype(np.float32),
        attention={name: np.concatenate(values) for name, values in recorded.items()},
    )
