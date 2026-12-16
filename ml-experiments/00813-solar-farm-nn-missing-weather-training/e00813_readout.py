"""Read a trained mixture network out at the 13 delivery levels, on the CPU.

The two functions are copies of experiment 807's `mixture_offsets` and `fractions_at_levels`
(`ml-experiments/00807-solar-calibrator-coverage-loss/e00807_a2_predict.py`). Experiment 807's module
hides the GPU when it is imported (`CUDA_VISIBLE_DEVICES=""`), so a fit process cannot import it.
"""

from typing import Final

import e00666_network as network
import numpy as np
import torch
from scipy.special import ndtr

BISECTION_STEPS: Final[int] = 40
BISECTION_HALF_WIDTH: Final[float] = 2.0
CHUNK_ROWS: Final[int] = 50_000


def mixture_offsets(
    *, model: network.MixtureHead, x_std: np.ndarray, levels: tuple[float, ...]
) -> np.ndarray:
    """Return the mixture's quantile offsets from its centre at `levels`, found by bisection."""
    x_t = torch.from_numpy(x_std)
    with torch.no_grad():
        log_w, mean, std = model.parameters_of(x_t)
    w, mean, std = (t.numpy().astype(np.float64) for t in (log_w.exp(), mean, std))
    out = np.empty((len(w), len(levels)))
    for k, level in enumerate(levels):
        lo = np.full(len(w), -BISECTION_HALF_WIDTH)
        hi = np.full(len(w), BISECTION_HALF_WIDTH)
        for _ in range(BISECTION_STEPS):
            mid = 0.5 * (lo + hi)
            below = (w * ndtr((mid[:, None] - mean) / std)).sum(axis=1) < level
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        out[:, k] = 0.5 * (lo + hi)
    return out


def fractions_at_levels(
    *,
    model: network.MixtureHead,
    x: np.ndarray,
    mu: np.ndarray,
    mean: np.ndarray,
    std: np.ndarray,
    levels: tuple[float, ...],
    ceiling: float,
) -> np.ndarray:
    """Return one seed's sorted quantiles at `levels` as float32 fractions of `new_mw`.

    Args:
        model: One seed's network, on the CPU.
        x: The raw inputs, rows by the network's inputs.
        mu: The mixture's centre per row.
        mean: The per-column mean of the network's standardisation.
        std: The per-column standard deviation of the network's standardisation.
        levels: The quantile levels.
        ceiling: The upper cap in units of `new_mw`.

    Returns:
        The quantiles, rows by levels, sorted along the levels.
    """
    result = np.empty((len(x), len(levels)), dtype=np.float32)
    for start in range(0, len(x), CHUNK_ROWS):
        sl = slice(start, start + CHUNK_ROWS)
        x_std = ((x[sl] - mean) / std).astype(np.float32)
        centre = mu[sl].astype(np.float32).astype(np.float64)
        offsets = mixture_offsets(model=model, x_std=x_std, levels=levels)
        result[sl] = np.minimum(np.maximum(centre[:, None] + offsets, 0.0), ceiling)
    return np.sort(result, axis=1)
