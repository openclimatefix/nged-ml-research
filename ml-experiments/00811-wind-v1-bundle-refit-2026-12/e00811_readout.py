"""Read a stored wind network at the 13 delivery levels, with the widening constant k.

The network is experiment 666's `MixtureHead`: three Gaussians whose centre is the training mean
(`constant`). The level `q` of the mixture is found by bisection on its cumulative distribution, as
experiment 785's `read_out` does for solar. Widening multiplies each component's standard deviation
(after `exp(clamp(-6, 1))`) by `k`. Every seed's quantiles are clamped to [0, cap] and sorted, the
seeds are averaged level by level, and the mean is clamped and sorted again, which is the order of
experiment 785's bundle and of `reference_check.py`.
"""

import os
from pathlib import Path
from typing import Final, TypedDict

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import e00666_network as network  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00666_wind_fit as old  # ty: ignore[import-not-found]
import e00811_common as paths
import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]
from scipy.special import ndtr

paths.require_attributes(required={network: ("MixtureHead", "COMPONENTS"), old: ("design",)})

STD_FLOOR: Final[float] = 1e-6


class SavedState(TypedDict):
    """One stored network: its layer arrays, standardiser, and the mixture's centre."""

    state: dict[str, torch.Tensor]
    mean: np.ndarray
    std: np.ndarray
    constant: float


def load_state(*, path: Path) -> SavedState:
    """Return one stored network: `state`, `mean`, `std`, and `constant`, on the CPU."""
    saved = torch.load(path, weights_only=True, map_location="cpu")
    return {
        "state": {k: v.float() for k, v in saved["state"].items()},
        "mean": np.array(saved["mean"], dtype=np.float64),
        "std": np.array(saved["std"], dtype=np.float64),
        "constant": float(saved["constant"]),
    }


def offsets(*, saved: SavedState, x: np.ndarray, levels: tuple[float, ...], k: float) -> np.ndarray:
    """Return the mixture's quantile offsets from its centre, shape (rows, levels).

    Args:
        saved: The output of `load_state`.
        x: The raw (unstandardised) inputs, shape (rows, columns).
        levels: The quantile levels.
        k: The widening constant that multiplies each component's standard deviation.

    Returns:
        The offsets, in fractions of the refit's `new_mw`, in float64.
    """
    model = network.MixtureHead(x.shape[1])
    model.load_state_dict(saved["state"])
    model.eval()
    x_std = (x - saved["mean"]) / saved["std"]
    x_t = torch.tensor(x_std, dtype=torch.float32)
    with torch.no_grad():
        log_w, mean, std = model.parameters_of(x_t)
    w, mean, std = (t.numpy().astype(np.float64) for t in (log_w.exp(), mean, std))
    std = std * k
    out = np.empty((len(w), len(levels)))
    for column, level in enumerate(levels):
        lo = np.full(len(w), -paths.BISECTION_HALF_WIDTH)
        hi = np.full(len(w), paths.BISECTION_HALF_WIDTH)
        for _ in range(paths.BISECTION_STEPS):
            mid = 0.5 * (lo + hi)
            below = (w * ndtr((mid[:, None] - mean) / std)).sum(axis=1) < level
            lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
        out[:, column] = 0.5 * (lo + hi)
    return out


def clamp_and_sort(*, quantiles: np.ndarray, cap: float) -> np.ndarray:
    """Return each row's quantiles clamped to [0, cap] and sorted."""
    return np.sort(np.clip(quantiles, 0.0, cap), axis=1)


def forecast(
    *,
    states: list[SavedState],
    x: np.ndarray,
    levels: tuple[float, ...],
    k: float,
    cap: float,
) -> np.ndarray:
    """Return the seed-mean quantiles as fractions of `new_mw`, shape (rows, levels).

    Order: each seed clamped and sorted, the seeds averaged level by level, then clamped and
    sorted again.
    """
    per_seed = [
        clamp_and_sort(
            quantiles=saved["constant"] + offsets(saved=saved, x=x, levels=levels, k=k),
            cap=cap,
        )
        for saved in states
    ]
    return clamp_and_sort(quantiles=np.mean(per_seed, axis=0), cap=cap)


def design(*, frame: pl.DataFrame, sites: list[str]) -> np.ndarray:
    """Return the network's raw inputs for `frame`, as experiment 666's `design` builds them."""
    return old.design(frame=frame, sites=sites)
