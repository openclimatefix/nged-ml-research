# ruff: noqa: E402
"""The capacity-scale likelihood and quantiles of arms C, D, E, and F, and their known answers.

Every capacity arm models the farm's power y, as a fraction of `capacity_before`, as y = S Z,
where Z follows the neural network's three-component Gaussian mixture (centre `pl_mean` plus each
component's mean, in fractions) and log S is normal with location `loc` and spread `spread`.

- **Loss.** The negative log likelihood of y with S integrated out,
  p(y) = E[f_Z(y / S) / S], by 21-node Gauss-Hermite quadrature. Each mixture component k is
  integrated over whichever variable is the wider kernel: over S (nodes on log S) when the
  component's standard deviation is at least y exp(-loc) spread, the width in Z that the nodes on S
  span; otherwise over the component (nodes on Z ~ N(c_k, sd_k)), with the log-normal density of S
  in closed form, p_S(y / z) / z = exp(-(ln y - ln z - loc)^2 / (2 spread^2)) / (y spread
  sqrt(2 pi)). A zero spread (arm E) uses the exact density exp(-loc) f_Z(y exp(-loc)).
- **Quantiles with an atom at the cap (arms C, D, and F).** Z is clamped to [0, 1] as
  `e00666_network.mixture_quantiles` clamps it, so the clamped CDF has an atom of mass 1 - M(1) at
  1, and G(y) = sum_k w_k [M_k(0) + P(0 < Z_k < 1, S Z_k <= y) + (1 - M_k(1)) Phi((ln y - loc) /
  spread)]. The middle term of a wide component is integrated over u = ln S (32 Gauss-Legendre
  nodes on [max(ln y, loc - 8 spread), loc + 8 spread], the part with S <= y in closed form, so
  the integrand has no kink at S = y); a component with sd_k < 1.5 max(c_k, 0) spread is
  integrated over Z instead (32 Gauss-Legendre nodes on its +-8 sd clipped to [0, 1], with
  P(S <= y / z) in closed form). Part 1's `e00775_predict.quadrature_quantiles` integrates every
  component over S with 21 Gauss-Hermite nodes; its quantiles of a narrow component are wrong by up
  to 0.017 of capacity (Monte Carlo, sd 0.0025, spread 0.1). With the switch off, the arithmetic
  here is part 1's. All 11 levels are bisected together, 40 steps on [0, exp(loc + 8 spread)], in
  64-bit `torch` (on the GPU in a fit: 0.9 s per 20,000 rows).
- **Quantiles with the cap held at `capacity_before` (PD).** min(S Z, 1) with Z unclamped above:
  the same CDF without the atom and with the interior 0 < Z, bisected on [0, 1], so a level above
  G(1) gives 1.

`CapacityParameters` holds the per-farm raw location and raw spread of arms C, D, and E, created
from fixed values with no random draw, so a fit's network weights and batch order match R2's seed.
A row's value is a product with a one-hot farm matrix, not an index gather, because a gather's
backward pass on CUDA adds in a varying order.

Run as a script, the module runs the plan's known-answer tests on the CPU and exits non-zero on a
failure: the quadrature loss at a spread of 1e-6 and a location of 0 equals the control's loss to
1e-5 per row; the quadrature likelihood equals an adaptive integral to a relative 1e-3 on the
plan's grid; with the switch to nodes on Z turned off, the quantiles at a location of 0 equal part
1's `quadrature_quantiles` to 1e-6; with the switch on, the CDF at each quantile is within 1e-3 of
a Monte Carlo CDF of 4 million draws, narrow components included; and
arm F's per-row values give arm C's per-farm loss when every row of a farm carries the same values.

    export DATA_PATH_INTERNAL=<path to the internal data folder>
    PYTHONPATH=<666, 742, 745, 775, and 777 folders> OMP_NUM_THREADS=1 \
        systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
        .venv/bin/python ml-experiments/00777-*/e00777_quadrature.py
"""

import json
import math
import os
import sys
from pathlib import Path
from typing import Final, Protocol

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import numpy as np
import torch
from numpy.polynomial.hermite import hermgauss
from scipy import integrate
from scipy.special import ndtr
from torch import nn

NODES: Final[int] = 21
"""Gauss-Hermite nodes, as part 1's arm C."""
BISECTION_STEPS: Final[int] = 40
QUANTILE_CHUNK: Final[int] = 10_000
Z_NODES: Final[int] = 32
"""Gauss-Legendre nodes over ln S (wide components) or Z (narrow ones) in the quantiles."""
PD_SNAP: Final[float] = 1e-9
NARROW_FACTOR: Final[float] = 1.5
"""A component is integrated over Z in the quantiles when sd_k < 1.5 max(c_k, 0) spread."""
"""Rows per bisection chunk, as part 1's `QUADRATURE_CHUNK`."""
OUTSIDE_SUPPORT: Final[float] = -1e4
"""Log term given to a node on Z at or below 0, where y = S Z has no density for y > 0."""
LOG_2PI: Final[float] = math.log(2.0 * math.pi)
REALISTIC_NLL: Final[float] = 20.0
"""The zero-spread check reads the absolute gap on rows whose control loss is below this."""


def _nodes(*, nodes: int, dtype: torch.dtype, device: torch.device) -> tuple[torch.Tensor, ...]:
    """Return the Gauss-Hermite nodes and the log of their weights over sqrt(pi)."""
    x, h = hermgauss(nodes)
    return (
        torch.tensor(x, dtype=dtype, device=device),
        torch.tensor(np.log(h / np.sqrt(np.pi)), dtype=dtype, device=device),
    )


def scaled_nll(
    *,
    log_w: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    mu: torch.Tensor,
    y: torch.Tensor,
    loc: torch.Tensor,
    spread: torch.Tensor | None,
    nodes: int = NODES,
) -> torch.Tensor:
    """Return each row's negative log likelihood of y = S Z, with S integrated out.

    Args:
        log_w: The mixture's log weights, shape (rows, 3).
        mean: The components' means of the residual from `mu`, shape (rows, 3).
        std: The components' standard deviations, shape (rows, 3).
        mu: The mixture's centre (`pl_mean`) per row, shape (rows,).
        y: The target per row, in fractions of `capacity_before`, shape (rows,).
        loc: The location of log S per row, shape (rows,).
        spread: The standard deviation of log S per row, shape (rows,), above 0; None for a spread
            of 0 (arm E), which takes the exact scaled density.
        nodes: The Gauss-Hermite node count.

    Returns:
        The negative log likelihood per row, shape (rows,).
    """
    centre = mu[:, None] + mean
    if spread is None:
        z = (y * torch.exp(-loc))[:, None]
        log_pdf = -0.5 * ((z - centre) / std) ** 2 - torch.log(std) - 0.5 * LOG_2PI
        return -(torch.logsumexp(log_w + log_pdf, dim=1) - loc)
    x, log_h = _nodes(nodes=nodes, dtype=y.dtype, device=y.device)
    root2 = math.sqrt(2.0)
    log_s = loc[:, None] + root2 * spread[:, None] * x[None, :]
    z_s = y[:, None, None] * torch.exp(-log_s)[:, None, :]
    term_s = (
        -0.5 * ((z_s - centre[:, :, None]) / std[:, :, None]) ** 2
        - torch.log(std)[:, :, None]
        - 0.5 * LOG_2PI
        - log_s[:, None, :]
    )
    z_z = centre[:, :, None] + root2 * std[:, :, None] * x[None, None, :]
    y_safe = torch.clamp(y, min=1e-30)
    gap = (torch.log(y_safe)[:, None, None] - torch.log(torch.clamp(z_z, min=1e-30))) - loc[
        :, None, None
    ]
    term_z = (
        -0.5 * (gap / spread[:, None, None]) ** 2
        - torch.log(y_safe)[:, None, None]
        - torch.log(spread)[:, None, None]
        - 0.5 * LOG_2PI
    )
    term_z = torch.where(z_z > 0.0, term_z, torch.full_like(term_z, OUTSIDE_SUPPORT))
    kernel_in_z = (y * torch.exp(-loc) * spread)[:, None]
    use_z = ((std < kernel_in_z) & (y > 0.0)[:, None])[:, :, None]
    term = torch.where(use_z, term_z, term_s)
    total = log_w[:, :, None] + log_h[None, None, :] + term
    return -torch.logsumexp(total.reshape(len(y), -1), dim=1)


def plain_nll(
    *, log_w: torch.Tensor, mean: torch.Tensor, std: torch.Tensor, mu: torch.Tensor, y: torch.Tensor
) -> torch.Tensor:
    """Return each row's negative log likelihood under the mixture alone, as `MixtureHead.nll`."""
    z = (y - mu)[:, None]
    log_pdf = -0.5 * ((z - mean) / std) ** 2 - torch.log(std) - 0.5 * float(np.log(2 * np.pi))
    return -torch.logsumexp(log_w + log_pdf, dim=1)


class CapacityParameters(nn.Module):
    """The per-farm raw location and raw spread of arms C, D, and E.

    - Arm C: location 0, spread softplus(raw_spread), started at part 1's sigma_f,r.
    - Arm D: location 0.1 tanh(raw_location), started at the given value; spread as arm C.
    - Arm E: location as arm D, spread 0.

    Every parameter is created from a fixed value, with no random draw.
    """

    def __init__(
        self,
        *,
        arm: str,
        location: np.ndarray,
        spread: np.ndarray,
        bound: float,
    ) -> None:
        """Build the parameters of one arm from per-farm starting values in natural units.

        Args:
            arm: "C", "D", or "E".
            location: The starting lambda_f per farm (used by arms D and E).
            spread: The starting sigma_f per farm (used by arms C and D), above 0.
            bound: The bound of lambda_f, 0.1.
        """
        super().__init__()
        self.arm = arm
        self.bound = bound
        self.learns_location = arm in ("D", "E")
        self.learns_spread = arm in ("C", "D")
        if self.learns_location:
            raw = np.arctanh(np.clip(location / bound, -0.999999, 0.999999))
            self.raw_location = nn.Parameter(torch.tensor(raw, dtype=torch.float32))
        if self.learns_spread:
            raw = np.log(np.expm1(np.maximum(spread, 1e-8)))
            self.raw_spread = nn.Parameter(torch.tensor(raw, dtype=torch.float32))

    def location(self) -> torch.Tensor | None:
        """Return lambda_f per farm, or None when the arm's location is fixed at 0."""
        if not self.learns_location:
            return None
        return self.bound * torch.tanh(self.raw_location)

    def spread(self) -> torch.Tensor | None:
        """Return sigma_f per farm, or None when the arm's spread is 0."""
        if not self.learns_spread:
            return None
        return nn.functional.softplus(self.raw_spread)

    def values(self) -> dict[str, list[float]]:
        """Return the natural-unit values per farm, for the history."""
        out: dict[str, list[float]] = {}
        location, spread = self.location(), self.spread()
        if location is not None:
            out["location"] = [float(v) for v in location.detach().cpu()]
        if spread is not None:
            out["spread"] = [float(v) for v in spread.detach().cpu()]
        return out


def row_values(
    *, onehot: torch.Tensor, per_farm: torch.Tensor | None, rows: int, like: torch.Tensor
) -> torch.Tensor:
    """Return each row's value of a per-farm parameter by a product with the one-hot matrix."""
    if per_farm is None:
        return torch.zeros(rows, dtype=like.dtype, device=like.device)
    return onehot @ per_farm


class MixtureModel(Protocol):
    """The part of experiment 666's `MixtureHead` that the loss reads."""

    def parameters_of(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the log weights, means, and standard deviations of the three components."""
        ...


def capacity_nll(
    *,
    model: MixtureModel,
    batch: dict[str, torch.Tensor],
    parameters: CapacityParameters | None,
) -> torch.Tensor:
    """Return the per-row negative log likelihood of one batch for a capacity arm.

    Args:
        model: The `MixtureHead`.
        batch: `x`, `mu`, `actual`, and either `onehot` (arms C, D, and E) or `loc` and `spread`
            per row (arm F).
        parameters: The per-farm parameters (arms C, D, and E), or None for arm F.

    Returns:
        The negative log likelihood per row.
    """
    log_w, mean, std = model.parameters_of(batch["x"])
    y = batch["actual"]
    if parameters is None:
        return scaled_nll(
            log_w=log_w,
            mean=mean,
            std=std,
            mu=batch["mu"],
            y=y,
            loc=batch["loc"],
            spread=batch["spread"],
        )
    loc = row_values(onehot=batch["onehot"], per_farm=parameters.location(), rows=len(y), like=y)
    farm_spread = parameters.spread()
    spread = (
        None
        if farm_spread is None
        else row_values(onehot=batch["onehot"], per_farm=farm_spread, rows=len(y), like=y)
    )
    return scaled_nll(log_w=log_w, mean=mean, std=std, mu=batch["mu"], y=y, loc=loc, spread=spread)


def mixture_cdf(
    *, value: np.ndarray, weights: np.ndarray, means: np.ndarray, stds: np.ndarray, mu: np.ndarray
) -> np.ndarray:
    """Return M(value), the mixture's CDF in fractions, for values of shape (rows,) or (rows, n)."""
    if value.ndim == 1:
        return (weights * ndtr((value[:, None] - mu[:, None] - means) / stds)).sum(axis=1)
    return (
        weights[:, None, :]
        * ndtr((value[:, :, None] - mu[:, None, None] - means[:, None, :]) / stds[:, None, :])
    ).sum(axis=2)


def _normal_cdf(value: torch.Tensor) -> torch.Tensor:
    """Return the standard normal CDF."""
    return 0.5 * torch.erfc(-value / math.sqrt(2.0))


def _scaled_cdf(
    *,
    y: torch.Tensor,
    w: torch.Tensor,
    centre: torch.Tensor,
    sd: torch.Tensor,
    loc: torch.Tensor,
    spread: torch.Tensor,
    narrow: torch.Tensor,
    cap_atom: bool,
    legacy: bool,
    gh_nodes: torch.Tensor,
    gh_weights: torch.Tensor,
    gl_nodes: torch.Tensor,
    gl_weights: torch.Tensor,
) -> torch.Tensor:
    """Return the CDF of S min(max(Z, 0), 1) (or of min(S max(Z, 0), 1) for PD) at y, (rows, L).

    Per component: the mass at or below 0, plus the interior (0 < Z < 1, or 0 < Z for PD) with
    S Z <= y, plus (arms C, D, and F) the atom at the cap times P(S <= y). The interior of a wide
    component is integrated over u = ln S by Gauss-Legendre nodes on [loc - 8 spread, loc + 8
    spread]; with the cap, the part with S <= y, where min(y / S, 1) = 1, is in closed form and
    the nodes cover only u > ln y, so the integrand has no kink. The interior of a narrow
    component is integrated over Z by Gauss-Legendre nodes on its +-8 sd clipped to the support.
    `legacy` uses part 1's arithmetic instead: Gauss-Hermite nodes on S for every component.
    """
    yy = y[:, :, None]  # (rows, L, 1)
    c, s = centre[:, None, :], sd[:, None, :]  # (rows, 1, 3)
    row_loc, row_spread = loc[:, None, None], spread[:, None, None]
    lo_mass = _normal_cdf(-c / s)
    log_y = torch.log(yy.clamp_min(1e-300))
    p_s_below_y = _normal_cdf((log_y - row_loc) / row_spread)  # (rows, L, 1)
    atom = (1.0 - _normal_cdf((1.0 - c) / s)) * p_s_below_y if cap_atom else 0.0
    if legacy:
        scale = torch.exp(loc[:, None] + math.sqrt(2.0) * spread[:, None] * gh_nodes[None, :])
        ratio = yy[..., None] / scale[:, None, None, :]
        if cap_atom:
            ratio = ratio.clamp(max=1.0)
        inside = (
            (_normal_cdf((ratio - c[..., None]) / s[..., None]) - lo_mass[..., None]) * gh_weights
        ).sum(dim=-1)
        return (w[:, None, :] * (lo_mass + inside + atom)).sum(dim=-1)
    # Wide components: nodes on u = ln S.
    u_lo = row_loc - 8.0 * row_spread
    u_hi = row_loc + 8.0 * row_spread
    if cap_atom:
        u_lo = torch.maximum(u_lo, log_y)
    u_half = torch.clamp(u_hi - u_lo, min=0.0) / 2.0  # (rows, L, 1)
    u = (u_lo + u_hi)[..., None] / 2.0 + u_half[..., None] * gl_nodes  # (rows, L, 1, I)
    u_density = torch.exp(-0.5 * ((u - row_loc[..., None]) / row_spread[..., None]) ** 2) / (
        row_spread[..., None] * math.sqrt(2.0 * math.pi)
    )
    ratio = yy[..., None] * torch.exp(-u)
    m_ratio = _normal_cdf((ratio - c[..., None]) / s[..., None]) - lo_mass[..., None]
    inside_s = (u_density * m_ratio * gl_weights).sum(dim=-1) * u_half
    if cap_atom:
        inside_s = inside_s + p_s_below_y * (_normal_cdf((1.0 - c) / s) - lo_mass)
    # Narrow components: nodes on Z.
    top = 1.0 if cap_atom else math.inf
    a = torch.clamp(c - 8.0 * s, min=0.0)
    b = torch.clamp(c + 8.0 * s, max=top)
    half = torch.clamp(b - a, min=0.0) / 2.0
    z = (a + b)[..., None] / 2.0 + half[..., None] * gl_nodes  # (rows, 1, 3, I)
    density = torch.exp(-0.5 * ((z - c[..., None]) / s[..., None]) ** 2) / (
        s[..., None] * math.sqrt(2.0 * math.pi)
    )
    p_s = _normal_cdf(
        (log_y[..., None] - torch.log(z.clamp_min(1e-300)) - row_loc[..., None])
        / row_spread[..., None]
    )
    inside_z = (density * p_s * gl_weights).sum(dim=-1) * half
    inside = torch.where(narrow[:, None, :], inside_z, inside_s)
    return (w[:, None, :] * (lo_mass + inside + atom)).sum(dim=-1)


def scaled_quantiles(
    *,
    weights: np.ndarray,
    means: np.ndarray,
    stds: np.ndarray,
    mu: np.ndarray,
    loc: np.ndarray,
    spread: np.ndarray,
    levels: tuple[float, ...],
    cap_atom: bool,
    device: torch.device | str = "cpu",
    dtype: torch.dtype = torch.float64,
    switch: bool = True,
    nodes: int = NODES,
) -> np.ndarray:
    """Return the sorted quantiles of S Z, in fractions of `capacity_before`.

    A component k is narrow when sd_k < NARROW_FACTOR max(c_k, 0) spread, where c_k is its centre:
    the width over Z that the nodes on S resolve is about c_k spread, so a narrower component is
    integrated over Z instead, exactly as the loss switches. All levels are bisected at once, 40
    steps on [0, exp(loc + 8 spread)] (on [0, 1] for PD), in `torch` on `device`.

    Args:
        weights: The mixture weights, shape (rows, 3).
        means: The components' means of the residual from `mu`, shape (rows, 3).
        stds: The components' standard deviations, shape (rows, 3).
        mu: The mixture's centre per row, shape (rows,).
        loc: The location of log S per row, shape (rows,).
        spread: The spread of log S per row, shape (rows,), above 0.
        levels: The quantile levels.
        cap_atom: True for S min(max(Z, 0), 1) (arms C, D, and F), whose CDF has the atom at the
            cap; False for min(max(S Z, 0), 1) (PD), the cap held at 1.
        device: Where the bisection runs.
        dtype: The float type of the bisection.
        switch: False uses part 1's arithmetic (Gauss-Hermite nodes on S for every component),
            for the test against part 1.
        nodes: The Gauss-Hermite node count over S.

    Returns:
        The quantiles, shape (rows, levels), sorted along the last axis.

    Raises:
        ValueError: If a spread is not above 0.
    """
    if not (spread > 0.0).all():
        msg = "every spread must be above 0"
        raise ValueError(msg)
    x, h = hermgauss(nodes)
    g, gw = np.polynomial.legendre.leggauss(Z_NODES)

    def put(array: np.ndarray) -> torch.Tensor:
        return torch.as_tensor(np.ascontiguousarray(array), dtype=dtype, device=device)

    gh_nodes, gh_weights = put(x), put(h / np.sqrt(np.pi))
    gl_nodes, gl_weights = put(g), put(gw)
    target = put(np.asarray(levels))[None, :]
    out = np.empty((len(mu), len(levels)))
    for first in range(0, len(mu), QUANTILE_CHUNK):
        sl = slice(first, first + QUANTILE_CHUNK)
        w, sd = put(weights[sl]), put(stds[sl])
        centre = put(mu[sl][:, None] + means[sl])
        row_loc, row_spread = put(loc[sl]), put(spread[sl])
        narrow = sd < NARROW_FACTOR * centre.clamp_min(0.0) * row_spread[:, None]
        rows = len(row_loc)
        lo = torch.zeros((rows, len(levels)), dtype=dtype, device=device)
        top = torch.exp(row_loc + 8.0 * row_spread) if cap_atom else torch.ones_like(row_loc)
        hi = top[:, None].expand(rows, len(levels)).clone()
        for _ in range(BISECTION_STEPS):
            mid = 0.5 * (lo + hi)
            cdf = _scaled_cdf(
                y=mid,
                w=w,
                centre=centre,
                sd=sd,
                loc=row_loc,
                spread=row_spread,
                narrow=narrow,
                cap_atom=cap_atom,
                legacy=not switch,
                gh_nodes=gh_nodes,
                gh_weights=gh_weights,
                gl_nodes=gl_nodes,
                gl_weights=gl_weights,
            )
            below = cdf < target
            lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
        out[sl] = (0.5 * (lo + hi)).cpu().numpy()
    # Z <= 0 puts an atom at 0, and min(S Z, 1) (PD) an atom at 1: a level inside an atom
    # bisects to within 2^-40 of it, and is the atom's value.
    out = np.where(out < PD_SNAP, 0.0, out)
    if not cap_atom:
        out = np.where(out > 1.0 - PD_SNAP, 1.0, out)
    return np.sort(out, axis=1)


def _random_mixture(
    *, rng: np.random.Generator, rows: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return random mixture weights, means, standard deviations, and centres for the tests."""
    logits = rng.normal(size=(rows, 3))
    weights = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    means = rng.normal(scale=0.08, size=(rows, 3))
    stds = np.exp(rng.uniform(np.log(0.0025), np.log(0.3), size=(rows, 3)))
    mu = rng.uniform(0.05, 0.95, size=rows)
    return weights, means, stds, mu


def check_zero_spread(*, rng: np.random.Generator) -> dict[str, float]:
    """Return the largest per-row gap between the loss at spread 1e-6 and the control's loss.

    The comparison runs in 64-bit and in 32-bit floats. The absolute gap is read on the rows whose
    control loss is below `REALISTIC_NLL`; a row far in a narrow component's tail has a loss of
    several thousand, where a spread of 1e-6 moves the loss by about 1e-4 through the second-order
    term of the quadrature (and 32-bit rounding alone by 1e-3), so those rows are read relative to
    their loss instead. The pass reads the 64-bit gaps; the 32-bit gaps, which differ from the
    control's by the order in which the residual is formed, are printed.
    """
    weights, means, stds, mu = _random_mixture(rng=rng, rows=4000)
    y = rng.uniform(-0.05, 1.1, size=4000)
    out: dict[str, float] = {}
    for dtype, name in ((torch.float64, "64"), (torch.float32, "32")):
        as_t = {
            k: torch.tensor(v, dtype=dtype)
            for k, v in {"w": weights, "m": means, "s": stds, "mu": mu, "y": y}.items()
        }
        log_w = torch.log(as_t["w"])
        control = plain_nll(log_w=log_w, mean=as_t["m"], std=as_t["s"], mu=as_t["mu"], y=as_t["y"])
        zeros = torch.zeros(4000, dtype=dtype)
        quad = scaled_nll(
            log_w=log_w,
            mean=as_t["m"],
            std=as_t["s"],
            mu=as_t["mu"],
            y=as_t["y"],
            loc=zeros,
            spread=torch.full((4000,), 1e-6, dtype=dtype),
        )
        exact = scaled_nll(
            log_w=log_w,
            mean=as_t["m"],
            std=as_t["s"],
            mu=as_t["mu"],
            y=as_t["y"],
            loc=zeros,
            spread=None,
        )
        scale = control.abs().clamp(min=1.0)
        realistic = control < REALISTIC_NLL
        out[f"max_abs_quadrature_{name}"] = float((quad - control)[realistic].abs().max())
        out[f"max_abs_zero_spread_{name}"] = float((exact - control)[realistic].abs().max())
        out[f"max_relative_quadrature_{name}"] = float(((quad - control).abs() / scale).max())
    return out


def _reference_density(*, y: float, centre: float, sd: float, loc: float, spread: float) -> float:
    """Return p(y) = E[N(y / S; centre, sd) / S] by adaptive integration over u = ln S."""

    def integrand(u: float) -> float:
        s = math.exp(u)
        normal_u = math.exp(-0.5 * ((u - loc) / spread) ** 2) / (spread * math.sqrt(2 * math.pi))
        normal_z = math.exp(-0.5 * ((y / s - centre) / sd) ** 2) / (sd * math.sqrt(2 * math.pi))
        return normal_u * normal_z / s

    low, high = loc - 12.0 * spread, loc + 12.0 * spread
    points = [u for u in (math.log(y / centre),) if centre > 0 and low < u < high]
    value, _ = integrate.quad(
        integrand, low, high, points=points or None, epsabs=0.0, epsrel=1e-10, limit=400
    )
    return value


def check_grid() -> dict[str, object]:
    """Compare the quadrature likelihood with an adaptive integral on the plan's grid.

    The grid: component standard deviations from 0.0025 to 0.3, y from 0.01 to 1.1, spreads from
    0.003 to 0.10, locations -0.1, 0, and +0.1, and a component centred at y exp(-loc) times 0.9,
    1.0, and 1.1. A point counts only where the reference density is above 1e-6, because a relative
    error means nothing where the density is zero to machine precision.

    Returns:
        The point count, the largest relative error, and the failing points (relative error above
        1e-3).
    """
    sds = (0.0025, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.3)
    ys = (0.01, 0.05, 0.1, 0.3, 0.6, 0.9, 1.0, 1.1)
    spreads = (0.003, 0.01, 0.02, 0.05, 0.10)
    locs = (-0.1, 0.0, 0.1)
    offsets = (0.9, 1.0, 1.1)
    points = [
        (sd, y, spread, loc, offset)
        for sd in sds
        for y in ys
        for spread in spreads
        for loc in locs
        for offset in offsets
    ]
    n = len(points)
    arrays = np.array(points)
    centre = arrays[:, 1] * np.exp(-arrays[:, 3]) * arrays[:, 4]
    log_w = torch.tensor(np.log(np.array([[1.0, 1e-300, 1e-300]] * n)), dtype=torch.float64)
    mean = torch.tensor(np.stack([centre, centre, centre], axis=1), dtype=torch.float64)
    std = torch.tensor(np.stack([arrays[:, 0]] * 3, axis=1), dtype=torch.float64)
    nll = scaled_nll(
        log_w=log_w,
        mean=mean,
        std=std,
        mu=torch.zeros(n, dtype=torch.float64),
        y=torch.tensor(arrays[:, 1], dtype=torch.float64),
        loc=torch.tensor(arrays[:, 3], dtype=torch.float64),
        spread=torch.tensor(arrays[:, 2], dtype=torch.float64),
    ).numpy()
    failures: list[dict[str, float]] = []
    worst = 0.0
    counted = 0
    for i, (sd, y, spread, loc, _) in enumerate(points):
        reference = _reference_density(y=y, centre=centre[i], sd=sd, loc=loc, spread=spread)
        if reference <= 1e-6:
            continue
        counted += 1
        relative = abs(math.exp(-nll[i]) / reference - 1.0)
        worst = max(worst, relative)
        if relative > 1e-3:
            failures.append(
                {
                    "sd": sd,
                    "y": y,
                    "spread": spread,
                    "loc": loc,
                    "centre": centre[i],
                    "relative": relative,
                }
            )
    return {
        "points": counted,
        "max_relative": worst,
        "failures": failures[:20],
        "failure_count": len(failures),
    }


def check_part1_quantiles(*, rng: np.random.Generator) -> dict[str, float]:
    """Return the largest gap between the per-row quantiles at location 0 and part 1's."""
    import e00775_predict as part1

    weights, means, stds, mu = _random_mixture(rng=rng, rows=3000)
    worst = 0.0
    for sigma in (0.003, 0.02, 0.054, 0.10):
        theirs = part1.quadrature_quantiles(
            weights=weights, means=means, stds=stds, mu=mu, sigma=sigma
        )
        ours = scaled_quantiles(
            weights=weights,
            means=means,
            stds=stds,
            mu=mu,
            loc=np.zeros(len(mu)),
            spread=np.full(len(mu), sigma),
            levels=part1.paths.LEVELS,
            cap_atom=True,
            switch=False,
        )
        worst = max(worst, float(np.abs(theirs - ours).max()))
    return {"max_abs": worst}


MC_DRAWS: Final[int] = 4_000_000
MC_TOLERANCE: Final[float] = 1e-3
LEVELS_11: Final[tuple[float, ...]] = (0.01, 0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 0.8, 0.9, 0.95, 0.99)


def check_monte_carlo(*, rng: np.random.Generator) -> dict[str, object]:
    """Return the largest gap between each level and the Monte Carlo CDF at its quantile.

    One component at a time (sd 0.0025 to 0.1, centres 0.6, 0.99, and 1.0, spreads 0.02 to 0.1,
    locations 0 and 0.1), with the atom at the cap and without, plus random three-component rows.
    """
    worst: dict[str, float] = {"cap_atom": 0.0, "pd": 0.0}
    failures = []
    cases = [
        (np.array([1.0, 0.0, 0.0]), np.array([0.0, 0.0, 0.0]), np.array([sd, 0.1, 0.1]), c)
        for sd in (0.0025, 0.005, 0.01, 0.03, 0.1)
        for c in (0.6, 0.99, 1.0)
    ]
    w3, m3, s3, c3 = _random_mixture(rng=rng, rows=4)
    cases += [(w3[i], m3[i], s3[i], float(c3[i])) for i in range(4)]
    for weights, means, stds, centre in cases:
        for spread in (0.02, 0.05, 0.1):
            for loc in (0.0, 0.1):
                component = rng.choice(3, size=MC_DRAWS, p=weights)
                z = centre + means[component] + stds[component] * rng.standard_normal(MC_DRAWS)
                s = np.exp(loc + spread * rng.standard_normal(MC_DRAWS))
                for cap_atom in (True, False):
                    y = s * np.clip(z, 0.0, 1.0) if cap_atom else np.clip(s * z, 0.0, 1.0)
                    q = scaled_quantiles(
                        weights=weights[None, :],
                        means=means[None, :],
                        stds=stds[None, :],
                        mu=np.array([centre]),
                        loc=np.array([loc]),
                        spread=np.array([spread]),
                        levels=LEVELS_11,
                        cap_atom=cap_atom,
                    )[0]
                    y.sort()
                    below = np.searchsorted(y, q, side="right") / MC_DRAWS
                    at = np.searchsorted(y, q, side="left") / MC_DRAWS
                    # An atom makes the CDF jump: the level must lie within [F(q-), F(q)].
                    gap = np.maximum(
                        np.maximum(np.array(LEVELS_11) - below, at - np.array(LEVELS_11)), 0
                    )
                    largest = float(gap.max())
                    key = "cap_atom" if cap_atom else "pd"
                    worst[key] = max(worst[key], largest)
                    if largest > MC_TOLERANCE:
                        failures.append(
                            {
                                "sd": stds.tolist(),
                                "centre": centre,
                                "spread": spread,
                                "loc": loc,
                                "cap_atom": cap_atom,
                                "gap": largest,
                            }
                        )
    return {"cases": len(cases) * 12, "max_gap": worst, "failures": failures[:20]}


def check_row_against_farm(*, rng: np.random.Generator) -> dict[str, float]:
    """Return the gap between arm F's per-row loss and arm C's per-farm loss at equal values."""
    torch.manual_seed(0)
    from e00666_network import MixtureHead

    model = MixtureHead(18).double()
    rows = 600
    farms = rng.integers(0, 6, size=rows)
    spreads = np.array([0.003, 0.01, 0.02, 0.03, 0.05, 0.08])
    onehot = np.zeros((rows, 6))
    onehot[np.arange(rows), farms] = 1.0
    x = torch.tensor(rng.normal(size=(rows, 18)))
    mu = torch.tensor(rng.uniform(0.0, 1.0, size=rows))
    y = torch.tensor(rng.uniform(0.0, 1.1, size=rows))
    parameters = CapacityParameters(
        arm="C", location=np.zeros(6), spread=spreads, bound=0.1
    ).double()
    farm_loss = capacity_nll(
        model=model,
        batch={"x": x, "mu": mu, "actual": y, "onehot": torch.tensor(onehot)},
        parameters=parameters,
    )
    spread_rows = parameters.spread()
    assert spread_rows is not None
    row_loss = capacity_nll(
        model=model,
        batch={
            "x": x,
            "mu": mu,
            "actual": y,
            "loc": torch.zeros(rows, dtype=torch.float64),
            "spread": torch.tensor(onehot) @ spread_rows.detach(),
        },
        parameters=None,
    )
    return {"max_abs": float((farm_loss - row_loss).detach().abs().max())}


def main() -> None:
    """Run the known-answer tests of the quadrature, print them, and exit 3 on a failure."""
    torch.set_num_threads(1)
    rng = np.random.default_rng(777)
    results = {
        "zero_spread": check_zero_spread(rng=rng),
        "grid": check_grid(),
        "part1_quantiles": check_part1_quantiles(rng=rng),
        "monte_carlo": check_monte_carlo(rng=rng),
        "row_against_farm": check_row_against_farm(rng=rng),
    }
    passes = {
        "zero_spread": max(
            results["zero_spread"][k]
            for k in (
                "max_abs_quadrature_64",
                "max_abs_zero_spread_64",
                "max_relative_quadrature_64",
            )
        )
        <= 1e-5,
        "grid": results["grid"]["failure_count"] == 0,
        "part1_quantiles": results["part1_quantiles"]["max_abs"] <= 1e-6,
        "monte_carlo": not results["monte_carlo"]["failures"],
        "row_against_farm": results["row_against_farm"]["max_abs"] <= 1e-10,
    }
    results["passes"] = passes
    print(json.dumps(results, indent=2, default=str), flush=True)
    output = os.environ.get("E00777_QUADRATURE_REPORT")
    if output:
        Path(output).write_text(json.dumps(results, indent=2, default=str))
    if not all(passes.values()):
        sys.exit(3)


if __name__ == "__main__":
    main()
