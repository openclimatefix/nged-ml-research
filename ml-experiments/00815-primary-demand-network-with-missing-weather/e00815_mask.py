# ruff: noqa: ANN001, ANN201, D102, D103, E501
"""Experiment 815: masks, indicators, and climatology fills on standardised input tensors.

The 60 input columns of the Primary network (experiment 786's recipe) hold the weather in columns
0 to 6 (ensemble mean), 7 to 13 (ensemble spread), and 46 to 57 (12 trailing-weather columns).
Columns 58 and 59 (`cams_prev_day_mean`, `cams_prev_day_csi`) are 0.0 in every stage of the recipe;
arms A and B write the missing-weather indicator there, after standardisation, so the scaler never
touches it. Column 35 is the lead in hours over 336.

A mask belongs to a run (one Primary at one origin): `draw` hashes (seed, epoch, Primary, origin).
"""

from dataclasses import dataclass
from typing import Final

import numpy as np
import torch  # ty: ignore[import-not-found]

LEAD_COL: Final = 35
LEAD_SCALE_H: Final = 336.0
WEATHER_COLS: Final = (*range(14), *range(46, 58))
MEAN_LIKE_COLS: Final = (*range(7), *range(46, 58))
"""The 19 columns whose climatology does not depend on lead."""
SPREAD_COLS: Final = tuple(range(7, 14))
SHARE_COL: Final = 58
WHOLE_COL: Final = 59
CUTOFF_MIN_H: Final = 1.0
CUTOFF_MAX_H: Final = 339.0
P_MASKED: Final = 0.5
P_WHOLE: Final = 0.4
N_LEAD_DAYS: Final = 14
WINDOW_DAYS: Final = 15
_M63: Final = (1 << 63) - 1
_C1: Final = 0x2545F4914F6CDD1D
_C2: Final = 0x1B873593DEADBEEF & _M63


def _mix(z: torch.Tensor) -> torch.Tensor:
    z = (z * _C1) & _M63
    z = z ^ (z >> 29)
    z = (z * _C2) & _M63
    return z ^ (z >> 32)


def uniform(*, key: torch.Tensor, salt: int) -> torch.Tensor:
    """Return a float64 uniform in [0, 1) for each int64 key; `salt` makes independent draws."""
    z = _mix(_mix(key) + salt * 7919 + 1)
    return (z & ((1 << 53) - 1)).double() / float(1 << 53)


@dataclass
class Draw:
    """Per-row mask description: mode 0 none, 1 whole run, 2 leads past a cutoff."""

    mode: torch.Tensor
    cutoff_h: torch.Tensor
    share: torch.Tensor


def draw(*, primary: torch.Tensor, origin: torch.Tensor, seed: int, epoch: int) -> Draw:
    """Draw the mask of each row's run; every half-hour of a run shares the draw."""
    key = primary.long() * 1_000_003 + origin.long()
    key = _mix(key + (seed * 1009 + (epoch + 1)) * 104_729)
    masked = uniform(key=key, salt=1) < P_MASKED
    whole = uniform(key=key, salt=2) < P_WHOLE
    cutoff = CUTOFF_MIN_H + uniform(key=key, salt=3) * (CUTOFF_MAX_H - CUTOFF_MIN_H)
    mode = torch.where(masked, torch.where(whole, 1, 2), 0).to(torch.int8)
    share = torch.where(whole, 1.0, 1.0 - cutoff / CUTOFF_MAX_H).clamp(0.0, 1.0)
    return Draw(mode=mode, cutoff_h=cutoff.float(), share=torch.where(masked, share, 0.0).float())


def pattern(*, n: int, kind: str, device) -> Draw:
    """Return the same pattern for `n` rows: `full`, `whole`, or `cutNNN` (leads past NNN hours)."""
    if kind == "full":
        return Draw(
            torch.zeros(n, dtype=torch.int8, device=device),
            torch.zeros(n, device=device),
            torch.zeros(n, device=device),
        )
    if kind == "whole":
        return Draw(
            torch.ones(n, dtype=torch.int8, device=device),
            torch.zeros(n, device=device),
            torch.ones(n, device=device),
        )
    hours = float(kind.removeprefix("cut"))
    return Draw(
        torch.full((n,), 2, dtype=torch.int8, device=device),
        torch.full((n,), hours, device=device),
        torch.full((n,), 1.0 - hours / CUTOFF_MAX_H, device=device),
    )


def row_masked(*, x: torch.Tensor, d: Draw) -> torch.Tensor:
    """Return which rows have their weather columns replaced."""
    lead_h = x[:, LEAD_COL].double() * LEAD_SCALE_H
    return (d.mode == 1) | ((d.mode == 2) & (lead_h > d.cutoff_h.double()))


def apply(*, x: torch.Tensor, d: Draw, fill: torch.Tensor | None, indicator: bool) -> torch.Tensor:
    """Return a copy of `x` with masked rows' weather replaced by `fill` (rows, 26) or 0.

    With `indicator` the rows of every masked run (also the rows before a cut-off) carry the
    missing share in column 58 and the whole-run flag in column 59.
    """
    out = x.clone()
    gone = row_masked(x=x, d=d)
    cols = list(WEATHER_COLS)
    if bool(gone.any()):
        out[gone.nonzero().squeeze(1)[:, None], torch.tensor(cols, device=x.device)[None, :]] = (
            0.0 if fill is None else fill[gone]
        )
    if indicator:
        run = d.mode > 0
        out[:, SHARE_COL] = torch.where(run, d.share, out[:, SHARE_COL])
        out[:, WHOLE_COL] = torch.where(d.mode == 1, 1.0, out[:, WHOLE_COL])
    return out


# --- climatology (arm B) ---------------------------------------------------------------------


def day_of_year_table(*, grid_start_us: int, n_days: int) -> np.ndarray:
    """Return the 0-based day of year of each grid day (the grid starts at 00:00 UTC)."""
    days = np.datetime64(grid_start_us, "us").astype("datetime64[D]") + np.arange(n_days)
    return (days - days.astype("datetime64[Y]").astype("datetime64[D]")).astype(np.int64)


def _smooth(a: np.ndarray, axis: int) -> np.ndarray:
    out = np.zeros_like(a)
    for s in range(-WINDOW_DAYS, WINDOW_DAYS + 1):
        out += np.roll(a, s, axis=axis)
    return out


@dataclass
class Climatology:
    """Mean-like columns by (Primary, day of year, half-hour); spread columns also by lead day."""

    mean: np.ndarray  # (P, 366, 48, 19)
    spread: np.ndarray  # (P, 366, 48, 14, 7)
    empty_share: float

    @staticmethod
    def build(
        *, x: np.ndarray, primary: np.ndarray, valid_idx: np.ndarray, lead_h: np.ndarray,
        n_primaries: int, doy_of_day: np.ndarray, fold_start_idx: int,
    ) -> Climatology:  # fmt: skip
        """Build the table from training rows only; every row's valid time precedes the fold."""
        assert valid_idx.max() < fold_start_idx, "a climatology row is not before the fold start"
        doy = doy_of_day[valid_idx // 48]
        hh = valid_idx % 48
        cell = (primary.astype(np.int64) * 366 + doy) * 48 + hh
        n_cell = n_primaries * 366 * 48
        count = np.bincount(cell, minlength=n_cell).astype(np.float64)
        m_cols = list(MEAN_LIKE_COLS)
        s_sum = np.stack(
            [
                np.bincount(cell, weights=x[:, c].astype(np.float64), minlength=n_cell)
                for c in m_cols
            ],
            axis=-1,
        ).reshape(n_primaries, 366, 48, len(m_cols))
        count = count.reshape(n_primaries, 366, 48)
        s_sum, count_s = _smooth(s_sum, axis=1), _smooth(count, axis=1)
        mean = np.where(count_s[..., None] > 0, s_sum / np.maximum(count_s[..., None], 1.0), np.nan)
        overall = s_sum.sum(axis=(1, 2)) / np.maximum(count_s.sum(axis=(1, 2))[:, None], 1.0)
        mean = np.where(np.isnan(mean), overall[:, None, None, :], mean)
        lead_day = np.minimum((lead_h // 24).astype(np.int64), N_LEAD_DAYS - 1)
        cell2 = cell * N_LEAD_DAYS + lead_day
        n2 = n_cell * N_LEAD_DAYS
        c2 = np.bincount(cell2, minlength=n2).astype(np.float64).reshape(n_primaries, 366, 48, -1)
        sp = np.stack(
            [
                np.bincount(cell2, weights=x[:, c].astype(np.float64), minlength=n2)
                for c in SPREAD_COLS
            ],
            axis=-1,
        ).reshape(n_primaries, 366, 48, N_LEAD_DAYS, len(SPREAD_COLS))
        sp, c2 = _smooth(sp, axis=1), _smooth(c2, axis=1)
        spread = np.where(c2[..., None] > 0, sp / np.maximum(c2[..., None], 1.0), np.nan)
        overall2 = sp.sum(axis=(1, 2)) / np.maximum(c2.sum(axis=(1, 2))[..., None], 1.0)
        spread = np.where(np.isnan(spread), overall2[:, None, None, :, :], spread)
        empty = float((count_s == 0).mean())
        return Climatology(mean.astype(np.float32), spread.astype(np.float32), empty)

    def to_device(self, device):
        self._mean = torch.from_numpy(self.mean).to(device)
        self._spread = torch.from_numpy(self.spread).to(device)
        return self

    def fill(
        self, *, primary: torch.Tensor, valid_idx: torch.Tensor, lead_h: torch.Tensor,
        doy_of_day: torch.Tensor,
    ) -> torch.Tensor:  # fmt: skip
        """Return the (rows, 26) fill in the order of `WEATHER_COLS`."""
        doy = doy_of_day[valid_idx // 48]
        hh = valid_idx % 48
        p = primary.long()
        m = self._mean[p, doy, hh]
        ld = torch.clamp((lead_h // 24).long(), max=N_LEAD_DAYS - 1)
        s = self._spread[p, doy, hh, ld]
        out = torch.empty((len(p), len(WEATHER_COLS)), device=m.device)
        order = list(WEATHER_COLS)
        for j, c in enumerate(order):
            out[:, j] = (
                s[:, SPREAD_COLS.index(c)] if c in SPREAD_COLS else m[:, MEAN_LIKE_COLS.index(c)]
            )
        return out
