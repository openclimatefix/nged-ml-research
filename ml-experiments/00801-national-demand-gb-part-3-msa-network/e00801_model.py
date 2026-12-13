"""Experiment 801: experiment 713's axial-attention network, sized for Great Britain's grid.

Experiment 713's `MsaNet` reads 48 half-hour columns, 16 Primaries, 7 weather columns, 14 B1
columns, 21 date-time columns, 7 spreads, 14 lead days, and 8 day types, all fixed as module
constants that its methods read. The British grid has 25 hourly columns, 15 series, one lead day,
10 day types, and the widths of experiment 799's K1 layout. `BritishMsaNet` therefore builds the
same network from 713's parts at the British widths, without editing 713's folder, as experiment
780 did for France:

- **Imported unchanged from experiment 713:** the attention module `Attention` (multi-head
  self-attention with a fused projection, a zero-initialised output, and a learned key bias per
  row), the axial block `AxialBlock` (within-day attention, across-day attention, and a
  transition, each pre-LayerNorm and residual), the arm switches `ARM_SWITCHES` (`M`: both
  attentions; `K`: neither, the transitions kept), the width 64, the 4 heads, the 2 blocks, the
  dropout, the read-out width 32, the clip of the history demand at 5 standard deviations, the
  day-type priors of `beta_day_start`, and the mixture's negative log-likelihood and quantiles
  (`per_token_nll`, `standardised_quantiles`).
- **Re-implemented at the British widths, with 713's operations and parameter names:** the token
  maps (`_tokens`), the similar-day read-out (`_readout`), and the mixture head. The read-out and
  the head read no lead day, because every sample has the same lead.
- **Added for the British grid:** `GridAxialBlock` subclasses 713's `AxialBlock` and adds key
  masks: within a day, a column that does not exist that day (the missing hour of the spring clock
  change, and column 24 on every day but the autumn clock change) is never attended to; across
  days, a row that does not exist is never attended to and the target row always is.

The day-type prior table extends 713's 8-by-8 table (Monday to Friday, Saturday, Sunday, and a
bank holiday) with two types. A day after a bank holiday starts with the same-type prior on itself
and the weekday prior towards each of Monday to Friday, and the Christmas period starts with the
same-type prior on itself and the weekday prior towards Sunday and a bank holiday. Every other
entry is 713's. There is no bridge-day type.
"""

from dataclasses import dataclass, replace
from typing import Final

import e00397_models as base
import e00559_model as m559
import e00713_model as m713
import numpy as np
import torch
from e00799_settings import QUANTILE_LEVELS
from e00801_settings import N_COLUMNS, N_HISTORY
from e00801_world import DAY_TYPE_AFTER_HOLIDAY, DAY_TYPE_CHRISTMAS, N_DAY_TYPES
from torch import nn
from torch.nn import functional

WIDTH: Final[int] = m713.WIDTH
HEADS: Final[int] = m713.HEADS
BLOCKS: Final[int] = m713.BLOCKS
DROPOUT: Final[float] = m713.DROPOUT
READOUT_WIDTH: Final[int] = m713.READOUT_WIDTH
POWER_CLIP: Final[float] = m713.POWER_CLIP
COMPONENTS: Final[int] = m559.COMPONENTS
N_ROWS: Final[int] = N_HISTORY + 1
WEEKDAYS: Final[int] = 5
SUNDAY: Final[int] = 6
BANK_HOLIDAY: Final[int] = 7
if m713.N_ROWS != N_ROWS:
    msg = f"experiment 713's grid has {m713.N_ROWS} rows; 801's has {N_ROWS}"
    raise ImportError(msg)
if tuple(base.LEVELS) != QUANTILE_LEVELS:
    msg = f"the mixture's quantile levels {base.LEVELS} differ from 799's {QUANTILE_LEVELS}"
    raise ImportError(msg)


@dataclass(frozen=True)
class GridWidths:
    """The input widths of one layout.

    Attributes:
        weather: The weather encoder's weather columns.
        history: The weather encoder's temperature-history columns (zero in history rows).
        datetime: The date-time encoder's columns.
        mixer: The target row's extra columns (spreads and lead), read through `proj_s`.
        n_series: The number of series.
    """

    weather: int
    history: int
    datetime: int
    mixer: int
    n_series: int


@dataclass
class GridInputs:
    """One batch of `B` samples, every tensor on one device.

    Attributes:
        series: (B,) each sample's series index.
        top_weather: (B, 25, W) the target row's weather columns.
        top_history: (B, 25, H) the target row's temperature-history columns.
        top_datetime: (B, 25, T) the target row's date-time columns.
        top_mixer: (B, 25, X) the target row's spreads and lead.
        top_exists: (B, 25) whether each target column exists that day.
        hist_weather: (B, 14, 25, W) each history token's weather.
        hist_datetime: (B, 14, 25, T) each history token's date-time columns.
        hist_power: (B, 14, 25) each history token's standardised demand, 0 where not visible.
        hist_visible: (B, 14, 25) whether each history token's demand is visible.
        hist_exists: (B, 14, 25) whether each history column exists that day.
        row_exists: (B, 14) whether each history row exists.
        day_type_top: (B,) the target day's type.
        day_type_hist: (B, 14) each history day's type.
    """

    series: torch.Tensor
    top_weather: torch.Tensor
    top_history: torch.Tensor
    top_datetime: torch.Tensor
    top_mixer: torch.Tensor
    top_exists: torch.Tensor
    hist_weather: torch.Tensor
    hist_datetime: torch.Tensor
    hist_power: torch.Tensor
    hist_visible: torch.Tensor
    hist_exists: torch.Tensor
    row_exists: torch.Tensor
    day_type_top: torch.Tensor
    day_type_hist: torch.Tensor

    def with_power(self, *, power: torch.Tensor, visible: torch.Tensor) -> GridInputs:
        """Return the batch with another history demand and visibility."""
        return replace(self, hist_power=power, hist_visible=visible)


@dataclass
class GridOutput:
    """The raw mixture outputs and the read-out of one forward pass.

    Attributes:
        out: (B, 25, 9) mixture log-weight logits, means, and log standard deviations.
        base: (B, 25) the read-out's weighted mean of the visible same-column history demand.
        spread: (B, 25) the read-out's weighted standard deviation.
        no_history: (B, 25) 1 where no history token of the column is visible.
        alpha: (B, 14, 25) the read-out weights, 0 where not visible.
        attention: With `return_attention`, the across-day weights of the target row's queries
            (`across_<block>`, (B, 25, heads, 15)); otherwise None.
    """

    out: torch.Tensor
    base: torch.Tensor
    spread: torch.Tensor
    no_history: torch.Tensor
    alpha: torch.Tensor
    attention: dict[str, torch.Tensor] | None = None


def day_type_prior() -> torch.Tensor:
    """Return the 10-by-10 day-type prior of the read-out at its start (713's table, extended)."""
    table = torch.zeros(N_DAY_TYPES, N_DAY_TYPES)
    old = m713.beta_day_start()
    table[: old.shape[0], : old.shape[1]] = old
    table[DAY_TYPE_AFTER_HOLIDAY, DAY_TYPE_AFTER_HOLIDAY] = m713.SAME_DAY_TYPE_PRIOR
    for weekday in range(WEEKDAYS):
        table[DAY_TYPE_AFTER_HOLIDAY, weekday] = table[weekday, DAY_TYPE_AFTER_HOLIDAY] = (
            m713.WEEKDAY_PRIOR
        )
    table[DAY_TYPE_CHRISTMAS, DAY_TYPE_CHRISTMAS] = m713.SAME_DAY_TYPE_PRIOR
    for other in (SUNDAY, BANK_HOLIDAY):
        table[DAY_TYPE_CHRISTMAS, other] = table[other, DAY_TYPE_CHRISTMAS] = m713.WEEKDAY_PRIOR
    return table


class GridAxialBlock(m713.AxialBlock):
    """Experiment 713's axial block, with key masks for missing columns and missing rows."""

    def forward_grid(
        self, x: torch.Tensor, *, row_exists: torch.Tensor, col_exists: torch.Tensor
    ) -> torch.Tensor:
        """Return `x` (B, R, C, 64) after the block.

        Args:
            x: The tokens.
            row_exists: (B, R) whether each row exists; row 0 always does.
            col_exists: (B, R, C) whether each column exists on each row's day.

        Returns:
            The tokens after the block.
        """
        b, r, c, w = x.shape
        if self.within is not None and self.ln_within is not None:
            keys = col_exists.reshape(b * r, c)
            y = self.within(self.ln_within(x).reshape(b * r, c, w), key_ok=keys)
            x = x + self.drop(y.view(b, r, c, w))
        if self.across is not None and self.ln_across is not None:
            cols = self.ln_across(x).permute(0, 2, 1, 3).reshape(b * c, r, w)
            ok = (row_exists[:, :, None] & col_exists).permute(0, 2, 1).clone()
            ok[:, :, 0] = True
            y = self.across(cols, key_ok=ok.reshape(b * c, r)).view(b, c, r, w)
            x = x + self.drop(y.permute(0, 2, 1, 3))
        return x + self.drop(self.transition(self.ln_transition(x)))


class BritishMsaNet(nn.Module):
    """Experiment 713's axial-attention demand network at the British widths."""

    def __init__(self, *, widths: GridWidths, switches: str = "M") -> None:
        """Build the network.

        Args:
            widths: The input widths.
            switches: The key of 713's `ARM_SWITCHES`, `M` or `K`.

        Raises:
            ValueError: If the switches ask for a part 801 does not build.
        """
        super().__init__()
        arm = m713.ARM_SWITCHES[switches]
        if arm.top_row_only or arm.stem != "none":
            msg = f"arm switches {switches} need a part 801 does not build"
            raise ValueError(msg)
        self.widths = widths
        self.switches = arm
        emb = m559.EMBEDDING
        self.embedding = nn.Embedding(widths.n_series, emb)
        self.weather = base.mlp(
            n_in=widths.weather + emb + widths.history,
            hidden=m559.ENCODER_HIDDEN,
            layers=1,
            n_out=m559.ENCODER_OUT,
            dropout=DROPOUT,
        )
        self.datetime = base.mlp(
            n_in=widths.datetime + emb,
            hidden=m559.ENCODER_HIDDEN,
            layers=1,
            n_out=m559.ENCODER_OUT,
            dropout=DROPOUT,
        )
        self.proj_w = nn.Linear(m559.ENCODER_OUT, WIDTH, bias=False)
        self.proj_d = nn.Linear(m559.ENCODER_OUT, WIDTH, bias=False)
        self.proj_s = nn.Linear(widths.mixer, WIDTH, bias=False)
        nn.init.zeros_(self.proj_s.weight)
        self.tok_emb = nn.Embedding(widths.n_series, WIDTH)
        self.col_emb = nn.Embedding(N_COLUMNS, WIDTH)
        self.age_emb = nn.Embedding(N_HISTORY, WIDTH)
        for table in (self.tok_emb, self.col_emb, self.age_emb):
            nn.init.normal_(table.weight, std=0.02)
        self.power_u = nn.Parameter(torch.randn(WIDTH) * 0.02)
        self.power_b = nn.Parameter(torch.randn(WIDTH) * 0.02)
        self.m_target = nn.Parameter(torch.randn(WIDTH) * 0.02)
        self.m_hist = nn.Parameter(torch.randn(WIDTH) * 0.02)
        self.blocks = nn.ModuleList(
            GridAxialBlock(within_day=arm.within_day, across_day=arm.across_day)
            for _ in range(BLOCKS)
        )
        self.ln_readout = nn.LayerNorm(WIDTH)
        self.w_q = nn.Linear(WIDTH, READOUT_WIDTH, bias=False)
        self.w_k = nn.Linear(WIDTH, READOUT_WIDTH, bias=False)
        nn.init.zeros_(self.w_k.weight)
        self.beta_day = nn.Parameter(day_type_prior())
        self.beta_age = nn.Parameter(torch.zeros(N_HISTORY))
        self.head = base.mlp(
            n_in=WIDTH + 3,
            hidden=m559.MIXER_HIDDEN,
            layers=1,
            n_out=3 * COMPONENTS,
            dropout=DROPOUT,
        )
        base.init_head(head=self.head, components=COMPONENTS)

    def _tokens(self, inp: GridInputs) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return the tokens (B, 15, 25, 64), the row mask (B, 15), and the column mask."""
        b = len(inp.series)
        emb = self.embedding(inp.series)
        weather = torch.cat([inp.top_weather[:, None], inp.hist_weather], dim=1)
        pad = torch.zeros(
            b, N_HISTORY, N_COLUMNS, self.widths.history, device=weather.device, dtype=weather.dtype
        )
        history = torch.cat([inp.top_history[:, None], pad], dim=1)
        when = torch.cat([inp.top_datetime[:, None], inp.hist_datetime], dim=1)
        e = emb[:, None, None, :].expand(b, N_ROWS, N_COLUMNS, emb.shape[-1])
        e_w = functional.gelu(self.weather(torch.cat([weather, e, history], dim=-1)))
        e_d = functional.gelu(self.datetime(torch.cat([when, e], dim=-1)))
        x = self.proj_w(e_w) + self.proj_d(e_d)
        x = x + self.tok_emb(inp.series)[:, None, None, :] + self.col_emb.weight[None, None]
        top = self.proj_s(inp.top_mixer) + self.m_target[None, None, :]
        z = inp.hist_power.clamp(-POWER_CLIP, POWER_CLIP)
        power = torch.where(
            inp.hist_visible[..., None],
            z[..., None] * self.power_u + self.power_b,
            self.m_hist.expand_as(x[:, 1:]),
        )
        hist = x[:, 1:] + self.age_emb.weight[None, :, None, :] + power
        tokens = torch.cat([x[:, :1] + top[:, None], hist], dim=1)
        row_exists = torch.cat(
            [torch.ones(b, 1, dtype=torch.bool, device=x.device), inp.row_exists], dim=1
        )
        col_exists = torch.cat([inp.top_exists[:, None], inp.hist_exists], dim=1)
        return tokens, row_exists, col_exists

    def _readout(
        self, x: torch.Tensor, inp: GridInputs
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Return `h0` and the read-out `base`, `spread`, `no_history`, and the weights `alpha`."""
        h = self.ln_readout(x)
        h0 = h[:, 0]
        q = self.w_q(h0)
        k = self.w_k(h[:, 1:])
        logit = torch.einsum("bjd,brjd->brj", q, k) / float(np.sqrt(READOUT_WIDTH))
        day = self.beta_day[inp.day_type_top[:, None], inp.day_type_hist]
        logit = logit + day[:, :, None] + self.beta_age[None, :, None]
        visible = inp.hist_visible & inp.row_exists[:, :, None]
        any_visible = visible.any(dim=1)
        logit = logit.masked_fill(~visible, -1e9)
        alpha = torch.softmax(logit, dim=1) * any_visible[:, None, :]
        z = torch.where(visible, inp.hist_power.clamp(-POWER_CLIP, POWER_CLIP), 0.0)
        base_value = (alpha * z).sum(dim=1)
        var = (alpha * (z - base_value[:, None, :]) ** 2).sum(dim=1)
        spread = torch.where(any_visible, torch.sqrt(var + 1e-6), torch.zeros_like(var))
        return h0, base_value, spread, (~any_visible).to(x.dtype), alpha

    def forward(self, inp: GridInputs, *, return_attention: bool = False) -> GridOutput:
        """Return the raw mixture outputs of the 25 target tokens of each sample.

        Args:
            inp: The batch.
            return_attention: Also return the across-day attention of the target row. The flag
                only records; the forecast is computed by the same operations.

        Returns:
            The outputs.
        """
        x, row_exists, col_exists = self._tokens(inp)
        recorded: list[tuple[str, m713.Attention]] = []
        if return_attention:
            for i, block in enumerate(self.blocks):
                across = block.across
                if isinstance(across, m713.Attention):
                    across.record = {}
                    recorded.append((f"across_{i}", across))
        for block in self.blocks:
            x = block.forward_grid(x, row_exists=row_exists, col_exists=col_exists)
        h0, base_value, spread, no_history, alpha = self._readout(x, inp)
        out = self.head(
            torch.cat([h0, base_value[..., None], spread[..., None], no_history[..., None]], dim=-1)
        )
        k = COMPONENTS
        out = torch.cat(
            [out[..., :k], out[..., k : 2 * k] + base_value[..., None], out[..., 2 * k :]], dim=-1
        )
        attention = None
        if return_attention:
            attention = {}
            b = len(inp.series)
            for name, module in recorded:
                record = module.record or {}
                weights = record.pop("weights")
                module.record = None
                attention[name] = weights[:, :, 0, :].view(b, N_COLUMNS, HEADS, N_ROWS)
        return GridOutput(
            out=out,
            base=base_value,
            spread=spread,
            no_history=no_history,
            alpha=alpha,
            attention=attention,
        )


def per_token_nll(*, out: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Return the mixture negative log-likelihood of every target token (713's `per_token_nll`)."""
    return m713.per_token_nll(out=out, target=target)


def standardised_quantiles(*, out: torch.Tensor) -> torch.Tensor:
    """Return the 11 quantiles (..., 11) of each token's mixture (713's), standardised."""
    return m713.standardised_quantiles(out=out)


def parameter_count(*, model: nn.Module) -> int:
    """Return the number of parameters of a network."""
    return sum(p.numel() for p in model.parameters())
