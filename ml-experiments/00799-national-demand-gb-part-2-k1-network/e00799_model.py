"""Experiment 799: K1's network, wrapped so that it takes the British input widths.

K1 is experiment 677's ladder step 5, `e00677_model.LadderMdn` with `STEP_MASKS["5"]`, which is
experiment 591's `AuxLagMdn` (kind `shared`) on experiment 574's `PartDMdn` and experiment 572's
`LagOffsetMdn`. Those classes read fixed input columns: 7 weather means, 21 date-time columns, 7
spreads, 2 lead columns, the lag block at columns 37 to 44, and the knot position at column 45. The
British rows have a different number of weather means, date-time columns, spreads, and mixer
columns (see `e00799_world.layout_for`), so `GbK1` subclasses `LadderMdn` and changes only what
the widths force:

- the weather encoder, the date-time encoder, and the fine-tuning mixer are rebuilt with the same
  hidden widths, depths, dropout, and output head as K1, for the new input widths;
- `forward`, `lag_embedding`, and `_expected` read the columns of a `e00799_world.Layout`.

Unchanged from K1, and inherited: the 8-wide series embedding, the lag encoder shared by both lags
with its learnt 2-row lag-ID embedding (83 inputs, 64 hidden units, 32 outputs), the pre-training
mixer, the monthly offset knots added to the three component means, the knot penalty, and the
mixture of three Gaussian components. The auxiliary depth heads of experiment 591 are built by the
parent class and never used, as in K1 without synthetic shifts.

In pre-training (`pretraining=True`) the mixer is K1's `mixer_pre`, which reads only the three
encoders and the embedding; otherwise it is `mixer_ft`, which also reads the layout's mixer
columns. A pre-training row has no mixer columns, so its lag block sits earlier. Each step therefore
calls `use_widths` with its own layout's widths; only the mixer's width may differ from the widths
the network was built with, and only in pre-training. `freeze_old_knots` turns every knot but the
newest into a fixed buffer, as K1's stage `ft` does after pre-training.
"""

from dataclasses import dataclass
from typing import Final

import e00397_models as base
import e00559_model as m559
import e00560_model as m560
import e00677_model as ladder
import torch
from e00799_settings import QUANTILE_LEVELS
from e00799_world import LAG_BLOCK, Layout
from torch import nn

COMPONENTS: Final[int] = m559.COMPONENTS
if tuple(base.LEVELS) != QUANTILE_LEVELS:
    msg = f"K1's quantile levels {base.LEVELS} differ from 799's {QUANTILE_LEVELS}"
    raise ImportError(msg)
EMBEDDING: Final[int] = m559.EMBEDDING


@dataclass(frozen=True)
class Widths:
    """The column positions of one layout's input row.

    Attributes:
        weather: The weather encoder's weather columns.
        history: The weather encoder's temperature-history columns.
        datetime: The date-time encoder's columns.
        mixer: The fine-tuning mixer's extra columns.
    """

    weather: int
    history: int
    datetime: int
    mixer: int

    @classmethod
    def of(cls, *, layout: Layout) -> Widths:
        """Return the widths of a layout.

        Args:
            layout: The layout.

        Returns:
            Its widths.
        """
        return cls(
            weather=len(layout.weather),
            history=len(layout.history),
            datetime=len(layout.datetime),
            mixer=len(layout.mixer),
        )

    @property
    def n_features(self) -> int:
        """Return the number of standardised columns before the lag block."""
        return self.weather + self.history + self.datetime + self.mixer

    def block(self, *, name: str) -> slice:
        """Return the slice of one block: `weather`, `history`, `datetime`, or `mixer`.

        Args:
            name: The block.

        Returns:
            Its columns.
        """
        starts = {
            "weather": 0,
            "history": self.weather,
            "datetime": self.weather + self.history,
            "mixer": self.weather + self.history + self.datetime,
        }
        widths = {
            "weather": self.weather,
            "history": self.history,
            "datetime": self.datetime,
            "mixer": self.mixer,
        }
        return slice(starts[name], starts[name] + widths[name])

    def lag_column(self, *, name: str) -> int:
        """Return the column of one entry of `e00799_world.LAG_BLOCK`.

        Args:
            name: The entry, such as `knot_position`.

        Returns:
            Its column index.
        """
        return self.n_features + LAG_BLOCK.index(name)


class GbK1(ladder.LadderMdn):
    """K1 for the British input widths (see the module docstring)."""

    def __init__(self, *, n_series: int, n_knots: int, widths: Widths) -> None:
        """Build K1, then rebuild the three layers whose input widths change.

        Args:
            n_series: The number of series.
            n_knots: The number of monthly offset knots.
            widths: The input widths.
        """
        super().__init__(
            n_primaries=n_series,
            stage="pre",
            n_knots=n_knots,
            n_b1=widths.history,
            masks=ladder.STEP_MASKS["5"],
        )
        self.widths = widths
        self.built_widths = widths
        self.pretraining = False
        self.weather = base.mlp(
            n_in=widths.weather + EMBEDDING + widths.history,
            hidden=m559.ENCODER_HIDDEN,
            layers=1,
            n_out=m559.ENCODER_OUT,
            dropout=m559.DROPOUT,
        )
        self.datetime = base.mlp(
            n_in=widths.datetime + EMBEDDING,
            hidden=m559.ENCODER_HIDDEN,
            layers=1,
            n_out=m559.ENCODER_OUT,
            dropout=m559.DROPOUT,
        )
        wide = 2 * m559.ENCODER_OUT + 2 * m560.LAG_OUT + EMBEDDING
        self.mixer_ft = base.mlp(
            n_in=wide + widths.mixer,
            hidden=m559.MIXER_HIDDEN,
            layers=2,
            n_out=3 * COMPONENTS,
            dropout=m559.DROPOUT,
        )
        base.init_head(head=self.mixer_ft, components=COMPONENTS)

    def use_widths(self, *, widths: Widths) -> None:
        """Read the input rows of one step, whose widths must match the network's encoders.

        Set `pretraining` first: only a pre-training step's mixer width may differ, because the
        pre-training mixer reads no mixer columns.

        Args:
            widths: The step's input widths.

        Raises:
            ValueError: If an encoder's width differs, or the mixer's differs outside pre-training.
        """
        built = self.built_widths
        encoders = (widths.weather, widths.history, widths.datetime)
        if encoders != (built.weather, built.history, built.datetime) or (
            not self.pretraining and widths.mixer != built.mixer
        ):
            msg = f"the step's widths {widths} do not fit the network built for {built}"
            raise ValueError(msg)
        self.widths = widths

    def freeze_old_knots(self) -> None:
        """Keep every knot but the newest as a fixed buffer; the newest stays a parameter."""
        knots = self.knots.detach().clone()
        del self.knots
        self.stage = "ft"
        self.register_buffer("knots_old", knots[:, :-1].contiguous())
        self.knot_new = nn.Parameter(knots[:, -1].contiguous())

    def _expected(
        self, *, x: torch.Tensor, primary: torch.Tensor, emb: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return (weather, date-time) embeddings at each lag's own hour, day lag first.

        The history slots read 0, the standardised mean, at a lag's own hour, as K1's B1 slots do.

        Args:
            x: The input rows.
            primary: Each row's series index.
            emb: Each row's series embedding.

        Returns:
            The two lags' encoder outputs.
        """
        table = self.table
        if table is None:
            msg = "attach the expected-input table first"
            raise RuntimeError(msg)
        n_weather = self.widths.weather
        out = []
        for lag in ("day_lag_index", "week_lag_index"):
            idx = x[:, self.widths.lag_column(name=lag)].long()
            row = table[primary, idx.clamp(min=0)].float()
            row = torch.where((idx >= 0)[:, None], row, torch.zeros_like(row))
            pad = torch.zeros(len(row), self.widths.history, device=row.device, dtype=row.dtype)
            hw = nn.functional.gelu(self.weather(torch.cat([row[:, :n_weather], emb, pad], dim=-1)))
            hd = nn.functional.gelu(self.datetime(torch.cat([row[:, n_weather:], emb], dim=-1)))
            out.append((hw, hd))
        return out

    def lag_embedding(
        self, *, x: torch.Tensor, primary: torch.Tensor, emb: torch.Tensor
    ) -> torch.Tensor:
        """Return the shared lag encoder's two outputs, day lag first, as experiment 591's A1.

        Args:
            x: The input rows.
            primary: Each row's series index.
            emb: Each row's series embedding.

        Returns:
            The two 32-wide outputs side by side.
        """
        (dw, dd), (ww, wd) = self._expected(x=x, primary=primary, emb=emb)
        day = self.widths.lag_column(name="day_lag_value")
        week = self.widths.lag_column(name="week_lag_value")
        outs = []
        for j, (start, hw, hd) in enumerate(((day, dw, dd), (week, ww, wd))):
            lag_id = self.lag_id(torch.full((len(x),), j, dtype=torch.long, device=x.device))
            parts = [x[:, start : start + 3], hw, hd, emb, lag_id]
            outs.append(self.lag[0](torch.cat(parts, dim=-1)))
        return torch.cat(outs, dim=-1)

    def forward(self, x: torch.Tensor, primary: torch.Tensor | None = None) -> torch.Tensor:
        """Return the 9 raw mixture outputs, with the offset added to the component means.

        Args:
            x: The input rows.
            primary: Each row's series index.

        Returns:
            The raw outputs (log weights, means, log standard deviations).
        """
        if primary is None:
            msg = "GbK1 needs each row's series index"
            raise ValueError(msg)
        widths = self.widths
        emb = self.embedding(primary)
        weather_in = [x[:, widths.block(name="weather")], emb, x[:, widths.block(name="history")]]
        hw = nn.functional.gelu(self.weather(torch.cat(weather_in, dim=-1)))
        hd = nn.functional.gelu(
            self.datetime(torch.cat([x[:, widths.block(name="datetime")], emb], dim=-1))
        )
        hl = nn.functional.gelu(self.lag_embedding(x=x, primary=primary, emb=emb))
        core = torch.cat([hw, hd, hl, emb], dim=-1)
        if self.pretraining:
            out = self.mixer_pre(core)
        else:
            out = self.mixer_ft(torch.cat([core, x[:, widths.block(name="mixer")]], dim=-1))
        off = self.offset(x[:, widths.lag_column(name="knot_position")], primary)
        k = COMPONENTS
        return torch.cat([out[:, :k], out[:, k : 2 * k] + off, out[:, 2 * k :]], dim=-1)


def mixture_nll(*, out: torch.Tensor, z: torch.Tensor) -> torch.Tensor:
    """Return each row's negative log-likelihood under K1's mixture (experiment 397's)."""
    return base.mixture_nll(out=out, z=z, components=COMPONENTS)


def mixture_quantiles(*, out: torch.Tensor) -> torch.Tensor:
    """Return the 11 quantiles of `e00397_models.LEVELS` of each row's mixture, standardised."""
    log_w, mean, std = base.mixture_parts(out=out, components=COMPONENTS)
    return base.mixture_quantiles(log_w=log_w, mean=mean, std=std)
