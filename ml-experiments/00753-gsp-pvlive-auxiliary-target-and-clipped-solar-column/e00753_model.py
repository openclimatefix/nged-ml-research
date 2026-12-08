# ruff: noqa: E501
"""Experiment 753: arm R's network with an auxiliary PV_Live head or a clipped solar column.

Arm X adds the auxiliary head and arm S adds the clipped solar column.

The base is `e00591_model.AuxLagMdn` as `e00669_fit.new_model` builds it (shared lag encoder, the
output offset, and the thermal-lag and solar-gain columns of experiment 569 in the weather
encoder). Every module of arm R is built first and in the same order with the same random draws, so
a network with `variant="plain"` is arm R's network, and the two arms' extra weights start where
they change nothing:

- **`aux` (arms X and X0):** one more module, `aux_pv`, a one-hidden-layer perceptron of width 32
  that reads `[hw, hd, emb]` (the weather and date-time encoders' activated outputs and the
  Primary's embedding) and predicts PV_Live's load factor, as `(load_factor - 0.1) / 0.2`. It is
  built last, inside `torch.random.fork_rng`, so no other module's initialisation moves. Pre-training
  rows carry one extra trailing column, the label (`LABEL_MISSING` where there is none). The
  network strips that column only while `labels_allowed()` is active, which is the training loop of
  `e00753_fit.recording_train_aux`; anywhere else a row with the extra column raises, so a label can
  never reach a forecast. After pre-training the head is not used (the encoders are frozen in step 2
  and fine-tuning), and a port drops its `aux_pv.*` keys.
- **`solar` (arms S and S0):** the weather encoder reads two more columns, `softmin(u, k_g)` and
  `u`, both as `(value - 0.1) / 0.2`. `u` is formed inside the network from the row's own
  ensemble-mean short-wave input (un-standardised with the fold's mean and standard deviation) and
  the two data-side columns `GHI_cs` and `g_cs` (see `e00753_columns.py`). `k_g` is
  `softplus(r_g)` of one learnable number per grid supply point, starting at `K_START`. The
  encoder's new input weights start at zero, so the network starts as arm R. Arm S0 forces both new
  columns to exact zero, which is the known-answer gate.
"""

from collections.abc import Iterator
from contextlib import contextmanager
from typing import Final, cast

import e00397_models as base  # ty: ignore[unresolved-import]
import e00559_model as m  # ty: ignore[unresolved-import]
import e00574_model as mod  # ty: ignore[unresolved-import]
import e00591_model as aux  # ty: ignore[unresolved-import]
import e00753_common as mine
import torch  # ty: ignore[unresolved-import]
from torch import nn  # ty: ignore[unresolved-import]

VARIANTS: Final[tuple[str, ...]] = ("plain", "aux", "solar")
AUX_HIDDEN: Final[int] = 32
N_SOLAR_COLUMNS: Final[int] = 2
"""Data-side columns of arm S, `GHI_cs` and `g_cs`, which follow the arm R inputs."""
AUX: dict[str, torch.Tensor] = {}
"""Per-row auxiliary squared error (`err`) and label mask (`ok`) of the last forward pass that
carried labels."""
LABELS: dict[str, bool] = {"allowed": False}


@contextmanager  # ty: ignore[deprecated]
def labels_allowed() -> Iterator[None]:
    """Allow rows with the trailing label column through `forward` (the training loop only)."""
    LABELS["allowed"] = True
    try:
        yield
    finally:
        LABELS["allowed"] = False


def softmin(*, u: torch.Tensor, k: torch.Tensor, tau: float = mine.SOFTMIN_TAU) -> torch.Tensor:
    """Return `-tau * log(exp(-u / tau) + exp(-k / tau))`, computed stably."""
    low = torch.minimum(u, k)
    return low - tau * torch.log(torch.exp(-(u - low) / tau) + torch.exp(-(k - low) / tau))


def load_factor_u(
    *,
    sw_standardised: torch.Tensor,
    ghi: torch.Tensor,
    gain: torch.Tensor,
    sw_mean: float,
    sw_std: float,
) -> torch.Tensor:
    """Return arm S's `u` from a row's standardised short-wave input and the two solar columns.

    The same formula as `e00753_columns.u_numpy`: the short-wave input is un-standardised, then
    `u = (SW / 1000) * (1 + k * (g_cs - 1))` with the sky index `k = clip(SW / GHI_cs, 0, 1)` where
    `GHI_cs` is at least the daylight floor, and 0 otherwise.

    Args:
        sw_standardised: The standardised, clipped `mean_shortwave` column of the rows.
        ghi: The clear-sky short-wave mean `GHI_cs` in W/m2.
        gain: The clear-sky tilt gain `g_cs`.
        sw_mean: The fold standardiser's mean of the short-wave column.
        sw_std: The fold standardiser's standard deviation of the short-wave column.

    Returns:
        `u` per row, in load-factor units.
    """
    sw = (sw_standardised * sw_std + sw_mean).clamp(min=0.0)
    day = ghi >= mine.DAYLIGHT_FLOOR_W_M2
    sky = torch.where(day, (sw / torch.where(day, ghi, torch.ones_like(ghi))).clamp(0.0, 1.0), 0.0)
    return sw / 1000.0 * (1.0 + sky * (gain - 1.0))


class SolarAuxLagMdn(aux.AuxLagMdn):
    """Arm R's network with an optional auxiliary PV_Live head or two optional solar columns."""

    def __init__(
        self,
        *,
        n_primaries: int,
        stage: str,
        n_knots: int,
        base_n_b1: int,
        variant: str = "plain",
        sw_col: int = 0,
        sw_mean: float = 0.0,
        sw_std: float = 1.0,
        zero_solar: bool = False,
    ) -> None:
        """Build arm R's network with `base_n_b1` extra weather columns, then the variant's parts.

        Args:
            n_primaries: The number of network primaries (2).
            stage: `pre` or `ft`.
            n_knots: The number of output-offset knots.
            base_n_b1: Arm R's width of the weather encoder's extra columns.
            variant: `plain` (arm R), `aux` (arms X and X0), or `solar` (arms S and S0).
            sw_col: The column of the standardised `mean_shortwave` input (variant `solar`).
            sw_mean: The standardiser's mean of that column.
            sw_std: The standardiser's standard deviation of that column.
            zero_solar: Force both solar columns to exact zero (arm S0).
        """
        super().__init__(
            n_primaries=n_primaries, stage=stage, n_knots=n_knots, n_b1=base_n_b1, kind="shared"
        )
        assert variant in VARIANTS, variant
        self.variant, self.zero_solar = variant, zero_solar
        self.base_n_b1 = base_n_b1
        self.n_inputs = mod.TAU + 1 + base_n_b1
        self.sw_col = sw_col
        self.sw_mean_value, self.sw_std_value = float(sw_mean), float(sw_std)
        self.register_buffer("sw_mean", torch.tensor(float(sw_mean)), persistent=False)
        self.register_buffer("sw_std", torch.tensor(float(sw_std)), persistent=False)
        if variant == "solar":
            first = cast(nn.Linear, self.weather[0])  # ty: ignore[not-subscriptable]
            zeros = torch.zeros(first.out_features, N_SOLAR_COLUMNS)
            first.weight = nn.Parameter(torch.cat([first.weight.data, zeros], dim=1))
            first.in_features += N_SOLAR_COLUMNS
            self.n_b1 = base_n_b1 + N_SOLAR_COLUMNS
            self.n_inputs += N_SOLAR_COLUMNS
            start = torch.log(torch.expm1(torch.tensor(mine.K_START)))
            self.r_g = nn.Parameter(start.repeat(n_primaries))
        if variant == "aux":
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(mine.AUX_HEAD_SEED)
                self.aux_pv = base.mlp(
                    n_in=2 * m.ENCODER_OUT + m.EMBEDDING,
                    hidden=AUX_HIDDEN,
                    layers=1,
                    n_out=1,
                    dropout=0.0,
                )

    def k_values(self) -> torch.Tensor:
        """Return each primary's clip level `softplus(r_g)` (arm S only)."""
        return nn.functional.softplus(self.r_g)

    def solar_inputs(self, *, x: torch.Tensor, primary: torch.Tensor) -> torch.Tensor:
        """Return arm S's two scaled columns, `[softmin(u, k_g), u]`, shape (rows, 2)."""
        if self.zero_solar:
            return torch.zeros(len(x), N_SOLAR_COLUMNS, dtype=x.dtype, device=x.device)
        ghi, gain = x[:, self.n_inputs - 2], x[:, self.n_inputs - 1]
        u = load_factor_u(
            sw_standardised=x[:, self.sw_col],
            ghi=ghi,
            gain=gain,
            sw_mean=self.sw_mean_value,
            sw_std=self.sw_std_value,
        )
        clipped = softmin(u=u, k=self.k_values()[primary])
        centre, width = mine.LOAD_FACTOR_SCALE
        return torch.stack([(clipped - centre) / width, (u - centre) / width], dim=1)

    def forward(self, x: torch.Tensor, primary: torch.Tensor | None = None) -> torch.Tensor:
        """Return the 9 raw outputs; with a label column (training only) also set `AUX`.

        Args:
            x: The input rows; with a label column (training only), the last column holds the label.
            primary: The index of each row's primary substation, for the embedding.

        Returns:
            The raw outputs, shape (rows, 9).

        Raises:
            ValueError: If a row has the label column outside `labels_allowed()`, or its width is
                not the network's input width.
        """
        assert primary is not None
        labels = None
        if x.shape[1] == self.n_inputs + 1 and self.variant == "aux":
            if not LABELS["allowed"]:
                msg = "a row with a label column reached forward outside the training loop"
                raise ValueError(msg)
            labels, x = x[:, -1], x[:, :-1]
        elif x.shape[1] != self.n_inputs:
            msg = f"input width {x.shape[1]}, expected {self.n_inputs} for variant {self.variant}"
            raise ValueError(msg)
        emb = self.embedding(primary)
        weather_in = [x[:, m.WEATHER_COLS], emb]
        if self.base_n_b1:
            weather_in.append(x[:, mod.b1_cols(n_b1=self.base_n_b1)])
        if self.variant == "solar":
            weather_in.append(self.solar_inputs(x=x, primary=primary))
        hw = nn.functional.gelu(self.weather(torch.cat(weather_in, dim=-1)))
        hd = nn.functional.gelu(self.datetime(torch.cat([x[:, m.DATETIME_COLS], emb], dim=-1)))
        hl = nn.functional.gelu(self.lag_embedding(x=x, primary=primary, emb=emb))
        if labels is not None:
            ok = labels > mine.LABEL_LIMIT
            guess = self.aux_pv(torch.cat([hw, hd, emb], dim=-1))[:, 0]
            error = 0.5 * (guess - torch.where(ok, labels, torch.zeros_like(labels))) ** 2
            AUX["err"], AUX["ok"] = error, ok
        core = torch.cat([hw, hd, hl, emb], dim=-1)
        if self.stage == "pre":
            out = self.mixer_pre(core)
        else:
            parts = [core, x[:, m.SPREAD_COLS], x[:, m.LEAD_COLS]]
            out = self.mixer_ft(torch.cat(parts, dim=-1))
        off = self.offset(x[:, mod.TAU], primary)
        k = m.COMPONENTS
        return torch.cat([out[:, :k], out[:, k : 2 * k] + off, out[:, 2 * k :]], dim=-1)
