"""Experiment 763: experiment 740's arm R network with the solar capacity as an input (arm Ca).

Run with `PYTHONPATH` holding the experiment folders (`source ml-experiments/00524*/env.sh`).

`CapacityLagMdn` is `e00591_model.AuxLagMdn` (experiment 740's network, built by
`e00669_fit.new_model`) plus one standardised number per row, `z`, the capacity behind the row's
grid supply point (arm Ca) or its time-line placebo (arm Ta). The network adds `z` times a vector
to the first layer's output of three parts:

- `cap_weather`: a vector of the weather encoder's hidden width, added to the output of
  `weather[0]` (the first linear layer);
- `cap_datetime`: the same for the date-time encoder;
- `cap_mixer`: a vector of the mixer's hidden width, added to the output of `mixer_ft[0]`.

The three vectors are top-level members of the network, not part of the encoders, because stages 2
and 3 freeze the weather and date-time encoders (`e00574_fit.train`), and a widened first layer
inside a frozen encoder would keep its capacity weights at zero. The vectors start at zero, so the
network at the start of stage 2 outputs exactly what arm R's network outputs, whatever `z` is. The
lag encoder reads the same added term at each lag's own time, with the row's own `z`
(`_expected`), because the capacity is held at its origin value over the horizon.

`z` sits in its own column at `TAU + 1 + n_b1` (after arm R's B1 columns), and the label columns of
experiment 591's auxiliary loss start one column later, at `label_col = TAU + 2 + n_b1`. The parent
network is built with arm R's `n_b1`, so every weight of stage 1 loads strictly. An uncounted extra
column would put `x.shape[1] == label_col + 2` out of step and silently disable the auxiliary loss.

Modes (`cap_mode`):

- `input` (arms Ca and Ta): the three vectors are trainable parameters, which fall into the
  optimiser's `normal` group at `SPEC.lr` with weight decay 1e-3 (`e00574_fit.train` puts every
  parameter that is neither the fresh mixer nor a frozen encoder in that group);
- `zero` (arm Ca0, the known-answer gate): the three vectors are buffers of exact zero, not
  parameters, because `e00574_fit.train` ends with `requires_grad_(True)` on every parameter and a
  parameter would be trained after all. Buffers are in the state dictionary, so a saved network
  loads strictly, and an optimiser never sees them;
- `solar` (arm Cb) and `solar_zero` (its known-answer gate): the three vectors are absent, and the
  dedicated column holds arm Cb's raw capacity ratio `r(o) = c_s(o) / c_s(cut-off)` (not
  standardised) instead of `z`. The network adds `Delta = r * max(cos_zenith, 0) * h(.)` to the
  three component means, where the knot offset is added. `h` (`solar_h`) is a one-hidden-layer
  GELU network of width 16 without dropout, reading the standardised `mean_shortwave`, the
  standardised `std_shortwave`, `cos_zenith`, and the substation embedding. It is built last,
  from an explicit `torch.Generator` seeded with `SOLAR_H_SEED`, so no draw from the global random
  stream moves and every other weight draws what arm R draws, and its output
  layer starts at zero, so arm Cb starts equal to arm R. `h` is top level, so it trains in stages
  2 and 3 and falls in the optimiser's `normal` group. In `solar_zero`, every weight of `h` is a
  buffer, so `h` stays exactly zero (the output layer is zero), as arm Ca0's vectors do.
"""

from typing import Final

import e00397_models as base  # ty: ignore[import-not-found]
import e00559_model as m  # ty: ignore[import-not-found]
import e00560_model as m560  # ty: ignore[import-not-found]
import e00574_model as mod  # ty: ignore[import-not-found]
import e00591_model as aux  # ty: ignore[import-not-found]
import e00763_common as common
import torch  # ty: ignore[import-not-found]
from torch import nn  # ty: ignore[import-not-found]

MODES: Final[tuple[str, ...]] = ("input", "zero", "solar", "solar_zero")
SOLAR_MODES: Final[tuple[str, ...]] = ("solar", "solar_zero")
SOLAR_H_HIDDEN: Final[int] = 16
"""The hidden width of arm Cb's network `h`."""
SOLAR_H_SEED: Final[int] = 763
"""The seed of the explicit generator that initialises `h`; the global random stream is not used."""
SW_COL: Final[int] = m.WEATHER_COLS.start
"""The column of the standardised `mean_shortwave` (column 0 of arm R's row)."""
SW_STD_COL: Final[int] = m.SPREAD_COLS.start
"""The column of the standardised `std_shortwave` (column 7)."""
COS_ZENITH_COL: Final[int] = m.DATETIME_COLS.start
"""The column of `cos_zenith`, which is not standardised (column 14)."""
CAP_NAMES: Final[tuple[str, ...]] = common.CAP_NAMES
N_Z_COLUMNS: Final[int] = 1
"""Data columns this network adds to arm R's row: `z`."""
ALLOWED_MISSING_PREFIXES: Final[tuple[str, ...]] = ("mixer_ft.", "cap_", "solar_h.")
ALLOWED_MISSING_NAMES: Final[frozenset[str]] = frozenset({"knots_old", "knot_new"})


class CapacityLagMdn(aux.AuxLagMdn):
    """Arm R's network with `z` times three zero-initialised vectors added to first layers."""

    def __init__(
        self, *, n_primaries: int, stage: str, n_knots: int, n_b1: int, cap_mode: str = "input"
    ) -> None:
        """Build arm R's network first (same modules, same random draws), then the vectors.

        Args:
            n_primaries: The number of network primaries (2).
            stage: Must be `ft`, the only stage of experiment 763.
            n_knots: The number of output-offset knots.
            n_b1: Arm R's number of extra weather columns (the width stage 1 was trained with).
            cap_mode: `input` (trainable vectors) or `zero` (buffers of exact zero).

        Raises:
            ValueError: If the mode or the stage is unknown, or `n_b1` is zero.
        """
        super().__init__(
            n_primaries=n_primaries, stage=stage, n_knots=n_knots, n_b1=n_b1, kind="shared"
        )
        if cap_mode not in MODES:
            msg = f"cap_mode is one of {MODES}, not {cap_mode!r}"
            raise ValueError(msg)
        if stage != "ft" or not n_b1:
            msg = "experiment 763 builds the fine-tuning network with arm R's B1 columns"
            raise ValueError(msg)
        self.cap_mode = cap_mode
        self.z_col = mod.TAU + 1 + n_b1
        self.label_col = self.z_col + N_Z_COLUMNS
        widths = {
            "cap_weather": self.weather[0].out_features,  # ty: ignore[not-subscriptable,missing-attribute]
            "cap_datetime": self.datetime[0].out_features,  # ty: ignore[not-subscriptable,missing-attribute]
            "cap_mixer": self.mixer_ft[0].out_features,  # ty: ignore[not-subscriptable,missing-attribute]
        }
        vector_names: tuple[str, ...] = () if cap_mode in SOLAR_MODES else CAP_NAMES
        for name in vector_names:
            zeros = torch.zeros(int(widths[name]))  # ty: ignore[invalid-argument-type]
            if cap_mode == "input":
                self.register_parameter(name, nn.Parameter(zeros))
            else:
                self.register_buffer(name, zeros)
        if cap_mode in SOLAR_MODES:
            self._build_solar_h(pin_zero=cap_mode == "solar_zero")

    def _build_solar_h(self, *, pin_zero: bool) -> None:
        """Build arm Cb's network `h` last, with a zero output layer.

        Args:
            pin_zero: Whether every weight of `h` becomes a buffer (arm Cb's known-answer gate).
        """
        with torch.device("meta"):
            solar_h = base.mlp(
                n_in=3 + m.EMBEDDING, hidden=SOLAR_H_HIDDEN, layers=1, n_out=1, dropout=0.0
            )
        solar_h.to_empty(device="cpu")
        generator = torch.Generator().manual_seed(SOLAR_H_SEED)
        for layer in solar_h:
            if isinstance(layer, nn.Linear):
                bound = 1.0 / layer.in_features**0.5  # PyTorch's default Linear initialisation
                layer.weight.data.uniform_(-bound, bound, generator=generator)
                layer.bias.data.uniform_(-bound, bound, generator=generator)
        self.solar_h = solar_h
        last = self.solar_h[-1]
        nn.init.zeros_(last.weight)  # ty: ignore[invalid-argument-type]
        nn.init.zeros_(last.bias)  # ty: ignore[invalid-argument-type]
        if pin_zero:
            for layer in self.solar_h:
                for name in [n for n, _ in layer.named_parameters(recurse=False)]:
                    value = getattr(layer, name).data
                    del layer._parameters[name]
                    layer.register_buffer(name, value)

    def solar_delta(self, *, x: torch.Tensor, emb: torch.Tensor) -> torch.Tensor:
        """Return arm Cb's `Delta = r * max(cos_zenith, 0) * h(.)`, shape (rows,).

        Args:
            x: The rows, with the raw ratio `r` in the column `z_col`.
            emb: The substation embedding of each row.

        Returns:
            The solar correction of each row.
        """
        inputs = torch.cat([x[:, [SW_COL, SW_STD_COL, COS_ZENITH_COL]], emb], dim=-1)
        cos = x[:, COS_ZENITH_COL].clamp(min=0.0)
        return x[:, self.z_col] * cos * self.solar_h(inputs)[:, 0]

    @staticmethod
    def _with_capacity(
        *, part: nn.Sequential, inputs: torch.Tensor, z: torch.Tensor, vector: torch.Tensor | None
    ) -> torch.Tensor:
        """Return `part(inputs)` with `z * vector` added to the output of its first layer.

        With no vector (arms Cb and Tb), `part(inputs)` is returned unchanged.
        """
        hidden = part[0](inputs)
        if vector is not None:
            hidden = hidden + z[:, None] * vector
        return part[1:](hidden)

    def _vector(self, *, name: str) -> torch.Tensor | None:
        """Return the named capacity vector, or None for the solar modes."""
        return None if self.cap_mode in SOLAR_MODES else getattr(self, name)

    def _expected(
        self, *, x: torch.Tensor, primary: torch.Tensor, emb: torch.Tensor
    ) -> list[tuple[torch.Tensor, torch.Tensor]]:
        """Return (weather, date-time) embeddings at each lag's own time, with the row's own `z`.

        This is experiment 574's `PartDMdn._expected` (B1 slots read 0 at a lag's own time) with
        the capacity term added to the first layers of both encoders. At `z == 0`, or with the
        vectors at zero, it returns what experiment 574's method returns.
        """
        assert self.table is not None, "attach the expected-input table first"
        z = x[:, self.z_col]
        out = []
        for j in range(2):
            idx = x[:, 43 + j].long()
            row = self.table[primary, idx.clamp(min=0)].float()
            row = torch.where((idx >= 0)[:, None], row, torch.zeros_like(row))
            pad = torch.zeros(len(row), self.n_b1, device=row.device)
            hw = nn.functional.gelu(
                self._with_capacity(
                    part=self.weather,  # ty: ignore[invalid-argument-type]
                    inputs=torch.cat([row[:, :7], emb, pad], dim=-1),
                    z=z,
                    vector=self._vector(name="cap_weather"),
                )
            )
            hd = nn.functional.gelu(
                self._with_capacity(
                    part=self.datetime,  # ty: ignore[invalid-argument-type]
                    inputs=torch.cat([row[:, 7:], emb], dim=-1),
                    z=z,
                    vector=self._vector(name="cap_datetime"),
                )
            )
            out.append((hw, hd))
        return out

    def forward(self, x: torch.Tensor, primary: torch.Tensor | None = None) -> torch.Tensor:
        """Return the 9 raw outputs; in training mode with label columns also set `STASH['aux']`.

        Args:
            x: The rows: the columns of arm R's row, then `z`; in training with labels, the two
                depth-label columns of experiment 591 follow `z`.
            primary: The network primary of each row.

        Returns:
            The 9 raw outputs (log-weights, means, and scales of 3 components).

        Raises:
            ValueError: If a row's width is neither `label_col` nor `label_col + 2`.
        """
        assert primary is not None
        labels = None
        if x.shape[1] == self.label_col + 2:
            labels, x = x[:, self.label_col :], x[:, : self.label_col]
        if x.shape[1] != self.label_col:
            msg = f"input width {x.shape[1]}, expected {self.label_col} (plus 2 label columns)"
            raise ValueError(msg)
        z = x[:, self.z_col]
        emb = self.embedding(primary)
        weather_in = [x[:, m.WEATHER_COLS], emb, x[:, mod.b1_cols(n_b1=self.n_b1)]]
        hw = nn.functional.gelu(
            self._with_capacity(
                part=self.weather,  # ty: ignore[invalid-argument-type]
                inputs=torch.cat(weather_in, dim=-1),
                z=z,
                vector=self._vector(name="cap_weather"),
            )
        )
        hd = nn.functional.gelu(
            self._with_capacity(
                part=self.datetime,  # ty: ignore[invalid-argument-type]
                inputs=torch.cat([x[:, m.DATETIME_COLS], emb], dim=-1),
                z=z,
                vector=self._vector(name="cap_datetime"),
            )
        )
        hl = nn.functional.gelu(self.lag_embedding(x=x, primary=primary, emb=emb))
        if labels is not None and self.training:
            aux_out = self.aux_from(hl=hl)
            ok = torch.isfinite(labels)
            err = torch.where(
                ok, (aux_out - torch.nan_to_num(labels)) ** 2, torch.zeros_like(aux_out)
            )
            aux.STASH["aux"] = err.sum(dim=1) / 2.0
        core = torch.cat([hw, hd, hl, emb], dim=-1)
        parts = torch.cat([core, x[:, m.SPREAD_COLS], x[:, m.LEAD_COLS]], dim=-1)
        out = self._with_capacity(
            part=self.mixer_ft,  # ty: ignore[invalid-argument-type]
            inputs=parts,
            z=z,
            vector=self._vector(name="cap_mixer"),
        )
        off = self.offset(x[:, mod.TAU], primary)
        k = m.COMPONENTS
        means = out[:, k : 2 * k] + off
        if self.cap_mode in SOLAR_MODES:
            means = means + self.solar_delta(x=x, emb=emb)[:, None]
        return torch.cat([out[:, :k], means, out[:, 2 * k :]], dim=-1)


# --- the vectors ---------------------------------------------------------------------------------


def cap_tensors(*, model: nn.Module) -> dict[str, torch.Tensor]:
    """Return the three capacity vectors of a network, by name."""
    return {name: getattr(model, name) for name in CAP_NAMES if hasattr(model, name)}


def cap_norms(*, model: nn.Module) -> dict[str, float]:
    """Return the Euclidean norm of each capacity vector."""
    return {name: float(v.detach().double().norm()) for name, v in cap_tensors(model=model).items()}


def assert_cap_zero(*, model: nn.Module) -> None:
    """Raise unless every capacity vector is exactly zero (arm Ca0 after each stage).

    Args:
        model: The network to check.

    Raises:
        AssertionError: If a vector holds a non-zero element, or the network is not in `zero`
            mode, whose vectors are buffers and not parameters.
    """
    assert model.cap_mode == "zero", "only arm Ca0's network must stay at zero"  # ty: ignore[missing-attribute]
    parameters = {name for name, _ in model.named_parameters()}
    assert not parameters & set(CAP_NAMES), "a capacity vector of arm Ca0 is a parameter"
    for name, vector in cap_tensors(model=model).items():
        assert bool((vector == 0).all()), f"{name} of arm Ca0 is not exactly zero"


def assert_solar_zero(*, model: nn.Module) -> None:
    """Raise unless arm Cb's `h` is pinned: no parameter in `solar_h`, exact-zero output layer.

    Args:
        model: The network to check.

    Raises:
        AssertionError: If the network is not in `solar_zero` mode, a weight of `h` is a
            parameter, or the output layer of `h` holds a non-zero element.
    """
    assert model.cap_mode == "solar_zero", "only arm Cb's known-answer network must stay at zero"  # ty: ignore[missing-attribute]
    assert not [n for n, _ in model.named_parameters() if n.startswith("solar_h.")], (
        "a weight of arm Cb's h is a parameter"
    )
    last = model.solar_h[-1]  # ty: ignore[not-subscriptable]
    assert bool((last.weight == 0).all()), "the output weights of h are not zero"  # ty: ignore[missing-attribute, missing-union-attribute]
    assert bool((last.bias == 0).all()), "the output bias of h is not zero"  # ty: ignore[missing-attribute, missing-union-attribute]


def training_groups(
    *, model: nn.Module, frozen: bool, fresh: bool
) -> list[list[torch.nn.Parameter]]:
    """Return the optimiser's parameter groups as `e00574_fit.train` builds them.

    The first group (`normal`) holds every parameter that is neither the fresh mixer's (when a
    fresh learning rate is given) nor a frozen encoder's. The second holds the fresh mixer's. This
    mirrors lines 250 to 268 of `e00574_fit.py`; the fit script also records the groups the real
    optimiser receives.

    Args:
        model: The network.
        frozen: Whether the weather and date-time encoders are frozen.
        fresh: Whether `mixer_ft` trains at the separate fresh learning rate.

    Returns:
        The groups, as lists of parameters.
    """
    encoder_ids = {id(q) for part in (model.weather, model.datetime) for q in part.parameters()}  # ty: ignore[missing-attribute, missing-union-attribute]
    fresh_params = list(model.mixer_ft.parameters()) if fresh else []  # ty: ignore[missing-attribute, missing-union-attribute]
    fresh_ids = {id(q) for q in fresh_params}
    normal = [
        q
        for q in model.parameters()
        if id(q) not in fresh_ids and not (frozen and id(q) in encoder_ids)
    ]
    return [normal, fresh_params] if fresh_params else [normal]


# --- loading stage 1 -----------------------------------------------------------------------------


def load_stage1_into_ft(*, model: CapacityLagMdn, state: dict[str, torch.Tensor]) -> None:
    """Load a stage-1 (`pre`) state dictionary into the fine-tuning network.

    This is `e00572_model.load_lag_pre_into_ft` with the three capacity vectors added to the keys
    that may be missing. Every other key of stage 1 loads strictly, so the parent network has arm
    R's shapes; `mixer_ft` stays as built and the monthly knots are copied.

    Args:
        model: The network, at stage `ft`.
        state: Experiment 750's stored stage 1 state dictionary.

    Raises:
        AssertionError: If a key other than `mixer_ft.*`, `cap_*`, `knots_old`, and `knot_new` is
            missing, or a key is unexpected.
    """
    assert model.stage == "ft"
    knots = state["knots"]
    rest = {a: v for a, v in state.items() if a != "knots" and not a.startswith("mixer_ft.")}
    missing = model.load_state_dict(rest, strict=False)
    assert all(
        a.startswith(ALLOWED_MISSING_PREFIXES) or a in ALLOWED_MISSING_NAMES
        for a in missing.missing_keys
    ), missing
    assert not missing.unexpected_keys, missing
    with torch.no_grad():
        model.knots_old.copy_(knots[:, :-1])  # ty: ignore[not-callable]
        model.knot_new.copy_(knots[:, -1])


def load_pretrained_fresh(*, e: object, model: nn.Module, path: object) -> None:
    """Load a stage-1 state into the network, then give `mixer_ft` experiment 574's fresh init.

    This replaces `e00574_fit.load_pretrained_fresh` for the lag-offset recipe: the loader there
    refuses the capacity vectors as missing keys. The mixer is not widened, so
    `e.fresh_mixer` draws exactly the weights arm R draws, which keeps the arms paired.

    Args:
        e: Experiment 574's fit module (for `fresh_mixer`).
        model: The network.
        path: The stage 1 state file.
    """
    raw = torch.load(path, map_location="cpu")  # ty: ignore[invalid-argument-type]
    load_stage1_into_ft(model=model, state=raw)  # ty: ignore[invalid-argument-type]
    e.fresh_mixer(model=model)  # ty: ignore[missing-attribute]


def depth_labels_width(*, n_b1: int) -> int:
    """Return the row width with the two label columns, `TAU + 2 + n_b1 + 2`."""
    return mod.TAU + 1 + n_b1 + N_Z_COLUMNS + 2


assert m560.N_INPUTS == 45
