"""Experiment 756: `GspMsaNet`, the axial-attention network at the 2 grid supply points, per arm.

The class subclasses experiment 716's `PvNet`, which subclasses experiment 713's `MsaNet`, so every
module name of experiment 713 is kept and a state dictionary of M0 loads into the other arms with
only the new keys missing. Every new path starts at exactly zero, so an M2 or M3 network loaded
from an M0 state gives M0's output bit for bit until training moves the new weights.

- M0 and M1 build no new module. M1 differs in training only.
- M2 builds `level_tok`, a linear map from `[Δ, flag]` (2 numbers) to the 64-wide token, added to
  every target-row token, and `delta_head_in`, a map from the same 2 numbers to the head's first
  layer. Both start at zero.
- M3 builds experiment 716's history path (arm `H`) fed with `[p·ok, ok]`, where `p` is PV_Live's
  generation over capacity and `ok` says that the token is at least 48 hours old at the origin.

`import e00756_patch` first: it sets the number of series to 2 before any module is built.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Final

import e00713_model as mdl  # ty: ignore[import-not-found]
import e00716_model as m716  # ty: ignore[import-not-found]
import e00756_patch  # noqa: F401  (sets N_PRIMARIES to 2 before the network classes are used)
import torch  # ty: ignore[import-not-found]
from torch import nn  # ty: ignore[import-not-found]
from torch.nn import functional  # ty: ignore[import-not-found]

NEW_KEYS_PREFIXES: Final[tuple[str, ...]] = ("level_tok.", "delta_head_in.", "pv_")
"""The state keys that an M0 state does not hold."""
CALIBRATION_BATCHES: Final[int] = 8
"""`calibrate_scale` runs once on this many training batches of stage 2 (M3)."""


@dataclass
class GspInputs(m716.PvInputs):
    """Experiment 716's batch plus M2's `[Δ, flag]` (B, 2); the PV fields are zero where unused."""

    delta: torch.Tensor

    def to(self, device: str | torch.device) -> GspInputs:  # ty: ignore[incompatible-method-override]
        """Return the batch on `device`."""
        return GspInputs(**{k: v.to(device) for k, v in self.__dict__.items()})

    def with_power(self, *, power: torch.Tensor, visible: torch.Tensor) -> GspInputs:  # ty: ignore[incompatible-method-override]
        """Return the batch with another history power and visibility."""
        return replace(self, hist_power=power, hist_visible=visible)

    def with_pv(self, **kwargs: torch.Tensor | None) -> GspInputs:  # ty: ignore[incompatible-method-override]
        """Return the batch with some of the PV tensors replaced."""
        return replace(self, **{k: v for k, v in kwargs.items() if v is not None})


def zero_pv_fields(*, like: mdl.MsaInputs) -> dict[str, torch.Tensor]:
    """Return the PV tensors of a batch that carries no PV_Live (all zero, nothing visible)."""
    b = len(like.primary)
    device = like.hist_power.device
    return {
        "hist_pv": torch.zeros(b, mdl.N_HISTORY, mdl.N_COLS, device=device),
        "hist_pv_ok": torch.zeros(b, mdl.N_HISTORY, mdl.N_COLS, dtype=torch.bool, device=device),
        "top_pv": torch.zeros(b, mdl.N_COLS, 2, device=device),
        "top_pv_ok": torch.zeros(b, mdl.N_COLS, dtype=torch.bool, device=device),
    }


class GspMsaNet(m716.PvNet):
    """The axial-attention network at 2 series, with an arm switch (M0, M1, M2, or M3)."""

    def __init__(self, *, arm: str, seed: int = 0) -> None:
        """Build the network of `arm`; the new modules are built last and start at zero.

        Args:
            arm: `M0`, `M1`, `M2`, or `M3`.
            seed: Seeds experiment 716's history modules (M3 only).
        """
        if arm not in {"M0", "M1", "M2", "M3"}:
            msg = f"unknown arm {arm}"
            raise ValueError(msg)
        super().__init__(arm="H" if arm == "M3" else "Z", seed=seed)
        self.gsp_arm = arm
        self.level_tok: nn.Linear | None = None
        self.delta_head_in: nn.Linear | None = None
        self._delta: torch.Tensor | None = None
        if arm == "M2":
            self.level_tok = nn.Linear(2, mdl.WIDTH)
            nn.init.zeros_(self.level_tok.weight)
            nn.init.zeros_(self.level_tok.bias)
            hidden = self.head[0].out_features
            self.delta_head_in = nn.Linear(2, hidden, bias=False)
            nn.init.zeros_(self.delta_head_in.weight)

    # ------------------------------------------------------------------ state

    def new_parameter_count(self) -> int:
        """Return the number of parameters that an M0 network does not have."""
        return sum(p.numel() for n, p in self.named_parameters() if n.startswith(NEW_KEYS_PREFIXES))

    def load_encoders_from_arm_r(self, *, path: Path, map_location: str = "cpu") -> None:
        """Load arm R's pre-trained `weather.*`, `datetime.*`, and `embedding.*` into the encoders.

        Arm R's pre-training file holds the same three encoder modules under the same names (the
        production network was built from experiment 574's module), so the keys map one to one.
        Every encoder tensor must load, and every loaded tensor must have the shape of the
        network's own.

        Args:
            path: The file `pretrained_K_LG35_B1/<fold>_s<seed>.pt` of experiment 750.
            map_location: The device to load onto.
        """
        state = torch.load(path, map_location=map_location)
        wanted = {k: v for k, v in state.items() if k.startswith(mdl.ENCODER_PREFIXES)}
        mine = {k: v for k, v in self.state_dict().items() if k.startswith(mdl.ENCODER_PREFIXES)}
        if set(wanted) != set(mine):
            msg = f"encoder keys differ: {sorted(set(wanted) ^ set(mine))}"
            raise KeyError(msg)
        for key, value in wanted.items():
            if value.shape != mine[key].shape:
                msg = f"{key}: file {tuple(value.shape)}, network {tuple(mine[key].shape)}"
                raise ValueError(msg)
        result = self.load_state_dict(wanted, strict=False)
        if result.unexpected_keys or any(k in mine for k in result.missing_keys):
            msg = f"encoders not fully loaded: {result}"
            raise KeyError(msg)

    def load_stage(self, *, state: dict[str, torch.Tensor]) -> None:
        """Load a stage state of M0: only the new keys of this arm may be missing."""
        result = self.load_state_dict(state, strict=False)
        missing = [k for k in result.missing_keys if not k.startswith(NEW_KEYS_PREFIXES)]
        if result.unexpected_keys or missing:
            msg = f"state mismatch: unexpected {result.unexpected_keys}, missing {missing}"
            raise KeyError(msg)

    # ------------------------------------------------------------------ forward

    def _tokens(self, inp: m716.PvInputs) -> tuple[torch.Tensor, torch.Tensor]:  # ty: ignore[incompatible-method-override]
        """Return 716's tokens with M2's level token added to the target row."""
        x, row_exists = super()._tokens(inp)
        if self.level_tok is not None:
            assert self._delta is not None
            level = self.level_tok(self._delta)
            x = torch.cat([x[:, :1] + level[:, None, None, :], x[:, 1:]], dim=1)
        return x, row_exists

    def _mixture_out(
        self,
        *,
        h0: torch.Tensor,
        base: torch.Tensor,
        spread: torch.Tensor,
        no_history: torch.Tensor,
        lead_day: torch.Tensor,
    ) -> torch.Tensor:
        """Return 713's mixture outputs with M2's `[Δ, flag]` added to the head's first layer."""
        if self.delta_head_in is None:
            return super()._mixture_out(
                h0=h0, base=base, spread=spread, no_history=no_history, lead_day=lead_day
            )
        assert self._delta is not None
        lead = functional.one_hot(lead_day, mdl.N_LEAD_DAYS).to(h0.dtype)[:, None, :]
        x = torch.cat(
            [
                h0,
                base[..., None],
                spread[..., None],
                no_history[..., None],
                lead.expand(-1, mdl.N_COLS, -1),
            ],
            dim=-1,
        )
        hidden = self.head[0](x) + self.delta_head_in(self._delta)[:, None, :]
        out = self.head[1:](hidden)
        k = mdl.m559.COMPONENTS
        return torch.cat(
            [out[..., :k], out[..., k : 2 * k] + base[..., None], out[..., 2 * k :]], dim=-1
        )

    def forward(self, inp: GspInputs, *, return_attention: bool = False) -> mdl.MsaOutput:  # ty: ignore[incompatible-method-override]
        """Return the raw mixture outputs of the 48 target tokens of each sample."""
        self._delta = inp.delta if self.gsp_arm == "M2" else None
        try:
            return super().forward(inp, return_attention=return_attention)
        finally:
            self._delta = None

    def calibrate_pv(self, *, batches: list[GspInputs]) -> dict[str, float]:
        """Set experiment 716's stored divisor of the history path from `batches` (M3 only)."""
        return self.calibrate_scale(batches=batches)  # ty: ignore[invalid-argument-type]
