# ruff: noqa: E501
"""Experiment 752: the step-5 network with 16 extra inputs to the weather encoder.

README. `ThLagMdn` is a subclass of experiment 591's `AuxLagMdn` (the network of arm 9a, kind
`shared`, no detector, which is also experiment 677's step-5 network). It relies on experiment 591
(`e00591_model`), 574 (`e00574_model`: `TAU`, `b1_cols`), 559 (`e00559_model`: the column slices and
widths), and 397 (`e00397_models`: `mlp`). PYTHONPATH: source `ml-experiments/00524*/env.sh` from the
worktree root.

- **n_new = 0 is experiment 677's network.** `make_network` returns `AuxLagMdn` itself, so the
  control R1 has the same state-dict keys, shapes, and outputs as experiment 677's step-5 network.
- **n_new = 16 widens the weather encoder's first layer from `7 + 8 + 14` to `7 + 8 + 14 + 16` inputs.**
  The encoder reads the 7 weather columns, the Primary embedding, the 14 B1 columns, then the 16 TH
  columns. In a row, the 16 columns are input index 60 to 75, directly after the 14 B1 columns that
  end at index 59, so `n_b1` becomes 30 and the slice `b1_cols(n_b1=30)` holds B1 and TH together.
  The lag path pads the encoder's B1 slots with zeros at a lag's own time, and `n_b1 = 30` pads the
  16 new slots with zeros too (the standardised mean), as the plan states.
- **Paired initialisation.** The widened first layer copies the layer that `AuxLagMdn` drew (every
  other weight and bias too) and draws only the 16 new columns' weights, from a separate generator
  seeded with `EXTRA_COLUMN_SEED` (752), uniform in plus or minus 1 over the square root of the new
  fan-in (PyTorch's default for a linear layer). TH and THP therefore share the new weights, and
  every original weight equals R1's for the same seed. Building the widened layer consumes the global
  random stream, so the stream differs from R1's after construction; `e00574_fit.train` reseeds with
  `torch.manual_seed(seed)`, so the data order and the dropout masks stay paired across arms.
"""

import math
from typing import Final

import e00397_models as base  # ty: ignore[import-not-found]
import e00559_model as m  # ty: ignore[import-not-found]
import e00574_model as mod  # ty: ignore[import-not-found]
import e00591_model as aux  # ty: ignore[import-not-found]
import torch  # ty: ignore[import-not-found]

N_NEW: Final = 16
"""The number of columns the weather encoder gains."""
EXTRA_COLUMN_SEED: Final = 752
"""Seed of the generator that draws the new columns' first-layer weights."""


class ThLagMdn(aux.AuxLagMdn):
    """Experiment 591's shared-lag-encoder network whose weather encoder takes 16 more inputs."""

    def __init__(self, *, n_primaries: int, stage: str, n_knots: int, n_b1: int) -> None:
        """Build the network with `n_b1` B1 columns, then widen the weather encoder by 16 inputs.

        Args:
            n_primaries: Number of Primaries.
            stage: `pre` or `ft`.
            n_knots: Number of output-offset knots.
            n_b1: Number of B1 columns of the base network (14).
        """
        super().__init__(
            n_primaries=n_primaries,
            stage=stage,
            n_knots=n_knots,
            n_b1=n_b1,
            kind="shared",
            detector=False,
        )
        self._widen_weather(n_b1=n_b1)

    def _widen_weather(self, *, n_b1: int) -> None:
        """Replace the weather encoder by one with 16 more inputs after the B1 columns, keeping the old weights."""
        old = self.weather
        wide = base.mlp(
            n_in=7 + m.EMBEDDING + n_b1 + N_NEW, hidden=m.ENCODER_HIDDEN, layers=1,
            n_out=m.ENCODER_OUT, dropout=m.DROPOUT,
        )  # fmt: skip
        state = old.state_dict()
        w_old = state["0.weight"]
        assert w_old.shape[1] == 7 + m.EMBEDDING + n_b1, w_old.shape
        generator = torch.Generator().manual_seed(EXTRA_COLUMN_SEED)
        bound = 1.0 / math.sqrt(w_old.shape[1] + N_NEW)
        fresh = (torch.rand(w_old.shape[0], N_NEW, generator=generator) * 2.0 - 1.0) * bound
        state["0.weight"] = torch.cat([w_old, fresh], dim=1).contiguous()
        wide.load_state_dict(state)
        self.weather = wide
        self.n_b1 = n_b1 + N_NEW
        self.label_col = mod.TAU + 1 + self.n_b1
        self.new_cols = slice(mod.TAU + 1 + n_b1, mod.TAU + 1 + n_b1 + N_NEW)


def make_network(
    *, n_primaries: int, stage: str, n_knots: int, n_b1: int, n_new: int
) -> torch.nn.Module:
    """Return the network of an arm: experiment 677's (`n_new` 0) or the one with the 16 TH columns.

    Args:
        n_primaries: Number of Primaries.
        stage: `pre` or `ft`.
        n_knots: Number of output-offset knots.
        n_b1: Number of B1 columns of experiment 677's network (14).
        n_new: 0 or 16.

    Returns:
        The network.
    """
    assert n_new in {0, N_NEW}, n_new
    if not n_new:
        return aux.AuxLagMdn(
            n_primaries=n_primaries,
            stage=stage,
            n_knots=n_knots,
            n_b1=n_b1,
            kind="shared",
            detector=False,
        )
    return ThLagMdn(n_primaries=n_primaries, stage=stage, n_knots=n_knots, n_b1=n_b1)


def weather_sha(*, model: torch.nn.Module) -> str:
    """Return the sha256 of the whole state of the weather encoder, by parameter name."""
    import hashlib

    import numpy as np

    digest = hashlib.sha256()
    for name, value in sorted(model.weather.state_dict().items()):  # ty: ignore[missing-attribute, missing-union-attribute]
        digest.update(name.encode())
        digest.update(np.ascontiguousarray(value.detach().cpu().numpy()).tobytes())
    return digest.hexdigest()
