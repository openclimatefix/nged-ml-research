# ruff: noqa: E501
"""Experiment 755: experiment 753's arm S network with a capacity ratio multiplied into its solar columns.

Run with `PYTHONPATH` holding the experiment folders (`source ml-experiments/00524*/env.sh`).

`CapSolarLagMdn` is `e00753_model.SolarAuxLagMdn` with `variant="solar"` and one more input column
per row, `r`, the ratio of a capacity path's value at the row's origin month to its value at the
fold's refit month. The row ends with three data-side columns: `GHI_cs` (at `n_inputs - 3`), `g_cs`
(at `n_inputs - 2`), and `r` (at `n_inputs - 1`). The network forms `u` and `softmin(u, k_g)` as
arm S does, then multiplies both by `r` before the fixed affine map, so the two columns equal arm S's
when `r` is 1. `r` has no weight of its own, so the module's state dictionary has the keys of arm
S's, and arm S's pre-trained state loads into it with the loader of experiment 574
(`load_pretrained_fresh`, which leaves only `mixer_ft.*` missing).
"""

from typing import Final

import e00753_common as k753  # ty: ignore[unresolved-import]
import e00753_model as m753  # ty: ignore[unresolved-import]
import torch  # ty: ignore[unresolved-import]

N_RATIO_COLUMNS: Final[int] = 1
"""Data-side columns added to arm S's two: the capacity ratio `r`."""
N_DATA_COLUMNS: Final[int] = m753.N_SOLAR_COLUMNS + N_RATIO_COLUMNS
"""The row's trailing columns: `GHI_cs`, `g_cs`, and `r`."""


def scaled_columns(
    *, u: torch.Tensor, k: torch.Tensor, ratio: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return the two solar columns `[r * softmin(u, k), r * u]` after the affine map `(v - 0.1) / 0.2`.

    Args:
        u: Arm S's solar load factor per row.
        k: The row's primary's clip level `k_g`.
        ratio: The capacity ratio `r` per row.

    Returns:
        The clipped column and the unclipped column, each of shape (rows,).
    """
    centre, width = k753.LOAD_FACTOR_SCALE
    clipped = ratio * m753.softmin(u=u, k=k)
    return (clipped - centre) / width, (ratio * u - centre) / width


class CapSolarLagMdn(m753.SolarAuxLagMdn):
    """Arm S's network whose two solar columns are multiplied by a per-row capacity ratio."""

    def __init__(self, **kwargs: object) -> None:
        """Build arm S's network (variant `solar`), then widen the expected row by `r`.

        Args:
            **kwargs: The arguments of `SolarAuxLagMdn`; `variant` must be `solar`.

        Raises:
            ValueError: If the variant is not `solar`.
        """
        super().__init__(**kwargs)  # ty: ignore[invalid-argument-type]
        if self.variant != "solar":
            msg = "the capacity ratio is defined for the solar variant only"
            raise ValueError(msg)
        self.n_inputs += N_RATIO_COLUMNS

    def solar_inputs(self, *, x: torch.Tensor, primary: torch.Tensor) -> torch.Tensor:
        """Return `[r * softmin(u, k_g), r * u]` after the affine map, shape (rows, 2)."""
        if self.zero_solar:
            return torch.zeros(len(x), m753.N_SOLAR_COLUMNS, dtype=x.dtype, device=x.device)
        ghi, gain, ratio = x[:, self.n_inputs - 3], x[:, self.n_inputs - 2], x[:, self.n_inputs - 1]
        u = m753.load_factor_u(
            sw_standardised=x[:, self.sw_col],
            ghi=ghi,
            gain=gain,
            sw_mean=self.sw_mean_value,
            sw_std=self.sw_std_value,
        )
        clipped, plain = scaled_columns(u=u, k=self.k_values()[primary], ratio=ratio)
        return torch.stack([clipped, plain], dim=1)
