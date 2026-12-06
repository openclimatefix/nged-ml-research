"""Experiment 770: `GspMsaNet`, the axial-attention network at the 2 grid supply points, per arm.

All six arms build experiment 713's `MsaNet` with no new module: they differ only in the training
batches (the step arms), in the visible power (M0f), and in the samples (M0g). The class adds the
arm's name, the load of arm R's pre-trained encoders, and a strict load of a stage state.

`import e00770_patch` first: it sets the number of series to 2 before any module is built.
"""

from pathlib import Path

import e00713_model as mdl  # ty: ignore[unresolved-import]
import e00770_common as mine
import e00770_patch  # noqa: F401  (sets N_PRIMARIES to 2 before the network classes are used)
import torch  # ty: ignore[unresolved-import]


class GspMsaNet(mdl.MsaNet):
    """The axial-attention network at 2 series, tagged with its arm."""

    def __init__(self, *, arm: str) -> None:
        """Build the network of `arm`.

        Args:
            arm: One of `e00770_common.ARMS`.

        Raises:
            ValueError: If `arm` is not one of the six arms.
        """
        if arm not in mine.ARMS:
            msg = f"unknown arm {arm}"
            raise ValueError(msg)
        super().__init__()
        self.gsp_arm = arm

    def load_encoders_from_arm_r(self, *, path: Path, map_location: str = "cpu") -> None:
        """Load arm R's pre-trained `weather.*`, `datetime.*`, and `embedding.*` into the encoders.

        Arm R's pre-training file of experiment 760 holds the same three encoder modules under the
        same names (the production network was built from experiment 574's module), so the keys map
        one to one. Every encoder tensor must load, and every loaded tensor must have the shape of
        the network's own.

        Args:
            path: The file `pretrained_K_LG35_B1/<fold>_s<seed>.pt` of experiment 760.
            map_location: The device to load onto.

        Raises:
            KeyError: If the encoder keys of the file and of the network differ, or a key does not
                load.
            ValueError: If a tensor's shape differs from the network's.
        """
        state = torch.load(path, map_location=map_location)
        wanted = {k: v for k, v in state.items() if k.startswith(mdl.ENCODER_PREFIXES)}
        own = {k: v for k, v in self.state_dict().items() if k.startswith(mdl.ENCODER_PREFIXES)}
        if set(wanted) != set(own):
            msg = f"encoder keys differ: {sorted(set(wanted) ^ set(own))}"
            raise KeyError(msg)
        for key, value in wanted.items():
            if value.shape != own[key].shape:
                msg = f"{key}: file {tuple(value.shape)}, network {tuple(own[key].shape)}"
                raise ValueError(msg)
        result = self.load_state_dict(wanted, strict=False)
        if result.unexpected_keys or any(k in own for k in result.missing_keys):
            msg = f"encoders not fully loaded: {result}"
            raise KeyError(msg)

    def load_stage(self, *, state: dict[str, torch.Tensor]) -> None:
        """Load a stage state: every key must match (no arm adds a module)."""
        self.load_state_dict(state, strict=True)
