"""Experiment 804: K1 with other layer sizes, and the training settings that 799's trainer reads.

`Gb804K1` subclasses experiment 799's `GbK1`. An arm that changes no layer size builds `GbK1`
exactly, so the same seed gives the same initial weights, and only the dropout rate is set after
the build. An arm that changes a size rebuilds the series embedding, the weather, date-time, and lag
encoders, and both mixers at the arm's sizes, and so starts from other weights.

`e00799_train.train_step` reads `WEIGHT_DECAY` and `BATCH` from its own module when it is called,
so `patched_training` sets those two attributes for the duration of a chain (one arm per process)
and puts them back afterwards. The learning rates and the epoch cap come in through the `Step`
objects of `SweepArm.steps`.
"""

from collections.abc import Generator
from contextlib import contextmanager

import e00397_models as base
import e00559_model as m559
import e00560_model as m560
import e00591_model as m591
import e00799_train as trainer
from e00799_model import COMPONENTS, GbK1, Widths
from e00804_settings import SweepArm
from torch import nn

LAG_ID_DIM: int = m591.LAG_ID_DIM


class Gb804K1(GbK1):
    """`GbK1` at the layer sizes and dropout of one sweep arm."""

    def __init__(self, *, n_series: int, n_knots: int, widths: Widths, arm: SweepArm) -> None:
        """Build K1, then resize it if the arm changes a layer size.

        Args:
            n_series: The number of series.
            n_knots: The number of monthly offset knots.
            widths: The input widths.
            arm: The sweep arm.
        """
        super().__init__(n_series=n_series, n_knots=n_knots, widths=widths)
        self.arm = arm
        if arm.resizes:
            self._resize(widths=widths)
        for module in self.modules():
            if isinstance(module, nn.Dropout):
                module.p = arm.dropout

    def _resize(self, *, widths: Widths) -> None:
        """Rebuild the embedding, the three encoders, and both mixers at the arm's sizes."""
        arm = self.arm
        n_series = self.embedding.num_embeddings
        e = arm.embedding
        out = m559.ENCODER_OUT
        drop = arm.dropout
        self.embedding = nn.Embedding(n_series, e)
        self.weather = base.mlp(
            n_in=widths.weather + e + widths.history,
            hidden=arm.enc_hidden,
            layers=arm.enc_layers,
            n_out=out,
            dropout=drop,
        )
        self.datetime = base.mlp(
            n_in=widths.datetime + e,
            hidden=arm.enc_hidden,
            layers=arm.enc_layers,
            n_out=out,
            dropout=drop,
        )
        self.lag = nn.ModuleList(
            [
                base.mlp(
                    n_in=3 + 2 * out + e + LAG_ID_DIM,
                    hidden=arm.enc_hidden,
                    layers=1,
                    n_out=m560.LAG_OUT,
                    dropout=drop,
                )
            ]
        )
        wide = 2 * out + 2 * m560.LAG_OUT + e
        self.mixer_pre = base.mlp(
            n_in=wide,
            hidden=arm.mixer_hidden,
            layers=arm.mixer_layers,
            n_out=3 * COMPONENTS,
            dropout=drop,
        )
        self.mixer_ft = base.mlp(
            n_in=wide + widths.mixer,
            hidden=arm.mixer_hidden,
            layers=arm.mixer_layers,
            n_out=3 * COMPONENTS,
            dropout=drop,
        )
        for head in (self.mixer_pre, self.mixer_ft):
            base.init_head(head=head, components=COMPONENTS)


@contextmanager
def patched_training(*, weight_decay: float, batch: int) -> Generator[None]:
    """Set the weight decay and batch size that `e00799_train.train_step` reads, then restore them.

    Args:
        weight_decay: The AdamW weight decay.
        batch: The rows per batch.

    Yields:
        Nothing; the settings hold inside the block.

    Raises:
        AttributeError: If the trainer has no `WEIGHT_DECAY` or `BATCH`, because patching a missing
            name would change nothing.
    """
    for name in ("WEIGHT_DECAY", "BATCH"):
        if not hasattr(trainer, name):
            msg = f"e00799_train has no {name}"
            raise AttributeError(msg)
    old = trainer.WEIGHT_DECAY, trainer.BATCH
    trainer.WEIGHT_DECAY, trainer.BATCH = weight_decay, batch
    try:
        yield
    finally:
        trainer.WEIGHT_DECAY, trainer.BATCH = old
