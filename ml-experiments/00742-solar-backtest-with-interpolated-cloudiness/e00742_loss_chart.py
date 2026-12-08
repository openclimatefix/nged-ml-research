"""Draw experiment 742's training and stopping-window losses, one refit and one seed per arm.

Each fit stores its per-epoch training loss and stopping-window loss (the last 61 days before the
refit) in `fits/<arm>/refit=<date>_seed=<seed>.json`, with the 1-based epoch whose state the fit
kept (`best_epoch`). The chart draws both losses against the epoch for arms I, IX, and P at one
refit and one seed, with a rule at the kept epoch. The losses are the negative log-likelihood of
the network's Gaussian mixture on the capacity-scaled target, so lower is better. The chart holds
no generator, no date, and no power value.

    PYTHONPATH=ml-experiments/00666-*:ml-experiments/00742-* <python> e00742_loss_chart.py \
        [--refit 2026-02-01] [--seed 0]
"""

import argparse
import json
import os
from typing import Final

os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")

import altair as alt
import e00666_solar_fit as solar_fit
import e00742_charts as base
import e00742_common as paths
import plotting.ocf_theme as ocf
import polars as pl

from studies import charts

ARM_TITLES: Final[dict[paths.ArmType, str]] = {
    "I": "Arm I: shortwave from production's interpolating upsampler",
    "IX": "Arm IX: as arm I, with the four other weather inputs interpolated",
    "P": "Arm P: experiment 666's inputs, refitted (placebo)",
}
LOSS_LABELS: Final[dict[str, str]] = {
    "train": "Training loss",
    "stop": "Stopping-window loss (last 61 days)",
}
LOSS_COLOURS: Final[dict[str, str]] = {"train": ocf.DATA_BLUE, "stop": ocf.BRAND_ORANGE}


def loss_panel(*, arm: paths.ArmType, refit: str, seed: int) -> charts.Panel:
    """Return one arm's panel: both losses against the epoch, with a rule at the kept epoch."""
    history = json.loads((paths.fit_dir(arm=arm) / f"refit={refit}_seed={seed}.json").read_text())
    long = pl.concat(
        [
            pl.DataFrame(
                {
                    "epoch": list(range(1, len(history[kind]) + 1)),
                    "loss": history[kind],
                    "kind": [LOSS_LABELS[kind]] * len(history[kind]),
                }
            )
            for kind in LOSS_LABELS
        ]
    )
    colour = alt.Color(
        "kind:N",
        scale=alt.Scale(
            domain=list(LOSS_LABELS.values()), range=[LOSS_COLOURS[k] for k in LOSS_LABELS]
        ),
        legend=alt.Legend(title=None, orient="top", labelLimit=400),
    )
    lines = (
        alt.Chart(long, title=ARM_TITLES[arm])
        .mark_line(point=True, aria=False, strokeWidth=1.8)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X("epoch:Q", title="Epoch", axis=alt.Axis(values=[1, 5, 10, 15, 20])),
            y=alt.Y(
                "loss:Q",
                title="Loss (lower is better)",
                scale=alt.Scale(zero=False, padding=8),
            ),
            color=colour,
            strokeDash=alt.StrokeDash("kind:N", legend=None),
        )
    )
    rule = (
        alt.Chart(pl.DataFrame({"epoch": [history["best_epoch"]]}))
        .mark_rule(color=ocf.BLACK_1, opacity=0.6, strokeDash=list(charts.DASH), aria=False)
        .encode(x="epoch:Q")  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(lines, rule).properties(width=charts.CONTENT_WIDTH_PX - 90, height=140)


def main() -> None:
    """Draw and save the loss chart."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--refit", type=str, default="2026-02-01")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()
    order = [f"{r:%Y-%m-%d}" for r in solar_fit.REFITS].index(args.refit)
    ordinal = ("first", "second", "third", "fourth")[order]
    base.save(
        folder=paths.CHART_DIR / "losses",
        chart=charts.figure(
            panels=[loss_panel(arm=arm, refit=args.refit, seed=args.seed) for arm in paths.ARMS],
            number=4,
            title="Training and stopping-window losses of one fit per arm",
            subtitle=[
                (
                    "Negative log-likelihood of the network's forecast distribution, per epoch, "
                    f"for the {ordinal} of the four refits and seed {args.seed}. The stopping "
                    "window is the last 61 days before the refit, held out of training. Dashed "
                    "rule: the epoch whose network the fit kept (lowest stopping-window loss)."
                ),
            ],
            figure_planning=None,
        ),
        name="losses",
    )


if __name__ == "__main__":
    main()
