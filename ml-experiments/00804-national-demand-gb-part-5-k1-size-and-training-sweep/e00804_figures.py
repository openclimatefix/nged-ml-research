"""Experiment 804: the sweep chart and the loss curves, written as SVG under `figures/`.

`sweep` draws each arm's screen MAE minus K1-Ns's, from `scores/screen.json`, as one dot per arm.
`loss_curves` draws the training and held-out loss of every arm at one fold and one seed, with the
kept epoch marked, from each chain's `losses.json`. Run each SVG through `npx svgo@4 --multipass
--precision=1 --final-newline` before it is committed.

Usage:

```bash
python e00804_figures.py sweep --out DIR
python e00804_figures.py loss_curves --out DIR [--month 2025-07 --seed 0]
```
"""

import argparse
import json
from pathlib import Path
from typing import Final

import altair as alt
import polars as pl
from e00804_gate import chain_dir, experiment_dir
from e00804_settings import ADVANCE_MARGIN_MW, ARM_NAMES, REPRO_MONTH, REPRO_SEED
from plotting.ocf_theme import BLACK_2, BRAND_ORANGE, DATA_BLUE, GREY_3

WIDTH_PX: Final[int] = 680
ROW_PX: Final[int] = 24
ADVANCES: Final[str] = "advances (at least 20 MW below K1-Ns and below it in 3 of 4 months)"
STAYS: Final[str] = "does not advance"
ZERO_RULE: Final[str] = "same as K1-Ns"
MARGIN_RULE: Final[str] = "advance margin (20 MW below K1-Ns)"
TRAIN: Final[str] = "training loss"
HELD: Final[str] = "held-out loss"
KEPT: Final[str] = "kept epoch"


def sweep(*, root: Path) -> alt.LayerChart:
    """Return the sweep chart: each arm's screen MAE minus K1-Ns's, smaller is better.

    Args:
        root: The experiment's data folder holding `scores/screen.json`.

    Returns:
        The layered chart.
    """
    record = json.loads((root / "scores" / "screen.json").read_text())
    rows = [*record["rows"], *([record["combined_row"]] if "combined_row" in record else [])]
    frame = pl.DataFrame(
        {
            "arm": [r["arm"] for r in rows],
            "difference_mw": [r["difference_mw"] for r in rows],
            "status": [ADVANCES if r["advances"] else STAYS for r in rows],
        }
    )
    colours = alt.Scale(domain=[ADVANCES, STAYS], range=[BRAND_ORANGE, DATA_BLUE])
    base = alt.Chart(frame)
    dots = base.mark_point(filled=True, size=90, aria=False).encode(  # ty: ignore[missing-attribute]
        x=alt.X(
            "difference_mw:Q",
            title="Screen MAE minus K1-Ns's (MW; more negative is better)",
        ),
        y=alt.Y("arm:N", sort=ARM_NAMES, title=None),
        color=alt.Color("status:N", scale=colours, title=None),
    )
    zero = alt.Chart(pl.DataFrame({"x": [0.0], "name": [ZERO_RULE]})).mark_rule(color=BLACK_2)
    margin = alt.Chart(pl.DataFrame({"x": [-ADVANCE_MARGIN_MW], "name": [MARGIN_RULE]})).mark_rule(
        color=GREY_3, strokeDash=[5, 4]
    )
    rule_colours = alt.Scale(domain=[ZERO_RULE, MARGIN_RULE], range=[BLACK_2, GREY_3])
    rule_dash = alt.Scale(domain=[ZERO_RULE, MARGIN_RULE], range=[[1, 0], [5, 4]])
    zero = zero.encode(  # ty: ignore[missing-attribute]
        x="x:Q",
        color=alt.Color("name:N", scale=rule_colours, title=None),
        strokeDash=alt.StrokeDash("name:N", scale=rule_dash, title=None),
    )
    margin = margin.encode(  # ty: ignore[missing-attribute]
        x="x:Q",
        color=alt.Color("name:N", scale=rule_colours, title=None),
        strokeDash=alt.StrokeDash("name:N", scale=rule_dash, title=None),
    )
    return (
        alt.layer(margin, zero, dots)  # ty: ignore[invalid-explicit-return]
        .properties(  # ty: ignore[missing-attribute]
            width=WIDTH_PX - 80,
            height=ROW_PX * len(frame),
            title=alt.TitleParams(
                [
                    "Each dot is one arm's mean absolute error of the median forecast of Great",
                    "Britain's national demand (MW), on the 4 screen months and 3 seeds,",
                    "minus K1-Ns's.",
                ],
                anchor="start",
            ),
        )
        .resolve_scale(color="independent", strokeDash="independent")
    )


def loss_curves(*, root: Path, month: str, seed: int) -> alt.Chart:
    """Return the training and held-out loss against the epoch, one panel per arm and step.

    Args:
        root: The experiment's data folder.
        month: The fold's test month.
        seed: The seed.

    Returns:
        The faceted chart.
    """
    records = []
    for arm in ARM_NAMES:
        path = chain_dir(root=root, arm=arm, month=month, seed=seed) / "losses.json"
        if not path.exists():
            continue
        for step, body in json.loads(path.read_text()).items():
            for entry in body["log"]:
                kept = entry["epoch"] == body["best_epoch"]
                records.append(
                    {
                        "arm": arm,
                        "step": step,
                        "epoch": entry["epoch"],
                        "loss": entry["train_loss"],
                        "kind": TRAIN,
                        "kept": kept,
                    }
                )
                records.append(
                    {
                        "arm": arm,
                        "step": step,
                        "epoch": entry["epoch"],
                        "loss": entry["val_nll"],
                        "kind": HELD,
                        "kept": kept,
                    }
                )
    frame = pl.DataFrame(records).with_columns(
        panel=pl.format("{} ({})", pl.col("arm"), pl.col("step"))
    )
    panels = [f"{arm} ({step})" for arm in ARM_NAMES for step in ("ens", "finetune")]
    scale = alt.Scale(domain=[TRAIN, HELD], range=[DATA_BLUE, BRAND_ORANGE])
    lines = (
        alt.Chart(frame)
        .mark_line(aria=False)
        .encode(  # ty: ignore[missing-attribute]
            x=alt.X("epoch:Q", title="Epoch"),
            y=alt.Y("loss:Q", title="Loss (negative log-likelihood)", scale=alt.Scale(zero=False)),
            color=alt.Color("kind:N", scale=scale, title=None),
        )
    )
    marks = (
        alt.Chart(
            frame.filter(pl.col("kept") & (pl.col("kind") == HELD)).with_columns(kind=pl.lit(KEPT))
        )
        .mark_point(color=BLACK_2, size=80, filled=True, aria=False)
        .encode(  # ty: ignore[missing-attribute]
            x="epoch:Q",
            y="loss:Q",
            shape=alt.Shape(
                "kind:N",
                scale=alt.Scale(domain=[KEPT], range=["diamond"]),
                title=None,
                legend=alt.Legend(symbolFillColor=BLACK_2, symbolType="diamond"),
            ),
        )
    )
    return (
        alt.layer(lines, marks)  # ty: ignore[invalid-explicit-return]
        .properties(width=130, height=90)
        .facet(facet=alt.Facet("panel:N", sort=panels, title=None), columns=4)
        .resolve_scale(color="independent", shape="independent")
        .properties(  # ty: ignore[missing-union-attribute]
            title=alt.TitleParams(
                [
                    f"Training and held-out loss of every arm, fold {month}, seed {seed}.",
                    "The diamond marks the epoch of the stored network.",
                ],
                anchor="start",
            )
        )
    )  # ty: ignore[missing-attribute]


def main() -> None:
    """Write one figure as SVG."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", choices=["sweep", "loss_curves"])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--month", default=REPRO_MONTH)
    parser.add_argument("--seed", type=int, default=REPRO_SEED)
    args = parser.parse_args()
    root = experiment_dir()
    chart = (
        sweep(root=root)
        if args.figure == "sweep"
        else loss_curves(root=root, month=args.month, seed=args.seed)
    )
    args.out.mkdir(parents=True, exist_ok=True)
    chart.save(str(args.out / f"{args.figure}.svg"))


if __name__ == "__main__":
    main()
