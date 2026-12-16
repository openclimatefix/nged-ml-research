"""Experiment 804: the loss-curve and screen-versus-confirmation charts, written as SVG.

`e00804_figures.py` draws the sweep chart. This script draws two charts that the page also needs,
and sits in a subfolder so that adding it leaves the reviewed top-level scripts (and so the code
fingerprint of the finished chains) unchanged. The loss-curve chart facets a layered chart, which
needs the data at the top level of the facet.

Usage:

```bash
python figures/e00804_write_figures.py --out DIR [--month 2025-07 --seed 0]
```
"""

import argparse
import json
from pathlib import Path

import altair as alt
import polars as pl
from e00804_gate import chain_dir, experiment_dir
from e00804_settings import ADVANCE_MARGIN_MW, ARM_NAMES, REPRO_MONTH, REPRO_SEED
from plotting.ocf_theme import BLACK_2, BRAND_ORANGE, DATA_BLUE, GREY_3

TRAIN, HELD, KEPT = "training loss (solid)", "held-out loss (dashed)", "kept epoch"


def loss_curves(*, root: Path, month: str, seed: int) -> alt.Chart:
    """Return the training and held-out loss against the epoch, one panel per arm and step."""
    records = []
    for arm in ARM_NAMES:
        path = chain_dir(root=root, arm=arm, month=month, seed=seed) / "losses.json"
        if not path.exists():
            continue
        for step, body in json.loads(path.read_text()).items():
            for entry in body["log"]:
                for kind, key in ((TRAIN, "train_loss"), (HELD, "val_nll")):
                    records.append(
                        {
                            "panel": f"{arm} ({step})",
                            "epoch": entry["epoch"],
                            "loss": entry[key],
                            "kind": kind,
                            "kept": kind == HELD and entry["epoch"] == body["best_epoch"],
                        }
                    )
    frame = pl.DataFrame(records)
    panels = [f"{arm} ({step})" for arm in ARM_NAMES for step in ("ens", "finetune")]
    lines = (
        alt.Chart()
        .mark_line(aria=False)
        .encode(
            x=alt.X("epoch:Q", title="Epoch"),
            y=alt.Y("loss:Q", title="Loss (negative log-likelihood)", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "kind:N",
                scale=alt.Scale(domain=[TRAIN, HELD], range=[DATA_BLUE, BRAND_ORANGE]),
                title=None,
            ),
            strokeDash=alt.StrokeDash(
                "kind:N",
                scale=alt.Scale(domain=[TRAIN, HELD], range=[[1, 0], [5, 4]]),
                title=None,
            ),
        )
    )
    marks = (
        alt.Chart()
        .transform_filter("datum.kept")
        .mark_point(color=BLACK_2, shape="diamond", size=80, filled=True, aria=False)
        .encode(x="epoch:Q", y="loss:Q")
    )
    return (
        alt.layer(lines, marks)
        .properties(width=130, height=90)
        .facet(facet=alt.Facet("panel:N", sort=panels, title=None), columns=4, data=frame)
        .properties(
            title=alt.TitleParams(
                [
                    f"Training and held-out loss of every arm, fold {month}, seed {seed}.",
                    "The black diamond marks the epoch of the stored network (held-out loss).",
                ],
                anchor="start",
            )
        )
    )


def sweep(*, root: Path) -> alt.LayerChart:
    """Return each arm's screen MAE minus K1-Ns's, with both rules in one legend."""
    record = json.loads((root / "scores" / "screen.json").read_text())
    rows = [*record["rows"], record["combined_row"]]
    advances = "advances (at least 20 MW below K1-Ns and below it in 3 of 4 months)"
    stays = "does not advance"
    frame = pl.DataFrame(
        {
            "arm": [r["arm"] for r in rows],
            "difference_mw": [r["difference_mw"] for r in rows],
            "status": [advances if r["advances"] else stays for r in rows],
        }
    )
    dots = (
        alt.Chart(frame)
        .mark_point(filled=True, size=90, aria=False)
        .encode(
            x=alt.X("difference_mw:Q", title="Screen MAE minus K1-Ns's (MW; smaller is better)"),
            y=alt.Y("arm:N", sort=[*ARM_NAMES, "combined"], title=None),
            color=alt.Color(
                "status:N",
                scale=alt.Scale(domain=[advances, stays], range=[BRAND_ORANGE, DATA_BLUE]),
                title=None,
                legend=alt.Legend(orient="top", direction="vertical", labelLimit=700),
            ),
        )
    )
    zero, margin = "same as K1-Ns", "advance margin (20 MW below K1-Ns)"
    rules = (
        alt.Chart(pl.DataFrame({"x": [0.0, -ADVANCE_MARGIN_MW], "name": [zero, margin]}))
        .mark_rule(aria=False)
        .encode(
            x="x:Q",
            color=alt.Color(
                "name:N",
                scale=alt.Scale(domain=[zero, margin], range=[BLACK_2, GREY_3]),
                title=None,
                legend=alt.Legend(orient="top", direction="vertical", labelLimit=700),
            ),
            strokeDash=alt.StrokeDash(
                "name:N",
                scale=alt.Scale(domain=[zero, margin], range=[[1, 0], [5, 4]]),
                title=None,
                legend=alt.Legend(orient="top", direction="vertical", labelLimit=700),
            ),
        )
    )
    return (
        alt.layer(rules, dots)
        .properties(
            width=560,
            height=24 * len(frame),
            title=alt.TitleParams(
                [
                    "Each dot is one arm's mean absolute error of the median forecast of Great",
                    "Britain's national demand (MW), on the 4 screen months and 3 seeds, minus",
                    "K1-Ns's. The combined arm applies the kept width and depth arms together.",
                ],
                anchor="start",
            ),
        )
        .resolve_scale(color="independent", strokeDash="independent")
    )


def screen_vs_confirmation(*, root: Path) -> alt.LayerChart:
    """Return each confirmed arm's screen difference and confirmation difference from K1-Ns."""
    screen = json.loads((root / "scores" / "screen.json").read_text())
    confirm = json.loads((root / "scores" / "confirm.json").read_text())
    screen_rows = {r["arm"]: r for r in [*screen["rows"], screen["combined_row"]]}
    frame = pl.DataFrame(
        [
            {
                "arm": name,
                "stage": stage,
                "difference_mw": difference,
                "lower": lower,
                "upper": upper,
            }
            for r in confirm["results"]
            for name in [r["arm"]]
            for stage, difference, lower, upper in (
                (
                    "screen (4 months, no interval)",
                    screen_rows[name]["difference_mw"],
                    screen_rows[name]["difference_mw"],
                    screen_rows[name]["difference_mw"],
                ),
                (
                    "confirmation (37 months, 97.5% interval)",
                    r["estimate_mw"],
                    r["bootstrap_lower"],
                    r["bootstrap_upper"],
                ),
            )
        ]
    )
    scale = alt.Scale(
        domain=["screen (4 months, no interval)", "confirmation (37 months, 97.5% interval)"],
        range=[BRAND_ORANGE, DATA_BLUE],
    )
    base = alt.Chart(frame).encode(
        y=alt.Y("arm:N", title=None),
        yOffset=alt.YOffset("stage:N"),
        color=alt.Color(
            "stage:N",
            scale=scale,
            title=None,
            legend=alt.Legend(orient="top", direction="vertical", labelLimit=700),
        ),
    )
    bars = base.mark_rule(strokeWidth=2, aria=False).encode(
        x=alt.X("lower:Q", title="MAE minus K1-Ns's (MW; smaller is better)"), x2="upper:Q"
    )
    dots = base.mark_point(filled=True, size=90, aria=False).encode(x="difference_mw:Q")
    zero = (
        alt.Chart(pl.DataFrame({"x": [0.0]}))
        .mark_rule(color=BLACK_2, strokeDash=[4, 3], aria=False)
        .encode(x="x:Q")
    )
    return alt.layer(zero, bars, dots).properties(
        width=600,
        height=110,
        title=alt.TitleParams(
            [
                "The screen's gain of about 25 to 30 MW did not carry over to the other 37 months.",
                "Dashed line: same as K1-Ns. Bars: 97.5% bootstrap interval over calendar months.",
            ],
            anchor="start",
        ),
    )


def main() -> None:
    """Write both charts as SVG."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--month", default=REPRO_MONTH)
    parser.add_argument("--seed", type=int, default=REPRO_SEED)
    args = parser.parse_args()
    root = experiment_dir()
    args.out.mkdir(parents=True, exist_ok=True)
    loss_curves(root=root, month=args.month, seed=args.seed).save(str(args.out / "loss_curves.svg"))
    sweep(root=root).save(str(args.out / "sweep.svg"))
    screen_vs_confirmation(root=root).save(str(args.out / "screen_vs_confirmation.svg"))


if __name__ == "__main__":
    main()
