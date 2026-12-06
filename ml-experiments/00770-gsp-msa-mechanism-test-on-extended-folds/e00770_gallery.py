# ruff: noqa: E501
"""Experiment 770: the gallery of the injected steps of M1, M1P, and MH on real history.

The gallery builds data on the GPU and fits nothing.

Usage: python e00770_gallery.py [--fold 2026-01] [--out DIR] [--device cuda]

The gallery draws the steps of the three step arms on the real stage 2 stream of one fold, seed 0,
pass 0, with the same generators and seeds that `e00770_train.py` uses. Training also applies
block-dropout masks, which the gallery omits. It picks the
first two positive and the first two negative injected samples of the stream (a rule, not a choice
by eye) and shows, for each, the clean history, the history with the step (the same in all three
arms, by construction), and the target row under each arm: M1 shifts it by the history's step, M1P
by an independent draw, and MH not at all. It asserts that the stepped history equals the clean
history before the onset. It writes `gallery_steps.svg` into the experiment's docs folder, or `--out`.
"""

import argparse
import sys
from pathlib import Path
from typing import Any, Final

import altair as alt
import e00770_common as mine
import e00770_figures as figs
import e00770_inputs as inputs
import e00770_level as level
import e00770_patch  # noqa: F401
import numpy as np
import polars as pl
import torch  # ty: ignore[unresolved-import]

PICK_PER_SIGN: Final[int] = 2
TARGET_GAP: Final[int] = 12
"""Half-hours between the end of the history and the start of the target row in the chart."""
PANEL_HEIGHT: Final[int] = 110


def window_frames(
    *,
    i: int,
    clean: np.ndarray,
    stepped: np.ndarray,
    visible: np.ndarray,
    targets: dict[str, np.ndarray],
) -> pl.DataFrame:
    """Return the long frame of one sample: history and target lines by position."""
    pos = np.arange(level.N_TOKENS)
    rows: list[dict[str, Any]] = []
    for name, series in (("History, clean", clean), ("History with step", stepped)):
        rows.extend(
            {"pos": int(p), "value": float(v), "line": name}
            for p, v, ok in zip(pos, series, visible, strict=True)
            if ok
        )
    for arm, target in targets.items():
        rows.extend(
            {"pos": level.N_TOKENS + TARGET_GAP + j, "value": float(v), "line": f"Target, {arm}"}
            for j, v in enumerate(target)
            if np.isfinite(v)
        )
    return pl.DataFrame(rows).with_columns(sample=pl.lit(i))


def panel(*, frame: pl.DataFrame, title: str, onset: int) -> alt.TopLevelMixin:
    """Return one sample's chart, with the step's onset marked."""
    domain = ["History, clean", "History with step", "Target, M1", "Target, M1P", "Target, MH"]
    colours = [
        figs.GREY,
        figs.READINGS_COLOUR,
        figs.SYSTEM_COLOUR["M1"],
        figs.SYSTEM_COLOUR["M1P"],
        figs.SYSTEM_COLOUR["MH"],
    ]
    lines = (
        alt.Chart(frame)  # ty: ignore[unresolved-attribute]
        .mark_line(strokeWidth=1.2, aria=False)
        .encode(
            x=alt.X(
                "pos:Q", title="Position (half-hours; history on the left, target row on the right)"
            ),
            y=alt.Y("value:Q", title="Standardised power", scale=alt.Scale(zero=False)),
            color=alt.Color(
                "line:N",
                title=None,
                scale=alt.Scale(domain=domain, range=colours),
                legend=alt.Legend(orient="top", columns=5, labelLimit=0),
            ),
        )
    )
    rule = (
        alt.Chart(pl.DataFrame({"onset": [onset]}))  # ty: ignore[unresolved-attribute]
        .mark_rule(strokeDash=[3, 3], color="#666666", aria=False)
        .encode(x="onset:Q")
    )
    return alt.layer(lines, rule).properties(
        width=figs.PLOT_WIDTH, height=PANEL_HEIGHT, title=title
    )


def run(*, fold: str, out: Path, device: str) -> None:
    """Draw the steps on the real stage 2 stream and write the gallery."""
    import e00713_layout as lay  # ty: ignore[unresolved-import]
    import e00713_train as tr  # ty: ignore[unresolved-import]

    pipe = inputs.load_closure(month=fold, phase="train")
    data = inputs.build_fold_data(pipe=pipe, device=device)
    world = tr.World(
        source=data.source, cutoff_idx=data.cutoff_idx, clean=data.clean,
        target_mean=data.target_mean, target_std=data.target_std, month=fold,
    )  # fmt: skip
    samples = tr.make_samples(world=world, stage=2, placebo=False)
    cut = tr.target_end(world=world, stage=2)
    rng = np.random.default_rng([0, 2, 0])
    order = rng.permutation(np.nonzero(~samples.is_val)[0])
    lead_all = rng.integers(0, lay.N_LEAD_DAYS, size=len(order))
    sel = order[: tr.BATCH]
    batch = tr.batch_for(
        source=data.source, samples=samples, index=sel, lead=lead_all[: tr.BATCH], ensemble=True,
        cut=cut, dropout=None,
    )  # fmt: skip
    visible = batch.inputs.hist_visible.cpu().numpy()
    std = data.target_std[batch.inputs.primary.cpu().numpy()]
    results: dict[str, tuple[level.StepDraw, torch.Tensor, torch.Tensor]] = {}
    for arm, mode in level.STEP_MODE_OF_ARM.items():
        draw = level.draw_steps(
            rng=np.random.default_rng([0, 2, 0, 770]), hist_visible=visible, target_std=std, mode=mode,
            target_rng=np.random.default_rng([0, 2, 0, 771]) if mode == "independent" else None,
        )  # fmt: skip
        power, target = level.apply_steps(
            hist_power=batch.inputs.hist_power, hist_visible=batch.inputs.hist_visible,
            target=batch.target, draw=draw,
        )  # fmt: skip
        results[arm] = (draw, power, target)
    joint = results["M1"][0]
    picks = [
        int(i)
        for sign in (1, -1)
        for i in np.nonzero(joint.inject & (np.sign(joint.share) == sign))[0][:PICK_PER_SIGN]
    ]
    panels = []
    for i in picks:
        clean = batch.inputs.hist_power[i].flip(0).reshape(-1).cpu().numpy()
        stepped = results["M1"][1][i].flip(0).reshape(-1).cpu().numpy()
        onset = int(joint.onset[i])
        position = np.arange(level.N_TOKENS)
        before = (position < onset) & visible[i][::-1].reshape(-1)
        if np.abs(stepped[before] - clean[before]).max(initial=0.0) != 0.0:
            msg = "a step is nonzero before its onset"
            raise mine.CheckFailedError(msg)
        for arm in ("M1P", "MH"):
            if not torch.equal(results[arm][1], results["M1"][1]):
                msg = f"{arm}'s history differs from M1's"
                raise mine.CheckFailedError(msg)
        targets = {arm: results[arm][2][i].cpu().numpy() for arm in results}
        frame = window_frames(
            i=i, clean=clean, stepped=stepped, visible=visible[i][::-1].reshape(-1), targets=targets
        )
        series = mine.SERIES[int(batch.inputs.primary[i])]
        title = (
            f"Series {series}: history step {float(joint.share[i]) * 100:+.1f}% of capacity from position {onset}; "
            f"target shift M1 {float(results['M1'][0].target_share[i]) * 100:+.1f}%, "
            f"M1P {float(results['M1P'][0].target_share[i]) * 100:+.1f}%, MH 0%"
        )
        panels.append(panel(frame=frame, title=title, onset=onset))
    chart = alt.vconcat(*panels, spacing=16).properties(  # ty: ignore[invalid-argument-type]
        title=figs.title(
            main=f"Injected level steps on real history, fold {fold}, seed 0, pass 0",
            sub=(
                "Each panel is one training sample drawn with the same generators as training, "
                "without its block-dropout masks. The history with the step is the same for M1, M1P, and MH; "
                "the arms differ in the target row."
            ),
        )
    )
    figs.save(chart=chart, out=out, name="gallery_steps")


def main() -> None:
    """Parse the arguments and run under the failure guard."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fold", default=mine.TIMING_FOLD)
    parser.add_argument("--out", default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    out = Path(args.out) if args.out else mine.DOCS_DIR
    sys.exit(
        mine.run_guarded(
            phase="gallery", arm="-", main=lambda: run(fold=args.fold, out=out, device=args.device)
        )
    )


if __name__ == "__main__":
    main()
