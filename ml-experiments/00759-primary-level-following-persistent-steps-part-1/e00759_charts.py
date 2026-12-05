# ruff: noqa: E501
"""Draw experiment 759's figures from the development verdict and the bank readings.

Run after `e00759_score.py` and `e00759_banks.py` (phase `charts` of `run_e00759.sh`). Each figure
goes to `--out-dir` (default: the experiment's docs folder) as an SVG optimised with svgo, and to the
data folder's `charts/` as a PNG for checking the render. The figures show pooled scores and
substations only, never the time series of a metered generator, so the anonymisation rule for NGED's
generators does not bite.

1. `contrasts`: the counted contrasts L1, L2, and L3 with their month-block intervals, and the
   non-deciding inflated interval beside each.
2. `per_primary`: the change in CRPS of P1 against P0 at each scored Primary, with its Holm interval.
3. `copied_share`: the copied share of the temporary and the persistent-step banks, per arm and per
   seed (ideal 0 for temporary shifts, ideal 1 for persistent steps).

    python e00759_charts.py [--out-dir DIR]
"""

import argparse
import json
import subprocess
import sys
import traceback
from pathlib import Path
from typing import Final

import altair as alt
import e00759_common as paths
import plotting.ocf_theme as ocf
import polars as pl

from studies import charts

DOCS_DIR: Final[Path] = Path(__file__).resolve().parents[2] / "docs" / "ml-experiments" / paths.SLUG
WIDTH_PX: Final[int] = charts.CONTENT_WIDTH_PX - 90
SVG_LIMIT_BYTES: Final[int] = 500_000
KIND_COLOURS: Final[dict[str, str]] = {
    "interval": ocf.DATA_BLUE,
    "inflated interval": ocf.BRAND_ORANGE,
}


def save(*, chart: alt.TopLevelMixin, name: str, out_dir: Path) -> None:
    """Write a chart as an optimised SVG to `out_dir` and a PNG to the data folder's `charts/`."""
    out_dir.mkdir(parents=True, exist_ok=True)
    paths.CHART_DIR.mkdir(parents=True, exist_ok=True)
    svg = out_dir / f"{name}.svg"
    chart.save(svg)
    chart.save(paths.CHART_DIR / f"{name}.png", scale_factor=1.0)
    subprocess.run(
        ["npx", "svgo@4", "--multipass", "--precision=1", "--final-newline", str(svg)],
        check=False,
    )
    svg.write_text("\n".join(line.rstrip() for line in svg.read_text().split("\n")))
    size = svg.stat().st_size
    if size >= SVG_LIMIT_BYTES:
        msg = f"{name}.svg is {size:,} bytes, over the 500 KB limit"
        raise ValueError(msg)
    print(f"wrote {svg} ({size / 1000:.0f} KB)", flush=True)


def contrasts_chart(*, verdict: dict) -> alt.TopLevelMixin:
    """Return the counted contrasts with the deciding and the inflated interval."""
    rows = []
    for name, result in verdict["counted"].items():
        rows.append(
            {
                "contrast": name,
                "kind": "interval",
                "point": result["point"],
                "low": result["lower"],
                "high": result["upper"],
            }
        )
        rows.append(
            {
                "contrast": name,
                "kind": "inflated interval",
                "point": result["point"],
                "low": result["lower_inflated"],
                "high": result["upper_inflated"],
            }
        )
    frame = pl.DataFrame(rows)
    base = alt.Chart(frame)
    colour = alt.Color(
        "kind:N",
        scale=alt.Scale(domain=list(KIND_COLOURS), range=list(KIND_COLOURS.values())),
        legend=alt.Legend(title=None, orient="top"),
    )
    y = alt.Y("contrast:N", title=None)
    rules = base.mark_rule(aria=False, strokeWidth=2).encode(  # ty: ignore[unresolved-attribute]
        x=alt.X(
            "low:Q", title="Change in CRPS (points of capacity; below 0 favours the first arm)"
        ),
        x2="high:Q",
        y=y,
        yOffset=alt.YOffset("kind:N"),
        color=colour,
    )
    dots = base.mark_point(aria=False, filled=True, size=50).encode(  # ty: ignore[unresolved-attribute]
        x="point:Q", y=y, yOffset=alt.YOffset("kind:N"), color=colour
    )
    zero = (
        alt.Chart(pl.DataFrame({"x": [0.0]}))
        .mark_rule(aria=False, strokeDash=[4, 3], color=ocf.BLACK_1)
        .encode(x="x:Q")  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(rules, dots, zero).properties(width=WIDTH_PX - 40, height=120)


def per_primary_chart(*, verdict: dict) -> alt.TopLevelMixin:
    """Return each scored Primary's change in CRPS of P1 against P0 with its Holm interval."""
    frame = pl.DataFrame(
        [{"primary": label, **values} for label, values in verdict["per_primary"].items()]
    ).sort("point")
    base = alt.Chart(frame)
    y = alt.Y("primary:N", title=None, sort=frame["primary"].to_list())
    rules = base.mark_rule(aria=False, strokeWidth=2, color=ocf.DATA_BLUE).encode(  # ty: ignore[unresolved-attribute]
        x=alt.X("lower:Q", title="P1 minus P0, CRPS (points of capacity)"), x2="upper:Q", y=y
    )
    dots = base.mark_point(aria=False, filled=True, size=40, color=ocf.DATA_BLUE).encode(  # ty: ignore[unresolved-attribute]
        x="point:Q", y=y
    )
    zero = (
        alt.Chart(pl.DataFrame({"x": [0.0]}))
        .mark_rule(aria=False, strokeDash=[4, 3], color=ocf.BLACK_1)
        .encode(x="x:Q")  # ty: ignore[unresolved-attribute]
    )
    return alt.layer(rules, dots, zero).properties(width=WIDTH_PX - 40, height=240)


def copied_share_chart(*, banks: dict) -> alt.TopLevelMixin:
    """Return every seed's copied share by arm and bank, with the ideal of each bank marked."""
    rows = [
        {"arm": key.split(" ")[0], "bank": key.split(" ", 1)[1], "seed": i, "share": share}
        for key, shares in banks.items()
        if isinstance(shares, list)
        for i, share in enumerate(shares)
    ]
    frame = pl.DataFrame(rows)
    return (
        alt.Chart(frame)
        .mark_point(aria=False, filled=True, size=40, opacity=0.7)
        .encode(  # ty: ignore[unresolved-attribute]
            x=alt.X("share:Q", title="Copied share of the injected shift"),
            y=alt.Y("bank:N", title=None),
            yOffset=alt.YOffset("arm:N"),
            color=alt.Color(
                "arm:N",
                scale=alt.Scale(
                    domain=list(paths.BANK_ARMS),
                    range=[ocf.DATA_BLUE, ocf.BRAND_ORANGE, ocf.DATA_GREEN],
                ),
                legend=alt.Legend(title=None, orient="top"),
            ),
        )
        .properties(width=WIDTH_PX - 40, height=150)
    )


def main() -> None:
    """Draw the three figures from the stored readings."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--out-dir", type=Path, default=DOCS_DIR)
    args = parser.parse_args()
    paths.check_imports(attributes=paths.ATTRIBUTES_FROM_EARLIER_EXPERIMENTS)
    verdict = json.loads(paths.DEV_VERDICT.read_text())
    save(chart=contrasts_chart(verdict=verdict), name="contrasts", out_dir=args.out_dir)
    save(chart=per_primary_chart(verdict=verdict), name="per_primary", out_dir=args.out_dir)
    banks_path = paths.SCORE_DIR / "banks.json"
    if banks_path.exists():
        banks = json.loads(banks_path.read_text())
        save(chart=copied_share_chart(banks=banks), name="copied_share", out_dir=args.out_dir)


if __name__ == "__main__":
    try:
        main()
    except Exception as error:  # noqa: BLE001 - every failure is recorded, then the exit code set
        paths.record_failure(label="charts", error=error)
        traceback.print_exception(error)
        sys.exit(paths.EXIT_FAILED)
