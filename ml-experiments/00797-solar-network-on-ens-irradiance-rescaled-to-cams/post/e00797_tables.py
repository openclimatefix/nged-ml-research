"""Write the markdown tables of experiment 797's page from the two facts files.

Prints the arm tables (one per statistic, one column per block) and the contrast table. The page
pastes the output.

    .venv/bin/python ml-experiments/00797-*/post/e00797_tables.py
"""

import json
from typing import Any, Final

import e00797_common as paths

ARM_LABELS: Final[dict[str, str]] = {
    "E0C": "E0C",
    "E0": "E0",
    "E0B": "E0B",
    "A2": "A2",
    "E0CB": "E0CB",
}
BLOCKS: Final[tuple[tuple[str, str], ...]] = (
    ("D", "D"),
    ("year1", "Year 1"),
    ("year2", "Year 2"),
    ("Y", "Y"),
    ("Y10", "Y10"),
    ("K", "K"),
)
STAT_TABLES: Final[tuple[tuple[str, str], ...]] = (
    ("B", "Bias statistic B (points of capacity; smaller is better)"),
    ("MAE", "Mean absolute error of the median (points; smaller is better)"),
    ("CRPS", "CRPS (points; smaller is better)"),
    ("inside90", "inside90 (% of observations between q05 and q95; nominal 90)"),
    ("share_above_q99", "Share of observations above q99 (%; nominal 1)"),
)


def cell(entry: dict[str, Any]) -> str:
    """Format a point estimate with its 95% interval."""
    lo, hi = entry["interval"]
    return f"{entry['point']:.2f} ({lo:.2f} to {hi:.2f})"


def arm_tables(*, dev: dict[str, Any], confirm: dict[str, Any]) -> str:
    """Return one markdown table per statistic."""
    out = []
    for key, title in STAT_TABLES:
        out.append(f"**{title}.**\n")
        out.append("| Arm | " + " | ".join(label for _, label in BLOCKS) + " |")
        out.append("|---|" + "---|" * len(BLOCKS))
        for arm, label in ARM_LABELS.items():
            cells = []
            for block, _ in BLOCKS:
                source = confirm if block == "K" else dev
                cells.append(cell(source["arm_table"][arm][block][key]))
            out.append(f"| {label} | " + " | ".join(cells) + " |")
        out.append("")
    return "\n".join(out)


def contrast(label: str, entry: dict[str, Any]) -> str:
    """Return one row of the contrast table."""
    lo, hi = entry["interval"]
    ulo, uhi = entry["interval_uninflated"]
    return (
        f"| {label} | {entry['level']:g}% | {entry['point']:+.2f} | {lo:+.2f} to {hi:+.2f} | "
        f"{ulo:+.2f} to {uhi:+.2f} |"
    )


def contrast_table(*, dev: dict[str, Any], confirm: dict[str, Any]) -> str:
    """Return the markdown table of the registered contrasts."""
    d, y = dev["D"], dev["Y"]
    rows = [
        contrast("Deciding: B(E0) - B(E0C), D", d["E0C_vs_E0"]["bias"]),
        contrast("No-harm: MAE(E0) - MAE(E0C), D", d["E0C_vs_E0"]["mae"]),
        contrast("Harm guard: CRPS(E0C) - CRPS(E0), Y", dev["harm_guard"]["crps_Y"]),
        contrast("Harm guard: CRPS(E0C) - CRPS(E0), Y10", dev["harm_guard"]["crps_Y10"]),
        contrast("Control: B(E0B) - B(E0C), D", d["E0C_vs_E0B"]["bias"]),
        contrast("Control: CRPS(E0B) - CRPS(E0C), Y", y["E0C_vs_E0B"]["crps"]),
        contrast("Bands: CRPS(A2) - CRPS(E0C), Y", y["E0C_vs_A2"]["crps"]),
        contrast("Bands: inside90(E0C) - inside90(A2), Y", y["E0C_vs_A2"]["inside90"]),
        contrast("Confirmatory: B(E0) - B(E0C), K", confirm["K"]["E0C_vs_E0"]["bias"]),
        contrast(
            "Confirmatory: CRPS(E0C) - CRPS(E0), K", confirm["K"]["E0C_vs_E0"]["crps_E0C_minus_E0"]
        ),
        contrast("Autumn year 1: bias contrast", dev["autumns"]["year1"]["bias_contrast"]),
        contrast("Autumn year 2: bias contrast", dev["autumns"]["year2"]["bias_contrast"]),
        contrast("Descriptive: B(E0B) - B(E0CB), D", d["E0CB_vs_E0B"]["bias"]),
        contrast(
            "Null: B(E0C seeds 310-314) - B(E0C seeds 315-319), D", d["null_E0Ca_vs_E0Cb"]["bias"]
        ),
    ]
    head = (
        "| Contrast | Level | Point | Interval (inflated) | Interval (uninflated) |\n"
        "|---|---|---|---|---|"
    )
    return head + "\n" + "\n".join(rows)


def main() -> None:
    """Print the tables."""
    dev = json.loads((paths.SCORE_DIR / "facts_dev.json").read_text())
    confirm = json.loads((paths.SCORE_DIR / "facts_confirm.json").read_text())
    print(arm_tables(dev=dev, confirm=confirm))
    print(contrast_table(dev=dev, confirm=confirm))


if __name__ == "__main__":
    main()
