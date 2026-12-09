# ruff: noqa: E402
"""The synthetic-farm check of arms D and E, and arm C's two-start check, at refit 1.

The fits themselves run through `e00777_fit.py --variant <name>` at refit 2025-11-01 (the smoke
refit 2025-09-01 under the smoke folder), seeds 100 and 101; this script chooses the planted farms
and reads the fits' stored-epoch parameters. With fewer than two candidate farms, the planted fits
do not run and arms D and E fail the check.

- `select`: from the `unplanted` fits of arms D and E, the farms whose stored-epoch lambda lies
  within +-0.04 at both arms and both seeds; of those, the two with the most training rows. The
  first farm's `capacity_before` is divided by 1.05 and the second's multiplied by 1.05, which
  plants a lambda of +log(1.05) and -log(1.05). Writes `identifiability/plants.json`, whose
  `plant_args` are the `--plant` options of the `planted` fits.
- `compare`: arm D (or E) passes when, at both seeds, planted minus unplanted lambda is at least
  +0.024 at the first farm and at most -0.024 at the second. Arm C's farm is not identified when
  its stored-epoch spreads from the two starts (`c_start1`, part 1's sigma_f,r; `c_start2`, 0.03
  or 0.06) end more than 0.01 apart at both seeds. Writes `identifiability/verdict.json`, whose
  `d_fits` decides whether arm D fits.

Each stage claims its JSON and stamps it with this folder's code and the hashes of the fit
histories it reads: a JSON that exists with the same stamp is kept, and one with another stamp
stops the run.

    PYTHONPATH=<618, 666, 742, 745, 775, and 777 folders> \
        systemd-run --user --scope -p MemoryMax=16G -p MemorySwapMax=0 -p OOMPolicy=continue \
        .venv/bin/python ml-experiments/00777-*/e00777_identifiability.py --stage select|compare
"""

import argparse
import json
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Final

for _name in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_name, "1")

import e00745_common as e745_paths
import e00777_common as paths
import e00777_fit as fit
import polars as pl
from studies.pv_dataset import pv_sites

REFIT: Final[datetime] = paths.SMOKE_REFIT if paths.IS_SMOKE else paths.REFITS[0]
SEEDS: Final[tuple[int, ...]] = (100, 101)
CANDIDATE_BOUND: Final[float] = 0.04
PLANT_FACTOR: Final[float] = 1.05
PASS_SHIFT: Final[float] = 0.024
TWO_START_GAP: Final[float] = 0.01
PLANTS_PATH: Final[Path] = paths.IDENTIFIABILITY_DIR / "plants.json"
VERDICT_PATH: Final[Path] = paths.IDENTIFIABILITY_DIR / "verdict.json"


def history_path(*, variant: str, arm: str, seed: int) -> Path:
    """Return the history JSON of one variant fit at refit 1."""
    return (
        fit.outputs_of(arm=arm, variant=variant).table(refit=REFIT, seed=seed).with_suffix(".json")
    )


def stage_stamp(*, stage: str, inputs: list[Path]) -> str:
    """Return the stamp of one stage's JSON: this folder's code and the inputs' hashes."""
    return e745_paths.code_stamp(
        scripts=[
            paths.CODE_DIR / "e00777_identifiability.py",
            paths.CODE_DIR / "e00777_common.py",
            paths.CODE_DIR / "e00777_fit.py",
        ],
        options=f"stage={stage} inputs={paths.inputs_digest(files=inputs)}",
    )


def parameters(*, variant: str, arm: str, seed: int) -> dict[str, float]:
    """Return one variant fit's stored-epoch parameter per farm (lambda, or arm C's spread)."""
    history = json.loads(history_path(variant=variant, arm=arm, seed=seed).read_text())
    key = "spread" if arm == "C" else "location"
    return dict(zip(history["farms"], history["parameters"][key], strict=True))


def training_rows(*, farms: list[str]) -> dict[str, int]:
    """Return each farm's training-row count at refit 1 (PM30's rows), or at the smoke refit."""
    sites = pv_sites().filter(pl.col("site").is_in(farms))
    frame = fit.load_frame(sites=farms, smoke=paths.IS_SMOKE)
    caps = paths.capacity_table(refit=REFIT, sites=sites)
    train, _ = fit.split_rows(frame=frame, refit=REFIT, caps=caps, plants={}, smoke=paths.IS_SMOKE)
    counts = train.group_by("series").agg(rows=pl.len())
    return {str(r["series"]): int(r["rows"]) for r in counts.iter_rows(named=True)}


def select() -> None:
    """Choose the two planted farms and write their `--plant` options."""
    inputs = [history_path(variant="unplanted", arm=a, seed=s) for a in ("D", "E") for s in SEEDS]
    stamp = stage_stamp(stage="select", inputs=inputs)
    if not paths.claim_outputs(outputs=[PLANTS_PATH], stamp=stamp):
        print(f"{PLANTS_PATH.name} exists with this stamp; kept", flush=True)
        return
    values = [
        parameters(variant="unplanted", arm=arm, seed=seed) for arm in ("D", "E") for seed in SEEDS
    ]
    farms = sorted(values[0])
    candidates = [f for f in farms if all(abs(v[f]) <= CANDIDATE_BOUND for v in values)]
    rows = training_rows(farms=farms)
    ranked = sorted(candidates, key=lambda f: (-rows[f], f))
    payload: dict[str, object] = {
        "unplanted_lambda": {f: [v[f] for v in values] for f in farms},
        "candidates": candidates,
        "training_rows": rows,
    }
    if len(ranked) < 2:
        payload |= {"first": None, "second": None, "plant_args": []}
        print("fewer than two candidate farms; the synthetic-farm check cannot run", flush=True)
    else:
        first, second = ranked[:2]
        payload |= {
            "first": first,
            "second": second,
            "plant_args": [f"{first}={1 / PLANT_FACTOR!r}", f"{second}={PLANT_FACTOR!r}"],
            "planted_lambda": {first: math.log(PLANT_FACTOR), second: -math.log(PLANT_FACTOR)},
        }
    paths.write_json(path=PLANTS_PATH, payload=payload)
    paths.stamp_outputs(outputs=[PLANTS_PATH], stamp=stamp)
    print(json.dumps(payload, indent=2), flush=True)


def compare() -> None:
    """Read the planted and two-start fits and write the verdict."""
    plants = json.loads(PLANTS_PATH.read_text())
    first, second = plants["first"], plants["second"]
    runs = [("unplanted", "D"), ("unplanted", "E"), ("c_start1", "C"), ("c_start2", "C")]
    if first is not None:
        runs += [("planted", "D"), ("planted", "E")]
    inputs = [PLANTS_PATH] + [
        history_path(variant=v, arm=a, seed=s) for v, a in runs for s in SEEDS
    ]
    stamp = stage_stamp(stage="compare", inputs=inputs)
    if not paths.claim_outputs(outputs=[VERDICT_PATH], stamp=stamp):
        print(f"{VERDICT_PATH.name} exists with this stamp; kept", flush=True)
        return
    arms: dict[str, dict[str, object]] = {}
    for arm in ("D", "E"):
        shifts = []
        for seed in SEEDS if first is not None else ():
            before = parameters(variant="unplanted", arm=arm, seed=seed)
            after = parameters(variant="planted", arm=arm, seed=seed)
            shifts.append((after[first] - before[first], after[second] - before[second]))
        passes = first is not None and all(a >= PASS_SHIFT and b <= -PASS_SHIFT for a, b in shifts)
        arms[arm] = {"shifts_first_second_by_seed": shifts, "passes": passes}
    gaps: dict[str, list[float]] = {}
    for seed in SEEDS:
        one = parameters(variant="c_start1", arm="C", seed=seed)
        two = parameters(variant="c_start2", arm="C", seed=seed)
        for farm, value in one.items():
            gaps.setdefault(farm, []).append(abs(value - two[farm]))
    not_identified = sorted(f for f, g in gaps.items() if all(v > TWO_START_GAP for v in g))
    verdict = {
        "first": first,
        "second": second,
        "arms": arms,
        "d_fits": bool(arms["D"]["passes"]),
        "c_two_start_gaps": gaps,
        "c_not_identified": not_identified,
    }
    paths.write_json(path=VERDICT_PATH, payload=verdict)
    paths.stamp_outputs(outputs=[VERDICT_PATH], stamp=stamp)
    print(json.dumps(verdict, indent=2), flush=True)


def main() -> None:
    """Run one stage behind the identifiability phase's review marker."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("select", "compare"), required=True)
    args = parser.parse_args()
    paths.require_marker(phase="identifiability")  # the smoke marker under the smoke folder
    select() if args.stage == "select" else compare()


if __name__ == "__main__":
    paths.guarded_main(main)
