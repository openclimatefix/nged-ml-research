"""Check experiment 811's pure functions on synthetic data, with no stored file and no GPU.

    PYTHONPATH=ml-experiments/00666-<slug>:ml-experiments/00745-<slug>:ml-experiments/00785-<slug>:\
ml-experiments/00811-<slug> .venv/bin/python ml-experiments/00811-*/e00811_selfcheck.py

The checks: the lead bands are half-open and cover 12 to 347.5 h; the new read-out at k = 1
reproduces experiment 666's `mixture_quantiles` on the shared levels; widening spreads the band;
the numpy PCHIP of the bundle's `reference_check.py` equals SciPy's; the order of the clamp, the
seed mean, and the second clamp; `choose_k`; and every branch of the verdict map.
"""

import importlib.util
from pathlib import Path
from types import ModuleType

import e00666_network as network  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00811_common as paths
import e00811_readout as readout
import e00811_scoring as scoring
import numpy as np
import torch  # ty: ignore[import-not-found]
from scipy.interpolate import PchipInterpolator


def load_reference_check() -> ModuleType:
    """Return the bundle's reference-check module, loaded from its file."""
    spec = importlib.util.spec_from_file_location(
        "reference_check", Path(__file__).with_name("e00811_bundle_reference_check.py")
    )
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def check_bands() -> None:
    """Edges 36, 84, and 168 h fall in one band only; 347.5 is in, 348 and 11.5 are out."""
    leads = np.array([11.5, 12.0, 35.5, 36.0, 83.5, 84.0, 167.5, 168.0, 347.5, 348.0])
    expected = [-1, 0, 0, 1, 1, 2, 2, 3, 3, -1]
    assert scoring.band_of(lead_hours=leads).tolist() == expected


def check_readout() -> None:
    """Match experiment 666's read-out on the shared levels and check widening."""
    torch.manual_seed(0)
    model = network.MixtureHead(16)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.2)
    model.eval()
    x = np.random.default_rng(0).normal(size=(200, 16))
    saved = readout.SavedState(
        state=model.state_dict(), mean=np.zeros(16), std=np.ones(16), constant=0.3
    )
    mine = readout.offsets(saved=saved, x=x, levels=paths.LEVELS, k=1.0)
    batch = {"x": torch.tensor(x, dtype=torch.float32), "mu": torch.full((200,), 0.3)}
    theirs = network.mixture_quantiles(model=model, batch=batch, ceiling=float("inf"))
    for i, level in enumerate(network.common.LEVELS):
        if level in paths.LEVELS:
            j = paths.LEVELS.index(level)
            worst = float(np.max(np.abs(np.maximum(0.3 + mine[:, j], 0.0) - theirs[:, i])))
            assert worst < 1e-6, (level, worst)
    wide = readout.offsets(saved=saved, x=x, levels=paths.LEVELS, k=1.3)
    assert (wide[:, -1] - wide[:, 0] >= mine[:, -1] - mine[:, 0] - 1e-12).all()
    assert (np.diff(mine, axis=1) >= -1e-12).all()


def check_order_of_operations() -> None:
    """A second clamp after the seed mean never changes a mean of values inside [0, cap]."""
    seeds = [np.array([[0.0, 0.5, 1.1]]), np.array([[0.2, 0.4, 0.9]])]
    per_seed = [readout.clamp_and_sort(quantiles=s, cap=1.025) for s in seeds]
    served = readout.clamp_and_sort(quantiles=np.mean(per_seed, axis=0), cap=1.025)
    assert served.max() <= 1.025
    assert np.allclose(served, [[0.1, 0.45, 0.9625]])


def check_pchip() -> None:
    """The reference check's numpy PCHIP equals SciPy's on uneven spacing."""
    rc = load_reference_check()
    x = np.array([0, 3, 6, 9, 12, 144.0, 150, 156, 162])
    y = np.random.default_rng(1).normal(size=(len(x), 4))
    targets = np.linspace(0, 162, 400)
    mine = rc.pchip(x=x, y=y, targets=targets)
    theirs = PchipInterpolator(x, y, axis=0)(targets)
    assert float(np.max(np.abs(mine - theirs))) < 1e-10


def check_choose_k_and_verdict() -> None:
    """The smallest k that reaches both targets is chosen, and every verdict branch is reached."""
    low = scoring.Misses(0.90, 0.05, 0.05, 0.015, 100)
    good = scoring.Misses(0.92, 0.04, 0.04, 0.007, 100)
    assert scoring.choose_k(by_k={1.0: low, 1.1: good, 1.2: good}) == 1.1
    assert scoring.choose_k(by_k={1.0: low}) is None
    ok = [0.9] * 4
    low_band = [0.9, 0.9, 0.9, 0.85]
    cases = [
        # pooled, bands, beats climatology, score gap within limit, verdict
        (scoring.Misses(0.915, 0, 0, 0.008, 1), ok, True, True, "supported"),
        (scoring.Misses(0.95, 0, 0, 0.008, 1), ok, True, True, "partly supported"),
        (scoring.Misses(0.95, 0, 0, 0.008, 1), low_band, True, True, "inconclusive"),
        (scoring.Misses(0.95, 0, 0, 0.008, 1), ok, True, False, "inconclusive"),
        (scoring.Misses(0.95, 0, 0, 0.008, 1), ok, False, False, "inconclusive"),
        (scoring.Misses(0.92, 0, 0, 0.008, 1), ok, False, True, "inconclusive"),
        (scoring.Misses(0.89, 0, 0, 0.008, 1), ok, True, True, "not supported"),
        (scoring.Misses(0.92, 0, 0, 0.02, 1), ok, True, True, "not supported"),
    ]
    for pooled, bands, beats, gap, want in cases:
        got = scoring.verdict(
            pooled=pooled,
            band_inside=bands,
            beats_climatology_every_band=beats,
            score_gap_within_limit=gap,
            gates_passed=True,
        )
        assert got == want, (pooled, bands, beats, gap, got, want)
    invalid = scoring.verdict(
        pooled=good,
        band_inside=ok,
        beats_climatology_every_band=True,
        score_gap_within_limit=True,
        gates_passed=False,
    )
    assert invalid == "invalid"


def check_misses() -> None:
    """Negative readings clip to zero and sit inside a band whose q05 is 0."""
    forecast = np.tile(np.array(paths.LEVELS), (3, 1)) * 0.0
    forecast[:, scoring.Q95] = 0.5
    forecast[:, scoring.Q99] = 0.7
    actual = np.array([-0.2, 0.6, 0.8])
    clipped = scoring.misses(actual=actual, forecast=forecast)
    raw = scoring.misses(actual=actual, forecast=forecast, clip_actual=False)
    assert clipped.below_q05 == 0.0
    assert abs(raw.below_q05 - 1 / 3) < 1e-12
    assert abs(clipped.above_q95 - 2 / 3) < 1e-12
    assert abs(clipped.above_q99 - 1 / 3) < 1e-12


def check_pchip_rule() -> None:
    """The WS-minus-WL contrast has the sign of "WS better is negative" and the 0.001 limit."""
    import e00811_report as report
    import polars as pl

    rng = np.random.default_rng(0)
    n = 4000
    actual = rng.uniform(0.0, 1.0, n)
    levels = len(paths.LEVELS)
    better = np.tile(np.linspace(0.0, 1.0, levels), (n, 1))
    worse = np.clip(better + 0.3, 0.0, 1.0)
    rows = pl.DataFrame({"band": rng.integers(0, 4, n), "actual": actual})
    blocks = np.arange(n) // 100
    contrast = report.paired_contrast(rows=rows, first=better, second=worse, blocks=blocks)
    assert contrast["pooled"][0] < 0, contrast
    assert set(report.pchip_verdicts(contrast=contrast).values()) == {"no worse"}
    reverse = report.paired_contrast(rows=rows, first=worse, second=better, blocks=blocks)
    assert reverse["pooled"][0] > 0.001, reverse
    assert set(report.pchip_verdicts(contrast=reverse).values()) == {"worse"}


def main() -> None:
    """Run every check."""
    for check in (
        check_bands,
        check_readout,
        check_order_of_operations,
        check_pchip,
        check_choose_k_and_verdict,
        check_misses,
        check_pchip_rule,
    ):
        check()
        print(f"{check.__name__}: ok", flush=True)


if __name__ == "__main__":
    main()
