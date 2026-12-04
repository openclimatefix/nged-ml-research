# ruff: noqa: E501
"""Experiment 754's tests: run `python e00754_tests.py` (CPU only; set `E00754_DATA_DIR` to scratch).

1. Every attribute that the scripts take from another module exists.
2. The weather look-ahead: from the ENS summary files alone, the run time is at most the origin
   minus 9 hours for every origin of the five refits (a copy of experiment 731's
   `test_weather_lookahead`).
3. Known-answer tests of R (synthetic seeds with a known ratio of standard deviations), of d and
   D, and of the stratified pairing of blocks and seeds by refit.
4. The step statistic on a synthetic step.
5. The chain script's predict phase removes the train phase's markers of seeds 0 to 19, so seeds
   10 to 19 are forecast (experiment 704's `chain677.sh` globbed `s?.empty`, one digit only).
6. The training patch: the stage tag, the arm's schedule at stage `pre` only, and the history files.
7. The verdict rule on synthetic tables.
"""

import json
import os
import subprocess
import sys
import tempfile
from datetime import UTC, datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import e00754_common as paths
import e00754_stats as st
import numpy as np
import pytest

HERE = Path(__file__).resolve().parent


def test_imported_attributes() -> None:
    """Every attribute that the scripts take from another module exists."""
    import e00754_run
    import e00754_score
    import e00754_train

    paths.check_imports(attributes=e00754_score.IMPORTED_ATTRIBUTES)
    for module, names in (
        (e00754_train, ("install", "install_into", "train_loop", "learning_rate_at")),
        (st, ("contrast", "bca", "make_resamples", "pitman_morgan")),
    ):
        for name in names:
            assert hasattr(module, name), (module.__name__, name)
    assert os.environ.get("E00754_ARM", "") == e00754_run.ARM
    print("[1] every imported attribute exists", flush=True)


def test_weather_lookahead() -> None:
    """Assert, from the ENS summary files, run time <= origin - 9 h for every origin of the refits."""
    import polars as pl

    summary = next(paths.ML_EXPERIMENTS_DATA_DIR.glob("00607-*")) / "work" / "ens_summary"
    n, example = 0, None
    for refit in (*paths.HELD_IN, paths.HELD_OUT):
        day = datetime.fromisoformat(refit + "-01").replace(tzinfo=UTC)
        while f"{day:%Y-%m}" == refit:
            path = summary / f"init={day:%Y-%m-%d}.parquet"
            assert path.exists(), path
            frame = pl.scan_parquet(path).select("power_fcst_init_time", "valid_time").collect()
            origin = frame["power_fcst_init_time"].unique()
            assert origin.len() == 1, path
            origin_t = origin[0]
            assert origin_t == day + timedelta(hours=9), ("file name and rows disagree", path)
            assert day <= origin_t - timedelta(hours=9), (path, day, origin_t)
            assert frame["valid_time"].min() > origin_t - timedelta(hours=9), path
            example = example or (day, origin_t, path.name)
            n += 1
            day += timedelta(days=1)
    assert n == 30 + 28 + 30 + 30 + 31, n
    assert example is not None
    print(
        f"[2] weather look-ahead: {n} origins, run time <= origin - 9 h; example run "
        f"{example[0]:%Y-%m-%d %H:%M} UTC, origin {example[1]:%Y-%m-%d %H:%M} UTC",
        flush=True,
    )


def synthetic_group(
    *, values: list[np.ndarray], blocks: int = 4, rows_per_block: float = 100.0
) -> st.GroupData:
    """Return sums for which each seed's mean CRPS at a refit is exactly its value.

    The served forecast's per-block sum is the mean of the seeds' values (a stand-in that is
    linear in the seeds), so D has a known answer too.
    """
    crps, counts, served, jack, draw = [], [], [], [], []
    for v in values:
        count = np.full(blocks, rows_per_block)
        crps.append(v[:, None] * count[None, :])
        counts.append(count)
        served.append(np.full(blocks, v.mean()) * count)
        jack.append(
            np.stack([np.full(blocks, np.delete(v, i).mean()) * count for i in range(len(v))])
        )
        draw.append(np.stack([np.full(blocks, v.mean()) * count for _ in range(5)]))
    return st.GroupData(
        crps_block=crps, counts=counts, served_block=served, served_jack=jack, served_draw=draw
    )


def test_known_answers() -> None:
    """R, d, and D of synthetic seeds with known standard deviations and a known shift."""
    generator = np.random.default_rng(1)
    seeds = 150
    base = [generator.normal(0.0, 1.0, seeds) + 50.0, generator.normal(0.0, 1.0, seeds) + 100.0]
    base = [b / b.std(ddof=1) * 1.0 + off for b, off in zip(base, (50.0, 100.0), strict=True)]
    # an arm whose seeds, drawn independently, have half the spread within each refit and a shift of -0.1
    other = np.random.default_rng(2)
    arm = []
    for b in base:
        draw = other.normal(0.0, 1.0, seeds)
        arm.append((draw - draw.mean()) / draw.std(ddof=1) * 0.5 + b.mean() - 0.1)
    control = synthetic_group(values=base)
    candidate = synthetic_group(values=arm)
    full = st.spread_and_change(
        a=candidate,
        c=control,
        blocks=[np.ones((1, 4))] * 2,
        weights=[np.ones((1, seeds))] * 2,
    )
    assert np.isclose(np.exp(full[0][0]), 0.5, atol=1e-9), np.exp(full[0][0])
    assert np.isclose(full[1][0], -0.1, atol=1e-9), full[1][0]
    served = st.served_change(a=candidate, c=control, blocks=[np.ones((1, 4))] * 2)
    assert np.isclose(served[0], -0.1, atol=1e-9), served
    # a between-refit offset does not enter R: the offsets of 50 and 100 are within-refit constants
    resamples = st.make_resamples(
        n_blocks=[4, 4], n_seeds=[seeds, seeds], n_sets=[5, 5], resamples=2000, seed=7
    )
    result = st.contrast(a=candidate, c=control, resamples=resamples, level=0.9875, label="known")
    assert 0.4 < result["R_lower"] < 0.5 < result["R_upper"] < 0.65, result
    assert result["R_upper"] < 1.0
    assert result["d_lower"] < -0.1 < result["d_upper"], result
    assert np.allclose(result["refit_d"], [-0.1, -0.1], atol=1e-9), result["refit_d"]
    print(
        f"[3] known answers: R {result['R']:.3f} [{result['R_lower']:.3f}, {result['R_upper']:.3f}] "
        f"for a true 0.5; d {result['d']:+.3f} for a true -0.1; D {result['D']:+.3f}",
        flush=True,
    )


def nonlinear_group(*, values: list[np.ndarray], scale: float, blocks: int = 4) -> st.GroupData:
    """Return sums whose served CRPS falls with the number of distinct seeds averaged.

    The served CRPS of a seed set is `mean + scale / distinct seeds`, so a multiset drawn with
    replacement scores worse than the served forecast of all the distinct seeds.
    """
    count = np.full(blocks, 100.0)
    sets = st.served_sets(n_seeds=len(values[0]), sets=40, seed=11)
    distinct = np.array([len(set(row.tolist())) for row in sets], dtype=float)
    crps, counts, served, jack, draw = [], [], [], [], []
    for v in values:
        n = len(v)
        crps.append(v[:, None] * count[None, :])
        counts.append(count)
        served.append(np.full(blocks, v.mean() + scale / n) * count)
        jack.append(
            np.stack(
                [
                    np.full(blocks, np.delete(v, i).mean() + scale / (n - 1)) * count
                    for i in range(n)
                ]
            )
        )
        draw.append(np.stack([np.full(blocks, v.mean() + scale / k) * count for k in distinct]))
    return st.GroupData(
        crps_block=crps, counts=counts, served_block=served, served_jack=jack, served_draw=draw
    )


def test_served_change_resampling() -> None:
    """D's interval is finite, has positive width, and holds D of all the distinct seeds."""
    generator = np.random.default_rng(4)
    control = nonlinear_group(
        values=[generator.normal(50.0, 1.0, 20), generator.normal(100.0, 1.0, 20)], scale=3.0
    )
    candidate = nonlinear_group(
        values=[generator.normal(50.0, 0.5, 20) - 0.1, generator.normal(100.0, 0.5, 20) - 0.1],
        scale=1.5,
    )
    resamples = st.make_resamples(
        n_blocks=[4, 4], n_seeds=[20, 20], n_sets=[40, 40], resamples=2000, seed=9
    )
    result = st.contrast(a=candidate, c=control, resamples=resamples, level=0.9875, label="nl")
    assert np.isfinite([result["D"], result["D_lower"], result["D_upper"]]).all(), result
    assert result["D_upper"] > result["D_lower"], result
    assert result["D_lower"] < result["D"] < result["D_upper"], result
    assert abs(result["D_multiset_bias"]) > 1e-3, "the multisets must differ from the 20 seeds"
    print(
        f"[3c] D with a CRPS that depends on the distinct seeds: {result['D']:+.4f} "
        f"[{result['D_lower']:+.4f}, {result['D_upper']:+.4f}], multiset bias "
        f"{result['D_multiset_bias']:+.4f}",
        flush=True,
    )


def test_headline_groups() -> None:
    """The headline rows of a held-in refit hold 6 and 8 Primaries; D15 and D18 are left out."""
    import e00754_score as score

    original = paths.forecast_path

    def stored(*, arm: str, refit: str, seed: int) -> Path:
        _ = arm
        return paths.stored_fit_path(refit=refit, seed=seed)

    setattr(paths, "forecast_path", stored)  # noqa: B010
    try:
        (info,) = score.build_layout(refits=[paths.GATE_REFIT], smoke=False)
    finally:
        setattr(paths, "forecast_path", original)  # noqa: B010
    for g, expected in enumerate((6, 8)):
        labels = set(info.labels[info.group == g].tolist())
        assert len(labels) == expected, (g, sorted(labels))
    assert not {"D15", "D18"} & set(info.labels.tolist()), "D15 and D18 are not headline rows"
    print(
        "[3d] headline groups: 6 signed-MW and 8 MVA-only Primaries, D15 and D18 left out",
        flush=True,
    )


def test_stratified_pairing() -> None:
    """Each resample draws blocks and seeds within each refit, the same for every arm."""
    one = st.make_resamples(n_blocks=[5, 4], n_seeds=[20, 20], n_sets=[7, 7], resamples=50, seed=3)
    two = st.make_resamples(n_blocks=[5, 4], n_seeds=[20, 20], n_sets=[7, 7], resamples=50, seed=3)
    for r, (nb, ns) in enumerate(((5, 20), (4, 20))):
        assert one.blocks[r].shape == (50, nb)
        assert np.all(one.blocks[r].sum(axis=1) == nb), (
            "each resample draws as many blocks as the refit has"
        )
        assert np.all(one.seeds[r].sum(axis=1) == ns), "and as many seeds as the refit has"
        assert one.pairing[r].min() >= 0
        assert one.pairing[r].max() < 7
        assert np.array_equal(one.blocks[r], two.blocks[r])
        assert np.array_equal(one.seeds[r], two.seeds[r])
        assert np.array_equal(one.pairing[r], two.pairing[r])
    assert not np.array_equal(one.blocks[0][:, :4], one.blocks[1]), "refits draw independently"
    sets = st.served_sets(n_seeds=20, sets=1000, seed=5)
    assert sets.shape == (1000, 20)
    assert np.array_equal(sets, st.served_sets(n_seeds=20, sets=1000, seed=5))
    print("[3b] stratified pairing: counts per refit, determinism, shared across arms", flush=True)


def test_step_statistic() -> None:
    """The step statistic finds a synthetic step and none on a straight line."""
    import e00754_steps

    e00754_steps.check_known_answer()
    print("[4] step statistic known answer passed", flush=True)


def test_chain_glob() -> None:
    """The chain's predict phase removes the markers of seeds 0 to 19, not only 0 to 9."""
    text = (HERE / "e00754_chain.sh").read_text()
    code = "\n".join(ln.split("#")[0] for ln in text.splitlines())
    assert "s?.empty" not in code, "the one-digit glob is back"
    line = next(ln for ln in text.splitlines() if ln.strip().startswith("rm -f") and ".empty" in ln)
    command = line.split("#")[0].strip()
    assert "_d0_s*.empty" in command, command
    with tempfile.TemporaryDirectory(dir=os.environ["E00754_DATA_DIR"]) as tmp:
        fits = Path(tmp) / "arms" / "k1_5w_sp1" / "work" / "fits" / "P5"
        fits.mkdir(parents=True)
        for seed in range(20):
            (fits / f"2025-11_d0_s{seed}.empty").touch()
        subprocess.run(
            ["bash", "-c", command],
            check=True,
            env={"R": tmp, "M": "2025-11", "PATH": "/usr/bin:/bin"},
        )
        left = sorted(p.name for p in fits.glob("*.empty"))
        assert left == [], left
    print(
        "[5] chain: predict phase removes the markers of seeds 0 to 19 (so seeds 10 to 19 run)",
        flush=True,
    )


def fake_module(*, max_epochs: int = 60) -> SimpleNamespace:
    """Return a stand-in for experiment 574's module, with the names the patch uses."""
    import e00754_train as t

    constants = SimpleNamespace(
        PRETRAIN_LR=5e-4, MAX_EPOCHS=max_epochs, VALIDATION_ROWS=10_000, WEIGHT_DECAY=1e-3,
        ROW_FRACTION=0.5, BATCH=256, GRAD_CLIP=1.0, PATIENCE=2,
    )  # fmt: skip
    e = SimpleNamespace(c=constants, W=Path())
    e.row_nll = lambda *, out, z, p: (out - z) ** 2
    data = t.toy_data()
    calls: list[str] = []

    def train(**kwargs: object) -> tuple[int, float]:
        raise AssertionError(kwargs)

    e.train = train

    def run_stage(name: str, lr: float) -> tuple[int, float]:
        calls.append(name)
        return e.train(  # global lookup, as experiment 574's functions do
            model=t.Toy(), x=data["x"], z=data["z"], w=data["w"], p=data["p"],
            is_val=data["is_val"], seed=0, lr=lr, max_epochs=max_epochs, fresh_lr=None,
            frozen=False, anchor=None, lam=0.0, device="cpu",
        )  # fmt: skip

    e.pretrain_wt = lambda: run_stage("pre", 5e-4)
    e.step2 = lambda: run_stage("step2", 5e-4)
    e.fine_tune = lambda: run_stage("ft", 2e-4)
    e.calls = calls
    return e


def test_training_patch() -> None:
    """Arms set the schedule at stage `pre` only; every stage writes its history."""
    import e00754_train as t

    os.environ["E00677_MONTH"] = "2025-11"
    os.environ.pop("E00677_PHASE", None)
    outcomes = {}
    for arm in ("C", "CD", "LQ"):
        e = fake_module()
        t.install_into(e=e, arm=arm)  # ty: ignore[invalid-argument-type]
        outcomes[arm] = {name: getattr(e, name)() for name in ("pretrain_wt", "step2", "fine_tune")}
        for stage in ("pre", "step2", "ft"):
            record = json.loads(
                paths.history_path(arm=arm, stage=stage, refit="2025-11", seed=0).read_text()
            )
            assert record["arm"] == arm
            assert len(record["records"]) == record["epochs"]
            if stage == "pre":
                assert record["rate"] == paths.ARMS[arm].rate, (arm, record["rate"])
                assert record["schedule"] == paths.ARMS[arm].schedule
                assert record["keep"] == paths.ARMS[arm].keep
            else:
                assert record["schedule"] == "constant", (arm, stage)
                assert record["keep"] == "best", (arm, stage)
                assert record["rate"] in {5e-4, 2e-4}
        pre = json.loads(
            paths.history_path(arm=arm, stage="pre", refit="2025-11", seed=0).read_text()
        )
        if arm == "CD":
            assert pre["epochs"] == 60 == pre["kept_epoch"], pre["epochs"]
            assert pre["records"][-1]["rate_end"] < 1e-5
    # train called outside every stage raises
    e = fake_module()
    t.install_into(e=e, arm="C")
    with pytest.raises(RuntimeError, match="outside"):
        e.train(seed=0, lr=5e-4, max_epochs=60)
    # arm PF refuses to pre-train
    e = fake_module()
    t.install_into(e=e, arm="PF")
    with pytest.raises(RuntimeError, match="never pre-trains"):
        e.pretrain_wt()
    print(
        "[6] training patch: stage tags, schedule at stage pre only, histories written", flush=True
    )


def row(arm: str, group: str, **bounds: object) -> dict[str, object]:
    """Return one candidate-arm table row for the verdict test."""
    base = {
        "R": 1.0, "R_lower": 0.9, "R_upper": 1.1, "d": 0.0, "d_lower": -0.02, "d_upper": 0.02,
        "D": 0.0, "D_lower": -0.02, "D_upper": 0.02, "refit_d": [0.0, 0.0, 0.0, 0.0],
    }  # fmt: skip
    return {"arm": arm, "group": group, **base, **bounds}


def test_verdict() -> None:
    """The ordered verdict rule on synthetic tables."""
    import e00754_score as s

    better = {"R": 0.6, "R_lower": 0.5, "R_upper": 0.8, "d": -0.04, "d_lower": -0.06,
              "d_upper": -0.01, "D": -0.04, "D_lower": -0.06, "D_upper": -0.01,
              "refit_d": [-0.04, -0.03, -0.05, 0.01]}  # fmt: skip
    wide = {"R_lower": 0.6, "R_upper": 1.6, "d_lower": -0.2, "d_upper": 0.2, "D_lower": -0.2,
            "D_upper": 0.2}  # fmt: skip
    grows = {"R": 1.5, "R_lower": 1.3, "R_upper": 1.8}
    flat = {}
    table = [
        row("CD", "six", **better),
        row("CD", "eight", **better),
        row("LQ", "six", **wide),
        row("LQ", "eight", **wide),
    ]
    assert s.decide(table=table) == "supported"
    only_spread = {
        **better,
        "d": 0.0,
        "d_lower": -0.02,
        "d_upper": 0.02,
        "D_lower": -0.02,
        "D_upper": 0.02,
        "D": 0.0,
    }
    table = [
        row("CD", "six", **only_spread),
        row("CD", "eight", **wide),
        row("LQ", "six", **wide),
        row("LQ", "eight", **wide),
    ]
    assert s.decide(table=table) == "inconclusive", s.decide(table=table)
    table = [
        row("CD", "six", **only_spread),
        row("CD", "eight", **only_spread),
        row("LQ", "six", **wide),
        row("LQ", "eight", **wide),
    ]
    assert s.decide(table=table) == "partly supported"
    table = [row(a, g, **grows) for a in ("CD", "LQ") for g in ("six", "eight")]
    assert s.decide(table=table) == "refuted"
    table = [row(a, g, **flat) for a in ("CD", "LQ") for g in ("six", "eight")]
    assert s.decide(table=table) == "not supported"
    print(
        "[7] verdict rule: supported, partly supported, inconclusive, refuted, not supported",
        flush=True,
    )


def main() -> None:
    """Run every test; exit non-zero on the first failure."""
    if "E00754_DATA_DIR" not in os.environ:
        print("set E00754_DATA_DIR to a scratch folder whose name contains 754", file=sys.stderr)
        sys.exit(2)
    for test in (
        test_imported_attributes,
        test_known_answers,
        test_stratified_pairing,
        test_served_change_resampling,
        test_headline_groups,
        test_step_statistic,
        test_chain_glob,
        test_training_patch,
        test_verdict,
        test_weather_lookahead,
    ):
        test()
    print("ALL EXPERIMENT 754 TESTS PASSED", flush=True)


if __name__ == "__main__":
    main()
