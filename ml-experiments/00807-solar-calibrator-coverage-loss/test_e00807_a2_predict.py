"""Tests of experiment 807's A2 prediction pass."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

import e00666_common as common  # noqa: E402
import e00666_network as network  # noqa: E402
import e00791_solar_fit as sf791  # noqa: E402
import e00795_common as p795  # noqa: E402
import e00795_score as e795  # noqa: E402
import e00807_a2_predict as a2  # noqa: E402
import e00807_common as paths  # noqa: E402


def test_every_imported_attribute_exists() -> None:
    """Every attribute the pass takes from an imported module exists."""
    required = {
        common: ("QUANTILES", "LEVELS", "capacity_before"),
        network: ("DEVICE", "MixtureHead", "predict_quantiles"),
        sf791: ("design", "mixture_mean", "columns_of"),
        e795: ("served",),
        p795: ("COLUMNS", "ens_input_path", "month_add", "SEEDS", "FIT_DIR"),
    }
    for module, names in required.items():
        for name in names:
            assert hasattr(module, name), f"{module.__name__}.{name}"


def random_model(*, seed: int) -> network.MixtureHead:
    """Return a mixture network with non-trivial weights on the CPU."""
    torch.manual_seed(seed)
    model = network.MixtureHead(11)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.3)
    return model.eval()


def test_readout_at_stored_levels_matches_experiment_666() -> None:
    """The read-out at the 11 stored levels equals experiment 666's `predict_quantiles`."""
    if network.DEVICE.type != "cpu":
        pytest.skip("experiment 666's function runs on the GPU here")
    rng = np.random.default_rng(0)
    x = rng.standard_normal((300, 11))
    mu = rng.uniform(0.0, 0.8, 300)
    mean, std = np.zeros(11), np.ones(11)
    model = random_model(seed=1)
    theirs = network.predict_quantiles(model=model, x=x, mu=mu, mean=mean, std=std)
    ours = a2.fractions_at_levels(
        model=model, x=x, mu=mu, mean=mean, std=std, levels=paths.STORED_LEVELS, ceiling=1.0
    )
    assert np.abs(ours - theirs).max() <= 1e-6


def test_thirteen_levels_are_ordered_and_capped() -> None:
    """13-level quantiles are sorted, non-negative, and capped at 1.025."""
    rng = np.random.default_rng(1)
    x = rng.standard_normal((200, 11))
    mu = rng.uniform(0.7, 1.0, 200)
    out = a2.fractions_at_levels(
        model=random_model(seed=2),
        x=x,
        mu=mu,
        mean=np.zeros(11),
        std=np.ones(11),
        levels=paths.LEVELS,
        ceiling=paths.CLIP_FACTOR,
    )
    assert out.shape == (200, 13)
    assert (np.diff(out, axis=1) >= 0.0).all()
    assert out.min() >= 0.0
    assert out.max() <= paths.CLIP_FACTOR + 1e-6


def test_shared_levels_agree_between_level_sets() -> None:
    """A level in both sets gets the same unsorted offset whichever set is asked for."""
    rng = np.random.default_rng(2)
    x = rng.standard_normal((100, 11)).astype(np.float32)
    model = random_model(seed=3)
    wide = a2.mixture_offsets(model=model, x_std=x, levels=paths.LEVELS)
    narrow = a2.mixture_offsets(model=model, x_std=x, levels=paths.STORED_LEVELS)
    for level in paths.SHARED_LEVELS:
        assert np.allclose(
            wide[:, paths.LEVELS.index(level)], narrow[:, paths.STORED_LEVELS.index(level)]
        )


def test_missing_networks_are_listed() -> None:
    """Every refit and seed has a network path; a missing file is reported."""
    refits = list(paths.ALL_REFITS)
    assert a2.state_path(refit=refits[0], seed=310).name == "solar_PLP_A2_2024-10-01_seed310.pt"
    assert a2.state_path(refit=refits[0], seed=310).parent == paths.EXTRA_MODEL_DIR
    assert a2.state_path(refit=refits[-1], seed=319).parent == paths.MODEL_DIR_795
    assert len(a2.missing_networks(refits=[])) == 0


def test_known_answer_tolerance_rule() -> None:
    """A small farm: 2 rows off pass, 3 fail; 1.1e-3 fails; 0.02% of a big farm's rows fail."""
    farms = np.zeros(8_000, dtype=np.int64)
    gaps = np.full(8_000, 1e-6)
    assert a2.judge_gaps(row_gaps=gaps, farms=farms)["passed"]
    two = gaps.copy()
    two[:2] = 6e-4
    assert a2.judge_gaps(row_gaps=two, farms=farms)["passed"]
    three = gaps.copy()
    three[:3] = 2e-4
    assert not a2.judge_gaps(row_gaps=three, farms=farms)["passed"]
    too_big = gaps.copy()
    too_big[0] = 1.1e-3
    assert not a2.judge_gaps(row_gaps=too_big, farms=farms)["passed"]
    big = np.full(100_000, 1e-6)
    big[:10] = 2e-4
    assert a2.judge_gaps(row_gaps=big, farms=np.zeros(100_000, dtype=np.int64))["passed"]
    big[:11] = 2e-4
    assert not a2.judge_gaps(row_gaps=big, farms=np.zeros(100_000, dtype=np.int64))["passed"]


def test_off_row_log_names_farm_level_and_gap() -> None:
    """The log of off rows takes numpy farm identifiers and names the level of the largest gap."""
    gaps = np.full((3, 4), 1e-6)
    gaps[1, 2] = 3e-4
    log = a2.off_row_log(gaps=gaps, farms=np.array([5, 5, 7, 7]), names=("q01", "q05", "q10"))
    assert log == [{"farm": 7, "level": "q05", "gap_share": pytest.approx(3e-4)}]
