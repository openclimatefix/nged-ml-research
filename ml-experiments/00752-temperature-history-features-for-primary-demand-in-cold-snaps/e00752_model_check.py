# ruff: noqa: E501
"""Experiment 752: CPU checks of the network with 16 extra weather-encoder inputs.

README. Builds the network of arm R1 (experiment 677's step-5 network) and of arm TH for the same seed
and checks that: R1 is experiment 591's `AuxLagMdn` itself; TH's first weather-encoder layer has 16
more input columns; every original weight of TH equals R1's for the same seed; the 16 new weights are
the same in two builds (paired initialisation, shared by TH and THP); the forward pass of TH on rows
whose 16 columns are zero equals R1's forward pass (the new columns start with no influence only
through the weights, so the equality holds exactly when the columns are zero); and the two networks'
outputs differ when the columns are not zero. PYTHONPATH: source `ml-experiments/00524*/env.sh`;
needs `torch`. Usage: `python e00752_model_check.py`.
"""

import e00574_model as mod  # ty: ignore[import-not-found]
import e00752_model as model
import torch  # ty: ignore[import-not-found]

N_PRIMARIES, N_KNOTS, N_B1, ROWS = 16, 9, 14, 64
GRID = 400
TABLE = torch.randn(N_PRIMARIES, GRID, 28, generator=torch.Generator().manual_seed(1))
"""A stand-in expected-input table: the columns that the lag path reads at a lag's own time."""


def build(*, n_new: int, seed: int) -> torch.nn.Module:
    """Return a seeded network."""
    torch.manual_seed(seed)
    net = model.make_network(
        n_primaries=N_PRIMARIES, stage="ft", n_knots=N_KNOTS, n_b1=N_B1, n_new=n_new
    )
    net.table = TABLE  # ty: ignore[invalid-assignment]
    last = net.mixer_ft[  # ty: ignore[not-subscriptable]
        -1
    ]  # the head starts at zero, so give it weights that make the output depend on the encoders
    last.weight.data = (  # ty: ignore[missing-attribute, missing-union-attribute]
        torch.randn(last.weight.shape, generator=torch.Generator().manual_seed(9)) * 0.3  # ty: ignore[missing-attribute, missing-union-attribute]
    )
    return net


def main() -> None:
    """Run the checks."""
    r1, th, th2 = build(n_new=0, seed=3), build(n_new=16, seed=3), build(n_new=16, seed=3)
    assert type(r1).__name__ == "AuxLagMdn", type(r1)
    w_r1, w_th = r1.weather[0].weight, th.weather[0].weight  # ty: ignore[not-subscriptable, missing-attribute, missing-union-attribute]
    assert w_th.shape[1] == w_r1.shape[1] + 16, (w_th.shape, w_r1.shape)
    assert torch.equal(w_th[:, : w_r1.shape[1]], w_r1), "original weights differ"
    assert torch.equal(w_th[:, w_r1.shape[1] :], th2.weather[0].weight[:, w_r1.shape[1] :]), (  # ty: ignore[not-subscriptable, missing-attribute, missing-union-attribute]
        "new weights differ between builds"
    )
    print(
        "weather encoder first layer",
        tuple(w_r1.shape),
        "->",
        tuple(w_th.shape),
        "; 16 new columns identical in two builds",
    )
    width = mod.TAU + 1 + N_B1
    gen = torch.Generator().manual_seed(0)
    x_old = torch.randn(ROWS, width, generator=gen)
    x_old[:, 43] = torch.randint(0, GRID, (ROWS,), generator=gen).float()
    x_old[:, 44] = torch.randint(-1, GRID, (ROWS,), generator=gen).float()
    primary = torch.randint(0, N_PRIMARIES, (ROWS,), generator=gen)
    th.eval()
    r1.eval()
    with torch.no_grad():
        out_r1 = r1(x_old, primary)
        zero = torch.zeros(ROWS, 16)
        out_th0 = th(torch.cat([x_old, zero], dim=1), primary)
        out_th1 = th(torch.cat([x_old, torch.randn(ROWS, 16, generator=gen)], dim=1), primary)
    a, b, c = (o if isinstance(o, torch.Tensor) else o[0] for o in (out_r1, out_th0, out_th1))
    assert torch.allclose(a, b, atol=1e-6), float((a - b).abs().max())
    print(
        "max abs output change",
        float((a - c).abs().max()),
        "n_b1",
        th.n_b1,
        "weather input width",
        th.weather[0].in_features,  # ty: ignore[not-subscriptable, missing-attribute, missing-union-attribute]
    )
    assert not torch.allclose(a, c, atol=1e-6), "non-zero TH columns changed nothing"
    print(
        "forward pass: zero TH columns equal R1 (max abs difference",
        float((a - b).abs().max()),
        "); non-zero columns change the output by",
        float((a - c).abs().max()),
    )
    print("MODEL CHECKS PASSED")


if __name__ == "__main__":
    main()
