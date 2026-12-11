"""Find why experiment 745's stored WS20 fit differs from a same-day rerun (experiment 784).

For refit 2025-11-01 and seed 100, the stored network of experiment 745's arm WS20 holds the mean
and standard deviation of the 40-odd inputs and the constant (mean target) that its training rows
gave. Rebuilding those three from today's inputs separates two causes. If they match, the training
data are unchanged and the drift comes from the library or hardware that trained the network. If
they differ, the training data changed. The script then predicts with the stored network on
today's inputs and compares the quantiles with the stored forecast, which separates a change of
the prediction inputs from a change of the training.

    PYTHONPATH=<666>:<742>:<745>:<784> uv run --no-sync python e00784_drift_check.py
"""

import os
import sys
from datetime import UTC, datetime, timedelta

os.environ.setdefault("OMP_NUM_THREADS", "1")

import e00666_common as common
import e00666_network as network
import e00666_wind_fit as old
import e00745_common as paths  # ty: ignore[import-not-found]  # folder is on PYTHONPATH
import e00784_wind_fit as fit784
import numpy as np
import polars as pl
import torch  # ty: ignore[unresolved-import]
from studies.pv_dataset import wind_sites

REFIT = datetime(2025, 11, 1, tzinfo=UTC)
SEED = 100


def main() -> int:
    """Print the three comparisons and return 0.

    Returns:
        The process exit code.
    """
    sites_frame = wind_sites().sort("site")
    sites = sites_frame["site"].to_list()
    frame = fit784.load_cases(sites=sites_frame, folder=paths.wind_features_dir(inputs="WS"))
    cap = {
        r["site"]: common.capacity_before(
            time_series_id=r["time_series_id"], refit=REFIT, old_mw=r["effective_capacity_mw"]
        )
        for r in sites_frame.iter_rows(named=True)
    }
    scale = pl.col("site").replace_strict(
        {f: cap[f]["ratio"] for f in sites}, return_dtype=pl.Float64
    )
    train = fit784.train_rows(frame=frame, arm="Z210", refit=REFIT).with_columns(
        target=pl.col("actual_clean") / scale
    )
    cutoff = REFIT - timedelta(days=old.STOP_WINDOW_DAYS)
    is_fit = ((train["power_fcst_init_time"] < cutoff) & (train["valid_time"] < cutoff)).to_numpy()
    x = old.design(frame=train, sites=sites)
    mean, std = x[is_fit].mean(axis=0), np.maximum(x[is_fit].std(axis=0), 1e-6)
    constant = float(train["target"].to_numpy()[is_fit].mean())
    stored = torch.load(
        paths.DATA_DIR / "models" / "WS20" / f"wind_S_WS20_{REFIT:%Y-%m-%d}_seed{SEED}.pt",
        map_location=network.DEVICE,
        weights_only=True,
    )
    print(f"torch {torch.__version__}, device {network.DEVICE}")
    print(f"max |mean today - stored|: {np.abs(mean - np.asarray(stored['mean'])).max():.3e}")
    print(f"max |std today - stored|: {np.abs(std - np.asarray(stored['std'])).max():.3e}")
    print(f"constant today {constant:.9f}, stored {stored['constant']:.9f}")
    first_valid = pl.col("power_fcst_init_time") + timedelta(
        hours=common.RUN_TO_ORIGIN_HOURS - common.RUN_TO_PUBLICATION_HOURS
    )
    target = frame.filter(
        (pl.col("power_fcst_init_time") >= REFIT)
        & (pl.col("power_fcst_init_time") < old.next_month(day=REFIT))
        & (pl.col("valid_time") >= first_valid)
        & (pl.col("valid_time") < first_valid + timedelta(days=14))
    )
    model = network.MixtureHead(x.shape[1]).to(network.DEVICE)
    model.load_state_dict(stored["state"])
    model.eval()
    fraction = network.predict_quantiles(
        model=model,
        x=old.design(frame=target, sites=sites),
        mu=np.full(target.height, float(stored["constant"])),
        mean=np.asarray(stored["mean"]),
        std=np.asarray(stored["std"]),
    )
    new_mw = target["site"].replace_strict(
        {f: cap[f]["new_mw"] for f in sites}, return_dtype=pl.Float64
    )
    keys = ["time_series_id", "power_fcst_init_time", "valid_time"]
    mine = target.select(*keys).with_columns(
        **{q: pl.Series(fraction[:, i] * new_mw.to_numpy()) for i, q in enumerate(common.QUANTILES)}
    )
    theirs = pl.read_parquet(
        paths.fit_dir(arm="WS20") / f"refit={REFIT:%Y-%m-%d}_seed={SEED}.parquet"
    ).select(*keys, *common.QUANTILES)
    both = mine.join(theirs, on=keys, suffix="_stored", validate="1:1")
    worst = max(
        float(np.abs(both[q].to_numpy() - both[f"{q}_stored"].to_numpy()).max())
        for q in common.QUANTILES
    )
    print(f"stored network on today's inputs vs stored forecast: max |difference| {worst:.3e} MW")
    return 0


if __name__ == "__main__":
    sys.exit(main())
