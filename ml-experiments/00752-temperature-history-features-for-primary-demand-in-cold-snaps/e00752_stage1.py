# ruff: noqa: E501, PT018
"""Experiment 752: stage 1 (ERA5 pre-training) with the 16 temperature-history columns, and shared helpers.

README. `pretrain_arm` is a copy of experiment 735 part 2's `e00735b_stage1.pretrain_arm`, which is
a copy of `e00574_fit.pretrain_wt`. It differs in three places that the comments mark with `E752`:
the pre-training matrix has 16 trailing columns (`ThSource.stage1_raw`, standardised with the
statistics that the same function fits on the fold's real stage-1 rows and writes to
`work/stats/TH/<month>.npz`); the network, tables, and loss history come from the caller; and a smoke
run caps the epochs. The module takes the patched module of experiment 574 as an argument (`e`),
because that module parses the command line when it is imported.

The module also holds `History` (per-epoch mean training and validation loss), `write_json`, the
stage tag (`write_stage_tag`, `check_stage_tag`: the arm, the statistics, and the sha256 of the weather
encoder's whole state), and `gate_stage`, which records the tensors that reach the weather encoder on
real rows. The weather encoder is frozen in stages 2 and 3, so its state must equal stage 1's; its
first layer is the one that holds the 16 new columns' weights. PYTHONPATH: source
`ml-experiments/00524*/env.sh` from the worktree root.
"""

import hashlib
import json
import time
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Final

import e00574_model as mod  # ty: ignore[unresolved-import]
import e00752_features as f
import e00752_model as model_mod
import e00752_rows as rows_mod
import numpy as np
import torch  # ty: ignore[unresolved-import]

GATE_ROWS: Final = 2048
"""Rows in the gate's training batch and validation batch."""
GATE_SEED: Final = 752
"""Seed of the random choice of the gate's rows."""
N_NEW: Final = f.N_TH


class History:
    """Per-epoch mean training and validation negative log-likelihood, recorded from the row loss."""

    def __init__(self) -> None:
        """Start empty."""
        self.rows: list[dict[str, float]] = []
        self.in_val = False
        self.tr: torch.Tensor | None = None
        self.va: torch.Tensor | None = None
        self.tr_n = 0
        self.va_n = 0

    def reset(self) -> None:
        """Forget the recorded epochs."""
        self.rows = []
        self.in_val = False
        self.tr = self.va = None
        self.tr_n = self.va_n = 0

    def add(self, *, nll: torch.Tensor) -> None:
        """Add one batch's row losses; training batches have gradients on, validation batches do not."""
        d = nll.detach().double()
        if torch.is_grad_enabled():
            if self.in_val:
                self.close()
            self.tr = d.sum() if self.tr is None else self.tr + d.sum()
            self.tr_n += d.numel()
        else:
            self.in_val = True
            self.va = d.sum() if self.va is None else self.va + d.sum()
            self.va_n += d.numel()

    def close(self) -> None:
        """Close the epoch that is open."""
        assert self.tr is not None and self.va is not None
        self.rows.append(
            {
                "train_nll_unweighted": float(self.tr) / self.tr_n,
                "val_nll": float(self.va) / self.va_n,
            }
        )
        self.in_val = False
        self.tr = self.va = None
        self.tr_n = self.va_n = 0

    def finish(self) -> tuple[list[dict[str, float]], int]:
        """Return the epochs and the 1-based epoch that experiment 574's early-stopping rule stores."""
        if self.in_val:
            self.close()
        best, chosen = float("inf"), -1
        for i, r in enumerate(self.rows):
            if r["val_nll"] < best - 1e-5:
                best, chosen = r["val_nll"], i
        return self.rows, chosen + 1


def write_json(*, path: Path, payload: dict[str, Any]) -> None:
    """Write a JSON file atomically."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=1, default=str))
    tmp.rename(path)


def stats_sha(*, mean: np.ndarray, std: np.ndarray) -> str:
    """Return the sha256 of the standardisation statistics."""
    return hashlib.sha256(
        np.ascontiguousarray(mean).tobytes() + np.ascontiguousarray(std).tobytes()
    ).hexdigest()


def write_stage_tag(*, path: Path, arm: str, model: Any, source: rows_mod.ThSource | None) -> None:
    """Write the arm, the statistics hash, and the weather encoder's hash beside a stage-1 checkpoint."""
    write_json(
        path=path,
        payload={
            "arm": arm,
            "weather_state_sha256": model_mod.weather_sha(model=model),
            "stats_sha256": None if source is None else stats_sha(mean=source.mean, std=source.std),  # ty: ignore[invalid-argument-type]
        },
    )


def check_stage_tag(*, path: Path, arm: str, model: Any, source: rows_mod.ThSource | None) -> None:
    """Raise unless the weather encoder and the statistics equal stage 1's (after a load, and after training)."""
    assert path.exists(), ("the stage-1 tag is missing", str(path))
    tag = json.loads(path.read_text())
    assert tag["arm"] == arm, (tag["arm"], arm)
    assert tag["weather_state_sha256"] == model_mod.weather_sha(model=model), (
        "the weather encoder differs from stage 1's"
    )
    if source is not None:
        assert source.mean is not None and source.std is not None, "the statistics are not fitted"
        assert tag["stats_sha256"] == stats_sha(mean=source.mean, std=source.std), (
            "statistics differ"
        )


def _recorder(*, seen: list[np.ndarray]) -> Any:
    """Return a forward pre-hook that appends the tensor reaching the module."""

    def hook(_module: Any, args: tuple) -> None:
        seen.append(args[0].detach().cpu().numpy().copy())

    return hook


def gate_stage(
    *, model: Any, x: torch.Tensor, primary: torch.Tensor, is_val: torch.Tensor, stage: int,
    month: str, seed: int, out_dir: Path, arm: str, n_rows: int = GATE_ROWS,
) -> dict[str, Any]:  # fmt: skip
    """Check, on real rows, the tensors that reach the weather encoder, and write them to a JSON file.

    For one training batch and one validation batch, a forward pre-hook on `model.weather` reads the
    encoder's input. On the first call (the row), an arm with the columns must show the 16 columns
    equal to `x[:, 60:76]`, with more than one distinct value on the training batch; on later calls (the
    lag paths) the 16 slots must hold zeros. An arm without the columns must show an input of 7 plus
    the embedding plus the 14 B1 columns. The file `checks_stage_<stage>_<month>_s<seed>.json` holds
    the number of distinct values, the minimum, the maximum, and the share of non-zero values of
    each column, and the encoder's input width.
    """
    assert len(x) == len(primary) == len(is_val), (len(x), len(primary), len(is_val))
    width = model.weather[0].in_features
    emb_dim = model.embedding.embedding_dim
    n_new = N_NEW if arm != "R1" else 0
    assert width == 7 + emb_dim + 14 + n_new, ("encoder input width", width, arm)
    rng = np.random.default_rng(GATE_SEED)
    was_training = model.training
    model.eval()
    batches: dict[str, Any] = {}
    start = mod.TAU + 1 + 14
    try:
        for batch, mask in (("train", ~is_val), ("val", is_val)):
            pool = torch.nonzero(mask).squeeze(1).cpu().numpy()
            if not len(pool):
                batches[batch] = {"n_rows": 0}
                continue
            rows = np.sort(rng.choice(pool, size=min(n_rows, len(pool)), replace=False))
            idx_t = torch.from_numpy(rows).to(x.device)
            seen: list[np.ndarray] = []
            hook = model.weather.register_forward_pre_hook(_recorder(seen=seen))
            try:
                with torch.no_grad():
                    model(x[idx_t], primary[idx_t])
            finally:
                hook.remove()
            assert seen, "the weather encoder was not called"
            entry: dict[str, Any] = {"n_rows": len(rows), "calls": len(seen), "input_width": width}
            if n_new:
                xb = x[idx_t].cpu().numpy()
                first = seen[0][:, -n_new:]
                assert np.array_equal(first, xb[:, start : start + n_new]), (
                    arm, stage, "the encoder's TH columns differ from the row's columns",
                )  # fmt: skip
                for later in seen[1:]:
                    assert not later[:, -n_new:].any(), (
                        arm,
                        stage,
                        "a lag path carries non-zero TH columns",
                    )
                entry["columns"] = [
                    {
                        "column": name, "distinct": len(np.unique(first[:, j])),
                        "min": float(first[:, j].min()), "max": float(first[:, j].max()),
                        "share_nonzero": float((first[:, j] != 0).mean()),
                    }
                    for j, name in enumerate(f.TH_COLUMNS)
                ]  # fmt: skip
                if batch == "train":
                    assert all(float(c["distinct"]) > 1 for c in entry["columns"]), (
                        arm,
                        stage,
                        "a column is constant",
                    )
            batches[batch] = entry
    finally:
        model.train(was_training)
    payload = {
        "arm": arm,
        "stage": stage,
        "month": month,
        "seed": seed,
        "n_new": n_new,
        "batches": batches,
    }
    write_json(path=out_dir / f"checks_stage_{stage}_{month}_s{seed}.json", payload=payload)
    return payload


def pretrain_arm(  # noqa: PLR0915
    *, e: Any, months: list[str], seeds: list[int], device: str, arm: str, history_dir: Path,
    smoke: bool, code_hash: str, checks_dir: Path, stats_dir: Path, check_b1_stats: Callable[[str], None],
    source_for: Callable[[str], rows_mod.ThSource | None],
) -> None:  # fmt: skip
    """Pre-train the arm's network on each fold's ERA5 rows, with the arm's 16 columns.

    Args:
        e: The patched module of experiment 574, with `new_model`, `W`, and `row_nll` set by the runner.
        months: The refit months.
        seeds: The seeds.
        device: `cuda` (or `cpu` for a test).
        arm: `R1`, `TH`, or `THP`.
        history_dir: Where the per-epoch loss history of each seed is written.
        smoke: Cap every pre-training at one epoch.
        code_hash: The code hash that is recorded beside each history file.
        checks_dir: Where the stage-1 gate writes its JSON file of each seed.
        stats_dir: Where the fold's TH statistics are written (`<month>.npz`).
        check_b1_stats: Called with the month right after the B1 statistics are written.
        source_for: Returns the month's `ThSource` (None for R1).
    """
    assert e.SPEC.pretrain_from != "V3D5"
    c, k, r448, d560, lg = e.c, e.k, e.r448, e.d560, e.lg
    clean = c.clean_stack()
    first_us, step_us = c.prep422.GRID_START_US, c.prep422.STEP_US
    assert first_us == int(f.GRID_START.timestamp() * 1e6) and step_us == 1_800_000_000
    first_new = mod.b1_cols(n_b1=e.N_B1).stop
    hist = History()
    inner_row_nll = e.row_nll

    def row_nll_recorded(*, out: torch.Tensor, z: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
        nll = inner_row_nll(out=out, z=z, p=p)
        hist.add(nll=nll)
        return nll

    for month in months:
        todo = [s for s in seeds if not (e.pretrained_dir() / f"{month}_s{s}.pt").exists()]
        if not todo:
            continue
        e.PRETRAINING["on"] = True
        mr = k.build_month(month=month, clean=clean)
        e.PRETRAINING["on"] = False
        refit_t = c.month_start(month=month)
        pre = r448.pretrain_rows(rows=mr.base, refit=refit_t, clean=clean)
        assert pre.x.shape[1] == 37
        latest = datetime.fromtimestamp((pre.target_idx.max() * step_us + first_us) / 1e6, UTC)
        assert latest <= refit_t - c.regimes.REFIT_CUTOFF_AGE, (latest, refit_t)
        print(
            f"{month}: pretraining rows {len(pre.x):,}; latest valid {latest.isoformat()}",
            flush=True,
        )
        blk = e.block_of(
            clean=clean, primary=pre.primary, target_idx=pre.target_idx, origin_idx=pre.origin_idx
        )
        ecols, origin = d560.raw_table(source="pre", cache=e.W560 / "expected")
        table_pre = torch.from_numpy(
            d560.standardised_table(cols=ecols, standardiser=mr.base.standardiser)
        ).to(device)
        del ecols
        e.CTX["table_pre"] = table_pre
        n_in = (
            e.N_LAG_INPUTS + (1 if e.SPEC.columns else 0) + e.N_B1 + (N_NEW if arm != "R1" else 0)
        )
        x_gpu = torch.empty((len(pre.x), n_in), dtype=torch.float32, device=device)
        for a in range(0, len(pre.x), 1_000_000):
            x_gpu[a : a + 1_000_000, :37] = torch.from_numpy(pre.x[a : a + 1_000_000]).to(device)
        if e.SPEC.columns:
            tau = e.WT.rows(kind="era5", primary=pre.primary, origin_idx=pre.origin_idx, valid_idx=pre.target_idx, null=False)  # fmt: skip
            x_gpu[:, e.N_LAG_INPUTS] = torch.from_numpy(tau[:, 0]).to(device)
        if e.SPEC.b1:
            extra_b1 = e.pretrain_b1_columns(month=month, pre=pre)
            assert extra_b1.shape == (len(pre.x), e.N_B1) and np.isfinite(extra_b1).all()
            check_b1_stats(month)
            x_gpu[:, mod.b1_cols(n_b1=e.N_B1)] = torch.from_numpy(extra_b1).to(device)
            del extra_b1
        # >>> E752 BEGIN (the 16 temperature-history columns, standardised with this fold's stage-1 statistics)
        valid_us = first_us + pre.target_idx.astype(np.int64) * step_us
        source = source_for(month)
        if source is not None:
            real = source.stage1_raw(primary=pre.primary, target_idx=pre.target_idx, real=True)
            source.fit(raw=real)
            source.save_stats(path=stats_dir / f"{month}.npz")
            del real
            raw = source.stage1_raw(primary=pre.primary, target_idx=pre.target_idx)
            block = source.scale(raw=raw)
            del raw
            x_gpu[:, first_new : first_new + N_NEW] = torch.from_numpy(block).to(device)
            e.CHECK["months"].setdefault(month, {})["th_pretrain"] = {
                "non_zero_share": dict(zip(f.TH_COLUMNS, (block != 0).mean(axis=0).round(4).tolist(), strict=True)),
                "unfilled_rows": int(source.unfilled["stage1"]),
            }  # fmt: skip
            print(month, "stage-1 TH columns appended; unfilled", source.unfilled, flush=True)
            del block
        # <<< E752 END
        stub = np.zeros((min(2_000_000, len(blk)), e.N_LAG_INPUTS), np.float32)
        stub[:, 37:] = blk[: len(stub)]
        ex = lg.check_lag_ages(
            x=stub, origin_us=first_us + pre.origin_idx[: len(stub)] * step_us,
            primary=pre.primary[: len(stub)], origin_tab=np.asarray(origin), cap_hours=e.CAP_HOURS, label=f"{month} pretrain",
        )  # fmt: skip
        del stub
        e.CHECK["months"][month]["lag_example_pretrain"] = ex
        z = (pre.y - mr.base.target_mean[pre.primary]) / mr.base.target_std[pre.primary]
        t = {
            "z": torch.from_numpy(z.astype(np.float32)).to(device), "w": torch.ones(len(pre.y), device=device),
            "p": torch.from_numpy(pre.primary).to(device), "v": torch.from_numpy(pre.is_val).to(device),
        }  # fmt: skip
        n_primaries = len(mr.base.target_mean)
        origin_idx = pre.origin_idx
        del pre, mr
        for seed in todo:
            started = time.monotonic()
            for a in range(0, len(blk), 1_000_000):
                x_gpu[a : a + 1_000_000, 37 : e.N_LAG_INPUTS] = torch.from_numpy(
                    blk[a : a + 1_000_000]
                ).to(device)
            share = e.apply_dropout(x=x_gpu, origin_idx=origin_idx, seed=seed)
            torch.manual_seed(seed)
            model = e.new_model(n_primaries=n_primaries, stage="pre").to(device)
            gate_stage(
                model=model, x=x_gpu, primary=t["p"], is_val=t["v"], stage=1, month=month, seed=seed,
                out_dir=checks_dir, arm=arm,
            )  # fmt: skip
            hist.reset()
            e.row_nll = row_nll_recorded
            try:
                epochs, best = e.train(
                    model=model, x=x_gpu, z=t["z"], w=t["w"], p=t["p"], is_val=t["v"], seed=seed,
                    lr=c.PRETRAIN_LR, max_epochs=1 if smoke else c.MAX_EPOCHS, fresh_lr=None,
                    frozen=False, anchor=None, lam=0.0, device=device,
                )  # fmt: skip
            finally:
                e.row_nll = inner_row_nll
            rows, stored_epoch = hist.finish()
            assert len(rows) == epochs, (len(rows), epochs)
            assert abs(rows[stored_epoch - 1]["val_nll"] - best) < 1e-4, (
                rows[stored_epoch - 1],
                best,
            )
            write_json(
                path=history_dir / f"{month}_s{seed}.json",
                payload={
                    "arm": arm, "stage": 1, "code_hash": code_hash, "epochs_run": epochs,
                    "stored_epoch": stored_epoch, "val_nll": best, "history": rows,
                },
            )  # fmt: skip
            target = e.pretrained_dir() / f"{month}_s{seed}.pt"
            target.parent.mkdir(parents=True, exist_ok=True)
            write_stage_tag(
                path=target.with_suffix(".tag.json"), arm=arm, model=model, source=source
            )
            tmp = target.with_suffix(".tmp")
            torch.save(model.state_dict(), tmp)
            tmp.rename(target)
            print(f"  pretrain {arm} {month} s{seed}: {epochs} epochs, val NLL {best:.4f}, {time.monotonic() - started:.0f} s, dropout {share}", flush=True)  # fmt: skip
        del t, x_gpu, blk, valid_us
        e.CTX.pop("table_pre", None)
        torch.cuda.empty_cache()
