# ruff: noqa: ANN001, ANN202, D103, E501, N812, PLR0912, PLR0915, PT018
"""Experiment 815: patch experiment 574's module with masked training and pattern scoring.

`install(e=..., arm=..., fold=...)` is called by `e00815_k1.py` after the recipe is set up.

- Arms A and B replace `e.train` with a copy of experiment 574's `train` that masks the weather
  columns of each batch (`e00815_mask.draw`, redrawn every epoch, one draw per run) and writes the
  missing-weather indicator. Validation rows are masked with a fixed draw (epoch -1).
- Every arm replaces `f.window_frame` so that the prediction pass also forecasts each scoring
  pattern, with the 11 stored levels and with the 13 delivery levels; `atomic_frame` of experiment
  574 writes each twin beside the arm's own file.
- Arm C is experiment 786's recipe: `e.train` is not replaced.
"""

import dataclasses
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Final

import e00397_models as base  # ty: ignore[import-not-found]
import e00815_mask as M  # ty: ignore[import-not-found]
import numpy as np
import polars as pl
import torch  # ty: ignore[import-not-found]
from contracts.common import DELIVERY_QUANTILES

PATTERNS: Final = ("whole", "cut24", "cut72", "cut120", "cut168", "cut240")
"""Scoring patterns besides full weather; `cut120` is the short run."""
N_DAYS: Final = 4000
STATE: dict = {}


def mixture_quantiles_at(*, levels, log_w, mean, std) -> torch.Tensor:
    """Return the quantiles of the mixture at `levels` by bisection.

    This is a copy of experiment 397's function with the levels given as an argument.
    """
    lv = torch.tensor(levels, dtype=mean.dtype, device=mean.device)
    w = log_w.exp()
    lo = torch.full((len(w), len(levels)), -base.Z_LIMIT, dtype=mean.dtype, device=mean.device)
    hi = torch.full_like(lo, base.Z_LIMIT)
    for _ in range(base.BISECTION_STEPS):
        mid = 0.5 * (lo + hi)
        z = (mid[..., None] - mean[:, None, :]) / (std[:, None, :] * float(np.sqrt(2.0)))
        cdf = (w[:, None, :] * 0.5 * (1.0 + torch.erf(z))).sum(-1)
        below = cdf < lv
        lo, hi = torch.where(below, mid, lo), torch.where(below, hi, mid)
    return 0.5 * (lo + hi)


def install(*, e, arm: str, fold) -> None:
    assert arm in {"C", "A", "B"}
    c, f = e.c, e.f
    original_train, original_apply = e.train, e.apply_dropout
    assert c.prep422.STEP_US == 1_800_000_000, "the grid step must be 30 minutes"
    month = fold.FINAL_MONTH
    grid_start_us = c.prep422.GRID_START_US
    step_us = c.prep422.STEP_US
    assert grid_start_us % (48 * step_us) == 0, "the grid must start at 00:00 UTC"
    doy_np = M.day_of_year_table(grid_start_us=grid_start_us, n_days=N_DAYS)
    fold_start_idx = int((c.us(t=fold.FINAL_START) - grid_start_us) // step_us)
    clim_file = Path(os.environ["E00677_ROOT"]) / "work_815" / "clim" / f"{month}.npz"
    STATE.update(arm=arm, doy=None, clim=None)

    def doy_tensor(device):
        if STATE["doy"] is None or STATE["doy"].device != torch.device(device):
            STATE["doy"] = torch.from_numpy(doy_np).to(device)
        return STATE["doy"]

    def valid_of(*, origin, x):
        steps = torch.round(x[:, M.LEAD_COL].double() * M.LEAD_SCALE_H * 2.0).long()
        return origin.long() + steps

    def fill_for(*, x, primary, origin):
        if arm != "B":
            return None
        return STATE["clim"].fill(
            primary=primary, valid_idx=valid_of(origin=origin, x=x),
            lead_h=(x[:, M.LEAD_COL] * M.LEAD_SCALE_H), doy_of_day=doy_tensor(x.device),
        )  # fmt: skip

    def mask_batch(*, x, primary, origin, seed, epoch):
        d = M.draw(primary=primary, origin=origin, seed=seed, epoch=epoch)
        return M.apply(x=x, d=d, fill=fill_for(x=x, primary=primary, origin=origin), indicator=True)

    # --- training ------------------------------------------------------------------------------
    if arm in {"A", "B"}:
        _refit_tensors = e.LagGpuMonth.refit_tensors

        def refit_tensors(self, *, refit, shift_z=None):
            STATE["target"] = torch.as_tensor(np.asarray(self.mr.target_idx[refit.index]))
            return _refit_tensors(self, refit=refit, shift_z=shift_z)

        e.LagGpuMonth.refit_tensors = refit_tensors
        _pretrain_b1 = e.pretrain_b1_columns

        def pretrain_b1_columns(*, month, pre):
            STATE["target"] = torch.as_tensor(np.asarray(pre.target_idx))
            return _pretrain_b1(month=month, pre=pre)

        e.pretrain_b1_columns = pretrain_b1_columns
        _apply_dropout = e.apply_dropout

        def apply_dropout(*, x, origin_idx, seed):
            STATE["origin"] = torch.as_tensor(np.asarray(origin_idx), device=x.device).long()
            return _apply_dropout(x=x, origin_idx=origin_idx, seed=seed)

        e.apply_dropout = apply_dropout

        def build_clim(*, x, p, is_val, origin, n_primaries, save):
            rows = (~is_val).nonzero().squeeze(1)
            xs = x[rows][:, :60].float()
            valid = valid_of(origin=origin[rows], x=xs)
            clim = M.Climatology.build(
                x=xs.cpu().numpy(), primary=p[rows].cpu().numpy(), valid_idx=valid.cpu().numpy(),
                lead_h=(xs[:, M.LEAD_COL] * M.LEAD_SCALE_H).cpu().numpy(),
                n_primaries=n_primaries, doy_of_day=doy_np, fold_start_idx=fold_start_idx,
            )  # fmt: skip
            if save:
                clim_file.parent.mkdir(parents=True, exist_ok=True)
                if clim_file.exists():
                    old = np.load(clim_file)
                    for name, new in (("mean", clim.mean), ("spread", clim.spread)):
                        assert np.allclose(old[name], new, atol=1e-5, equal_nan=True), (
                            f"climatology {name} differs between seeds"
                        )
                    assert np.isclose(float(old["empty"]), clim.empty_share), (
                        "climatology empty-cell share differs between seeds"
                    )
                else:
                    np.savez(clim_file, mean=clim.mean, spread=clim.spread, empty=clim.empty_share)
            print(
                f"climatology built from {len(rows):,} rows; empty cell share {clim.empty_share:.4f}",
                flush=True,
            )
            return clim.to_device(x.device)

        def train(
            *,
            model,
            x,
            z,
            w,
            p,
            is_val,
            seed,
            lr,
            max_epochs,
            fresh_lr,
            frozen,
            anchor,
            lam,
            device,
        ):
            """Experiment 574's `train` with weather masks on each batch (the rest is a verbatim copy)."""
            max_epochs = min(max_epochs, int(os.environ.get("E00815_SMOKE_EPOCHS", max_epochs)))
            origin = STATE["origin"]
            assert len(origin) == len(x), "origin index not aligned with the training rows"
            target = STATE["target"].to(device).long()
            assert len(target) == len(x), "target index not aligned with the training rows"
            assert bool((valid_of(origin=origin, x=x) == target).all()), (
                "the valid index from the lead column differs from the row's target index"
            )
            key = p.long() * 1_000_003 + origin
            runs = torch.unique(key)
            dr = M.draw(primary=runs // 1_000_003, origin=runs % 1_000_003, seed=seed, epoch=0)
            masked_share = float((dr.mode > 0).float().mean())
            whole_share = float((dr.mode == 1).float().sum() / max(1, int((dr.mode > 0).sum())))
            print(
                f"mask draw (gate G5): {len(runs):,} runs, masked share {masked_share:.4f}, whole-run share of masked {whole_share:.4f}",
                flush=True,
            )
            assert abs(masked_share - M.P_MASKED) < 0.015, "masked share of runs is not 50%"
            assert abs(whole_share - M.P_WHOLE) < 0.04, "whole-run share of masked runs is not 40%"
            if arm == "B":
                is_ft = model.stage == "ft"
                n_pri = int(model.embedding.num_embeddings)
                STATE["clim"] = build_clim(
                    x=x, p=p, is_val=is_val, origin=origin, n_primaries=n_pri,
                    save=is_ft and fresh_lr is None,
                )  # fmt: skip
            torch.manual_seed(seed)
            train_idx = torch.nonzero(~is_val).squeeze(1)
            val_idx = torch.nonzero(is_val).squeeze(1)
            generator = torch.Generator(device="cpu").manual_seed(seed)
            if len(val_idx) > c.VALIDATION_ROWS:
                pick = torch.randperm(len(val_idx), generator=generator)[: c.VALIDATION_ROWS]
                val_idx = val_idx[pick.to(device)]
            encoder_ids = {
                id(q) for part in (model.weather, model.datetime) for q in part.parameters()
            }
            if frozen:
                for part in (model.weather, model.datetime):
                    for q in part.parameters():
                        q.requires_grad_(False)
            fresh = list(model.mixer_ft.parameters()) if fresh_lr is not None else []
            fresh_ids = {id(q) for q in fresh}
            normal = [
                q for q in model.parameters()
                if id(q) not in fresh_ids and not (frozen and id(q) in encoder_ids)
            ]  # fmt: skip
            groups = [{"params": normal, "lr": lr}]
            if fresh:
                groups.append({"params": fresh, "lr": fresh_lr})
            optimiser = torch.optim.AdamW(groups, weight_decay=c.WEIGHT_DECAY)
            anchors = (
                {a: v.to(device) for a, v in anchor.items()}
                if anchor is not None and lam > 0
                else None
            )
            best, best_state, stale, epochs = float("inf"), None, 0, 0
            for epoch in range(max_epochs):
                model.train()
                if frozen:
                    model.weather.eval()
                    model.datetime.eval()
                order = train_idx[torch.randperm(len(train_idx), device=device)]
                order = order[: int(c.ROW_FRACTION * len(order))]
                for start in range(0, len(order), c.BATCH):
                    b = order[start : start + c.BATCH]
                    xb = mask_batch(x=x[b], primary=p[b], origin=origin[b], seed=seed, epoch=epoch)
                    nll = e.row_nll(out=model(xb, p[b]), z=z[b], p=p[b])
                    loss = (w[b] * nll).sum() / w[b].sum()
                    if hasattr(model, "penalty"):
                        loss = loss + model.penalty()
                    if anchors is not None:
                        loss = loss + lam * sum(
                            ((q - anchors[a]) ** 2).sum()
                            for a, q in model.named_parameters()
                            if q.requires_grad
                        )
                    optimiser.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), c.GRAD_CLIP)
                    optimiser.step()
                model.eval()
                with torch.no_grad():
                    val = float(
                        torch.cat(
                            [
                                e.row_nll(
                                    out=model(
                                        mask_batch(x=x[i], primary=p[i], origin=origin[i], seed=seed, epoch=-1),
                                        p[i],
                                    ),
                                    z=z[i], p=p[i],
                                )
                                for i in val_idx.split(c.BATCH * 2)
                            ]
                        ).mean()
                    )  # fmt: skip
                epochs = epoch + 1
                if val < best - 1e-5:
                    best, stale = val, 0
                    best_state = {a: v.detach().clone() for a, v in model.state_dict().items()}
                else:
                    stale += 1
                    if stale >= c.PATIENCE:
                        break
            assert best_state is not None
            model.load_state_dict(best_state)
            model.eval()
            for q in model.parameters():
                q.requires_grad_(True)
            return epochs, best

        e.train = train

    # --- scoring -------------------------------------------------------------------------------
    _prev = f.window_frame

    def masked_test(*, test, kind: str, device):
        x = torch.from_numpy(test.x).to(device)
        n = len(x)
        d = M.pattern(n=n, kind=kind, device=device)
        primary = torch.from_numpy(test.primary).to(device)
        origin = torch.from_numpy(np.asarray(test.origin_idx)).to(device)
        if arm == "B" and STATE["clim"] is None:
            old = np.load(clim_file)
            STATE["clim"] = M.Climatology(
                old["mean"], old["spread"], float(old["empty"])
            ).to_device(device)
        target = torch.from_numpy(np.asarray(test.target_idx)).to(device).long()
        assert bool((valid_of(origin=origin, x=x) == target).all()), (
            "valid index from the lead column differs"
        )
        fill = fill_for(x=x, primary=primary, origin=origin)
        out = M.apply(x=x, d=d, fill=fill, indicator=arm in {"A", "B"})
        keep = [
            i
            for i in range(x.shape[1])
            if i not in set(M.WEATHER_COLS) | {M.SHARE_COL, M.WHOLE_COL}
        ]
        assert bool((out[:, keep] == x[:, keep]).all()), (
            "a live column (calendar, sun, lead, lag, tau) changed (gate G4)"
        )
        if kind == "full":
            assert bool((out == x).all()), "the full pattern changed the matrix (gate G2)"
        return dataclasses.replace(test, x=out.cpu().numpy())

    def frame13(*, model, test, select, rows, device) -> pl.DataFrame:
        """Return the 13 delivery quantiles, as a fraction of capacity, of the selected rows (no widening)."""
        table = e.prep.primaries().select("primary", "time_series_id")
        idx = np.nonzero(select)[0]
        parts = []
        for a in range(0, len(idx), 65_536):
            sl = idx[a : a + 65_536]
            xb = torch.from_numpy(test.x[sl]).to(device)
            pb = torch.from_numpy(test.primary[sl]).to(device)
            with torch.no_grad():
                out = model(xb, pb)
                log_w, mean, std = base.mixture_parts(out=out.double(), components=c.COMPONENTS)
                q = mixture_quantiles_at(levels=DELIVERY_QUANTILES, log_w=log_w, mean=mean, std=std)
            mu = torch.from_numpy(rows.target_mean).to(device)[pb][:, None]
            sd = torch.from_numpy(rows.target_std).to(device)[pb][:, None]
            parts.append(torch.sort(q * sd + mu, dim=1).values.float().cpu().numpy())
        q = np.concatenate(parts)
        frame = pl.DataFrame(
            {
                "primary": test.primary[idx],
                "power_fcst_init_time": test.origin[idx],
                "valid_time": test.valid[idx],
            }
        ).with_columns(
            pl.col("power_fcst_init_time").cast(pl.Datetime("us", "UTC")),
            pl.col("valid_time").cast(pl.Datetime("us", "UTC")),
        )
        frame = frame.join(table, on="primary", how="left", maintain_order="left").drop("primary")
        names = [f"q{round(v * 100):02d}" for v in DELIVERY_QUANTILES]
        return frame.select(
            pl.col("time_series_id").cast(pl.Int32), "power_fcst_init_time", "valid_time"
        ).hstack(pl.DataFrame(q, schema=names, orient="row"))

    def window_frame(*, model, test, mr, lo, hi, flag, device):
        e.CTX[
            "variants"
        ] = {}  # the removed and aged lag twins of experiment 574 are not scored here
        frame = _prev(model=model, test=test, mr=mr, lo=lo, hi=hi, flag=flag, device=device)
        if frame is None:
            return None
        sel = (test.origin >= lo) & (test.origin < hi)
        extra = {
            "lv13_full": frame13(model=model, test=test, select=sel, rows=mr.base, device=device)
        }
        masked_test(test=test, kind="full", device=device)
        for kind in PATTERNS:
            tk = masked_test(test=test, kind=kind, device=device)
            extra[f"pat_{kind}"] = c.forecast_frame(
                model=model,
                outlier=False,
                test=tk,
                select=sel,
                rows=mr.base,
                widen=1.0,
                device=device,
            )
            extra[f"lv13_{kind}"] = frame13(
                model=model, test=tk, select=sel, rows=mr.base, device=device
            )
        e.CTX["extra"] = extra
        return frame

    if arm == "C":
        assert e.train is original_train and e.apply_dropout is original_apply, (
            "arm C must be experiment 786's recipe unchanged (gate G2)"
        )
    f.window_frame = window_frame
    e.window_frame = window_frame
    print(
        f"E00815 arm {arm} installed for month {month} at {datetime.now(UTC):%H:%M:%S}", flush=True
    )
