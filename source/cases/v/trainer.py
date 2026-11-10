# ========================================================================================
# TRAINING LOOP, bf16 VARIANT   —   the recipe that produced the vertex-only checkpoint
# ========================================================================================
"""Training with bf16 autocast for config_v.toml and VARIANT=v.

Mixed-precision training with bfloat16, incidence-matrix products and target decomposition
computed in 32-bit floating point.

The shared training loop supplies argument parsing, data loading, losses, scheduling,
checkpoint saving, and logging. main() temporarily selects this module's epoch functions."""
# __deployment_path_bootstrap__
import os as _o, sys as _s
_ROOT = _o.path.dirname(_o.path.abspath(__file__))
while _ROOT != _o.path.dirname(_ROOT) and not _o.path.isfile(
        _o.path.join(_ROOT, "variants.toml")):
    _ROOT = _o.path.dirname(_ROOT)                      # deployment root (holds variants.toml)
for _d in (_o.path.join(_ROOT, "source", "shared"), _o.path.join(_ROOT, "source"), _ROOT):
    if _d not in _s.path:
        _s.path.insert(0, _d)

import contextlib

import numpy as np
import torch

from training import loop as _loop
# The helpers the two lifted functions call. They are the released fp32 module's own objects
# importing them here is what keeps the shared code single-sourced.
from training.loop import (split_cl, compute_field_loss, cl_loss, band_loss,
                           regression_metrics, _wall_col_index)

__all__ = ["train_epoch", "validate_epoch", "main"]


def train_epoch(data_loader, model, loss_fn, optimizer, scheduler, epoch, device, cfg,
                step_per_batch=False):
    model.train()
    scaler = torch.amp.GradScaler()
    epochs = cfg["train"]["epochs"]
    surf_lambda = cfg["train"].get("surface_loss_lambda", 0.0)
    # v57_gated_hodge the distinct vol/surf loss needs the wall mask too (independent of surf_lambda)
    need_wall   = surf_lambda > 0.0 or cfg["train"].get("distinct_vol_surf", False)
    wall_col    = _wall_col_index(cfg["dataset"].get("feature_cols"))
    agg = {"loss": 0.0, "mae": 0.0}
    n_batches = 0

    for idx, (tensors, target) in enumerate(data_loader):
        optimizer.zero_grad()

        # bf16 autocast covers the transfer, the C_L split and the model forward, and ends
        # there the loss below is computed in fp32, as in the origin case.
        with torch.autocast(device.type, dtype=torch.bfloat16):
            tensors_gpu = [t.to(device.type) for t in tensors]
            target_gpu, cl_w, cl_true, cl_b = split_cl(target.to(device.type), cfg)

            pred = model(*tensors_gpu, mask=None)   # (B, N, C)

        # is_wall column is >> 0 in normalised space for wall nodes
        wall_mask = (tensors_gpu[0][:, :, wall_col] > 0.5) if need_wall else None
        # Field loss in fp32 with optional per-case normalization.
        loss = compute_field_loss(pred, target_gpu, cfg, wall_mask=wall_mask)

        # Optional squared error of the lift integral.
        lam_cl = float(cfg["train"].get("cl_loss_lambda", 0.0))
        if lam_cl > 0.0 and cl_w is not None:
            l_cl, _ = cl_loss(pred, cl_w, cl_true, cl_b, cfg)
            agg["cl"] = agg.get("cl", 0.0) + float(l_cl.item())
            loss = loss + lam_cl * l_cl

        # Each expert is trained to reproduce an assigned weighted sum of the components.
        lam_b = float(cfg["train"].get("band_loss_lambda", 0.0))
        if lam_b > 0.0 and getattr(model, "aux", None) and model.analyzer is not None:
            # Incidence-matrix products and target decomposition computed in 32-bit floating point.
            with torch.autocast(device.type, enabled=False):
                bands_t = model.analyzer.bands(target_gpu.float(), tensors_gpu[0].float(),
                                               tensors_gpu[1].float(), tensors_gpu[3])
            # During training, the atoms are frozen when forming the targets.
            # The training loss can therefore update the assignment scores without passing gradients through the atoms.
            atoms = bands_t.detach() if cfg["train"].get("detach_band_targets", False) else bands_t
            tgt_bands = model.assign.targets(atoms)
            l_band, l_bal = band_loss(model.aux["bands"].float(), tgt_bands.float(),
                                      model.aux["gate"].float(), cfg)
            # Penalty for assigned targets with a very small share of the total squared target norm.
            l_floor, shares = model.analyzer.band_floor_penalty(
                tgt_bands.float(), min_share=cfg["train"].get("band_min_share"))
            h_ent, _ = model.analyzer.band_energy_entropy(tgt_bands.float())
            lam_e = float(cfg["train"].get("floor_lambda", 0.0))
            agg["band"] = agg.get("band", 0.0) + float(l_band.item())
            agg["bal"] = agg.get("bal", 0.0) + float(l_bal.item())
            agg["band_entropy"] = agg.get("band_entropy", 0.0) + float(h_ent.item())
            agg["band_floor"] = agg.get("band_floor", 0.0) + float(l_floor.item())
            agg["assign_entropy"] = agg.get("assign_entropy", 0.0) + float(model.assign.entropy())
            for k, v in enumerate(shares.detach().tolist()):
                agg[f"band{k}_energy"] = agg.get(f"band{k}_energy", 0.0) + float(v)
            loss = (loss + lam_b * l_band
                    + float(cfg["train"].get("balance_lambda", 0.0)) * l_bal
                    + lam_e * l_floor)                    # penalty for small target shares

        if device.type == "cpu":
            loss.backward()
            optimizer.step()
        else:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10.0)
            scaler.step(optimizer)
            scaler.update()

        if step_per_batch:                 # OneCycle steps every batch
            scheduler.step()

        cur_lr = optimizer.param_groups[0]["lr"]
        m = regression_metrics(pred, target_gpu)      # v57_gated_hodge fields only (C_L columns stripped)
        agg["loss"] += loss.item()
        agg["mae"] += m["mae"]
        n_batches += 1

        print(
            "[TRAIN] [EPOCH:{}/{}] [BATCH:{}/{}] Loss={:.5f}  MAE={:.5f}  lr={:.2e}".format(
                epoch, epochs, idx + 1, len(data_loader), loss.item(), m["mae"], cur_lr
            )
        )

    for k in agg:
        agg[k] /= max(n_batches, 1)

    try:
        wandb.log({"train_" + k: v for k, v in agg.items()},
                  step=epoch, commit=False)
        wandb.log({"train_lr": optimizer.param_groups[0]["lr"]}, step=epoch)
    except Exception:
        pass

    if not step_per_batch:                 # per-epoch schedulers step here
        scheduler.step()
    return agg


def validate_epoch(data_loader, model, loss_fn, epoch, device, cfg):
    model.eval()
    epochs = cfg["train"]["epochs"]
    field_names = ["ux", "uy", "p", "nut"]
    surf_lambda = cfg["train"].get("surface_loss_lambda", 0.0)
    need_wall   = surf_lambda > 0.0 or cfg["train"].get("distinct_vol_surf", False)  # v57_gated_hodge_vef
    wall_col    = _wall_col_index(cfg["dataset"].get("feature_cols"))
    agg = None
    n_batches = 0

    with torch.no_grad():
        for idx, (tensors, target) in enumerate(data_loader):

            with torch.autocast(device.type, dtype=torch.bfloat16):
                tensors = [t.to(device.type) for t in tensors]
                target, cl_w, cl_true, cl_b = split_cl(target.to(device.type), cfg)
                pred    = model(*tensors, mask=None)

            wall_mask = (tensors[0][:, :, wall_col] > 0.5) if need_wall else None
            loss = compute_field_loss(pred, target, cfg, wall_mask=wall_mask)

            m = regression_metrics(pred, target)
            m["loss"] = loss.item()
            # v57_gated_hodge track the lift term through training (logged to W&B, not printed per batch)
            if cl_w is not None:
                l_cl_v, cl_pred_v = cl_loss(pred, cl_w, cl_true, cl_b, cfg)
                m["cl_sq"] = l_cl_v.item()
                m["cl_abs_err"] = float((cl_pred_v - cl_true.float()).abs().mean().item())
            if agg is None:
                agg = {k: 0.0 for k in m}
            for k, v in m.items():
                agg[k] += v
            n_batches += 1

            C = target.shape[-1]
            l2_str = "  ".join(
                f"L2rel({field_names[c]})={m[f'l2rel_c{c}']:.4f}"
                for c in range(C)
            )
            print(
                "[VALID] [EPOCH:{}/{}] [BATCH:{}/{}] Loss={:.5f}  R²={:.4f}  {}".format(
                    epoch, epochs, idx + 1, len(data_loader),
                    loss.item(), m["r2"], l2_str
                )
            )

    for k in agg:
        agg[k] /= max(n_batches, 1)

    # Epoch-level summary line
    C = min(4, len(field_names))
    l2_summary = "  ".join(
        f"L2rel({field_names[c]})={agg[f'l2rel_c{c}']:.4f}" for c in range(C)
    )
    print(
        "[VALID] [EPOCH:{}/{}] [AGG] MSE={:.5f}  R²={:.4f}  {}".format(
            epoch, epochs, agg["mse"], agg["r2"], l2_summary
        )
    )

    try:
        wandb.log({"val_" + k: v for k, v in agg.items()}, step=epoch)
    except Exception:
        pass

    return agg


# ── main ──────────────────────────────────────────────────────────────────────

@contextlib.contextmanager
def _epochs_patched():
    """Temporarily select bf16 epoch functions in training.loop, restore them when the context ends."""
    saved = (_loop.train_epoch, _loop.validate_epoch)
    _loop.train_epoch, _loop.validate_epoch = train_epoch, validate_epoch
    try:
        yield
    finally:
        _loop.train_epoch, _loop.validate_epoch = saved


def main():
    print("[cases.v] bf16 autocast trainer (forward passes only, loss and optimizer in fp32)",
          flush=True)
    with _epochs_patched():
        return _loop.main()


if __name__ == "__main__":
    main()
