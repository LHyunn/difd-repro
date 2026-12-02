"""Train DIFD on MVTec multi-class unified (public-asset reproduction).

Faithful port of the validated `train_difd.py`: identical loss synthesis
(L = lambda_dom_cls*CE_dom + lambda_orth*||W_inv W_dom^T||_F^2/(d_inv*d_dom)
   + lambda_adv*CE_adv + lambda_recon*MSE + lambda_hsic*HSIC), identical
per-epoch diagnostics (frobenius_orth, linear_cka, nearest-prototype domain
accuracy, sub-sampled HSIC), identical CSV schema. The only changes are the
public-API backbone/data and a plain-CLI config (no server YAML).

Train data : MVTec 15 categories, train split (good only), multi-class unified.
Domain id  : category index 0..14.

Example (canonical):
    python train.py --mvtec_root /data/mvtec --lambda_hsic 2.0 --seed 42 \
        --save_path runs/difd_lam2.0_seed42.pt
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from torch import nn
from torch.utils.data import DataLoader

import configs
from difd.backbone import DINOv2FeatureExtractor
from difd.data import MVTEC_CATEGORIES, make_unified_loader
from difd.model import (
    DIFD, DIFDConfig, linear_cka, domain_pred_acc_via_nearest_prototype, hsic_loss,
)
from difd.repro import set_seed


# ---------- DINOv2 multi-layer concat helper ----------

@torch.no_grad()
def extract_concat_feat(backbone: nn.Module, x: torch.Tensor,
                        layers: tuple[int, ...]) -> torch.Tensor:
    out = backbone(x)
    feats = [out[f"spatial_layer{li}"] for li in layers]
    return torch.cat(feats, dim=1)


# ---------- Diagnostics (byte-faithful to original) ----------

@torch.no_grad()
def evaluate_disentanglement(
    backbone: nn.Module, difd: DIFD, loader: DataLoader,
    layers: tuple[int, ...], device: torch.device,
    n_classes: int, max_batches: int | None = None,
    hsic_sigma: float | str = "median",
    hsic_subsample: int = 512,
) -> dict:
    difd.eval()
    z_inv_list, z_dom_list, dom_list = [], [], []
    n_correct_dom_head = 0
    n_total_dom_head = 0
    for bi, batch in enumerate(loader):
        if max_batches is not None and bi >= max_batches:
            break
        x = batch["image"].to(device, non_blocking=True)
        dom = batch["domain"].to(device).long()
        f = extract_concat_feat(backbone, x, layers)
        out = difd(f)
        z_inv_list.append(out["z_inv_pool"].cpu())
        z_dom_list.append(out["z_dom_pool"].cpu())
        dom_list.append(dom.cpu())
        if "dom_logits" in out:
            pred = out["dom_logits"].argmax(dim=1)
            n_correct_dom_head += int((pred == dom).sum())
            n_total_dom_head += int(dom.numel())
    z_inv = torch.cat(z_inv_list)
    z_dom = torch.cat(z_dom_list)
    dom = torch.cat(dom_list)
    acc_inv = domain_pred_acc_via_nearest_prototype(z_inv, dom, n_classes)
    acc_dom = domain_pred_acc_via_nearest_prototype(z_dom, dom, n_classes)
    cka = linear_cka(z_inv.float(), z_dom.float())

    # HSIC nonlinear independence diagnostic (sub-sampled, O(n^2)).
    n = z_inv.shape[0]
    n_sub = min(int(hsic_subsample), n)
    idx = torch.randperm(n)[:n_sub]
    z_inv_sub = z_inv[idx].to(device).float()
    z_dom_sub = z_dom[idx].to(device).float()
    hsic_val = float(hsic_loss(z_inv_sub, z_dom_sub, sigma=hsic_sigma).item())

    return {
        "domain_pred_acc_via_z_inv": acc_inv,
        "domain_pred_acc_via_z_dom": acc_dom,
        "linear_cka": cka,
        "hsic_z_inv_z_dom": hsic_val,
        "hsic_n_sub": n_sub,
        "domain_head_acc_on_z_dom": (
            n_correct_dom_head / max(n_total_dom_head, 1) if n_total_dom_head else None
        ),
        "n_eval_images": int(z_inv.shape[0]),
    }


# ---------- CSV schema (identical to original) ----------

DIAG_CSV_FIELDS = (
    "run_id", "epoch", "frobenius_orth", "hsic_z_inv_z_dom", "linear_cka",
    "domain_pred_acc_via_z_inv", "domain_pred_acc_via_z_dom",
    "domain_head_acc_on_z_dom",
    "lambda_orth", "lambda_dom_cls", "lambda_adv", "lambda_recon",
    "loss_total", "loss_dom_cls", "loss_orth", "loss_adv", "loss_recon",
    "elapsed_s", "n_eval_images", "date", "notes",
)


def build_args():
    ap = argparse.ArgumentParser(description=__doc__)
    # data / hardware
    ap.add_argument("--mvtec_root", required=True, help="MVTec-AD root (category dirs).")
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu_id", type=int, default=None)
    ap.add_argument("--backbone", default=configs.BACKBONE_NAME)
    ap.add_argument("--layers", type=int, nargs="+", default=list(configs.RETURN_LAYERS))
    ap.add_argument("--image_size", type=int, default=configs.IMAGE_SIZE)
    ap.add_argument("--resize", type=int, default=configs.RESIZE)
    # training (canonical defaults)
    ap.add_argument("--epochs", type=int, default=configs.EPOCHS)
    ap.add_argument("--batch_size", type=int, default=configs.BATCH_SIZE)
    ap.add_argument("--lr", type=float, default=configs.LR)
    ap.add_argument("--weight_decay", type=float, default=configs.WEIGHT_DECAY)
    ap.add_argument("--seed", type=int, default=configs.SEEDS[0])
    # DIFD model / loss (canonical defaults)
    ap.add_argument("--d_inv", type=int, default=configs.D_INV)
    ap.add_argument("--d_dom", type=int, default=configs.D_DOM)
    ap.add_argument("--lambda_orth", type=float, default=configs.LAMBDA_ORTH)
    ap.add_argument("--lambda_dom_cls", type=float, default=configs.LAMBDA_DOM_CLS)
    ap.add_argument("--lambda_adv", type=float, default=configs.LAMBDA_ADV)
    ap.add_argument("--lambda_recon", type=float, default=configs.LAMBDA_RECON)
    ap.add_argument("--lambda_hsic", type=float, default=0.0,
                    help="HSIC(z_inv, z_dom) nonlinear independence penalty.")
    ap.add_argument("--hsic_sigma", default=configs.HSIC_SIGMA,
                    help="RBF sigma for HSIC (float or 'median').")
    # io / diagnostics
    ap.add_argument("--save_path", required=True)
    ap.add_argument("--metrics_csv", default="runs/disentanglement_diagnostics.csv")
    ap.add_argument("--eval_every", type=int, default=configs.EVAL_EVERY)
    ap.add_argument("--eval_max_batches", type=int, default=None)
    ap.add_argument("--amp", action="store_true", default=configs.AMP)
    ap.add_argument("--no_amp", dest="amp", action="store_false")
    ap.add_argument("--smoke", action="store_true",
                    help="1 epoch + 1 category (bottle) for a fast self-check.")
    ap.add_argument("--exclude_category", default=None,
                    help="leave-one-category-out: train on the other 14 MVTec categories.")
    ap.add_argument("--notes", default="")
    return ap.parse_args()


def main() -> int:
    args = build_args()

    classes = None
    if args.exclude_category:
        if args.exclude_category not in MVTEC_CATEGORIES:
            raise ValueError(f"unknown MVTec category: {args.exclude_category!r}")
        classes = [c for c in MVTEC_CATEGORIES if c != args.exclude_category]
    if args.smoke:
        classes = ["bottle"]
        args.epochs = 1
        args.eval_every = 1
        args.eval_max_batches = 4

    set_seed(args.seed)
    device_str = args.device
    if device_str == "cuda" and args.gpu_id is not None:
        device_str = f"cuda:{args.gpu_id}"
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    train_loader, n_domains, cats = make_unified_loader(
        args.mvtec_root, "train", args.image_size, args.resize,
        args.batch_size, shuffle=True, drop_last=True, classes=classes,
    )
    eval_loader, _, _ = make_unified_loader(
        args.mvtec_root, "train", args.image_size, args.resize,
        args.batch_size, shuffle=False, classes=classes,
    )
    print(f"[setup] device={device}  n_domains={n_domains}  "
          f"n_train_batches={len(train_loader)}  cats={cats}")

    backbone = DINOv2FeatureExtractor(args.backbone, tuple(args.layers), device_str)
    backbone.eval()
    layers = tuple(int(li) for li in args.layers)
    feat_dim = backbone.feature_dim * len(layers)

    difd_cfg = DIFDConfig(
        feat_dim=feat_dim,
        d_inv=args.d_inv,
        d_dom=args.d_dom,
        n_domains=n_domains,
        lambda_orth=args.lambda_orth,
        lambda_dom_cls=args.lambda_dom_cls,
        lambda_adv=args.lambda_adv,
        lambda_recon=args.lambda_recon,
        domain_label_source="category",   # canonical: domain id = MVTec category index
        seed=args.seed,
    )
    difd = DIFD(difd_cfg).to(device)
    n_train_params = sum(p.numel() for p in difd.parameters() if p.requires_grad)
    print(f"[setup] DIFD: feat_dim={feat_dim} d_inv={args.d_inv} d_dom={args.d_dom} "
          f"n_domains={n_domains}  trainable_params={n_train_params:,}")

    optim = torch.optim.AdamW(difd.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    use_amp = args.amp and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda") if use_amp else None
    ce = nn.CrossEntropyLoss()

    metrics_path = Path(args.metrics_csv)
    metrics_path.parent.mkdir(parents=True, exist_ok=True)
    Path(args.save_path).parent.mkdir(parents=True, exist_ok=True)
    run_id = f"difd_lam{args.lambda_hsic}_seed{args.seed}_is{args.image_size}"
    print(f"[setup] run_id={run_id}")
    print(f"[setup] save_path={args.save_path}")
    print(f"[setup] metrics_csv={metrics_path}")

    csv_new = (not metrics_path.exists()) or metrics_path.stat().st_size == 0
    if csv_new:
        with open(metrics_path, "a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=DIAG_CSV_FIELDS).writeheader()

    t_start = time.time()
    best_acc_inv = float("inf")
    for epoch in range(args.epochs):
        difd.train()
        run_loss = {"total": 0.0, "dom_cls": 0.0, "orth": 0.0, "adv": 0.0, "recon": 0.0, "hsic": 0.0}
        n_batches = 0
        ep_t0 = time.time()
        for batch in train_loader:
            x = batch["image"].to(device, non_blocking=True)
            dom = batch["domain"].to(device).long()
            f = extract_concat_feat(backbone, x, layers)

            with torch.amp.autocast("cuda", enabled=use_amp):
                out = difd(f)
                loss = torch.zeros((), device=device)

                if "dom_logits" in out:
                    l_dom = ce(out["dom_logits"], dom)
                    loss = loss + difd_cfg.lambda_dom_cls * l_dom
                else:
                    l_dom = torch.zeros((), device=device)

                l_orth = difd.frobenius_orth_loss()
                loss = loss + difd_cfg.lambda_orth * l_orth

                if "adv_logits" in out:
                    l_adv = ce(out["adv_logits"], dom)
                    loss = loss + difd_cfg.lambda_adv * l_adv
                else:
                    l_adv = torch.zeros((), device=device)

                if difd_cfg.lambda_recon > 0 and "feat_recon" in out:
                    l_recon = (f - out["feat_recon"]).pow(2).mean()
                    loss = loss + difd_cfg.lambda_recon * l_recon
                else:
                    l_recon = torch.zeros((), device=device)

                # HSIC nonlinear independence penalty on (z_inv, z_dom)
                if args.lambda_hsic > 0:
                    sigma = args.hsic_sigma
                    try:
                        sigma = float(sigma)
                    except (ValueError, TypeError):
                        pass  # keep "median"
                    l_hsic = hsic_loss(out["z_inv_pool"], out["z_dom_pool"], sigma=sigma)
                    loss = loss + args.lambda_hsic * l_hsic
                else:
                    l_hsic = torch.zeros((), device=device)

            optim.zero_grad(set_to_none=True)
            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.step(optim)
                scaler.update()
            else:
                loss.backward()
                optim.step()

            run_loss["total"] += float(loss.detach())
            run_loss["dom_cls"] += float(l_dom.detach())
            run_loss["orth"] += float(l_orth.detach())
            run_loss["adv"] += float(l_adv.detach())
            run_loss["recon"] += float(l_recon.detach())
            run_loss["hsic"] += float(l_hsic.detach())
            n_batches += 1

        for k in run_loss:
            run_loss[k] /= max(n_batches, 1)

        ep_secs = time.time() - ep_t0
        is_eval_step = (
            (args.eval_every > 0 and (epoch + 1) % args.eval_every == 0)
            or epoch == args.epochs - 1
        )
        diag = None
        if is_eval_step:
            _sigma = args.hsic_sigma
            try:
                _sigma = float(_sigma)
            except (ValueError, TypeError):
                pass
            diag = evaluate_disentanglement(
                backbone, difd, eval_loader, layers, device,
                n_classes=n_domains, max_batches=args.eval_max_batches,
                hsic_sigma=_sigma, hsic_subsample=configs.HSIC_SUBSAMPLE,
            )

        msg = (f"[ep{epoch+1:02d}/{args.epochs}] {ep_secs:5.1f}s  "
               f"loss={run_loss['total']:.4f}  dom={run_loss['dom_cls']:.4f}  "
               f"orth={run_loss['orth']:.6f}  hsic_b={run_loss['hsic']:.6f}")
        if diag is not None:
            msg += (f"  acc_inv={diag['domain_pred_acc_via_z_inv']:.3f} "
                    f"acc_dom={diag['domain_pred_acc_via_z_dom']:.3f} "
                    f"cka={diag['linear_cka']:.4f} "
                    f"hsic={diag['hsic_z_inv_z_dom']:.5f}")
            if diag["domain_pred_acc_via_z_inv"] < best_acc_inv:
                best_acc_inv = diag["domain_pred_acc_via_z_inv"]
        print(msg, flush=True)

        row = {
            "run_id": run_id,
            "epoch": epoch + 1,
            "frobenius_orth": round(run_loss["orth"], 8),
            "hsic_z_inv_z_dom": (round(diag["hsic_z_inv_z_dom"], 8) if diag else ""),
            "linear_cka": round(diag["linear_cka"], 6) if diag else "",
            "domain_pred_acc_via_z_inv":
                round(diag["domain_pred_acc_via_z_inv"], 6) if diag else "",
            "domain_pred_acc_via_z_dom":
                round(diag["domain_pred_acc_via_z_dom"], 6) if diag else "",
            "domain_head_acc_on_z_dom":
                round(diag["domain_head_acc_on_z_dom"], 6)
                if (diag and diag.get("domain_head_acc_on_z_dom") is not None) else "",
            "lambda_orth": difd_cfg.lambda_orth,
            "lambda_dom_cls": difd_cfg.lambda_dom_cls,
            "lambda_adv": difd_cfg.lambda_adv,
            "lambda_recon": difd_cfg.lambda_recon,
            "loss_total": round(run_loss["total"], 6),
            "loss_dom_cls": round(run_loss["dom_cls"], 6),
            "loss_orth": round(run_loss["orth"], 8),
            "loss_adv": round(run_loss["adv"], 6),
            "loss_recon": round(run_loss["recon"], 6),
            "elapsed_s": round(time.time() - t_start, 2),
            "n_eval_images": diag["n_eval_images"] if diag else "",
            "date": time.strftime("%Y-%m-%d %H:%M"),
            "notes": args.notes or ("smoke" if args.smoke else ""),
        }
        with open(metrics_path, "a", newline="", encoding="utf-8") as fh:
            csv.DictWriter(fh, fieldnames=DIAG_CSV_FIELDS).writerow(row)

    save_path = Path(args.save_path)
    torch.save({
        "config": difd_cfg.__dict__,
        "state_dict": difd.state_dict(),
        "run_id": run_id,
        "n_domains": n_domains,
        "cats": cats,
        "layers": list(layers),
        "feat_dim": feat_dim,
        "args": {k: v for k, v in vars(args).items() if not k.startswith("_")},
        "epochs_completed": args.epochs,
        "best_acc_inv": best_acc_inv,
        "image_size": args.image_size,
        "lambda_hsic": args.lambda_hsic,
        "seed": args.seed,
        "elapsed_total_s": round(time.time() - t_start, 2),
    }, save_path)
    sz_mb = save_path.stat().st_size / 1e6
    print(f"[save] {save_path}  ({sz_mb:.2f} MB)  total={time.time()-t_start:.1f}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
