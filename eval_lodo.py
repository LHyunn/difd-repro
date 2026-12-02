"""Leave-one-category-out separation diagnostics for one DIFD checkpoint.

The checkpoint comes from `train.py --exclude_category C` (14 seen MVTec
categories). Pooled CKA/HSIC need several categories, so for the single held-out
category we report the per-category analogues of the paper's diagnostics:

  recall_inv / recall_dom   nearest-prototype recall of the category on z_inv /
                            z_dom, prototypes over all 15 categories (the
                            per-class version of acc_inv / acc_dom)
  cka_within / hsic_within  CKA / HSIC(z_inv, z_dom) inside one category

each for the held-out category and as the mean over the 14 seen ones, plus the
pooled seen-category CKA / HSIC / acc_inv (the in-domain reference, identical in
definition to eval_separation.py). All on train-good images, one backbone pass.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

import configs
from difd.backbone import DINOv2FeatureExtractor
from difd.data import MVTEC_CATEGORIES, build_separation_loader
from difd.model import (
    DIFD, DIFDConfig, linear_cka, domain_pred_acc_via_nearest_prototype, hsic_loss,
)
from difd.repro import set_seed
from train import extract_concat_feat


@torch.no_grad()
def per_class_recall(z: torch.Tensor, labels: torch.Tensor, n_classes: int) -> torch.Tensor:
    """Nearest-class-mean recall per class (same rule as acc_inv, split by class)."""
    z = z.float()
    protos = torch.stack([z[labels == k].mean(dim=0) for k in range(n_classes)])
    pred = torch.cdist(z, protos).argmin(dim=1)
    return torch.stack([(pred[labels == k] == k).float().mean() for k in range(n_classes)])


@torch.no_grad()
def hsic_sub(z_inv: torch.Tensor, z_dom: torch.Tensor, n_sub: int, device) -> float:
    idx = torch.randperm(z_inv.shape[0])[:min(n_sub, z_inv.shape[0])]
    return float(hsic_loss(z_inv[idx].to(device).float(), z_dom[idx].to(device).float(),
                           sigma="median").item())


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--mvtec_root", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--batch_size", type=int, default=configs.BATCH_SIZE)
    ap.add_argument("--hsic_subsample", type=int, default=configs.HSIC_SUBSAMPLE)
    ap.add_argument("--resize", type=int, default=configs.RESIZE)
    ap.add_argument("--out_csv", required=True)
    args = ap.parse_args()

    device_str = args.device
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    ckpt = torch.load(args.ckpt, map_location=device_str, weights_only=False)
    seen = list(ckpt["cats"])
    held = [c for c in MVTEC_CATEGORIES if c not in seen]
    if len(held) != 1:
        raise ValueError(f"expected exactly one held-out category, got {held}")
    hi = MVTEC_CATEGORIES.index(held[0])
    layers = tuple(int(li) for li in ckpt["layers"])
    image_size = ckpt.get("image_size", configs.IMAGE_SIZE)
    lam, seed = ckpt["lambda_hsic"], int(ckpt["seed"])
    set_seed(seed)   # deterministic HSIC subsamples

    backbone = DINOv2FeatureExtractor(
        (ckpt.get("args") or {}).get("backbone", configs.BACKBONE_NAME), layers, device_str)
    backbone.eval()
    difd = DIFD(DIFDConfig(**ckpt["config"])).to(device)
    difd.load_state_dict(ckpt["state_dict"])
    difd.eval()

    loader, n_cats = build_separation_loader(
        "mvtec", args.mvtec_root, image_size, args.resize, args.batch_size)
    zi, zd, lab = [], [], []
    with torch.no_grad():
        for batch in loader:
            f = extract_concat_feat(backbone, batch["image"].to(device), layers)
            out = difd(f)
            zi.append(out["z_inv_pool"].float().cpu())
            zd.append(out["z_dom_pool"].float().cpu())
            lab.append(batch["domain"].long())
    z_inv, z_dom, labels = torch.cat(zi), torch.cat(zd), torch.cat(lab)

    seen_idx = [k for k in range(n_cats) if k != hi]
    rec_inv = per_class_recall(z_inv, labels, n_cats)
    rec_dom = per_class_recall(z_dom, labels, n_cats)
    cka_w = torch.tensor([linear_cka(z_inv[labels == k], z_dom[labels == k]) for k in range(n_cats)])
    hsic_w = torch.tensor([hsic_sub(z_inv[labels == k], z_dom[labels == k],
                                    args.hsic_subsample, device) for k in range(n_cats)])

    m = labels != hi
    relabel = torch.tensor([seen_idx.index(int(k)) for k in labels[m]])
    row = {
        "ckpt": Path(args.ckpt).name, "lambda_hsic": lam, "seed": seed,
        "heldout": held[0], "n_heldout": int((labels == hi).sum()),
        "cka_seen_pooled": round(linear_cka(z_inv[m], z_dom[m]), 6),
        "hsic_seen_pooled": round(hsic_sub(z_inv[m], z_dom[m], args.hsic_subsample, device), 6),
        "acc_inv_seen": round(domain_pred_acc_via_nearest_prototype(z_inv[m], relabel, len(seen_idx)), 6),
        "recall_inv_heldout": round(float(rec_inv[hi]), 6),
        "recall_inv_seen": round(float(rec_inv[seen_idx].mean()), 6),
        "recall_dom_heldout": round(float(rec_dom[hi]), 6),
        "recall_dom_seen": round(float(rec_dom[seen_idx].mean()), 6),
        "cka_within_heldout": round(float(cka_w[hi]), 6),
        "cka_within_seen": round(float(cka_w[seen_idx].mean()), 6),
        "hsic_within_heldout": round(float(hsic_w[hi]), 6),
        "hsic_within_seen": round(float(hsic_w[seen_idx].mean()), 6),
    }
    print(" ".join(f"{k}={v}" for k, v in row.items()))

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(row.keys()))
        w.writeheader()
        w.writerow(row)
    print(f"[done] -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
