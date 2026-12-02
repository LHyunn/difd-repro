"""DIFD separation (HSIC/CKA) — in-domain (MVTec) vs transfer (VisA).

Faithful port of the server `eval_separation.py`. Loads one DIFD checkpoint and
measures HSIC(z_inv,z_dom) + linear-CKA + nearest-prototype domain accuracy on
domain-tagged train-good of MVTec (in_domain) and VisA (transfer), reusing the
exact training-time diagnostic (`evaluate_disentanglement`).

Headline finding this reproduces: the independence learned on MVTec
(CKA_in collapses toward ~0.1) does NOT transfer — CKA on VisA stays ~0.8-0.9.
"""
from __future__ import annotations

import argparse
import csv
import sys
from pathlib import Path

import torch

import configs
from difd.backbone import DINOv2FeatureExtractor
from difd.data import build_separation_loader
from difd.model import DIFD, DIFDConfig
from difd.repro import set_seed
from train import evaluate_disentanglement


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--datasets", default="mvtec,visa")
    ap.add_argument("--mvtec_root", required=True)
    ap.add_argument("--visa_root", required=True)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu_id", type=int, default=0)
    ap.add_argument("--batch_size", type=int, default=configs.BATCH_SIZE)
    ap.add_argument("--hsic_subsample", type=int, default=configs.HSIC_SUBSAMPLE)
    ap.add_argument("--max_batches", type=int, default=None,
                    help="cap diagnostic batches (None = all).")
    ap.add_argument("--resize", type=int, default=configs.RESIZE)
    ap.add_argument("--out_csv", default="results/sep/separation.csv")
    args = ap.parse_args()

    device_str = args.device
    if device_str == "cuda" and args.gpu_id is not None:
        device_str = f"cuda:{args.gpu_id}"
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        device_str = "cpu"
    device = torch.device(device_str)

    ckpt = torch.load(args.ckpt, map_location=device_str, weights_only=False)
    difd_cfg = DIFDConfig(**ckpt["config"])
    layers = tuple(int(li) for li in ckpt["layers"])
    image_size = ckpt.get("image_size", configs.IMAGE_SIZE)
    backbone_name = (ckpt.get("args") or {}).get("backbone", configs.BACKBONE_NAME)

    backbone = DINOv2FeatureExtractor(backbone_name, layers, device_str)
    backbone.eval()

    difd = DIFD(difd_cfg).to(device)
    difd.load_state_dict(ckpt["state_dict"])
    difd.eval()

    lam = ckpt.get("lambda_hsic", (ckpt.get("args") or {}).get("lambda_hsic", None))
    seed = ckpt.get("seed", ckpt["config"].get("seed", None))
    # seed the global RNG so the HSIC diagnostic's 512-image subsample
    # (torch.randperm in evaluate_disentanglement) is deterministic per ckpt
    set_seed(int(seed) if seed is not None else 42)
    print(f"[ckpt] {Path(args.ckpt).name}  lambda_hsic={lam}  seed={seed}  "
          f"image_size={image_size}  layers={layers}")

    rows = []
    for ds in [d.strip() for d in args.datasets.split(",") if d.strip()]:
        root = args.visa_root if ds == "visa" else args.mvtec_root
        loader, n_cats = build_separation_loader(
            ds, root, image_size, args.resize, args.batch_size,
        )
        diag = evaluate_disentanglement(
            backbone, difd, loader, layers, device, n_classes=n_cats,
            max_batches=args.max_batches, hsic_subsample=args.hsic_subsample,
        )
        kind = "in_domain" if ds == "mvtec" else "transfer"
        row = {
            "ckpt": Path(args.ckpt).name, "lambda_hsic": lam, "seed": seed,
            "dataset": ds, "kind": kind,
            "hsic": round(diag["hsic_z_inv_z_dom"], 6), "cka": round(diag["linear_cka"], 6),
            "acc_inv": round(diag["domain_pred_acc_via_z_inv"], 6),
            "acc_dom": round(diag["domain_pred_acc_via_z_dom"], 6),
            "n_images": diag["n_eval_images"],
        }
        rows.append(row)
        print(f"[{ds:5s}/{kind:9s}] hsic={row['hsic']:.5f} cka={row['cka']:.4f} "
              f"acc_inv={row['acc_inv']:.3f} acc_dom={row['acc_dom']:.3f} n={row['n_images']}")

    out = Path(args.out_csv)
    out.parent.mkdir(parents=True, exist_ok=True)
    new = not out.exists()
    with open(out, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
        if new:
            w.writeheader()
        w.writerows(rows)
    print(f"[done] -> {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
