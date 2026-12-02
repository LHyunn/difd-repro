"""Detection eval — PaDiM image AUROC (patch-max) per category, __avg__ row.

Two variants (mirrors the server detection sweep):
  - variant=difd  : PaDiM on DIFD z_inv (single exposed layer), gaussian proj,
                    pool_kernel=3 (matched). Requires a DIFD --ckpt.
  - variant=frozen: matched-frozen baseline = PaDiM on full DINOv2 concat,
                    subspace proj (d_proj=550), pool_kernel in {1,3}.

Per category: fit on train-good, predict on test, compute image AUROC. A final
"__avg__" row holds the category mean (consumed by aggregate.py).

Output filename is auto-derived so aggregate.py's regex picks it up:
  difd   -> det/difd_lam{lam}_seed{seed}_{ds}.csv
  frozen -> det/frozen_seed{seed}_{ds}.csv          (pool_kernel=1, the baseline)
  frozen -> det/frozen3_seed{seed}_{ds}.csv         (pool_kernel=3)
"""
from __future__ import annotations

import argparse
import csv
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

import configs
from difd.backbone import DINOv2FeatureExtractor
from difd.data import (
    MVTEC_CATEGORIES, VISA_CATEGORIES, MVTecAD, VisAAD, collate,
)
from difd.metrics import compute_all
from difd.model import DIFD, DIFDConfig, DIFDBackboneWrapper
from difd.padim import PaDiM, PaDiMConfig
from difd.repro import set_seed

CSV_FIELDS = (
    "run_id", "variant", "dataset", "category", "image_size",
    "n_train_normal", "n_test_total", "n_test_anomaly",
    "lambda_hsic", "seed", "pool_kernel", "proj_method", "d_proj",
    "auroc_image", "auprc_image", "f1_max_image", "auroc_pixel",
    "elapsed_s", "date",
)


def _build_padim(variant, difd_cfg, pool_kernel, seed, device_str):
    if variant == "difd":
        d_after = difd_cfg.d_inv
        cfg = PaDiMConfig(
            layers=(0,),
            d_proj=min(configs.PADIM_FROZEN_DPROJ, d_after),
            proj_method=configs.PADIM_DIFD_PROJ,           # gaussian
            cov_reg=configs.PADIM_COV_REG,
            pool_kernel=pool_kernel,
            image_score=configs.PADIM_IMAGE_SCORE,
            topk=configs.PADIM_TOPK,
            device=device_str,
            seed=seed,
        )
    else:  # frozen
        cfg = PaDiMConfig(
            layers=tuple(configs.RETURN_LAYERS),
            d_proj=configs.PADIM_FROZEN_DPROJ,             # 550
            proj_method=configs.PADIM_FROZEN_PROJ,         # subspace
            cov_reg=configs.PADIM_COV_REG,
            pool_kernel=pool_kernel,
            image_score=configs.PADIM_IMAGE_SCORE,
            topk=configs.PADIM_TOPK,
            device=device_str,
            seed=seed,
        )
    return cfg


def run_one_category(args, variant, dataset, category, backbone, difd, difd_cfg, device_str):
    set_seed(args.seed)
    DS = VisAAD if dataset == "visa" else MVTecAD
    root = args.visa_root if dataset == "visa" else args.mvtec_root
    train_ds = DS(root, category, "train", image_size=args.image_size, resize=args.resize)
    test_ds = DS(root, category, "test", image_size=args.image_size, resize=args.resize)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False,
                              num_workers=0, collate_fn=collate)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False,
                             num_workers=0, collate_fn=collate)

    if variant == "difd":
        feat_backbone = DIFDBackboneWrapper(
            backbone, difd, layers=tuple(configs.RETURN_LAYERS), side="z_inv", exposed_layer=0,
        )
    else:
        feat_backbone = backbone

    pcfg = _build_padim(variant, difd_cfg, args.pool_kernel, args.seed, device_str)
    model = PaDiM(feat_backbone, pcfg)

    t0 = time.time()
    info = model.fit(train_loader)
    out = model.predict_loader(test_loader)
    m = compute_all(out["image_scores"], out["labels"], out["pixel_scores"], out["masks"])

    n_anom = int((out["labels"] == 1).sum())
    return {
        "run_id": f"{variant}_lam{args.lambda_hsic}_seed{args.seed}_{dataset}_{category}",
        "variant": variant, "dataset": dataset, "category": category,
        "image_size": args.image_size,
        "n_train_normal": len(train_ds), "n_test_total": len(test_ds),
        "n_test_anomaly": n_anom,
        "lambda_hsic": args.lambda_hsic, "seed": args.seed,
        "pool_kernel": args.pool_kernel,
        "proj_method": info["proj_method"], "d_proj": info["d_proj"],
        "auroc_image": round(float(m.auroc_image) * 100, 3),
        "auprc_image": round(float(m.auprc_image) * 100, 3),
        "f1_max_image": round(float(m.f1_max_image) * 100, 3),
        "auroc_pixel": (round(float(m.auroc_pixel) * 100, 3) if m.auroc_pixel is not None else ""),
        "elapsed_s": round(time.time() - t0, 2),
        "date": time.strftime("%Y-%m-%d"),
    }


def average_row(rows, variant, dataset, args):
    def avg(key):
        vals = [r[key] for r in rows if isinstance(r.get(key), (int, float))]
        return round(sum(vals) / len(vals), 3) if vals else ""
    return {
        "run_id": "__avg__", "variant": variant, "dataset": dataset,
        "category": "__avg__", "image_size": args.image_size,
        "n_train_normal": sum(r["n_train_normal"] for r in rows),
        "n_test_total": sum(r["n_test_total"] for r in rows),
        "n_test_anomaly": sum(r["n_test_anomaly"] for r in rows),
        "lambda_hsic": args.lambda_hsic, "seed": args.seed,
        "pool_kernel": args.pool_kernel,
        "proj_method": rows[0]["proj_method"], "d_proj": rows[0]["d_proj"],
        "auroc_image": avg("auroc_image"), "auprc_image": avg("auprc_image"),
        "f1_max_image": avg("f1_max_image"), "auroc_pixel": avg("auroc_pixel"),
        "elapsed_s": round(sum(r["elapsed_s"] for r in rows), 2),
        "date": time.strftime("%Y-%m-%d"),
    }


def derive_out_csv(args) -> Path:
    ds = args.dataset
    if args.variant == "difd":
        name = f"difd_lam{args.lambda_hsic}_seed{args.seed}_{ds}.csv"
    else:
        tag = "frozen" if int(args.pool_kernel) == 1 else f"frozen{args.pool_kernel}"
        name = f"{tag}_seed{args.seed}_{ds}.csv"
    return Path(args.out_dir) / name


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--variant", choices=["difd", "frozen"], required=True)
    ap.add_argument("--dataset", choices=["mvtec", "visa"], required=True)
    ap.add_argument("--category", default="all")
    ap.add_argument("--ckpt", default=None, help="DIFD checkpoint (required for variant=difd).")
    ap.add_argument("--mvtec_root", required=True)
    ap.add_argument("--visa_root", default=None)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--gpu_id", type=int, default=0)
    ap.add_argument("--backbone", default=configs.BACKBONE_NAME)
    ap.add_argument("--image_size", type=int, default=configs.IMAGE_SIZE)
    ap.add_argument("--resize", type=int, default=configs.RESIZE)
    ap.add_argument("--batch_size", type=int, default=configs.BATCH_SIZE)
    ap.add_argument("--pool_kernel", type=int, default=None,
                    help="default: 3 for difd, 1 for frozen.")
    ap.add_argument("--lambda_hsic", type=float, default=0.0, help="for naming/aggregation.")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--out_dir", default="results/det")
    args = ap.parse_args()

    if args.pool_kernel is None:
        args.pool_kernel = configs.POOL_DIFD_MATCHED if args.variant == "difd" else configs.POOL_FROZEN_VS
    if args.dataset == "visa" and not args.visa_root:
        ap.error("--visa_root required for --dataset visa")
    if args.variant == "difd" and not args.ckpt:
        ap.error("--ckpt required for --variant difd")

    device_str = args.device
    if device_str == "cuda" and args.gpu_id is not None:
        device_str = f"cuda:{args.gpu_id}"
    if device_str.startswith("cuda") and not torch.cuda.is_available():
        device_str = "cpu"

    set_seed(args.seed)

    backbone = DINOv2FeatureExtractor(args.backbone, tuple(configs.RETURN_LAYERS), device_str)
    backbone.eval()

    difd = None
    difd_cfg = None
    if args.variant == "difd":
        ckpt = torch.load(args.ckpt, map_location=device_str, weights_only=False)
        difd_cfg = DIFDConfig(**ckpt["config"])
        difd = DIFD(difd_cfg).to(device_str)
        difd.load_state_dict(ckpt["state_dict"])
        difd.eval()

    cats = (list(VISA_CATEGORIES) if args.dataset == "visa" else list(MVTEC_CATEGORIES))
    if args.category != "all":
        cats = [args.category]

    out_csv = derive_out_csv(args)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    print(f"=== detection: variant={args.variant} ds={args.dataset} "
          f"pool={args.pool_kernel} lam={args.lambda_hsic} seed={args.seed} ({len(cats)} cats) ===")
    print(f"output: {out_csv}")

    rows = []
    for i, cat in enumerate(cats):
        try:
            row = run_one_category(args, args.variant, args.dataset, cat,
                                   backbone, difd, difd_cfg, device_str)
        except Exception as e:  # noqa: BLE001
            import traceback; traceback.print_exc()
            print(f"[{i+1}/{len(cats)}] {cat}: ERROR {e!r}")
            continue
        rows.append(row)
        print(f"[{i+1:2d}/{len(cats)}] {cat:12s} img={row['auroc_image']:6.2f}  {row['elapsed_s']:.1f}s")

    if len(rows) != len(cats):
        # never write a partial file: its "__avg__" would silently average fewer categories
        print(f"[detection] {len(cats) - len(rows)} of {len(cats)} categories failed -> no CSV written")
        return 2

    rows.append(average_row(rows, args.variant, args.dataset, args))
    new = not out_csv.exists()
    with open(out_csv, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if new:
            w.writeheader()
        for r in rows:
            w.writerow({k: r.get(k, "") for k in CSV_FIELDS})

    avg = rows[-1]
    print(f"=== AVG image AUROC = {avg['auroc_image']} (n={len(rows)-1} cats) -> {out_csv}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
