"""PaDiM anomaly detector (clean public re-implementation).

Reproduces the detection setup used in the DIFD study:
  - multi-layer DINOv2 concat features (or a single z_inv layer via the wrapper),
  - optional neighborhood average pooling (`pool_kernel`: 1 = none, 3 = 3x3),
  - random dimensionality reduction (`subspace` = random channel subset, the
    classic Defard-2021 choice; `gaussian` = random Gaussian projection),
  - per spatial-position multivariate Gaussian with covariance regularization,
  - Mahalanobis distance anomaly map,
  - image score = patch-max (`image_score="max"`) or top-k mean.

Interface mirrors the server PaDiM: `fit(loader) -> info_dict`,
`predict_loader(loader) -> {image_scores, labels, pixel_scores, masks}`.

This is the standard PaDiM; the load-bearing knobs for the study (pool_kernel,
multi-layer concat, patch-max image score) are preserved exactly.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F


@dataclass
class PaDiMConfig:
    layers: tuple[int, ...] = (11, 17, 23)
    d_proj: int = 550
    proj_method: str = "subspace"      # "subspace" | "gaussian"
    cov_reg: float = 0.01
    pool_kernel: int = 1               # 1 = no pooling, 3 = 3x3 neighborhood avg
    image_score: str = "max"           # "max" (patch-max) | "topk"
    topk: int = 5
    device: str = "cuda"
    seed: int = 42


class PaDiM:
    def __init__(self, backbone, cfg: PaDiMConfig):
        self.backbone = backbone
        self.cfg = cfg
        self.device = torch.device(cfg.device if (cfg.device == "cpu" or torch.cuda.is_available()) else "cpu")
        self.proj_idx: torch.Tensor | None = None      # (d_proj,) for subspace
        self.proj_mat: torch.Tensor | None = None       # (C, d_proj) for gaussian
        self.mean: torch.Tensor | None = None           # (d_proj, P)
        self.inv_cov: torch.Tensor | None = None         # (P, d_proj, d_proj)
        self.h = self.w = None

    # ---- feature pipeline -------------------------------------------------

    def _embed(self, x: torch.Tensor) -> torch.Tensor:
        out = self.backbone(x.to(self.device))
        feats = [out[f"spatial_layer{li}"] for li in self.cfg.layers]
        f = torch.cat(feats, dim=1)                      # (B, C, H, W)
        k = int(self.cfg.pool_kernel)
        if k and k > 1:
            f = F.avg_pool2d(f, kernel_size=k, stride=1, padding=k // 2)
        return f

    def _ensure_projection(self, C: int) -> None:
        if self.proj_idx is not None or self.proj_mat is not None:
            return
        g = torch.Generator(device="cpu").manual_seed(int(self.cfg.seed))
        d = min(int(self.cfg.d_proj), C)
        if self.cfg.proj_method == "subspace":
            idx = torch.randperm(C, generator=g)[:d]
            self.proj_idx = idx.to(self.device)
        elif self.cfg.proj_method == "gaussian":
            W = torch.randn(C, d, generator=g) / math.sqrt(d)
            self.proj_mat = W.to(self.device)
        else:
            raise ValueError(f"unknown proj_method: {self.cfg.proj_method!r}")

    def _project(self, f: torch.Tensor) -> torch.Tensor:
        self._ensure_projection(f.shape[1])
        if self.proj_idx is not None:
            return f.index_select(1, self.proj_idx)
        return torch.einsum("bchw,cd->bdhw", f, self.proj_mat)

    # ---- fit --------------------------------------------------------------

    @torch.no_grad()
    def fit(self, loader) -> dict:
        embs = []
        for batch in loader:
            f = self._project(self._embed(batch["image"]))   # (B, d, H, W)
            embs.append(f)
        F_ = torch.cat(embs, dim=0)                          # (N, d, H, W)
        N, d, H, W = F_.shape
        self.h, self.w = H, W
        P = H * W
        F_ = F_.reshape(N, d, P)
        mean = F_.mean(dim=0)                                # (d, P)
        Fc = F_ - mean.unsqueeze(0)                          # (N, d, P)
        # per-position covariance: cov[p] = (1/(N-1)) sum_n Fc[n,:,p] Fc[n,:,p]^T
        cov = torch.einsum("ndp,nep->pde", Fc, Fc) / max(N - 1, 1)   # (P, d, d)
        reg = self.cfg.cov_reg * torch.eye(d, device=self.device).unsqueeze(0)
        self.inv_cov = torch.linalg.inv(cov + reg)            # (P, d, d)
        self.mean = mean
        return {"n_train": int(N), "d_proj": int(d), "n_pos": int(P),
                "pool_kernel": int(self.cfg.pool_kernel),
                "proj_method": self.cfg.proj_method}

    # ---- predict ----------------------------------------------------------

    @torch.no_grad()
    def predict_loader(self, loader) -> dict:
        img_scores, labels, pix_maps, masks = [], [], [], []
        for batch in loader:
            f = self._project(self._embed(batch["image"]))   # (B, d, H, W)
            B, d, H, W = f.shape
            P = H * W
            fp = f.reshape(B, d, P)
            diff = fp - self.mean.unsqueeze(0)               # (B, d, P)
            # Mahalanobis^2 per position via two contractions (memory-friendly):
            left = torch.einsum("bdp,pde->bep", diff, self.inv_cov)   # (B, d, P)
            maha = (left * diff).sum(dim=1).clamp_min(0.0).sqrt()      # (B, P)

            if self.cfg.image_score == "topk":
                k = min(int(self.cfg.topk), P)
                sc = maha.topk(k, dim=1).values.mean(dim=1)
            else:  # "max" — patch-max
                sc = maha.max(dim=1).values

            img_scores.append(sc.float().cpu())
            labels.append(batch["label"])
            amap = maha.reshape(B, 1, H, W)
            up = F.interpolate(amap, size=batch["image"].shape[-2:],
                               mode="bilinear", align_corners=False).squeeze(1)
            pix_maps.append(up.float().cpu())
            masks.append(batch["mask"])

        image_scores = torch.cat(img_scores).numpy()
        labels_np = torch.cat(labels).numpy().astype(np.int32)
        pixel_scores = torch.cat(pix_maps).numpy()
        masks_np = torch.cat(masks).numpy()
        return {
            "image_scores": image_scores,
            "labels": labels_np,
            "pixel_scores": pixel_scores,
            "masks": masks_np,
        }
