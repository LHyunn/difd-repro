"""Anomaly-detection metrics — faithful port of the server-side eval.metrics.

image-level: AUROC, AUPRC, F1_max
pixel-level: AUROC, AUPRC, F1_max  (subsampled for memory)
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
)


@dataclass
class AnomalyMetrics:
    auroc_image: float
    auprc_image: float
    f1_max_image: float
    auroc_pixel: float | None
    auprc_pixel: float | None
    f1_max_pixel: float | None


def _f1_max_from_pr(scores: np.ndarray, labels: np.ndarray) -> float:
    if labels.sum() == 0 or labels.sum() == len(labels):
        return 0.0
    p, r, _ = precision_recall_curve(labels, scores)
    denom = (p + r)
    f1 = np.where(denom > 0, 2 * p * r / np.maximum(denom, 1e-12), 0.0)
    return float(np.nanmax(f1))


def compute_image_metrics(image_scores, labels) -> dict:
    image_scores = np.asarray(image_scores, dtype=np.float64).ravel()
    labels = np.asarray(labels, dtype=np.int32).ravel()
    return {
        "auroc_image": float(roc_auc_score(labels, image_scores)),
        "auprc_image": float(average_precision_score(labels, image_scores)),
        "f1_max_image": _f1_max_from_pr(image_scores, labels),
    }


def compute_pixel_metrics(pixel_scores, masks, subsample: int | None = 200_000) -> dict:
    ps = np.asarray(pixel_scores).reshape(-1).astype(np.float64)
    gt = np.asarray(masks).reshape(-1).astype(np.int32)
    if subsample is not None and ps.size > subsample:
        idx = np.random.default_rng(0).choice(ps.size, size=subsample, replace=False)
        ps = ps[idx]; gt = gt[idx]
    if gt.sum() == 0:
        return {"auroc_pixel": None, "auprc_pixel": None, "f1_max_pixel": None}
    return {
        "auroc_pixel": float(roc_auc_score(gt, ps)),
        "auprc_pixel": float(average_precision_score(gt, ps)),
        "f1_max_pixel": _f1_max_from_pr(ps, gt),
    }


def compute_all(image_scores, labels, pixel_scores=None, masks=None) -> AnomalyMetrics:
    img = compute_image_metrics(image_scores, labels)
    pix = (compute_pixel_metrics(pixel_scores, masks)
           if pixel_scores is not None and masks is not None
           else {"auroc_pixel": None, "auprc_pixel": None, "f1_max_pixel": None})
    return AnomalyMetrics(
        auroc_image=img["auroc_image"],
        auprc_image=img["auprc_image"],
        f1_max_image=img["f1_max_image"],
        auroc_pixel=pix["auroc_pixel"],
        auprc_pixel=pix["auprc_pixel"],
        f1_max_pixel=pix["f1_max_pixel"],
    )
