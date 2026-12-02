"""Canonical configuration — single source of truth for the DIFD HSIC sweep.

These are the *validated* hyper-parameters from the research log. train.py,
eval_separation.py, eval_detection.py and run_all.sh all read their defaults
from here so the reproduction matches the reported numbers.

DO NOT change these if you want to reproduce the headline table. They are the
exact settings behind the "expected numbers" block in README.md.
"""
from __future__ import annotations

# ---------- backbone ----------
BACKBONE_NAME = "dinov2_vitl14"      # torch.hub facebookresearch/dinov2
RETURN_LAYERS = (11, 17, 23)         # ViT-L blocks -> concat 1024*3 = 3072
FEAT_DIM = 3072
PATCH_SIZE = 14

# ---------- image ----------
IMAGE_SIZE = 224                     # 224 / 14 = 16x16 spatial tokens
RESIZE = 256                         # short-side resize before center-crop

# ---------- DIFD model (canonical) ----------
D_INV = 384
D_DOM = 128
LAMBDA_ORTH = 0.1
LAMBDA_DOM_CLS = 1.0
LAMBDA_ADV = 0.1
LAMBDA_RECON = 0.0
INIT = "orthogonal"

# ---------- training ----------
EPOCHS = 12
LR = 1e-4
WEIGHT_DECAY = 1e-4
BATCH_SIZE = 32
AMP = True
EVAL_EVERY = 5                       # diagnostic eval cadence (matches original; final epoch always evaluated)

# ---------- HSIC ----------
HSIC_SIGMA = "median"                # RBF median heuristic
HSIC_SUBSAMPLE = 512                 # O(n^2) diagnostic sub-sample size

# ---------- sweep grid ----------
LAMBDA_HSIC_SWEEP = (0.0, 0.5, 1.0, 2.0, 5.0)
SEEDS = (42, 43, 44, 45, 46)

# ---------- PaDiM detection ----------
# matched-frozen baseline = full DINOv2 PaDiM (subspace projection)
PADIM_FROZEN_DPROJ = 550
PADIM_FROZEN_PROJ = "subspace"
# DIFD z_inv PaDiM (gaussian projection, d_proj clipped to d_inv)
PADIM_DIFD_PROJ = "gaussian"
PADIM_COV_REG = 0.01
PADIM_IMAGE_SCORE = "max"            # image AUROC = patch-max
PADIM_TOPK = 5
POOL_FROZEN_VS = 1                   # frozen-vs baseline pool_kernel
POOL_DIFD_MATCHED = 3               # DIFD matched pool_kernel (and matched-frozen)


def difd_config_dict(n_domains: int, lambda_hsic: float, seed: int) -> dict:
    """Canonical DIFDConfig kwargs (model/loss only; lambda_hsic lives in train loop)."""
    return dict(
        feat_dim=FEAT_DIM,
        d_inv=D_INV,
        d_dom=D_DOM,
        n_domains=n_domains,
        lambda_orth=LAMBDA_ORTH,
        lambda_dom_cls=LAMBDA_DOM_CLS,
        lambda_adv=LAMBDA_ADV,
        lambda_recon=LAMBDA_RECON,
        init=INIT,
        seed=seed,
    )
