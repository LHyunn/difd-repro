"""DIFD — Domain-Invariant Feature Disentanglement on frozen DINOv2.

This module is a *faithful* re-implementation of the validated research code
(`code/models/difd.py`). The model, every loss term, the HSIC/CKA diagnostics,
their exact normalizations and tensor dimensions are byte-level identical to the
original; only server-internal deployment comments were trimmed.

Design
------
A frozen DINOv2 feature (D-dim, 3072 = 1024x3 layers for ViT-L) is linearly
split into two orthogonal sub-spaces:
  - z_inv in R^d_inv   domain-invariant defect representation  (-> anomaly score)
  - z_dom in R^d_dom   domain-specific representation          (-> domain head)

Training signals
----------------
1. L_dom_cls           CE on z_dom_pool -> domain logits
2. L_orth              ||W_inv W_dom^T||_F^2 / (d_inv*d_dom)   (orthogonal subspaces)
3. L_adv (optional)    GRL CE on z_inv_pool -> domain logits   (z_inv domain-free)
4. L_recon (optional)  ||feat - z_inv*W_inv - z_dom*W_dom||^2  (info preservation)
5. L_hsic (optional)   HSIC(z_inv_pool, z_dom_pool)            (nonlinear indep.)
"""
from __future__ import annotations

from dataclasses import dataclass

import torch
from torch import nn
from torch.autograd import Function


# ---------- Gradient reversal --------------------------------------------

class _GradReverseFn(Function):
    @staticmethod
    def forward(ctx, x, alpha):
        ctx.alpha = float(alpha)
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_out):
        return -ctx.alpha * grad_out, None


def grad_reverse(x: torch.Tensor, alpha: float = 1.0) -> torch.Tensor:
    """Domain-adversarial gradient reversal (Ganin & Lempitsky 2015)."""
    return _GradReverseFn.apply(x, alpha)


# ---------- Config -------------------------------------------------------

@dataclass
class DIFDConfig:
    feat_dim: int = 3072            # DINOv2-L (11+17+23) concat = 1024x3
    d_inv: int = 768
    d_dom: int = 256
    n_domains: int = 0              # >0 to enable domain classifiers
    lambda_orth: float = 1.0
    lambda_dom_cls: float = 0.1
    lambda_adv: float = 0.0          # GRL strength (0=off)
    lambda_recon: float = 0.0        # reconstruction (0=off)
    domain_label_source: str = "category"   # "category" | "wheel" | "image_size" | "none"
    bias: bool = False
    init: str = "orthogonal"        # "orthogonal" | "xavier"
    seed: int = 42
    inference_side: str = "z_inv"   # "z_inv" | "z_dom"


# ---------- DIFD module --------------------------------------------------

class DIFD(nn.Module):
    """Linear z_inv / z_dom disentanglement.

    Forward:
        feat: (B, D, h, w) — multi-layer concat spatial feature

    Returns dict:
        z_inv      : (B, d_inv, h, w)
        z_dom      : (B, d_dom, h, w)
        z_inv_pool : (B, d_inv) — spatial mean
        z_dom_pool : (B, d_dom)
        dom_logits : (B, n_domains)         iff n_domains>0 and lambda_dom_cls>0
        adv_logits : (B, n_domains)         iff n_domains>0 and lambda_adv>0
        feat_recon : (B, D, h, w)           iff lambda_recon>0
    """

    def __init__(self, cfg: DIFDConfig):
        super().__init__()
        self.cfg = cfg
        D = cfg.feat_dim
        self.W_inv = nn.Linear(D, cfg.d_inv, bias=cfg.bias)
        self.W_dom = nn.Linear(D, cfg.d_dom, bias=cfg.bias)
        self._init_weights(cfg.init, cfg.seed)

        if cfg.n_domains > 0 and cfg.lambda_dom_cls > 0:
            self.dom_head: nn.Linear | None = nn.Linear(cfg.d_dom, cfg.n_domains)
        else:
            self.dom_head = None

        if cfg.n_domains > 0 and cfg.lambda_adv > 0:
            self.adv_head: nn.Linear | None = nn.Linear(cfg.d_inv, cfg.n_domains)
        else:
            self.adv_head = None

    def _init_weights(self, init: str, seed: int) -> None:
        torch.manual_seed(seed)
        with torch.no_grad():
            for w in (self.W_inv.weight, self.W_dom.weight):
                if init == "orthogonal":
                    nn.init.orthogonal_(w)
                elif init == "xavier":
                    nn.init.xavier_normal_(w)
                else:
                    raise ValueError(f"unknown init: {init!r}")
            for b in (self.W_inv.bias, self.W_dom.bias):
                if b is not None:
                    nn.init.zeros_(b)

    def forward(self, feat: torch.Tensor) -> dict[str, torch.Tensor]:
        if feat.dim() != 4:
            raise ValueError(f"expected (B, D, h, w), got {tuple(feat.shape)}")
        B, D, h, w = feat.shape
        if D != self.cfg.feat_dim:
            raise ValueError(f"feat_dim mismatch: got D={D}, expected {self.cfg.feat_dim}")

        f_flat = feat.permute(0, 2, 3, 1).reshape(B, h * w, D)
        z_inv_flat = self.W_inv(f_flat)             # (B, P, d_inv)
        z_dom_flat = self.W_dom(f_flat)             # (B, P, d_dom)

        z_inv = z_inv_flat.reshape(B, h, w, -1).permute(0, 3, 1, 2).contiguous()
        z_dom = z_dom_flat.reshape(B, h, w, -1).permute(0, 3, 1, 2).contiguous()

        z_inv_pool = z_inv_flat.mean(dim=1)         # (B, d_inv)
        z_dom_pool = z_dom_flat.mean(dim=1)         # (B, d_dom)

        out: dict[str, torch.Tensor] = {
            "z_inv": z_inv,
            "z_dom": z_dom,
            "z_inv_pool": z_inv_pool,
            "z_dom_pool": z_dom_pool,
        }

        if self.dom_head is not None:
            out["dom_logits"] = self.dom_head(z_dom_pool)
        if self.adv_head is not None:
            adv_input = grad_reverse(z_inv_pool, self.cfg.lambda_adv)
            out["adv_logits"] = self.adv_head(adv_input)
        if self.cfg.lambda_recon > 0:
            # Reconstruct: f ~ z_inv @ W_inv.weight + z_dom @ W_dom.weight
            # nn.Linear weight shape: (out, in) -> re-projection back via .weight
            feat_recon_flat = (
                z_inv_flat @ self.W_inv.weight       # (B, P, d_inv) @ (d_inv, D) -> (B, P, D)
                + z_dom_flat @ self.W_dom.weight
            )
            out["feat_recon"] = feat_recon_flat.reshape(B, h, w, D).permute(0, 3, 1, 2).contiguous()

        return out

    def frobenius_orth_loss(self) -> torch.Tensor:
        """L_orth = ||W_inv W_dom^T||_F^2 / (d_inv*d_dom).
        Normalized so it is roughly scale-free; 0 = perfect orthogonality."""
        cross = self.W_inv.weight @ self.W_dom.weight.T   # (d_inv, d_dom)
        return cross.pow(2).sum() / (self.cfg.d_inv * self.cfg.d_dom)


# ---------- Backbone wrapper for PaDiM -----------------------------------

class DIFDBackboneWrapper(nn.Module):
    """Behaves like DINOv2FeatureExtractor but exposes z_inv (or z_dom).

    Plug it into the PaDiM backbone slot and set the detector's layers=(0,);
    multi-layer concat -> DIFD -> z_inv is then exposed as a single
    "spatial_layer{exposed_layer}" key.

    Args:
        backbone:        DINOv2FeatureExtractor (frozen)
        difd:            DIFD (frozen after training)
        layers:          DINOv2 layers to concat before DIFD (default (11, 17, 23) for L)
        side:            "z_inv" (default) | "z_dom"
        exposed_layer:   key for "spatial_layer{exposed_layer}" (default 0)
    """

    def __init__(
        self,
        backbone: nn.Module,
        difd: DIFD,
        layers: tuple[int, ...] = (11, 17, 23),
        side: str = "z_inv",
        exposed_layer: int = 0,
    ):
        super().__init__()
        if side not in ("z_inv", "z_dom"):
            raise ValueError(f"side must be 'z_inv' or 'z_dom', got {side!r}")
        self.backbone = backbone
        self.difd = difd
        self.layers = tuple(layers)
        self.side = side
        self.exposed_layer = int(exposed_layer)
        self.feature_dim = difd.cfg.d_inv if side == "z_inv" else difd.cfg.d_dom
        # mimic DINOv2FeatureExtractor surface attrs
        self.patch_size = getattr(backbone, "patch_size", 14)
        self.device = getattr(backbone, "device", torch.device("cuda"))
        # ensure DIFD is frozen for inference
        for p in self.difd.parameters():
            p.requires_grad = False

    def eval(self):  # type: ignore[override]
        self.backbone.eval()
        self.difd.eval()
        return self

    def train(self, mode: bool = True):  # type: ignore[override]
        # frozen wrapper — keep both submodules in eval regardless of mode
        self.backbone.eval()
        self.difd.eval()
        return self

    @torch.no_grad()
    def __call__(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        out = self.backbone(x)
        feats = [out[f"spatial_layer{li}"] for li in self.layers]
        f_cat = torch.cat(feats, dim=1)              # (B, sum_D, h, w)
        difd_out = self.difd(f_cat)
        z = difd_out[self.side]
        return {
            f"spatial_layer{self.exposed_layer}": z,
            "spatial": z,
        }


# ---------- Diagnostics ---------------------------------------------------

def linear_cka(X: torch.Tensor, Y: torch.Tensor, eps: float = 1e-8) -> float:
    """Centered Kernel Alignment (linear).

    X: (n, dx), Y: (n, dy). Returns scalar in [0, 1]; 1 = perfectly aligned.
    """
    X = X - X.mean(dim=0, keepdim=True)
    Y = Y - Y.mean(dim=0, keepdim=True)
    num = (X.T @ Y).pow(2).sum()
    den_x = (X.T @ X).pow(2).sum().sqrt()
    den_y = (Y.T @ Y).pow(2).sum().sqrt()
    return float(num / (den_x * den_y + eps))


@torch.no_grad()
def domain_pred_acc_via_nearest_prototype(
    z: torch.Tensor, domain_labels: torch.Tensor, n_classes: int,
) -> float:
    """K-class accuracy via nearest-class-mean prototype.

    Cheap proxy for "how much domain info is in z" without learning a head.
    Lower acc on z_inv = better disentanglement.
    """
    z = z.detach().float()
    domain_labels = domain_labels.detach().long()
    n, d = z.shape
    if domain_labels.shape != (n,):
        raise ValueError(f"domain_labels shape {tuple(domain_labels.shape)} != ({n},)")
    prototypes = torch.zeros(n_classes, d, device=z.device, dtype=z.dtype)
    counts = torch.zeros(n_classes, device=z.device, dtype=z.dtype)
    prototypes.scatter_add_(0, domain_labels.unsqueeze(1).expand(-1, d), z)
    counts.scatter_add_(0, domain_labels, torch.ones_like(domain_labels, dtype=z.dtype))
    counts = counts.clamp_min(1.0)
    prototypes = prototypes / counts.unsqueeze(1)
    dists = torch.cdist(z, prototypes)               # (n, n_classes)
    pred = dists.argmin(dim=1)
    return float((pred == domain_labels).float().mean())


# ---------- HSIC nonlinear independence -----------------------------------

def _rbf_kernel(x: torch.Tensor, sigma: float | str = "median") -> torch.Tensor:
    """RBF kernel matrix K_ij = exp(-||x_i - x_j||^2 / (2 sigma^2)). x: (n, d).

    sigma="median": median heuristic sigma^2 = median{||x_i - x_j||^2} / 2.
    """
    n = x.shape[0]
    sq = (x ** 2).sum(dim=1, keepdim=True)
    dist2 = sq + sq.T - 2.0 * x @ x.T
    dist2 = dist2.clamp_min(0.0)
    if isinstance(sigma, str) and sigma == "median":
        m = dist2[torch.triu_indices(n, n, offset=1).unbind()]
        median = m.detach().median().clamp_min(1e-8)
        s2 = float(median.item()) / 2.0 + 1e-8
    else:
        s2 = float(sigma) ** 2
    return torch.exp(-dist2 / (2.0 * s2))


def hsic_loss(
    z_inv: torch.Tensor, z_dom: torch.Tensor, sigma: float | str = "median",
) -> torch.Tensor:
    """Hilbert-Schmidt Independence Criterion (RBF kernels).

    z_inv: (n, d_inv), z_dom: (n, d_dom). Returns scalar — 0 = independent.
    Biased estimator (1/(n-1)^2) tr(K H L H). Differentiable (RBF kernels).
    """
    n = z_inv.shape[0]
    if z_dom.shape[0] != n:
        raise ValueError(f"batch size mismatch: z_inv={n} z_dom={z_dom.shape[0]}")
    K = _rbf_kernel(z_inv, sigma)        # (n, n)
    L = _rbf_kernel(z_dom, sigma)
    H = torch.eye(n, device=z_inv.device, dtype=z_inv.dtype) - torch.full(
        (n, n), 1.0 / n, device=z_inv.device, dtype=z_inv.dtype,
    )
    KH = K @ H
    LH = L @ H
    # HSIC = (1 / (n-1)^2) * tr(K H L H)
    return (KH * LH.T).sum() / max((n - 1) ** 2, 1)
