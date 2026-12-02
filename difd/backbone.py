"""Frozen DINOv2 feature extractor via torch.hub (public assets only).

Clean public-API re-implementation of the server-only DINOv2FeatureExtractor.
Loads `facebookresearch/dinov2 dinov2_vitl14` from torch.hub and exposes the
multi-layer spatial tokens exactly as the original wrapper did:

    out = backbone(x)                      # x: (B, 3, H, W) ImageNet-normalized
    out["spatial_layer11"]  -> (B, 1024, h, w)
    out["spatial_layer17"]  -> (B, 1024, h, w)
    out["spatial_layer23"]  -> (B, 1024, h, w)

With image_size=224 and patch_size=14 the spatial grid is 16x16. Concatenating
the three layers along the channel dim yields the 3072-d feature DIFD consumes.
"""
from __future__ import annotations

import os

import torch
from torch import nn

# Toggle the DINOv2 final-LayerNorm on the extracted intermediate layers.
# VALIDATED (2026-06-28, server-3): the original server extractor used RAW
# intermediate block features (norm=False). With norm=True the HSIC training
# converges to a much weaker separation (lam2 in-domain CKA 0.53 vs the canonical
# 0.093); norm=False reproduces the canonical numbers (5-seed lam0->lam2:
# CKA 0.896->0.093, acc_inv 1.000->0.721, HSIC 0.029->0.003; seed-42 check:
# CKA 0.072, acc_inv 0.755). Default is therefore False to reproduce out of
# the box; set DIFD_BACKBONE_NORM=1 to use the normed features.
_BACKBONE_NORM = os.environ.get("DIFD_BACKBONE_NORM", "0") not in ("0", "false", "False")

# embed dim per DINOv2 variant (ViT-L = 1024)
_EMBED_DIM = {
    "dinov2_vits14": 384,
    "dinov2_vitb14": 768,
    "dinov2_vitl14": 1024,
    "dinov2_vitg14": 1536,
}


def _resolve_device(device: str | torch.device) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return dev


class DINOv2FeatureExtractor(nn.Module):
    """Frozen DINOv2 backbone returning multi-layer spatial tokens.

    Args:
        model_name:  torch.hub entry (default "dinov2_vitl14").
        layers:      transformer block indices to expose (default (11, 17, 23)).
        device:      "cuda"/"cuda:0"/"cpu".

    Notes:
        DINOv2.get_intermediate_layers(n=<iterable>) returns the requested blocks
        in *ascending block order* regardless of the order of `n` (the model
        iterates blocks 0..L-1 and collects those in the set). We therefore store
        `self.layers` sorted ascending so the zip below aligns keys to tensors.
    """

    def __init__(
        self,
        model_name: str = "dinov2_vitl14",
        layers: tuple[int, ...] = (11, 17, 23),
        device: str | torch.device = "cuda",
    ):
        super().__init__()
        self.model_name = model_name
        self.layers = tuple(sorted(int(li) for li in layers))
        self.device = _resolve_device(device)

        # torch.hub download (cached after first run). Requires internet on first call.
        self.model = torch.hub.load("facebookresearch/dinov2", model_name)
        self.model.eval().to(self.device)
        for p in self.model.parameters():
            p.requires_grad_(False)

        self.patch_size = int(getattr(self.model, "patch_size", 14))
        self.feature_dim = _EMBED_DIM.get(
            model_name, int(getattr(self.model, "embed_dim", 1024))
        )

    @classmethod
    def from_args(cls, args) -> "DINOv2FeatureExtractor":
        device = args.device
        if device == "cuda" and getattr(args, "gpu_id", None) is not None:
            device = f"cuda:{args.gpu_id}"
        return cls(model_name=args.backbone, layers=tuple(args.layers), device=device)

    @torch.no_grad()
    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        x = x.to(self.device, non_blocking=True)
        feats = self.model.get_intermediate_layers(
            x, n=self.layers, reshape=True, return_class_token=False, norm=_BACKBONE_NORM,
        )
        return {f"spatial_layer{li}": f for li, f in zip(self.layers, feats)}

    # nn.Module.__call__ already dispatches to forward(); kept explicit for parity
    # with the original wrapper which defined __call__.
