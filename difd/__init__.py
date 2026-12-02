"""DIFD reproduction package — public-asset self-contained build.

Faithful port of the validated research model (difd.py) + clean public-API
re-implementations of the server-only backbone / data / PaDiM modules.

Note: `frobenius_orth_loss` is a *method* on DIFD (`difd.frobenius_orth_loss()`),
matching the original code, so it is not exported as a free function here.
"""
from .model import (
    DIFD,
    DIFDConfig,
    DIFDBackboneWrapper,
    grad_reverse,
    linear_cka,
    domain_pred_acc_via_nearest_prototype,
    hsic_loss,
)
from .backbone import DINOv2FeatureExtractor

__all__ = [
    "DIFD",
    "DIFDConfig",
    "DIFDBackboneWrapper",
    "grad_reverse",
    "linear_cka",
    "domain_pred_acc_via_nearest_prototype",
    "hsic_loss",
    "DINOv2FeatureExtractor",
]
