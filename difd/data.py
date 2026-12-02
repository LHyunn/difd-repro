"""MVTec-AD + VisA loaders (public folder layout, PIL/torchvision only).

Clean public-API re-implementation of the server-only data.mvtec / data.visa.
Same item contract as the original loaders:

    {"image": (3,H,W) float32 ImageNet-normalized,
     "mask":  (H,W) float32 in {0,1},
     "label": int 0=good / 1=anomaly,
     "defect_type": str}

The unified domain-tagged loader stacks the 15 MVTec categories (domain =
category index 0..14), matching the original `make_unified_loader`.

Faithfulness note: the original used OpenCV (BGR->RGB, INTER_AREA/INTER_LINEAR
short-side resize + center-crop). Here we use torchvision transforms
(BILINEAR + antialias) so requirements stay to Pillow/torchvision. The geometry
(short-side resize -> center crop, ImageNet normalization, RGB) is identical;
sub-pixel interpolation differs slightly and can move AUROC by <0.1 pt.
"""
from __future__ import annotations

import csv
from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import ConcatDataset, DataLoader, Dataset
from torchvision import transforms
from torchvision.transforms import InterpolationMode

MVTEC_CATEGORIES: tuple[str, ...] = (
    "bottle", "cable", "capsule", "carpet", "grid",
    "hazelnut", "leather", "metal_nut", "pill", "screw",
    "tile", "toothbrush", "transistor", "wood", "zipper",
)

VISA_CATEGORIES: tuple[str, ...] = (
    "candle", "capsules", "cashew", "chewinggum", "fryum",
    "macaroni1", "macaroni2", "pcb1", "pcb2", "pcb3", "pcb4", "pipe_fryum",
)

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)

_IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".JPG", ".PNG", ".JPEG")


def _build_transforms(image_size: int, resize: int):
    img_tf = transforms.Compose([
        transforms.Resize(resize, interpolation=InterpolationMode.BILINEAR, antialias=True),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])
    mask_tf = transforms.Compose([
        transforms.Resize(resize, interpolation=InterpolationMode.NEAREST),
        transforms.CenterCrop(image_size),
    ])
    return img_tf, mask_tf


def _load_image(img_tf, path: str) -> torch.Tensor:
    with Image.open(path) as im:
        return img_tf(im.convert("RGB"))


def _load_mask(mask_tf, path: str | None, image_size: int) -> torch.Tensor:
    if not path:
        return torch.zeros((image_size, image_size), dtype=torch.float32)
    with Image.open(path) as im:
        m = mask_tf(im.convert("L"))
    arr = torch.from_numpy(_pil_to_uint8(m)).float()
    return (arr > 127).float()


def _pil_to_uint8(im: Image.Image):
    import numpy as np
    return np.asarray(im, dtype="uint8")


# ---------------------------------------------------------------- MVTec ----

@dataclass
class _Sample:
    image_path: str
    mask_path: str | None
    defect_type: str
    is_anomaly: bool


def _list_images(d: Path) -> list[Path]:
    if not d.exists():
        return []
    return sorted(p for p in d.iterdir() if p.suffix in _IMG_EXT)


def _list_mvtec(root: Path, category: str) -> tuple[list[_Sample], list[_Sample]]:
    cat_dir = root / category
    if not cat_dir.exists():
        raise FileNotFoundError(f"category dir not found: {cat_dir}")
    train = [_Sample(str(p), None, "good", False)
             for p in _list_images(cat_dir / "train" / "good")]
    test: list[_Sample] = []
    test_dir = cat_dir / "test"
    gt_dir = cat_dir / "ground_truth"
    for sub in sorted(p for p in test_dir.iterdir() if p.is_dir()):
        defect = sub.name
        is_anom = defect != "good"
        for img in _list_images(sub):
            mask_path: str | None = None
            if is_anom:
                cand = gt_dir / defect / f"{img.stem}_mask.png"
                if cand.exists():
                    mask_path = str(cand)
            test.append(_Sample(str(img), mask_path, defect, is_anom))
    return train, test


class MVTecAD(Dataset):
    """Single-category MVTec-AD. split='train' (good only) | 'test' (good+defect)."""

    def __init__(self, root, category: str, split: str = "train",
                 image_size: int = 224, resize: int = 256, return_path: bool = False):
        if category not in MVTEC_CATEGORIES:
            raise ValueError(f"unknown MVTec category: {category!r}")
        if split not in ("train", "test"):
            raise ValueError(f"split must be 'train' or 'test', got {split!r}")
        self.image_size = image_size
        self.return_path = return_path
        self.img_tf, self.mask_tf = _build_transforms(image_size, resize)
        train, test = _list_mvtec(Path(root), category)
        self.samples = train if split == "train" else test
        if not self.samples:
            raise RuntimeError(f"no samples for {category}/{split} under {root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        out = {
            "image": _load_image(self.img_tf, s.image_path),
            "mask": _load_mask(self.mask_tf, s.mask_path, self.image_size),
            "label": int(s.is_anomaly),
            "defect_type": s.defect_type,
        }
        if self.return_path:
            out["image_path"] = s.image_path
            out["mask_path"] = s.mask_path or ""
        return out


# ----------------------------------------------------------------- VisA ----

def _load_visa_split(root: Path, category: str, split: str) -> list[_Sample]:
    if split not in ("train", "test"):
        raise ValueError(f"split must be 'train' or 'test', got {split!r}")
    csv_path = root / "split_csv" / "1cls.csv"
    if not csv_path.exists():
        raise FileNotFoundError(f"VisA split csv not found: {csv_path}")
    out: list[_Sample] = []
    with open(csv_path, newline="", encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            if r["object"] != category or r["split"] != split:
                continue
            label = r["label"]
            if split == "train" and label != "normal":
                continue
            img_path = root / r["image"].strip()
            mask_rel = (r.get("mask") or "").strip()
            mask_path = (root / mask_rel) if mask_rel else None
            is_anom = (label == "anomaly")
            out.append(_Sample(
                str(img_path), str(mask_path) if mask_path else None,
                "anomaly" if is_anom else "good", is_anom,
            ))
    return out


class VisAAD(Dataset):
    """Single-category VisA (1cls.csv split). Same contract as MVTecAD."""

    def __init__(self, root, category: str, split: str = "train",
                 image_size: int = 224, resize: int = 256, return_path: bool = False):
        if category not in VISA_CATEGORIES:
            raise ValueError(f"unknown VisA category: {category!r}")
        self.image_size = image_size
        self.return_path = return_path
        self.img_tf, self.mask_tf = _build_transforms(image_size, resize)
        self.samples = _load_visa_split(Path(root), category, split)
        if not self.samples:
            raise RuntimeError(f"no samples for {category}/{split} under {root}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        out = {
            "image": _load_image(self.img_tf, s.image_path),
            "mask": _load_mask(self.mask_tf, s.mask_path, self.image_size),
            "label": int(s.is_anomaly),
            "defect_type": s.defect_type,
        }
        if self.return_path:
            out["image_path"] = s.image_path
            out["mask_path"] = s.mask_path or ""
        return out


# ----------------------------------------------- domain tag + collate ----

class _DomainTagged(Dataset):
    """Wrap a Dataset so each item carries a fixed integer domain id."""

    def __init__(self, base: Dataset, domain_id: int):
        self.base = base
        self.domain_id = int(domain_id)

    def __len__(self) -> int:
        return len(self.base)

    def __getitem__(self, i: int) -> dict:
        item = self.base[i]
        if isinstance(item, dict):
            d = dict(item)
            d["domain"] = self.domain_id
            return d
        raise RuntimeError(f"unexpected base item type: {type(item)}")


def collate(batch: list[dict]) -> dict:
    out: dict = {}
    for k in batch[0]:
        v0 = batch[0][k]
        if isinstance(v0, torch.Tensor):
            out[k] = torch.stack([b[k] for b in batch], dim=0)
        elif isinstance(v0, (int, float, bool)):
            out[k] = torch.as_tensor([b[k] for b in batch])
        else:
            out[k] = [b[k] for b in batch]
    return out


# ----------------------------------------------------------- builders ----

def make_unified_loader(root, split: str, image_size: int, resize: int,
                        batch_size: int, shuffle: bool, drop_last: bool = False,
                        classes=None) -> tuple[DataLoader, int, list[str]]:
    """MVTec multi-class unified loader. domain id = category index."""
    cats = list(MVTEC_CATEGORIES) if not classes else list(classes)
    datasets = [
        _DomainTagged(MVTecAD(root, cat, split, image_size=image_size, resize=resize), di)
        for di, cat in enumerate(cats)
    ]
    loader = DataLoader(
        ConcatDataset(datasets), batch_size=batch_size, shuffle=shuffle,
        num_workers=0, collate_fn=collate, drop_last=drop_last, pin_memory=True,
    )
    return loader, len(cats), cats


def build_separation_loader(dataset: str, root, image_size: int, resize: int,
                            batch_size: int) -> tuple[DataLoader, int]:
    """Domain-tagged train-good loader for separation diagnostics (mvtec|visa)."""
    if dataset == "visa":
        cats, DS = list(VISA_CATEGORIES), VisAAD
    else:
        cats, DS = list(MVTEC_CATEGORIES), MVTecAD
    dsets = [
        _DomainTagged(DS(root, c, "train", image_size=image_size, resize=resize), di)
        for di, c in enumerate(cats)
    ]
    loader = DataLoader(ConcatDataset(dsets), batch_size=batch_size, shuffle=False,
                        num_workers=0, collate_fn=collate, pin_memory=True)
    return loader, len(cats)
