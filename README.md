# DIFD — Domain-Invariant Feature Disentanglement (reproduction)

Reproduction package for

> C. Lee, M.-J. Kang, K. Lee, and D. Lee, "When HSIC-Independence Disentanglement
> Does Not Transfer: A Reproducible Negative Result on Domain Generalization for
> Frozen-Backbone Industrial Anomaly Detection," IEEE IEEM 2026 (paper IEEM26-F-0422).

Self-contained, **public-asset** reproduction of the DIFD HSIC-independence
separation study on frozen DINOv2. It reproduces the central (negative) result:

> A linear z_inv / z_dom split trained with an HSIC independence penalty learns
> statistical independence **in-domain** (MVTec-AD: CKA 0.902 -> 0.092 at λ = 2),
> but that independence **does not transfer** (VisA: CKA stays 0.81–0.98), and
> a stronger penalty **does not improve detection**: VisA image AUROC drops by
> 0.28 / 0.31 pt at λ = 2 / 5 (Bonferroni-significant), MVTec-AD changes by
> < 0.1 pt (n.s.). The apparent +5.20 pt gain over an off-the-shelf frozen
> PaDiM (pool k = 1) shrinks to **+0.14 pt (p = 0.118)** once the frozen baseline
> uses the same pooling kernel (k = 3): it is a **pooling artifact**, not
> evidence of disentanglement.

Everything here runs from public assets only:
- **MVTec-AD** — https://www.mvtec.com/company/research/datasets/mvtec-ad
- **VisA** — https://github.com/amazon-science/spot-diff (Visual Anomaly dataset)
- **DINOv2-L** — `torch.hub.load("facebookresearch/dinov2", "dinov2_vitl14")`

The server-only modules (DINOv2 wrapper, datasets, PaDiM) were re-implemented
with standard public APIs. The **model, every loss term, the HSIC/CKA
diagnostics and their normalizations/dimensions are byte-faithful ports** of the
validated research code (`difd.py`, `train_difd.py`).

> [!NOTE]
> A validation run of this package (torch 2.7 + CUDA 12.6, RTX A5000) reproduced
> the seed-42 headline: λ = 2 in-domain CKA 0.072 (paper 5-seed mean 0.092),
> transfer CKA 0.839, acc_inv 0.755, HSIC 0.003, and detection parity between
> DIFD and the matched-frozen (k = 3) baseline. Run the 1-category / 1-epoch
> smoke test below first on your own setup. Library and hardware differences
> (and the cv2 -> torchvision resize swap, see §8) can move the last decimals.

---

## 1. Install

```bash
# install torch matching your CUDA from pytorch.org, then:
pip install -r requirements.txt
```

First DINOv2 load downloads weights from torch.hub (needs internet once; cached
under `~/.cache/torch/hub`).

## 2. Data layout

```
$MVTEC_ROOT/<category>/train/good/*.png
$MVTEC_ROOT/<category>/test/<defect>/*.png
$MVTEC_ROOT/<category>/ground_truth/<defect>/*_mask.png      # 15 categories

$VISA_ROOT/split_csv/1cls.csv
$VISA_ROOT/<category>/Data/Images/{Normal,Anomaly}/*.JPG
$VISA_ROOT/<category>/Data/Masks/Anomaly/*.png               # 12 categories
```

## 3. Smoke test (do this first)

One category, one epoch — confirms backbone download, data wiring, loss, and
the diagnostic all run on your machine in a couple of minutes:

```bash
python train.py --mvtec_root "$MVTEC_ROOT" --smoke \
    --lambda_hsic 2.0 --seed 42 --save_path runs/smoke.pt

# optional: a tiny detection check on one category
python eval_detection.py --variant frozen --dataset mvtec --category bottle \
    --mvtec_root "$MVTEC_ROOT" --seed 42 --out_dir results/det_smoke
```

Expect the training log to print `acc_inv`, `acc_dom`, `cka`, `hsic` on the
final (only) epoch, and a saved `runs/smoke.pt`.

## 4. Full reproduction

```bash
# single GPU (serial):
MVTEC_ROOT=/data/mvtec VISA_ROOT=/data/visa NGPU=1 bash run_all.sh

# 8 GPUs, one job per GPU:
MVTEC_ROOT=/data/mvtec VISA_ROOT=/data/visa NGPU=8 bash run_all.sh

# explicit GPUs, several slots per GPU (a slot is one entry; ~7 GB per job):
MVTEC_ROOT=/data/mvtec VISA_ROOT=/data/visa GPU_IDS="4 5 6 7 4 5 6 7 4 5 6 7" bash run_all.sh
```

Pipeline: train (5 lambdas x 5 seeds = 25 ckpts) -> separation eval (MVTec +
VisA) -> detection eval (DIFD pool=3, matched-frozen pool=1 & pool=3) ->
`aggregate.py` -> `make_figures.py`.

Outputs:
- `results/sep/*.csv`, `results/det/*.csv` — per-run
- `results/agg_separation.csv`, `results/agg_detection.csv` — tidy
- `figs/fig1_transfer_collapse.png`, `fig2_decoupling.png`, `fig3_detection_delta.png`

Jobs are pinned with a per-job `CUDA_VISIBLE_DEVICES`; a GPU never holds more
jobs than it has slots. `eval_detection.py` writes no CSV if any category fails
(an out-of-memory failure would otherwise leave a silently incomplete average).
All scripts skip finished checkpoints / result files, so a re-run resumes.

### 4a. Design 2 — 2^4 factorial (paper Table II)

```bash
MVTEC_ROOT=/data/mvtec VISA_ROOT=/data/visa NGPU=4 bash run_e1.sh   # after run_all.sh
python analyze_e1.py --results_dir results_e1
```

Factors: HSIC weight {0, 2} x orthogonality weight {0, 0.1} x adversarial weight
{0, 0.1} (training) x pooling kernel {1, 3} (detection only); blocks = the 5 seeds.
The (0.1, 0.1) corner reuses the `run_all.sh` checkpoints. `analyze_e1.py`
computes every main effect and interaction as a within-seed contrast and tests
its mean over seeds (df = 4); it writes `results_e1/e1_cells.csv` and
`results_e1/e1_effects.csv`.

### 4b. Design 3 — leave-one-category-out (paper Table III)

```bash
MVTEC_ROOT=/data/mvtec NGPU=4 bash run_e2.sh                        # 375 models
python analyze_e2.py --results_dir results_e2 --canonical_dir results
```

For every (held-out category, lambda, seed): `train.py --exclude_category C`,
`eval_lodo.py` (recall / within-category CKA and HSIC of the held-out vs the 14
seen categories) and `eval_detection.py --category C`. `analyze_e2.py` averages
the 15 folds per seed, compares each lambda with lambda = 0 by a seed-paired
t-test and writes `results_e2/e2_per_seed.csv`, `results_e2/e2_summary.csv`.

## 5. Canonical configuration (single source of truth: `configs.py`)

| item | value |
|---|---|
| backbone | frozen DINOv2-L, blocks (11,17,23) concat -> feat_dim 3072 |
| image | 224 (resize short-side 256 -> center-crop), patch 14 -> 16x16 tokens |
| DIFD | d_inv=384, d_dom=128, orthogonal init, no bias |
| loss weights | orth=0.1, dom_cls=1.0, adv=0.1, recon=0.0 |
| HSIC | RBF median heuristic, biased tr(KHLH)/(n-1)^2; sweep lambda in {0, 0.5, 1, 2, 5} |
| optim | AdamW lr 1e-4, wd 1e-4, batch 32, AMP, 12 epochs |
| seeds | {42, 43, 44, 45, 46} |
| domain label | MVTec category index (15 domains, unified) |
| detection | PaDiM on z_inv, image AUROC = patch-max, pool_kernel=3 |
| baseline | matched-frozen = full DINOv2 PaDiM at pool=3 (== DIFD); pool=1 also run as an unmatched reference |

## 6. Expected numbers (paper values)

Reference values from the paper (mean over seeds 42–46). Minor decimal drift is
expected on different libraries/hardware; the **ordering and the paired deltas**
are the finding.

**Design 1 — separation and detection vs λ (paper Table I)**

| λ_HSIC | CKA in (MVTec-AD) | CKA transfer (VisA) | acc_inv (MVTec-AD) | AUROC MVTec-AD | AUROC VisA |
|---:|---:|---:|---:|---:|---:|
| 0   | 0.902 | 0.979 | 1.000 | 99.00 | 92.29 |
| 0.5 | 0.762 | 0.972 | 1.000 | 99.00 | 92.26 |
| 1   | 0.582 | 0.964 | 1.000 | 99.00 | 92.24 |
| 2   | 0.092 | 0.807 | 0.738 | 98.95 | 92.01 |
| 5   | 0.132 | 0.930 | 0.899 | 98.93 | 91.98 |
| frozen, k = 1 (unmatched) | – | – | – | 93.80 | 90.51 |
| **frozen, k = 3 (matched)** | – | – | – | **98.86** | **92.27** |

DIFD rows use pooling kernel k = 3. In-domain CKA collapses ~10x and HSIC falls
~9x, while transfer CKA barely moves: the learned independence is
dataset-specific.

**Headline statistics (seed-paired t-tests vs λ = 0, df = 4)**

- VisA: −0.28 pt at λ = 2 (t = −7.80) and −0.31 pt at λ = 5 (t = −8.26);
  Bonferroni-adjusted p = 0.012 / 0.009 over 8 comparisons.
- MVTec-AD: −0.05 / −0.07 pt, not significant (p = 0.158 / 0.103).
- The 95% CIs of all eight differences exclude gains larger than 0.06 pt;
  largest minimum detectable effect 0.09 pt (MVTec-AD) / 0.10 pt (VisA).
- Over the 25 runs, CKA_in and AUROC are **positively** correlated
  (r = 0.47 MVTec-AD, 0.85 VisA): more independence goes with slightly lower AUROC.

**Pooling artifact.** DIFD λ = 0 vs frozen k = 1 looks like +5.20 pt (MVTec-AD)
/ +1.78 pt (VisA). Against the matched frozen k = 3 baseline it is +0.14 / +0.02 pt
(p = 0.118 / 0.732). The matched baseline keeps PaDiM's standard 550-channel
random subset; only the pooling kernel is matched. `aggregate.py`'s
`d_vs_matched` column compares against `frozen3` and also prints `d_vs_pool1` so
the artifact stays visible.

**Design 2 — 2^4 factorial main effects on AUROC, pt (paper Table II)**

| effect | MVTec-AD | VisA |
|---|---:|---:|
| A: HSIC 0 -> 2 | −0.01 | −0.09 |
| B: orthogonality 0 -> 0.1 | 0.00 | 0.00 |
| C: adversarial 0 -> 0.1 | +0.01 | +0.03 |
| D: pooling k 1 -> 3 | **+4.96*** | **+1.63*** |
| A×D | −0.04 | **−0.14*** |

\* significant after Bonferroni correction over 20 tests.

**Design 3 — leave-one-category-out (paper Table III).** Held-out categories
keep recall 1.000 at every λ, and their within-category CKA falls only
0.83 -> 0.76 at λ = 2 (seen categories: 0.83 -> 0.48). Held-out AUROC changes by
−0.07 / −0.06 pt at λ = 2 / 5: no detection gain on unseen categories.

## 7. Hardware

Reference runs: remote container, NVIDIA RTX A5000 24GB x8. A single A5000 runs
the full sweep serially in a few hours; any >=12GB CUDA GPU is sufficient
(batch 32, AMP). CPU works for the smoke test only.

## 8. Implementation notes

- **Faithful (verified against source):** DIFD forward, `frobenius_orth_loss`
  `||W_inv W_dom^T||_F^2/(d_inv*d_dom)`, `hsic_loss` (RBF median heuristic,
  biased `tr(KHLH)/(n-1)^2`), `linear_cka` (centered), nearest-prototype domain
  accuracy, GRL (alpha = lambda_adv), the full loss synthesis, AMP/seed handling,
  and the diagnostic CSV schema — all ported line-for-line from `difd.py` /
  `train_difd.py`.
- **Re-implemented (public API):** the DINOv2 backbone uses
  `get_intermediate_layers(n=(11,17,23), reshape=True, norm=False)` — **raw**
  intermediate features, matching the original server extractor (validated
  2026-06-28; `norm=True` weakens the learned separation, lam2 in-domain CKA
  0.53 vs 0.09 — set `DIFD_BACKBONE_NORM=1` if you want the normed variant,
  see `difd/backbone.py`); the original
  server wrapper's exact return-layer plumbing could differ in
  detail. PaDiM is a standard implementation that preserves the load-bearing
  knobs (multi-layer concat, `pool_kernel`, gaussian-vs-subspace projection,
  patch-max image score); the original server PaDiM's projection RNG and any
  anomaly-map blur are not byte-identical, so absolute AUROC may shift slightly
  while the **ordering and deltas** (the actual finding) are robust.
- **cv2 -> torchvision:** the data loader uses Pillow/torchvision (BILINEAR +
  antialias) instead of OpenCV (INTER_AREA/INTER_LINEAR). Geometry and ImageNet
  normalization are identical; sub-pixel interpolation differs and can move AUROC
  by <0.1 pt.

## Citation

```bibtex
@inproceedings{lee2026hsic,
  title     = {When {HSIC}-Independence Disentanglement Does Not Transfer: A Reproducible
               Negative Result on Domain Generalization for Frozen-Backbone Industrial
               Anomaly Detection},
  author    = {Lee, Changhyun and Kang, Min-Ji and Lee, Kangwoo and Lee, Donghee},
  booktitle = {Proc. IEEE Int. Conf. Industrial Engineering and Engineering Management (IEEM)},
  year      = {2026}
}
```

Code is released under the [MIT License](LICENSE).

Contact: Changhyun Lee (dns05018@g.skku.edu). Datasets are not
redistributed here; download MVTec-AD and VisA from their official sources and
follow their licenses.
