"""E2 — leave-one-category-out summary (run_e2.sh output).

For each (lambda, seed) the 15 folds are averaged, giving one value per seed:
    auroc_heldout   PaDiM image AUROC of category C, model trained WITHOUT C
    auroc_seen      same category C, canonical model trained on all 15 categories
                    (per-category rows of results/det/difd_lam*_seed*_mvtec.csv)
    recall_*        nearest-class-mean recall on z_inv (held-out vs the 14 seen)
    cka/hsic_within CKA / HSIC(z_inv, z_dom) inside a category (held-out vs seen)
Seeds are then summarised (mean, std) and each lambda is compared with lambda = 0
by a seed-paired t-test (df = n_seeds-1), as in the main sweep.

Usage:  python analyze_e2.py --results_dir results_e2 --canonical_dir results
Writes: <results_dir>/e2_per_seed.csv, <results_dir>/e2_summary.csv
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

SEP_COLS = ["recall_inv_heldout", "recall_inv_seen", "cka_within_heldout", "cka_within_seen",
            "hsic_within_heldout", "hsic_within_seen", "cka_seen_pooled", "acc_inv_seen"]


def load(base: Path, canon: Path) -> pd.DataFrame:
    rows = []
    for f in sorted((base / "sep").glob("lam*_seed*_ho-*.csv")):
        r = pd.read_csv(f).iloc[0]
        lam, seed, cat = float(r["lambda_hsic"]), int(r["seed"]), r["heldout"]
        det_f = base / "det" / cat / f"difd_lam{lam}_seed{seed}_mvtec.csv"
        if not det_f.exists():
            continue
        held = pd.read_csv(det_f).query("category == @cat")["auroc_image"]
        canon_f = canon / "det" / f"difd_lam{lam}_seed{seed}_mvtec.csv"
        seen = (pd.read_csv(canon_f).query("category == @cat")["auroc_image"]
                if canon_f.exists() else pd.Series(dtype=float))
        rows.append(dict(lam=lam, seed=seed, cat=cat,
                         auroc_heldout=float(held.iloc[0]) if len(held) else np.nan,
                         auroc_seen=float(seen.iloc[0]) if len(seen) else np.nan,
                         **{c: float(r[c]) for c in SEP_COLS}))
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results_dir", default="results_e2")
    ap.add_argument("--canonical_dir", default="results")
    args = ap.parse_args()
    base = Path(args.results_dir)
    df = load(base, Path(args.canonical_dir))
    if df.empty:
        print("[analyze_e2] nothing found under", base)
        return 2

    n_folds = df.groupby(["lam", "seed"]).cat.nunique()
    print("folds per (lambda, seed):", dict(n_folds.value_counts()))
    full = n_folds[n_folds == n_folds.max()].index           # only complete (lambda, seed) cells
    df = df.set_index(["lam", "seed"]).loc[full].reset_index()

    cols = ["auroc_heldout", "auroc_seen"] + SEP_COLS
    per_seed = df.groupby(["lam", "seed"])[cols].mean().reset_index()
    per_seed["gap"] = per_seed.auroc_heldout - per_seed.auroc_seen
    per_seed.to_csv(base / "e2_per_seed.csv", index=False)

    rows = []
    base0 = per_seed[per_seed.lam == 0.0].set_index("seed")
    for lam, g in per_seed.groupby("lam"):
        g = g.set_index("seed")
        row = dict(lam=lam, n_seeds=len(g))
        for c in cols + ["gap"]:
            row[f"{c}_mean"], row[f"{c}_std"] = g[c].mean(), g[c].std(ddof=1)
        for c in ("auroc_heldout", "gap"):
            common = g.index.intersection(base0.index)
            d = (g.loc[common, c] - base0.loc[common, c]).values
            if lam != 0.0 and len(d) >= 2 and d.std(ddof=1) > 0:
                t = d.mean() / (d.std(ddof=1) / np.sqrt(len(d)))
                row[f"d_{c}"], row[f"t_{c}"] = d.mean(), t
                row[f"p_{c}"] = 2 * stats.t.sf(abs(t), len(d) - 1)
                # MDE: smallest mean difference the paired test declares significant at 5%
                row[f"mde_{c}"] = stats.t.ppf(0.975, len(d) - 1) * d.std(ddof=1) / np.sqrt(len(d))
        rows.append(row)
    summ = pd.DataFrame(rows)
    summ.to_csv(base / "e2_summary.csv", index=False)

    show = ["lam", "n_seeds", "auroc_seen_mean", "auroc_heldout_mean", "gap_mean", "d_auroc_heldout",
            "t_auroc_heldout", "p_auroc_heldout", "mde_auroc_heldout",
            "recall_inv_seen_mean", "recall_inv_heldout_mean",
            "cka_within_seen_mean", "cka_within_heldout_mean"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        print(summ[[c for c in show if c in summ.columns]].to_string(index=False))
    print(f"\nsaved -> {base / 'e2_per_seed.csv'} , {base / 'e2_summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
