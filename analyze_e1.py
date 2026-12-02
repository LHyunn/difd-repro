"""E1 — effect estimates of the 2^4 factorial design (run_e1.sh output).

Factors, coded -1/+1:
    A  lambda_hsic  0 / 2        B  lambda_orth  0 / 0.1
    C  lambda_adv   0 / 0.1      D  pool_kernel  1 / 3   (detection only)
Blocks: seeds. Every seed holds the complete factorial, so each effect is computed
as a contrast WITHIN a seed (mean of the + half minus mean of the - half) and the
per-seed contrasts are tested against zero with a one-sample t-test (df = n_seeds-1).
The block-by-effect interaction is the error term, which stays valid although D is
applied to the same checkpoint (split-plot).

Responses: image AUROC on MVTec / VisA (factors A-D) and CKA in-domain / transfer
(factors A-C; pooling does not touch the separation diagnostics).

Usage:  python analyze_e1.py --results_dir results_e1
Writes: <results_dir>/e1_cells.csv, <results_dir>/e1_effects.csv
"""
from __future__ import annotations

import argparse
import itertools
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

CELL = re.compile(r"h(?P<h>[\d.]+)_o(?P<o>[\d.]+)_a(?P<a>[\d.]+)")
CODE = {"A": ("h", 0.0), "B": ("o", 0.0), "C": ("a", 0.0)}   # low level of each training factor


def load(base: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    det = []
    for f in sorted((base / "det").glob("h*_o*_a*_p*/difd_lam*_seed*_*.csv")):
        m = CELL.search(f.parent.name)
        pool = int(f.parent.name.rsplit("_p", 1)[1])
        seed, ds = re.search(r"seed(\d+)_(mvtec|visa)\.csv$", f.name).groups()
        avg = pd.read_csv(f).query("category == '__avg__'")
        det.append(dict(h=float(m["h"]), o=float(m["o"]), a=float(m["a"]), pool=pool,
                        seed=int(seed), ds=ds, y=float(avg["auroc_image"].iloc[0])))
    sep = []
    for f in sorted((base / "sep").glob("h*_o*_a*_seed*.csv")):
        m = CELL.search(f.name)
        seed = int(re.search(r"seed(\d+)\.csv$", f.name).group(1))
        for _, r in pd.read_csv(f).iterrows():
            sep.append(dict(h=float(m["h"]), o=float(m["o"]), a=float(m["a"]), seed=seed,
                            kind=r["kind"], y=float(r["cka"])))
    return pd.DataFrame(det), pd.DataFrame(sep)


def code(df: pd.DataFrame, with_pool: bool) -> pd.DataFrame:
    df = df.copy()
    for name, (col, low) in CODE.items():
        df[name] = np.where(df[col] == low, -1, 1)
    if with_pool:
        df["D"] = np.where(df["pool"] == 1, -1, 1)
    return df


def effects(df: pd.DataFrame, factors: list[str], response: str) -> pd.DataFrame:
    rows = []
    n_cells = 2 ** len(factors)
    for k in range(1, len(factors) + 1):
        for combo in itertools.combinations(factors, k):
            sign = df[list(combo)].prod(axis=1)
            per_seed = []
            for seed, g in df.groupby("seed"):
                if len(g) != n_cells:
                    continue                              # incomplete block: leave it out
                s = sign.loc[g.index]
                per_seed.append(g.y[s > 0].mean() - g.y[s < 0].mean())
            e = np.asarray(per_seed)
            n = len(e)
            if n < 2:
                continue
            se = e.std(ddof=1) / np.sqrt(n)
            half = stats.t.ppf(0.975, n - 1) * se
            t = e.mean() / se if se > 0 else np.nan
            rows.append(dict(response=response, effect="x".join(combo), order=k, n_seeds=n,
                             estimate=e.mean(), ci_low=e.mean() - half, ci_high=e.mean() + half,
                             t=t, p=2 * stats.t.sf(abs(t), n - 1) if se > 0 else np.nan))
    return pd.DataFrame(rows)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results_dir", default="results_e1")
    args = ap.parse_args()
    base = Path(args.results_dir)
    det, sep = load(base)
    if det.empty and sep.empty:
        print("[analyze_e1] nothing found under", base)
        return 2

    out, cells = [], []
    for ds in ("mvtec", "visa"):
        d = code(det[det.ds == ds], with_pool=True)
        if d.empty:
            continue
        cells.append(d.groupby(["h", "o", "a", "pool"]).y.agg(["mean", "std", "count"])
                      .reset_index().assign(response=f"auroc_{ds}"))
        out.append(effects(d, ["A", "B", "C", "D"], f"auroc_{ds}"))
    for kind, name in (("in_domain", "cka_in"), ("transfer", "cka_tr")):
        s = code(sep[sep.kind == kind], with_pool=False) if not sep.empty else sep
        if s.empty:
            continue
        cells.append(s.groupby(["h", "o", "a"]).y.agg(["mean", "std", "count"])
                      .reset_index().assign(response=name))
        out.append(effects(s, ["A", "B", "C"], name))

    eff = pd.concat(out, ignore_index=True)
    pd.concat(cells, ignore_index=True).to_csv(base / "e1_cells.csv", index=False)
    eff.to_csv(base / "e1_effects.csv", index=False)
    with pd.option_context("display.width", 160, "display.float_format", "{:+.4f}".format):
        for resp, g in eff.groupby("response", sort=False):
            print(f"\n=== {resp}  (effect = mean(+) - mean(-), 95% CI over seeds) ===")
            print(g[g.order <= 2][["effect", "n_seeds", "estimate", "ci_low", "ci_high", "t", "p"]]
                  .to_string(index=False))
    print(f"\nsaved -> {base / 'e1_cells.csv'} , {base / 'e1_effects.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
