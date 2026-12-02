"""Aggregate the DIFD HSIC lambda-sweep.

Reads per-run detection CSVs (results/det/*.csv) and separation CSVs
(results/sep/*.csv), then reports the canonical table:

    separation  : CKA / HSIC, in-domain (MVTec) vs transfer (VisA), mean+/-std
    detection   : image AUROC (patch-max), MVTec & VisA, mean+/-std
    baselines   : matched-frozen PaDiM (pool=1 and, if present, pool=3)

Plus the headline statistics:
    paired-t (lambda0 -> lambda2) on AUROC, MVTec & VisA
    Pearson r(CKA_in, AUROC) pooled over (seed, lambda)

numpy/pandas only (no scipy). Faithful port of the server `agg.py` with the
canonical statistics added.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

# difd_lam{lam}_seed{seed}_{ds}.csv | frozen[3]_seed{seed}_{ds}.csv
PAT = re.compile(
    r"(?:difd_lam(?P<lam>[\d.]+)_seed(?P<seed>\d+)"
    r"|frozen(?P<pool>3?)_seed(?P<fseed>\d+))_(?P<ds>mvtec|visa)\.csv$"
)


def load_detection(det_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(det_dir.glob("*.csv")):
        m = PAT.match(f.name)
        if not m:
            continue
        df = pd.read_csv(f)
        avg = df[df["category"] == "__avg__"]
        if avg.empty:
            continue
        auroc = float(avg["auroc_image"].iloc[0])
        if m.group("lam") is not None:
            rows.append(dict(model="difd", lam=float(m.group("lam")),
                             seed=int(m.group("seed")), ds=m.group("ds"), auroc=auroc))
        else:
            model = "frozen3" if m.group("pool") == "3" else "frozen"
            rows.append(dict(model=model, lam=np.nan,
                             seed=int(m.group("fseed")), ds=m.group("ds"), auroc=auroc))
    return pd.DataFrame(rows)


def load_separation(sep_dir: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(sep_dir.glob("*.csv")):
        df = pd.read_csv(f)
        for _, r in df.iterrows():
            rows.append(dict(lam=float(r["lambda_hsic"]), seed=int(r["seed"]),
                             ds=r["dataset"], kind=r["kind"], hsic=float(r["hsic"]),
                             cka=float(r["cka"]), acc_inv=float(r["acc_inv"]),
                             acc_dom=float(r["acc_dom"])))
    return pd.DataFrame(rows)


def ms(s) -> str:
    s = np.asarray(s, dtype=float)
    sd = s.std(ddof=1) if s.size > 1 else 0.0      # sample SD, as reported in the paper
    return f"{s.mean():.3f}+/-{sd:.3f}" if s.size else "n/a"


def paired_t(a, b):
    """Paired t of (a-b) across matched samples. Returns (mean_diff, t)."""
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    n = d.size
    if n < 2 or d.std(ddof=1) == 0:
        return (float(d.mean()) if n else float("nan")), float("nan")
    return float(d.mean()), float(d.mean() / (d.std(ddof=1) / np.sqrt(n)))


def pearson_r(x, y) -> float:
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 2 or np.std(x) == 0 or np.std(y) == 0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main() -> int:
    sys.stdout.reconfigure(encoding="utf-8")   # the report uses non-ASCII dashes (fails on cp949 consoles)
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results_dir", default="results")
    args = ap.parse_args()
    base = Path(args.results_dir)
    det = load_detection(base / "det")
    sep = load_separation(base / "sep")

    if sep.empty and det.empty:
        print("[aggregate] no det/ or sep/ CSVs found under", base)
        return 2

    lam_order = sorted(sep["lam"].unique()) if not sep.empty else \
        sorted(det[det.model == "difd"]["lam"].dropna().unique())

    print("=" * 104)
    print("DIFD HSIC lambda-sweep — separation x detection (mean+/-std over seeds)")
    print("  separation: CKA / HSIC lower = more separated.  detection: image AUROC(%) patch-max.")
    print("=" * 104)
    hdr = (f"{'lam':>5} | {'CKA in(MVTec)':>16} {'CKA tr(VisA)':>16} | "
           f"{'HSIC in':>11} {'HSIC tr':>11} | {'AUROC MVTec':>14} {'AUROC VisA':>14}")
    print(hdr)
    print("-" * len(hdr))
    for lam in lam_order:
        s = sep[sep.lam == lam] if not sep.empty else sep
        d = det[(det.model == "difd") & (det.lam == lam)] if not det.empty else det
        cka_in = ms(s[s.kind == "in_domain"].cka) if not sep.empty else "n/a"
        cka_tr = ms(s[s.kind == "transfer"].cka) if not sep.empty else "n/a"
        hsic_in = ms(s[s.kind == "in_domain"].hsic) if not sep.empty else "n/a"
        hsic_tr = ms(s[s.kind == "transfer"].hsic) if not sep.empty else "n/a"
        au_m = ms(d[d.ds == "mvtec"].auroc) if not det.empty else "n/a"
        au_v = ms(d[d.ds == "visa"].auroc) if not det.empty else "n/a"
        print(f"{lam:>5} | {cka_in:>16} {cka_tr:>16} | {hsic_in:>11} {hsic_tr:>11} | "
              f"{au_m:>14} {au_v:>14}")
    print("-" * len(hdr))
    if not det.empty:
        for model, label in (("frozen", "froz1"), ("frozen3", "froz3")):
            fr = det[det.model == model]
            if fr.empty:
                continue
            print(f"{label:>5} | {'—':>16} {'—':>16} | {'—':>11} {'—':>11} | "
                  f"{ms(fr[fr.ds=='mvtec'].auroc):>14} {ms(fr[fr.ds=='visa'].auroc):>14}")

    # ---------- detection delta vs baselines ----------
    def mean_auroc(model, ds, lam=None):
        if model.startswith("frozen"):
            v = det[(det.model == model) & (det.ds == ds)].auroc
        else:
            v = det[(det.model == "difd") & (det.lam == lam) & (det.ds == ds)].auroc
        return float(np.mean(v)) if len(v) else np.nan

    if not det.empty:
        print("\n" + "=" * 104)
        print("Q. separation fails on transfer — did detection beat the MATCHED baseline anyway?")
        print("   matched-frozen = frozen PaDiM at pool=3 (== DIFD's pool_kernel). The pool=1")
        print("   frozen is UNMATCHED (~7pp lower) — a pool_kernel artifact, shown for reference only.")
        print("=" * 104)
        for ds in ["mvtec", "visa"]:
            base_m = mean_auroc("frozen3", ds)     # matched-frozen (pool=3) — the real baseline
            base_u = mean_auroc("frozen", ds)      # unmatched frozen (pool=1) — artifact reference
            base_l0 = mean_auroc("difd", ds, 0.0)
            mtag = f"{base_m:.3f}" if not np.isnan(base_m) else "n/a (run pool=3)"
            print(f"\n[{ds}]  matched-frozen(pool3)={mtag}  "
                  f"frozen(pool1)={base_u:.3f}  DIFD(lam=0)={base_l0:.3f}")
            for lam in lam_order:
                a = mean_auroc("difd", ds, lam)
                kind = "in_domain" if ds == "mvtec" else "transfer"
                s = sep[(sep.lam == lam) & (sep.kind == kind)] if not sep.empty else sep
                cka = float(s.cka.mean()) if (not sep.empty and len(s)) else np.nan
                d_matched = (a - base_m) if not np.isnan(base_m) else np.nan
                print(f"   lam={lam:>4}: AUROC={a:.3f}  d_vs_matched={d_matched:+.3f}  "
                      f"d_vs_pool1={a-base_u:+.3f}  d_vs_lam0={a-base_l0:+.3f}  "
                      f"(CKA {kind[:2]}={cka:.3f})")

    # ---------- canonical statistics ----------
    print("\n" + "=" * 104)
    print("Canonical statistics")
    print("=" * 104)
    if not det.empty:
        # two-sided 5% critical values of Student t, by df = n-1
        t_crit = {2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365,
                  8: 2.306, 9: 2.262}
        for ds in ["mvtec", "visa"]:
            a0 = det[(det.model == "difd") & (det.lam == 0.0) & (det.ds == ds)].set_index("seed").auroc
            n0 = len(a0)
            for lam in [l for l in lam_order if l != 0.0]:
                al = det[(det.model == "difd") & (det.lam == lam) & (det.ds == ds)].set_index("seed").auroc
                common = sorted(set(a0.index) & set(al.index))
                if len(common) >= 2:
                    md, t = paired_t(al.loc[common].values, a0.loc[common].values)
                    # MDE: smallest mean difference the paired test declares significant at 5%
                    sd = float((al.loc[common] - a0.loc[common]).std(ddof=1))
                    mde = t_crit.get(len(common) - 1, float("nan")) * sd / np.sqrt(len(common))
                    print(f"  paired-t lam0->lam{lam:g} [{ds:5s}]: dAUROC={md:+.3f}  "
                          f"t={t:+.2f}  MDE={mde:.3f}  (n={len(common)})")
                else:
                    print(f"  paired-t lam0->lam{lam:g} [{ds:5s}]: insufficient matched seeds")

    if not sep.empty and not det.empty:
        for ds, kind in (("mvtec", "in_domain"), ("visa", "transfer")):
            merged = []
            for lam in lam_order:
                for seed in sorted(det.seed.unique()):
                    a = det[(det.model == "difd") & (det.lam == lam) & (det.ds == ds) & (det.seed == seed)].auroc
                    c = sep[(sep.lam == lam) & (sep.kind == kind) & (sep.seed == seed)].cka
                    if len(a) and len(c):
                        merged.append((float(c.iloc[0]), float(a.iloc[0])))
            if len(merged) >= 2:
                cka_v, au_v = zip(*merged)
                r = pearson_r(cka_v, au_v)
                tag = "CKA_in" if ds == "mvtec" else "CKA_tr"
                print(f"  Pearson r({tag}, AUROC_{ds}) pooled over (seed,lam): {r:+.2f}  (n={len(merged)})")

    base.mkdir(parents=True, exist_ok=True)
    if not det.empty:
        det.to_csv(base / "agg_detection.csv", index=False)
    if not sep.empty:
        sep.to_csv(base / "agg_separation.csv", index=False)
    print(f"\nsaved -> {base/'agg_detection.csv'} , {base/'agg_separation.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
