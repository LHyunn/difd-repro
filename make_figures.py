"""Render the paper's three result figures from aggregated CSVs.

Inputs (written by aggregate.py):
    results/agg_separation.csv   (lam, seed, ds, kind, hsic, cka, acc_inv, acc_dom)
    results/agg_detection.csv    (model, lam, seed, ds, auroc)

Outputs (figs/), matching the paper's Figures 2-4 (300 dpi):
    fig1_transfer_collapse.png   in-domain CKA collapses, transfer CKA stays high (HSIC inset)
    fig2_decoupling.png          separation strengthens vs detection AUROC flat-then-down
    fig3_detection_delta.png     seed-paired delta-AUROC vs lambda=0 with +-MDE band and
                                 significance markers (ns: p>=.05, *: p<.05, **: p<.01;
                                 uncorrected seed-paired t-tests, df=4)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

# Drawn at the printed size (one 3.3-in column) in Times / STIX so the lettering
# matches the body text of the paper; 600 dpi as the IEEM template asks for line art.
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "STIXGeneral", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 7.5, "axes.linewidth": 0.6, "lines.linewidth": 1.1, "lines.markersize": 3.5,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
})
RED, BLUE, TEAL, ORANGE = "#c0392b", "#2471a3", "#1abc9c", "#e67e22"
DPI = 600
COL = (3.3, 1.45)    # figure size (in)
# two-sided critical values of Student t, df=4
T_CRIT_05, T_CRIT_01 = 2.776, 4.604


def _mean_std(sep, kind, col):
    sub = sep[sep.kind == kind]
    lams = sorted(sep.lam.unique())
    m = np.array([sub[sub.lam == l][col].mean() for l in lams])
    s = np.array([sub[sub.lam == l][col].std() for l in lams])
    return lams, m, s


def fig_transfer_collapse(sep, out):
    lams, cka_in, cka_in_s = _mean_std(sep, "in_domain", "cka")
    _, cka_tr, cka_tr_s = _mean_std(sep, "transfer", "cka")
    _, hs_in, _ = _mean_std(sep, "in_domain", "hsic")
    _, hs_tr, _ = _mean_std(sep, "transfer", "hsic")
    x = np.arange(len(lams))

    fig, ax = plt.subplots(figsize=COL)
    ax.plot(x, cka_in, "o-", color=RED, label="In-domain")
    ax.fill_between(x, cka_in - cka_in_s, cka_in + cka_in_s, color=RED, alpha=0.2)
    ax.plot(x, cka_tr, "s--", color=BLUE, label="Transfer")
    ax.fill_between(x, cka_tr - cka_tr_s, cka_tr + cka_tr_s, color=BLUE, alpha=0.2)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l:g}" for l in lams])
    ax.set_xlabel(r"HSIC weight $\lambda$")
    ax.set_ylabel(r"CKA($\bar{z}_{\mathrm{inv}}$, $\bar{z}_{\mathrm{dom}}$)")
    ax.set_ylim(0, 1.05)
    # short legend in the gap right of the in-domain drop, HSIC inset in the empty lower-left corner
    ax.legend(loc="center right", bbox_to_anchor=(1.0, 0.46), fontsize=6.5, frameon=False,
              handlelength=1.4, handletextpad=0.5, borderaxespad=0.15)

    ins = ax.inset_axes([0.11, 0.14, 0.34, 0.33])
    ins.plot(x, hs_in, "o-", color=RED, ms=2, lw=0.8)
    ins.plot(x, hs_tr, "s--", color=BLUE, ms=2, lw=0.8)
    ins.set_title("HSIC", fontsize=6.5, pad=2)
    ins.set_xticks(x)
    ins.set_xticklabels([f"{l:g}" for l in lams])
    ins.set_yticks([0, 0.05])
    ins.tick_params(axis="both", labelsize=6.5, length=2, pad=1)

    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print("saved", out)


def fig_decoupling(sep, det, out):
    lams, cka_in, _ = _mean_std(sep, "in_domain", "cka")
    _, acc_in, _ = _mean_std(sep, "in_domain", "acc_inv")
    det_d = det[det.model == "difd"]
    au_m = np.array([det_d[(det_d.lam == l) & (det_d.ds == "mvtec")].auroc.mean() for l in lams])
    au_v = np.array([det_d[(det_d.lam == l) & (det_d.ds == "visa")].auroc.mean() for l in lams])
    x = np.arange(len(lams))

    # per-seed Pearson r between CKA_in and AUROC across the (lambda, seed) grid
    cka_ps = (sep[sep.kind == "in_domain"]
              .groupby(["lam", "seed"], as_index=False).cka.mean())
    rs = {}
    for ds in ("mvtec", "visa"):
        au_ps = det_d[det_d.ds == ds].groupby(["lam", "seed"], as_index=False).auroc.mean()
        merged = cka_ps.merge(au_ps, on=["lam", "seed"])
        rs[ds] = merged.cka.corr(merged.auroc)

    fig, ax1 = plt.subplots(figsize=COL)
    l1, = ax1.plot(x, cka_in, "o-", color=RED, label=r"CKA in-domain $\downarrow$")
    l2, = ax1.plot(x, acc_in, "D--", color=ORANGE, label="acc_inv (z_inv domain-id)")
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"{l:g}" for l in lams])
    ax1.set_xlabel(r"HSIC independence weight $\lambda$")
    ax1.set_ylabel("separation / representation", color=RED)
    ax1.tick_params(axis="y", labelcolor=RED)
    ax1.set_ylim(0, 1.05)

    ax2 = ax1.twinx()
    l3, = ax2.plot(x, au_m, "s-", color=BLUE, label="AUROC MVTec")
    l4, = ax2.plot(x, au_v, "^-", color=TEAL, label="AUROC VisA")
    ax2.set_ylabel("detection image AUROC (%)", color=BLUE)
    ax2.tick_params(axis="y", labelcolor=BLUE)
    ax2.set_ylim(91.5, 99.3)

    ax1.set_title(f"r(CKA, AUROC) = {rs['mvtec']:+.2f} (MVTec-AD), {rs['visa']:+.2f} (VisA)", fontsize=7)
    ax1.legend(handles=[l1, l2, l3, l4], loc="center left", fontsize=6, frameon=False)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print("saved", out)


def fig_detection_delta(det, out):
    """Seed-paired delta-AUROC vs the lambda=0 baseline of the SAME pipeline."""
    det_d = det[det.model == "difd"]
    lams = [l for l in sorted(det_d.lam.dropna().unique()) if l != 0.0]
    x = np.arange(len(lams))
    width = 0.38

    fig, ax = plt.subplots(figsize=COL)
    # MDE of the paired test (smallest mean difference declared significant at 5%);
    # the band shows the largest one over datasets and levels
    mdes = []
    for ds in ("mvtec", "visa"):
        s0 = det_d[(det_d.lam == 0.0) & (det_d.ds == ds)].set_index("seed").auroc
        for l in lams:
            d = (det_d[(det_d.lam == l) & (det_d.ds == ds)].set_index("seed").auroc - s0).dropna()
            mdes.append(T_CRIT_05 * d.std() / np.sqrt(len(d)))
    band = max(mdes)
    ax.axhspan(-band, band, color="0.55", alpha=0.25, zorder=0)

    for i, (ds, color, lab) in enumerate((("mvtec", BLUE, "MVTec-AD"),
                                          ("visa", TEAL, "VisA"))):
        s0 = det_d[(det_d.lam == 0.0) & (det_d.ds == ds)].set_index("seed").auroc
        deltas, marks = [], []
        for l in lams:
            sl = det_d[(det_d.lam == l) & (det_d.ds == ds)].set_index("seed").auroc
            d = (sl - s0).dropna()
            deltas.append(d.mean())
            t = d.mean() / (d.std() / np.sqrt(len(d)))
            marks.append("**" if abs(t) >= T_CRIT_01
                         else "*" if abs(t) >= T_CRIT_05 else "ns")
        xs = x + (i - 0.5) * width
        ax.bar(xs, deltas, width, color=color, label=lab, zorder=2)
        for xi, di, mk in zip(xs, deltas, marks):
            ax.annotate(mk, (xi, min(di, 0)), textcoords="offset points",
                        xytext=(0, -7), ha="center", fontsize=6.5)

    ax.axhline(0, color="k", lw=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([f"{l:g}" for l in lams])
    ax.set_xlabel(r"HSIC weight $\lambda$ (compared with $\lambda=0$)")
    ax.set_ylabel("Change in AUROC (pt)")
    handles = [Patch(color="0.55", alpha=0.25, label="±MDE (largest)"),
               Patch(color=BLUE, label="MVTec-AD"), Patch(color=TEAL, label="VisA")]
    ax.legend(handles=handles, loc="lower left", fontsize=6.5, frameon=False)
    lo = ax.get_ylim()[0]
    ax.set_ylim(lo - 0.035, band + 0.03)
    fig.tight_layout()
    fig.savefig(out, dpi=DPI)
    plt.close(fig)
    print("saved", out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--results_dir", default="results")
    ap.add_argument("--out_dir", default="figs")
    args = ap.parse_args()
    base = Path(args.results_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sep_p = base / "agg_separation.csv"
    det_p = base / "agg_detection.csv"
    sep = pd.read_csv(sep_p) if sep_p.exists() else pd.DataFrame()
    det = pd.read_csv(det_p) if det_p.exists() else pd.DataFrame()

    if not sep.empty:
        fig_transfer_collapse(sep, out_dir / "fig1_transfer_collapse.png")
    if not sep.empty and not det.empty:
        fig_decoupling(sep, det, out_dir / "fig2_decoupling.png")
    if not det.empty:
        fig_detection_delta(det, out_dir / "fig3_detection_delta.png")
    if sep.empty and det.empty:
        print("[make_figures] nothing to plot — run aggregate.py first.")
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
