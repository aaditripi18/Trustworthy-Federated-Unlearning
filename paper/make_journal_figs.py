"""Fig. 3 of the journal version: what each method preserves, and what it costs.

Paired change relative to Plain fine-tuning in setting B (seeds 42-44), for EPU and the
two generic anchors to the original model (L2-SP on the weights, output distillation):
IoU of the salient regions with the Original's maps for three explainers, and the AUC of
the positive-finding membership audit. Marker: mean; whisker: +-1 s.d.; small dots: seeds.

    python paper/make_journal_figs.py
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from journal_data import KD_W, L2_W, LAM_B, MIA, SIM, paired

OUT = Path(__file__).resolve().parent / "figures"
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 600,
})
# Okabe-Ito, as in the other figures; marker shape repeats the method identity
STYLE = {"EPU": ("#0072B2", "o"), "L2-SP": ("#E69F00", "s"), "Distillation": ("#009E73", "^")}
INK, MUTED = "#222222", "#8a8a8a"


def rows():
    out = [("EPU", f"epu@{l}", rf"EPU, $\lambda$ = {l}") for l in LAM_B]
    out += [("L2-SP", f"anchor_l2@{w}", rf"L2-SP, $w$ = $10^{{{round(np.log10(float(w)))}}}$")
            for w in L2_W]
    out += [("Distillation", f"anchor_kd@{w}", f"Distill., $w$ = {float(w):g}") for w in KD_W]
    return out


PANELS = [
    ("(a) Rollout IoU", SIM, "iou_to_original", {"explainer": "rollout"}),
    ("(b) Chefer IoU", SIM, "iou_to_original", {"explainer": "chefer"}),
    ("(c) Grad-CAM IoU", SIM, "iou_to_original", {"explainer": "gradcam"}),
    ("(d) Membership-audit AUC", MIA, "positive_auc", {}),
]


def main():
    R = rows()
    # one blank row between the three method families
    ypos, y = [], 0.0
    for i, (fam, _, _) in enumerate(R):
        if i and fam != R[i - 1][0]:
            y += 0.7
        ypos.append(y)
        y += 1.0
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 2.75), sharey=True,
                             gridspec_kw={"wspace": 0.12})
    for ax, (title, df, col, kw) in zip(axes, PANELS):
        ax.axvline(0, color=MUTED, lw=0.7, zorder=1)
        for yy, (fam, cfg, _) in zip(ypos, R):
            c, mk = STYLE[fam]
            r = paired(df, "B", cfg, col, **kw)
            ax.scatter(r["values"], [yy] * len(r["values"]), s=6, color=c, alpha=0.35,
                       lw=0, zorder=2)
            ax.errorbar(r["mean"], yy, xerr=r["sd"], fmt=mk, ms=4.2, color=c, mfc=c,
                        mec="white", mew=0.5, elinewidth=0.9, capsize=0, zorder=3)
        ax.set_title(title, loc="left", color=INK, pad=4)
        ax.grid(axis="x", alpha=0.3, lw=0.4)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("change vs. Plain", color=INK)
    for ax in axes[:3]:                       # same scale for the three explainers
        ax.set_xlim(-0.06, 0.33)
    axes[0].set_yticks(ypos, [lab for _, _, lab in R])
    axes[0].invert_yaxis()
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    handles = [plt.Line2D([], [], ls="", marker=mk, color=c, mec="white", mew=0.5, ms=5,
                          label=fam) for fam, (c, mk) in STYLE.items()]
    fig.legend(handles=handles, loc="lower center", ncol=3, frameon=False,
               bbox_to_anchor=(0.56, 0.0))
    fig.subplots_adjust(left=0.135, right=0.99, top=0.9, bottom=0.25)
    fig.savefig(OUT / "fig_tradeoff.png")
    plt.close(fig)
    print("wrote fig_tradeoff")


if __name__ == "__main__":
    main()
