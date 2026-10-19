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


# ----------------------------------------------------------------------------- Fig. 2
def _curves(path, seed=None):
    """{seed: {config: [validation macro-AUROC per round]}} from a training log."""
    import re
    out, cur = {}, seed
    rx = re.compile(r"\| (\S+) \| round (\d+)/\d+ \| val macroAUC=([0-9.]+)")
    for line in open(path, encoding="utf-8", errors="replace"):
        m = re.search(r"=== seed (\d+)[ ,]", line)
        if m:
            cur = int(m.group(1))
            continue
        m = rx.search(line)
        if m and cur is not None:
            out.setdefault(cur, {}).setdefault(m.group(1), []).append(float(m.group(3)))
    return out


def fig_training():
    """Validation macro-AUROC: (a) from-scratch training, five seeds; (b) unlearning."""
    from journal_data import EXP, NEW
    ca = _curves(EXP / "full_experiment/run.log")
    cb = _curves(EXP / "exp_a1/run.log")
    for s, folder in ((45, "A_45"), (46, "tfu-seed-46-a")):
        for w in ("original", "oracle"):
            ca.setdefault(s, {}).update(_curves(NEW / f"base_{s}/new_seeds/run_{w}_{s}.log", s)[s])
        ca[s].update(_curves(NEW / f"{folder}/new_seeds/run_A_{s}.log", s)[s])
    seeds_a, seeds_b = [42, 43, 44, 45, 46], [42, 43, 44]
    BLUE, GREEN, GREY, ORANGE = "#0072B2", "#009E73", "#6b6b6b", "#E69F00"
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.85), sharey=True,
                             gridspec_kw={"width_ratios": [1.5, 1]})
    ax = axes[0]
    for i, s in enumerate(seeds_a):
        for cfg, c, ls in (("original", BLUE, "-"), ("oracle", GREEN, "--")):
            y = ca[s][cfg]
            ax.plot(range(1, len(y) + 1), y, ls, color=c, lw=0.8, alpha=0.35 + 0.15 * i,
                    label={"original": "Original (5 clients)", "oracle": "Oracle (4 clients)"}[cfg]
                    if i == len(seeds_a) - 1 else None)
            b = int(np.argmax(y))
            ax.plot(b + 1, y[b], "o", color=c, ms=2.4)
    ax.set_xticks(range(2, 16, 2))
    ax.set_xlabel("FedAvg round (from scratch)")
    ax.set_ylabel("validation macro-AUROC")
    ax.set_title("(a) federated training", pad=3)
    ax.legend(frameon=False, loc="lower right", handlelength=1.6, fontsize=6.5)
    ax.grid(alpha=0.3, lw=0.4)

    ax = axes[1]

    def mean_curve(curves, cfg, seeds):
        return np.mean([curves[s][cfg] for s in seeds], axis=0)

    for curves, cfg, seeds, st, c, lab in (
            (ca, "finetune_retain", seeds_a, "s-", GREY, "Plain, A"),
            (ca, "epu@1", seeds_a, "D--", "#56B4E9", r"EPU $\lambda$=1, A"),
            (cb, "finetune_retain", seeds_b, "o-", ORANGE, "Plain, B"),
            (cb, "epu@100", seeds_b, "^--", BLUE, r"EPU $\lambda$=100, B")):
        y = mean_curve(curves, cfg, seeds)
        ax.plot(range(1, len(y) + 1), y, st, color=c, lw=1.0, ms=3.2, label=lab)
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("unlearning round")
    ax.set_title("(b) unlearning", pad=3)
    ax.legend(frameon=False, loc="lower left", handlelength=1.8, fontsize=6.5)
    ax.grid(alpha=0.3, lw=0.4)
    fig.subplots_adjust(left=0.14, right=0.995, top=0.9, bottom=0.21, wspace=0.07)
    fig.savefig(OUT / "fig_training5.png")
    plt.close(fig)
    print("wrote fig_training5")


if __name__ == "__main__":
    main()
    fig_training()
