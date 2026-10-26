"""Figures of revision 2 of the journal manuscript, drawn from the pooled run outputs
(journal_data.py). Every figure also writes its plotted numbers to figures/source_data/.

  fig_training5.png     validation macro-AUROC: (a) from-scratch training, seeds 42-46;
                        (b) unlearning, means over seeds 42-46 for settings A and B
  fig_tradeoff.png      setting B and GB: paired change vs. the repair baseline for EPU,
                        L2-SP and distillation (rollout, Chefer, Grad-CAM IoU, audit AUC)
  fig_dose.png          rollout IoU with the Original and with the Oracle against lambda,
                        settings A and B, with the strongest anchors
  fig_two_axes.png      (a)-(d) stability (rollout IoU with the Original) against oracle
                        fidelity (rollout IoU with the Oracle); (e)-(h) macro-AUROC against
                        the positive-findings audit AUC; every procedure of every setting

    python paper/make_journal_figs.py
"""
from __future__ import annotations

import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from journal_data import (KD_W, L2_W, LAM_B, MIA, RUN, SIM, mean, paired,  # noqa: E402
                          per_seed)

HERE = Path(__file__).resolve().parent
OUT = HERE / "figures"
SRC = OUT / "source_data"
SRC.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
    "axes.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 600,
})
# Okabe-Ito (validated: CVD separation needs secondary encoding, hence one marker shape
# per method family and labelled rows)
STYLE = {"EPU": ("#0072B2", "o"), "L2-SP": ("#E69F00", "s"), "Distillation": ("#009E73", "^"),
         "GA+EPU": ("#CC79A7", "D")}
INK, MUTED = "#222222", "#8a8a8a"
SEEDS = [42, 43, 44, 45, 46]


# ----------------------------------------------------------------------------- Fig. 3
def tradeoff_rows():
    out = [("EPU", "B", f"epu@{l}", rf"EPU, $\lambda$ = {l}") for l in LAM_B]
    out += [("L2-SP", "B", f"anchor_l2@{w}", rf"L2-SP, $w$ = $10^{{{round(np.log10(float(w)))}}}$")
            for w in L2_W]
    out += [("Distillation", "B", f"anchor_kd@{w}", f"Distill., $w$ = {float(w):g}") for w in KD_W]
    out += [("GA+EPU", "GB", "ga_epu@100", r"GA+EPU, $\lambda$ = 100")]
    return out


PANELS = [
    ("(a) Rollout IoU", SIM, "iou_to_original", {"explainer": "rollout"}),
    ("(b) Chefer IoU", SIM, "iou_to_original", {"explainer": "chefer"}),
    ("(c) Grad-CAM IoU", SIM, "iou_to_original", {"explainer": "gradcam"}),
    ("(d) Membership-audit AUC", MIA, "positive_auc", {}),
]


def fig_tradeoff():
    R = tradeoff_rows()
    ypos, y = [], 0.0
    for i, (fam, *_ ) in enumerate(R):
        if i and fam != R[i - 1][0]:
            y += 0.7
        ypos.append(y)
        y += 1.0
    fig, axes = plt.subplots(1, 4, figsize=(7.16, 3.0), sharey=True,
                             gridspec_kw={"wspace": 0.12})
    src = []
    for ax, (title, df, col, kw) in zip(axes, PANELS):
        ax.axvline(0, color=MUTED, lw=0.7, zorder=1)
        for yy, (fam, st, cfg, lab) in zip(ypos, R):
            c, mk = STYLE[fam]
            r = paired(df, st, cfg, col, **kw)
            ax.scatter(r["values"], [yy] * len(r["values"]), s=6, color=c, alpha=0.35,
                       lw=0, zorder=2)
            ax.errorbar(r["mean"], yy, xerr=r["sd"], fmt=mk, ms=4.2, color=c, mfc=c,
                        mec="white", mew=0.5, elinewidth=0.9, capsize=0, zorder=3)
            for s, v in r["values"].items():
                src.append({"panel": title, "setting": st, "model": cfg, "seed": s,
                            "paired_change": v})
        ax.set_title(title, loc="left", color=INK, pad=4)
        ax.grid(axis="x", alpha=0.3, lw=0.4)
        ax.tick_params(axis="y", length=0)
        ax.set_xlabel("change vs. repair baseline", color=INK)
    for ax in axes[:3]:
        ax.set_xlim(-0.06, 0.33)
    axes[0].set_yticks(ypos, [lab for *_, lab in R])
    axes[0].invert_yaxis()
    for ax in axes[1:]:
        ax.tick_params(axis="y", labelleft=False)
    handles = [plt.Line2D([], [], ls="", marker=mk, color=c, mec="white", mew=0.5, ms=5,
                          label=fam) for fam, (c, mk) in STYLE.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False,
               bbox_to_anchor=(0.56, 0.0))
    fig.subplots_adjust(left=0.135, right=0.99, top=0.91, bottom=0.22)
    fig.savefig(OUT / "fig_tradeoff.png")
    plt.close(fig)
    pd.DataFrame(src).to_csv(SRC / "fig_tradeoff.csv", index=False, float_format="%.5f")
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
    from journal_data import EXP, NEW, RET
    ca = _curves(EXP / "full_experiment/run.log")
    cb = _curves(EXP / "exp_a1/run.log")
    for s, folder in ((45, "A_45"), (46, "tfu-seed-46-a")):
        for w in ("original", "oracle"):
            ca.setdefault(s, {}).update(_curves(NEW / f"base_{s}/new_seeds/run_{w}_{s}.log", s)[s])
        ca[s].update(_curves(NEW / f"{folder}/new_seeds/run_A_{s}.log", s)[s])
        log = RET / f"seed{s}_A/setting_b/seed_{s}_A/sb_A/run_setting_b_{s}_A.log"
        cb.setdefault(s, {}).update(_curves(log, s)[s])
    BLUE, GREEN, GREY, ORANGE = "#0072B2", "#009E73", "#6b6b6b", "#E69F00"
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.85), sharey=True,
                             gridspec_kw={"width_ratios": [1.5, 1]})
    src = []
    ax = axes[0]
    for i, s in enumerate(SEEDS):
        for cfg, c, ls in (("original", BLUE, "-"), ("oracle", GREEN, "--")):
            y = ca[s][cfg]
            ax.plot(range(1, len(y) + 1), y, ls, color=c, lw=0.8, alpha=0.35 + 0.15 * i,
                    label={"original": "Original (5 clients)", "oracle": "Oracle (4 clients)"}[cfg]
                    if i == len(SEEDS) - 1 else None)
            b = int(np.argmax(y))
            ax.plot(b + 1, y[b], "o", color=c, ms=2.4)
            src += [{"panel": "a", "seed": s, "model": cfg, "round": k + 1, "val_macro_auc": v}
                    for k, v in enumerate(y)]
    ax.set_xticks(range(2, 16, 2))
    ax.set_xlabel("FedAvg round (from scratch)")
    ax.set_ylabel("validation macro-AUROC")
    ax.set_title("(a) federated training", pad=3)
    ax.legend(frameon=False, loc="lower right", handlelength=1.6, fontsize=6.5)
    ax.grid(alpha=0.3, lw=0.4)
    ax = axes[1]
    for curves, cfg, st, c, lab, setting in (
            (ca, "finetune_retain", "s-", GREY, "Plain, A", "A"),
            (ca, "epu@1", "D--", "#56B4E9", r"EPU $\lambda$=1, A", "A"),
            (cb, "finetune_retain", "o-", ORANGE, "Plain, B", "B"),
            (cb, "epu@100", "^--", BLUE, r"EPU $\lambda$=100, B", "B")):
        arr = np.array([curves[s][cfg] for s in SEEDS])
        y = arr.mean(axis=0)
        ax.plot(range(1, len(y) + 1), y, st, color=c, lw=1.0, ms=3.2, label=lab)
        src += [{"panel": "b", "seed": s, "model": f"{setting}/{cfg}", "round": k + 1,
                 "val_macro_auc": v} for s, row in zip(SEEDS, arr) for k, v in enumerate(row)]
    ax.set_xticks(range(1, 6))
    ax.set_xlabel("unlearning round")
    ax.set_title("(b) unlearning", pad=3)
    ax.legend(frameon=False, loc="lower left", handlelength=1.8, fontsize=6.5)
    ax.grid(alpha=0.3, lw=0.4)
    fig.subplots_adjust(left=0.14, right=0.995, top=0.9, bottom=0.21, wspace=0.07)
    fig.savefig(OUT / "fig_training5.png")
    plt.close(fig)
    pd.DataFrame(src).to_csv(SRC / "fig_training5.csv", index=False, float_format="%.5f")
    print("wrote fig_training5")


# ----------------------------------------------------------------------------- shared
MODELS = [("A", "finetune_retain", "A"), ("A", "epu@1", "A"),
          ("B", "finetune_retain", "B"), ("B", "epu@100", "B"),
          ("B", "anchor_l2@0.001", "B"), ("B", "anchor_kd@10", "B"),
          ("GA", "ga", "GA"), ("GA", "ga_epu@1", "GA"),
          ("GB", "ga", "GB"), ("GB", "ga_epu@100", "GB")]
# one entry per method family: colour + marker (shape is the secondary encoding)
FAMILY = {"finetune_retain": "Plain / GA repair", "ga": "Plain / GA repair",
          "epu@1": "EPU", "epu@100": "EPU", "ga_epu@1": "GA+EPU", "ga_epu@100": "GA+EPU",
          "anchor_l2@0.001": "L2-SP, w = 1e-3", "anchor_kd@10": "Distillation, w = 10"}
FSTYLE = {"Plain / GA repair": ("#6b6b6b", "o"), "EPU": ("#0072B2", "o"),
          "GA+EPU": ("#CC79A7", "D"), "L2-SP, w = 1e-3": ("#E69F00", "s"),
          "Distillation, w = 10": ("#009E73", "^")}
PANEL_TITLE = {"A": "Setting A, EPU λ = 1", "B": "Setting B, EPU λ = 100",
               "GA": "GA, repair as A, λ = 1", "GB": "GA, repair as B, λ = 100"}


def _ms(df, st, cfg, col, **kw):
    v = per_seed(df, st, cfg, col, **kw)
    return float(v.mean()), float(v.std(ddof=1))


def _row(axes, letters, xdf, xcol, xkw, ydf, ycol, ykw, xlabel, ylabel, hlines=(), vlines=()):
    src = []
    for ax, setting, let in zip(axes, ["A", "B", "GA", "GB"], letters):
        for yv, lab in hlines:
            ax.axhline(yv, color=MUTED, lw=0.7, ls="--", zorder=1)
            if setting == "A":
                ax.annotate(lab, (0, yv), xycoords=("axes fraction", "data"), xytext=(2, 2),
                            textcoords="offset points", fontsize=6.3, color=MUTED)
        for xv, lab in vlines:
            ax.axvline(xv, color=MUTED, lw=0.7, ls="--", zorder=1)
            if setting == "A":
                ax.annotate(lab, (xv, 1), xycoords=("data", "axes fraction"), xytext=(2, -8),
                            textcoords="offset points", fontsize=6.3, color=MUTED)
        for st, cfg, panel in MODELS:
            if panel != setting:
                continue
            c, mk = FSTYLE[FAMILY[cfg]]
            x = per_seed(xdf, st, cfg, xcol, **xkw)
            y = per_seed(ydf, st, cfg, ycol, **ykw)
            ax.scatter(x, y, s=7, color=c, alpha=0.35, lw=0, zorder=2)
            ax.errorbar(x.mean(), y.mean(), xerr=x.std(ddof=1), yerr=y.std(ddof=1), fmt=mk,
                        ms=5, color=c, mec="white", mew=0.5, elinewidth=0.8, zorder=3)
            src += [{"setting": st, "model": cfg, "seed": s, xcol: x.loc[s], ycol: y.loc[s]}
                    for s in x.index]
        ax.set_title(f"({let}) {PANEL_TITLE[setting]}", loc="left", pad=3, color=INK)
        ax.grid(alpha=0.3, lw=0.4)
        ax.set_xlabel(xlabel, color=INK)
        if setting != "A":
            ax.tick_params(axis="y", labelleft=False)
    axes[0].set_ylabel(ylabel, color=INK)
    return src


def fig_two_axes():
    """(a)-(d): stability vs. oracle fidelity; (e)-(h): utility vs. membership audit."""
    fig = plt.figure(figsize=(7.16, 4.6))
    gs = fig.add_gridspec(2, 4, wspace=0.1, hspace=0.62)
    top = [fig.add_subplot(gs[0, 0])]
    top += [fig.add_subplot(gs[0, i], sharex=top[0], sharey=top[0]) for i in range(1, 4)]
    bot = [fig.add_subplot(gs[1, 0])]
    bot += [fig.add_subplot(gs[1, i], sharex=bot[0], sharey=bot[0]) for i in range(1, 4)]
    rk = {"explainer": "rollout"}
    o = _ms(SIM, "-", "original", "iou_to_oracle", **rk)[0]
    s1 = _row(top, "abcd", SIM, "iou_to_original", rk, SIM, "iou_to_oracle", rk,
              "rollout IoU with Original (stability)", "rollout IoU with Oracle",
              hlines=[(o, f"Original: {o:.3f}")])
    u = _ms(RUN, "-", "original", "macro_auc")[0]
    m = _ms(MIA, "-", "original", "positive_auc")[0]
    s2 = _row(bot, "efgh", RUN, "macro_auc", {}, MIA, "positive_auc", {},
              "test macro-AUROC", "audit AUC (positive findings)",
              hlines=[(m, f"Original: {m:.3f}")], vlines=[(u, f"Original {u:.3f}")])
    handles = [plt.Line2D([], [], ls="", marker=mk, color=c, mec="white", mew=0.5, ms=5,
                          label=f) for f, (c, mk) in FSTYLE.items()]
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.53, 0.0))
    fig.subplots_adjust(left=0.075, right=0.99, top=0.95, bottom=0.15)
    fig.savefig(OUT / "fig_two_axes.png")
    plt.close(fig)
    pd.DataFrame(s1).to_csv(SRC / "fig_two_axes_stability_vs_fidelity.csv", index=False,
                            float_format="%.5f")
    pd.DataFrame(s2).to_csv(SRC / "fig_two_axes_utility_vs_audit.csv", index=False,
                            float_format="%.5f")
    print("wrote fig_two_axes")


def fig_dose():
    """Rollout IoU with the Original (stability) and with the Oracle (oracle fidelity) as a
    function of lambda, settings A and B (lambda = 0 is Plain); strongest anchors and the
    Original's own oracle fidelity as references."""
    rk = {"explainer": "rollout"}
    pos = {0: 0, 0.5: 1, 1: 2, 10: 3, 30: 4, 100: 5}      # ordinal lambda axis
    series = [("A", [("finetune_retain", 0), ("epu@0.5", 0.5), ("epu@1", 1)], "#56B4E9", "D",
               "Setting A"),
              ("B", [("finetune_retain", 0), ("epu@1", 1), ("epu@10", 10), ("epu@30", 30),
                     ("epu@100", 100)], "#0072B2", "o", "Setting B")]
    fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.9), sharex=True,
                             gridspec_kw={"wspace": 0.42})
    src = []
    for ax, col, title in ((axes[0], "iou_to_original", "(a) stability"),
                           (axes[1], "iou_to_oracle", "(b) oracle fidelity")):
        for st, cfgs, c, mk, lab in series:
            m, sd, xs = [], [], []
            for cfg, lam in cfgs:
                v = per_seed(SIM, st, cfg, col, **rk)
                m.append(v.mean()); sd.append(v.std(ddof=1)); xs.append(pos[lam] + (-0.09 if st == "A" else 0.09))
                src += [{"panel": title, "setting": st, "model": cfg, "lambda": lam, "seed": s,
                         col: x} for s, x in v.items()]
            ax.errorbar(xs, m, yerr=sd, fmt=mk + "-", color=c, ms=3.4, lw=1.0, elinewidth=0.7,
                        mec="white", mew=0.4, label=lab, capsize=0)
        for cfg, c, mk, lab in (("anchor_l2@0.001", "#E69F00", "s", "L2-SP 1e-3 (B)"),
                                ("anchor_kd@10", "#009E73", "^", "Distill. 10 (B)")):
            v = per_seed(SIM, "B", cfg, col, **rk)
            ax.errorbar(6.3 if "l2" in cfg else 6.6, v.mean(), yerr=v.std(ddof=1), fmt=mk, color=c, ms=3.6,
                        elinewidth=0.7, mec="white", mew=0.4, label=lab)
            src += [{"panel": title, "setting": "B", "model": cfg, "lambda": None, "seed": s,
                     col: x} for s, x in v.items()]
        if col == "iou_to_oracle":
            o = per_seed(SIM, "-", "original", col, **rk).mean()
            ax.axhline(o, color=MUTED, ls="--", lw=0.7)
            ax.annotate("Original", (0, o), xytext=(1, 2), textcoords="offset points",
                        fontsize=6, color=MUTED)
        ax.set_title(title, loc="left", pad=3)
        ax.set_xticks([0, 1, 2, 3, 4, 5, 6.45], ["0", "0.5", "1", "10", "30", "100", "anch."])
        ax.set_xlim(-0.5, 7.0)
        ax.set_xlabel(r"EPU weight $\lambda$")
        ax.grid(alpha=0.3, lw=0.4)
    axes[0].set_ylabel("rollout IoU")
    axes[0].set_ylim(0.55, 0.92)
    axes[1].set_ylim(0.44, 0.58)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="lower center", ncol=2, frameon=False, fontsize=6.3,
               bbox_to_anchor=(0.53, -0.01))
    fig.subplots_adjust(left=0.13, right=0.99, top=0.9, bottom=0.42)
    fig.savefig(OUT / "fig_dose.png")
    plt.close(fig)
    pd.DataFrame(src).to_csv(SRC / "fig_dose.csv", index=False, float_format="%.5f")
    print("wrote fig_dose")


if __name__ == "__main__":
    fig_tradeoff()
    fig_training()
    fig_two_axes()
    fig_dose()
