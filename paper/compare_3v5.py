"""Revision 2: every setting-B, anchor and GB contrast with the three seeds of the submitted
manuscript (42-44) and with all five seeds (42-46). Paired difference vs the baseline
(Plain for B and anchors, GA+Plain repair for GB), seeds positive, two-sided paired t, and
Holm-adjusted p within each metric family. Writes compare_3v5.csv."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
import journal_data as J  # noqa: E402

HERE = Path(__file__).resolve().parent
METRICS = [("rollout IoU vs Original", J.SIM, "iou_to_original", {"explainer": "rollout"}),
           ("Chefer IoU vs Original", J.SIM, "iou_to_original", {"explainer": "chefer"}),
           ("Grad-CAM IoU vs Original", J.SIM, "iou_to_original", {"explainer": "gradcam"}),
           ("rollout IoU vs Oracle", J.SIM, "iou_to_oracle", {"explainer": "rollout"}),
           ("macro-AUROC", J.RUN, "macro_auc", {}),
           ("audit AUC (positive findings)", J.MIA, "positive_auc", {}),
           ("audit AUC (Oracle-calibrated)", J.MIA, "calibrated_auc", {}),
           ("loss-attack AUC", J.MIA, "loss_auc", {})]
MODELS = ([("B", f"epu@{l}") for l in J.LAM_B] + [("B", f"anchor_l2@{w}") for w in J.L2_W]
          + [("B", f"anchor_kd@{w}") for w in J.KD_W] + [("GB", "ga_epu@100")])


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for k, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - k) * p[i]))
        adj[i] = run
    return adj


rows = []
for mname, df, col, kw in METRICS:
    for setting, cfg in MODELS:
        base = "ga" if setting == "GB" else "finetune_retain"
        a = J._sel(df, setting, cfg, **kw).set_index("seed")[col]
        b = J._sel(df, setting, base, **kw).set_index("seed")[col]
        for label, seeds in (("3 seeds", [42, 43, 44]), ("5 seeds", [42, 43, 44, 45, 46])):
            if setting == "GB" and label == "3 seeds":
                continue                                   # GB did not exist in the manuscript
            d = (a.loc[seeds] - b.loc[seeds]).astype(float)
            rows.append({"metric": mname, "setting": setting, "model": cfg, "seeds": label,
                         "mean_diff": d.mean(), "sd_diff": d.std(ddof=1),
                         "n_pos": int((d > 0).sum()), "n": len(d),
                         "p": stats.ttest_1samp(d, 0).pvalue,
                         "model_mean": a.loc[seeds].mean(), "base_mean": b.loc[seeds].mean()})
out = pd.DataFrame(rows)
out["p_holm"] = np.nan
for (m, s), g in out.groupby(["metric", "seeds"]):
    out.loc[g.index, "p_holm"] = holm(g.p)
out.to_csv(HERE / "compare_3v5.csv", index=False, float_format="%.4f")
pd.set_option("display.width", 200)
for m, g in out.groupby("metric", sort=False):
    print(f"\n== {m}")
    w = g.pivot_table(index="model", columns="seeds",
                      values=["mean_diff", "n_pos", "p", "p_holm"], aggfunc="first")
    print(w.round(4).to_string())
