"""Revision 2: check that pooling the returned Kaggle sessions is sound.

1. The Original/Oracle rows that several analysis runs share (same checkpoints, same code)
   must agree: similarity within the self-check tolerances, audit AUCs within bootstrap noise.
2. Every model of every setting has all five seeds in the logged results and in each
   journal table, and every self-check of every source matched.
Writes check_pooling.txt next to this file; exits 1 on any failure.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import journal_data as J  # noqa: E402

HERE = Path(__file__).resolve().parent
TOL = {"cos_to_original": 2e-4, "iou_to_original": 3e-3, "cos_to_oracle": 2e-4,
       "iou_to_oracle": 3e-3, "loss_auc": 2e-4, "calibrated_auc": 0.01, "positive_auc": 0.01,
       "deletion_auc": 2e-3, "random_auc": 0.02, "pointing": 1e-9}
lines, bad = [], 0


def say(s):
    lines.append(s)
    print(s)


for name, cols, keys in (("sim", ["cos_to_original", "iou_to_original", "cos_to_oracle",
                                  "iou_to_oracle"], ["seed", "config", "explainer"]),
                         ("mia", ["loss_auc", "calibrated_auc", "positive_auc"], ["seed", "config"]),
                         ("del", ["deletion_auc", "random_auc"], ["seed", "config", "explainer"]),
                         ("loc", ["pointing"], ["seed", "config", "explainer", "finding"])):
    rows = []
    for d in J.JOUR_DIRS:
        for f in sorted(d.glob(f"{name}_seed*.csv")):
            x = pd.read_csv(f)
            x = x[x.setting == "-"]
            if name == "loc":
                x = x[x.finding == "all"]
            rows.append(x.assign(source=str(d.relative_to(J.ROOT))))
    df = pd.concat(rows, ignore_index=True)
    worst = {}
    for c in cols:
        if c not in df:
            continue
        g = df.groupby(keys)[c].agg(lambda v: v.max() - v.min())
        worst[c] = float(g.max())
        n_over = int((g > TOL[c]).sum())
        bad += n_over
        n_multi = int((df.groupby(keys).size() > 1).sum())
        say(f"{name:4s} {c:16s} groups with >1 copy: {n_multi:3d}  max spread {worst[c]:.2e}  "
            f"tol {TOL[c]:.0e}  over tol: {n_over}")

for setting, cfgs in J.RUN.groupby("setting").config.unique().items():
    for c in cfgs:
        want = J.seeds_of(setting) if setting != "-" else [42, 43, 44, 45, 46]
        got = sorted(J.RUN[(J.RUN.setting == setting) & (J.RUN.config == c)].seed)
        for nm, df in (("SIM", J.SIM), ("MIA", J.MIA), ("DEL", J.DEL), ("LOC", J.LOC)):
            s = sorted(df[(df.setting == setting) & (df.config == c)].seed.unique())
            if s != want:
                bad += 1
                say(f"MISSING {nm} {setting}/{c}: {s}")
        if got != want:
            bad += 1
            say(f"MISSING RUN {setting}/{c}: {got}")
n_chk, n_bad = len(J.CHECKS_ALL), int((~J.CHECKS_ALL.ok.astype(bool)).sum())
bad += n_bad
say(f"self-checks over all sources: {n_chk}, mismatches: {n_bad}")
say("POOLING OK" if bad == 0 else f"POOLING FAILED ({bad} problem(s))")
(HERE / "check_pooling.txt").write_text("\n".join(lines) + "\n")
sys.exit(0 if bad == 0 else 1)
