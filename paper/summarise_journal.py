"""Pool the per-seed outputs of compute_journal_analyses.py into tables (mean +/- s.d. over
seeds, and EPU minus its paired baseline within seed with a two-sided paired t-test).

    python paper/summarise_journal.py [--dir paper/journal]

Refuses to summarise if any self-check in checks_seed*.csv failed.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

PAIR_BASE = {"epu": "finetune_retain", "ga_epu": "ga", "anchor_l2": "finetune_retain",
             "anchor_kd": "finetune_retain"}
ORDER = ["original", "oracle", "finetune_retain", "epu@0.5", "epu@1", "epu@10", "epu@30",
         "epu@100", "anchor_l2@1e-05", "anchor_l2@0.0001", "anchor_l2@0.001", "anchor_kd@0.1",
         "anchor_kd@1", "anchor_kd@10", "ga_only", "ga", "ga_epu@1"]


KEYS = ["seed", "setting", "config", "explainer", "finding", "quantity"]


def load(dirs, name):
    """Rows from every directory; a model analysed in more than one run keeps the row of the
    last directory given (the analysis is deterministic, and the self-checks cover both)."""
    fs = [f for d in dirs for f in sorted(Path(d).glob(f"{name}_seed*.csv"))]
    if not fs:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    keys = [k for k in KEYS if k in df.columns]
    return df.drop_duplicates(keys, keep="last").reset_index(drop=True)


def mean_sd(df, keys, cols):
    g = df.groupby(keys)[cols]
    mu, sd = g.mean(), g.std()
    out = pd.DataFrame({c: [f"{a:.4f} ± {b:.4f}" for a, b in zip(mu[c], sd[c])] for c in cols},
                       index=mu.index)
    out["n_seeds"] = g.size()
    return out.reset_index()


def paired(df, keys, cols):
    """EPU (or GA+EPU) minus its baseline of the same seed and setting."""
    rows = []
    for (setting, config), g in df.groupby(["setting", "config"]):
        base = PAIR_BASE.get(config.split("@")[0])
        if base is None:
            continue
        b = df[(df.setting == setting) & (df.config == base)]
        for extra, ge in (g.groupby(keys) if keys else [((), g)]):
            be = b
            for k, v in zip(keys, extra if isinstance(extra, tuple) else (extra,)):
                be = be[be[k] == v]
            m = ge.merge(be, on="seed", suffixes=("", "_base"))
            r = {"setting": setting, "config": config, "n_seeds": len(m)}
            r.update(dict(zip(keys, extra if isinstance(extra, tuple) else (extra,))))
            for c in cols:
                d = m[c] - m[c + "_base"]
                r[f"{c}_diff"] = f"{d.mean():+.4f} ± {d.std():.4f}"
                r[f"{c}_p"] = stats.ttest_1samp(d, 0).pvalue if len(d) > 1 else np.nan
                r[f"{c}_n_pos"] = int((d > 0).sum())
            rows.append(r)
    return pd.DataFrame(rows)


def sort(df):
    df = df.copy()
    df["_o"] = df.config.map({c: i for i, c in enumerate(ORDER)})
    return df.sort_values([c for c in ("explainer", "finding", "_o") if c in df]).drop(columns="_o")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", nargs="+", default=[str(Path(__file__).resolve().parent / "journal")],
                    help="result directories, later ones take precedence; tables go to the last")
    ap.add_argument("--smoke", action="store_true", help="wiring test: ignore failed self-checks")
    args = ap.parse_args()
    dirs = [Path(x) for x in args.dir]
    d = dirs[-1]
    checks = load(dirs, "checks")
    bad = checks[~checks.ok.astype(bool)]
    print(f"self-checks: {len(checks)}, failed: {len(bad)}")
    if len(bad) and not args.smoke:
        print(bad.to_string())
        raise SystemExit("self-checks failed; not summarising")

    sim, loc, dl, mia, util = (load(dirs, n) for n in ("sim", "loc", "del", "mia", "util"))
    out = {}
    cols = ["cos_to_original", "iou_to_original", "cos_to_oracle", "iou_to_oracle"]
    out["stability"] = sort(mean_sd(sim, ["explainer", "setting", "config"], cols))
    out["stability_paired"] = sort(paired(sim, ["explainer"], cols))
    la = loc[loc.finding == "all"]
    out["localisation"] = sort(mean_sd(la, ["explainer", "setting", "config"],
                                       ["pointing", "energy", "uniform_energy"]))
    out["localisation_paired"] = sort(paired(la, ["explainer"], ["pointing", "energy"]))
    out["localisation_by_finding"] = sort(mean_sd(loc[loc.finding != "all"],
                                                  ["explainer", "finding", "setting", "config"],
                                                  ["pointing", "energy"]))
    dl["deletion_gap"] = dl.random_auc - dl.deletion_auc       # > 0: map beats random order
    out["deletion"] = sort(mean_sd(dl, ["explainer", "setting", "config"],
                                   ["deletion_auc", "random_auc", "deletion_gap"]))
    out["deletion_paired"] = sort(paired(dl, ["explainer"], ["deletion_gap"]))
    mcols = ["loss_auc", "calibrated_auc", "positive_auc", "within_finding_auc",
             "positive_tpr_at_5fpr"]
    out["mia"] = sort(mean_sd(mia, ["setting", "config"], [c for c in mcols if c in mia]))
    out["mia_paired"] = sort(paired(mia[mia.config != "oracle"], [], ["positive_auc"]))
    out["utility"] = sort(mean_sd(util, ["setting", "config"], ["macro_auc", "mAP"]))
    for k, v in out.items():
        v.to_csv(d / f"table_{k}.csv", index=False)
    for k in ("stability_paired", "localisation", "deletion", "mia"):
        print(f"\n== {k}\n" + out[k].to_string(index=False))
    print("\nwrote", d)


if __name__ == "__main__":
    main()
