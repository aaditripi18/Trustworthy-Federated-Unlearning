"""Numbers for the journal version of the paper, read from the run outputs.

Per-seed files are pooled here so that every table cell and every number quoted in the
text of build_journal.py comes from one place:

  * utility, loss-threshold MIA, forget loss, distance to the oracle and wall-clock time:
    final_results.csv of setting A (seeds 42-44 on AWS, 45-46 on Kaggle), setting B
    (seeds 42-44 on AWS, 45-46 on Kaggle), the gradient-ascent baseline in setting A (GA,
    42-46) and in setting B (GB, 42-46, Kaggle) and the anchor controls (42-46, Kaggle);
  * revision 2 adds the verified Kaggle sessions of ec2_final_run/tfu/experiments/new_seeds_kaggle/returned/ (setting B and
    anchors for seeds 45-46, GB for seeds 42-46; every session passed verify_return.py);
  * explanation similarity with three explainers on 1,000 test images, localisation
    against the radiologist boxes, deletion faithfulness and the membership audit on the
    full image set: paper/compute_journal_analyses.py, per seed (analysis2/journal/).
"""
from __future__ import annotations

import glob
import re
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

ROOT = Path(__file__).resolve().parents[1]
EXP = ROOT / "ec2_final_run/tfu/experiments"
NEW = EXP / "new_seeds_kaggle"
JOUR = NEW / "analysis2/journal"
RET = NEW / "returned"     # verified sessions (setting B 45-46, GB 42-46)
PAPER = ROOT / "paper"

SEEDS_A = [42, 43, 44, 45, 46]          # setting A and the gradient-ascent baseline
SEEDS_B = [42, 43, 44, 45, 46]          # setting B, the anchor controls and GB
LAM_A, LAM_B = [0.5, 1], [1, 10, 30, 100]
L2_W, KD_W = ["1e-05", "0.0001", "0.001"], ["0.1", "1", "10"]


# ----------------------------------------------------------------------------- run results
def _read(pattern):
    return pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(pattern)))],
                     ignore_index=True)


def run_results() -> pd.DataFrame:
    """One row per (setting, seed, config) with the metrics logged by the runs."""
    a_old = pd.read_csv(EXP / "full_experiment/final_results.csv")
    a_new = _read(NEW / "*/new_seeds/setting_A_seed_*.csv")
    b = pd.read_csv(EXP / "exp_a1/final_results.csv")
    ga_old = pd.read_csv(PAPER / "ga_results.csv")
    ga_new = _read(NEW / "*/new_seeds/ga_baseline/ga_results.csv")
    anc = pd.concat([_read(NEW / "tfu-anchor-*/anchors/anchor_*_seed_*.csv"),
                     _read(RET / "seed4[56]_[AX]*/setting_b/*/anchor_*/anchor_*_seed_*.csv")])
    b = pd.concat([b, _read(RET / "seed4[56]_[AX]*/setting_b/*/sb_*/setting_b_seed_*.csv")])
    gb = _read(RET / "ga_b_*/ga_b/*/seed_*/ga_results.csv")
    base = pd.concat([a_old, a_new])
    base = base[base.config.isin(["original", "oracle"])].assign(setting="-")
    a = pd.concat([a_old, a_new])
    a = a[~a.config.isin(["original", "oracle"])].assign(setting="A")
    b = b[~b.config.isin(["original", "oracle"])].assign(setting="B")
    ga = pd.concat([ga_old, ga_new])
    ga = ga[ga.config.str.startswith("ga")].assign(setting="GA")
    anc = anc[anc.config.str.startswith("anchor")].assign(setting="B")
    gb = gb[gb.config.str.startswith("ga")].assign(setting="GB")
    df = pd.concat([base, a, b, ga, anc, gb], ignore_index=True)
    df["config"] = df.config.str.replace(r"^epu@1\.0$", "epu@1", regex=True)
    assert not df.duplicated(["setting", "seed", "config"]).any()
    return df


RUN = run_results()

# ----------------------------------------------------------------------------- journal analyses
# Two analysis runs: seeds 42-44 for all settings (analysis_42_44), then the new seeds and
# the anchor controls (analysis2). A model analysed in both keeps the later row, as in
# paper/summarise_journal.py; the analysis is deterministic and both runs are self-checked.
# Revision 2: the journal folders of the returned sessions come FIRST, so that for the
# Original/Oracle rows they share with analysis2 (seeds 42-46) the analysis2 row is kept as
# the reference; their agreement is checked by paper/check_pooling.py.
RET_JOUR = sorted(RET.glob("seed4[56]_[AX]*/setting_b/*/journal")) +     sorted(RET.glob("ga_b_*/ga_b/*/seed_*/journal"))
RET_JOUR = [d for d in RET_JOUR if "failed" not in str(d)]
JOUR_DIRS = RET_JOUR + [NEW / "analysis_42_44/journal", JOUR]
_KEYS = ["seed", "setting", "config", "explainer", "finding", "quantity"]


def _load(name):
    df = pd.concat([pd.read_csv(f) for d in JOUR_DIRS
                    for f in sorted(d.glob(f"{name}_seed*.csv"))], ignore_index=True)
    keys = [k for k in _KEYS if k in df.columns]
    return df.drop_duplicates(keys, keep="last").reset_index(drop=True)


SIM, LOC, DEL, MIA, CHECKS = (_load(n) for n in ("sim", "loc", "del", "mia", "checks"))
CHECKS_ALL = pd.concat([pd.read_csv(f) for d in JOUR_DIRS
                        for f in sorted(d.glob("checks_seed*.csv"))], ignore_index=True)
LOC = LOC[LOC.finding == "all"].reset_index(drop=True)
DEL["deletion_gap"] = DEL.random_auc - DEL.deletion_auc       # > 0: the map beats a random order


def _sel(df, setting, config, **kw):
    m = (df.setting == setting) & (df.config == config)
    for k, v in kw.items():
        m &= df[k] == v
    return df[m]


def seeds_of(setting):
    return SEEDS_B if setting in ("B", "GB") else SEEDS_A


def per_seed(df, setting, config, col, **kw):
    """Series indexed by seed, restricted to the seeds of the setting."""
    d = _sel(df, setting, config, **kw).set_index("seed")[col]
    if setting == "-":
        return d.sort_index()
    return d.loc[[s for s in seeds_of(setting) if s in d.index]].sort_index()


def ms(df, setting, config, col, nd=3, scale=1.0, seeds=None, **kw):
    """'mean±sd' over the seeds of a setting (or the given seeds)."""
    d = per_seed(df, setting, config, col, **kw) * scale
    if seeds is not None:
        d = d.loc[seeds]
    return f"{d.mean():.{nd}f}±{d.std(ddof=1):.{nd}f}"


def mean(df, setting, config, col, seeds=None, **kw):
    d = per_seed(df, setting, config, col, **kw)
    return float(d.loc[seeds].mean() if seeds is not None else d.mean())


def paired(df, setting, config, col, base=None, base_setting=None, **kw):
    """EPU (or any model) minus its baseline within seed: mean, sd, p (paired t), n_pos, n."""
    base = base or ("ga" if setting in ("GA", "GB") else "finetune_retain")
    a = per_seed(df, setting, config, col, **kw)
    b = per_seed(df, base_setting or setting, base, col, **kw)
    common = a.index.intersection(b.index)
    d = (a.loc[common] - b.loc[common]).astype(float)
    p = stats.ttest_1samp(d, 0).pvalue if len(d) > 1 else np.nan
    return {"mean": float(d.mean()), "sd": float(d.std(ddof=1)), "p": float(p),
            "pos": int((d > 0).sum()), "n": len(d), "values": d}


def signed(x, nd=3):
    r = round(x, nd)
    if r == 0:
        return f"{0:.{nd}f}"
    return ("+" if r > 0 else "−") + f"{abs(r):.{nd}f}"


def pfmt(p):
    if p < 0.001:
        return "<i>p</i> < 0.001"
    return f"<i>p</i> = {p:.3f}" if p < 0.01 else f"<i>p</i> = {p:.2f}"


def pd_str(r, nd=3):
    """'+0.102 ± 0.015' for a paired result."""
    return f"{signed(r['mean'], nd)} ± {r['sd']:.{nd}f}"


# ----------------------------------------------------------------------------- federation
def federation_stats():
    """Client sizes (batches of 32) and stopping rounds per seed, from the training logs."""
    out = {}

    def parse(path, seed, which=None):
        d = out.setdefault(seed, {"batches": {}, "stop": {}}) if seed else {"batches": {}, "stop": {}}
        cur = which
        for line in open(path, encoding="utf-8", errors="replace"):
            m = re.search(r"=== seed (\d+) ===", line)
            if m:
                seed = int(m.group(1))
                d = out.setdefault(seed, {"batches": {}, "stop": {}})
                continue
            m = re.search(r"round 1/30 \| client (\d) \| local update start "
                          r"\(\d+ epochs, (\d+) batches", line)
            if m and (cur in (None, "original")):
                d["batches"].setdefault(int(m.group(1)), int(m.group(2)))
            m = re.search(r"\| (original|oracle) \| EARLY STOP \(best val macroAUC=([0-9.]+) "
                          r"@round (\d+)\)", line)
            if m:
                d["stop"][m.group(1)] = int(m.group(3))

    parse(EXP / "full_experiment/run.log", None)
    for s in (45, 46):
        parse(NEW / f"base_{s}/new_seeds/run_original_{s}.log", s, "original")
        parse(NEW / f"base_{s}/new_seeds/run_oracle_{s}.log", s, "oracle")
    return out


FED = federation_stats()


def rounds_run(seed, which):
    return int(per_seed(RUN, "-", which, "rounds").loc[seed])


def share_of_client0(seed):
    b = FED[seed]["batches"]
    return 100.0 * b[0] / sum(b.values())


if __name__ == "__main__":                                   # quick self-check
    print(RUN.groupby(["setting", "config"]).seed.apply(list).to_string())
    print("checks:", len(CHECKS_ALL), "mismatches:", int((~CHECKS_ALL.ok.astype(bool)).sum()))
    for n, df in (("SIM", SIM), ("MIA", MIA), ("LOC", LOC), ("DEL", DEL)):
        g = df.groupby(["setting", "config"]).seed.nunique()
        print(n, dict(g))
    for s in sorted(FED):
        print(s, f"{share_of_client0(s):.1f}%", FED[s])
    print(paired(SIM, "A", "epu@1", "iou_to_original", explainer="rollout"))
