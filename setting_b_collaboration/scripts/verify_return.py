"""Check a returned setting-B session folder before its results are used (run locally).

    python setting_b_collaboration/scripts/verify_return.py <folder> [--bundle-sha256 HEX]

<folder> is the session's output folder, setting_b/seed_<s>_<preset> of the kernel output
(it holds provenance_seed<s>_<preset>.json). Checks, each reported as PASS or FAIL:
  * provenance: every job exited 0, the analyses ran, all self-checks matched;
  * the session started from the paper's Original/Oracle (checksums/input_checkpoints.sha256)
    and, if given, from the expected code bundle;
  * every checkpoint in the folder has the SHA-256 recorded in the provenance, none missing;
  * result CSVs: expected columns, seed, configurations, setting B (5 rounds), finite metrics;
  * the journal CSVs exist for the seed and cover the session's models.
Exit code 0 only if every check passes. Nothing is modified.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
ROOT = PKG.parent
sys.path.insert(0, str(ROOT / "scripts"))          # kaggle_ga, imported by kaggle_setting_b
sys.path.insert(0, str(PKG / "build" / "code" / "scripts"))   # same file, if only the package is present
sys.path.insert(0, str(PKG / "scripts"))
from kaggle_setting_b import PRESETS  # noqa: E402

RESULT_COLS = ["seed", "method", "lambda", "config", "macro_auc", "micro_auc", "mAP", "macro_f1",
               "micro_f1", "precision", "recall", "forget_loss", "mia_auc", "pred_dist_to_oracle",
               "expl_cos_to_oracle", "expl_pearson_to_oracle", "expl_iou_to_oracle",
               "expl_mse_to_oracle", "expl_cos_to_original", "expl_pearson_to_original",
               "expl_iou_to_original", "expl_mse_to_original", "wall_time_s", "rounds",
               "speedup_vs_oracle", "setting"]
JOURNAL = ["sim", "loc", "del", "mia", "util", "checks"]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


GA_B_CONFIGS = {"ga_only": 0, "ga": 5, "ga_epu@100": 5}      # config -> repair rounds


def verify_ga_b(d: Path, prov: dict, a, check) -> None:
    """GA in setting B (kaggle_ga_b.py): folder ga_b/seed_<s>[_<s2>]/ of the kernel output."""
    import pandas as pd
    seeds = [int(s) for s in prov["seeds"]]
    print(f"GA setting B, seeds {seeds}, bundle {prov.get('bundle_sha256', '')[:16]}, "
          f"session {prov.get('session_start_utc')} -> {prov.get('session_end_utc')}")
    jobs = prov.get("jobs", [])
    check("all jobs exited 0", bool(jobs) and all(j["exit_code"] == 0 for j in jobs),
          ", ".join(f"{j['job']}={j['exit_code']}" for j in jobs))
    for s in seeds:
        ana = [j for j in jobs if j["job"] == f"journal_analyses_{s}"]
        check(f"seed {s}: journal analyses ran", len(ana) == 1)
        if ana:
            check(f"seed {s}: self-checks all matched", ana[0].get("self_checks", 0) > 0 and
                  ana[0].get("self_check_mismatches", 1) == 0,
                  f"{ana[0].get('self_checks')} checks, {ana[0].get('self_check_mismatches')} mismatch(es)")
    if a.bundle_sha256:
        check("code bundle is the expected one", prov.get("bundle_sha256") == a.bundle_sha256)
    want = {}
    for line in (PKG / "checksums" / "input_checkpoints.sha256").read_text().splitlines():
        if line and not line.startswith("#"):
            h, s, m = line.split()[:3]
            want[(int(s), m)] = h
    for s in seeds:
        for m in ("original", "oracle"):
            got = prov.get("input_checkpoints", {}).get(str(s), {}).get(m, {}).get("sha256")
            check(f"seed {s}: started from the paper's {m}.pt", got == want.get((s, m)))
    rec = prov.get("output_checkpoints", {})
    present = {p.relative_to(d).as_posix(): p for p in d.rglob("*.pt")}
    check("every recorded checkpoint is present", bool(rec) and set(rec) <= set(present),
          ", ".join(sorted(set(rec) - set(present))))
    check("no unrecorded checkpoint", set(present) <= set(rec),
          ", ".join(sorted(set(present) - set(rec))))
    bad = [k for k in rec if k in present and sha256(present[k]) != rec[k]]
    check("checkpoint SHA-256 match the provenance", not bad, ", ".join(bad))
    for s in seeds:
        f = d / f"seed_{s}" / "ga_results.csv"
        if not f.exists():
            check(f"seed {s}: ga_results.csv", False, "missing")
            continue
        r = pd.read_csv(f)
        check(f"seed {s}: result CSV columns", list(r.columns) == RESULT_COLS)
        new = r[r.config.str.startswith("ga")]
        check(f"seed {s}: seed in every row", set(r.seed) == {s}, str(sorted(set(r.seed))))
        check(f"seed {s}: setting B in every GA row", set(new.setting) == {"B"}, str(set(new.setting)))
        check(f"seed {s}: every GA model has a row", sorted(new.config) == sorted(GA_B_CONFIGS),
              f"got {sorted(new.config)}")
        check(f"seed {s}: repair rounds (0 / 5 / 5)",
              all(int(x.rounds) == GA_B_CONFIGS.get(x.config, -1) for x in new.itertuples()),
              str(dict(zip(new.config, new.rounds))))
        metrics = ["macro_auc", "mia_auc", "expl_cos_to_original", "expl_iou_to_original",
                   "expl_cos_to_oracle", "expl_iou_to_oracle"]
        check(f"seed {s}: metrics finite",
              all(math.isfinite(v) for v in new[metrics].to_numpy().ravel()))
        jd = d / f"seed_{s}" / "journal"
        for k in JOURNAL:
            jf = jd / f"{k}_seed{s}.csv"
            try:
                j = pd.read_csv(jf)
            except (FileNotFoundError, pd.errors.EmptyDataError):
                check(f"seed {s}: journal/{jf.name}", False, "missing or empty")
                continue
            if k == "checks":
                check(f"seed {s}: journal/{jf.name}: all ok", bool(len(j)) and j.ok.astype(bool).all(),
                      f"{len(j)} rows")
            else:
                got = set(j[j.setting == "GB"].config)
                check(f"seed {s}: journal/{jf.name} covers the GA models", set(GA_B_CONFIGS) <= got,
                      f"missing {sorted(set(GA_B_CONFIGS) - got)}" if set(GA_B_CONFIGS) - got else "")


def main() -> int:
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("folder")
    ap.add_argument("--bundle-sha256", default=None)
    a = ap.parse_args()
    d = Path(a.folder)
    results = []

    def check(name, ok, detail=""):
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f": {detail}" if detail else ""))

    ga = sorted(d.glob("provenance_ga_b_*.json"))
    if ga:
        verify_ga_b(d, json.loads(ga[0].read_text()), a, check)
        n_fail = results.count(False)
        print(f"\n{len(results) - n_fail} passed, {n_fail} failed")
        return 0 if n_fail == 0 else 1
    provs = sorted(d.glob("provenance_seed*_*.json"))
    if len(provs) != 1:
        print(f"FAIL  expected one provenance_seed*_*.json in {d}, found {len(provs)}")
        return 1
    prov = json.loads(provs[0].read_text())
    seed = int(prov["seeds"][0])
    preset = provs[0].stem.split("_")[-1]
    _, configs = PRESETS[preset]
    print(f"seed {seed}, preset {preset}, bundle {prov.get('bundle_sha256', '')[:16]}, "
          f"session {prov.get('session_start_utc')} -> {prov.get('session_end_utc')}")

    jobs = prov.get("jobs", [])
    check("all jobs exited 0", bool(jobs) and all(j["exit_code"] == 0 for j in jobs),
          ", ".join(f"{j['job']}={j['exit_code']}" for j in jobs))
    ana = [j for j in jobs if j["job"] == "journal_analyses"]
    check("journal analyses ran", len(ana) == 1)
    if ana:
        check("self-checks all matched", ana[0].get("self_checks", 0) > 0 and
              ana[0].get("self_check_mismatches", 1) == 0,
              f"{ana[0].get('self_checks')} checks, {ana[0].get('self_check_mismatches')} mismatch(es)")
    if a.bundle_sha256:
        check("code bundle is the expected one", prov.get("bundle_sha256") == a.bundle_sha256)

    want = {}
    for line in (PKG / "checksums" / "input_checkpoints.sha256").read_text().splitlines():
        if line and not line.startswith("#"):
            h, s, m = line.split()[:3]
            want[(int(s), m)] = h
    for m in ("original", "oracle"):
        got = prov.get("input_checkpoints", {}).get(m, {}).get("sha256")
        check(f"started from the paper's {m}.pt", got == want.get((seed, m)))

    rec = prov.get("output_checkpoints", {})
    present = {p.relative_to(d).as_posix(): p for p in d.rglob("*.pt")}
    check("every recorded checkpoint is present", set(rec) <= set(present),
          ", ".join(sorted(set(rec) - set(present))))
    check("no unrecorded checkpoint", set(present) <= set(rec),
          ", ".join(sorted(set(present) - set(rec))))
    bad = [k for k in rec if k in present and sha256(present[k]) != rec[k]]
    check("checkpoint SHA-256 match the provenance", not bad, ", ".join(bad))

    csvs = sorted(d.glob("*/setting_b_seed_*.csv")) + sorted(d.glob("*/anchor_*_seed_*.csv"))
    rows = pd.concat([pd.read_csv(f) for f in csvs]) if csvs else pd.DataFrame()
    check("result CSVs found", bool(csvs), ", ".join(f.relative_to(d).as_posix() for f in csvs))
    if csvs:
        cols_ok = all(list(pd.read_csv(f).columns) == RESULT_COLS for f in csvs)
        check("result CSV columns", cols_ok)
        check("seed in every row", set(rows.seed) == {seed}, str(sorted(set(rows.seed))))
        new = rows[~rows.config.isin(["original", "oracle"])]
        trained = [c for c in configs if not (preset != "A" and c == "finetune_retain")]
        check("every planned model has a result row", sorted(new.config) == sorted(trained),
              f"got {sorted(new.config)}")
        check("setting B: 5 rounds for every new model", (new.rounds == 5).all(),
              str(sorted(set(new.rounds))))
        metrics = ["macro_auc", "mia_auc", "expl_cos_to_original", "expl_iou_to_original",
                   "expl_cos_to_oracle", "expl_iou_to_oracle"]
        finite = all(math.isfinite(v) for v in new[metrics].to_numpy().ravel())
        check("metrics finite", finite)

    jd = d / "journal"
    for k in JOURNAL:
        f = jd / f"{k}_seed{seed}.csv"
        if not f.exists():
            check(f"journal/{f.name}", False, "missing")
            continue
        try:
            j = pd.read_csv(f)
        except pd.errors.EmptyDataError:
            check(f"journal/{f.name}", False, "empty")
            continue
        if k == "checks":
            check(f"journal/{f.name}: all ok", bool(len(j)) and j.ok.astype(bool).all(),
                  f"{len(j)} rows")
        else:
            got = set(j[j.setting == "B"].config)
            check(f"journal/{f.name} covers the models", set(configs) <= got,
                  f"missing {sorted(set(configs) - got)}" if set(configs) - got else "")
    n_fail = results.count(False)
    print(f"\n{len(results) - n_fail} passed, {n_fail} failed")
    return 0 if n_fail == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
