"""Run paper/compute_journal_analyses.py inside a Kaggle notebook (GPU T4 x2).

Inputs: the code bundle, nih-chest-xrays/data (images and BBox_List_2017.csv), the
Original/Oracle checkpoint datasets and tfu-unlearned-models (and, for new seeds, the
outputs of their sessions). Seeds are split over the two GPUs, one process each.

    import glob, os, runpy
    os.environ["TFU_SEEDS"] = "42,43,44"
    runpy.run_path(glob.glob("/kaggle/input/**/scripts/kaggle_analysis.py", recursive=True)[0],
                   run_name="__main__")

Optional TFU_GROUPS='[{"seeds": "42,43,44", "keep": "^B/"}, {"seeds": "45,46"}]' runs one
process per group (GPU 0, 1), each restricted to the models its regex selects.

Everything is written to /kaggle/working/journal.
"""
from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kaggle_ga as kg  # noqa: E402  (shared setup: code copy, image links, partition check)


def main() -> int:
    seeds = [int(s) for s in os.environ.get("TFU_SEEDS", "42,43,44").split(",")]
    if os.environ.get("TFU_GROUPS"):
        seeds = sorted({int(s) for g in json.loads(os.environ["TFU_GROUPS"])
                        for s in g["seeds"].split(",")})
    repo = kg.setup(seeds, reuse_name="analysis", need_checkpoints=False)
    if kg.DRY:
        return 0
    out = kg.WORK / "journal"
    out.mkdir(parents=True, exist_ok=True)
    logged = {"A": str(kg.find_one("full_experiment_final_results.csv")),
              "B": str(kg.find_one("exp_a1_final_results.csv")),
              "A_stab": str(kg.find_one("setting_a_stability.csv")),
              "GA": str(kg.find_one("paper/ga_results.csv"))}
    extra = os.environ.get("TFU_LOGGED_EXTRA")            # new seeds: their own result CSVs
    if extra:
        logged.update(json.loads(extra))
    (out / "logged.json").write_text(json.dumps(logged, indent=1))
    common = [sys.executable, "paper/compute_journal_analyses.py",
              "--images", str(repo / "data/nih/images"),
              "--labels", str(repo / "data/nih/Data_Entry_2017_v2020.csv"),
              "--bbox", str(kg.find_one("BBox_List_2017.csv")),
              "--models", str(kg.INPUT), "--logged", str(out / "logged.json"),
              "--out", str(out)]
    import torch
    n_gpu = max(1, torch.cuda.device_count())
    if os.environ.get("TFU_GROUPS"):         # one process per group: [{"seeds", "keep"}, ...]
        groups = json.loads(os.environ["TFU_GROUPS"])
    else:
        groups = [{"seeds": ",".join(map(str, seeds[i::n_gpu]))}
                  for i in range(n_gpu) if seeds[i::n_gpu]]
    procs = [subprocess.Popen(common + ["--seeds", g["seeds"]] +
                              (["--keep", g["keep"]] if g.get("keep") else []), cwd=repo,
                              env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu % n_gpu)))
             for gpu, g in enumerate(groups)]
    rc = max(p.wait() for p in procs)
    shutil.rmtree(repo / "data", ignore_errors=True)       # links only; keep the output small
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
