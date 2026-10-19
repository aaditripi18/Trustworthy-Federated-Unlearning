"""Run the anchor controls (scripts/run_anchor.py) for one seed in a Kaggle notebook
(GPU T4 x2): L2 to theta_o on GPU 0, output distillation on GPU 1, three weights each.

Inputs: the code bundle, nih-chest-xrays/data and the Original/Oracle checkpoints of the
seed (seeds 42-44: the tfu-checkpoints datasets).

    import glob, os, runpy
    os.environ["TFU_SEED"] = "42"
    runpy.run_path(glob.glob("/kaggle/input/**/scripts/kaggle_anchor.py", recursive=True)[0],
                   run_name="__main__")

Everything is written to /kaggle/working/anchors.
"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kaggle_ga as kg  # noqa: E402  (shared setup: code copy, image links, checkpoints)
from kaggle_seed import run_pair  # noqa: E402  (one process per GPU, 2-GPU guard)

REUSE = "anchor_reuse"


def main() -> int:
    seed = int(os.environ["TFU_SEED"])
    repo = kg.setup([seed], reuse_name=REUSE, need_checkpoints=True)
    if kg.DRY:
        return 0
    # training times of Original/Oracle (seeds 42-44), read by run_single when it reuses them
    shutil.copy(kg.find_one("full_experiment_final_results.csv"),
                repo / "experiments" / REUSE / "final_results.csv")
    out = kg.WORK / "anchors"
    out.mkdir(parents=True, exist_ok=True)
    common = {"SEED": str(seed), "ANCHOR_OUT": out.as_posix(),
              "ANCHOR_REUSE": (repo / "experiments" / REUSE).as_posix()}
    rc = run_pair(repo, [("scripts/run_anchor.py", dict(common, ANCHOR="l2")),
                         ("scripts/run_anchor.py", dict(common, ANCHOR="kd"))])
    shutil.rmtree(repo / "data", ignore_errors=True)       # links only; keep the output small
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
