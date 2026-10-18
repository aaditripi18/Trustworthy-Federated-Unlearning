"""Anchor controls for EPU in setting B (5 rounds, step 1e-4): L2 to theta_o and output
distillation, each at several weights. Original and Oracle are loaded from saved
checkpoints, not retrained; every model is evaluated with the code of the main run.

    SEED=42 ANCHOR=l2 ANCHOR_REUSE=<dir with seed_42/original.pt, oracle.pt> python scripts/run_anchor.py
    SEED=42 ANCHOR=kd ANCHOR_WEIGHTS=0.1,1,10 ...
    ANCHOR_SMOKE=1 SEED=42 ANCHOR=l2 python scripts/run_anchor.py      # tiny end-to-end check

Outputs go to experiments/anchors (override with ANCHOR_OUT):
  anchor_<kind>_seed_<s>.csv, settingB_anchor/seed_<s>/anchor_<kind>@<w>.pt, run_anchor_<kind>_<s>.log
"""
from __future__ import annotations

import logging
import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from src.utils.config import load_config  # noqa: E402
from src.utils.logging import get_logger  # noqa: E402

SETTING_B = {"finetune_rounds": 5, "finetune_lr": 0.0001}
# Weights chosen so that, at Plain's setting-B drift, the anchor term is about 1 %, 10 % and
# 100 % of the task loss (~0.75), the range EPU's lambda = 1..100 spans (lambda * L_exp):
# ||theta_B - theta_o||^2 ~ 700-3600 and output KL ~ 0.16-0.20 over seeds 42-44.
DEFAULT_WEIGHTS = {"l2": [1e-5, 1e-4, 1e-3], "kd": [0.1, 1.0, 10.0]}


def _load_cfg() -> dict:
    cfg = load_config(REPO_ROOT / "configs" / "data_nih.yaml")
    cfg.update(load_config(REPO_ROOT / "configs" / "model_nih.yaml"))
    for name in ("federated", "unlearn", "explain", "eval"):
        cfg.update(load_config(REPO_ROOT / "configs" / f"{name}.yaml"))
    return cfg


def main() -> int:
    log = get_logger("run_anchor")
    import pandas as pd

    from src.eval.experiment import run_single

    seed = int(os.environ["SEED"])
    kind = os.environ["ANCHOR"]
    if kind not in DEFAULT_WEIGHTS:
        log.error("ANCHOR must be one of %s", list(DEFAULT_WEIGHTS)); return 1
    weights = ([float(w) for w in os.environ["ANCHOR_WEIGHTS"].split(",")]
               if os.environ.get("ANCHOR_WEIGHTS") else DEFAULT_WEIGHTS[kind])
    smoke = bool(os.environ.get("ANCHOR_SMOKE"))
    cfg = _load_cfg()
    out = Path(os.environ.get("ANCHOR_OUT", REPO_ROOT / "experiments" / "anchors"))
    rounds = SETTING_B["finetune_rounds"]
    reuse = os.environ.get("ANCHOR_REUSE")
    if smoke:
        cfg["data"]["nih"]["subset_size"] = 300
        cfg["federated"].update(num_rounds=1, local_epochs=1, early_stop_patience=99)
        cfg["explain"]["num_probe_images"] = 16
        out, rounds, reuse = Path(str(out) + "_smoke"), 1, None
    out.mkdir(parents=True, exist_ok=True)
    fh = logging.FileHandler(out / f"run_anchor_{kind}_{seed}.log")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
    log.addHandler(fh)
    reuse_dir = Path(reuse) / f"seed_{seed}" if reuse else None
    if reuse_dir is not None:
        missing = [n for n in ("original.pt", "oracle.pt") if not (reuse_dir / n).exists()]
        if missing:
            log.error("missing %s in %s", missing, reuse_dir); return 1
        cfg["model"]["pretrained"] = False          # every model starts from a saved checkpoint
    cfg["unlearn"]["finetune_rounds"] = rounds
    cfg["unlearn"]["finetune_lr"] = SETTING_B["finetune_lr"]
    extra = [{"label": f"anchor_{kind}@{w:g}", "method": f"anchor_{kind}", "rounds": rounds,
              "anchor_weight": w} for w in weights]
    log.info("=== seed %d, anchor %s, weights %s, setting B (%d rounds, step %.0e) ===",
             seed, kind, weights, rounds, SETTING_B["finetune_lr"])
    res = run_single(cfg, seed, [], logger=log, ckpt_dir=out / "settingB_anchor" / f"seed_{seed}",
                     reuse_ckpt_dir=reuse_dir, extra=extra, standard=False)
    df = pd.DataFrame(res)
    df["setting"] = "B"
    f = out / f"anchor_{kind}_seed_{seed}.csv"
    df.to_csv(f, index=False)
    print("ANCHOR RUN OK ->", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
