"""Setting B (5 warm-started rounds, step 1e-4) Plain and EPU for one seed, starting from
that seed's saved Original and Oracle checkpoints (they are loaded, never retrained).

The procedure is that of experiments/exp_a1 (seeds 42-44): scripts/run_final.py with
configs/unlearn.yaml (finetune_rounds 5, finetune_lr 1e-4) through
src.eval.experiment.run_single. Only the orchestration differs: one seed per call and a
chosen subset of lambdas, so the work fits a Kaggle session.

    SEED=46 SB_REUSE=<dir holding seed_46/original.pt and oracle.pt> python scripts/run_setting_b.py
    SB_LAMBDAS=100        lambdas to run (default 100; exp_a1 used 1,10,30,100)
    SB_PLAIN=0            do not train Plain (it already exists for this seed)
    SB_OUT=<dir>          output folder (default experiments/setting_b_new)
    SB_SMOKE=1            tiny wiring check: 1 round, 16 probe images, output in <SB_OUT>_smoke

Outputs in SB_OUT:
  setting_b_seed_<s>[_<tag>].csv   one row per evaluated model, columns of final_results.csv
  settingB/seed_<s>/plain.pt, epu_lambda<lam>.pt   (names read by compute_journal_analyses.py)
  run_setting_b_<s>[_<tag>].log
SB_TAG (optional) names the CSV and log when several calls write to the same folder.

Copy this file into the scripts/ folder of the repository (build_bundle.py does it).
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

# Values of the exp_a1 run (configs/unlearn.yaml at that run); set explicitly so that a later
# edit of the YAML cannot change setting B silently.
SETTING_B = {"finetune_rounds": 5, "finetune_lr": 0.0001}


def _load_cfg() -> dict:
    cfg = load_config(REPO_ROOT / "configs" / "data_nih.yaml")
    cfg.update(load_config(REPO_ROOT / "configs" / "model_nih.yaml"))
    for name in ("federated", "unlearn", "explain", "eval"):
        cfg.update(load_config(REPO_ROOT / "configs" / f"{name}.yaml"))
    return cfg


def _lam(s: str):
    """'100' -> 100 (int, as the YAML list of exp_a1), '0.5' -> 0.5. The checkpoint name
    epu_lambda<lam>.pt depends on it: exp_a1 wrote epu_lambda100.pt, not epu_lambda100.0.pt."""
    v = float(s)
    return int(v) if v.is_integer() else v


def main() -> int:
    log = get_logger("run_setting_b")
    import pandas as pd

    from src.eval.experiment import run_single

    seed = int(os.environ["SEED"])
    lambdas = [_lam(s) for s in os.environ.get("SB_LAMBDAS", "100").split(",") if s.strip()]
    plain = os.environ.get("SB_PLAIN", "1") != "0"
    tag = os.environ.get("SB_TAG", "")
    smoke = bool(os.environ.get("SB_SMOKE"))
    out = Path(os.environ.get("SB_OUT", REPO_ROOT / "experiments" / "setting_b_new"))
    reuse = os.environ.get("SB_REUSE")
    cfg = _load_cfg()
    rounds = SETTING_B["finetune_rounds"]
    if smoke:
        cfg["data"]["nih"]["subset_size"] = int(os.environ.get("SB_SMOKE_PATIENTS", 300))
        cfg["federated"].update(num_rounds=1, local_epochs=1, early_stop_patience=99)
        cfg["explain"]["num_probe_images"] = 16
        out, rounds = Path(str(out) + "_smoke"), 1
    if not reuse:
        log.error("SB_REUSE must name the folder that holds seed_%d/original.pt and oracle.pt "
                  "(setting B starts from the saved models; it never retrains them)", seed)
        return 1
    reuse_dir = Path(reuse) / f"seed_{seed}"
    missing = [n for n in ("original.pt", "oracle.pt") if not (reuse_dir / n).exists()]
    if missing:
        log.error("missing %s in %s", missing, reuse_dir)
        return 1
    if not lambdas and not plain:
        log.error("nothing to run: SB_LAMBDAS is empty and SB_PLAIN=0")
        return 1
    out.mkdir(parents=True, exist_ok=True)
    suffix = f"_{tag}" if tag else ""
    fh = logging.FileHandler(out / f"run_setting_b_{seed}{suffix}.log")
    fh.setFormatter(logging.Formatter("%(asctime)s | %(levelname)-7s | %(name)s | %(message)s"))
    log.addHandler(fh)

    cfg["model"]["pretrained"] = False           # every model starts from a saved checkpoint
    cfg["unlearn"]["finetune_rounds"] = rounds
    cfg["unlearn"]["finetune_lr"] = SETTING_B["finetune_lr"]
    ckpt = out / "settingB" / f"seed_{seed}"
    log.info("=== seed %d, setting B (%d rounds, step %.0e), plain=%s, lambdas=%s, reuse=%s ===",
             seed, rounds, SETTING_B["finetune_lr"], plain, lambdas, reuse_dir)
    if plain:
        # the exp_a1 code path: Plain first, then EPU for each lambda, in one process
        res = run_single(cfg, seed, lambdas, logger=log, ckpt_dir=ckpt, reuse_ckpt_dir=reuse_dir)
    else:
        # Plain exists already: the EPU runs go through run_single's `extra` path, which
        # trains and evaluates with the same code (see its docstring); only the file names
        # differ and are mapped to those of the standard path below.
        extra = [{"label": f"epu@{lam:g}", "method": "epu", "rounds": rounds, "lambda": lam}
                 for lam in lambdas]
        res = run_single(cfg, seed, [], logger=log, ckpt_dir=ckpt, reuse_ckpt_dir=reuse_dir,
                         extra=extra, standard=False)
        for lam in lambdas:
            src = ckpt / f"epu@{lam:g}.pt"
            if src.exists():
                src.replace(ckpt / f"epu_lambda{lam}.pt")
    df = pd.DataFrame(res)
    df["setting"] = "B"
    f = out / f"setting_b_seed_{seed}{suffix}.csv"
    df.to_csv(f, index=False)
    print("SETTING B RUN OK ->", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
