"""Assemble the Kaggle inputs for the remaining setting-B runs (run locally, from anywhere).

    python setting_b_collaboration/scripts/build_bundle.py --seeds 45,46 --presets A

writes setting_b_collaboration/build/ (not tracked by git):
  code/                      code bundle: src/, configs/, scripts/ (with this package's
                             run_setting_b.py and kaggle_setting_b.py), the two analysis
                             scripts of paper/, the label CSV, checksums/ and
                             BUNDLE_MANIFEST.json (SHA-256 of every file, git commit)
  checkpoints_<seed>/        seed_<s>/original.pt, oracle.pt (+ timing_*.json for 45/46),
                             checked against checksums/input_checkpoints.sha256
  kernels/seed<s>_<preset>/  run.py and kernel-metadata.json of one Kaggle session
Each upload folder has a dataset-metadata.json whose id starts with DATA_OWNER; kernels use
KERNEL_OWNER and DATA_OWNER. Replace both with the Kaggle usernames (see README.md).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import subprocess
from datetime import datetime, timezone
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
ROOT = PKG.parent
EXP = ROOT / "ec2_final_run" / "tfu" / "experiments"
# where the Original/Oracle checkpoints of each seed sit in this project
CKPT_DIRS = {42: EXP / "full_experiment" / "seed_42", 43: EXP / "full_experiment" / "seed_43",
             44: EXP / "full_experiment" / "seed_44",
             45: EXP / "new_seeds_kaggle" / "base_45" / "new_seeds" / "seed_45",
             46: EXP / "new_seeds_kaggle" / "base_46" / "new_seeds" / "seed_46"}
LABELS = ROOT / "ec2_final_run" / "demo_sample" / "Data_Entry_2017_v2020.csv"
LABELS_SHA256 = "c69a6daca3549af707ca9cacbdf9f9a7b6a9188e8c61157df653520bb72d8eb1"
CODE = ["src", "configs", "scripts", "paper/compute_journal_analyses.py",
        "paper/compute_forgetting_attacks.py"]
PKG_SCRIPTS = ["run_setting_b.py", "kaggle_setting_b.py", "kaggle_ga_b.py"]
# training time of Original/Oracle of seeds 42-44 (speed-up columns of the GA-B rows)
FULL_RESULTS = EXP / "full_experiment" / "final_results.csv"
FULL_RESULTS_SHA256 = "f30d1b278deda7c5a1b94d63edace0b7b322c0a351e30a3023e8114e329639c4"
# GA in setting B: one Kaggle session per entry, one seed per GPU
GA_B_SESSIONS = [(42, 43), (44, 45), (46,)]
SKIP = shutil.ignore_patterns("__pycache__", "*.pyc", "*.pt", "*.png")


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def git(*args) -> str | None:
    try:
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True,
                                       stderr=subprocess.DEVNULL).strip()
    except Exception:
        return None


def expected_inputs() -> dict:
    want = {}
    for line in (PKG / "checksums" / "input_checkpoints.sha256").read_text().splitlines():
        if line and not line.startswith("#"):
            h, s, m = line.split()[:3]
            want[(int(s), m)] = h
    return want


def build_code(out: Path) -> dict:
    d = out / "code"
    if d.exists():
        shutil.rmtree(d)
    d.mkdir(parents=True)
    for item in CODE:
        src = ROOT / item
        if src.is_dir():
            shutil.copytree(src, d / item, ignore=SKIP)
        else:
            (d / item).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, d / item)
    for name in PKG_SCRIPTS:                      # the package's drivers sit next to run_anchor.py
        shutil.copy2(PKG / "scripts" / name, d / "scripts" / name)
    if sha256(LABELS) != LABELS_SHA256:
        raise SystemExit(f"{LABELS} is not the label file of the paper")
    shutil.copy2(LABELS, d / "Data_Entry_2017_v2020.csv")
    if sha256(FULL_RESULTS) != FULL_RESULTS_SHA256:
        raise SystemExit(f"{FULL_RESULTS} is not the results file of the main run")
    shutil.copy2(FULL_RESULTS, d / "full_experiment_final_results.csv")
    (d / "checksums").mkdir()
    shutil.copy2(PKG / "checksums" / "input_checkpoints.sha256", d / "checksums")
    files = {p.relative_to(d).as_posix(): sha256(p) for p in sorted(d.rglob("*")) if p.is_file()}
    bundle = hashlib.sha256("".join(f"{k} {v}\n" for k, v in files.items()).encode()).hexdigest()
    tracked = [c for c in CODE]
    dirty = git("status", "--porcelain", "--", *tracked)
    man = {"bundle_sha256": bundle, "built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
           "git_commit": git("rev-parse", "HEAD"), "git_dirty": bool(dirty),
           "git_dirty_files": dirty.splitlines() if dirty else [],
           "package_scripts_sha256": {n: files[f"scripts/{n}"] for n in PKG_SCRIPTS},
           "files": files}
    (d / "BUNDLE_MANIFEST.json").write_text(json.dumps(man, indent=1))
    (d / "dataset-metadata.json").write_text(json.dumps(
        {"title": "tfu-setting-b-code", "id": "DATA_OWNER/tfu-setting-b-code",
         "licenses": [{"name": "other"}]}, indent=1))
    print(f"code bundle: {len(files)} files, id {bundle[:16]}, commit {man['git_commit']}, "
          f"dirty={man['git_dirty']}")
    return man


def build_checkpoints(out: Path, seed: int) -> None:
    want = expected_inputs()
    d = out / f"checkpoints_{seed}"
    if d.exists():
        shutil.rmtree(d)
    (d / f"seed_{seed}").mkdir(parents=True)
    for m in ("original", "oracle"):
        src = CKPT_DIRS[seed] / f"{m}.pt"
        if sha256(src) != want[(seed, m)]:
            raise SystemExit(f"{src} does not match checksums/input_checkpoints.sha256")
        shutil.copy2(src, d / f"seed_{seed}" / f"{m}.pt")
    if seed in (45, 46):                          # training times, read for the speed-up column
        for p in sorted(CKPT_DIRS[seed].parent.glob(f"timing_*_{seed}.json")):
            shutil.copy2(p, d / p.name)
    (d / "dataset-metadata.json").write_text(json.dumps(
        {"title": f"tfu-setting-b-ckpt-{seed}", "id": f"DATA_OWNER/tfu-setting-b-ckpt-{seed}",
         "licenses": [{"name": "other"}]}, indent=1))
    print(f"checkpoints of seed {seed}: verified and copied to {d}")


def build_kernel(out: Path, seed: int, preset: str, pilot_min: int = 0) -> None:
    """One session folder. pilot_min > 0 writes a pilot instead (seed<s>_<preset>_pilot):
    it trains for pilot_min minutes, reports seconds per batch and stops; never used."""
    sfx = "_pilot" if pilot_min else ""
    d = out / "kernels" / f"seed{seed}_{preset}{sfx}"
    d.mkdir(parents=True, exist_ok=True)
    pilot_env = f', TFU_PILOT_MIN="{pilot_min}"' if pilot_min else ""
    what = " (PILOT: speed check only, outputs are not used)" if pilot_min else ""
    (d / "run.py").write_text(
        f"# Setting B, seed {seed}, preset {preset}{what}: runs scripts/kaggle_setting_b.py\n"
        "# from the attached code bundle (see setting_b_collaboration/README.md).\n"
        "import glob\nimport os\nimport runpy\n\n"
        f'os.environ.update(TFU_SEED="{seed}", TFU_PRESET="{preset}"{pilot_env})\n'
        'hits = glob.glob("/kaggle/input/**/scripts/kaggle_setting_b.py", recursive=True)\n'
        "# skip the repo/ copy inside the attached preset-A notebook output (kernel_sources)\n"
        'hits = [h for h in hits if "/repo/scripts/" not in h]\n'
        'assert len(hits) == 1, f"attach exactly one code bundle: {hits}"\n'
        'runpy.run_path(hits[0], run_name="__main__")\n')
    slug = f"tfu-setting-b-{seed}-{preset.lower()}" + ("-pilot" if pilot_min else "")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"KERNEL_OWNER/{slug}", "title": slug, "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": True,
        "dataset_sources": ["DATA_OWNER/tfu-setting-b-code", f"DATA_OWNER/tfu-setting-b-ckpt-{seed}",
                            "nih-chest-xrays/data"],
        "competition_sources": [],
        # X1/X2 read Plain (and its provenance) from the output of the seed's preset-A kernel
        "kernel_sources": [] if preset == "A" else [f"KERNEL_OWNER/tfu-setting-b-{seed}-a"]},
        indent=1))


def build_ga_b_kernel(out: Path, seeds: tuple, pilot_min: int = 0) -> None:
    """GA in setting B for one or two seeds (scripts/kaggle_ga_b.py)."""
    tag = "_".join(map(str, seeds))
    sfx = "_pilot" if pilot_min else ""
    d = out / "kernels" / f"ga_b_{tag}{sfx}"
    d.mkdir(parents=True, exist_ok=True)
    pilot_env = f', TFU_PILOT_MIN="{pilot_min}"' if pilot_min else ""
    what = " (PILOT: speed check only, outputs are not used)" if pilot_min else ""
    (d / "run.py").write_text(
        f"# Gradient ascent, setting B, seeds {', '.join(map(str, seeds))}{what}: runs\n"
        "# scripts/kaggle_ga_b.py from the attached code bundle (see setting_b_collaboration/README.md).\n"
        "import glob\nimport os\nimport runpy\n\n"
        f'os.environ.update(TFU_GA_SEEDS="{",".join(map(str, seeds))}"{pilot_env})\n'
        'hits = glob.glob("/kaggle/input/**/scripts/kaggle_ga_b.py", recursive=True)\n'
        'assert len(hits) == 1, f"attach exactly one code bundle: {hits}"\n'
        'runpy.run_path(hits[0], run_name="__main__")\n')
    slug = f"tfu-ga-b-{tag.replace('_', '-')}" + ("-pilot" if pilot_min else "")
    (d / "kernel-metadata.json").write_text(json.dumps({
        "id": f"KERNEL_OWNER/{slug}", "title": slug, "code_file": "run.py",
        "language": "python", "kernel_type": "script", "is_private": True,
        "enable_gpu": True, "enable_internet": True,
        "dataset_sources": ["DATA_OWNER/tfu-setting-b-code"]
                           + [f"DATA_OWNER/tfu-setting-b-ckpt-{s}" for s in seeds]
                           + ["nih-chest-xrays/data"],
        "competition_sources": [], "kernel_sources": []}, indent=1))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default="45,46")
    ap.add_argument("--presets", default="A")
    ap.add_argument("--out", default=str(PKG / "build"))
    ap.add_argument("--no-checkpoints", action="store_true", help="code and kernels only")
    ap.add_argument("--pilot-min", type=int, default=0,
                    help="also write a pilot kernel per seed and preset (minutes of training)")
    ap.add_argument("--ga-b", action="store_true",
                    help="also write the gradient-ascent setting-B kernels (and checkpoints 42-44)")
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    build_code(out)
    for s in [int(x) for x in a.seeds.split(",")]:
        if not a.no_checkpoints:
            build_checkpoints(out, s)
        for p in a.presets.split(","):
            build_kernel(out, s, p)
            if a.pilot_min and p == "A":          # X1/X2 use the same jobs as A
                build_kernel(out, s, p, a.pilot_min)
    if a.ga_b:
        for sess in GA_B_SESSIONS:
            for s in sess:
                if not a.no_checkpoints and not (out / f"checkpoints_{s}").exists():
                    build_checkpoints(out, s)
            build_ga_b_kernel(out, sess)
        if a.pilot_min:                           # two seeds: exercises both GPUs
            build_ga_b_kernel(out, (45, 46), a.pilot_min)
    print("build finished:", out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
