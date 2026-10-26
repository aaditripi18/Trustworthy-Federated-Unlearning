"""Run one session of the remaining setting-B experiments in a Kaggle notebook (GPU T4 x2):
training on both GPUs, then the journal analyses of the new models, then a provenance record.

Inputs the notebook must have attached (Add Input):
  1. the public dataset nih-chest-xrays/data (images and BBox_List_2017.csv);
  2. the code bundle made by build_bundle.py (this repository's code, the label CSV,
     BUNDLE_MANIFEST.json and checksums/);
  3. the Original/Oracle checkpoints of the seed (and, for seeds 45/46, their timing_*.json).

In a notebook cell (or as the kernel's run.py):

    import glob, os, runpy
    os.environ.update(TFU_SEED="46", TFU_PRESET="A")
    runpy.run_path(glob.glob("/kaggle/input/**/scripts/kaggle_setting_b.py", recursive=True)[0],
                   run_name="__main__")

Presets (one Kaggle session each; see EXPERIMENT_PLAN.md):
  A   GPU 0: Plain, then EPU lambda=100          GPU 1: L2-SP w=1e-3, then distillation w=10
  X1  GPU 0: EPU lambda=1, then lambda=10        GPU 1: EPU lambda=30, then L2-SP w=1e-5
  X2  GPU 0: L2-SP w=1e-4, then distillation w=1 GPU 1: distillation w=0.1
X1 and X2 need the Plain model of preset A only for the paired analysis, not for training.

Environment: TFU_SEED, TFU_PRESET, TFU_ANALYSE=0 to skip the analyses,
KAGGLE_GA_DRYRUN=1 (local check: code copy, checksums, partition and plan; no training),
TFU_PILOT_MIN=<minutes> (pilot: train for that long, report seconds per batch, stop; the
outputs are never used), and the guard limits of kaggle_ga.Guard (TFU_MAX_S_PER_BATCH,
TFU_STALL_MIN). Images are copied to local disk first (kaggle_ga.copy_images_local).
Everything is written to /kaggle/working/setting_b/seed_<s>_<preset>.
"""
from __future__ import annotations

import glob
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kaggle_ga as kg  # noqa: E402  (shared setup: code copy, image links, checkpoints)

REUSE = "setting_b_reuse"
# client sizes (batches of 32) printed by the Original training of seeds 45 and 46
# (new_seeds_kaggle/base_45, base_46 logs); seeds 42-44 are already in kaggle_ga
kg.EXPECTED_BATCHES.update({45: [436, 1137, 275, 158, 473], 46: [552, 500, 265, 571, 534]})


def _sb(tag, lambdas, plain):
    return ("scripts/run_setting_b.py", f"sb_{tag}",
            {"SB_LAMBDAS": lambdas, "SB_PLAIN": "1" if plain else "0", "SB_TAG": tag})


def _anchor(kind, weights):
    return ("scripts/run_anchor.py", f"anchor_{kind}_{weights.replace(',', '_')}",
            {"ANCHOR": kind, "ANCHOR_WEIGHTS": weights})


# preset -> (one queue of jobs per GPU, models produced as "setting/config" for the analyses)
PRESETS = {
    "A": ([[_sb("A", "100", True)], [_anchor("l2", "0.001"), _anchor("kd", "10")]],
          ["finetune_retain", "epu@100", "anchor_l2@0.001", "anchor_kd@10"]),
    # X1/X2 analyse Plain of preset A again (attached as the A kernel's output): the
    # membership audit's patient-level interval of "EPU minus Plain" needs both models in
    # one run of compute_journal_analyses.py
    "X1": ([[_sb("X1a", "1,10", False)], [_sb("X1b", "30", False), _anchor("l2", "1e-05")]],
           ["finetune_retain", "epu@1", "epu@10", "epu@30", "anchor_l2@1e-05"]),
    "X2": ([[_anchor("l2", "0.0001"), _anchor("kd", "1")], [_anchor("kd", "0.1")]],
           ["finetune_retain", "anchor_l2@0.0001", "anchor_kd@1", "anchor_kd@0.1"]),
}


def check_plain(seed: int) -> dict:
    """X1/X2: Plain of this seed from preset A, verified against A's provenance record."""
    provs = glob.glob(str(kg.INPUT / "**" / f"provenance_seed{seed}_A.json"), recursive=True)
    hits = glob.glob(str(kg.INPUT / "**" / "sb_A" / "settingB" / f"seed_{seed}" / "plain.pt"),
                     recursive=True)
    if len(provs) != 1 or len(hits) != 1:
        sys.exit(f"preset X needs the output of preset A for seed {seed} attached once "
                 f"(found {len(provs)} provenance file(s), {len(hits)} plain.pt)")
    want = json.loads(Path(provs[0]).read_text())["output_checkpoints"][
        f"sb_A/settingB/seed_{seed}/plain.pt"]
    got = sha256(hits[0])
    if got != want:
        sys.exit(f"plain.pt of seed {seed} has SHA-256 {got}, preset A recorded {want}")
    print(f"Plain of preset A verified for seed {seed}", flush=True)
    return {"path": hits[0], "sha256": got}


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def check_bundle(repo: Path) -> dict:
    """Every code file listed in BUNDLE_MANIFEST.json must be present and unchanged."""
    if not (repo / "BUNDLE_MANIFEST.json").exists():
        sys.exit("the code copied from /kaggle/input has no BUNDLE_MANIFEST.json: an older code "
                 "bundle is attached as well. Attach only the bundle made by build_bundle.py.")
    man = json.loads((repo / "BUNDLE_MANIFEST.json").read_text())
    bad = [p for p, h in man["files"].items()
           if not (repo / p).exists() or sha256(repo / p) != h]
    if bad:
        sys.exit(f"code bundle differs from its manifest: {bad[:10]}")
    # the label file the runs read (copied by setup from the first match under /kaggle/input)
    used = repo / "data" / "nih" / "Data_Entry_2017_v2020.csv"
    if sha256(used) != man["files"]["Data_Entry_2017_v2020.csv"]:
        sys.exit("data/nih/Data_Entry_2017_v2020.csv is not the label file of the bundle: "
                 "another attached dataset holds a file of that name")
    print(f"code bundle verified: {len(man['files'])} files, bundle id {man['bundle_sha256'][:16]}",
          flush=True)
    return man


def check_inputs(repo: Path, seed: int) -> dict:
    """The Original/Oracle the session starts from must be the checkpoints of the paper."""
    want = {}
    for line in (repo / "checksums" / "input_checkpoints.sha256").read_text().splitlines():
        if line and not line.startswith("#"):
            h, s, m = line.split()[:3]
            want[(int(s), m)] = h
    got = {}
    for m in ("original", "oracle"):
        p = repo / "experiments" / REUSE / f"seed_{seed}" / f"{m}.pt"
        if kg.DRY:                    # the dry run places no links: check the attached files
            hits = [h for h in glob.glob(str(kg.INPUT / "**" / f"{m}.pt"), recursive=True)
                    if sha256(h) == want.get((seed, m))]
            p = Path(hits[0]) if hits else p
        if not p.exists():
            sys.exit(f"seed {seed} {m}.pt with SHA-256 {want.get((seed, m))} is not attached")
        got[m] = {"path": os.path.realpath(p), "sha256": sha256(p)}
        if got[m]["sha256"] != want.get((seed, m)):
            sys.exit(f"seed {seed} {m}.pt has SHA-256 {got[m]['sha256']}, expected "
                     f"{want.get((seed, m))}; refusing to start from a different checkpoint")
    print(f"input checkpoints verified for seed {seed}", flush=True)
    return got


def timing_csv(repo: Path, seed: int) -> str:
    """final_results.csv next to the reused checkpoints: the training time of Original and
    Oracle, which run_single copies into its rows (only used for speed-up columns)."""
    d = repo / "experiments" / REUSE
    if seed in (42, 43, 44):
        shutil.copy(kg.find_one("full_experiment_final_results.csv"), d / "final_results.csv")
        return "full_experiment_final_results.csv"
    js = sorted(glob.glob(str(kg.INPUT / "**" / f"timing_*_{seed}.json"), recursive=True))
    for p in js:
        shutil.copy(p, d)
    if len({Path(p).name for p in js}) != 2:
        print(f"WARNING: timing_original/oracle_{seed}.json not found; wall_time_s of Original "
              "and Oracle will be NaN (training is unaffected)", flush=True)
        return "missing"
    from run_seed import write_timing_csv
    write_timing_csv(d)
    return "timing_*.json"


def run_queues(repo: Path, out: Path, seed: int, queues, guard) -> list[dict]:
    """One thread per GPU; the jobs of a queue run one after another on that GPU."""
    import torch
    n = torch.cuda.device_count()
    if n < len(queues):                       # a missing GPU would silently train on CPU
        sys.exit(f"need {len(queues)} GPUs, found {n}; choose the accelerator GPU T4 x2")
    names = [torch.cuda.get_device_name(i) for i in range(n)]
    if not all("T4" in x for x in names):
        print(f"WARNING: GPUs are {names}, not T4; runtimes are not comparable", flush=True)
    reuse = (repo / "experiments" / REUSE).as_posix()
    records = []

    def work(gpu, jobs):
        for script, name, extra in jobs:
            jout = out / name
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), SEED=str(seed),
                       SB_REUSE=reuse, SB_OUT=jout.as_posix(),
                       ANCHOR_REUSE=reuse, ANCHOR_OUT=jout.as_posix(), **extra)
            rec = {"job": name, "script": script, "gpu": gpu, "gpu_name": names[gpu],
                   "env": extra, "start_utc": now()}
            t0 = time.time()
            rec.update(guard.run(name, [sys.executable, script], cwd=repo, env=env))
            rec.update(end_utc=now(), hours=round((time.time() - t0) / 3600, 3))
            records.append(rec)
            print(f"job {name} on GPU {gpu}: exit {rec['exit_code']} after {rec['hours']} h",
                  flush=True)

    threads = [threading.Thread(target=work, args=(g, q)) for g, q in enumerate(queues)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    return records


def analyse(repo: Path, out: Path, seed: int, configs, plain_input: dict | None,
            guard) -> dict:
    """compute_journal_analyses.py on the models of this session (plus Original/Oracle,
    and for X1/X2 the Plain model of preset A)."""
    jdir = out / "journal"
    jdir.mkdir(exist_ok=True)
    csvs = sorted(str(p) for p in out.glob("*/setting_b_seed_*.csv")) + \
        sorted(str(p) for p in out.glob("*/anchor_*_seed_*.csv"))
    roots = [str(repo / "experiments" / REUSE), str(out)]
    if plain_input:                     # preset A's sb_A folder: plain.pt and its logged row
        sb_a = Path(plain_input["path"]).parents[2]
        roots.append(str(sb_a))
        csvs += sorted(str(p) for p in sb_a.glob(f"setting_b_seed_{seed}_A.csv"))
    (jdir / "logged.json").write_text(json.dumps({"B_extra": csvs}, indent=1))
    keep = "^B/(" + "|".join(re.escape(c) for c in configs) + ")$"
    cmd = [sys.executable, "paper/compute_journal_analyses.py",
           "--images", str(repo / "data/nih/images"),
           "--labels", str(repo / "data/nih/Data_Entry_2017_v2020.csv"),
           "--bbox", str(kg.find_one("BBox_List_2017.csv")),
           "--models", *roots,
           "--logged", str(jdir / "logged.json"), "--seeds", str(seed),
           "--keep", keep, "--out", str(jdir)]
    t0, start = time.time(), now()
    res = guard.run("journal_analyses", cmd, cwd=repo,
                    env=dict(os.environ, CUDA_VISIBLE_DEVICES="0"))
    rec = {"job": "journal_analyses", "keep": keep, "start_utc": start, "end_utc": now(),
           "hours": round((time.time() - t0) / 3600, 3), "exit_code": res["exit_code"],
           "guard": res.get("guard")}
    chk = jdir / f"checks_seed{seed}.csv"
    if chk.exists():
        import pandas as pd
        c = pd.read_csv(chk)
        rec.update(self_checks=int(len(c)), self_check_mismatches=int((~c.ok.astype(bool)).sum()))
    return rec


def main() -> int:
    seed = int(os.environ["TFU_SEED"])
    preset = os.environ.get("TFU_PRESET", "A")
    if preset not in PRESETS:
        sys.exit(f"TFU_PRESET must be one of {list(PRESETS)}")
    queues, configs = PRESETS[preset]
    started = now()
    if not kg.DRY:
        kg.start_deadlines()
    repo = kg.setup([seed], reuse_name=REUSE, need_checkpoints=True)
    man = check_bundle(repo)
    inputs = check_inputs(repo, seed)
    plain_input = check_plain(seed) if preset != "A" else None
    if kg.DRY:
        print(f"dry run: seed {seed}, preset {preset}, queues "
              f"{[[j[1] for j in q] for q in queues]}, analyses {configs}")
        return 0
    timing_src = timing_csv(repo, seed)
    out = kg.WORK / "setting_b" / f"seed_{seed}_{preset}"
    out.mkdir(parents=True, exist_ok=True)
    print(f"seed {seed}, preset {preset}: output {out}", flush=True)
    pilot = float(os.environ.get("TFU_PILOT_MIN", "0")) > 0
    guard = kg.Guard()
    jobs = run_queues(repo, out, seed, queues, guard)
    rc = max(j["exit_code"] for j in jobs)
    if pilot:
        guard.done = True
        speeds = {j["job"]: (j.get("s_per_batch_median"), j.get("s_per_batch_max"),
                             j.get("batch_intervals")) for j in jobs}
        print(f"pilot speeds (median, max s per batch, intervals): {speeds}", flush=True)
        ok = guard.reason and guard.reason.startswith("pilot time") and all(
            j.get("batch_intervals") and j["s_per_batch_max"] <= guard.max_s
            for j in jobs if not j.get("skipped"))
        print("SETTING B PILOT " + ("OK" if ok else f"FAILED ({guard.reason})"), flush=True)
        return 0 if ok else 1
    if rc == 0 and os.environ.get("TFU_ANALYSE", "1") != "0":
        jobs.append(analyse(repo, out, seed, configs, plain_input, guard))
    elif rc != 0:
        print("a training job failed: the analyses are skipped; see the job logs", flush=True)
    guard.done = True
    sys.path.insert(0, str(repo))
    from src.utils.repro import capture_environment
    prov = capture_environment(seeds=[seed], repo_root=repo, extra={
        "experiment": f"setting B, remaining runs, preset {preset}",
        "bundle_sha256": man["bundle_sha256"], "bundle_git_commit": man.get("git_commit"),
        "bundle_git_dirty": man.get("git_dirty"),
        "session_start_utc": started, "session_end_utc": now(),
        "input_checkpoints": inputs, "plain_from_preset_A": plain_input,
        "original_oracle_timing_source": timing_src,
        "jobs": jobs, "guard_stop": guard.reason,
        "output_checkpoints": {p.relative_to(out).as_posix(): sha256(p)
                               for p in sorted(out.rglob("*.pt"))},
    })
    (out / f"provenance_seed{seed}_{preset}.json").write_text(json.dumps(prov, indent=1))
    shutil.rmtree(repo / "data", ignore_errors=True)       # links only; keep the output small
    shutil.rmtree(repo / "experiments" / REUSE, ignore_errors=True)   # links to the inputs
    rc = max(j["exit_code"] for j in jobs)
    bad = sum(j.get("self_check_mismatches", 0) for j in jobs)
    if rc == 0 and bad:                  # outputs are kept, but the session is not usable as is
        print(f"{bad} SELF-CHECK MISMATCH(ES): report them; do not use these results", flush=True)
        rc = 2
    print("SETTING B SESSION " + ("OK" if rc == 0 else
          f"FAILED (exit {rc}" + (f"; guard: {guard.reason})" if guard.reason else ")")),
          flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
