"""Gradient-ascent baseline in setting B on Kaggle (GPU T4 x2): one seed per GPU.

Runs scripts/run_ga.py unchanged with GA_SETTINGS=B (configs/ga.yaml: 5 repair rounds,
step 1e-4, EPU lambda 100) for one or two seeds, each in its own process and GPU, from the
saved Original/Oracle of those seeds. Produces per seed: ga_only, ga (ascent + Plain repair)
and ga_epu@100 (ascent + EPU repair), evaluated with the code of the main experiment.

Inputs: nih-chest-xrays/data, the code bundle (build_bundle.py), and the checkpoint dataset
tfu-setting-b-ckpt-<s> of every seed in TFU_GA_SEEDS.

    os.environ.update(TFU_GA_SEEDS="42,43")
    runpy.run_path(glob.glob("/kaggle/input/**/scripts/kaggle_ga_b.py", recursive=True)[0],
                   run_name="__main__")

Same protections as kaggle_setting_b.py: images copied to local disk, Guard (speed, stall,
pilot via TFU_PILOT_MIN) and setup/session deadlines. Output: /kaggle/working/ga_b/<tag>/.
"""
from __future__ import annotations

import csv
import glob
import json
import os
import shutil
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import kaggle_ga as kg          # noqa: E402
import kaggle_setting_b as sb   # noqa: E402  (bundle and checkpoint checks, sha256, now)

REUSE = "ga_reuse"
sb.REUSE = REUSE                # check_inputs looks for the checkpoints under this name


def timing_csv(repo: Path, seeds) -> None:
    """final_results.csv next to the reused checkpoints (training time of Original/Oracle,
    used only for the speed-up columns): seeds 42-44 from the main run, 45/46 from their
    timing_*.json."""
    rows = []
    for r in csv.DictReader(open(kg.find_one("full_experiment_final_results.csv"))):
        if int(r["seed"]) in seeds and r["config"] in ("original", "oracle"):
            rows.append({k: r[k] for k in ("seed", "config", "wall_time_s", "rounds")})
    for s in seeds:
        for p in sorted(glob.glob(str(kg.INPUT / "**" / f"timing_*_{s}.json"), recursive=True)):
            rows.append(json.loads(Path(p).read_text()))
    with open(repo / "experiments" / REUSE / "final_results.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["seed", "config", "wall_time_s", "rounds"])
        w.writeheader()
        w.writerows(rows)
    print(f"timing rows for Original/Oracle: {len(rows)}", flush=True)


def main() -> int:
    seeds = [int(s) for s in os.environ["TFU_GA_SEEDS"].split(",")]
    if not 1 <= len(seeds) <= 2:
        sys.exit("TFU_GA_SEEDS takes one or two seeds (one per GPU)")
    tag = "seed_" + "_".join(map(str, seeds))
    started = sb.now()
    if not kg.DRY:
        kg.start_deadlines()
    repo = kg.setup(seeds, reuse_name=REUSE, need_checkpoints=True)
    man = sb.check_bundle(repo)
    inputs = {s: sb.check_inputs(repo, s) for s in seeds}
    if kg.DRY:
        print(f"dry run: GA setting B, seeds {seeds}")
        return 0
    timing_csv(repo, seeds)
    import torch
    n = torch.cuda.device_count()
    if n < len(seeds):
        sys.exit(f"need {len(seeds)} GPUs, found {n}; choose the accelerator GPU T4 x2")
    names = [torch.cuda.get_device_name(i) for i in range(n)]
    out = kg.WORK / "ga_b" / tag
    out.mkdir(parents=True, exist_ok=True)
    guard = kg.Guard()
    pilot = float(os.environ.get("TFU_PILOT_MIN", "0")) > 0
    records = []

    def work(gpu, seed):
        # one copy of the code per process, so that each writes its own ga.yaml and log
        r = kg.WORK / f"repo_gpu{gpu}"
        if r.exists():
            shutil.rmtree(r)
        shutil.copytree(repo, r, symlinks=True)
        sout = out / f"seed_{seed}"
        cfg = r / "configs" / "ga.yaml"
        cfg.write_text(cfg.read_text()
                       .replace("out_dir: experiments/ga_baseline", f"out_dir: {sout.as_posix()}")
                       .replace("reuse: experiments/full_experiment", f"reuse: experiments/{REUSE}"))
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), GA_SETTINGS="B", GA_SEEDS=str(seed))
        rec = {"job": f"ga_b_{seed}", "gpu": gpu, "gpu_name": names[gpu], "start_utc": sb.now()}
        t0 = time.time()
        rec.update(guard.run(rec["job"], [sys.executable, "scripts/run_ga.py"], cwd=r, env=env))
        rec.update(end_utc=sb.now(), hours=round((time.time() - t0) / 3600, 3))
        records.append(rec)
        print(f"job {rec['job']} on GPU {gpu}: exit {rec['exit_code']} after {rec['hours']} h",
              flush=True)
        if rec["exit_code"] == 0 and not pilot and os.environ.get("TFU_ANALYSE", "1") != "0":
            records.append(analyse(r, sout, seed, gpu))
        shutil.rmtree(r / "data", ignore_errors=True)

    def analyse(r, sout, seed, gpu):
        """compute_journal_analyses.py on this seed's GA-B models (setting "GB"), self-checked
        against the values run_ga.py logged in ga_results.csv."""
        jdir = sout / "journal"
        jdir.mkdir(exist_ok=True)
        (jdir / "logged.json").write_text(json.dumps({"GB": [str(sout / "ga_results.csv")]}))
        cmd = [sys.executable, "paper/compute_journal_analyses.py",
               "--images", str(r / "data/nih/images"),
               "--labels", str(r / "data/nih/Data_Entry_2017_v2020.csv"),
               "--bbox", str(kg.find_one("BBox_List_2017.csv")),
               "--models", str(r / "experiments" / REUSE), str(sout),
               "--logged", str(jdir / "logged.json"), "--seeds", str(seed),
               "--keep", "^GB/", "--out", str(jdir)]
        t0, start = time.time(), sb.now()
        res = guard.run(f"journal_{seed}", cmd, cwd=r, env=dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu)))
        rec = {"job": f"journal_analyses_{seed}", "gpu": gpu, "start_utc": start, "end_utc": sb.now(),
               "hours": round((time.time() - t0) / 3600, 3), "exit_code": res["exit_code"],
               "guard": res.get("guard")}
        chk = jdir / f"checks_seed{seed}.csv"
        if chk.exists():
            import pandas as pd
            c = pd.read_csv(chk)
            rec.update(self_checks=int(len(c)), self_check_mismatches=int((~c.ok.astype(bool)).sum()))
        print(f"journal analyses seed {seed}: {rec}", flush=True)
        return rec

    threads = [threading.Thread(target=work, args=(g, s)) for g, s in enumerate(seeds)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    guard.done = True
    if pilot:
        ok = bool(guard.reason and guard.reason.startswith("pilot time")) and all(
            j.get("batch_intervals") and j["s_per_batch_max"] <= guard.max_s for j in records)
        print(f"pilot speeds: {[(j['job'], j.get('s_per_batch_median'), j.get('s_per_batch_max')) for j in records]}",
              flush=True)
        print("GA B PILOT " + ("OK" if ok else f"FAILED ({guard.reason})"), flush=True)
        return 0 if ok else 1
    sys.path.insert(0, str(repo))
    from src.utils.repro import capture_environment
    prov = capture_environment(seeds=seeds, repo_root=repo, extra={
        "experiment": "gradient-ascent baseline, setting B",
        "bundle_sha256": man["bundle_sha256"], "bundle_git_commit": man.get("git_commit"),
        "bundle_git_dirty": man.get("git_dirty"),
        "session_start_utc": started, "session_end_utc": sb.now(),
        "input_checkpoints": {str(s): v for s, v in inputs.items()},
        "jobs": records, "guard_stop": guard.reason,
        "output_checkpoints": {p.relative_to(out).as_posix(): sb.sha256(p)
                               for p in sorted(out.rglob("*.pt"))},
    })
    (out / f"provenance_ga_b_{tag}.json").write_text(json.dumps(prov, indent=1))
    shutil.rmtree(repo / "data", ignore_errors=True)
    shutil.rmtree(repo / "experiments" / REUSE, ignore_errors=True)
    rc = max(j["exit_code"] for j in records)
    if len([j for j in records if j["job"].startswith("journal_analyses")]) != len(seeds) and rc == 0:
        rc = 1                           # every seed must have its analyses
    bad = sum(j.get("self_check_mismatches", 0) for j in records)
    if rc == 0 and bad:                  # outputs are kept, but not usable as is
        print(f"{bad} SELF-CHECK MISMATCH(ES): report them; do not use these results", flush=True)
        rc = 2
    print("GA B SESSION " + ("OK" if rc == 0 else
          f"FAILED (exit {rc}" + (f"; guard: {guard.reason})" if guard.reason else ")")),
          flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
