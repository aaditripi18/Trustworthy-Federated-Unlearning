"""Run the gradient-ascent baseline inside a Kaggle notebook (GPU T4).

Inputs the notebook must have attached (Add Input):
  1. the public dataset "NIH Chest X-rays" (nih-chest-xrays/data);
  2. your own private dataset made from tfu_kaggle_bundle.zip, which holds this
     repository's code, the label CSV used for the paper, and the Original /
     Oracle checkpoints of the three seeds.

In a notebook cell:

    import glob, runpy
    runpy.run_path(glob.glob("/kaggle/input/**/scripts/kaggle_ga.py", recursive=True)[0],
                   run_name="__main__")

Everything is written to /kaggle/working/ga_baseline (results CSV, log,
checkpoints), which Kaggle keeps as the notebook's output.

Environment variables (optional): GA_SETTINGS=A or A,B ; GA_SEEDS=42 or 42,43,44.
"""
from __future__ import annotations

import glob
import math
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

INPUT = Path(os.environ.get("KAGGLE_INPUT_DIR", "/kaggle/input"))
WORK = Path(os.environ.get("KAGGLE_WORK_DIR", "/kaggle/working"))
DRY = bool(os.environ.get("KAGGLE_GA_DRYRUN"))     # local test: code copy + partition check only
# client sizes (batches of 32) printed by the original training run, per seed
NIH_NAME = re.compile(r"\d{8}_\d{3}\.png")
EXPECTED_BATCHES = {42: [889, 130, 659, 268, 502], 43: [182, 195, 276, 402, 1391],
                    44: [375, 456, 273, 366, 995]}


def find_one(pattern: str) -> Path:
    hits = sorted(glob.glob(str(INPUT / "**" / pattern), recursive=True))
    if not hits:
        sys.exit(f"not found under /kaggle/input: {pattern}")
    return Path(hits[0])


SETUP_DONE = False


def start_deadlines() -> None:
    """Ends the session if setup (code copy, image copy, checks) takes longer than
    TFU_SETUP_MAX_MIN minutes (default 45), or the whole session longer than
    TFU_SESSION_MAX_H hours (default 11.5, below Kaggle's 12 h limit). Covers the steps the
    Guard does not watch; exiting the script ends the Kaggle session and its jobs."""
    import threading
    t0 = time.time()
    setup_s = 60 * float(os.environ.get("TFU_SETUP_MAX_MIN", "45"))
    session_s = 3600 * float(os.environ.get("TFU_SESSION_MAX_H", "11.5"))

    def watch():
        while True:
            time.sleep(30)
            el = time.time() - t0
            msg = None
            if not SETUP_DONE and el > setup_s:
                msg = f"setup not finished after {setup_s / 60:.0f} min"
            elif el > session_s:
                msg = f"session longer than {session_s / 3600:.1f} h"
            if msg:
                print(f"DEADLINE: {msg}; ending the session. SESSION FAILED (deadline)", flush=True)
                os._exit(4)
    threading.Thread(target=watch, daemon=True).start()


class Guard:
    """Stops a Kaggle session early instead of letting it burn GPU quota.

    Every job runs through run(): its output is passed on to the notebook log and parsed.
    The session is stopped (all running jobs killed, queued jobs skipped) when
      * a training job is slower than TFU_MAX_S_PER_BATCH seconds per batch (default 3;
        Plain/EPU/anchors run at 0.35-0.6 s per batch on a T4 once the images are local),
        judged between logged batches of one client epoch, ignoring the first interval;
      * a job prints nothing for TFU_STALL_MIN minutes (default 60);
      * TFU_PILOT_MIN is set and that many minutes have passed (pilot session: measures the
        speed, then stops; its outputs are never used).
    Changes no training code, data, order or setting: it only watches and stops."""

    BATCH = re.compile(r"round (\d+)/\d+ \| client (\d+)[^|]*\| epoch (\d+)/\d+ \| batch (\d+)/")

    def __init__(self):
        import threading
        self.max_s = float(os.environ.get("TFU_MAX_S_PER_BATCH", "3"))
        self.stall_s = 60 * float(os.environ.get("TFU_STALL_MIN", "60"))
        self.pilot_s = 60 * float(os.environ.get("TFU_PILOT_MIN", "0"))
        self.t0 = time.time()
        self.reason = None
        self.jobs = {}
        self.lock = threading.Lock()
        self.done = False
        threading.Thread(target=self._watch, daemon=True).start()

    def stop(self, reason: str) -> None:
        with self.lock:
            if self.reason is None:
                self.reason = reason
                print(f"GUARD: stopping the session: {reason}", flush=True)
            for js in self.jobs.values():
                if js["proc"].poll() is None:
                    js["proc"].kill()

    def _watch(self) -> None:
        while not self.done:
            time.sleep(30)
            now_ = time.time()
            if self.pilot_s and now_ - self.t0 > self.pilot_s:
                self.stop(f"pilot time of {self.pilot_s / 60:.0f} min reached")
            for name, js in list(self.jobs.items()):
                if js["proc"].poll() is None and now_ - js["last"] > self.stall_s:
                    self.stop(f"{name} printed nothing for {self.stall_s / 60:.0f} min")

    def run(self, name: str, cmd: list, cwd, env) -> dict:
        """Run one job under the guard; returns exit code and measured seconds per batch."""
        if self.reason:
            print(f"job {name} skipped: {self.reason}", flush=True)
            return {"exit_code": 3, "skipped": self.reason}
        env = dict(env, PYTHONUNBUFFERED="1")
        p = subprocess.Popen(cmd, cwd=cwd, env=env, stdout=subprocess.PIPE,
                             stderr=subprocess.STDOUT, text=True, encoding="utf-8",
                             errors="replace", bufsize=1)
        js = {"proc": p, "last": time.time(), "rates": [], "prev": None}
        with self.lock:
            self.jobs[name] = js
        for line in p.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            t = js["last"] = time.time()
            m = self.BATCH.search(line)
            if not m:
                continue
            key, b, prev = m.group(1, 2, 3), int(m.group(4)), js["prev"]
            if prev and prev[0] == key and b > prev[1]:
                rate = (t - prev[2]) / (b - prev[1])
                if prev[3]:                      # the first interval of an epoch includes setup
                    js["rates"].append(rate)
                    if rate > self.max_s:
                        self.stop(f"{name}: {rate:.1f} s per batch, limit {self.max_s} s")
                js["prev"] = (key, b, t, True)
            else:
                js["prev"] = (key, b, t, False)
        rc = p.wait()
        r = sorted(js["rates"])
        return {"exit_code": rc, "guard": self.reason,
                "s_per_batch_median": round(r[len(r) // 2], 3) if r else None,
                "s_per_batch_max": round(r[-1], 3) if r else None, "batch_intervals": len(r)}


LOCAL_IMAGES = Path(os.environ.get("TFU_LOCAL_IMAGE_DIR", "/tmp/nih_images"))


def copy_images_local(pngs: list[str]) -> list[str]:
    """Copy the images from the dataset mount to local disk before training.

    Kaggle mounts nih-chest-xrays/data over the network (gcsfuse): a first read of one image
    takes 0.1-1 s, and the training loader reads one image at a time (num_workers=0, which
    keeps the augmentation RNG stream of the paper), so a session spent most of its time
    waiting for images (seed 45/46 preset A, 2026-10-21). Copying in parallel takes minutes.
    The files are byte-identical copies; only the place they are read from changes."""
    from concurrent.futures import ThreadPoolExecutor
    import hashlib
    import random
    need = 50 * 2 ** 30
    LOCAL_IMAGES.mkdir(parents=True, exist_ok=True)
    free = shutil.disk_usage(LOCAL_IMAGES).free
    if free < need:
        sys.exit(f"{LOCAL_IMAGES} has {free / 2 ** 30:.0f} GiB free, the images need about 45 GiB; "
                 "refusing to train from the network mount (it is too slow)")

    def copy(p):
        dst = LOCAL_IMAGES / os.path.basename(p)
        if not dst.exists() or dst.stat().st_size != os.path.getsize(p):
            shutil.copyfile(p, dst)
        return str(dst)

    t0 = time.time()
    with ThreadPoolExecutor(int(os.environ.get("TFU_COPY_THREADS", "64"))) as ex:
        local = list(ex.map(copy, pngs))
    sizes_src = sum(os.path.getsize(p) for p in pngs)
    sizes_dst = sum(os.path.getsize(p) for p in local)
    if sizes_src != sizes_dst:
        sys.exit(f"local image copy is incomplete: {sizes_dst} of {sizes_src} bytes")
    rng = random.Random(0)                       # spot-check content on a fixed sample
    for i in rng.sample(range(len(pngs)), 200):
        a, b = (hashlib.sha256(Path(x).read_bytes()).hexdigest() for x in (pngs[i], local[i]))
        if a != b:
            sys.exit(f"local copy of {pngs[i]} differs from the source")
    print(f"images copied to local disk: {len(local)} files, {sizes_dst / 1e9:.1f} GB in "
          f"{time.time() - t0:.0f} s (sizes match, 200 sampled files hash-identical)", flush=True)
    return local


def setup(seeds, reuse_name="full_experiment", need_checkpoints=True) -> Path:
    """Steps 1-4: writable copy of the code, linked images, checkpoints placed by their
    recorded seed under experiments/<reuse_name>, and the partition check. Returns the repo."""
    # ---- 1. code: copy the bundled repository to a writable place
    src_repo = find_one("scripts/run_ga.py").parents[1]
    repo = WORK / "repo"
    if repo.exists():
        shutil.rmtree(repo)
    shutil.copytree(src_repo, repo, ignore=shutil.ignore_patterns("*.pt", "*.png"))
    print("code:", src_repo, "->", repo, flush=True)

    # ---- 2. data: label CSV of the paper + one flat folder of links to the images
    nih = repo / "data" / "nih"
    (nih / "images").mkdir(parents=True, exist_ok=True)
    shutil.copy(find_one("Data_Entry_2017_v2020.csv"), nih / "Data_Entry_2017_v2020.csv")
    # Any folder layout is accepted: every file named like 00000001_000.png is an NIH image.
    pngs = {}
    if not DRY:
        for root, _, files in os.walk(INPUT):
            for f in files:
                if NIH_NAME.fullmatch(f):
                    pngs.setdefault(f, os.path.join(root, f))
        pngs = list(pngs.values())
    if not DRY and len(pngs) < 112120:
        sys.exit(f"expected 112,120 NIH images under /kaggle/input, found {len(pngs)}. "
                 "Attach the dataset nih-chest-xrays/data.")
    if not DRY and os.environ.get("TFU_LOCAL_IMAGES", "1") != "0":
        pngs = copy_images_local(pngs)
    for p in pngs:
        dst = nih / "images" / os.path.basename(p)
        if not dst.exists():
            os.symlink(p, dst)
    print("images linked:", len(os.listdir(nih / "images")), flush=True)

    # ---- 3. checkpoints of the main run (Original and Oracle are reused, not retrained)
    # Folder names are not trusted: each checkpoint records the seed it was trained with,
    # and that recorded seed decides where it goes.
    import torch
    reuse = repo / "experiments" / reuse_name
    found = {}
    for name in ("original.pt", "oracle.pt") if need_checkpoints else ():
        for path in sorted(glob.glob(str(INPUT / "**" / name), recursive=True)):
            ck = torch.load(path, map_location="cpu", weights_only=False)
            found[(int(ck["seed"]), name)] = path
            del ck
    for seed in seeds:
        d = reuse / f"seed_{seed}"
        d.mkdir(parents=True, exist_ok=True)
        for name in ("original.pt", "oracle.pt") if need_checkpoints else ():
            if (seed, name) not in found:
                sys.exit(f"checkpoint {name} for seed {seed} not found under /kaggle/input")
            if not DRY and not (d / name).exists():
                os.symlink(found[(seed, name)], d / name)
    print("checkpoints:", {k: v for k, v in sorted(found.items())}, flush=True)
    if reuse_name == "full_experiment":
        shutil.copy(find_one("full_experiment_final_results.csv"), reuse / "final_results.csv")

    # ---- 4. safety check: the client partition must be the one the checkpoints were trained on
    sys.path.insert(0, str(repo))
    from src.data.nih import load_nih_manifest
    from src.data.partition import partition_by_patient
    from src.data.synthetic import split_by_patient
    base = load_nih_manifest(nih / "Data_Entry_2017_v2020.csv")
    for seed in seeds:
        m = split_by_patient(base.copy(), 0.15, 0.15, seed)
        part = partition_by_patient(m[m.split == "train"], 5, 0.5, seed, scheme="dirichlet")
        got = [math.ceil(len(part["client_to_images"][c]) / 32) for c in range(5)]
        print(f"seed {seed}: client sizes (batches of 32) {got}", flush=True)
        if seed in EXPECTED_BATCHES and got != EXPECTED_BATCHES[seed]:
            sys.exit(f"seed {seed}: client sizes {got} differ from the original run "
                     f"{EXPECTED_BATCHES[seed]}; refusing to continue.")
    print("partition check passed for seeds", seeds, flush=True)
    if not DRY:
        try:
            import timm  # noqa: F401
        except ImportError:                                # needs the notebook's internet switch
            subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "timm"])
    global SETUP_DONE
    SETUP_DONE = True
    return repo


def main() -> int:
    seeds = [int(s) for s in os.environ.get("GA_SEEDS", "42,43,44").split(",")]
    if not DRY:
        start_deadlines()
    repo = setup(seeds)
    if DRY:
        print("dry run finished: bundle is complete and the partition matches")
        return 0
    # ---- 5. run
    out = WORK / "ga_baseline"
    env = dict(os.environ, GA_SEEDS=",".join(map(str, seeds)))
    cfg = repo / "configs" / "ga.yaml"
    cfg.write_text(cfg.read_text().replace("out_dir: experiments/ga_baseline",
                                           f"out_dir: {out.as_posix()}"))
    guard = Guard()
    res = guard.run("run_ga", [sys.executable, "scripts/run_ga.py"], cwd=repo, env=env)
    guard.done = True
    print(f"run_ga: {res}", flush=True)
    shutil.rmtree(repo / "data", ignore_errors=True)       # links only; keep the output small
    rc = res["exit_code"]
    print("GA SESSION " + ("OK" if rc == 0 else f"FAILED (exit {rc}; guard: {guard.reason})"),
          flush=True)
    return rc


if __name__ == "__main__":
    raise SystemExit(main())
