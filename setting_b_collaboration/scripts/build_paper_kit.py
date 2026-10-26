"""Assemble the paper kit for the collaborator (run locally by the project owner).

    python setting_b_collaboration/scripts/build_paper_kit.py

writes setting_b_collaboration/build/paper_kit/, a copy of exactly what the journal paper is
built from, laid out like the repository so the scripts run unchanged:
  paper/      build_journal.py, ieee_docx.py, journal_data.py, the figure scripts, the
              current manuscript (.docx/.pdf), the figures and the CSVs the paper reads
  ec2_final_run/tfu/experiments/...   every existing result file journal_data.py reads
              (found by tracing its file reads; no checkpoints, no images)
  KIT_MANIFEST.json   SHA-256 of every file
The result files are copies: the originals in the project are never touched.
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

PKG = Path(__file__).resolve().parents[1]
ROOT = PKG.parent
PAPER_FILES = ["build_journal.py", "ieee_docx.py", "journal_data.py", "make_journal_figs.py",
               "make_overview_fig.py", "to_pdf_journal.ps1", "ga_results.csv",
               "setting_a_stability.csv", "forgetting_attacks.csv",
               "EPU_IEEE_Paper_Journal.docx", "EPU_IEEE_Paper_Journal.pdf"]


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 22), b""):
            h.update(chunk)
    return h.hexdigest()


def traced_inputs() -> list[Path]:
    """Files under the project that importing paper/journal_data.py opens."""
    code = ("import sys,os\nseen=set()\n"
            "def h(e,a):\n"
            "    if e=='open' and isinstance(a[0],(str,bytes,os.PathLike)): seen.add(os.path.abspath(os.fsdecode(a[0])))\n"
            "sys.addaudithook(h)\nimport journal_data\nprint('\\n'.join(sorted(seen)))\n")
    out = subprocess.check_output([sys.executable, "-c", code], cwd=ROOT / "paper", text=True)
    root = str(ROOT.resolve())
    files = [Path(p) for p in out.splitlines() if p.startswith(root) and ".venv" not in p
             and "__pycache__" not in p and Path(p).is_file()]
    return [p for p in files if "ec2_final_run" in p.parts]


def main() -> int:
    kit = PKG / "build" / "paper_kit"
    if kit.exists():
        shutil.rmtree(kit)
    (kit / "paper").mkdir(parents=True)
    for name in PAPER_FILES:
        shutil.copy2(ROOT / "paper" / name, kit / "paper" / name)
    shutil.copytree(ROOT / "paper" / "figures", kit / "paper" / "figures")
    results = traced_inputs()
    for p in results:
        dst = kit / p.relative_to(ROOT)
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(p, dst)
    files = {p.relative_to(kit).as_posix(): sha256(p) for p in sorted(kit.rglob("*")) if p.is_file()}
    (kit / "KIT_MANIFEST.json").write_text(json.dumps(
        {"built_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
         "files": files}, indent=1))
    size = sum(os.path.getsize(kit / f) for f in files) / 1e6
    print(f"paper kit: {len(files)} files ({len(results)} result files), {size:.1f} MB -> {kit}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
