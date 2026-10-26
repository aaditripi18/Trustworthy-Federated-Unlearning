# What is recorded, and how

## Recorded automatically

Each session writes `provenance_seed<s>_<preset>.json` in its output folder.

| Item | Field | Source |
|---|---|---|
| Code version | `bundle_sha256`, `bundle_git_commit`, `bundle_git_dirty` | `BUNDLE_MANIFEST.json`. The SHA-256 of every file is verified at the start of the session |
| Configuration and seed | `seeds`; per job `env` (`SB_LAMBDAS`, `SB_PLAIN`, `ANCHOR`, `ANCHOR_WEIGHTS`) | Launcher presets. Rounds 5 and step 1e-4 are fixed in `run_setting_b.py` and `run_anchor.py`. Each checkpoint embeds its full config |
| Dataset version and split | Label-file hash (in the manifest); client sizes printed in the log | Checked before training (DATA_REQUIREMENTS.md) |
| Input checkpoints | `input_checkpoints`: path and SHA-256 of Original/Oracle; `plain_from_preset_A` for X1/X2 | Verified against `checksums/` and against A's provenance |
| Output checkpoints | `output_checkpoints`: SHA-256 of every `.pt` produced | Computed at the end of the session |
| Hardware and software | `python`, `platform`, `packages`, `cuda`, `hostname`; per job `gpu_name` | `src/utils/repro.capture_environment` |
| Start and end times | `session_start_utc`, `session_end_utc`; per job `start_utc`, `end_utc`, `hours` | Launcher |
| Exit status | per job `exit_code`; for the analyses also `self_checks` and `self_check_mismatches` | Launcher |
| Logs | `<job>/run_setting_b_<s>_<tag>.log`, `<job>/run_anchor_<kind>_<s>.log`, `journal/run.log`, and the notebook log | Each script |

Per model, the result CSVs also record `wall_time_s` (training only) and `rounds`. The
checkpoints store `seed`, the model name and the full configuration.

## Recorded by the person who runs the session

Send these with the results:

1. Kaggle kernel name and version number (shown on the kernel page).
2. Accelerator as shown by Kaggle (expected: GPU T4 x2).
3. GPU quota remaining before and after the session, from the account settings page.
   This is the only way to learn how Kaggle charges a two-GPU session.
4. Any rerun: why, and which version is the one returned. Failed versions are reported,
   not hidden.
5. Anything unusual in the log: warnings, out-of-memory errors, restarts.

## Self-checks

The analyses recompute, for every new model:
* rollout similarity on the first 96 test images;
* macro-AUROC;
* the loss-attack AUC.

Each is compared with the value the training run logged. The tolerances are those of
`paper/compute_journal_analyses.py`: cosine 2e-4, IoU 3e-3, AUC 2e-4. A mismatch means
the model evaluated is not the model logged, or the evaluation changed. It must be
reported, never "fixed". The session keeps its outputs but then ends with
`SETTING B SESSION FAILED (exit 2)`, so the kernel status shows the problem.

The CPU smoke tests run while preparing this package ([VALIDATION.md](VALIDATION.md)) show
mismatches by construction. They train on a 120-patient subset whose split differs from
the analysis split. Whether real runs reproduce their logged values can only be checked
on Kaggle.

## Known log artefacts (not errors)

* **EPU and anchor rounds log `lr=2.00e-04`.** Their step size is 1e-4: each run's
  `Unlearn[...] ... ft_lr=1.0e-04` line shows it, for every run of seeds 42–44 too. The
  round line prints the federated default whenever a method sets its own step size
  (`src/federated/server.py`), which is what EPU and the anchors do.
* **`pin_memory` warnings** appear when no GPU is present (local smoke tests only).
* **`wall_time_s` of Original/Oracle** comes from the timing files of their own training.
  It is NaN if those files are missing; training and metrics are unaffected.

## Reruns and changes

* A failed session is rerun with the same kernel and inputs. Reruns get their own
  output, and the provenance shows the new times and hashes.
* No setting, seed, model or code may change between sessions without a new bundle
  (new `bundle_sha256`). The change must be recorded in EXPERIMENT_PLAN.md and in the
  paper.
* Existing results under `ec2_final_run/` are never modified. Returned folders are stored
  under a new directory, for example
  `ec2_final_run/tfu/experiments/setting_b_kaggle/seed_46_A/`.

## Recorded change: bundle 09baa159 → b83b57ec (2026-10-21)

Local image copy before training, speed guard, session/setup deadlines and pilot mode.
Reason, measurements and scope: EXPERIMENT_PLAN.md §7 item 5. The failed sessions on the old
bundle (seed45_A v1, seed46_A v1) are reported as failed and not used.

Later on 2026-10-21: bundle `1dabc275…` added the setup/session deadlines, the GA-B launcher
and the main run's timing CSV; the final bundle **`3f94b7de8784b02f…`** added the GA-B
journal analyses (`compute_journal_analyses.py`: setting `GB`). Pilots and dry runs:
VALIDATION.md checks 14–23. GA-B sessions write `provenance_ga_b_seed_<s>[_<s2>].json` with
the same fields as the setting-B record (seeds, bundle, inputs per seed, jobs with exit codes,
seconds per batch and self-checks, output checkpoint hashes).
