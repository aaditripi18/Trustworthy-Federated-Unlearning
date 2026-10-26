# Results schema

One session returns one folder, `setting_b/seed_<s>_<preset>/`. Two sessions' folders
can be combined without ambiguity because every row carries the key **(seed, setting,
config)**, and every model file carries its own SHA-256 in the provenance record.

## Folder layout

```
seed_<s>_<preset>/
  provenance_seed<s>_<preset>.json          run provenance (REPRODUCIBILITY.md)
  sb_<tag>/                                 Plain/EPU job (tag A, X1a, X1b)
    setting_b_seed_<s>_<tag>.csv
    run_setting_b_<s>_<tag>.log
    settingB/seed_<s>/plain.pt              preset A only
    settingB/seed_<s>/epu_lambda<lam>.pt    e.g. epu_lambda100.pt
  anchor_<kind>_<weight>/                   one anchor job, e.g. anchor_l2_0.001
    anchor_<kind>_seed_<s>.csv
    run_anchor_<kind>_<s>.log
    settingB_anchor/seed_<s>/anchor_<kind>@<w>.pt
  journal/                                  compute_journal_analyses.py output
    sim_ loc_ del_ mia_ util_ checks_seed<s>.csv
    per_image_similarity_seed<s>.npz, maps_seed<s>.npz, logged.json, run.log
```

The file and folder names are those that `paper/compute_journal_analyses.py` already
recognises (`MODELS` list), so returned folders can be analysed again as they are.

## Result CSVs (`setting_b_seed_*.csv`, `anchor_*_seed_*.csv`)

* **One row per evaluated model**, including the seed's Original and Oracle as
  reference rows.
* **Columns, in order:** the columns of `exp_a1/final_results.csv` plus `setting`
  (checked by `verify_return.py`).

| Column | Meaning |
|---|---|
| `seed` | 45 or 46 |
| `method` | `original`, `oracle`, `finetune_retain` (Plain), `epu`, `anchor_l2`, `anchor_kd` |
| `lambda` | EPU λ; 0 or empty otherwise |
| `config` | Model identity: `finetune_retain`, `epu@100`, `anchor_l2@0.001`, `anchor_kd@10`, … |
| `setting` | `B` (also written on the Original/Oracle rows; the analyses treat those as `-`) |
| `macro_auc`, `micro_auc`, `mAP`, `macro_f1`, `micro_f1`, `precision`, `recall` | Utility on the full test split, threshold 0.5 |
| `forget_loss`, `mia_auc` | Mean loss on client 0's images; loss-threshold attack AUC (client 0 vs test) |
| `pred_dist_to_oracle` | Prediction distance to the Oracle on the probe set |
| `expl_{cos,pearson,iou,mse}_to_oracle` | Rollout map agreement with the Oracle, first 96 test images (oracle fidelity) |
| `expl_{cos,pearson,iou,mse}_to_original` | Rollout map agreement with the Original, first 96 test images (stability) |
| `wall_time_s`, `rounds`, `speedup_vs_oracle` | Training time on that platform (not comparable across platforms); rounds (5 for setting B) |

## Journal CSVs

These have the same columns as `new_seeds_kaggle/analysis2/journal/` [verified].

* `sim`: `seed, setting, config, explainer, n_probe` and similarity to the Original and
  to the Oracle.
  * Explainers: `rollout`, `chefer`, `gradcam`.
  * Probe sets: 1,000 images, plus 96-image (`*96*`) columns.
* `loc`: `seed, setting, config, explainer, finding, n_boxes, pointing, energy,
  uniform_energy`.
* `del`: `seed, setting, config, explainer, n, deletion_auc, random_auc, curve`.
* `mia`: membership audit on the full image set. Columns:
  * counts: `n_members`, `n_nonmembers`, and patient counts;
  * attacks: `loss_*`, `calibrated_*`, `positive_*`, `within_finding_auc`;
  * contrasts: `pos_minus_original*`, `pos_minus_plain*`, `tpr_minus_plain*`;
  * uncertainty: each attack has `_lo` / `_hi` 95% patient-bootstrap bounds (1,000
    resamples).
* `util`: `macro_auc, mAP, loss_mia_auc` recomputed, with the logged values.
* `checks`: `quantity, logged, recomputed, ok`. Every row must be `ok`.

For X1/X2 sessions, `pos_minus_plain` uses Plain of preset A. It is analysed again in the
same run from its verified checkpoint.

## Provenance JSON (one per session)

* `seeds`
* Environment: `python`, `platform`, `packages`, `cuda`, `hostname`, `timestamp_utc`
* Code: `bundle_sha256`, `bundle_git_commit`, `bundle_git_dirty`
* Times: `session_start_utc`, `session_end_utc`
* Inputs: `input_checkpoints` (`{original, oracle}` → `{path, sha256}`),
  `plain_from_preset_A`, `original_oracle_timing_source`
* `jobs`: a list of `{job, script, gpu, gpu_name, env, start_utc, end_utc, hours,
  exit_code}`. The analysis entry also has `keep`, `self_checks` and
  `self_check_mismatches`.
* `output_checkpoints`: `{relative path → sha256}`

## Pooling rules (for the later paper update; not done yet)

1. Returned folders are stored under a new directory, for example
   `ec2_final_run/tfu/experiments/setting_b_kaggle/`. Nothing under `exp_a1/`,
   `new_seeds_kaggle/` or `paper/` is overwritten.
2. A model is identified by (seed, setting, config), and its checkpoint by SHA-256. If
   two rows share a key and come from different checkpoints (a rerun), both are kept.
   The one named in the run log as returned is used, and the other is reported.
3. **Original/Oracle rows for seeds 45/46 now come from two analyses:**
   `analysis2/journal/` (October 2026) and the new sessions. They use the same
   checkpoints (verified by hash) and the same code.
   * They must agree within the self-check tolerances (cosine 2e-4, IoU 3e-3, AUC 2e-4)
     or within bootstrap noise for the audit.
   * The analysis2 rows remain the reference, and disagreements are reported.
   * `paper/journal_data.py` currently de-duplicates with `keep="last"`. That rule must
     be made explicit before pooling.
4. Setting B then has seeds 42–46, setting A has 42–46, and the anchors have 42–46 for the
   weights run. Every table states its seed count. The 3-seed values are kept in the
   record of the revision.
5. Paired contrasts (method minus Plain) are computed only within a seed and setting.
   Runs from different platforms or bundles are never compared across seeds as if they
   were paired.

## GA in setting B (`kaggle_ga_b.py`)

One session returns `ga_b/seed_<s>[_<s2>]/`:

```
seed_<s>[_<s2>]/
  provenance_ga_b_seed_<s>[_<s2>].json
  seed_<s>/                                 one per seed of the session
    ga_results.csv                          run_ga.py: Original, Oracle, ga_only, ga, ga_epu@100
    run.log, reproducibility.json, partial/
    setting_B/seed_<s>/ga_only.pt, ga.pt, ga_epu@100.pt
    journal/                                compute_journal_analyses.py, setting "GB"
```

`ga_results.csv` has the columns of the result CSVs above; GA rows have `method` `pga`,
`setting` `B`, `rounds` 0 (`ga_only`) or 5. Key: (seed, setting, config).
