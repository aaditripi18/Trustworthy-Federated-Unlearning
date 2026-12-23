# Trustworthy Federated Unlearning

**Local dashboard only: `streamlit run demo/streamlit_app.py`** (nothing is hosted online)

Archived on Zenodo: https://doi.org/10.5281/zenodo.25560785

When a hospital leaves a federated learning consortium, its contribution has to be
removed from the shared model. Federated unlearning methods are judged on two
things: did accuracy survive, and can a membership-inference attack still find the
departed hospital's data. Neither checks *where the model looks*. A chest X-ray
model whose attention maps were part of its clinical validation can keep its
accuracy while its maps quietly move.

This project measures that, and proposes **Explanation-Preserving Unlearning
(EPU)**: fine-tuning on the remaining hospitals plus a term that keeps the
model's attention-rollout map close to the frozen pre-unlearning model,
`L = L_task + λ · L_exp`. It then asks the questions a reviewer would: is the
preservation caused by that term or by any pull toward the original model, does
it carry over to explanations EPU never optimizes, do the maps still point at the
finding a radiologist marked, and does it cost forgetting?

> Status: journal manuscript in preparation. DeiT-Small ViT on NIH ChestX-ray14,
> five patient-disjoint non-IID clients, client 0 forgotten. Five seeds (42–46) for
> every setting, both gradient-ascent variants and all anchor controls. One dataset,
> one backbone, one forgotten client.

<p align="center">
  <img src="paper/figures/fig_overview.png" alt="Block diagram: original model, unlearning with EPU, evaluation" width="860"/>
</p>

## Results

Every number below comes from the run outputs in `ec2_final_run/tfu/experiments/`,
pooled by [`paper/journal_data.py`](paper/journal_data.py); the paper and the local
dashboard read the same files. Explanations are compared on 1,000 test images,
forgetting is audited on the full image set (5,823–28,430 training images of the
forgotten client against every test image), and every recomputed quantity was
checked against the value logged by the runs (660 checks, no mismatch).

**EPU keeps the map it is trained on, and only that map.** Paired change relative
to the repair baseline (plain fine-tuning, or GA after gradient ascent), mean over
seeds 42–46 (seeds where it is positive, paired *t*-test; p_H: Holm-adjusted over
the ten setting-B models):

| Method | Rollout IoU | Chefer IoU | Grad-CAM IoU | Macro-AUROC | Membership audit AUC |
|---|---|---|---|---|---|
| EPU λ=1, mild setting A | **+0.102** (5/5, p < 0.001) | +0.006 | −0.003 | 0.000 | 0.000 |
| EPU λ=100, strong setting B | **+0.266** (5/5, p_H = 0.002) | +0.038 (5/5, p_H = 0.04) | −0.005 | −0.004 | +0.010 (p = 0.25) |
| L2-SP to the original weights, w=10⁻³ (B) | +0.040 | +0.071 | +0.110 | +0.010 | **+0.027** (5/5, p_H = 0.044) |
| Output distillation, w=10 (B) | +0.075 | **+0.274** (5/5, p < 0.001) | **+0.234** (5/5, p < 0.001) | +0.019 | **+0.059** (5/5, p = 0.02, p_H = 0.12) |
| EPU added to gradient ascent, repair A, vs. GA | **+0.111** (5/5, p < 0.001) | +0.019 | +0.021 | 0.000 | **+0.007** (4/5, p = 0.02) |
| EPU added to gradient ascent, repair B, vs. GA | **+0.263** (5/5, p < 0.001) | +0.036 | +0.008 | −0.001 | **+0.007** (5/5, p = 0.02) |

IoU: overlap of the salient regions with the original model's maps (1 = identical).
Audit: Oracle-calibrated, positive-findings membership attack; higher means more
of the forgotten client is still detectable.

| | Question | Answer |
|---|---|---|
| Q1 | Does EPU keep the attention-rollout maps? | **yes**: IoU 0.71 → 0.81 in the mild setting (5/5 seeds), 0.60 → 0.87 in the strong one, rising monotonically with λ |
| Q2 | Is that the explanation term, or would any anchor do? | **the term**: the strongest generic anchors gain at most +0.075 rollout IoU, against +0.121 to +0.266 for EPU |
| Q3 | Does it keep class-specific explanations (Chefer, Grad-CAM)? | **barely**: Chefer at most +0.038, Grad-CAM slightly negative; strong output distillation keeps them (+0.27, +0.23) |
| Q4 | Does it cost accuracy? | **no**, relative to plain fine-tuning; the strong setting costs about 1.7 macro-AUROC points for both |
| Q5 | Does it cost forgetting? | **not significantly after fine-tuning** (+0.010 at λ=100, p = 0.25); **a little after gradient ascent** (+0.007 AUC, p = 0.02, with both repairs) |
| Q6 | Does the preserved map still point at the radiologist's box? | **yes**: unlearning drops the rollout pointing accuracy from 0.372 to 0.327 (mild) and 0.290 (strong); EPU brings it back to 0.357 (λ=0.5) and 0.368 (λ=100) |
| Q7 | Is the preserved map still faithful to the model? | **yes**: the deletion test is unchanged or slightly better (+0.010 at λ=1, p = 0.04) |
| Q8 | Does EPU bring the maps closer to the retrained oracle? | **no**: −0.002 IoU (p = 0.79); the oracle's own maps overlap the original's with IoU 0.54, less than plain fine-tuning's |

<p align="center">
  <img src="paper/figures/fig_tradeoff.png" alt="Paired change relative to Plain for EPU, L2-SP and distillation" width="860"/>
</p>

What the numbers say:

- **Explanation preservation is a choice of explanation.** EPU preserves the
  displayed attention; distillation preserves the class-specific evidence and the
  accuracy. Neither preserves both.
- **The choice has a privacy cost.** Pulling a model's outputs or weights back
  toward one that saw the forgotten client keeps more of that client in all five
  seeds (L2-SP +0.027, significant after Holm correction; distillation +0.059,
  borderline). Constraining only the attention adds no significant trace after
  fine-tuning, and a small, consistent one after gradient ascent.
- **A clean membership attack is not proof of forgetting.** The plain loss attack
  scores about 0.53 on the original model already. The calibrated audit detects the
  forgotten client (AUC 0.622 ± 0.061) and fine-tuning only lowers it (to 0.59 in
  the mild and 0.54–0.55 in the strong setting), in every seed: forgetting is partial.
- **Preserving the validated explanation and matching the oracle are different
  goals.** A model retrained without the client attends differently from the
  original of its own accord, so both references are reported.
- **The mild setting is the useful one.** It keeps macro-AUROC
  (0.803 → 0.801) and is 5.2× faster than retraining for Plain and 3.9× for EPU
  (AWS seeds 42–44).

## Install

```
git clone https://github.com/aaditripi18/Trustworthy-Federated-Unlearning
cd Trustworthy-Federated-Unlearning
python -m venv .venv
.venv/Scripts/python -m pip install -r requirements.txt     # PyTorch, timm, scikit-learn
.venv/Scripts/python -m pytest                              # unit and integration tests
```

NIH ChestX-ray14 is not redistributed (about 42 GB, external licence); see
[docs/DATASET_NIH.md](docs/DATASET_NIH.md). The synthetic dataset in
`configs/data.yaml` runs the whole pipeline without it.

## How it relates to existing work

Federated unlearning methods such as FedEraser, distillation-based repair and
projected gradient ascent (Halimi et al.) are evaluated on accuracy and membership
inference. Explanation-based checks of unlearning ask whether the explanation of
the *forgotten* concept changed. Attention transfer and learning-without-forgetting
regularize a model toward a reference. What this project adds:

- **Explanation stability as a measured axis of unlearning**, against both the
  pre-unlearning model and a retrained oracle, with explainers the method never
  optimizes, radiologist boxes and a deletion test.
- **Controls for the obvious objection**: L2-SP and output distillation show the
  effect comes from the explanation term, and expose what each anchor keeps.
- **A membership audit that detects something**: the Oracle-calibrated attack
  with a same-finding control and patient-level bootstrap intervals.

## Use it

```
python scripts/run_final.py                 # Original, Oracle, Plain and EPU for seeds 42–44
SEED=45 SEED_STAGE=original python scripts/run_seed.py   # extra seeds, one stage at a time
python scripts/run_ga.py                    # gradient-ascent baseline (reuses the checkpoints)
python scripts/run_anchor.py                # L2-SP and output-distillation controls
python paper/compute_journal_analyses.py --images DIR --bbox BBox_List_2017.csv --models DIR
python paper/check_pooling.py               # audit of the pooled 5-seed results
python paper/make_journal_figs.py           # figures + plotted values in paper/figures/source_data/
```

Kaggle launchers for the GPU runs are in `scripts/kaggle_*.py`. Setting B and the
anchors for seeds 45–46 and gradient ascent with the setting-B repair (GB, seeds
42–46) were run on Kaggle with `setting_b_collaboration/scripts/` (`kaggle_setting_b.py`,
`kaggle_ga_b.py`); every returned session was checked by `verify_return.py`, and its
result tables are in `ec2_final_run/tfu/experiments/new_seeds_kaggle/returned/`.

## Local dashboard

`demo/streamlit_app.py` walks through the method and runs the real checkpoints on
a CPU: diagnosis with attention heatmaps, a before/after comparison on one
radiograph, and every result above, read from the same files as the paper. It is
meant to run on your own machine only: `.streamlit/config.toml` binds it to
`localhost` and hides Streamlit's Deploy button. See [demo/README.md](demo/README.md).

## Limitations

- **One dataset, one backbone, one forgotten client.** Five seeds for every
  setting give paired tests of limited power; the Original and the Oracle differ by
  only 0.001 macro-AUROC, so removing this client barely changes the model.
- **The audit is an auditor's tool.** The calibrated attacks need the retrained
  oracle, and no shadow-model attacks were run.
- **Boxes and deletion are not clinical correctness.** Eight boxed findings on a
  few hundred held-out images, and ChestX-ray14 labels are noisy.
- **No validation-based model selection** after unlearning; it might have avoided
  the strong setting's accuracy loss.
- **Two hardware platforms** (AWS and Kaggle T4), so cost is compared only within
  the AWS runs.

## Reproduce

Each run writes its configuration, seed, library versions and source revision next
to its results, and every checkpoint embeds its own config. Per-seed outputs are in
`ec2_final_run/tfu/experiments/` (`full_experiment`, `exp_a1`, `new_seeds_kaggle`);
checkpoints and images are not tracked. [`paper/journal_data.py`](paper/journal_data.py)
pools them, [`paper/make_journal_figs.py`](paper/make_journal_figs.py) and
[`paper/make_overview_fig.py`](paper/make_overview_fig.py) draw the figures, and
`paper/compute_journal_analyses.py` writes a self-check of every recomputed value
against the logged one.

```
configs/        YAML for data, model, federation, unlearning, explanation, evaluation
src/            data, model, FedAvg, unlearning (EPU, gradient ascent, anchors), rollout, metrics
scripts/        experiment drivers and Kaggle launchers
paper/          analyses, figure scripts and the pooled results behind the paper
demo/           local Streamlit dashboard
tests/          unit and integration tests
```

## Licence

MIT, see [LICENSE](LICENSE). It covers the code and results in this repository, not
the NIH ChestX-ray14 images, which are not redistributed and keep their own terms.
