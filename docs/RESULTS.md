# Results, evaluation and discussion

Every number in this document comes from a committed file; the file is named next to each table.
Values are mean ± standard deviation over three training seeds unless stated otherwise.

## 1. Evaluation methodology

**Data split.** PAD-UFES-20 (2,298 images, 1,373 patients, 1,641 lesions) is split once, by patient and
lesion together: union-find over both ids gives 1,132 groups, `StratifiedGroupKFold` (20 folds, seed
42) assigns whole groups, and 14/3/3 folds form train/validation/test (1,589 / 364 / 345 images).
Zero patient and lesion overlap is asserted whenever the split is created or loaded
(`splits/split_seed42.csv`, `src/mamg/data.py`). Per-image splits are not used: the dataset holds
several photos per lesion and 15 byte-identical image pairs, so a per-image split would let the
same lesion appear in training and test.

**Models.** Four models share one EfficientNet-B0 image encoder, one training recipe (class-weighted
focal loss, minority oversampling, modality dropout for the three metadata models, AdamW, cosine
schedule, early stopping on validation macro-F1) and one split:

| Model | How the questionnaire enters |
|---|---|
| Image only | not used |
| Late fusion | metadata embedding (with missing indicators) concatenated with the image vector |
| Imputation | as late fusion, but missing values replaced by the training mode or mean and no missing indicators |
| MAMG (gated) | metadata embedding queries the 49 image tokens by cross-attention; a sigmoid gate scales that output before it is added to the image vector |

**Metrics.** Macro-F1 (headline; every class weighs the same), per-class recall, balanced accuracy and
malignant sensitivity (share of BCC/MEL/SCC images predicted as any malignant class). Plain accuracy
is not reported: with 845 BCC and 52 MEL images it rewards ignoring rare classes.

**Missing-data sweep.** At inference, 0, 10, 30 or 50% of each patient's *recorded* answers are hidden
(5 random masks per rate, fixed per image), using the same masking code as training-time dropout.
Every metric is reported on all patients and on the 1,494 patients with a complete questionnaire.
The complete-questionnaire subset is the main setting, because in this dataset all 804 records with
a blank questionnaire block are benign (`results/missingness_by_class.csv`), so missingness itself
predicts the label on the full set.

**Statistics.** 95% confidence intervals use a patient-clustered bootstrap (1,000 resamples of
patients, not images). Model comparisons are paired: two models trained with the same seed are scored
on the same images and masks, and the difference is bootstrapped (`src/mamg/compare.py`). Two kinds of
difference are tested: the level at one masking rate, and the *drop reduction*, i.e. how much less one
model loses from 0% to a given rate. Each patient is resampled with both conditions, so they act as
their own control.

**One-time test.** The test split was evaluated once, on 6 Nov 2026, on all 18 checkpoints named in
advance (four models x three seeds, plus the two ablation models x three seeds); nothing was chosen
from test results. `results/final_test_lock.csv` records each checkpoint's SHA-256 and makes a second
evaluation impossible.

**Explainability.** Grad-CAM++ maps on 100 fixed validation images, scored by deletion (remove the most
salient pixels first) and insertion (reveal them first, starting from a blurred copy) in 20 steps,
each compared with a random pixel order on the same image. The gain is the advantage of the
Grad-CAM++ order over the random order; positive means the map is more faithful than chance.

## 2. Results

### 2.1 Accuracy with the full questionnaire

Test set (`results/paper/results_test.csv`)

| Model | Macro-F1, all | Macro-F1, complete | Balanced accuracy, all | Malignant sensitivity |
|---|---|---|---|---|
| Image only | 0.586 ± 0.028 | 0.503 ± 0.041 | 0.580 ± 0.023 | 0.784 ± 0.032 |
| Late fusion | 0.639 ± 0.013 | 0.545 ± 0.033 | 0.632 ± 0.027 | 0.850 ± 0.026 |
| Imputation | 0.653 ± 0.013 | 0.554 ± 0.012 | 0.662 ± 0.008 | 0.846 ± 0.029 |
| MAMG (gated) | 0.623 ± 0.053 | 0.545 ± 0.046 | 0.624 ± 0.049 | 0.863 ± 0.022 |

Validation set (`results/paper/results_val.csv`)

| Model | Macro-F1, all | Macro-F1, complete | Balanced accuracy, all | Malignant sensitivity |
|---|---|---|---|---|
| Image only | 0.636 ± 0.033 | 0.512 ± 0.034 | 0.625 ± 0.040 | 0.831 ± 0.022 |
| Late fusion | 0.727 ± 0.010 | 0.612 ± 0.021 | 0.709 ± 0.009 | 0.950 ± 0.020 |
| Imputation | 0.715 ± 0.009 | 0.598 ± 0.013 | 0.718 ± 0.014 | 0.928 ± 0.024 |
| MAMG (gated) | 0.683 ± 0.005 | 0.551 ± 0.014 | 0.665 ± 0.006 | 0.937 ± 0.012 |

Per-class recall on the test set at 0% hidden (`results/paper/per_class_test.csv`):

| Model | ACK | BCC | MEL (7 images) | NEV | SCC | SEK |
|---|---|---|---|---|---|---|
| Image only | 0.71 | 0.75 | 0.43 | 0.68 | 0.22 | 0.69 |
| Late fusion | 0.75 | 0.84 | 0.52 | 0.77 | 0.21 | 0.72 |
| Imputation | 0.71 | 0.74 | 0.76 | 0.88 | 0.32 | 0.57 |
| MAMG (gated) | 0.71 | 0.78 | 0.52 | 0.77 | 0.33 | 0.63 |

### 2.2 Behaviour with missing answers

Fall in macro-F1 from 0% to 50% hidden answers (smaller is better; `results/paper/drop_*.csv`):

| Model | Test, all | Test, complete | Validation, all | Validation, complete |
|---|---|---|---|---|
| Late fusion | 0.033 ± 0.013 | 0.018 ± 0.004 | 0.071 ± 0.024 | 0.074 ± 0.033 |
| Imputation | 0.029 ± 0.014 | 0.039 ± 0.017 | 0.064 ± 0.011 | 0.073 ± 0.007 |
| MAMG (gated) | 0.015 ± 0.016 | 0.012 ± 0.015 | 0.030 ± 0.032 | 0.028 ± 0.033 |

At 50% hidden on complete questionnaires (test), MAMG reaches 0.534 macro-F1, late fusion 0.527 and
imputation 0.516. Malignant sensitivity on test goes from 0.863 to 0.855 for MAMG, 0.850 to 0.826
for late fusion and 0.846 to 0.794 for imputation.

Paired drop-reduction tests per seed (`results/compare/`, 95% patient-clustered CI):

| Split | MAMG degrades less (CI above 0) | Baseline degrades less (CI below 0) |
|---|---|---|
| Validation | seeds 2 and 3 vs imputation; seed 3 vs late fusion (both subsets); seed 2 vs late fusion at 50% (all) | none |
| Test | seed 1 vs late fusion at 30% and 50% (all) | seed 2 vs imputation at 30% (all) |

### 2.3 What the gate learned

On complete questionnaires the mean gate value *rises* as answers are hidden, in 3 of 3 seeds on both
splits (test: 0.490 → 0.507, 0.531 → 0.546, 0.411 → 0.465). The gate receives the fraction of missing
fields as an input, and in training a high missing fraction meant "blank questionnaire, therefore
benign". Retrained on complete-questionnaire patients only (the ablation, hash `feff02f0`), the gate
*falls* as answers are hidden in 2 of 3 seeds on both splits (test: 0.565 → 0.514, 0.524 → 0.471;
seed 2 flat). The ablation models are not more accurate (test macro-F1 on complete questionnaires
0.477 ± 0.101), so the ablation explains the gate's behaviour rather than giving a better model
(`results/paper/results_*.csv`, `figures/fig_gate_*.png`).

### 2.4 Explainability

Faithfulness gain over a random pixel order, validation, mean of each image's gain over the three seeds
with a patient-clustered 95% CI (`results/paper/xai_gain_ci.csv`):

| Model | Insertion gain, 0% hidden | Insertion gain, 50% hidden | Deletion gain, 0% hidden |
|---|---|---|---|
| Image only | +0.026 [+0.003, +0.050] | +0.026 [+0.003, +0.050] | -0.036 [-0.050, -0.022] |
| Late fusion | -0.016 [-0.040, +0.008] | -0.013 [-0.039, +0.015] | -0.073 [-0.090, -0.055] |
| Imputation | -0.039 [-0.067, -0.009] | -0.047 [-0.075, -0.015] | -0.025 [-0.041, -0.009] |
| MAMG (gated) | +0.091 [+0.058, +0.125] | +0.066 [+0.036, +0.099] | -0.034 [-0.049, -0.019] |

MAMG's maps are the only ones clearly more faithful than chance in the insertion test, at 0% and at
50% hidden answers. In the deletion test every model scores below the random order. Deletion paints
large connected regions in the mean colour, producing images unlike any seen in training, so the
deletion curve partly measures the network's reaction to that artefact rather than the map's quality
(Hooker et al., 2019). The overlays (`figures/fig_gradcam_examples.png`) sit on the lesion and ignore
the pen circles some clinicians drew around lesions.

### 2.5 Cost

`results/efficiency.csv`, one CPU thread, batch 1, 224 x 224 input, median of 30 timed runs:

| Model | Parameters | GMACs | Latency (ms) |
|---|---|---|---|
| Image only | 4,337,026 | 0.414 | 29.0 |
| Late fusion | 4,509,546 | 0.414 | 29.6 |
| Imputation | 4,508,778 | 0.414 | 31.0 |
| MAMG (gated) | 4,771,436 | 0.421 | 29.8 |

## 3. Comparison with existing approaches

Published PAD-UFES-20 results are not directly comparable with ours: they differ in backbone, image
size, metadata fields, metric and, most importantly, in how the data was split.

| Work | Setting | Reported result on PAD-UFES-20 |
|---|---|---|
| MetaBlock (Pacheco and Krohling, 2021, IEEE JBHI, doi:10.1109/JBHI.2021.3062002) | attention-style metadata block, several CNN backbones | improves every backbone over image-only and over concatenation in most settings |
| MetaBlock-SE (Bouzon et al., 2025, IEEE JBHI, doi:10.1109/JBHI.2025.3612837) | MetaBlock with sentence embeddings for missing metadata, ResNet-50 | balanced accuracy up to 70.2 ± 2.8 |
| Studies reporting plain accuracy of 91-98% (e.g. doi:10.1016/j.eswa.2023.120719, doi:10.1109/JBHI.2023.3279096, doi:10.7717/peerj-cs.1884) | various | accuracy, no patient-level split described in the abstract |
| This project | EfficientNet-B0 at 224 px, patient- and lesion-grouped split, one-time test | balanced accuracy: validation 0.665-0.718, test 0.624-0.662 for the three fusion models |

Our balanced accuracy is in the range MetaBlock-SE reports, on a stricter protocol (grouped split,
untouched test set, three seeds). Accuracies above 90% on this dataset should be read with care: the
dataset has several images per lesion and per patient, and without patient grouping near-identical
images can fall on both sides of a split. We therefore compare models only against our own
baselines, trained identically on the same split.

## 4. Discussion

- **The questionnaire helps.** All three fusion models beat the image-only model on both splits, by
  4-7 macro-F1 points on test.
- **MAMG trades clean accuracy for stability.** With all answers available it is the least accurate of
  the three fusion models on both splits (on test it ties late fusion on complete questionnaires,
  0.545). As answers are hidden it
  loses the least, on both splits and on average over seeds. The per-seed paired tests confirm the
  smaller drop only for individual seeds, and not for the same seeds on both splits: with three seeds
  and about 350 images per set, the training seed matters about as much as the architecture. This is
  reported as a consistent tendency, not a significant difference.
- **The gate partly learned a shortcut.** Because missingness predicts "benign" in this dataset, the
  gate uses the missing fraction in the opposite way to its design. Removing the shortcut rows from
  training restores the intended direction in 2 of 3 seeds. Hiding the missing fraction from the gate
  is not enough on its own (section 5): the questionnaire embedding still carries the missing pattern.
  Real deployments, where missingness is not tied to the diagnosis, need training data with that
  property.
- **SCC is the weakest class for every model** (test recall 0.21-0.33). Most missed SCC images are
  predicted as basal cell carcinoma (64-73% of the misses for the three fusion models on test, 48% for
  image-only; `results/eval/*_test_predictions.csv` at 0% hidden), and most of the rest as actinic
  keratosis. An SCC predicted as BCC is still flagged as malignant, which is why malignant sensitivity
  stays above 0.84 for the fusion models despite the low SCC recall. MEL has
  only 6-7 images per evaluation split, so its recall is not interpreted.
- **Explanations.** MAMG's Grad-CAM++ maps are the most faithful in the insertion test, including when
  half of the answers are hidden, which supports the synopsis aim that the decision process remains
  inspectable when information is missing.

## 5. Gate without the missing-fraction input

Follow-up asked by the guide: does the gate behave as designed if it cannot see the fraction of missing
fields? The gate becomes g = sigmoid(w·q + b), everything else unchanged (`--set
model.gate_missing_ratio=false`, hash `4bf019d2`, seeds 1-3). This variant was added after the one-time
test, so it is evaluated on **validation only** and is exploratory: the test split was used once for the
18 pre-registered checkpoints and is not reused to judge a model designed afterwards.

Validation, mean ± std over three seeds (`results/paper/results_val.csv`, `drop_val.csv`, grid
`no_ratio`; per-seed values in `results/eval/gated_s*_4bf019d2_val_summary.csv`):

| Gated model | Macro-F1, all | Macro-F1, complete | Drop 0→50%, all | Drop 0→50%, complete | Gate on complete rows, 0% → 50% |
|---|---|---|---|---|---|
| Gate sees the missing fraction (main) | 0.683 ± 0.005 | 0.551 ± 0.014 | 0.030 ± 0.032 | 0.028 ± 0.033 | 0.472 → 0.504 |
| Gate without the missing fraction | 0.679 ± 0.022 | 0.575 ± 0.039 | 0.014 ± 0.014 | 0.011 ± 0.014 | 0.459 → 0.473 |

For reference, late fusion's drop on validation is 0.071 ± 0.024 (all) and 0.074 ± 0.033 (complete).

- **The gate still rises on complete questionnaires**, in 3 of 3 seeds (0.450 → 0.479, 0.437 → 0.445,
  0.489 → 0.493), by about half as much as the main model (+0.014 against +0.032 on average). Removing
  the missing fraction does not hide missingness from the gate: the questionnaire embedding q is built
  from the reserved "not recorded" indices and the missing flags, so it still tells the gate how much
  is missing, and the shortcut is still available through q. On all patients the variant's gate falls as
  answers are hidden (0.587 → 0.541), while the main model's stays flat (0.544 → 0.541).
- **Accuracy with all answers is unchanged** within seed variation (all patients 0.679 against 0.683),
  and the average drop is smaller and less seed-dependent. Malignant sensitivity on all patients goes
  from 0.936 to 0.904 (main model 0.937 to 0.897).
- **Paired tests** (`results/compare/gated_s*_4bf019d2_vs_*_val.csv`): against the main gated model with
  the same seed, no clear difference at any rate on either subset. Against late fusion, the variant
  degrades less at 50% hidden with a CI above 0 in all three seeds (seed 1 complete +0.084
  [+0.006, +0.147]; seed 2 all +0.040 [+0.010, +0.089]; seed 3 all +0.068 [+0.014, +0.117] and complete
  +0.079 [+0.003, +0.152]), against two of three seeds for the main model; with all answers, seed 3 is
  less accurate than late fusion (-0.071 [-0.182, -0.005], all patients).

Reading: dropping the missing fraction from the gate costs nothing and may make the model slightly more
stable, but it does not make the gate close as answers go missing; the shortcut comes from the data and
reaches the gate through the questionnaire embedding as well. Making the gate behave as designed needs
training data in which missingness is not tied to the diagnosis (as in the complete-rows ablation) or an
explicit training signal for the gate. Confirming any advantage of this variant would need data that has
not been used yet.

## 6. Objectives and expected outcomes

| Synopsis item | Outcome |
|---|---|
| OB1 model combining image and incomplete questionnaire | met (`src/mamg/models.py`; gate-zero property tested) |
| OB2 train and compare against baselines | met: 4 models x 3 seeds, one split, one recipe |
| OB3 reliability with missing information | met: 0/10/30/50% sweeps, both subsets, both splits, paired tests |
| OB4 transparent decisions | met: Grad-CAM++ deletion/insertion AUC with a random baseline and bootstrap CIs, overlays at 0% and 50% |
| Expected: "significantly smaller degradation than late fusion" | partly: smaller on average on both splits; paired significance only for individual seeds |
| Expected: functional with an entirely empty questionnaire | met: every model accepts an empty questionnaire (demo app, `app/`) |
| Expected: efficiency suitable for low-resource deployment | measured: 4.77 M parameters, 0.421 GMACs, about 30 ms per image on one CPU thread |

## 7. Limitations

One public dataset from one region; a single patient-level split (seed 42); three training seeds;
very few melanoma images; questionnaire missingness that is tied to the diagnosis; and Grad-CAM++
faithfulness measured on 100 validation images. None of the models is a medical device.
