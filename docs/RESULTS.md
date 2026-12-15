# Results, evaluation and discussion

[Results index](../results/README.md) · [Experiment provenance](PROVENANCE.md)

Study tables report means and sample standard deviations over three training seeds unless otherwise indicated. Scores count images. We group by patient when splitting and resampling.

## 1. Evaluation methodology

**Data split.** The 2,298 images cover 1,373 patient IDs and 1,641 distinct lesion IDs.
Some lesion IDs recur across patients. Union-find over both IDs yields 1,132 groups.
StratifiedGroupKFold (20 folds, seed 42) assigns whole groups. The [split](../splits/split_seed42.csv)
uses 14/3/3 folds. Neither patient nor lesion IDs cross splits.

| Split | Images | Patients | Near-complete images | Patients in this subset |
|---|---:|---:|---:|---:|
| Train | 1,589 | 960 | 1,023 | 557 |
| Validation | 364 | 214 | 228 | 119 |
| Test | 345 | 199 | 243 | 118 |
| Total | 2,298 | 1,373 | 1,494 | 794 |

**Near-complete** means at most two unrecorded fields before any additional masking
(`complete_metadata`). Of 1,494 such images, 1,474 have all answers, eight lack one
and 12 lack two. All remaining 804 lack a thirteen-field block and have eight fields recorded.
Their labels are ACK (447), SEK (188) or NEV (169). This pattern predicts membership outside
the BCC/MEL/SCC group on this dataset. We use the near-complete subset for the main
robustness analysis and also report all images. See [missingness by class](../results/missingness_by_class.csv).

**Models.** Each model trains its own EfficientNet-B0 encoder using the same architecture, recipe (class-weighted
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

**Gate interpretation.** Forcing the multiplier to zero leaves the same network's global image vector
and classification head. The [equality test](../tests/test_gate_zero.py) uses identical encoder and
head weights. An empty form still passes through the learned gate. The independently trained
image-only model can give a different prediction.

**Missing-data sweep.** The 0% condition uses the original records once. For each of 10%, 30% and
50% we use five deterministic mask seeds per image, shared across models. We hide the requested
fraction of observed fields, rounded to the nearest whole field with halves rounded up. For example,
50% hides 11 of 21 recorded answers. An explicit unknown answer counts as recorded.

**Statistics.** [Score tables](../src/mamg/stats.py) average each metric across masks within each
training seed, then report the mean and standard deviation across the three training seeds.
The [paired comparisons](../src/mamg/compare.py) instead pool predictions across masks at each
rate within a training seed. Macro-F1 is nonlinear, so their point estimates can differ slightly.
For near-complete test images at 50%, the average paired drop advantage over late fusion is
0.00680, compared with 0.00662 from the unrounded table means.

We compare training runs with matching seeds, images and masks. The paired bootstrap draws
patients with replacement 1,000 times. Each sampled patient contributes all their images and
masks in both conditions. The 95% intervals apply to individual seed comparisons. They measure
differences in level or in the drop from 0% masking. A positive drop reduction favours MAMG.

**Final evaluation.** The ledger records one test evaluation on 6 November 2026 for each
of 12 main and six ablation checkpoints. The command checks both the name and SHA-256
against the local lock. See [provenance and limitations](PROVENANCE.md) for the timing of the
public records, missing revisions and scope of this check.

**Explainability.** On 100 fixed validation images with mask seed 0, Grad-CAM++ targets the
predicted class for each condition. The target may change across conditions. Over 20 steps,
deletion removes high-saliency pixels first and insertion reveals them starting from a blurred
copy. Each gain measures improvement over a random ordering on the same image.

## 2. Results

### 2.1 Scores at 0% additional masking

Test set (`results/paper/results_test.csv`)

| Model | Macro-F1, all | Macro-F1, near-complete | Balanced accuracy, all | Malignant sensitivity |
|---|---|---|---|---|
| Image only | 0.586 ± 0.028 | 0.503 ± 0.041 | 0.580 ± 0.023 | 0.784 ± 0.032 |
| Late fusion | 0.639 ± 0.013 | 0.545 ± 0.033 | 0.632 ± 0.027 | 0.850 ± 0.026 |
| Imputation | 0.653 ± 0.013 | 0.554 ± 0.012 | 0.662 ± 0.008 | 0.846 ± 0.029 |
| MAMG (gated) | 0.623 ± 0.053 | 0.545 ± 0.046 | 0.624 ± 0.049 | 0.863 ± 0.022 |

Validation set (`results/paper/results_val.csv`)

| Model | Macro-F1, all | Macro-F1, near-complete | Balanced accuracy, all | Malignant sensitivity |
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

| Model | Test, all | Test, near-complete | Validation, all | Validation, near-complete |
|---|---|---|---|---|
| Late fusion | 0.033 ± 0.013 | 0.018 ± 0.004 | 0.071 ± 0.024 | 0.074 ± 0.033 |
| Imputation | 0.029 ± 0.014 | 0.039 ± 0.017 | 0.064 ± 0.011 | 0.073 ± 0.007 |
| MAMG (gated) | 0.015 ± 0.016 | 0.012 ± 0.015 | 0.030 ± 0.032 | 0.028 ± 0.033 |

At 50% hidden on near-complete images (test), MAMG reaches 0.534 macro-F1, late fusion 0.527 and
imputation 0.516. Malignant sensitivity on test goes from 0.863 to 0.855 for MAMG, 0.850 to 0.826
for late fusion and 0.846 to 0.794 for imputation.

Across all test images, imputation leads at both 0% (0.653) and 50% (0.623).
At 50% on near-complete test images, all six paired drop-reduction intervals for MAMG
against late fusion and imputation include zero. The smaller mean drop is descriptive.

Paired drop-reduction tests per seed (`results/compare/`, 95% patient-clustered CI):

| Split | MAMG degrades less (CI above 0) | Baseline degrades less (CI below 0) |
|---|---|---|
| Validation | seeds 2 and 3 vs imputation; seed 3 vs late fusion (both subsets); seed 2 vs late fusion at 50% (all) | none |
| Test | seed 1 vs late fusion at 30% and 50% (all) | seed 2 vs imputation at 30% (all) |

### 2.3 What the gate learned

On near-complete images the mean gate value *rises* as answers are hidden, in 3 of 3 seeds on both
splits (test: 0.490 → 0.507, 0.531 → 0.546, 0.411 → 0.465). The gate receives the missing fraction and the questionnaire embedding.
When training and model selection use only near-complete records (ablation `feff02f0`),
the mean gate falls in two of three seeds on both splits. The gated ablation reaches
0.477 ± 0.101 macro-F1 on near-complete test images at 0% additional masking. The change
is consistent with a missingness shortcut. The ablation also changes the training size
and class mix, which prevents isolating a single cause.

### 2.4 Explainability

Faithfulness gain over a random pixel order, validation, mean of each image's gain over the three seeds
with a patient-clustered 95% CI (`results/paper/xai_gain_ci.csv`):

| Model | Insertion gain, 0% hidden | Insertion gain, 50% hidden | Deletion gain, 0% hidden |
|---|---|---|---|
| Image only | +0.026 [+0.003, +0.050] | +0.026 [+0.003, +0.050] | -0.036 [-0.050, -0.022] |
| Late fusion | -0.016 [-0.040, +0.008] | -0.013 [-0.039, +0.015] | -0.073 [-0.090, -0.055] |
| Imputation | -0.039 [-0.067, -0.009] | -0.047 [-0.075, -0.015] | -0.025 [-0.041, -0.009] |
| MAMG (gated) | +0.091 [+0.058, +0.125] | +0.066 [+0.036, +0.099] | -0.034 [-0.049, -0.019] |

MAMG has the largest mean insertion gain. Both MAMG and image-only have positive
95% intervals at 0% and 50% masking. Among the multimodal models only MAMG does.
These intervals compare each model with random ordering. A comparison between models
would require a separate paired analysis. No model beats random deletion. Mean-colour
replacement may create unfamiliar inputs. The [example overlays](../figures/fig_gradcam_examples.png)
illustrate individual predictions and cannot establish localisation accuracy.

### 2.5 Cost

`results/efficiency.csv`, one CPU thread, batch 1, 224 x 224 input, median of 30 timed forward passes.
End-to-end app latency also includes preprocessing, multiple masking conditions and heatmap generation.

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

Cross-study results provide context. Our direct comparisons use the same split and training recipe.

## 4. Discussion

- **Questionnaire information.** At 0% additional masking all three multimodal models have higher mean macro-F1 than image-only on both splits. On near-complete test images, late fusion and MAMG both round to 0.545. Imputation reaches 0.554.
- **Stability.** Among the multimodal models MAMG loses the least macro-F1 on average at 50% masking. Individual paired intervals vary by training seed. Random field removal cannot reproduce every pattern of missing information encountered in practice.
- **Class-specific performance.** An SCC classified as BCC contributes to malignant sensitivity but misses SCC recall. This helps explain MAMG's 0.863 malignant sensitivity and 0.33 SCC recall at 0% on all test images. The melanoma label occurs in six validation images from four patient IDs and seven test images from five patient IDs. These counts limit interpretation.
- **Score interpretation.** The demo sums softmax scores for BCC, MEL and SCC. The sensitivity metric uses the winning class. Neither measure establishes calibrated clinical risk.

## 5. Gate without the missing-fraction input

Does the gate behave as designed if it cannot see the fraction of missing
fields? The gate becomes g = sigmoid(w·q + b), everything else unchanged (`--set
model.gate_missing_ratio=false`, hash `4bf019d2`, seeds 1-3). This variant was added after the one-time
test, so it is evaluated on **validation only** and is exploratory: the test split was used once for the
18 recorded checkpoints and is not reused to judge a model designed afterwards.

Validation, mean ± std over three seeds (`results/paper/results_val.csv`, `drop_val.csv`, grid
`no_ratio`; per-seed values in `results/eval/gated_s*_4bf019d2_val_summary.csv`):

| Gated model | Macro-F1, all | Macro-F1, near-complete | Drop 0→50%, all | Drop 0→50%, near-complete | Gate on near-complete rows, 0% → 50% |
|---|---|---|---|---|---|
| Gate sees the missing fraction (main) | 0.683 ± 0.005 | 0.551 ± 0.014 | 0.030 ± 0.032 | 0.028 ± 0.033 | 0.472 → 0.504 |
| Gate without the missing fraction | 0.679 ± 0.022 | 0.575 ± 0.039 | 0.014 ± 0.014 | 0.011 ± 0.014 | 0.459 → 0.473 |

For reference, late fusion's drop on validation is 0.071 ± 0.024 (all) and 0.074 ± 0.033 (near-complete).

- **The gate still rises on near-complete images**, in 3 of 3 seeds (0.450 → 0.479, 0.437 → 0.445,
  0.489 → 0.493), by about half as much as the main model (+0.014 against +0.032 on average). Removing
  the missing fraction does not hide missingness from the gate: the questionnaire embedding q is built
  from the reserved "not recorded" indices and the missing flags, so it still tells the gate how much
  is missing, and the shortcut is still available through q. On all images the variant's gate falls as
  answers are hidden (0.587 → 0.541), while the main model's stays flat (0.544 → 0.541).
- **Macro-F1 at 0% masking is similar** (all images 0.679 against 0.683),
  and the average drop is smaller and less seed-dependent. Malignant sensitivity on all images goes
  from 0.936 to 0.904 (main model 0.937 to 0.897).
- **Paired tests** (`results/compare/gated_s*_4bf019d2_vs_*_val.csv`): against the main gated model with
  the same seed, no clear difference at any rate on either subset. Against late fusion, the variant
  degrades less at 50% hidden with a CI above 0 in all three seeds (seed 1 near-complete +0.084
  [+0.006, +0.147]; seed 2 all +0.040 [+0.010, +0.089]; seed 3 all +0.068 [+0.014, +0.117] and near-complete
  +0.079 [+0.003, +0.152]), against two of three seeds for the main model; at 0% masking, seed 3 is
  less accurate than late fusion (-0.071 [-0.182, -0.005], all images).

The embedding can still represent the missingness pattern. The validation results suggest that
the variant merits further study. An independent evaluation would be needed to confirm an advantage.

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
