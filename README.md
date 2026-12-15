# Missingness-Aware Multimodal Gating for Skin Lesion Classification

**[Try Lesion Lab](studio/README.md)** — Download or clone this repository and open
`studio/web/index.html` locally to explore six validation examples, compare Grad-CAM++ overlays
and mask questionnaire answers. The examples work offline. New uploads require the trained
inference export, which is excluded from this repository.

B.Tech project, Team 26PB67, Department of Computer Science and Engineering, Ramaiah University of
Applied Sciences. Team: Aamir Mohammed Khan, Chirag G K, Giridhar Prabhu. Guide: Dr. Sahana P Shankar.
Co-guide: Mr. Deepak Varadam.

In smartphone teledermatology a clinical photo arrives together with a short patient questionnaire
(age, lesion site, itching, bleeding, growth, family history and so on), and in practice the
questionnaire is often only partly filled in. This project classifies skin lesions from the photo
and whatever questionnaire answers exist. A learned per-patient gate decides how much the
questionnaire branch is allowed to change the prediction:

```
fused = image_global + g * attention_out,    g = sigmoid(W [metadata_embedding, missing_fraction] + b)
```

With g = 0 the model is exactly the image-only model, so an empty questionnaire cannot push the
prediction somewhere arbitrary. The model (MAMG) is compared with an image-only model, late fusion and
mean/mode imputation, all with the same EfficientNet-B0 backbone, the same patient-level split and the
same training recipe.

![Architecture](figures/diagrams/MAMG_architecture.png)

## Project status

All four synopsis objectives are complete, the held-out test set has been evaluated once, and the
results are in `results/`. The design and decision log is in `DECISIONS.md`.

| Objective (synopsis) | Done | Evidence |
|---|---|---|
| OB1. A model that combines the image and an incomplete questionnaire | yes | `src/mamg/models.py`; `tests/test_gate_zero.py` checks that g = 0 gives the image-only output exactly |
| OB2. Train and compare against standard baselines | yes | 4 models x 3 seeds plus a 2-model x 3-seed ablation (`results/runs.csv`), validation and one-time test (`results/eval/`), paired comparisons (`results/compare/`) |
| OB3. Reliability with missing information | yes | 0/10/30/50% masking sweeps on both splits and both subsets (`results/paper/results_*.csv`, `drop_*.csv`), paired degradation tests |
| OB4. Transparency of the decisions | yes | Grad-CAM++ deletion/insertion AUC against a random pixel order (`results/xai/`, `results/paper/xai_gain.csv`), overlays at 0% and 50% masking (`figures/fig_gradcam_examples.png`) |

| Milestone | Date |
|---|---|
| Pipeline, tests, data and patient-level split | 12 Oct 2026 |
| Design decisions settled, GPU training set up | 16 Oct 2026 |
| 4 models x 3 seeds, validation sweeps, paired comparisons | 17 Oct 2026 |
| Ablation seeds 2-3, explainability, efficiency, test-set pre-registration | 6 Nov 2026 |
| One-time test evaluation of all 18 checkpoints | 6 Nov 2026 |
| Gate variant without the missing fraction (validation), demo app, results write-up | 14 Dec 2026 |

## Data

[PAD-UFES-20](https://doi.org/10.1016/j.dib.2020.106221) (Pacheco et al., 2020; Mendeley Data, CC BY 4.0):
2,298 smartphone images of 1,641 lesions from 1,373 patients, six diagnoses (ACK, BCC, MEL, NEV, SCC, SEK;
BCC, MEL and SCC are malignant), 21 questionnaire fields used as input. The data is not redistributed here.

One property of this dataset shapes the whole evaluation: 13 questionnaire fields are missing
together in 804 rows (35%), and **all 804 are benign**. A model can learn "blank questionnaire means
benign" without looking at the lesion. Every result is therefore reported on all patients and on
the 1,494 patients with a complete questionnaire, and the complete-questionnaire subset is the main
setting for the missing-data experiments (`results/missingness_by_class.csv`, `DECISIONS.md`).

The split is grouped by patient and lesion (union-find over both ids, then `StratifiedGroupKFold`):
1,589 / 364 / 345 images for train / validation / test, with zero patient or lesion overlap, checked
whenever a split is created or loaded (`splits/split_seed42.csv`).

## Results

Mean ± standard deviation over three training seeds. Macro-F1 is the headline metric; malignant
sensitivity is the share of BCC/MEL/SCC images predicted as any malignant class. MEL has only 6
validation and 7 test images, so its recall is not interpreted.

**Test set, one evaluation per checkpoint** (`results/paper/results_test.csv`, `drop_test.csv`)

| Model | Macro-F1, all patients | Macro-F1, complete questionnaire | Malignant sensitivity | Macro-F1 drop at 50% hidden, complete questionnaire |
|---|---|---|---|---|
| Image only | 0.586 ± 0.028 | 0.503 ± 0.041 | 0.784 ± 0.032 | 0 (does not use the questionnaire) |
| Late fusion | 0.639 ± 0.013 | 0.545 ± 0.033 | 0.850 ± 0.026 | 0.018 ± 0.004 |
| Imputation | 0.653 ± 0.013 | 0.554 ± 0.012 | 0.846 ± 0.029 | 0.039 ± 0.017 |
| MAMG (gated) | 0.623 ± 0.053 | 0.545 ± 0.046 | 0.863 ± 0.022 | 0.012 ± 0.015 |

**Validation set** (`results/paper/results_val.csv`, `drop_val.csv`)

| Model | Macro-F1, all patients | Macro-F1, complete questionnaire | Macro-F1 drop at 50% hidden, complete questionnaire |
|---|---|---|---|
| Image only | 0.636 ± 0.033 | 0.512 ± 0.034 | 0 |
| Late fusion | 0.727 ± 0.010 | 0.612 ± 0.021 | 0.074 ± 0.033 |
| Imputation | 0.715 ± 0.009 | 0.598 ± 0.013 | 0.073 ± 0.007 |
| MAMG (gated) | 0.683 ± 0.005 | 0.551 ± 0.014 | 0.028 ± 0.033 |

The full write-up (evaluation method, per-class recall, paired tests, explainability, cost and a
comparison with published PAD-UFES-20 results) is in [`docs/RESULTS.md`](docs/RESULTS.md).

What the results support:

- Every model that uses the questionnaire beats the image-only model, on both splits.
- With a complete questionnaire, MAMG is less accurate than late fusion and imputation.
- As answers are hidden, MAMG loses the least macro-F1 on average on both splits, and keeps the highest
  malignant sensitivity at 50% hidden on test (0.855, against 0.826 for late fusion and 0.794 for
  imputation). Paired, patient-clustered bootstrap tests confirm the smaller drop only for individual
  training seeds, and not for the same seeds on validation and test (`results/compare/`), so this is a
  consistent tendency rather than a proven difference.
- The gate learned the dataset's shortcut: on complete questionnaires it opens wider as answers are
  hidden, in 3 of 3 seeds on both splits. Retrained without the blank-questionnaire rows, it closes
  as intended in 2 of 3 seeds (`figures/fig_gate_test.png`). Taking the missing fraction away from
  the gate (validation only, 3 seeds) keeps the accuracy and halves the average drop, but the gate
  still opens slightly wider on complete questionnaires: the questionnaire embedding carries the
  missing pattern as well (`docs/RESULTS.md`, section 5).
- Grad-CAM++ insertion: MAMG's maps beat a random pixel order, with patient-clustered 95% intervals
  above zero (+0.091 [+0.058, +0.125] AUC at 0% hidden, +0.066 [+0.036, +0.099] at 50%); late fusion
  and imputation do not. In the deletion test no model beats the random order, which is attributed to
  flat-colour deletion producing out-of-distribution images (`results/paper/xai_gain_ci.csv`).
- Cost (`results/efficiency.csv`, one CPU thread, batch 1): MAMG has 4.77 M parameters (+0.43 M over
  image-only) and 0.421 GMACs, with a median latency of 29.8 ms against 29.0 ms for image-only.

## Demo app

`app/app.py` is a Gradio page: upload a lesion photo, answer any of the 21 questionnaire items
(the rest stay "Not recorded"), and see the six class probabilities, the probability of a malignant
lesion, the gate value, the same network's prediction with the gate forced to 0, and a Grad-CAM++
heatmap. On a laptop CPU it answers in about 0.3 s per image (about 1 s for the first request) and can be deployed as a Hugging Face Space;
see `app/README.md`. It is a research prototype and gives no diagnosis.

```bash
pip install gradio==6.33.0
python -m mamg.demo --export <checkpoints>/gated_s3_1bd64f00/best.pt --out <checkpoints>/gated_s3_1bd64f00/inference.pt
python app/app.py
```

## Repository layout

```
src/mamg/            the package
  data.py            loading, patient/lesion-grouped split, train-only preprocessing, datasets
  masking.py         one masking code path for training dropout and the evaluation sweep
  models.py          ImageOnly, LateFusion, ImputeFusion, GatedCrossAttention (MAMG)
  train.py           focal loss, minority oversampling, modality dropout, AMP, early stopping, exact resume
  evaluate.py        validation sweep and the locked one-time test (--final-test)
  stats.py           patient-clustered bootstrap CIs and paired differences
  compare.py         paired level and degradation tests between two runs
  xai_eval.py        Grad-CAM++ deletion/insertion faithfulness and the efficiency table
  figures.py         paper tables and figures from the committed CSVs
  demo.py            single-image inference and the inference-checkpoint export for the demo
app/                 the Gradio demo and its deployment notes
studio/              Lesion Lab viewer, validation case builder and live inference adapters
configs/             default.yaml holds every setting; colab.yaml and local.example.yaml only change paths
splits/              the committed patient-level split
results/             every run, sweep, comparison, XAI curve and the test lock (CSV)
figures/             result figures and the architecture diagrams
paper/               equations (Word) and the verified reference list
colab/, docs/        Google Colab runner and its guide
tests/               96 tests, including leakage, gate-zero, resume and test-lock checks
```

## Setup and reproduction

```bash
python -m venv .venv
.venv/Scripts/python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu   # or a CUDA wheel
.venv/Scripts/python -m pip install -r requirements.txt -e .
.venv/Scripts/python -m pytest -q
```

Download `metadata.csv` and `imgs_part_1..3.zip` from https://data.mendeley.com/datasets/zr7vgbcyr2/1
into `data/raw/`, extract the images to `data/raw/images/`, then build the resized image cache and
check the data against the committed split:

```bash
python -m mamg.prepare_data --config configs/default.yaml --cache-images
```

Copy `configs/local.example.yaml` to `configs/local.yaml` if the images or checkpoints live outside
the repository (the file only changes paths, so run names stay the same on every machine).

```bash
python -m mamg.train    --config configs/default.yaml --model gated --seed 1          # image | late | impute | gated
python -m mamg.evaluate --config configs/default.yaml --ckpt "checkpoints/gated_s1_*/best.pt"          # validation sweep
python -m mamg.compare  --config configs/default.yaml --a gated_s1_1bd64f00 --b late_s1_1bd64f00    # paired test
python -m mamg.xai_eval --config configs/default.yaml --ckpt "checkpoints/gated_s1_*/best.pt"          # Grad-CAM++
python -m mamg.xai_eval --config configs/default.yaml --efficiency
python -m mamg.figures  --config configs/default.yaml --split val                    # tables and figures
```

`python -m mamg.evaluate ... --final-test` evaluates the test split. It refuses any checkpoint
already listed in `results/final_test_lock.csv`, which holds all 18 checkpoints evaluated on
6 Nov 2026. Their SHA-256 hashes are in `results/checkpoints_sha256.txt`.
Training on Google Colab is described in `docs/COLAB.md`.

## Design rules

These rules are enforced in code and by the tests; a change that breaks one invalidates the results.

1. Splits are grouped by patient and lesion id, and zero patient and zero lesion overlap is asserted
   when a split is created, when it is loaded and in the tests.
2. A missing questionnaire answer maps to a reserved index 0, never to the index of a real answer such
   as "no". The answer "UNK" (the patient did not know) is a real category of its own.
3. `fused = image_global + g * attention_out`; with g = 0 the logits equal the image-only model's
   (`tests/test_gate_zero.py`, tolerance 1e-6).
4. Preprocessing statistics (means, standard deviations, vocabularies, modes, class weights) are fitted
   on the training split only; categories unseen in training map to index 0.
5. The test split is read only by `evaluate --final-test`, once per checkpoint; training code cannot
   load it.
6. Every training and evaluation run appends a row to `results/runs.csv` with its seed, config hash,
   git commit, metrics and wall-clock time.
7. Headline metrics are macro-F1 and per-class recall (with malignant sensitivity), never plain accuracy.
8. Every setting lives in `configs/default.yaml`; seeds go through `set_seed()`.
9. Synthetic test data never writes to `results/` or `figures/`.

## Citation of the data

Pacheco, A. G. C., et al. (2020). PAD-UFES-20: A skin lesion dataset composed of patient data and
clinical images collected from smartphones. Data in Brief, 32, 106221.
