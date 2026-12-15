# Missingness-Aware Multimodal Gating for Skin Lesion Classification

How much performance does a classifier lose when a patient can answer only part of a questionnaire? We compare four models that classify smartphone images of skin lesions on PAD-UFES-20. Our model, MAMG, uses questionnaire answers to query features in the image and a learned gate to scale the resulting update.

**B.Tech project · Team 26PB67 · Computer Science and Engineering · Ramaiah University of Applied Sciences**

Aamir Mohammed Khan, Chirag G K and Giridhar Prabhu

Guide Dr. Sahana P Shankar · Co-guide Mr. Deepak Varadam

## Try Lesion Lab

[Download the repository](https://github.com/aamir-coding/final-year-project/archive/refs/heads/main.zip), extract it and open `studio/web/index.html` in a browser. Keep the files in that folder together. The six curated validation examples and study results work offline without Python or weights.

![Lesion Lab showing a validation case and Grad-CAM++ overlay](figures/lesion_lab.png)

1. Open **Case 02** and reveal the recorded label.
2. Change masking from 0% to 50%. With this mask, the prediction changes from basal cell carcinoma to actinic keratosis. Drag the divider to compare the image and Grad-CAM++ overlay.
3. Choose **Gate off** to inspect the same network's image path. Open **Study results** to compare separately trained models across three seeds.

[Lesion Lab guide](studio/README.md) · [Results and discussion](docs/RESULTS.md) · [Results index](results/README.md) · [Experiment records](docs/PROVENANCE.md) · [Design decisions](DECISIONS.md)

New uploads require a trusted inference export. Lesion Lab supports a local server and a private Streamlit deployment. The [earlier Gradio interface](app/README.md) demonstrates single-image inference. Use only permitted, de-identified examples. This is a research prototype with uncalibrated class scores and no clinical validation.

## Model

![MAMG architecture](figures/diagrams/MAMG_architecture.png)

EfficientNet-B0 produces 49 visual tokens. Their mean is the global image vector. A questionnaire embedding queries those tokens through four-head attention. A sigmoid gate takes the embedding and the fraction of missing fields as inputs.

```text
gate  = sigmoid(W [questionnaire_embedding, missing_fraction] + b)
fused = image_global + gate * attention_output
```

Forcing the gate to zero removes the attention update and recovers the image path of this network. **An empty form can still produce a nonzero gate.** The independent image-only baseline has its own trained weights. The [gate test](tests/test_gate_zero.py) checks equality with the same encoder and head weights. The gate scales a feature vector and does not measure reliability.

## Data

[PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2/1) has 2,298 images, 1,373 patient IDs, 1,641 distinct lesion IDs and six labels (ACK, BCC, MEL, NEV, SCC, SEK). We use 18 categorical fields and three numeric fields. The split groups by both patient and lesion ID, including reused lesion IDs. [Split assignments](splits/split_seed42.csv) have zero overlap of either ID across splits.

| Split | Images | Patient IDs | Initially near-complete images | Patient IDs in that subset |
|---|---:|---:|---:|---:|
| Training | 1,589 | 960 | 1,023 | 557 |
| Validation | 364 | 214 | 228 | 119 |
| Test | 345 | 199 | 243 | 118 |
| Total | 2,298 | 1,373 | 1,494 | 794 |

“Initially near-complete” (`complete_metadata`) allows at most two missing fields before masking. Of these 1,494 images, 1,474 have all 21 fields recorded. The remaining 804 images in the dataset lack the same 13-field block. All 804 are outside the project's malignant group (BCC, MEL, SCC). Missingness itself can therefore predict group membership. We study both all images and the near-complete subset to examine that shortcut.

The full raw dataset and model weights are excluded. We publish dataset IDs, labels, predictions, aggregate results and derived examples, including six centre crops and 24 heatmap overlays. Images are adapted from Pacheco et al. (2020), [PAD-UFES-20, version 1](https://data.mendeley.com/datasets/zr7vgbcyr2/1), [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). [Dataset paper](https://doi.org/10.1016/j.dib.2020.106221).

## Results

**Imputation had the highest average test macro-F1 across all images. MAMG had the smallest average drop among the three multimodal models.** Macro-F1 counts images and weights the six classes equally. Below are means over three training seeds. Percentages indicate the share of recorded fields additionally masked. Drops use unrounded scores.

| Model | All images, 0% | All images, 50% | Near-complete, 0% | Near-complete, 50% | Near-complete drop ± SD |
|---|---:|---:|---:|---:|---:|
| Image only | 0.586 | 0.586 | 0.503 | 0.503 | 0.000 |
| Late fusion | 0.639 | 0.606 | 0.545 | 0.527 | 0.018 ± 0.004 |
| Imputation | **0.653** | **0.623** | 0.554 | 0.516 | 0.039 ± 0.017 |
| MAMG | 0.623 | 0.608 | 0.545 | **0.534** | 0.012 ± 0.015 |

![Test macro-F1 as recorded answers are hidden, with bands showing one standard deviation across three seeds](figures/fig_masking_test.png)

- **Uncertainty.** All six seed-specific 95% paired intervals for the drop advantage over late fusion and imputation include zero at 50% masking on near-complete test images. The smaller average drop is descriptive. The image-only baseline never uses the masked fields.
- **Gate behaviour.** On near-complete images, mean gate values rose with masking for all three main seeds on both splits. This is consistent with a dataset shortcut. Training only on near-complete images also changes the training size and class mix, so the ablation cannot isolate the cause.
- **Sensitivity.** MAMG detected 86.3% of images in the malignant group at 0% additional masking, averaged over seeds. An SCC classified as BCC counts as detected in this metric, while SCC recall was only 0.33. Just seven test images from five patient IDs were labelled melanoma.
- **Explanations.** MAMG and image-only had positive insertion gains with 95% intervals above zero at both endpoints. No model beat random deletion. The [explainability study](results/paper/xai_gain_ci.csv) used 100 validation images.
- **Demo.** The validation-selected gated seed 3 scored 0.641 on all test images at 0% additional masking. The study table reports the three-seed mean. The [29.8 ms latency](results/efficiency.csv) covers one CPU forward pass. The interactive app also performs preprocessing, repeated masking and heatmap generation.

See [validation and test tables](docs/RESULTS.md), [per-class recall](results/paper/per_class_test.csv), [paired comparisons](results/compare/) and [checkpoint history](docs/PROVENANCE.md). The team recorded one test evaluation each for 12 main and six ablation checkpoints. The later gate variant without the missing fraction is exploratory and validation-only.

## Verify the published results

[Open the Colab walkthrough](https://colab.research.google.com/github/aamir-coding/final-year-project/blob/main/colab/MAMG_colab.ipynb) or run this command from the project root with Python 3.10 or later.

```sh
python scripts/verify_results.py
```

The checker uses the standard library and reads 39 prediction files. It verifies split IDs, lock and manifest agreement, and 338 aggregate score and drop rows. It needs no training images, GPU, weights or GitHub token. [How to read the files](results/README.md) · [Colab instructions](docs/COLAB.md)

## Setup and reproduction

For research code and tests, use a fresh environment. These examples install CPU wheels. For GPU training, use a compatible [PyTorch build](https://pytorch.org/get-started/locally/). The offline viewer and results checker work without this setup.

**Windows PowerShell**

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -e .
```

**Linux Bash**

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
python -m pip install -r requirements.txt -e .
```

**Tests** run separately for the core pipeline and Lesion Lab. Tests requiring unavailable data, CUDA, Gradio or a trained export can skip. Use the skip reasons to check coverage.

```sh
python -m pytest -q -rs
python -m unittest discover -s studio -p "test_*.py" -v
```

On 15 December 2026 a clean export of the public code with Gradio installed on a Windows CPU
environment passed 94 core tests and three studio tests. Two metadata checks and two live
inference checks also passed separately with local assets. Two CUDA checks remained skipped.

### Training and validation

The following commands create new outputs. Run them in a separate research checkout so that generated files do not replace the published experiment records. Retain the committed split. Training uses validation macro-F1 for early stopping.

1. Download `metadata.csv` and the three image archives from [PAD-UFES-20](https://data.mendeley.com/datasets/zr7vgbcyr2/1). Put the CSV in `data/raw/` and extract images under `data/raw/images/`.
2. Run the commands below in the activated environment. For custom paths copy `configs/local.example.yaml` to `configs/local.yaml`, adjust paths and device, and explicitly pass `--config configs/local.yaml` instead of the default. If using an existing resized cache, omit `--cache-images`.
3. Use only trusted training checkpoints. Evaluating a training checkpoint restores Python objects. The [demo export](studio/README.md#weights-and-model-connection) uses a separate weights-only loading path for inference.

```sh
python -m mamg.prepare_data --config configs/default.yaml --cache-images
python -m mamg.train --config configs/default.yaml --model gated --seed 1
python -m mamg.evaluate --config configs/default.yaml --ckpt checkpoints/gated_s1_1bd64f00/best.pt
```

Repeat for `image`, `late`, `impute` and `gated` with seeds 1–3 for the main grid. Match each evaluation path to its model and seed. The near-complete training grid uses `--set data.train_subset=complete_metadata` for late fusion and gated. The validation-only experiment uses `--set model.gate_missing_ratio=false` for gated.

After the corresponding validation predictions and checkpoints exist, these commands run a paired comparison, a validation explanation sweep and the CPU benchmark.

```sh
python -m mamg.compare --config configs/default.yaml --a gated_s1_1bd64f00 --b late_s1_1bd64f00
python -m mamg.xai_eval --config configs/default.yaml --ckpt checkpoints/gated_s1_1bd64f00/best.pt
python -m mamg.xai_eval --config configs/default.yaml --efficiency
```

To regenerate the study plots from complete saved measurements, run `python -m mamg.figures --config configs/default.yaml --split val` or replace `val` with `test` in a separate copy. Plotting reads saved results. The [test ledger](results/final_test_lock.csv) guards against repeated final evaluation with the same run name or checkpoint hash. Leave the original holdout locked.

## Repository guide

| Area | Start here |
|---|---|
| Dataset integrity | [Preparation](src/mamg/prepare_data.py), [split and train-only preprocessing](src/mamg/data.py), [masking](src/mamg/masking.py) |
| Models and training | [Architectures](src/mamg/models.py), [training loop](src/mamg/train.py), [configuration](configs/default.yaml) |
| Evaluation | [Sweep](src/mamg/evaluate.py), [metrics](src/mamg/metrics.py), [bootstrap](src/mamg/stats.py), [paired comparison](src/mamg/compare.py) |
| Explanations | [Grad-CAM++ and benchmarking](src/mamg/xai_eval.py), [figure generation](src/mamg/figures.py) |
| Interfaces | [Lesion Lab](studio/), [Gradio](app/), [shared predictor](src/mamg/demo.py) |
| Evidence | [Tests](tests/), [results](results/), [figures and equations](paper/FIGURES_AND_EQUATIONS.md), [references](paper/REFERENCES_FORMATTED.md) |
