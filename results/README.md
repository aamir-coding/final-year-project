# Guide to the saved results

Start with [the interpretation and limitations](../docs/RESULTS.md). Every main comparison uses the same [patient-grouped split](../splits/split_seed42.csv). The tables count images and bootstrap intervals resample patients.

| Question | Evidence |
|---|---|
| Which models score highest? | [Test](paper/results_test.csv) and [validation](paper/results_val.csv) means and standard deviations across training seeds |
| How much does macro-F1 change at 50% masking? | [Test drops](paper/drop_test.csv) and [validation drops](paper/drop_val.csv) |
| Which labels are missed? | [Test recall by class](paper/per_class_test.csv) |
| How certain is the comparison? | [Per-seed paired comparisons](compare/) and [test interval plot](../figures/fig_drop_reduction_test.png) |
| Do explanations beat random order? | [Insertion and deletion gains](paper/xai_gain_ci.csv) on validation images |
| What does the benchmark measure? | [Single forward-pass cost](efficiency.csv) |
| Which runs were recorded? | [Run ledger](runs.csv), [test lock](final_test_lock.csv), [manifest](checkpoints_sha256.txt) and [provenance limits](../docs/PROVENANCE.md) |

## Reading a result

From the repository root, run `python scripts/verify_results.py` with Python 3.10 or later.
The script uses only the standard library. It checks patient and lesion ID separation,
the lock against the manifest, the saved prediction keys and labels, and the mean and
sample standard deviation of macro-F1, balanced accuracy, malignant sensitivity and
macro-F1 drops. It expects the published set of 39 prediction files. It reads saved
class assignments without loading weights, running inference or changing any results.

For example, [gated seed 3 on the test split](eval/gated_s3_1bd64f00_test_summary.csv) has a macro-F1 of 0.641 at 0% additional masking on all images. In the [aggregate table](paper/results_test.csv), select `main`, `gated`, `all`, `0.0` and `macro_f1` to find the three-seed mean of 0.623.

| Grid | Training configuration | Evaluation |
|---|---|---|
| `main` · `1bd64f00` | Image only, late fusion, imputation and gated, trained on all training images | Validation and test |
| `ablation` · `feff02f0` | Late fusion and gated trained on near-complete records | Validation and test |
| `no_ratio` · `4bf019d2` | Exploratory gated model without the explicit missing fraction | Validation only |

The `subset` column selects **evaluation** images independently of the training grid. The `complete_metadata` subset allows at most two missing answers before masking. The same images recur across mask seeds. A prediction row represents one image under one mask.

- [eval/](eval/) contains per-image predictions, per-mask sweeps and per-run summaries.
- [history/](history/) records training progress. [gate_log.csv](gate_log.csv) records gate statistics.
- [xai/](xai/) contains validation explanation measurements and curves.
- [paper/](paper/) contains aggregated tables. The [figure code](../src/mamg/figures.py) reads these measurements.
- [Missingness by field](missingness_profile.csv) and [by class](missingness_by_class.csv) describe the unmasked dataset.
