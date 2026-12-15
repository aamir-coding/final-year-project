# Experiment records and reproducibility

The [run ledger](../results/runs.csv) records 21 training runs, 21 validation sweeps, 12 validation explainability runs and 18 final evaluations. The [test lock](../results/final_test_lock.csv) contains one entry for each of the 18 run names in the [checkpoint manifest](../results/checkpoints_sha256.txt). The names and SHA-256 values agree. The manifest describes training checkpoints. Inference exports have different contents and hashes.

## What the dates establish

The team recorded final evaluations on 6 November 2026 for four main models and two near-complete training variants, each with three seeds. Descriptive split checks, including missingness by class, preceded the final evaluation. The [public lock commit](https://github.com/aamir-coding/final-year-project/commit/32dc7df) and the [decision log update](https://github.com/aamir-coding/final-year-project/commit/24bfdb1) date from 14 December. The public history documents the team's stated plan retrospectively. It cannot independently establish when that plan was fixed.

The [evaluation command](../src/mamg/evaluate.py) records a claim before inference and refuses a matching run name or checkpoint hash in the same ledger. This protects against accidental repeats, including after an interrupted run. Its scope is the local ledger. The later gate variant without a missing-fraction input has validation results only.

## Source revision coverage

At the public revision [955f870](https://github.com/aamir-coding/final-year-project/tree/955f870), six recorded short hashes could not be resolved in this repository. The original values remain in the ledger.

| Recorded revisions | Entries | Stage |
|---|---:|---|
| `c0b2503`, `23cf0d5` | 8 | Training and validation |
| `053aa9d`, `ed81874`, `3f25ff2`, `f25f69b` | 18 | Final evaluation |

The [logger](../src/mamg/utils.py) recorded tracked working-tree changes for 67 of the 72 entries. A modified output CSV can set this flag. The flag alone cannot identify which files differed. The published predictions allow independent score calculations. Exact historical source reconstruction for these runs remains limited.

For the public ledgers, the checkpoint column now uses `<run_name>/best.pt` relative to the checkpoint directory. The path cleanup preserved every other field, including timestamps, metrics, original revision IDs and hashes.

## For future experiments

1. Record the full source revision and preserve it on a reachable branch before training. Review source changes separately from generated results with `git status --short -- src configs`.
2. Keep the resolved configuration, dependency versions and checkpoint digest with the run. Use separate output paths for new experiments.
3. Record the evaluation protocol in version control before evaluating a fresh holdout. Preserve existing locks and use the published prediction tables to audit previous results.
