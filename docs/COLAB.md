# Exploring MAMG in Colab

[Open the public results notebook](https://colab.research.google.com/github/aamir-coding/final-year-project/blob/main/colab/MAMG_colab.ipynb) and run the cells in order with a CPU runtime.

1. The notebook reads the current public repository into a temporary directory and prints the revision. In an existing local checkout it reads the current files.
2. The [checker](../scripts/verify_results.py) recalculates metrics from the stored class predictions.
3. Set `partition` to `"val"` or `"test"`, and `subset` to `"all"` or `"complete_metadata"`. Compare the 0% and 50% columns, then inspect the six paired intervals for macro-F1.
4. Inspect the explanation gains on validation images. Both image-only and MAMG have positive insertion intervals at 0% and 50% masking.

This workflow needs only Python, Git and pandas. It does not mount Drive, upload files, request a GitHub token, train models or run inference. To use just the checker locally, run `python scripts/verify_results.py` from the repository root with Python 3.10 or newer.

## Training and checkpoints

Training is separate from the public notebook. Follow the [research setup](../README.md#setup-and-reproduction) for the dataset and training commands. For a CUDA notebook runtime, [configs/colab.yaml](../configs/colab.yaml) gives example paths for a manually prepared cache and checkpoint directory. Set these paths for your own environment.

The [manifest](../results/checkpoints_sha256.txt) describes 18 original training checkpoints. Earlier 14-checkpoint snapshots cover only part of that set. Check filenames and digests before using any trusted private checkpoint. The public notebook uses the saved predictions regardless of which weights are available. [See the experiment record](PROVENANCE.md).
