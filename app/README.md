# Single-image Gradio demo

This earlier interface runs a single photo and up to 21 questionnaire answers through the trained model. [Lesion Lab](../studio/README.md) also supports offline validation examples, masking experiments and comparisons across models.

## Reading the output

The app shows six class scores and the sum of the BCC, MEL and SCC scores. These are uncalibrated research outputs. Do not use them to diagnose or make treatment decisions. Use only permitted, de-identified photographs.

For MAMG the app also shows a gate multiplier and a comparison with that multiplier forced to zero. Even an empty questionnaire can produce a nonzero gate. The reference uses the same network's image path. The Grad-CAM++ overlay targets the highest-scoring class.

## Local setup

From the project root with the [research environment](../README.md#setup-and-reproduction) active, run

```sh
python -m pip install gradio==6.33.0
python app/app.py --ckpt checkpoints/gated_s3_1bd64f00/inference.pt
```

Open [the local demo](http://127.0.0.1:7860). The [export instructions](../studio/README.md#weights-and-model-connection) require a trusted training checkpoint. The public repository excludes both kinds of weights. If you omit `--ckpt`, the app checks `MAMG_CHECKPOINT`, a sibling `inference.pt` and the configured checkpoint directory in that order. The default is gated seed 3, selected by validation macro-F1 among the main gated runs.

## Optional private deployment

For a private Gradio Space, put `app/app.py`, `app/requirements.txt`, `configs/demo.yaml` and the trusted `inference.pt` in the Space root, preserving their filenames. The requirements install the research package from GitHub. Anyone with repository access can copy the model. Keep the weights out of the public project.
