# Demo app

A Gradio page for the trained MAMG model: upload a lesion photo, answer any of the 21
questionnaire items (everything else stays "Not recorded"), and get

- the probability of each of the six diagnoses and of a malignant lesion,
- the gate value and how much of the questionnaire was answered,
- the same network's prediction with the gate forced to 0 (the image-only reference),
- a Grad-CAM++ heatmap of the image regions behind the prediction.

It is a research prototype from a student project and gives no diagnosis.

## Run it locally

From the repository root, in the project environment:

```bash
pip install gradio==6.33.0
python -m mamg.demo --export <checkpoints>/gated_s3_1bd64f00/best.pt --out <checkpoints>/gated_s3_1bd64f00/inference.pt
python app/app.py
```

Then open http://127.0.0.1:7860. `<checkpoints>` is the `checkpoints_dir` of your config
(`configs/local.yaml` if you have one). The model in `configs/demo.yaml` is the gated seed with the
best validation macro-F1; any other run can be shown with `--ckpt`.

The export step keeps only the weights, the config and the questionnaire encoder from a training
checkpoint (about 19 MB instead of 56 MB). The result contains no pickled Python objects, and the
app loads it with `torch.load(weights_only=True)`.

## Deploy it as a Hugging Face Space

1. On huggingface.co create a new Space: SDK **Gradio**, hardware **CPU basic** (free).
2. Upload to the Space's root: `app/app.py`, `app/requirements.txt`, `configs/demo.yaml` (as
   `demo.yaml`) and the exported `inference.pt`. The app finds `demo.yaml` and `inference.pt`
   next to itself; `requirements.txt` installs this repository as the `mamg` package.
3. The Space builds and starts on its own. Keep it private, or add the not-a-medical-device
   notice to its description if you make it public.
