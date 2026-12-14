"""MAMG demo: upload a lesion photo, answer any of the questionnaire items, and see the
prediction, the gate value and a Grad-CAM++ heatmap.

    python app/app.py                         # checkpoint from configs/demo.yaml + your paths config
    python app/app.py --ckpt path/to/inference.pt --port 7860

The checkpoint must be an inference checkpoint (python -m mamg.demo --export best.pt --out inference.pt).
Research prototype for a student project; it is not a medical device and gives no diagnosis.
"""
from __future__ import annotations

import argparse
import os
from pathlib import Path

import gradio as gr

from mamg.config import load_config
from mamg.demo import Predictor, display_value, load_demo_cfg

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent          # the repository, when the app runs from app/ inside it

INTRO = """
# Missingness-aware skin lesion classifier

Upload a smartphone photo of a skin lesion and fill in as much or as little of the patient
questionnaire as you have. Unanswered questions stay **Not recorded**, exactly as they were
missing in the training data. The model (MAMG) adds the questionnaire's contribution to the
image through a learned **gate**: at a gate value of 0 the prediction is the image-only one.

*Research prototype from a B.Tech project, trained on PAD-UFES-20. It is not a medical device
and must not be used to diagnose anyone.*
"""


def default_demo_config() -> Path:
    """configs/demo.yaml in the repository, or demo.yaml next to app.py (a Hugging Face Space)."""
    for p in (ROOT / "configs" / "demo.yaml", HERE / "demo.yaml"):
        if p.exists():
            return p
    raise SystemExit("demo.yaml not found (looked in configs/ and next to app.py)")


def default_checkpoint(dcfg: dict) -> Path:
    """MAMG_CHECKPOINT if set; else inference.pt next to app.py (a Space); else the checkpoint
    folder from configs/local.yaml (or default.yaml) in the repository."""
    env = os.environ.get("MAMG_CHECKPOINT")
    if env:
        return Path(env)
    if (HERE / "inference.pt").exists():
        return HERE / "inference.pt"
    cfg_path = ROOT / "configs" / ("local.yaml" if (ROOT / "configs" / "local.yaml").exists() else "default.yaml")
    if not cfg_path.exists():
        raise SystemExit("no checkpoint: set MAMG_CHECKPOINT or put inference.pt next to app.py")
    ckpt_dir = Path(load_config(cfg_path)["paths"]["checkpoints_dir"])
    if not ckpt_dir.is_absolute():
        ckpt_dir = ROOT / ckpt_dir
    return ckpt_dir / dcfg["checkpoint_run"] / "inference.pt"


def build_demo(predictor: Predictor, dcfg: dict) -> gr.Blocks:
    not_recorded = dcfg["not_recorded_label"]
    labels, names = dcfg["field_labels"], dcfg["class_names"]
    choice_maps = {f: {display_value(v, dcfg): v for v in predictor.options(f)}
                   for f in predictor.categorical_fields}

    def run(image, *values):
        if image is None:
            raise gr.Error("Upload a photo first.")
        n_cat = len(predictor.categorical_fields)
        answers = {}
        for f, v in zip(predictor.categorical_fields, values[:n_cat]):
            if v and v != not_recorded:
                answers[f] = choice_maps[f][v]
        for f, v in zip(predictor.continuous_fields, values[n_cat:]):
            if v is not None:
                answers[f] = float(v)
        r = predictor.predict(image, answers, heatmap=True, alpha=float(dcfg["heatmap_alpha"]))
        probs = {names[c]: p for c, p in r["probs"].items()}
        summary = [f"**Most likely:** {names[r['pred']]} ({r['probs'][r['pred']]:.1%})",
                   f"**Probability of a malignant lesion (BCC, MEL or SCC):** {r['malignant_probability']:.1%}",
                   f"**Questionnaire answered:** {1 - r['missing_fraction']:.0%} of "
                   f"{len(predictor.categorical_fields) + len(predictor.continuous_fields)} questions"]
        if r["gate"] is not None:
            ref = r["image_only_probs"]
            top_ref = max(ref, key=ref.get)
            summary += [f"**Gate value:** {r['gate']:.2f} (0 = image only, 1 = full questionnaire contribution)",
                        f"**Same network with the gate at 0 (image only):** {names[top_ref]} ({ref[top_ref]:.1%})"]
        return probs, "\n\n".join(summary), r["heatmap"]

    with gr.Blocks(title="MAMG skin lesion demo") as demo:
        gr.Markdown(INTRO)
        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Lesion photo", height=320)
                with gr.Accordion("Patient questionnaire (optional; leave anything as Not recorded)", open=True):
                    cat_inputs = [gr.Dropdown([not_recorded, *choice_maps[f]], value=not_recorded,
                                              label=labels.get(f, f)) for f in predictor.categorical_fields]
                    cont_inputs = [gr.Number(value=None, label=labels.get(f, f), minimum=0)
                                   for f in predictor.continuous_fields]
                with gr.Row():
                    clear = gr.Button("Clear questionnaire")
                    go = gr.Button("Predict", variant="primary")
            with gr.Column():
                probs = gr.Label(num_top_classes=int(dcfg["top_k"]), label="Class probabilities")
                summary = gr.Markdown()
                heat = gr.Image(label="Grad-CAM++: regions that drove the prediction", height=320)
        go.click(run, inputs=[image, *cat_inputs, *cont_inputs], outputs=[probs, summary, heat])
        clear.click(lambda: [not_recorded] * len(cat_inputs) + [None] * len(cont_inputs),
                    outputs=[*cat_inputs, *cont_inputs])
        gr.Markdown(f"Model: `{predictor.run_name}`, chosen by validation macro-F1 among three training seeds.")
    return demo


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--demo-config", default=None, help="default: configs/demo.yaml, or demo.yaml next to app.py")
    ap.add_argument("--ckpt", default=None, help="inference checkpoint (default: from the configs)")
    ap.add_argument("--port", type=int, default=int(os.environ.get("GRADIO_SERVER_PORT", 7860)))
    ap.add_argument("--host", default=os.environ.get("GRADIO_SERVER_NAME", "127.0.0.1"),
                    help="0.0.0.0 to serve on the network (a Hugging Face Space sets GRADIO_SERVER_NAME)")
    a = ap.parse_args(argv)
    dcfg = load_demo_cfg(a.demo_config or default_demo_config())
    ckpt = Path(a.ckpt) if a.ckpt else default_checkpoint(dcfg)
    if not ckpt.exists():
        raise SystemExit(f"{ckpt} not found. Create it with:\n  python -m mamg.demo --export "
                         f"<checkpoints>/{dcfg['checkpoint_run']}/best.pt --out {ckpt}")
    build_demo(Predictor(ckpt, device=dcfg["device"]), dcfg).launch(server_name=a.host, server_port=a.port)


if __name__ == "__main__":
    main()
