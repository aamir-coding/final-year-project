"""Single-image inference for the demo app: a photo plus any questionnaire answers ->
class probabilities, the gate value, and a Grad-CAM++ heatmap.

The model, its training-time preprocessor and its configuration all come from one
checkpoint, so the demo needs no dataset, split file or network access. An unanswered
question is passed exactly like a missing value in the dataset (reserved index 0 or the
continuous missing flag), so an empty questionnaire is a valid input.
"""
from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml
from PIL import Image

from .data import TabularPreprocessor, build_transforms
from .masking import missingness_ratio
from .models import build_model, gradcam_target_layer
from .xai_eval import FixedMetadata


INFERENCE_KEYS = ("model", "config", "preprocessor", "run_name", "model_name")


def load_demo_cfg(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def export_inference_checkpoint(train_ckpt: str | Path, out: str | Path) -> Path:
    """Keep only what inference needs (weights, config, preprocessor). The result holds plain
    tensors, dicts, lists and numbers, so it loads with torch.load(weights_only=True): a demo
    never has to unpickle arbitrary objects, and the file is about a third of the size."""
    ck = torch.load(train_ckpt, map_location="cpu", weights_only=False)  # a training checkpoint of ours
    slim = {k: ck[k] for k in INFERENCE_KEYS}
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(slim, out)
    torch.load(out, map_location="cpu", weights_only=True)               # verify it loads safely
    return out


class Predictor:
    def __init__(self, ckpt_path: str | Path, device: str = "cpu"):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=True)   # inference checkpoint only
        cfg = copy.deepcopy(ck["config"])
        cfg["model"]["pretrained"] = False      # the trained weights are loaded below; no download
        self.cfg, self.run_name, self.model_name = cfg, ck["run_name"], ck["model_name"]
        self.classes, self.malignant = list(cfg["data"]["classes"]), list(cfg["data"]["malignant"])
        self.pre = TabularPreprocessor.from_state_dict(ck["preprocessor"])
        self.device = torch.device(device)
        model = build_model(self.model_name, cfg, self.pre.cat_cardinalities, len(self.pre.continuous),
                            cat_modes=self.pre.cat_modes)
        model.load_state_dict(ck["model"])
        self.model = model.to(self.device).eval()
        self.transform = build_transforms(cfg, train=False)

    # ------------------------------------------------------------------ questionnaire
    @property
    def categorical_fields(self) -> list[str]:
        return list(self.pre.categorical)

    @property
    def continuous_fields(self) -> list[str]:
        return list(self.pre.continuous)

    def options(self, field: str) -> list[str]:
        """Answers seen in training for a categorical field (canonical spelling)."""
        return sorted(self.pre.vocab[field], key=lambda v: (not _is_number(v), _sort_key(v)))

    def _encode(self, answers: dict) -> dict[str, torch.Tensor]:
        row = {}
        for f in self.categorical_fields:
            v = answers.get(f)
            row[f] = "" if v is None or str(v).strip() == "" else str(v)
        for f in self.continuous_fields:
            v = answers.get(f)
            row[f] = "" if v is None or (isinstance(v, float) and np.isnan(v)) or str(v).strip() == "" else str(v)
        unknown = set(answers) - set(row)
        if unknown:
            raise KeyError(f"unknown questionnaire fields: {sorted(unknown)}")
        tab = self.pre.transform(pd.DataFrame([row]))
        return {k: torch.from_numpy(v).to(self.device) for k, v in tab.items()}

    # ------------------------------------------------------------------ prediction
    def predict(self, image: Image.Image, answers: dict | None = None, heatmap: bool = True,
                alpha: float = 0.45) -> dict:
        """Returns probabilities per class, the predicted class, the summed malignant
        probability, the gate and missing fraction (gated model), the same network's
        prediction with the gate forced to 0 (image-only reference), and optionally a
        Grad-CAM++ overlay (uint8 RGB array) for the predicted class."""
        tab = self._encode(answers or {})
        x = self.transform(image.convert("RGB")).unsqueeze(0).to(self.device)
        cat, cont, cmiss = tab["cat"], tab["cont"], tab["cont_missing"]
        with torch.no_grad():
            logits, aux = self.model(x, cat, cont, cmiss)
            probs = torch.softmax(logits.float(), 1)[0].cpu().numpy()
            ref = None
            if "gate" in aux:
                ref_logits, _ = self.model(x, cat, cont, cmiss, gate_override=0.0)
                ref = torch.softmax(ref_logits.float(), 1)[0].cpu().numpy()
        pred = int(probs.argmax())
        out = {
            "probs": dict(zip(self.classes, probs.tolist())),
            "pred": self.classes[pred],
            "malignant_probability": float(sum(probs[self.classes.index(c)] for c in self.malignant)),
            "missing_fraction": float(missingness_ratio(cat, cmiss)[0]),
            "gate": float(aux["gate"][0]) if "gate" in aux else None,
            "image_only_probs": dict(zip(self.classes, ref.tolist())) if ref is not None else None,
        }
        if heatmap:
            out["heatmap"] = self._gradcam(x, cat, cont, cmiss, pred, alpha)
        return out

    def _gradcam(self, x, cat, cont, cmiss, target: int, alpha: float) -> np.ndarray:
        from pytorch_grad_cam import GradCAMPlusPlus
        from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
        wrapper = FixedMetadata(self.model).eval()
        wrapper.set_meta(cat, cont, cmiss)
        with GradCAMPlusPlus(model=wrapper, target_layers=[gradcam_target_layer(self.model, self.cfg)]) as cam:
            sal = cam(input_tensor=x, targets=[ClassifierOutputTarget(target)])[0]
        im = self.cfg["image"]
        rgb = x[0].cpu().numpy() * np.array(im["std"]).reshape(3, 1, 1) + np.array(im["mean"]).reshape(3, 1, 1)
        rgb = np.clip(rgb, 0, 1).transpose(1, 2, 0)
        heat = _jet(sal)
        return (255 * np.clip((1 - alpha) * rgb + alpha * heat, 0, 1)).astype(np.uint8)


def _jet(v: np.ndarray) -> np.ndarray:
    """Map values in [0, 1] to RGB with matplotlib's 'jet' colour map."""
    from matplotlib import colormaps
    return colormaps["jet"](np.clip(v, 0, 1))[..., :3]


def _is_number(v: str) -> bool:
    try:
        float(v)
        return True
    except ValueError:
        return False


def _sort_key(v: str):
    return float(v) if _is_number(v) else v


def display_value(v: str, dcfg: dict) -> str:
    """Readable label for a canonical answer ('TRUE' -> 'Yes', '2.0' -> '2', 'BRAZIL' -> 'Brazil')."""
    labels = dcfg.get("value_labels") or {}
    if v in labels:
        return labels[v]
    if _is_number(v):
        f = float(v)
        return str(int(f)) if f.is_integer() else str(f)
    return v.replace("_", " ").title()


def main(argv=None) -> None:
    import argparse
    ap = argparse.ArgumentParser(description="Export a training checkpoint for the demo app.")
    ap.add_argument("--export", required=True, help="training checkpoint (best.pt)")
    ap.add_argument("--out", required=True, help="inference checkpoint to write")
    a = ap.parse_args(argv)
    print("wrote", export_inference_checkpoint(a.export, a.out))


if __name__ == "__main__":
    main()
