"""Inference shared by the local app, Streamlit, and the offline case builder."""
import base64
import binascii
import io
import math
import os
import sys
import threading
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
RUN = "gated_s3_1bd64f00"
RATES = (0, 10, 30, 50)
MAX_BYTES = 6 * 1024 * 1024
MAX_PIXELS = 16_000_000


def png(image):
    stream = io.BytesIO()
    image.save(stream, format="PNG")
    return "data:image/png;base64," + base64.b64encode(stream.getvalue()).decode("ascii")


def decode_photo(encoded):
    from PIL import Image, ImageOps
    if not isinstance(encoded, str) or len(encoded) > MAX_BYTES * 4 // 3 + 4:
        raise ValueError("Choose a JPEG or PNG up to 6 MiB.")
    try:
        raw = base64.b64decode(encoded, validate=True)
        if len(raw) > MAX_BYTES:
            raise ValueError
        with Image.open(io.BytesIO(raw), formats=["JPEG", "PNG"]) as im:
            if im.width * im.height > MAX_PIXELS or getattr(im, "n_frames", 1) > 1:
                raise ValueError
            return ImageOps.exif_transpose(im).convert("RGB")
    except (OSError, ValueError, SyntaxError, binascii.Error, Image.DecompressionBombError) as exc:
        raise ValueError("Choose a valid, single JPEG or PNG up to 6 MiB and 16 megapixels.") from exc


class Lab:
    def __init__(self, checkpoint=None):
        import torch
        from mamg.demo import Predictor, load_demo_cfg, display_value
        torch.set_num_threads(max(1, min(4, os.cpu_count() or 1)))
        self.lock = threading.Lock()  # Grad-CAM installs temporary hooks on the shared network.
        self.settings = load_demo_cfg(ROOT / "configs/demo.yaml")
        checkpoint = checkpoint or os.environ.get("MAMG_CHECKPOINT") or ROOT / "checkpoints" / RUN / "inference.pt"
        self.model = Predictor(checkpoint)
        if self.model.model_name != "gated" or self.model.run_name != RUN:
            raise ValueError("Expected the main gated seed 3 inference export.")
        self.fields = self.model.categorical_fields + self.model.continuous_fields
        self.schema = []
        for name in self.fields:
            field = {"key": name, "label": self.settings["field_labels"][name]}
            if name in self.model.categorical_fields:
                field["choices"] = [[v, display_value(v, self.settings)] for v in self.model.options(name)]
            self.schema.append(field)

    def validate(self, answers):
        if not isinstance(answers, dict) or set(answers) - set(self.fields):
            raise ValueError("Unexpected questionnaire field.")
        clean = {}
        for name, v in answers.items():
            if v is None or v == "":
                continue
            if name in self.model.categorical_fields:
                if not isinstance(v, str) or v not in self.model.options(name):
                    raise ValueError("Choose a listed option for " + name + ".")
            elif (type(v) not in (int, float) or not 0 <= v <= 1e6 or not math.isfinite(v)):
                raise ValueError("Check the numeric value of " + name + ".")
            clean[name] = v
        return clean

    def upload(self, packet):
        if not isinstance(packet, dict):
            raise ValueError("Missing image.")
        answers = self.validate(packet.get("answers", {}))
        return self.run(decode_photo(packet.get("image")), answers, "uploaded-photo")

    def run(self, photo, answers, image_key):
        from PIL import Image
        from mamg.data import stable_key
        from mamg.masking import keyed_field_mask, observed_fields
        from torchvision.transforms import functional as F
        with self.lock:
            model = self.model
            encoded = model._encode(answers)
            avail = observed_fields(encoded["cat"], encoded["cont_missing"])
            size = int(model.cfg["image"]["size"])
            rgb = photo.convert("RGB")
            crop = F.center_crop(F.resize(rgb, size), [size, size])
            case = {"photo": png(crop), "recorded": int(avail.sum()), "levels": {}}
            for percent in RATES:
                mask = keyed_field_mask([stable_key(image_key)], len(self.fields), percent / 100,
                                        seed=0, observed=avail, pool="observed")[0].tolist()
                hidden = [k for k, removed in zip(self.fields, mask) if removed]
                kept = {k: v for k, v in answers.items() if k not in hidden}
                out = model.predict(rgb, kept, heatmap=True, alpha=self.settings["heatmap_alpha"])
                if percent == 0:
                    case["reference"] = out["image_only_probs"]
                case["levels"][str(percent)] = {
                    "scores": out["probs"], "gate": out["gate"], "hidden": hidden,
                    "map": png(Image.fromarray(out["heatmap"])),
                }
            return case
