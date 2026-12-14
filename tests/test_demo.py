"""Demo inference (mamg.demo): a tiny gated model trained on the SYNTHETIC fixture, exported to an
inference checkpoint, and queried with full, partial and empty questionnaires."""
import numpy as np
import pytest
import torch
from PIL import Image

from mamg.demo import Predictor, display_value, export_inference_checkpoint
from mamg.train import train


@pytest.fixture(scope="module")
def predictor(synth_cfg_module, tmp_path_factory):
    synth_cfg = synth_cfg_module
    res = train(synth_cfg, "gated", seed=1)
    out = export_inference_checkpoint(res["best_ckpt"], tmp_path_factory.mktemp("demo") / "inference.pt")
    return Predictor(out), synth_cfg, out


@pytest.fixture(scope="module")
def synth_cfg_module(base_cfg, tmp_path_factory):
    from fixtures.make_synthetic import make, synthetic_cfg
    data = tmp_path_factory.mktemp("synthetic_demo_data")
    make(data, n_patients=60, seed=0)
    return synthetic_cfg(base_cfg, data, tmp_path_factory.mktemp("synthetic_demo_runs"))


def _image(seed=0, size=96):
    rng = np.random.default_rng(seed)
    return Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8))


def test_inference_checkpoint_loads_without_pickled_objects(predictor):
    p, _, path = predictor
    ck = torch.load(path, map_location="cpu", weights_only=True)      # raises if anything is pickled
    assert set(ck) == {"model", "config", "preprocessor", "run_name", "model_name"}
    assert p.model_name == "gated" and p.run_name.startswith("gated_s1_")


def test_prediction_is_a_distribution_with_gate_and_reference(predictor):
    p, _, _ = predictor
    field = p.categorical_fields[0]
    r = p.predict(_image(), {field: p.options(field)[0], p.continuous_fields[0]: 50.0}, heatmap=False)
    assert set(r["probs"]) == set(p.classes)
    assert sum(r["probs"].values()) == pytest.approx(1.0, abs=1e-5)
    assert sum(r["image_only_probs"].values()) == pytest.approx(1.0, abs=1e-5)
    assert r["pred"] == max(r["probs"], key=r["probs"].get)
    assert 0.0 < r["gate"] < 1.0
    assert 0.0 < r["missing_fraction"] < 1.0
    mal = sum(r["probs"][c] for c in p.malignant)
    assert r["malignant_probability"] == pytest.approx(mal)


def test_empty_questionnaire_is_fully_missing_and_matches_dataset_encoding(predictor):
    p, _, _ = predictor
    r = p.predict(_image(), {}, heatmap=False)
    assert r["missing_fraction"] == pytest.approx(1.0)
    enc = p._encode({f: "" for f in p.categorical_fields})
    assert torch.all(enc["cat"] == 0)                   # "not recorded" -> reserved index 0
    assert torch.all(enc["cont_missing"] == 1)


def test_unknown_field_is_rejected_and_heatmap_has_image_shape(predictor):
    p, cfg, _ = predictor
    with pytest.raises(KeyError):
        p.predict(_image(), {"not_a_field": "x"}, heatmap=False)
    r = p.predict(_image(), {}, heatmap=True)
    size = int(cfg["image"]["size"])
    assert r["heatmap"].shape == (size, size, 3) and r["heatmap"].dtype == np.uint8


def test_display_values_are_readable():
    dcfg = {"value_labels": {"TRUE": "Yes", "UNK": "Don't know"}}
    assert display_value("TRUE", dcfg) == "Yes"
    assert display_value("UNK", dcfg) == "Don't know"
    assert display_value("2.0", dcfg) == "2"
    assert display_value("BRAZIL", dcfg) == "Brazil"


def test_gradio_interface_builds(predictor):
    pytest.importorskip("gradio")
    import importlib.util
    from pathlib import Path
    spec = importlib.util.spec_from_file_location("mamg_app", Path(__file__).resolve().parents[1] / "app" / "app.py")
    app = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(app)
    from mamg.demo import load_demo_cfg
    dcfg = load_demo_cfg(Path(__file__).resolve().parents[1] / "configs" / "demo.yaml")
    p, _, _ = predictor
    dcfg = {**dcfg, "field_labels": {}, "class_names": {c: c for c in p.classes}}
    demo = app.build_demo(p, dcfg)
    assert demo is not None
