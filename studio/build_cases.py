"""Build the portable presentation data from six public validation samples."""
import csv
import json
from pathlib import Path
from PIL import Image
from inference import ROOT, Lab, RUN, RATES

SAMPLES = ["45_66_822", "781_1474_517", "641_1211_321", "735_1391_683", "59_46_537", "377_1580_429"]


def rows(path):
    with (ROOT / path).open(encoding="utf-8-sig", newline="") as src:
        yield from csv.DictReader(src)


def build():
    engine = Lab()
    valid = {r["img_id"]: r["diagnostic"] for r in rows("splits/split_seed42.csv") if r["split"] == "val"}
    metadata = {r["img_id"]: r for r in rows("data/raw/metadata.csv")}
    validation = {(r["img_id"], int(100 * float(r["missingness"]))): r for r in
                  rows(f"results/eval/{RUN}_val_predictions.csv") if int(r["mask_seed"]) == 0}
    cases = []
    for key in SAMPLES:
        name = "PAT_" + key + ".png"
        row = metadata[name]
        assert valid[name] == row["diagnostic"]
        values = {f: row[f].replace("BRASIL", "BRAZIL") for f in engine.fields}
        with Image.open(ROOT / "data/processed" / name) as photo:
            case = engine.run(photo, values, name)
        case["truth"] = valid[name]
        for rate in RATES:
            result = case["levels"][str(rate)]
            reference = validation[name, rate]
            scores = result["scores"]
            assert abs(sum(scores.values()) - 1.0) < 1e-5
            assert int(reference["y_pred"]) == engine.model.classes.index(max(scores, key=scores.get))
            error = max(abs(p - float(reference["p_" + k])) for k, p in scores.items())
            assert error < .02, (name, rate, error)  # historical CUDA AMP vs CPU float32
            assert abs(result["gate"] - float(reference["gate"])) < .01
            print(key, rate, max(scores, key=scores.get), round(max(scores.values()), 3), round(error, 5))
        cases.append(case)
    data = {"run": RUN, "classes": engine.settings["class_names"], "fields": engine.schema,
            "malignant": engine.model.malignant, "cases": cases, "metrics": []}
    for split in ("val", "test"):
        for r in rows(f"results/paper/results_{split}.csv"):
            if r["grid"] == "main" and r["metric"] in ("macro_f1", "balanced_accuracy", "malignant_sensitivity"):
                data["metrics"].append([split, r["model"], r["subset"], r["metric"],
                                        round(float(r["missingness"]) * 100), float(r["mean"]), float(r["std"])])
    assert len(data["metrics"]) == 192
    (Path(__file__).parent / "web" / "cases.js").write_text(
        "window.CASEBOOK=" + json.dumps(data, ensure_ascii=True, allow_nan=False, separators=(",", ":")) + ";\n",
        encoding="utf-8")


if __name__ == "__main__":
    build()
