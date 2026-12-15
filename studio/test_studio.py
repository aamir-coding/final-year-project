"""Exercise the public casebook and, if installed, the trained CPU export."""
import base64
import csv
import json
import unittest
from pathlib import Path

from inference import Lab, ROOT, RUN, RATES, decode_photo

WEB = Path(__file__).parent / "web"
DATA = json.loads((WEB / "cases.js").read_text(encoding="utf-8").split("=", 1)[1].strip().rstrip(";"))
WEIGHTS = ROOT / "checkpoints" / RUN / "inference.pt"


class PresentationTests(unittest.TestCase):
    def test_replays(self):
        self.assertEqual(DATA["run"], RUN)
        self.assertEqual(len(DATA["fields"]), 21)
        self.assertEqual(len(DATA["cases"]), 6)
        self.assertEqual(set(c["truth"] for c in DATA["cases"]), set(DATA["classes"]))
        for case in DATA["cases"]:
            self.assertAlmostEqual(sum(case["reference"].values()), 1, places=5)
            for rate in RATES:
                level = case["levels"][str(rate)]
                self.assertAlmostEqual(sum(level["scores"].values()), 1, places=5)
                self.assertTrue(0 <= level["gate"] <= 1)
                self.assertEqual(len(set(level["hidden"])), int(rate * case["recorded"] / 100 + .5))
                self.assertTrue(level["map"].startswith("data:image/png;base64,"))
        second = DATA["cases"][1]["levels"]
        winners = [max(v["scores"], key=v["scores"].get) for v in [second["0"], second["50"]]]
        self.assertEqual(winners, ["BCC", "ACK"])

    def test_aggregate_scores(self):
        expected = {}
        for split in ["val", "test"]:
            with (ROOT / "results/paper" / f"results_{split}.csv").open(encoding="utf-8-sig") as src:
                for row in csv.DictReader(src):
                    if row["grid"] != "main" or row["metric"] not in {
                        "macro_f1", "balanced_accuracy", "malignant_sensitivity"
                    }:
                        continue
                    expected[split,row["grid"],row["model"],row["subset"],row["metric"],
                             int(float(row["missingness"])*100)] = (float(row["mean"]),float(row["std"]))
        self.assertEqual(len(DATA["metrics"]), 192)
        for split,model,subset,metric,rate,mean,sd in DATA["metrics"]:
            self.assertEqual(expected[split,"main",model,subset,metric,rate], (mean, sd))

    def test_invalid_images(self):
        for image in [None, "@@", base64.b64encode(b"invalid").decode()]:
            with self.assertRaises(ValueError):
                decode_photo(image)


@unittest.skipUnless(WEIGHTS.is_file(), "Real checkpoint is local only")
class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lab = Lab(WEIGHTS)

    def test_answers(self):
        self.assertEqual(self.lab.schema, DATA["fields"])
        for bad in [None, {"patient_id": 2}, {"age": -3}, {"age": True},
                    {"age": float("nan")}, {"grew": "INVALID"}]:
            with self.assertRaises(ValueError):
                self.lab.validate(bad)
        self.assertEqual(self.lab.validate({"grew": "UNK", "age": None}), {"grew": "UNK"})

    def test_live_reference(self):
        image = DATA["cases"][0]["photo"].split(",")[1]
        empty = self.lab.upload({"image": image})
        partial = self.lab.upload({"image": image, "answers": {"age": 45, "grew": "UNK"}})
        self.assertEqual(empty["recorded"], 0)
        self.assertEqual(partial["recorded"], 2)
        self.assertEqual(len(partial["levels"]["50"]["hidden"]), 1)
        self.assertEqual(empty["levels"]["0"]["scores"], empty["levels"]["50"]["scores"])
        for key in DATA["classes"]:
            self.assertAlmostEqual(empty["reference"][key], partial["reference"][key], places=6)
        self.assertTrue(empty["levels"]["0"]["gate"] > 0)


if __name__ == "__main__":
    unittest.main()
