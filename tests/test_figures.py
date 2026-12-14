"""Paper tables (mamg.figures): seed aggregation, per-run drops and run-name parsing."""
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from mamg.figures import drop_table, grid_name, parse_run, per_class_table, results_table, xai_gain_table

PCFG = {"main_config_hash": "aaaa1111", "ablation_config_hash": "bbbb2222"}


def _summ():
    rows = []
    for model, seed, h, f1s in [("late", 1, "aaaa1111", (0.70, 0.60)), ("late", 2, "aaaa1111", (0.74, 0.62)),
                                ("gated", 1, "aaaa1111", (0.68, 0.66)), ("gated", 1, "bbbb2222", (0.60, 0.59))]:
        for rate, v in zip((0.0, 0.5), f1s):
            rows.append({"run_name": f"{model}_s{seed}_{h}", "model": model, "split": "val", "subset": "all",
                         "missingness": rate, "metric": "macro_f1", "mean": v, "std": 0.0, "n_mask_seeds": 1,
                         "seed": seed, "config_hash": h})
    return pd.DataFrame(rows)


def test_synthetic_outputs_never_go_to_results_or_figures(synth_cfg):
    from mamg.figures import output_locations
    pcfg = {**PCFG, "figure_dir": "figures", "table_dir": "results/paper"}
    res, fig_dir, tab_dir = output_locations(synth_cfg, pcfg)
    synth_root = Path(synth_cfg["paths"]["synthetic_results_dir"])
    for p in (res, fig_dir, tab_dir):
        assert synth_root in p.parents or p == synth_root, p


def test_parse_run():
    assert parse_run("gated_s3_1bd64f00") == {"model": "gated", "seed": 3, "config_hash": "1bd64f00"}
    with pytest.raises(ValueError):
        parse_run("gated_seed3")


def test_grid_name_keeps_the_gate_variant_apart_from_the_main_grid():
    pcfg = {**PCFG, "no_ratio_config_hash": "cccc3333"}
    assert [grid_name(h, pcfg) for h in ("aaaa1111", "bbbb2222", "cccc3333", "dddd4444")] == \
        ["main", "ablation", "no_ratio", "other"]
    assert grid_name("cccc3333", PCFG) == "other"      # optional key: older paper configs still work


def test_results_table_averages_over_seeds_within_each_grid():
    t = results_table(_summ(), PCFG).set_index(["grid", "model", "missingness"])
    assert t.loc[("main", "late", 0.0), "mean"] == pytest.approx(0.72)
    assert t.loc[("main", "late", 0.0), "std"] == pytest.approx(np.std([0.70, 0.74], ddof=1))
    assert t.loc[("main", "late", 0.0), "n_seeds"] == 2
    assert t.loc[("ablation", "gated", 0.0), "mean"] == pytest.approx(0.60)   # not mixed with the main grid
    assert t.loc[("main", "gated", 0.0), "mean"] == pytest.approx(0.68)


def test_drop_table_takes_per_run_drops_before_averaging():
    d = drop_table(_summ(), PCFG).set_index(["grid", "model"])
    assert d.loc[("main", "late"), "mean"] == pytest.approx(np.mean([0.10, 0.12]))
    assert d.loc[("main", "gated"), "mean"] == pytest.approx(0.02)
    assert d.loc[("ablation", "gated"), "mean"] == pytest.approx(0.01)


def test_xai_gain_is_paired_per_image_and_signed_by_faithfulness(tmp_path):
    (tmp_path / "xai").mkdir()
    rows = []
    for i, (ins, ins_r, dele, dele_r) in enumerate([(0.6, 0.5, 0.2, 0.3), (0.5, 0.6, 0.4, 0.3)]):
        rows.append({"run_name": "gated_s1_aaaa1111", "missingness": 0.0, "img_id": f"i{i}",
                     "insertion_auc": ins, "insertion_auc_random": ins_r,
                     "deletion_auc": dele, "deletion_auc_random": dele_r})
    pd.DataFrame(rows).to_csv(tmp_path / "xai" / "gated_s1_aaaa1111_faithfulness.csv", index=False)
    pd.DataFrame([{**r, "run_name": "late_s1_bbbb2222"} for r in rows]).to_csv(
        tmp_path / "xai" / "late_s1_bbbb2222_faithfulness.csv", index=False)       # ablation: excluded
    t = xai_gain_table(tmp_path, PCFG).set_index("measure")
    assert set(t["model"]) == {"gated"}
    assert t.loc["insertion_gain", "mean_gain"] == pytest.approx(0.0)          # +0.1 and -0.1
    assert t.loc["insertion_gain", "share_positive"] == pytest.approx(0.5)
    assert t.loc["deletion_gain", "mean_gain"] == pytest.approx(0.0)           # random - saliency: +0.1, -0.1
    assert t.loc["deletion_gain", "share_positive"] == pytest.approx(0.5)


def test_per_class_table_averages_mask_seeds_then_training_seeds(tmp_path):
    (tmp_path / "eval").mkdir()
    for seed, vals in [(1, (0.5, 0.7)), (2, (0.9, 0.9))]:          # two mask seeds at rate 0.5
        run = f"gated_s{seed}_aaaa1111"
        rows = [{"run_name": run, "split": "test", "subset": "all", "missingness": 0.5, "mask_seed": m,
                 "metric": met, "value": v} for m, v in enumerate(vals) for met in ("recall_MEL", "macro_f1")]
        pd.DataFrame(rows).to_csv(tmp_path / "eval" / f"{run}_test_sweep.csv", index=False)
    t = per_class_table(tmp_path, "test", PCFG)
    assert set(t["metric"]) == {"recall_MEL"}                      # only per-class recalls
    row = t.set_index(["grid", "model", "metric"]).loc[("main", "gated", "recall_MEL")]
    assert row["mean"] == pytest.approx(np.mean([0.6, 0.9]))
    assert row["std"] == pytest.approx(np.std([0.6, 0.9], ddof=1))
    assert row["n_seeds"] == 2


def test_xai_gain_ci_averages_seeds_per_image_and_bootstraps_patients(tmp_path):
    from mamg.figures import xai_gain_ci_table
    (tmp_path / "xai").mkdir()
    (tmp_path / "eval").mkdir()
    imgs = [f"i{k}" for k in range(6)]
    pd.DataFrame({"img_id": imgs, "patient_id": ["p0", "p0", "p1", "p2", "p3", "p3"]}).to_csv(
        tmp_path / "eval" / "gated_s1_aaaa1111_val_predictions.csv", index=False)
    for seed, gain in [(1, 0.10), (2, 0.30)]:                  # per-image mean over seeds = 0.20
        rows = [{"run_name": f"gated_s{seed}_aaaa1111", "model": "gated", "missingness": 0.0, "img_id": i,
                 "insertion_auc": 0.5 + gain, "insertion_auc_random": 0.5,
                 "deletion_auc": 0.3 - gain, "deletion_auc_random": 0.3} for i in imgs]
        pd.DataFrame(rows).to_csv(tmp_path / "xai" / f"gated_s{seed}_aaaa1111_faithfulness.csv", index=False)
    pd.DataFrame([{**r, "run_name": "gated_s1_bbbb2222", "insertion_auc": 0.0} for r in rows]).to_csv(
        tmp_path / "xai" / "gated_s1_bbbb2222_faithfulness.csv", index=False)   # ablation: excluded
    ev = {"bootstrap_group": "patient_id", "ci_level": 0.95, "bootstrap_resamples": 200, "bootstrap_seed": 0}
    t = xai_gain_ci_table(tmp_path, PCFG, ev).set_index("measure")
    for k in ("insertion_gain", "deletion_gain"):
        assert t.loc[k, "mean_gain"] == pytest.approx(0.20)
        assert t.loc[k, "n_seeds"] == 2 and t.loc[k, "n_images"] == 6
        assert t.loc[k, "ci_low"] == pytest.approx(0.20) and t.loc[k, "ci_high"] == pytest.approx(0.20)
