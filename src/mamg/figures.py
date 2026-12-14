"""Figures and tables for the paper, built from committed CSVs.

    python -m mamg.figures --config configs/local.yaml --split val           # CSV-based figures + tables
    python -m mamg.figures --config configs/local.yaml --split test
    python -m mamg.figures --config configs/local.yaml --heatmaps --ckpt-dir <checkpoints folder>

Inputs: results/eval/*_<split>_summary.csv, results/compare/*_<split>.csv, results/xai/*_faithfulness.csv,
results/efficiency.csv. Settings (hashes, plotting order, rates) live in configs/paper.yaml, which
training never reads. Grad-CAM++ overlays use VALIDATION images only and run on the CPU by default.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

RUN_RE = re.compile(r"^(?P<model>[a-z]+)_s(?P<seed>\d+)_(?P<hash>[0-9a-f]+)$")
PALETTE = {"image": "#7f7f7f", "impute": "#e69f00", "late": "#0072b2", "gated": "#d55e00"}
ABLATION_STYLE = {"linestyle": "--", "marker": "s"}
NO_RATIO_STYLE = {"linestyle": ":", "marker": "^"}


def load_paper_cfg(path: str | Path) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def parse_run(run_name: str) -> dict:
    m = RUN_RE.match(run_name)
    if not m:
        raise ValueError(f"unexpected run name {run_name!r}")
    return {"model": m["model"], "seed": int(m["seed"]), "config_hash": m["hash"]}


def load_summaries(results_dir: Path, split: str) -> pd.DataFrame:
    files = sorted((results_dir / "eval").glob(f"*_{split}_summary.csv"))
    if not files:
        raise FileNotFoundError(f"no {split} summaries in {results_dir / 'eval'}")
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    meta = pd.DataFrame([parse_run(r) for r in df["run_name"]])
    return pd.concat([df.drop(columns=["model"]), meta], axis=1)


def grid_name(config_hash: str, pcfg: dict) -> str:
    names = {pcfg["main_config_hash"]: "main", pcfg["ablation_config_hash"]: "ablation"}
    if pcfg.get("no_ratio_config_hash"):
        names[pcfg["no_ratio_config_hash"]] = "no_ratio"
    return names.get(config_hash, "other")


def results_table(summ: pd.DataFrame, pcfg: dict,
                  metrics=("macro_f1", "balanced_accuracy", "malignant_sensitivity", "gate_mean")) -> pd.DataFrame:
    """Mean and std over training seeds of each run's mask-seed-averaged metric."""
    s = summ[summ["metric"].isin(metrics)].copy()
    s["grid"] = s["config_hash"].map(lambda h: grid_name(h, pcfg))
    out = (s.groupby(["grid", "model", "subset", "missingness", "metric"])["mean"]
           .agg(mean="mean", std="std", n_seeds="count").reset_index())
    out["std"] = out["std"].fillna(0.0)
    return out


def drop_table(summ: pd.DataFrame, pcfg: dict, metric: str = "macro_f1") -> pd.DataFrame:
    """Per-run drop from the clean rate to the largest rate, then mean/std over seeds."""
    s = summ[summ["metric"] == metric].copy()
    s["grid"] = s["config_hash"].map(lambda h: grid_name(h, pcfg))
    lo, hi = s["missingness"].min(), s["missingness"].max()
    w = s.pivot_table(index=["grid", "model", "seed", "subset"], columns="missingness", values="mean").reset_index()
    w["drop"] = w[lo] - w[hi]
    out = w.groupby(["grid", "model", "subset"])["drop"].agg(mean="mean", std="std", n_seeds="count").reset_index()
    out["from_rate"], out["to_rate"], out["metric"] = lo, hi, metric
    return out


def per_class_table(results_dir: Path, split: str, pcfg: dict) -> pd.DataFrame:
    """Per-class recall: each run's mean over mask seeds, then mean/std over training seeds."""
    files = sorted((results_dir / "eval").glob(f"*_{split}_sweep.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df = df[df["metric"].str.startswith("recall_")]
    per_run = df.groupby(["run_name", "subset", "missingness", "metric"])["value"].mean().reset_index()
    meta = pd.DataFrame([parse_run(r) for r in per_run["run_name"]])
    per_run = pd.concat([per_run, meta], axis=1)
    per_run["grid"] = per_run["config_hash"].map(lambda h: grid_name(h, pcfg))
    out = (per_run.groupby(["grid", "model", "subset", "missingness", "metric"])["value"]
           .agg(mean="mean", std="std", n_seeds="count").reset_index())
    out["std"] = out["std"].fillna(0.0)
    return out


def load_comparisons(results_dir: Path, split: str) -> pd.DataFrame:
    files = sorted((results_dir / "compare").glob(f"*_{split}.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    a = pd.DataFrame([parse_run(r) for r in df["a_run"]]).add_prefix("a_")
    b = pd.DataFrame([parse_run(r) for r in df["b_run"]]).add_prefix("b_")
    return pd.concat([df, a, b], axis=1)


def xai_table(results_dir: Path, pcfg: dict) -> pd.DataFrame:
    files = sorted((results_dir / "xai").glob("*_faithfulness.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    auc_cols = [c for c in df.columns if c.endswith("_auc") or c.endswith("_auc_random")]
    per_run = df.groupby(["run_name", "missingness"])[auc_cols].mean().reset_index()
    meta = pd.DataFrame([parse_run(r) for r in per_run["run_name"]])
    per_run = pd.concat([per_run, meta], axis=1)
    per_run = per_run[per_run["config_hash"] == pcfg["main_config_hash"]]
    long = per_run.melt(id_vars=["model", "seed", "missingness"], value_vars=auc_cols, var_name="measure")
    out = long.groupby(["model", "missingness", "measure"])["value"].agg(mean="mean", std="std",
                                                                         n_seeds="count").reset_index()
    out["std"] = out["std"].fillna(0.0)
    return out


def xai_gain_table(results_dir: Path, pcfg: dict) -> pd.DataFrame:
    """Paired, per-image advantage of the Grad-CAM++ pixel order over the random order:
    insertion gain = insertion_auc - insertion_auc_random, deletion gain = deletion_auc_random -
    deletion_auc (both > 0 when the saliency order is more faithful). Per run: mean gain and the share
    of images with a positive gain; then mean and std over training seeds."""
    files = sorted((results_dir / "xai").glob("*_faithfulness.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    df["insertion_gain"] = df["insertion_auc"] - df["insertion_auc_random"]
    df["deletion_gain"] = df["deletion_auc_random"] - df["deletion_auc"]
    rows = []
    for (run, rate), g in df.groupby(["run_name", "missingness"]):
        meta = parse_run(run)
        if meta["config_hash"] != pcfg["main_config_hash"]:
            continue
        for k in ("insertion_gain", "deletion_gain"):
            rows.append({**meta, "missingness": rate, "measure": k, "mean_gain": g[k].mean(),
                         "share_positive": (g[k] > 0).mean(), "n_images": len(g)})
    per_run = pd.DataFrame(rows)
    out = (per_run.groupby(["model", "missingness", "measure"])
           .agg(mean_gain=("mean_gain", "mean"), std_gain=("mean_gain", "std"),
                share_positive=("share_positive", "mean"), n_seeds=("seed", "count")).reset_index())
    out["std_gain"] = out["std_gain"].fillna(0.0)
    return out


def xai_gain_ci_table(results_dir: Path, pcfg: dict, ev: dict) -> pd.DataFrame:
    """Bootstrap confidence intervals for the faithfulness gains. Every model and seed was scored
    on the same sampled validation images, so each image's gain is first averaged over the
    training seeds; patients (images of one patient are not independent) are then resampled
    `ev['bootstrap_resamples']` times. Positive gain = Grad-CAM++ order beats the random order."""
    from .stats import _resample_indices
    files = sorted((results_dir / "xai").glob("*_faithfulness.csv"))
    if not files:
        return pd.DataFrame()
    df = pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    meta = pd.DataFrame([parse_run(r) for r in df["run_name"]])
    df = pd.concat([df, meta[["seed", "config_hash"]]], axis=1)
    df = df[df["config_hash"] == pcfg["main_config_hash"]].copy()
    df["insertion_gain"] = df["insertion_auc"] - df["insertion_auc_random"]
    df["deletion_gain"] = df["deletion_auc_random"] - df["deletion_auc"]
    patients = _patient_of_image(results_dir)
    group_col = ev.get("bootstrap_group")
    alpha = (1.0 - float(ev["ci_level"])) / 2.0
    rows = []
    for (model, rate), g in df.groupby(["model", "missingness"]):
        per_image = g.groupby("img_id")[["insertion_gain", "deletion_gain"]].mean()
        groups = per_image.index.map(patients).to_numpy() if group_col else None
        if groups is not None and pd.isna(groups).any():
            raise ValueError("an XAI image has no patient id in the validation predictions")
        rng = np.random.default_rng(int(ev["bootstrap_seed"]))
        draws = {k: np.empty(int(ev["bootstrap_resamples"])) for k in per_image.columns}
        for b in range(int(ev["bootstrap_resamples"])):
            idx = _resample_indices(rng, len(per_image), groups)
            for k in per_image.columns:
                draws[k][b] = per_image[k].to_numpy()[idx].mean()
        for k in per_image.columns:
            rows.append({"model": model, "missingness": rate, "measure": k, "n_images": len(per_image),
                         "n_seeds": int(g["seed"].nunique()), "mean_gain": float(per_image[k].mean()),
                         "ci_low": float(np.quantile(draws[k], alpha)),
                         "ci_high": float(np.quantile(draws[k], 1 - alpha))})
    return pd.DataFrame(rows)


def _patient_of_image(results_dir: Path) -> dict:
    """img_id -> patient_id, read from any committed validation predictions file."""
    files = sorted((results_dir / "eval").glob("*_val_predictions.csv"))
    if not files:
        raise FileNotFoundError("no validation predictions to map images to patients")
    p = pd.read_csv(files[0], usecols=["img_id", "patient_id"]).drop_duplicates("img_id")
    return dict(zip(p["img_id"], p["patient_id"]))


# ---------------------------------------------------------------------------- plotting
def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                         "savefig.bbox": "tight"})
    return plt


def _save(fig, out: Path, dpi: int) -> list[Path]:
    out.parent.mkdir(parents=True, exist_ok=True)
    paths = [out.with_suffix(".png"), out.with_suffix(".pdf")]
    for p in paths:
        fig.savefig(p, dpi=dpi)
    return paths


def fig_masking(table: pd.DataFrame, pcfg: dict, split: str, out_dir: Path) -> list[Path]:
    plt = _plt()
    t = table[(table["metric"] == "macro_f1") & (table["grid"] == "main")]
    fig, axes = plt.subplots(1, len(pcfg["subsets"]), figsize=(7.2, 3.2), layout="constrained")
    for ax, subset in zip(np.atleast_1d(axes), pcfg["subsets"]):
        for m in pcfg["models"]:
            d = t[(t["model"] == m) & (t["subset"] == subset)].sort_values("missingness")
            if d.empty:
                continue
            x = d["missingness"] * 100
            ax.plot(x, d["mean"], marker="o", color=PALETTE[m], label=pcfg["model_labels"][m])
            ax.fill_between(x, d["mean"] - d["std"], d["mean"] + d["std"], color=PALETTE[m], alpha=0.15, lw=0)
        ax.set_title(pcfg["subset_labels"][subset])
        ax.set_xlabel("Questionnaire fields hidden at inference (%)")
        ax.set_ylabel(f"Macro-F1 ({split})")
        ax.set_xticks(sorted(t["missingness"].unique() * 100))
    handles, labels = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="outside lower center", ncols=len(labels), frameon=False, fontsize=8)
    return _save(fig, out_dir / f"fig_masking_{split}", pcfg["dpi"])


def fig_drop_reduction(comp: pd.DataFrame, pcfg: dict, split: str, out_dir: Path) -> list[Path]:
    plt = _plt()
    c = comp[(comp["metric"] == "macro_f1_drop_reduction") & (comp["a_model"] == "gated")
             & (comp["a_config_hash"] == pcfg["main_config_hash"])
             & (comp["b_config_hash"] == pcfg["main_config_hash"])
             & (comp["b_model"].isin(pcfg["comparators"])) & (comp["a_seed"] == comp["b_seed"])
             & (comp["missingness"].round(4).isin([round(r, 4) for r in pcfg["forest_rates"]]))]
    fig, axes = plt.subplots(1, len(pcfg["subsets"]), figsize=(7.2, 3.4), sharex=True, sharey=True,
                             layout="constrained")
    for ax, subset in zip(np.atleast_1d(axes), pcfg["subsets"]):
        d = c[c["subset"] == subset].sort_values(["b_model", "a_seed", "missingness"])
        labels = [f"vs {pcfg['model_labels'][r.b_model].lower()}, seed {r.a_seed}, {r.missingness:.0%}"
                  for r in d.itertuples()]
        y = np.arange(len(d))[::-1]
        above = (d["ci_low"] > 0).to_numpy()            # MAMG degrades less, CI excludes 0
        below = (d["ci_high"] < 0).to_numpy()           # comparator degrades less, CI excludes 0
        ax.errorbar(d["diff"], y, xerr=[d["diff"] - d["ci_low"], d["ci_high"] - d["diff"]], fmt="none",
                    ecolor="#555555", elinewidth=1, capsize=2)
        face = np.where(above, PALETTE["gated"], np.where(below, "#555555", "#ffffff"))
        edge = np.where(below, "#555555", PALETTE["gated"])
        ax.scatter(d["diff"], y, c=face, edgecolors=edge, zorder=3, s=22)
        ax.axvline(0, color="#999999", lw=0.8)
        ax.set_yticks(y)
        ax.set_yticklabels(labels, fontsize=7)
        ax.set_title(pcfg["subset_labels"][subset])
    fig.supxlabel("Reduction in macro-F1 drop vs. comparator (> 0: MAMG degrades less). "
                  "Filled orange: 95% CI above 0; filled grey: 95% CI below 0", fontsize=8)
    return _save(fig, out_dir / f"fig_drop_reduction_{split}", pcfg["dpi"])


def fig_gate(table: pd.DataFrame, pcfg: dict, split: str, out_dir: Path) -> list[Path]:
    plt = _plt()
    t = table[(table["metric"] == "gate_mean") & (table["model"] == "gated")]
    fig, axes = plt.subplots(1, len(pcfg["subsets"]), figsize=(7.2, 2.8), sharey=True, layout="constrained")
    for ax, subset in zip(np.atleast_1d(axes), pcfg["subsets"]):
        for grid, style, label in (("main", {"marker": "o"}, "trained on all rows"),
                                   ("ablation", ABLATION_STYLE, "trained on complete rows only"),
                                   ("no_ratio", NO_RATIO_STYLE, "gate without the missing fraction")):
            d = t[(t["grid"] == grid) & (t["subset"] == subset)].sort_values("missingness")
            if d.empty:
                continue
            x = d["missingness"] * 100
            ax.plot(x, d["mean"], color=PALETTE["gated"], label=label, **style)
            ax.fill_between(x, d["mean"] - d["std"], d["mean"] + d["std"], color=PALETTE["gated"], alpha=0.12, lw=0)
        ax.set_title(pcfg["subset_labels"][subset])
        ax.set_xlabel("Questionnaire fields hidden at inference (%)")
        ax.set_ylabel("Mean gate value")
    np.atleast_1d(axes)[0].legend(frameon=False, fontsize=8)
    return _save(fig, out_dir / f"fig_gate_{split}", pcfg["dpi"])


def fig_xai(xt: pd.DataFrame, pcfg: dict, out_dir: Path) -> list[Path]:
    plt = _plt()
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.0), layout="constrained")
    for ax, measure, title in ((axes[0], "deletion_auc", "Deletion AUC (lower = more faithful)"),
                               (axes[1], "insertion_auc", "Insertion AUC (higher = more faithful)")):
        for m in pcfg["models"]:
            d = xt[(xt["model"] == m) & (xt["measure"] == measure)].sort_values("missingness")
            r = xt[(xt["model"] == m) & (xt["measure"] == f"{measure}_random")].sort_values("missingness")
            if d.empty:
                continue
            x = d["missingness"] * 100
            ax.errorbar(x, d["mean"], yerr=d["std"], marker="o", color=PALETTE[m], capsize=2,
                        label=pcfg["model_labels"][m])
            ax.plot(r["missingness"] * 100, r["mean"], color=PALETTE[m], ls=":", lw=1)
        ax.set_title(title)
        ax.set_xlabel("Questionnaire fields hidden at inference (%)")
    axes[0].legend(frameon=False, fontsize=8)
    fig.text(0.5, -0.04, "Dotted lines: random pixel order (reference)", ha="center", fontsize=8)
    return _save(fig, out_dir / "fig_xai_faithfulness", pcfg["dpi"])


# ---------------------------------------------------------------------------- Grad-CAM++ overlays
def heatmap_grid(cfg: dict, pcfg: dict, ckpt_dir: Path, device: str = "cpu") -> list[Path]:
    import torch
    from pytorch_grad_cam import GradCAMPlusPlus
    from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget

    from .engine import build_pipeline
    from .evaluate import load_checkpoint_cfg
    from .masking import apply_field_mask, keyed_field_mask, observed_fields
    from .models import build_model, gradcam_target_layer
    from .xai_eval import FixedMetadata

    plt = _plt()
    hm, classes = pcfg["heatmaps"], cfg["data"]["classes"]
    loaded = {}
    for m in hm["models"]:
        run = f"{m}_s{hm['seed']}_{pcfg['main_config_hash']}"
        ck = torch.load(Path(ckpt_dir) / run / "best.pt", map_location="cpu", weights_only=False)  # own files only
        mcfg = load_checkpoint_cfg(ck, cfg)
        mcfg["runtime"]["device"] = device
        pipe = build_pipeline(mcfg, need=("val",), pre_state=ck["preprocessor"], apply_train_subset=False)
        ds, pre = pipe.datasets["val"], pipe.pre
        model = build_model(m, mcfg, pre.cat_cardinalities, len(pre.continuous), cat_modes=pre.cat_modes)
        model.load_state_dict(ck["model"])
        loaded[m] = (mcfg, ds, model.to(device).eval())
    first = loaded[hm["models"][0]][1]
    for _, ds, _ in loaded.values():
        if ds.img_ids != first.img_ids:
            raise ValueError("models were built on different validation rows")
    labels = first.labels.numpy()
    rng = np.random.default_rng(int(hm["sample_seed"]))
    picks = [int(i) for c in range(len(classes))
             for i in rng.choice(np.flatnonzero(labels == c), int(hm["per_class"]), replace=False)]
    mean = np.array(cfg["image"]["mean"]).reshape(3, 1, 1)
    std = np.array(cfg["image"]["std"]).reshape(3, 1, 1)
    ev = cfg["eval"]
    cols = 1 + len(hm["models"]) * len(hm["rates"])
    fig, axes = plt.subplots(len(picks), cols, figsize=(1.45 * cols, 1.55 * len(picks)))
    for r, i in enumerate(picks):
        s = first[i]
        rgb = np.clip(s["image"].numpy() * std + mean, 0, 1).transpose(1, 2, 0)
        axes[r, 0].imshow(rgb)
        axes[r, 0].set_ylabel(f"true {classes[int(s['label'])]}", fontsize=8)
        if r == 0:
            axes[r, 0].set_title("Image", fontsize=8)
        c = 1
        for m in hm["models"]:
            mcfg, ds, model = loaded[m]
            wrapper = FixedMetadata(model).eval()
            with GradCAMPlusPlus(model=wrapper, target_layers=[gradcam_target_layer(model, mcfg)]) as cam:
                for rate in hm["rates"]:
                    image = s["image"].unsqueeze(0).to(device)
                    cat, cont, cmiss = (s[k].unsqueeze(0).to(device) for k in ("cat", "cont", "cont_missing"))
                    if rate > 0:
                        mk = keyed_field_mask(s["key"].view(1), cat.shape[1] + cont.shape[1], rate,
                                              int(ev["mask_seeds"][0]), observed=observed_fields(cat, cmiss),
                                              pool=ev["mask_pool"])
                        cat, cont, cmiss = apply_field_mask(cat, cont, cmiss, mk)
                    wrapper.set_meta(cat, cont, cmiss)
                    with torch.no_grad():
                        logits, aux = model(image, cat, cont, cmiss)
                    pred = int(logits.argmax(1))
                    sal = cam(input_tensor=image, targets=[ClassifierOutputTarget(pred)])[0]
                    ax = axes[r, c]
                    ax.imshow(rgb)
                    ax.imshow(sal, cmap="jet", alpha=float(hm["overlay_alpha"]), vmin=0, vmax=1)
                    gate = f", g={float(aux['gate'][0]):.2f}" if "gate" in aux else ""
                    ax.set_xlabel(f"pred {classes[pred]}{gate}", fontsize=7)
                    if r == 0:
                        ax.set_title(f"{pcfg['model_labels'][m]}\n{rate:.0%} hidden", fontsize=8)
                    c += 1
    for ax in axes.ravel():
        ax.set_xticks([])
        ax.set_yticks([])
    return _save(fig, output_locations(cfg, pcfg)[1] / "fig_gradcam_examples", pcfg["dpi"])


# ---------------------------------------------------------------------------- driver
def output_locations(cfg: dict, pcfg: dict) -> tuple[Path, Path, Path]:
    """(results_dir, figure_dir, table_dir). Synthetic data never writes to figures/ or
    results/paper (invariant 9): its tables and figures go under the synthetic results folder."""
    from .config import output_dirs
    dirs = output_dirs(cfg)
    if dirs["label"] == "SYNTHETIC":
        return dirs["results"], dirs["results"] / "figures", dirs["results"] / "paper"
    return dirs["results"], Path(pcfg["figure_dir"]), Path(pcfg["table_dir"])


def build_csv_outputs(cfg: dict, pcfg: dict, split: str) -> list[Path]:
    res, fig_dir, tab_dir = output_locations(cfg, pcfg)
    tab_dir.mkdir(parents=True, exist_ok=True)
    summ = load_summaries(res, split)
    table = results_table(summ, pcfg)
    table.to_csv(tab_dir / f"results_{split}.csv", index=False)
    drop_table(summ, pcfg).to_csv(tab_dir / f"drop_{split}.csv", index=False)
    written = [tab_dir / f"results_{split}.csv", tab_dir / f"drop_{split}.csv"]
    pc = per_class_table(res, split, pcfg)
    if not pc.empty:
        pc.to_csv(tab_dir / f"per_class_{split}.csv", index=False)
        written.append(tab_dir / f"per_class_{split}.csv")
    written += fig_masking(table, pcfg, split, fig_dir)
    written += fig_gate(table, pcfg, split, fig_dir)
    comp = load_comparisons(res, split)
    if not comp.empty:
        comp.to_csv(tab_dir / f"comparisons_{split}.csv", index=False)
        written += [tab_dir / f"comparisons_{split}.csv"] + fig_drop_reduction(comp, pcfg, split, fig_dir)
    if split == "val":
        xt = xai_table(res, pcfg)
        if not xt.empty:
            xt.to_csv(tab_dir / "xai_faithfulness.csv", index=False)
            xai_gain_table(res, pcfg).to_csv(tab_dir / "xai_gain.csv", index=False)
            xai_gain_ci_table(res, pcfg, cfg["eval"]).to_csv(tab_dir / "xai_gain_ci.csv", index=False)
            written += [tab_dir / "xai_faithfulness.csv", tab_dir / "xai_gain.csv",
                        tab_dir / "xai_gain_ci.csv"] + fig_xai(xt, pcfg, fig_dir)
    return written


def main(argv=None) -> None:
    from .config import load_config
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--paper-config", default="configs/paper.yaml")
    ap.add_argument("--split", choices=["val", "test"], default=None)
    ap.add_argument("--heatmaps", action="store_true", help="Grad-CAM++ overlays on validation images")
    ap.add_argument("--ckpt-dir", default=None, help="folder holding <run_name>/best.pt (for --heatmaps)")
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args(argv)
    cfg, pcfg = load_config(a.config), load_paper_cfg(a.paper_config)
    written = []
    if a.split:
        written += build_csv_outputs(cfg, pcfg, a.split)
    if a.heatmaps:
        if not a.ckpt_dir:
            ap.error("--heatmaps needs --ckpt-dir")
        written += heatmap_grid(cfg, pcfg, Path(a.ckpt_dir), a.device)
    if not written:
        ap.error("give --split and/or --heatmaps")
    for p in written:
        print("wrote", p)


if __name__ == "__main__":
    main()
