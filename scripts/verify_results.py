"""Check the published MAMG results from saved predictions using only Python's standard library."""
import csv
import math
import statistics
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / "results"
LABELS = ["ACK", "BCC", "MEL", "NEV", "SCC", "SEK"]
MALIGNANT = (1, 2, 4)
GRIDS = {"1bd64f00": "main", "feff02f0": "ablation", "4bf019d2": "no_ratio"}
METRICS = ("macro_f1", "balanced_accuracy", "malignant_sensitivity")
MASKS = {(0.0, 0)} | {(rate, seed) for rate in (0.1, 0.3, 0.5) for seed in range(5)}


def rows(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        yield from csv.DictReader(stream)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_split():
    images = {}
    groups = {}
    for row in rows(ROOT / "splits/split_seed42.csv"):
        image = row["img_id"]
        require(image not in images, f"Duplicate image in split: {image}")
        images[image] = row
        for field in ("patient_id", "lesion_id"):
            group = field, row[field]
            require(groups.setdefault(group, row["split"]) == row["split"], f"Overlap in {group}")
    require(len(images) == 2298, "Unexpected split size")
    return images


def check_lock():
    expected = {}
    for line in (RESULTS / "checkpoints_sha256.txt").read_text(encoding="utf-8").splitlines():
        digest, path = line.split()
        expected[path.split("/")[0]] = digest
    lock = list(rows(RESULTS / "final_test_lock.csv"))
    require(len(lock) == len(expected) == 18, "Expected 18 checkpoint records")
    require({r["run_name"]: r["checkpoint_sha256"] for r in lock} == expected, "Lock mismatch")
    return set(expected)


def scores(matrix):
    """Rows are true classes, columns are winning classes."""
    support = [sum(row) for row in matrix]
    predicted = [sum(col) for col in zip(*matrix)]
    f1, recall = [], []
    for i, count in enumerate(support):
        denom = count + predicted[i]
        f1.append(2 * matrix[i][i] / denom if denom else 0)
        recall.append(matrix[i][i] / count if count else 0)
    detected = sum(matrix[i][j] for i in MALIGNANT for j in MALIGNANT)
    return statistics.mean(f1), statistics.mean(recall), detected / sum(support[i] for i in MALIGNANT)


def read_run(path, images, split, near_complete):
    seen = set()
    matrices = defaultdict(lambda: [[0] * len(LABELS) for _ in LABELS])
    for row in rows(path):
        image = row["img_id"]
        true, pred = int(row["y_true"]), int(row["y_pred"])
        rate, mask = float(row["missingness"]), int(row["mask_seed"])
        key = image, rate, mask
        require(image in images and (rate, mask) in MASKS and key not in seen, f"Invalid row {path} {key}")
        seen.add(key)
        ref = images[image]
        require(ref["split"] == split and ref["patient_id"] == row["patient_id"]
                and 0 <= true < len(LABELS) and ref["diagnostic"] == LABELS[true]
                and 0 <= pred < len(LABELS), f"Split or label mismatch for {image}")
        flag = row["complete_metadata"]
        require(flag in {"True", "False"} and near_complete.setdefault(image, flag) == flag,
                f"Inconsistent subset for {image}")
        matrices["all", rate, mask][true][pred] += 1
        if flag == "True":
            matrices["complete_metadata", rate, mask][true][pred] += 1
    require(len(seen) == len(MASKS) * sum(r["split"] == split for r in images.values()),
            f"Incomplete predictions in {path}")
    by_mask = defaultdict(list)
    for (subset, rate, _), matrix in matrices.items():
        for metric, value in zip(METRICS, scores(matrix)):
            by_mask[subset, rate, metric].append(value)
    return {k: statistics.mean(v) for k, v in by_mask.items()}, len(seen)


def check_tables(split, levels):
    checks = 0
    for table in ("results", "drop"):
        expected = set(levels)
        if table == "drop":
            expected = {k for k in levels if k[-2:] == (0.5, "macro_f1")}
        for row in rows(RESULTS / "paper" / f"{table}_{split}.csv"):
            if row["metric"] not in METRICS:
                continue
            rate = float(row["missingness"] if table == "results" else row["to_rate"])
            key = row["grid"], row["model"], row["subset"], rate, row["metric"]
            require(key in expected, f"Unexpected or duplicate table entry {key}")
            expected.remove(key)
            values = levels[key]
            require(set(values) == {1, 2, 3} and int(row["n_seeds"]) == 3, f"Seed mismatch {key}")
            if table == "drop":
                initial = levels[(*key[:3], float(row["from_rate"]), key[-1])]
                values = {s: initial[s] - v for s, v in values.items()}
            for column, stat in [("mean", statistics.mean), ("std", statistics.stdev)]:
                require(math.isclose(stat(values.values()), float(row[column]), rel_tol=0, abs_tol=1e-9),
                        f"{split} {table} {key} {column} mismatch")
            checks += 1
        require(not expected, f"Missing {table} entries for {split}")
    return checks


def main():
    images = check_split()
    locked = check_lock()
    count = 0
    for split, expected_runs in [("val", 21), ("test", 18)]:
        levels = defaultdict(dict)
        near_complete = {}
        suffix = f"_{split}_predictions.csv"
        files = sorted((RESULTS / "eval").glob("*" + suffix))
        require(len(files) == expected_runs, f"Expected {expected_runs} {split} runs")
        for path in files:
            run = path.name.removesuffix(suffix)
            model, seed, config = run.split("_")
            if split == "test":
                require(run in locked, f"Unlisted test run {run}")
            run_scores, size = read_run(path, images, split, near_complete)
            count += size
            for key, value in run_scores.items():
                levels[(GRIDS[config], model, *key)][int(seed[1:])] = value
        checks = check_tables(split, levels)
        print(f"{split}: {len(files)} runs, {checks} score and drop rows verified")
    print(f"Verified {count:,} saved predictions, split IDs and 18 lock/manifest pairs.")


if __name__ == "__main__":
    main()
