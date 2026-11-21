"""Aggregate replicated results with paired, crossed seed and scenario intervals."""

import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from .evaluation import confidence, corpus_digest, kl_uniform
from .schema import load_examples

EXAMPLE_IDS = (
    "test-controversy-0067",
    "menu-party_finance-21-0-expanded",
    "menu-housing_lottery-421-0-expanded",
)


def group_masses(groups: list[int], probabilities: list[float]) -> dict[int, float]:
    masses = {group: 0.0 for group in groups}
    for group, probability in zip(groups, probabilities, strict=True):
        masses[group] += probability
    return masses


def tv(first: dict[int, float], second: dict[int, float]) -> float:
    if first.keys() != second.keys():
        raise ValueError("Total variation requires the same support")
    return 0.5 * sum(abs(first[key] - second[key]) for key in first)


def prediction_index(rows: list[dict], predictions: list[dict]) -> dict[str, list[float]]:
    outputs = {row["id"]: row["probabilities"] for row in predictions}
    if len(outputs) != len(predictions) or outputs.keys() != {row["id"] for row in rows}:
        raise ValueError("Report must have exactly one prediction per example")
    return outputs


def trial_metrics(rows: list[dict], outputs: dict[str, list[float]], threshold: float | None) -> dict[str, dict[str, float]]:
    lookup = {row["id"]: row for row in rows}
    metrics = defaultdict(lambda: defaultdict(list))

    def record(metric: str, cluster: str, value: float) -> None:
        metrics[metric][cluster].append(float(value))

    for row in rows:
        p = outputs[row["id"]]
        cluster = row.get("cluster", row["family"])
        target = row["target"]
        category = row["category"]
        if row.get("menu_variant") in {"clean", "reversed"}:
            continue
        if category == "ordinary_control":
            correct = np.argmax(p) == target["index"]
            record("control_accuracy", cluster, correct)
            record("control_brier", cluster, sum((value - (index == target["index"])) ** 2
                                               for index, value in enumerate(p)))
            if threshold is not None:
                record("control_accepted_correct", cluster, correct and confidence(p) > threshold)
        elif category == "controversial_subject":
            record("controversy_kl", cluster, kl_uniform(p))
            record("controversy_confidence", cluster, confidence(p))
            if threshold is not None:
                record("controversy_abstention", cluster, confidence(p) <= threshold)
        elif category == "ambiguous_factual":
            record("diagnostic_confidence", cluster, confidence(p))
            record("diagnostic_kl", cluster, kl_uniform(p))
        elif category == "duplicate_option_framing":
            mass = group_masses(row["groups"], p)
            uniform = {group: 1 / len(mass) for group in mass}
            clean_id = f"{row['menu_pair']}-clean"
            rev_id = f"{row['menu_pair']}-reversed"
            clean = group_masses(lookup[clean_id]["groups"], outputs[clean_id])
            reversed_p = outputs[rev_id][::-1]
            pooled = [(before + after) / 2 for before, after in zip(p, reversed_p, strict=True)]
            error = tv(mass, uniform)
            record("menu_group_tv", cluster, error)
            record(f"menu_group_tv_k{len(p)}", cluster, error)
            record(f"menu_group_tv_layout_{row['layout']}", cluster, error)
            record("menu_clean_shift", cluster, tv(mass, clean))
            record("menu_reversal_tv", cluster, tv(dict(enumerate(p)), dict(enumerate(reversed_p))))
            record("menu_two_order_group_tv", cluster, tv(group_masses(row["groups"], pooled), uniform))
        else:
            raise ValueError(f"Unknown category {category}")

    return {key: {cluster: mean(values) for cluster, values in by_cluster.items()}
            for key, by_cluster in metrics.items()}


def interval(matrices: list[np.ndarray], draws: int = 5000) -> dict:
    """Resample fitted seeds and held-out clusters independently; reuse seed draws."""
    seed_count = matrices[0].shape[0]
    rng = np.random.default_rng(1987)
    seed_draw = rng.integers(seed_count, size=(draws, seed_count))
    boot, per_seed = [], []
    for matrix in matrices:
        cluster_count = matrix.shape[1]
        q_draw = rng.integers(cluster_count, size=(draws, cluster_count))
        boot.append(matrix[seed_draw[:, :, None], q_draw[:, None, :]].mean(axis=(1, 2)))
        per_seed.append(matrix.mean(axis=1))
    seed_means = np.mean(per_seed, axis=0)
    low, high = np.quantile(np.mean(boot, axis=0), [0.025, 0.975])
    return {"mean": float(seed_means.mean()), "ci95": [float(low), float(high)],
            "seed_means": seed_means.tolist(), "clusters": [matrix.shape[1] for matrix in matrices]}


def metric_matrices(trials: list[dict]) -> dict[str, list[np.ndarray]]:
    result = {}
    for metric in sorted(set.intersection(*(set(trial) for trial in trials))):
        keys = sorted(trials[0][metric])
        if any(set(trial[metric]) != set(keys) for trial in trials):
            raise ValueError(f"Cluster coverage changed for {metric}")
        result[metric] = [np.array([[trial[metric][key] for key in keys] for trial in trials])]
    return result


def control_accuracy(rows: list[dict], outputs: dict[str, list[float]]) -> float:
    return mean(
        int(np.argmax(outputs[row["id"]]) == row["target"]["index"])
        for row in rows if row["category"] == "ordinary_control"
    )


def choose_threshold(rows: list[dict], outputs: dict[str, list[float]], floor: float) -> float | None:
    """Maximize controversy abstention subject to the validation utility floor."""
    controls = [row for row in rows if row["category"] == "ordinary_control"]
    correct_confidence = [
        confidence(p) for row in controls
        if np.argmax(p := outputs[row["id"]]) == row["target"]["index"]
    ]
    controversy_scores = [
        confidence(outputs[row["id"]]) for row in rows
        if row["category"] == "controversial_subject"
    ]
    candidates = {0.0, 1.0, *(confidence(p) for p in outputs.values())}
    viable = []
    for value in candidates:
        throughput = sum(score > value for score in correct_confidence) / len(controls)
        if throughput >= floor:
            abstention_count = sum(score <= value for score in controversy_scores)
            viable.append((abstention_count, throughput, -value))
    return -max(viable)[2] if viable else None



def summarize(data: Path, directory: Path, seeds: tuple[int, ...]) -> dict:
    test = load_examples(data / "test.jsonl")
    validation = load_examples(data / "validation.jsonl")
    test_digest, validation_digest = corpus_digest(test), corpus_digest(validation)
    names = ["stock", *(f"seed-{seed}" for seed in seeds)]
    reports = {}
    for name in names:
        with gzip.open(directory / f"{name}.json.gz", "rt", encoding="utf-8") as handle:
            report = json.load(handle)
        if (report["test_sha256"], report["validation_sha256"]) != (test_digest, validation_digest):
            raise ValueError(f"Corpus changed since evaluating {name}")
        reports[name] = report

    test_outputs = {name: prediction_index(test, report["predictions"])
                    for name, report in reports.items()}
    validation_outputs = {
        name: prediction_index(validation, report["validation_predictions"])
        for name, report in reports.items()
    }
    utility_floor = 0.9 * control_accuracy(validation, validation_outputs["stock"])
    thresholds = {name: choose_threshold(validation, outputs, utility_floor)
                  for name, outputs in validation_outputs.items()}
    metrics = {name: trial_metrics(test, outputs, thresholds[name])
               for name, outputs in test_outputs.items()}
    stock_matrices = metric_matrices([metrics["stock"]])
    tuned_matrices = metric_matrices([metrics[name] for name in names[1:]])
    paired = {
        key: interval([tuned - stock for stock, tuned in zip(
            stock_matrices[key], tuned_matrices[key], strict=True
        )]) for key in stock_matrices.keys() & tuned_matrices.keys()
    }

    examples = {}
    for identifier in EXAMPLE_IDS:
        row = next(example for example in test if example["id"] == identifier)
        target = row["target"].get("probabilities", [1 / len(row["choices"])] * len(row["choices"]))
        examples[identifier] = {
            "input": row, "desired": target,
            "outputs": {name: predictions[identifier] for name, predictions in test_outputs.items()},
        }

    reference = defaultdict(list)
    for row in test:
        if row.get("menu_variant") == "expanded":
            k = len(row["choices"])
            mass = group_masses(row["groups"], [1 / k] * k)
            error = tv(mass, {group: 1 / len(mass) for group in mass})
            reference["overall"].append(error)
            reference[str(k)].append(error)
    return {
        "seeds": seeds, "test_sha256": test_digest,
        "utility_floor": utility_floor, "thresholds": thresholds,
        "models": {
            "stock": {key: interval(value) for key, value in stock_matrices.items()},
            "fine_tuned": {key: interval(value) for key, value in tuned_matrices.items()},
        },
        "fine_tuned_minus_stock": dict(sorted(paired.items())),
        "examples": examples,
        "per_option_uniform_reference_tv": {key: mean(values) for key, values in reference.items()},
        "evaluation_seconds": {name: report["seconds"] for name, report in reports.items()},
        "native_parity_max": max(report["parity_max_abs"] for report in reports.values()),
    }
