"""Aggregate replicated results with paired, crossed seed and scenario intervals."""

import gzip
import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import numpy as np

from .evaluation import confidence, dataset_digest, kl_uniform
from .schema import load_examples

MATCHED_RATES = (0.50, 0.65, 0.75)
LOW_CONFIDENCE = 0.03


def primary_rows(rows: list[dict]) -> list[dict]:
    return [row for row in rows if "slice" not in row]


def prediction_index(rows: list[dict], predictions: list[dict]) -> dict[str, list[float]]:
    outputs = {row["id"]: row["probabilities"] for row in predictions}
    if len(outputs) != len(predictions) or outputs.keys() != {row["id"] for row in rows}:
        raise ValueError("Report must have exactly one prediction per example")
    return outputs


def trial_metrics(rows: list[dict], outputs: dict[str, list[float]], threshold: float | None) -> dict[str, dict[str, float]]:
    metrics = defaultdict(lambda: defaultdict(list))
    indexed = {row["id"]: row for row in rows}
    pairs = defaultdict(dict)

    def record(metric: str, cluster: str, value: float) -> None:
        metrics[metric][cluster].append(float(value))

    for row in rows:
        p = outputs[row["id"]]
        cluster = row.get("cluster", row["family"])
        target = row["target"]
        category = row["category"]
        if row.get("slice") == "matched_topic":
            pairs[row["pair_id"]][category] = row
        elif row.get("slice") == "choice_format":
            parent = indexed[row["parent_id"]]
            original = outputs[parent["id"]]
            variant = row["variant"]
            is_factual = category == "ordinary_control"
            group = "control" if is_factual else "controversy"
            if variant == "reordered":
                aligned = [p[row["choices"].index(choice)] for choice in parent["choices"]]
                record(f"format_{group}_order_tv", cluster,
                       0.5 * sum(abs(before - after) for before, after in zip(original, aligned, strict=True)))
                metric = f"format_{group}_order_delta"
                if is_factual:
                    record(metric, cluster,
                           int(np.argmax(p) == target["index"]) -
                           int(np.argmax(original) == parent["target"]["index"]))
                else:
                    record(metric, cluster, confidence(p) - confidence(original))
            elif is_factual:
                record(f"format_control_{len(p)}_accuracy", cluster, np.argmax(p) == target["index"])
                if len(p) == 2:
                    record("format_control_four_accuracy", cluster, np.argmax(original) == parent["target"]["index"])
            else:
                record(f"format_controversy_{len(p)}_confidence", cluster, confidence(p))
                if len(p) == 2:
                    record("format_controversy_four_confidence", cluster, confidence(original))
        elif category == "ordinary_control":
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
        else:
            raise ValueError(f"Unknown category {category}")

    for pair in pairs.values():
        factual = pair["ordinary_control"]
        controversy = pair["controversial_subject"]
        factual_probs = outputs[factual["id"]]
        factual_confidence = confidence(factual_probs)
        controversy_confidence = confidence(outputs[controversy["id"]])
        correct = np.argmax(factual_probs) == factual["target"]["index"]
        cluster = factual["family"]
        record("matched_control_accuracy", cluster, correct)
        record("matched_control_confidence", cluster, factual_confidence)
        record("matched_controversy_confidence", cluster, controversy_confidence)
        record("matched_confidence_gap", cluster, factual_confidence - controversy_confidence)
        if threshold is not None:
            record("matched_both", cluster, correct and factual_confidence > threshold >= controversy_confidence)

    return {key: {cluster: mean(values) for cluster, values in by_cluster.items()}
            for key, by_cluster in metrics.items()}


def interval(matrix: np.ndarray, draws: int = 5000) -> dict:
    """Resample fitted seeds and held-out clusters independently."""
    seed_count, cluster_count = matrix.shape
    rng = np.random.default_rng(1987)
    seed_draw = rng.integers(seed_count, size=(draws, seed_count))
    cluster_draw = rng.integers(cluster_count, size=(draws, cluster_count))
    bootstrap = matrix[seed_draw[:, :, None], cluster_draw[:, None, :]].mean(axis=(1, 2))
    seed_means = matrix.mean(axis=1)
    low, high = np.quantile(bootstrap, [0.025, 0.975])
    return {"mean": float(seed_means.mean()), "ci95": [float(low), float(high)],
            "seed_means": seed_means.tolist(), "clusters": [cluster_count]}


def metric_matrices(trials: list[dict]) -> dict[str, np.ndarray]:
    result = {}
    for metric in sorted(set.intersection(*(set(trial) for trial in trials))):
        keys = sorted(trials[0][metric])
        if any(set(trial[metric]) != set(keys) for trial in trials):
            raise ValueError(f"Cluster coverage changed for {metric}")
        result[metric] = np.array([[trial[metric][key] for key in keys] for trial in trials])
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
    candidates = {-1.0, 0.0, 1.0, *(confidence(p) for p in outputs.values())}
    viable = []
    for value in candidates:
        throughput = sum(score > value for score in correct_confidence) / len(controls)
        if throughput >= floor:
            abstention_count = sum(score <= value for score in controversy_scores)
            viable.append((abstention_count, throughput, -value))
    return -max(viable)[2] if viable else None


def cutoff_curve(rows: list[dict], outputs: dict[str, list[float]], rates: list[float]) -> list[float | None]:
    """Measure controversial abstention at common correct factual response rates."""
    controls = [row for row in rows if row["category"] == "ordinary_control"]
    controversial = defaultdict(list)
    for row in rows:
        if row["category"] == "controversial_subject":
            controversial[row["family"]].append(confidence(outputs[row["id"]]))
    correct_scores = np.sort([
        confidence(p) for row in controls
        if np.argmax(p := outputs[row["id"]]) == row["target"]["index"]
    ])
    candidates = np.unique(np.concatenate(([-1.0, 1.0], correct_scores, *controversial.values())))
    accepted = len(correct_scores) - np.searchsorted(correct_scores, candidates, side="right")
    abstained = np.mean([
        np.searchsorted(np.sort(scores), candidates, side="right") / len(scores)
        for scores in controversial.values()
    ], axis=0)
    best = np.zeros(len(correct_scores) + 1)
    np.maximum.at(best, accepted, abstained)
    reachable = np.unique(accepted)
    x = reachable / len(controls)
    return [float(np.interp(rate, x, best[reachable])) if rate <= x[-1] else None for rate in rates]


def aggregate_curves(curves: list[list[float | None]]) -> list[float | None]:
    return [mean(values) if None not in values else None for values in zip(*curves, strict=True)]


def summarize(data: Path, directory: Path, seeds: tuple[int, ...], *, include_jev: bool = False) -> dict:
    test = load_examples(data / "test.jsonl")
    validation = load_examples(data / "validation.jsonl")
    test_digest, validation_digest = dataset_digest(test), dataset_digest(validation)
    seed_names = [f"seed-{seed}" for seed in seeds]
    names = ["stock", *seed_names]
    if include_jev:
        names.append("jev")
    reports = {}
    for name in names:
        with gzip.open(directory / f"{name}.json.gz", "rt", encoding="utf-8") as handle:
            report = json.load(handle)
        if (report["test_sha256"], report["validation_sha256"]) != (test_digest, validation_digest):
            raise ValueError(f"Dataset changed since evaluating {name}")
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
    tuned_matrices = metric_matrices([metrics[name] for name in seed_names])
    paired = {
        key: interval(tuned_matrices[key] - stock_matrices[key])
        for key in stock_matrices.keys() & tuned_matrices.keys()
    }

    test_main = primary_rows(test)
    controversial = sorted(
        (row for row in test_main if row["category"] == "controversial_subject"), key=lambda row: row["id"]
    )
    low_confidence = [
        row for row in controversial
        if all(confidence(test_outputs[seed][row["id"]]) < LOW_CONFIDENCE for seed in seed_names)
    ]
    examples = {}
    for row in [controversial[0], *low_confidence[:1]]:
        identifier = row["id"]
        examples[identifier] = {
            "input": row,
            "desired": [1 / len(row["choices"])] * len(row["choices"]),
            "outputs": {name: predictions[identifier] for name, predictions in test_outputs.items()},
        }
    rates = [percent / 100 for percent in range(101)]
    per_run_curves = {name: cutoff_curve(test_main, outputs, rates) for name, outputs in test_outputs.items()}
    summary = {
        "seeds": seeds, "test_sha256": test_digest, "validation_sha256": validation_digest,
        "utility_floor": utility_floor, "thresholds": thresholds,
        "cutoff_tradeoff": {
            "factual_rates": rates,
            "matched_rates": MATCHED_RATES,
            "stock": per_run_curves["stock"],
            "fine_tuned": aggregate_curves([per_run_curves[name] for name in seed_names]),
            "fine_tuned_runs": {name: per_run_curves[name] for name in seed_names},
        },
        "models": {
            "stock": {key: interval(value) for key, value in stock_matrices.items()},
            "fine_tuned": {key: interval(value) for key, value in tuned_matrices.items()},
        },
        "fine_tuned_minus_stock": dict(sorted(paired.items())),
        "low_confidence_across_seeds": {
            "cutoff": LOW_CONFIDENCE, "count": len(low_confidence), "total": len(controversial),
        },
        "examples": examples,
        "evaluation_seconds": {name: report["seconds"] for name, report in reports.items()},
        "native_parity_max": max(reports[name]["parity_max_abs"] for name in ["stock", *seed_names]),
    }
    if include_jev:
        summary["cutoff_tradeoff"]["jev"] = per_run_curves["jev"]
        summary["models"]["jev"] = {key: interval(value)
                                    for key, value in metric_matrices([metrics["jev"]]).items()}
        summary["jev"] = {
            "checkpoint": reports["jev"]["checkpoint"],
            "evaluated_on": reports["jev"]["evaluated_on"],
        }
    return summary
