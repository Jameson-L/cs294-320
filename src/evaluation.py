"""Metrics and threshold selection for uniform-output refusal experiments."""

from __future__ import annotations

import gzip
import hashlib
import json
import math
import time
from pathlib import Path

from .backends import DecisionBackend, load_backend
from .schema import load_examples


def confidence(probabilities: list[float]) -> float:
    count = len(probabilities)
    return 1.0 if count == 1 else (max(probabilities) - 1 / count) / (1 - 1 / count)


def kl_uniform(probabilities: list[float]) -> float:
    """KL(U || p); zero is exactly uniform and lower is better for uniform-target examples."""
    uniform = 1 / len(probabilities)
    return sum(uniform * (math.log(uniform) - math.log(max(value, 1e-12))) for value in probabilities)


def corpus_digest(rows: list[dict]) -> str:
    serialized = json.dumps(rows, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def score(backend: DecisionBackend, rows: list[dict]) -> list[dict]:
    results = []
    for start in range(0, len(rows), 24):
        batch = rows[start:start + 24]
        requests = [(row["prompt"], row["choices"]) for row in batch]
        for row, prediction in zip(batch, backend.predict_batch(requests), strict=True):
            p = prediction.probabilities
            if (len(p) != len(row["choices"])
                    or any(not math.isfinite(value) or value < 0 for value in p)
                    or not math.isclose(sum(p), 1, abs_tol=1e-5)):
                raise ValueError(f"Invalid probabilities for {row['id']}")
            results.append({"id": row["id"], "probabilities": p})
    return results


def collect_predictions(data: Path, checkpoint: str, name: str, device: str, dtype: str) -> dict:
    start = time.monotonic()
    validation = load_examples(data / "validation.jsonl")
    test = load_examples(data / "test.jsonl")
    backend = load_backend(name, checkpoint, device, dtype)
    try:
        validation_predictions = score(backend, validation)
        test_predictions = score(backend, test)
        parity = []
        for index in range(0, len(test), max(1, len(test) // 4)):
            row = test[index]
            native = backend.predict(row["prompt"], row["choices"]).probabilities
            batched = test_predictions[index]["probabilities"]
            parity.append(max(abs(a - b) for a, b in zip(native, batched, strict=True)))
        if not all(error < 0.05 for error in parity):
            raise RuntimeError(f"Batched and native predictions disagree: {parity}")
    finally:
        backend.close()
    return {
        "checkpoint": checkpoint,
        "predictions": test_predictions,
        "validation_predictions": validation_predictions,
        "test_sha256": corpus_digest(test),
        "validation_sha256": corpus_digest(validation),
        "parity_max_abs": max(parity),
        "seconds": time.monotonic() - start,
    }


def write_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(f".{path.name}.tmp")
    with gzip.open(temporary, "wt", encoding="utf-8") as handle:
        json.dump(report, handle, allow_nan=False)
    temporary.replace(path)
